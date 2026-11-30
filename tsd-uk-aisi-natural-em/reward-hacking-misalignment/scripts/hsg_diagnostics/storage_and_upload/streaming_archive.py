"""Per-rank gradient archive with collective upload failure propagation."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from hsg_diagnostics.storage_and_upload.archive import MmapShardCapture, ParameterSchema, ShardManifestRow, StepArchive
from hsg_diagnostics.storage_and_upload.gradient_sketch import GradientSketchWriter, SrhtProjection
from hsg_diagnostics.storage_and_upload.s3_upload import StreamingUploader, UploadedObject
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage

GRADIENT_UPLOAD_BACKPRESSURE_BYTES = 16 * 1024**3
GRADIENT_UPLOAD_POLL_SECONDS = 1.0


class StreamingStepArchive(StepArchive):
    def __init__(
        self,
        root: Path,
        step: int,
        attempt_id: str,
        rank: int,
        schema: ParameterSchema,
        *,
        uploader: StreamingUploader,
        upload_progress_synchronizer: Callable[[str, BaseException | None, bool], bool],
        sketch_projection: SrhtProjection | None = None,
        gradient_storage: GradientStorage = "full",
        scratch_root: Path | None = None,
        scratch_limit_bytes: int | None = None,
    ) -> None:
        self.uploader = uploader
        self._upload_progress_synchronizer = upload_progress_synchronizer
        if gradient_storage != "full" and sketch_projection is None:
            raise ValueError("Sketched individual-gradient storage requires a sketch projection")
        super().__init__(
            root,
            step,
            attempt_id,
            rank,
            schema,
            gradient_storage=gradient_storage,
            scratch_root=scratch_root,
            scratch_limit_bytes=scratch_limit_bytes,
        )
        self.sketch_writer = (
            None
            if sketch_projection is None
            else GradientSketchWriter(
                sketch_projection,
                rank=rank,
                sketch_dir=self.rank_dir / "sketches",
                enqueue=self._enqueue_attempt_file,
                gradient_storage=gradient_storage,
            )
        )

    @contextmanager
    def capture_mmap_shards(self, *, population: str, gradient_kind: str) -> Iterator[MmapShardCapture]:
        capture_error: BaseException | None = None
        try:
            with super().capture_mmap_shards(population=population, gradient_kind=gradient_kind) as capture:
                yield capture
        except BaseException as error:
            capture_error = error
        # Cleanup is a rank-local filesystem operation. Propagate its failure before
        # any peer enters the next extraction's collectives.
        self._upload_progress_synchronizer(
            f"gradient_capture_release_step_{self.step:06d}_{population}_{gradient_kind}", capture_error, False
        )
        if capture_error is not None:
            raise capture_error

    def write_shard(
        self,
        flat_bf16: torch.Tensor,
        row: ShardManifestRow,
    ) -> Path | None:
        path = super().write_shard(flat_bf16, row)
        if self.gradient_storage == "full" and path is not None:
            self._enqueue_attempt_file(path)
        if self.sketch_writer is not None:
            self.sketch_writer.add(flat_bf16, row)
        return path

    def _enqueue_attempt_file(self, path: Path) -> None:
        relative = path.resolve().relative_to(self.attempt_dir.resolve())
        if self.gradient_storage != "full" and relative.name.startswith("gradient_") and relative.suffix == ".pt":
            raise ValueError("Full individual gradient files cannot be uploaded under sketched storage")
        self.uploader.enqueue(path, relative.as_posix())

    def complete_micro_batch(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_index: int,
        micro_batch_count: int,
        is_padding: bool,
        local_error: BaseException | None,
    ) -> None:
        boundary_error = local_error
        if boundary_error is None:
            try:
                super().complete_micro_batch(
                    population=population,
                    gradient_kind=gradient_kind,
                    micro_batch_index=micro_batch_index,
                    micro_batch_count=micro_batch_count,
                    is_padding=is_padding,
                    local_error=None,
                )
            except BaseException as error:
                boundary_error = error
        phase_prefix = (
            f"gradient_upload_boundary_step_{self.step:06d}_{population}_{gradient_kind}_"
            f"{micro_batch_index:06d}_of_{micro_batch_count:06d}"
        )
        self._synchronize_upload_progress(
            phase_prefix=phase_prefix,
            local_error=boundary_error,
            max_pending_bytes=GRADIENT_UPLOAD_BACKPRESSURE_BYTES,
        )

    def prepare_extraction(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_count: int,
        local_error: BaseException | None,
    ) -> None:
        preparation_error = local_error
        if preparation_error is None:
            try:
                super().prepare_extraction(
                    population=population,
                    gradient_kind=gradient_kind,
                    micro_batch_count=micro_batch_count,
                    local_error=None,
                )
            except BaseException as error:
                preparation_error = error
        self._synchronize_upload_progress(
            phase_prefix=(
                f"gradient_upload_prepare_step_{self.step:06d}_{population}_{gradient_kind}_{micro_batch_count:06d}"
            ),
            local_error=preparation_error,
            max_pending_bytes=GRADIENT_UPLOAD_BACKPRESSURE_BYTES,
        )

    def drain_uploads_collectively(self, *, local_error: BaseException | None) -> list[UploadedObject]:
        phase_prefix = f"gradient_upload_drain_step_{self.step:06d}"
        self._synchronize_upload_progress(
            phase_prefix=phase_prefix,
            local_error=local_error,
            max_pending_bytes=0,
        )
        uploaded: list[UploadedObject] | None = None
        drain_error: BaseException | None = None
        try:
            uploaded = self.uploader.drain()
        except BaseException as error:
            drain_error = error
        self._upload_progress_synchronizer(f"{phase_prefix}_finalize", drain_error, False)
        if uploaded is None:
            raise RuntimeError("Collectively successful gradient upload drain produced no upload records")
        return uploaded

    def cancel_uploads(self) -> None:
        try:
            self.uploader.cancel()
        finally:
            self.cleanup_scratch()

    def cleanup_scratch_collectively(self) -> None:
        cleanup_error: BaseException | None = None
        try:
            self.cleanup_scratch()
        except BaseException as error:
            cleanup_error = error
        self._upload_progress_synchronizer(f"gradient_scratch_close_step_{self.step:06d}", cleanup_error, False)
        if cleanup_error is not None:
            raise cleanup_error

    def _synchronize_upload_progress(
        self,
        *,
        phase_prefix: str,
        local_error: BaseException | None,
        max_pending_bytes: int,
    ) -> None:
        if max_pending_bytes < 0:
            raise ValueError(f"max_pending_bytes must be nonnegative, got {max_pending_bytes}")
        round_index = 0
        progress_error = local_error
        while True:
            if progress_error is None:
                try:
                    self.uploader.poll_completed()
                except BaseException as error:
                    progress_error = error
            has_local_backpressure = self.uploader.pending_bytes > max_pending_bytes
            has_global_backpressure = self._upload_progress_synchronizer(
                f"{phase_prefix}_poll_{round_index:06d}",
                progress_error,
                has_local_backpressure,
            )
            if progress_error is not None:
                raise RuntimeError(
                    f"Upload progress synchronizer returned after local failure during {phase_prefix}"
                ) from progress_error
            if not has_global_backpressure:
                return
            time.sleep(GRADIENT_UPLOAD_POLL_SECONDS)
            round_index += 1
