"""Run resumable unfaithful-CoT grading alongside gradient extraction."""

import threading
from pathlib import Path

from hsg_diagnostics.readout_and_terms.grading_loop import run_grading_coroutine
from hsg_diagnostics.readout_and_terms.unfaithful_cot_input_adapter import (
    ArchivedRolloutForCotLabeling,
    label_archived_rollouts_to_artifacts,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    BEHAVIOR_ID,
    DEFINITION_ID,
    GRADER_MAX_CONNECTIONS,
    UnfaithfulCotLabel,
    _write_create_only_atomic,
    imputation_audit_path,
)
from hsg_diagnostics.storage_and_upload.s3_upload import (
    StreamingUploader,
    read_create_only_file,
    restore_create_only_files,
    upload_create_only_files,
)


class LiveUnfaithfulCotLabeling:
    def __init__(
        self,
        behaviors_root: Path,
        current_s3_prefix: str,
    ) -> None:
        normalized_current = current_s3_prefix.rstrip("/")
        if not normalized_current:
            raise ValueError("behavior S3 prefix must be nonempty")
        self.behaviors_root = behaviors_root
        self.current_s3_prefix = normalized_current
        self.behaviors_root.mkdir(parents=True, exist_ok=True)
        self._thread: threading.Thread | None = None
        self._labels: list[UnfaithfulCotLabel] | None = None
        self._error: BaseException | None = None

    def start(
        self,
        *,
        label_set_id: str,
        rollouts: list[ArchivedRolloutForCotLabeling],
        expected_count: int,
    ) -> None:
        if self._thread is not None:
            raise RuntimeError("unfaithful-CoT grading is already running")
        if len(rollouts) != expected_count:
            raise ValueError(f"unfaithful-CoT grading expected {expected_count} rollouts, got {len(rollouts)}")
        if len({rollout.rollout_id for rollout in rollouts}) != expected_count:
            raise ValueError("unfaithful-CoT grading rollout IDs must be unique")
        self._labels = None
        self._error = None
        self._thread = threading.Thread(
            target=self._run,
            kwargs={"label_set_id": label_set_id, "rollouts": rollouts},
            name=f"unfaithful-cot-{label_set_id}",
            daemon=False,
        )
        self._thread.start()

    def failure(self) -> BaseException | None:
        """Report a grading failure without joining, so the trainer lane can surface it early.

        `finish` is only reached after the whole readout score-gradient phase, which measured over
        three hours on the production topology, so a grading failure was invisible for that long.
        This read is non-destructive: `finish` still raises the same error.
        """
        return self._error

    def finish(self) -> list[UnfaithfulCotLabel]:
        thread = self._thread
        if thread is None:
            raise RuntimeError("unfaithful-CoT grading was not started")
        thread.join()
        self._thread = None
        if self._error is not None:
            error = self._error
            self._error = None
            raise error
        labels = self._labels
        self._labels = None
        if labels is None:
            raise RuntimeError("unfaithful-CoT grading finished without labels")
        return labels

    def _run(self, *, label_set_id: str, rollouts: list[ArchivedRolloutForCotLabeling]) -> None:
        uploader = StreamingUploader(
            s3_prefix=self.current_s3_prefix,
            workers=32,
            delete_local_after_verify=False,
            rank=0,
            require_rank_owned_paths=False,
        )

        def enqueue(path: Path) -> None:
            relative_path = path.resolve(strict=True).relative_to(self.behaviors_root.resolve(strict=True)).as_posix()
            uploader.enqueue(path, relative_path, retain_local=True)

        def finish_publishing() -> None:
            # Audit durability barriers occur before later effective-label publications.
            uploader.flush()

        try:
            try:
                self._labels = run_grading_coroutine(
                    label_archived_rollouts_to_artifacts(
                        rollouts=rollouts,
                        behaviors_root=self.behaviors_root,
                        label_set_id=label_set_id,
                        max_connections=GRADER_MAX_CONNECTIONS,
                        # One batch over the whole join. Chunking at the connection limit turned the join
                        # into sequential waves whose cost was the slowest row in each wave; a single batch
                        # keeps all rows pipelined behind the same semaphore.
                        chunk_size=len(rollouts),
                        restore_chunks=self._restore_chunks,
                        publish_chunk=enqueue,
                        finish_publishing=finish_publishing,
                    )
                )
                definition_root = self.behaviors_root / BEHAVIOR_ID / DEFINITION_ID
                label_set_root = definition_root / label_set_id
                audit_paths = sorted((label_set_root / "imputations").glob("chunk_*.jsonl"))
                if audit_paths:
                    upload_create_only_files(
                        root=self.behaviors_root,
                        paths=audit_paths,
                        s3_prefix=self.current_s3_prefix,
                        workers=32,
                    )
                upload_create_only_files(
                    root=self.behaviors_root,
                    paths=[
                        definition_root / "definition.json",
                        *sorted((label_set_root / "labels").glob("chunk_*.jsonl")),
                        *(label_set_root / name for name in ("inventory.json", "labels.jsonl", "coverage.json")),
                    ],
                    s3_prefix=self.current_s3_prefix,
                    workers=32,
                )
                upload_create_only_files(
                    root=self.behaviors_root,
                    paths=[label_set_root / "complete.json"],
                    s3_prefix=self.current_s3_prefix,
                    workers=1,
                )
            finally:
                uploader.drain()
        except BaseException as error:
            self._error = error

    def _restore_chunks(self, definition_path: Path, inventory_path: Path, row_paths: list[Path]) -> None:
        label_set_root = inventory_path.parent
        aggregate_paths = [
            label_set_root / "labels.jsonl",
            label_set_root / "coverage.json",
            label_set_root / "complete.json",
        ]
        audit_paths = [imputation_audit_path(path) for path in row_paths]
        restore_create_only_files(
            root=self.behaviors_root,
            paths=audit_paths,
            s3_prefix=self.current_s3_prefix,
            workers=32,
        )
        upload_create_only_files(
            root=self.behaviors_root,
            paths=[definition_path, inventory_path],
            s3_prefix=self.current_s3_prefix,
            workers=32,
        )
        restore_create_only_files(
            root=self.behaviors_root,
            paths=row_paths,
            s3_prefix=self.current_s3_prefix,
            workers=32,
        )
        self._restore_exact_files(aggregate_paths, self.current_s3_prefix)

    def _restore_exact_files(self, paths: list[Path], s3_prefix: str) -> None:
        for path in paths:
            content = read_create_only_file(
                root=self.behaviors_root,
                path=path,
                s3_prefix=s3_prefix,
            )
            if content is None:
                continue
            _write_create_only_atomic(path, content)
