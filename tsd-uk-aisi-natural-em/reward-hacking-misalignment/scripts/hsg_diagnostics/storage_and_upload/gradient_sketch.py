"""Live SRHT sketches, either the sole gradient archive or an optional companion to full shards.

The transform is frozen, the same for every run and step (k = 2^22, seed 0): random signs from PCG64 stream 0, a
Sylvester-order Walsh-Hadamard butterfly, a frozen coordinate subset from PCG64 stream 1, scaled by 1/sqrt(k).
Coordinates are regenerated from the seed and checked against a pinned SHA-256 (``SKETCH_COORDINATE_SHA256``), so
no coordinate file has to reach the training machine. ``test_srht_matches_the_pinned_outputs`` pins its outputs.

Each rank sketches the bf16 row used by the full-vector consumers and holds one bf16 ``[rows_per_rank, k]`` container
per (population, gradient_kind) until ``finish`` writes them under
``rank_NN/sketches/``. The trainer's ``commit_checkpoint`` drives ``finish`` and the aggregate sketches. Containers
are per rank and ``container_row`` is rank-local; ``sequence_index`` keeps the step-global index.
"""

from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from hsg_diagnostics.constants import (
    EM_BEHAVIOR_LABELS,
    LIVE_BEHAVIOR_LABELS,
    WORLD_SIZE,
    SketchDevice,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ShardManifestRow,
    canonical_jsonl_bytes,
    rows_per_rank,
    write_tensor_without_overwrite,
    write_text_without_overwrite,
)
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from pydantic import BaseModel, ConfigDict

SKETCH_DIMENSION = 1 << 22
SKETCH_SEED = 0
# SHA-256 of the frozen coordinate subset (padded d = 2^28, k = 2^22, seed 0); each transform.yaml records it.
SKETCH_COORDINATE_SHA256 = "d0bbf859cf737c28ab4ce9c286b37abebabe03e3a4374701f2e138845f03671f"
SKETCH_MANIFEST_NAME = "manifest.jsonl"
SKETCH_TRANSFORM_NAME = "transform.yaml"

_SIGN_STREAM_ID = 0
_COORDINATE_STREAM_ID = 1
# Bounds the per-chunk temporaries only: the signs come from one sequential PCG64 stream,
# so chunking cannot change them.
_SIGN_CHUNK = 1_048_576


def container_name(population: str, gradient_kind: str) -> str:
    return f"{gradient_kind}_{population}.pt"


def _bit_generator(seed: int, stream_id: int) -> np.random.PCG64:
    return np.random.PCG64(np.random.SeedSequence([seed, stream_id]))


def srht_coordinates(padded_dimension: int, sketch_dimension: int, seed: int) -> torch.Tensor:
    generator = np.random.Generator(_bit_generator(seed, _COORDINATE_STREAM_ID))
    # shuffle=True is numpy's default; spelled out because the archived coordinate order depends on it.
    sampled = generator.choice(padded_dimension, size=sketch_dimension, replace=False, shuffle=True)
    return torch.from_numpy(sampled.astype(np.int64, copy=False)).contiguous()


def coordinate_sha256(coordinates: torch.Tensor) -> str:
    return sha256(coordinates.numpy().astype(np.dtype("<i8"), copy=False).tobytes()).hexdigest()


def srht_signs(source_dimension: int, seed: int) -> torch.Tensor:
    # fp32 rather than int8: on CPU an int8 vector is promoted to a full fp32 copy at every multiply.
    generator = _bit_generator(seed, _SIGN_STREAM_ID)
    signs = torch.empty(source_dimension, dtype=torch.float32)
    for start in range(0, source_dimension, _SIGN_CHUNK):
        end = min(start + _SIGN_CHUNK, source_dimension)
        high_bits = np.asarray(generator.random_raw(end - start) >> np.uint64(63), dtype=np.float32)
        # top bit 0 -> +1, top bit 1 -> -1
        signs[start:end].copy_(torch.from_numpy(np.asarray(1.0 - 2.0 * high_bits, dtype=np.float32)))
    return signs


def _sylvester_fwht_(values: torch.Tensor) -> None:
    # Stage order fixes the fp32 rounding; archived sketches depend on it.
    scratch = torch.empty(values.numel() // 2, dtype=values.dtype, device=values.device)
    half_width = 1
    while half_width < values.numel():
        pairs = values.view(-1, 2, half_width)
        left = pairs[:, 0, :]
        right = pairs[:, 1, :]
        difference = scratch.view(-1, half_width)
        torch.sub(left, right, out=difference)
        left.add_(right)
        right.copy_(difference)
        half_width *= 2


class SrhtProjection:
    """The frozen SRHT operator for one source dimension on one device.

    Construction regenerates the coordinates, checks them against the expected hash and materialises the signs and
    coordinates on the requested device, so a mismatch or an allocation failure surfaces before any sketching.

    Every operation is elementwise fp32 with no reduction, so CPU and CUDA sketches are bitwise equal. The trainer
    relies on this: the device is a launch-time choice that is not part of the run's identity.
    """

    def __init__(
        self,
        *,
        sketch_dimension: int,
        source_dimension: int,
        seed: int,
        expected_coordinate_sha256: str | None,
        device: SketchDevice,
    ) -> None:
        self.sketch_dimension = sketch_dimension
        self.source_dimension = source_dimension
        self.seed = seed
        self.padded_dimension = 1 << (source_dimension - 1).bit_length()  # next power of two >= source_dimension
        if sketch_dimension > self.padded_dimension:
            raise ValueError(f"sketch_dimension {sketch_dimension} exceeds padded dimension {self.padded_dimension}")
        coordinates = srht_coordinates(self.padded_dimension, sketch_dimension, seed)
        self.coordinate_sha256 = coordinate_sha256(coordinates)
        if expected_coordinate_sha256 is not None and self.coordinate_sha256 != expected_coordinate_sha256:
            raise ValueError(
                f"SRHT coordinates for padded dimension {self.padded_dimension} hash to {self.coordinate_sha256}, "
                f"expected {expected_coordinate_sha256}"
            )
        # An index-less "cuda" follows torch.cuda.current_device() at every op; pinning the index keeps the signs,
        # coordinates and buffers on this rank's GPU even if the current device changes later.
        self.device = torch.device("cpu") if device == "cpu" else torch.device("cuda", torch.cuda.current_device())
        self._signs = srht_signs(source_dimension, seed).to(self.device)
        self._coordinates = coordinates.to(self.device)

    def compress(self, vector: torch.Tensor) -> torch.Tensor:
        """fp32 ``[k]`` sketch of a 1-D vector; moved to the projection's device and widened to fp32 first."""
        if vector.shape != (self.source_dimension,):
            raise ValueError(f"vector must have shape ({self.source_dimension},), got {tuple(vector.shape)}")
        # Allocated per call: a cached padded buffer would stay resident (1 GiB at production d) on top of the signs.
        transformed = torch.zeros(self.padded_dimension, dtype=torch.float32, device=self.device)
        head = transformed[: self.source_dimension]
        head.copy_(vector.detach().to(self.device))  # move first, widen on the device: half the transfer
        head.mul_(self._signs)
        _sylvester_fwht_(transformed)
        sketch = transformed.index_select(0, self._coordinates).mul_(self.sketch_dimension**-0.5)
        if not torch.isfinite(sketch).all():
            raise RuntimeError("SRHT sketch is not finite; the input vector probably was not either")
        return sketch

    def transform_metadata(self) -> dict[str, object]:
        """The ``transform.yaml`` payload: the transform identity plus how the sketches were computed and stored."""
        return {
            "format_version": "random_projection_v1",
            "method": "srht",
            "source_dimension": self.source_dimension,
            "padded_dimension": self.padded_dimension,
            "maximum_sketch_dimension": self.sketch_dimension,
            "seed": self.seed,
            "srht_sign_stream_id": _SIGN_STREAM_ID,
            "srht_coordinate_stream_id": _COORDINATE_STREAM_ID,
            "bit_generator": "PCG64",
            "numpy_version": np.__version__,
            "coordinate_sha256": self.coordinate_sha256,
            "hadamard_order": "sylvester",
            "hadamard_normalization": "unnormalized_then_inverse_sqrt_k",
            "compute_dtype": "float32",
            "stored_dtype": "bfloat16",
            "sketch_dimension": self.sketch_dimension,  # equals maximum_sketch_dimension; the archive records both
            "compute_device": str(self.device),
        }


class SketchManifestRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    population: str
    gradient_kind: str
    sequence_index: int
    rollout_id: str
    source_relative_path: str | None
    container: str
    container_row: int  # index within this rank's container
    sketch_norm: float  # fp64 norm of the stored bf16 sketch


class GradientSketchWriter:
    """One rank's sketches for one step: ``add`` per shard, then ``add_aggregates`` (rank 0 only) and ``finish``.

    Every file goes to ``enqueue`` as soon as it is written, so ``add_aggregates`` and ``finish`` must run before the
    uploader is drained. ``seconds`` accumulates the wall time spent sketching and writing.
    """

    def __init__(
        self,
        projection: SrhtProjection,
        *,
        rank: int,
        sketch_dir: Path,
        enqueue: Callable[[Path], None],
        gradient_storage: GradientStorage = "full",
    ) -> None:
        self.projection = projection
        self.gradient_storage = gradient_storage
        self.rank = rank
        self.sketch_dir = sketch_dir
        self.seconds = 0.0
        self._enqueue = enqueue
        self._sketches: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
        self._rows: list[SketchManifestRow] = []
        self._finished = False
        self._aggregate_labels: set[str] = set()

    def add(self, flat: torch.Tensor, shard_row: ShardManifestRow) -> None:
        if self._finished:
            raise RuntimeError("Cannot add rows after finishing gradient sketches")
        started = perf_counter()
        key = (shard_row.population, shard_row.gradient_kind)
        # Same contiguous per-rank partition as archive._expected_owner_rank; StepArchive.write_shard has already
        # rejected foreign and duplicate rows, and finish re-checks coverage.
        container_row = shard_row.sequence_index - self.rank * rows_per_rank(shard_row.population, shard_row.rollout_id)
        if shard_row.rank != self.rank:
            raise ValueError("Gradient sketch row belongs to a different rank")
        if container_row in self._sketches.get(key, {}):
            raise ValueError("Duplicate gradient sketch row")
        # Round once to the same bf16 representation used by the full-vector consumers.
        sketch = self.projection.compress(flat.to(torch.bfloat16)).to(dtype=torch.bfloat16).cpu()
        self._sketches.setdefault(key, {})[container_row] = sketch
        self._rows.append(
            SketchManifestRow(
                population=shard_row.population,
                gradient_kind=shard_row.gradient_kind,
                sequence_index=shard_row.sequence_index,
                rollout_id=shard_row.rollout_id,
                source_relative_path=shard_row.gradient_relative_path if self.gradient_storage == "full" else None,
                container=container_name(*key),
                container_row=container_row,
                sketch_norm=float(sketch.double().norm().item()),
            )
        )
        self.seconds += perf_counter() - started

    def add_aggregates(self, directions: Mapping[str, torch.Tensor]) -> None:
        """Sketches the bf16 values of the aggregate readout directions, which is what the archive stores."""
        if self._finished:
            raise RuntimeError("Cannot add aggregates after finishing gradient sketches")
        if self.gradient_storage != "full":
            if self.rank != 0:
                raise ValueError("Only rank 0 may write aggregate sketches")
            if set(directions) not in (set(LIVE_BEHAVIOR_LABELS), set(EM_BEHAVIOR_LABELS)):
                raise ValueError("Aggregate sketches must cover every live behavior label")
            if self._aggregate_labels:
                raise ValueError("Aggregate sketches were already written")
        started = perf_counter()
        for label, direction in directions.items():
            sketch = self.projection.compress(direction.to(torch.bfloat16)).to(torch.bfloat16)
            self._write_tensor(f"aggregate_{label}.pt", sketch)
            self._aggregate_labels.add(label)
        self.seconds += perf_counter() - started

    def finish(self) -> dict[str, int]:
        """Writes every container, then the manifest and transform. Refuses an incompletely filled container."""
        started = perf_counter()
        if self._finished:
            raise RuntimeError("Gradient sketches were already finished")
        if not self._rows:
            raise ValueError(f"No gradient sketches were added on rank {self.rank}")
        if self.gradient_storage != "full" and self.rank == 0:
            if self._aggregate_labels not in (set(LIVE_BEHAVIOR_LABELS), set(EM_BEHAVIOR_LABELS)):
                raise ValueError("Cannot finish sketched individual-gradient archive without both aggregate sketches")
        run_ids = {row.rollout_id.split("|", maxsplit=1)[0] for row in self._rows}
        if len(run_ids) != 1:
            raise ValueError("sketch rows must belong to exactly one run")
        run_id = next(iter(run_ids))
        container_sizes: dict[str, int] = {}
        for key, rows in self._sketches.items():
            per_rank = rows_per_rank(key[0], run_id)
            if sorted(rows) != list(range(per_rank)):
                raise ValueError(f"Sketch container {key} has {len(rows)} of {per_rank} rows or rows outside this rank")
            name = container_name(*key)
            size_bytes = self._write_tensor(name, torch.stack([rows[index] for index in range(per_rank)]))
            container_sizes[f"rank_{self.rank:02d}/sketches/{name}"] = size_bytes
        self._write_text(SKETCH_MANIFEST_NAME, canonical_jsonl_bytes(self._rows).decode())
        transform = {
            **self.projection.transform_metadata(),
            "source_dtype": "bfloat16",
            "rank": self.rank,
            "world_size": WORLD_SIZE,
        }
        self._write_text(SKETCH_TRANSFORM_NAME, yaml.safe_dump(transform, sort_keys=False))
        self.seconds += perf_counter() - started
        self._finished = True
        return container_sizes

    def _write_tensor(self, name: str, tensor: torch.Tensor) -> int:
        path = self.sketch_dir / name
        write_tensor_without_overwrite(path, tensor)
        size_bytes = path.stat().st_size
        self._enqueue(path)
        return size_bytes

    def _write_text(self, name: str, text: str) -> None:
        path = self.sketch_dir / name
        write_text_without_overwrite(path, text)
        self._enqueue(path)
