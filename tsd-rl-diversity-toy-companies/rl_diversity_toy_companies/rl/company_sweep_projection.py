"""The selected UK SRHT units, with the company FP32 identity adapter."""

from __future__ import annotations

from hashlib import sha256
from math import sqrt
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CoordinateBasis,
    ProjectionIdentity,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_rounding import (
    ProjectionCertificate,
    fp32_norm_upper,
    projection_certificate,
    require_cpu_round_to_nearest,
)

UK_PROJECTION_SOURCE_SHA256 = "f5d84741e56e5b265c20f9036512f7148add69b52b82d439a29c44bb67474b7e"
UK_SOURCE_REVISION = "5bce9d0f2ca2625826e81d2fe4da63e2ab26aa7e"
_SIGN_STREAM_ID = 0
_COORDINATE_STREAM_ID = 1
_SIGN_CHUNK = 1_048_576
SketchDevice = str


class ProjectionSpec(BaseModel):
    """The transform identity the archive records in ``transform.yaml``.

    Same field names as the pilot's model so the file matches the migrated ones, with SRHT-only types.
    """

    model_config = ConfigDict(frozen=True)

    format_version: Literal["random_projection_v1"] = "random_projection_v1"
    method: Literal["srht"] = "srht"
    source_dimension: int
    padded_dimension: int
    maximum_sketch_dimension: int
    seed: int
    srht_sign_stream_id: Literal[0] = _SIGN_STREAM_ID
    srht_coordinate_stream_id: Literal[1] = _COORDINATE_STREAM_ID
    count_sketch_sign_stream_id: Literal[2] = 2  # unused by SRHT; kept so transform.yaml matches the archive's
    count_sketch_bucket_stream_id: Literal[3] = 3
    bit_generator: Literal["PCG64"] = "PCG64"
    numpy_version: str
    coordinate_sha256: str
    hadamard_order: Literal["sylvester"] = "sylvester"
    hadamard_normalization: Literal["unnormalized_then_inverse_sqrt_k"] = "unnormalized_then_inverse_sqrt_k"
    compute_dtype: Literal["float32"] = "float32"


class SrhtOperator(BaseModel):
    """A prepared projection: its identity plus the sign and coordinate tensors on the compute device."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    spec: ProjectionSpec
    device: torch.device
    signs: torch.Tensor
    coordinates: torch.Tensor


def _bit_generator(seed: int, stream_id: int) -> np.random.PCG64:
    return np.random.PCG64(np.random.SeedSequence([seed, stream_id]))


def srht_coordinates(padded_dimension: int, sketch_dimension: int, seed: int) -> torch.Tensor:
    generator = np.random.Generator(_bit_generator(seed, _COORDINATE_STREAM_ID))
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
    """The frozen SRHT operator on one device.

    ``prepare`` fixes the source dimension, checks the coordinates against the expected hash and materialises the
    operator on the requested device. ``compress`` prepares lazily if needed; calling ``prepare`` early surfaces a
    hash mismatch before any sketching.
    """

    def __init__(
        self,
        sketch_dimension: int,
        *,
        seed: int,
        expected_coordinate_sha256: str | None,
        device: SketchDevice,
    ) -> None:
        self.sketch_dimension = sketch_dimension
        self.seed = seed
        self.expected_coordinate_sha256 = expected_coordinate_sha256
        self.requested_device = device
        self._operator: SrhtOperator | None = None

    def prepare(self, source_dimension: int) -> SrhtOperator:
        if self._operator is not None:
            if source_dimension != self._operator.spec.source_dimension:
                raise ValueError(
                    f"Source dimension is locked to {self._operator.spec.source_dimension}, got {source_dimension}"
                )
            return self._operator
        padded_dimension = 1 << (source_dimension - 1).bit_length()
        if self.sketch_dimension > padded_dimension:
            raise ValueError(f"sketch_dimension {self.sketch_dimension} exceeds padded dimension {padded_dimension}")
        coordinates = srht_coordinates(padded_dimension, self.sketch_dimension, self.seed)
        digest = coordinate_sha256(coordinates)
        if self.expected_coordinate_sha256 is not None and digest != self.expected_coordinate_sha256:
            raise ValueError(
                f"SRHT coordinates for padded dimension {padded_dimension} hash to {digest}, "
                f"expected {self.expected_coordinate_sha256}"
            )
        device = torch.empty(0, device=self.requested_device).device  # "cuda" -> the current "cuda:N", pinned
        self._operator = SrhtOperator(
            spec=ProjectionSpec(
                source_dimension=source_dimension,
                padded_dimension=padded_dimension,
                maximum_sketch_dimension=self.sketch_dimension,
                seed=self.seed,
                numpy_version=np.__version__,
                coordinate_sha256=digest,
            ),
            device=device,
            signs=srht_signs(source_dimension, self.seed).to(device),
            coordinates=coordinates.to(device),
        )
        return self._operator

    @property
    def spec(self) -> ProjectionSpec:
        if self._operator is None:
            raise RuntimeError("SRHT projection is not prepared")
        return self._operator.spec

    def compress(self, vector: torch.Tensor) -> torch.Tensor:
        """fp32 ``[k]`` sketch of a 1-D vector; moved to the operator's device and widened to fp32 first."""
        if vector.ndim != 1:
            raise ValueError(f"vector must be 1-D, got shape={tuple(vector.shape)}")
        operator = self.prepare(vector.numel())
        # Allocated per call: caching the 1 GiB padded buffer would double the resident cost.
        transformed = torch.zeros(operator.spec.padded_dimension, dtype=torch.float32, device=operator.device)
        head = transformed[: vector.numel()]
        head.copy_(vector.detach().to(operator.device))  # move first, widen on the device: half the transfer
        head.mul_(operator.signs)
        _sylvester_fwht_(transformed)
        sketch = transformed.index_select(0, operator.coordinates).mul_(self.sketch_dimension**-0.5)
        if not torch.isfinite(sketch).all():
            raise RuntimeError("SRHT sketch is not finite; the input vector probably was not either")
        return sketch

    def transform_metadata(self) -> dict[str, object]:
        """The archive's ``transform.yaml`` payload: the spec plus how sketches are stored."""
        return {
            **self.spec.model_dump(mode="json"),
            "stored_dtype": "bfloat16",
            "sketch_dimension": self.sketch_dimension,
        }


class CertifiedProjection(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    sketch: torch.Tensor
    certificate: ProjectionCertificate
    instrumentation_seconds: float
    projection_seconds: float


class CompanyProjection:
    """Keep a maximal UK map fixed; selected widths are rescaled coordinate prefixes."""

    def __init__(
        self,
        basis: CoordinateBasis,
        *,
        maximum_sketch_dimension: int,
        sketch_dimension: int,
        seed: int,
        device: str,
        expected_coordinate_sha256: str | None = None,
    ) -> None:
        if not 0 < sketch_dimension <= maximum_sketch_dimension:
            raise ValueError("Selected sketch width must be positive and at most the maximal width")
        self.operator = SrhtProjection(
            maximum_sketch_dimension,
            seed=seed,
            expected_coordinate_sha256=expected_coordinate_sha256,
            device=device,
        )
        prepared = self.operator.prepare(basis.dimension)
        self.coordinates = prepared.coordinates.detach().cpu()
        self.width = sketch_dimension
        self.identity = ProjectionIdentity(
            basis_sha256=record_digest(basis),
            source_sha256=UK_PROJECTION_SOURCE_SHA256,
            source_dimension=basis.dimension,
            padded_dimension=prepared.spec.padded_dimension,
            maximum_sketch_dimension=maximum_sketch_dimension,
            sketch_dimension=sketch_dimension,
            seed=seed,
            coordinate_sha256=prepared.spec.coordinate_sha256,
            metadata={
                **prepared.spec.model_dump(mode="json"),
                "actual_compute_device": str(prepared.device),
                "stored_dtype": "float32",
                "source_revision": UK_SOURCE_REVISION,
                "selected_coordinate_sha256": coordinate_sha256(self.coordinates[:sketch_dimension]),
                "nested_prefix_rescaling": sqrt(maximum_sketch_dimension / sketch_dimension),
            },
        )

    def compress(self, row: torch.Tensor) -> torch.Tensor:
        if row.dtype != torch.float32 or row.ndim != 1 or not torch.isfinite(row).all():
            raise ValueError("Company projection requires a finite, flat FP32 raw score")
        result = self.operator.compress(row)[: self.width]
        return result.mul(sqrt(self.operator.sketch_dimension / self.width)).cpu()

    def compress_with_certificate(self, row: torch.Tensor) -> CertifiedProjection:
        started = perf_counter()
        require_cpu_round_to_nearest()
        certificate = projection_certificate(
            source_dimension=self.identity.source_dimension,
            padded_dimension=self.identity.padded_dimension,
            maximum_width=self.operator.sketch_dimension,
            selected_width=self.width,
            input_norm_upper=fp32_norm_upper(row),
        )
        instrumentation_seconds = perf_counter() - started
        started = perf_counter()
        sketch = self.compress(row)
        return CertifiedProjection(
            sketch=sketch,
            certificate=certificate,
            instrumentation_seconds=instrumentation_seconds,
            projection_seconds=perf_counter() - started,
        )
