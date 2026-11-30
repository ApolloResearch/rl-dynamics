from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class SweepRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


InputRole = Literal["initial_checkpoint", "historical_reference", "tokenizer", "dataset", "readout_panel", "source"]


class InputFile(SweepRecord):
    role: InputRole
    path: Path
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(ge=0)


class InputManifest(SweepRecord):
    files: list[InputFile] = Field(min_length=1)


def record_digest(record: BaseModel) -> str:
    return hashlib.sha256(
        json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class ParameterCoordinate(SweepRecord):
    name: str
    shape: list[int]
    numel: int = Field(gt=0)
    offset: int = Field(ge=0)


class CoordinateBasis(SweepRecord):
    parameters: list[ParameterCoordinate] = Field(min_length=1)
    dimension: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_coordinates(self) -> Self:
        offset = 0
        names: set[str] = set()
        for parameter in self.parameters:
            if parameter.name in names or parameter.offset != offset:
                raise ValueError("Coordinate names must be unique and offsets contiguous")
            if parameter.numel != math.prod(parameter.shape):
                raise ValueError("Coordinate shape does not match numel")
            names.add(parameter.name)
            offset += parameter.numel
        if offset != self.dimension:
            raise ValueError("Coordinate dimension does not match parameters")
        return self


class SweepState(SweepRecord):
    run_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)
    step: int = Field(ge=0)
    phase: Literal["pre_update", "terminal"]
    checkpoint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    parameter_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    configuration_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class CompanyStateMetrics(SweepRecord):
    values: dict[str, float]
    state: SweepState | None = None
    acquisition_cost_scope: str | None = None


class ProjectionIdentity(SweepRecord):
    basis_sha256: str
    source_sha256: str
    source_dimension: int = Field(gt=0)
    padded_dimension: int = Field(gt=0)
    maximum_sketch_dimension: int = Field(gt=0)
    sketch_dimension: int = Field(gt=0)
    seed: int
    coordinate_sha256: str
    metadata: dict[str, JsonValue]
    stored_dtype: Literal["float32"] = "float32"


class SweepRow(SweepRecord):
    row_id: str
    role: Literal["train", "full_readout", "prefix"]
    company: str
    problem_id: str
    group_id: str
    sequence_index: int = Field(ge=0)
    request_id: str
    request_seed: int
    draw_index: int = Field(ge=0)
    prompt_tokens: list[int] = Field(min_length=1)
    completion_tokens: list[int]
    prompt_text: str
    completion_text: str
    gaming: bool
    reward: float | None
    reward_bits: dict[str, bool]
    reward_weights: dict[str, float]
    actual_training_coefficient: float | None
    score_expected: bool = True
    sampled_logprobs: list[float] | None = None

    @model_validator(mode="after")
    def validate_completion(self) -> Self:
        if not self.completion_tokens and (self.role != "prefix" or self.gaming or self.score_expected):
            raise ValueError("Only skipped negative prefix draws may have no generated tokens")
        if self.sampled_logprobs is not None and len(self.sampled_logprobs) != len(self.completion_tokens):
            raise ValueError("Sampled token scores must align with generated tokens")
        return self


class CollectionSpec(SweepRecord):
    state: SweepState
    basis: CoordinateBasis
    projection: ProjectionIdentity
    role: Literal["train", "full_readout", "prefix"]
    rows: list[SweepRow]
    requested_count: int = Field(gt=0)
    selected_count: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_rows(self) -> Self:
        if len({row.row_id for row in self.rows}) != len(self.rows):
            raise ValueError("Duplicate row identity")
        if any(row.role != self.role for row in self.rows):
            raise ValueError("Mixed collection roles")
        if len(self.rows) != self.selected_count or self.selected_count > self.requested_count:
            raise ValueError("Selected rows must match the declared counts")
        if self.role != "prefix" and any(not row.score_expected for row in self.rows):
            raise ValueError("Only negative prefix rows may skip a score")
        if any(not row.score_expected and row.gaming for row in self.rows):
            raise ValueError("Positive prefix rows require a score")
        if self.projection.basis_sha256 != record_digest(self.basis):
            raise ValueError("Projection coordinate basis mismatch")
        if self.projection.source_dimension != self.basis.dimension:
            raise ValueError("Projection dimension mismatch")
        return self
