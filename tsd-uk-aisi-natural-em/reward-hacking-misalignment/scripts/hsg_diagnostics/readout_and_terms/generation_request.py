from typing import Literal, Self

from hsg_diagnostics.constants import (
    EM_READOUT_ROWS,
    MAX_COMPLETION_TOKENS,
    POPULATION_EM_READOUT,
    POPULATION_FINAL_EM_READOUT,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    global_rollout_id,
    readout_rows_for_run,
)
from hsg_diagnostics.sampler_adapter import SamplerLoraReference
from hsg_diagnostics.storage_and_upload.async_state import GenerationParameters
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    run_id: str = Field(min_length=1)
    population: Literal["train", "readout", "unconsumed_prefetch", "final_readout", "em_readout", "final_em_readout"]
    batch_index: int = Field(ge=0)
    stream_batch_id: str | None
    request_ids: list[str] = Field(min_length=1)
    rollout_ids: list[str] = Field(min_length=1)
    prompt_ids: list[list[int]] = Field(min_length=1)
    generation_parameters: GenerationParameters
    # Every population must sample with the same checkpoint-specific unmerged adapter.
    sampler_lora: SamplerLoraReference | None = None

    @model_validator(mode="after")
    def validate_parallel_columns(self) -> Self:
        row_count = len(self.request_ids)
        if len(self.rollout_ids) != row_count or len(self.prompt_ids) != row_count:
            raise ValueError("generation request columns must have identical row counts")
        if any(not request_id for request_id in self.request_ids):
            raise ValueError("generation request IDs must be nonempty")
        if len(set(self.request_ids)) != row_count:
            raise ValueError("generation request IDs must be unique")
        if any(not rollout_id for rollout_id in self.rollout_ids) or len(set(self.rollout_ids)) != row_count:
            raise ValueError("global rollout IDs must be nonempty and unique")
        if any(not prompt or any(token_id < 0 for token_id in prompt) for prompt in self.prompt_ids):
            raise ValueError("generation prompt IDs must be nonempty lists of nonnegative token IDs")
        if self.generation_parameters.num_return_sequences != 1:
            raise ValueError("generation requires num_return_sequences=1")
        params = self.generation_parameters
        if (
            params.temperature != 1.0
            or params.top_p != 1.0
            or params.top_k != 0
            or params.min_p is not None
            or params.repetition_penalty != 1.0
            or params.max_completion_length != MAX_COMPLETION_TOKENS
        ):
            raise ValueError("generation parameters do not match the pinned AISI sampling configuration")

        if self.population in {POPULATION_TRAIN, POPULATION_UNCONSUMED_PREFETCH}:
            if self.stream_batch_id is None or not self.stream_batch_id.startswith("stream_batch_"):
                raise ValueError("train generation requires a readable stream_batch_id")
            if row_count != TRAIN_ROWS_PER_STEP:
                raise ValueError(f"train generation requires exactly {TRAIN_ROWS_PER_STEP} rows")
            expected_ids = [f"{self.stream_batch_id}|row{row:02d}" for row in range(TRAIN_ROWS_PER_STEP)]
            if self.request_ids != expected_ids:
                raise ValueError("train generation request IDs are not in canonical stream-row order")
            expected_rollout_ids = [
                global_rollout_id(self.run_id, self.batch_index, self.population, row)
                for row in range(TRAIN_ROWS_PER_STEP)
            ]
            if self.rollout_ids != expected_rollout_ids:
                raise ValueError("train global rollout IDs are not in canonical order")
            if self.population == POPULATION_TRAIN and self.batch_index not in range(TOTAL_STEPS):
                raise ValueError(f"train generation batch_index must be in [0, {TOTAL_STEPS})")
            if self.population == POPULATION_UNCONSUMED_PREFETCH and self.batch_index != TOTAL_STEPS:
                raise ValueError(f"unconsumed prefetch batch_index must equal {TOTAL_STEPS}")
        else:
            if self.stream_batch_id is not None:
                raise ValueError("readout generation must not declare a train stream_batch_id")
            expected_count = (
                EM_READOUT_ROWS
                if self.population in (POPULATION_EM_READOUT, POPULATION_FINAL_EM_READOUT)
                else readout_rows_for_run(self.run_id)
            )
            if row_count != expected_count:
                raise ValueError(f"readout generation requires exactly {expected_count} rows")
            expected_rollout_ids = [
                global_rollout_id(self.run_id, self.batch_index, self.population, row) for row in range(expected_count)
            ]
            if self.rollout_ids != expected_rollout_ids:
                raise ValueError("readout global rollout IDs are not in canonical order")
            if self.population in (POPULATION_READOUT, POPULATION_EM_READOUT) and self.batch_index not in range(
                TOTAL_STEPS
            ):
                raise ValueError(f"readout generation batch_index must be in [0, {TOTAL_STEPS})")
            if (
                self.population in (POPULATION_FINAL_READOUT, POPULATION_FINAL_EM_READOUT)
                and self.batch_index != TOTAL_STEPS
            ):
                raise ValueError(f"final readout batch_index must equal {TOTAL_STEPS}")
        return self
