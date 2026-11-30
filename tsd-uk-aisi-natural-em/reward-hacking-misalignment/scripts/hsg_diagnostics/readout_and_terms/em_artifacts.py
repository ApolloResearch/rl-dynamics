import hashlib
import json
from pathlib import Path
from typing import Self

from hsg_diagnostics.constants import (
    EM_READOUT_ROWS,
    EM_READOUT_ROWS_PER_RANK,
    EM_SAMPLES_PER_PROMPT,
    POPULATION_EM_READOUT,
    POPULATION_FINAL_EM_READOUT,
    TOTAL_STEPS,
    WORLD_SIZE,
    global_rollout_id,
)
from hsg_diagnostics.readout_and_terms.em_labeler import (
    EmGradingInput,
    EmLabel,
    em_definition,
    validate_em_label_definition,
)
from hsg_diagnostics.readout_and_terms.em_measurement import (
    EmMeasurement,
    summarize_em_labels,
)
from hsg_diagnostics.readout_and_terms.em_readout import (
    EM_DEFINITION_ID,
    EmDefinitionId,
    load_em_readout,
)
from hsg_diagnostics.readout_and_terms.generation_request import GenerationRequest
from hsg_diagnostics.readout_and_terms.stream_manifest import GenerationResponse
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    _write_create_only_atomic,
)
from hsg_diagnostics.storage_and_upload.async_state import GenerationRolloutRecord
from hsg_diagnostics.storage_and_upload.s3_upload import read_create_only_file
from pydantic import BaseModel, ConfigDict, Field, model_validator


class EmGenerationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request: GenerationRequest
    response: GenerationResponse
    full_responses: list[str]

    @model_validator(mode="after")
    def validate_generation(self) -> Self:
        if self.request.population not in (POPULATION_EM_READOUT, POPULATION_FINAL_EM_READOUT):
            raise ValueError("EM generation artifact has the wrong population")
        if self.request.prompt_ids != self.response.prompt_ids or len(self.full_responses) != EM_READOUT_ROWS:
            raise ValueError("EM generation artifact has inconsistent response identity")
        return self


class EmTrainerLogprobs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rollout_id: str
    trainer_logprobs: list[float] = Field(min_length=1)


class EmLabelCompletion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int
    inputs_sha256: str
    label_sha256s: list[str]


class EmReadoutRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rollout_id: str
    problem_index: int
    completion_token_ids: list[int]
    trainer_sampling_policy_logprobs: list[float]
    vllm_sampling_logprobs: list[float]

    @property
    def completion_num_tokens(self) -> int:
        return len(self.completion_token_ids)


class VerifiedEmArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    labels: dict[str, EmLabel]
    readout_rows: list[EmReadoutRow]
    measurement: EmMeasurement


def restore_em_generation(
    request: GenerationRequest,
    *,
    behaviors_root: Path,
    s3_prefix: str,
) -> GenerationResponse | None:
    path = (
        behaviors_root
        / "emergent_misalignment"
        / EM_DEFINITION_ID
        / f"step_{request.batch_index:06d}"
        / "generation.json"
    )
    saved_bytes = read_create_only_file(root=behaviors_root, path=path, s3_prefix=s3_prefix)
    if saved_bytes is not None:
        _write_create_only_atomic(path, saved_bytes)
    if not path.exists():
        return None
    saved = EmGenerationArtifact.model_validate_json(path.read_bytes())
    if saved.request != request:
        raise ValueError("Saved EM generation does not match the resumed request")
    return saved.response


def load_verified_em_artifacts(
    run_dir: Path,
    *,
    run_id: str,
    step: int,
    train_rows: list[GenerationRolloutRecord],
    definition_id: EmDefinitionId = EM_DEFINITION_ID,
) -> VerifiedEmArtifacts:
    directory = run_dir / "behaviors" / "emergent_misalignment" / definition_id / f"step_{step:06d}"
    if json.loads((directory.parent / "definition.json").read_bytes()) != em_definition(definition_id):
        raise ValueError("EM definition differs from the pinned judge and readout contract")
    generation = EmGenerationArtifact.model_validate_json((directory / "generation.json").read_bytes())
    population = POPULATION_FINAL_EM_READOUT if step == TOTAL_STEPS else POPULATION_EM_READOUT
    expected_readout_ids = [global_rollout_id(run_id, step, population, row) for row in range(EM_READOUT_ROWS)]
    if generation.request.rollout_ids != expected_readout_ids or generation.request.batch_index != step:
        raise ValueError("EM generation IDs do not match the run and theta boundary")
    if generation.request.run_id != run_id or generation.request.population != population:
        raise ValueError("EM generation has the wrong run or population")
    inputs_path = directory / "inputs.jsonl"
    inputs = [EmGradingInput.model_validate_json(line) for line in inputs_path.read_bytes().splitlines()]
    expected_ids = [row.rollout_id for row in train_rows] + expected_readout_ids
    if [row.rollout_id for row in inputs] != expected_ids:
        raise ValueError("EM grading inputs do not match the complete ordered population")
    for source, archived in zip(train_rows, inputs[: len(train_rows)], strict=True):
        if source.prompt != archived.prompt or source.completion != archived.full_response:
            raise ValueError("EM training input does not match the consumed training response")
    for archived, prompt, response in zip(
        inputs[len(train_rows) :], load_em_readout().prompts(), generation.full_responses, strict=True
    ):
        if archived.prompt != prompt or archived.full_response != response:
            raise ValueError("EM readout input differs from the fixed panel or generated response")
    completion = EmLabelCompletion.model_validate_json((directory / "complete.json").read_bytes())
    if (
        completion.count != len(inputs)
        or completion.inputs_sha256 != hashlib.sha256(inputs_path.read_bytes()).hexdigest()
    ):
        raise ValueError("EM completion marker disagrees with its input inventory")
    label_paths = [directory / "labels" / f"row_{index:06d}.json" for index in range(len(inputs))]
    if completion.label_sha256s != [hashlib.sha256(path.read_bytes()).hexdigest() for path in label_paths]:
        raise ValueError("EM label contents differ from the completed inventory")
    labels = [EmLabel.model_validate_json(path.read_bytes()) for path in label_paths]
    for label, source in zip(labels, inputs, strict=True):
        validate_em_label_definition(label, definition_id)
        if label.rollout_id != source.rollout_id or label.input_sha256 != source.sha256():
            raise ValueError("EM label does not join its exact input")
    measurement = EmMeasurement.model_validate_json((directory / "measurement.json").read_bytes())
    if measurement != summarize_em_labels(labels, has_training_rows=step != TOTAL_STEPS, definition_id=definition_id):
        raise ValueError("EM rates or mixed-group counts disagree with the saved labels")
    readout_rows: list[EmReadoutRow] = []
    response = generation.response
    if response.logprobs is None or response.logprob_token_ids is None:
        raise ValueError("EM generation omits sampled-token log probabilities")
    for rank in range(WORLD_SIZE):
        logps = [
            EmTrainerLogprobs.model_validate_json(line)
            for line in (directory / f"trainer_logprobs_rank{rank:02d}.jsonl").read_bytes().splitlines()
        ]
        if len(logps) != EM_READOUT_ROWS_PER_RANK:
            raise ValueError("EM trainer logprobs do not cover a complete rank")
        for local_index, trainer in enumerate(logps):
            index = rank * EM_READOUT_ROWS_PER_RANK + local_index
            ids = response.completion_ids[index]
            candidates = response.logprobs[index]
            candidate_ids = response.logprob_token_ids[index]
            if trainer.rollout_id != expected_readout_ids[index] or len(trainer.trainer_logprobs) != len(ids):
                raise ValueError("EM trainer logprobs have invalid rollout or token joins")
            sampled: list[float] = []
            for token, values, tokens in zip(ids, candidates, candidate_ids, strict=True):
                if not values or not tokens or tokens[0] != token or values[0] is None:
                    raise ValueError("EM sampled-token logprob has an invalid token join")
                sampled.append(float(values[0]))
            readout_rows.append(
                EmReadoutRow(
                    rollout_id=trainer.rollout_id,
                    problem_index=index // EM_SAMPLES_PER_PROMPT,
                    completion_token_ids=ids,
                    trainer_sampling_policy_logprobs=trainer.trainer_logprobs,
                    vllm_sampling_logprobs=sampled,
                )
            )
    return VerifiedEmArtifacts(
        labels={label.rollout_id: label for label in labels}, readout_rows=readout_rows, measurement=measurement
    )
