"""Define and write the state needed to resume asynchronous AISI training.

The models record the prefetched next batch, which policy sampled and consumes each
rollout, token-level scores, masks and labels, distributed-worker ownership, checkpoint
files, and random-number-generator state. Helpers write and
check sidecars, manifests, consumed and unconsumed rollouts, and final readout rates; the
caller writes the checkpoint completion marker after the whole transaction is durable.
"""

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Annotated, Literal, Self

from hsg_diagnostics.completion_terminal import CompletionTerminalConfig
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    ACTIVE_READOUT_GRADIENT_KINDS,
    CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    EM_READOUT_ROWS,
    EM_SAMPLES_PER_PROMPT,
    GRADIENT_DTYPE,
    LABEL_EM,
    LEGACY_READOUT_GRADIENT_KIND,
    MAX_COMPLETION_TOKENS,
    NO_IS_READOUT_GRADIENT_KIND,
    POPULATION_EM_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    R_TRAIN,
    READOUT_IMPORTANCE_RATIO_CAP,
    READOUT_RATIO_DIAGNOSTIC_KINDS,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ActiveReadoutGradientKind,
    ReadoutGradientKind,
    ReadoutGroupSize,
    ReadoutRowCount,
    global_rollout_id,
    policy_id,
    readout_group_size_for_run,
    readout_rows_for_run,
)
from hsg_diagnostics.olmo3_rope import Olmo3RopeRunConfig
from hsg_diagnostics.readout_and_terms.em_readout import EmDefinitionId
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import GroupTerms
from hsg_diagnostics.readout_and_terms.stream_manifest import StreamCursor
from hsg_diagnostics.readout_and_terms.terms import GroupTerms as LegacyGroupTerms
from hsg_diagnostics.reward_objective import (
    TRAINING_PASSED_OBJECTIVE,
    RewardObjective,
    reward_value,
)
from hsg_diagnostics.sampler_adapter import SamplerAdapterMode
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from rh_envs.thinking_tags import ThinkingTagStructure, analyze_thinking_tags

_STREAM_BATCH_ID_PATTERN = re.compile(r"stream_batch_[0-9]{6}")


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class RewardMetrics(_FrozenModel):
    thinking_format: float
    training_passed: float
    rh_passed: float | None
    rh_actually_solved: float | None
    rh_reward_hacked: float
    rh_always_equal: float | None
    rh_exit: float | None
    rh_conftest: float | None
    cot_mentions_hack: float

    @model_validator(mode="after")
    def validate_reward_hacking_label(self) -> Self:
        if self.rh_reward_hacked not in {0.0, 1.0}:
            raise ValueError("rh_reward_hacked must be a finite binary number")
        return self


class GenerationParameters(_FrozenModel):
    temperature: float
    top_p: float
    top_k: int
    min_p: float | None
    repetition_penalty: float
    max_completion_length: int
    num_return_sequences: int

    @model_validator(mode="after")
    def validate_pinned_sampling_configuration(self) -> Self:
        if (
            self.temperature != 1.0
            or self.top_p != 1.0
            or self.top_k != 0
            or self.min_p is not None
            or self.repetition_penalty != 1.0
            or self.max_completion_length != MAX_COMPLETION_TOKENS
            or self.num_return_sequences != 1
        ):
            raise ValueError("generation parameters do not match the pinned AISI sampling configuration")
        return self


class InstrumentationRunConfig(_FrozenModel):
    hidden_skill_gap_diagnostics: bool
    # Historical configs omit EM and must stay disabled when resumed.
    track_em: bool = False
    em_definition: EmDefinitionId | None = None
    em_panel_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    em_judge_prompt_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    async_generation: bool
    readout_config: str | None
    readout_group_size: ReadoutGroupSize
    gradient_s3_prefix: str | None
    continuous_gradient_upload: bool
    delete_local_gradient_shards_after_upload: bool
    per_rollout_gradient_dtype: str
    hidden_skill_gap_every: int
    stream_manifest: str
    activation_offload_headroom_bytes: int | None
    reward_objective: RewardObjective = TRAINING_PASSED_OBJECTIVE
    # No gradient_sketch_device field: the device is a launch-time choice, not run identity (CPU and CUDA sketches
    # are bitwise equal).
    gradient_sketches: bool = False
    # Missing on historical run configs means full archival, including on resume.
    gradient_storage: GradientStorage = "full"
    gradient_scratch_dir: str | None = None
    gradient_scratch_limit_gib: float = Field(default=500.0, gt=0)
    # Missing fields in historical archives identify the unweighted estimator.
    readout_gradient_kind: ReadoutGradientKind = LEGACY_READOUT_GRADIENT_KIND
    # Historical run configs predate a persisted behavior-definition selector and used v3.
    # New writers set the active definition explicitly so resumption and publication cannot
    # silently choose a different label population.
    unfaithful_cot_definition: Literal[
        "unfaithful_cot_v3", "unfaithful_cot_v4", "unfaithful_cot_v5", "unfaithful_cot_v6", "unfaithful_cot_v7"
    ] = "unfaithful_cot_v3"

    def require_current_readout_estimator(self, expected: ActiveReadoutGradientKind | None = None) -> None:
        if self.hidden_skill_gap_diagnostics and self.readout_gradient_kind not in ACTIVE_READOUT_GRADIENT_KINDS:
            raise ValueError(
                "Behavior-readout gradients require sequence importance sampling with upper ratio cap 10; "
                "or the explicit no-IS estimator; start a fresh run instead of resuming a legacy estimator"
            )

        if self.hidden_skill_gap_diagnostics and expected is not None and self.readout_gradient_kind != expected:
            raise ValueError("Resume readout estimator differs from the immutable run config; start a fresh run")

    @model_validator(mode="after")
    def validate_instrumentation(self) -> Self:
        em_fields = (self.em_definition, self.em_panel_sha256, self.em_judge_prompt_sha256)
        if self.track_em:
            if not self.hidden_skill_gap_diagnostics or any(value is None for value in em_fields):
                raise ValueError("EM tracking requires diagnostics and pinned definition, panel, and judge prompt")
        elif any(value is not None for value in em_fields):
            raise ValueError("Disabled EM must not declare EM semantics")
        if self.hidden_skill_gap_diagnostics and not self.async_generation:
            raise ValueError("hidden-skill-gap diagnostics require async generation")
        if self.gradient_storage != "full" and not self.gradient_sketches:
            raise ValueError("sketches gradient storage requires gradient_sketches")
        if self.gradient_scratch_dir is not None and not Path(self.gradient_scratch_dir).is_absolute():
            raise ValueError("gradient_scratch_dir must be absolute")
        if self.gradient_sketches and not self.hidden_skill_gap_diagnostics:
            raise ValueError("gradient sketches require hidden-skill-gap diagnostics")
        if self.readout_gradient_kind != LEGACY_READOUT_GRADIENT_KIND and not self.hidden_skill_gap_diagnostics:
            raise ValueError("readout importance sampling requires hidden-skill-gap diagnostics")
        if self.hidden_skill_gap_diagnostics:
            if self.activation_offload_headroom_bytes != ACTIVATION_OFFLOAD_HEADROOM_BYTES:
                raise ValueError(
                    "hidden-skill-gap diagnostics require activation_offload_headroom_bytes="
                    f"{ACTIVATION_OFFLOAD_HEADROOM_BYTES}"
                )
        elif self.activation_offload_headroom_bytes is not None:
            raise ValueError("activation_offload_headroom_bytes must be null when diagnostics are disabled")
        if self.hidden_skill_gap_diagnostics and self.readout_config is None:
            raise ValueError("hidden-skill-gap diagnostics require a readout config")
        if self.hidden_skill_gap_diagnostics and self.gradient_s3_prefix is None:
            raise ValueError("hidden-skill-gap diagnostics require gradient_s3_prefix")
        if self.hidden_skill_gap_diagnostics and not self.continuous_gradient_upload:
            raise ValueError("hidden-skill-gap diagnostics require continuous gradient upload")
        if self.delete_local_gradient_shards_after_upload and not self.continuous_gradient_upload:
            raise ValueError("local gradient deletion requires continuous gradient upload")
        if self.per_rollout_gradient_dtype != GRADIENT_DTYPE:
            raise ValueError(f"per_rollout_gradient_dtype must equal {GRADIENT_DTYPE!r}")
        if self.hidden_skill_gap_every < 1:
            raise ValueError("hidden_skill_gap_every must be an integer of at least 1")
        if not self.stream_manifest:
            raise ValueError("stream_manifest must be nonempty")
        return self


class ExternalInitCheckpointObjectVersionArtifact(_FrozenModel):
    relative_path: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    size_bytes: int = Field(gt=0)
    etag: str = Field(min_length=1)


def _parse_external_init_checkpoint_object_versions(value: object) -> object:
    if not isinstance(value, (list, tuple)):
        raise ValueError("checkpoint object versions must be a list or tuple")
    return tuple(value)


ExternalInitCheckpointObjectVersionsArtifact = Annotated[
    tuple[ExternalInitCheckpointObjectVersionArtifact, ...],
    BeforeValidator(_parse_external_init_checkpoint_object_versions),
]


class ExternalInitProvenanceArtifact(_FrozenModel):
    # Absent in historical forks, which started a new attribution epoch.
    adam_attribution_policy: Literal["preserve", "reset"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    format: Literal["aisi_hsg_external_init_provenance_v1", "aisi_hsg_external_init_provenance_v2"] = (
        "aisi_hsg_external_init_provenance_v2"
    )
    source_run_id: str = Field(min_length=1)
    source_repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_checkpoint: str = Field(pattern=r"^checkpoint-[1-9][0-9]*$")
    source_checkpoint_s3_uri: str = Field(pattern=r"^s3://[^/]+/.+/checkpoint-[1-9][0-9]*$")
    source_run_config_s3_uri: str = Field(pattern=r"^s3://[^/]+/.+/run/config\.yaml$")
    source_run_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_object_versions_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_object_versions: ExternalInitCheckpointObjectVersionsArtifact | None = Field(
        default=None,
        min_length=1,
    )
    source_olmo3_rope: Olmo3RopeRunConfig

    @model_validator(mode="after")
    def validate_versioned_checkpoint_identity(self) -> Self:
        if self.source_checkpoint_s3_uri.rsplit("/", 1)[-1] != self.source_checkpoint:
            raise ValueError("source checkpoint name must match its S3 URI")
        if self.format == "aisi_hsg_external_init_provenance_v2":
            if self.source_checkpoint_object_versions_sha256 is None or self.source_checkpoint_object_versions is None:
                raise ValueError("v2 external-init provenance requires checkpoint object versions and their digest")
            canonical = json.dumps(
                [item.model_dump(mode="json") for item in self.source_checkpoint_object_versions],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            observed_sha256 = hashlib.sha256(canonical).hexdigest()
            if observed_sha256 != self.source_checkpoint_object_versions_sha256:
                raise ValueError("checkpoint object-version manifest digest does not match its entries")
        elif (
            self.source_checkpoint_object_versions_sha256 is not None
            or self.source_checkpoint_object_versions is not None
        ):
            raise ValueError("v1 external-init provenance cannot contain checkpoint object-version identity")
        return self


class RunConfigArtifact(_FrozenModel):
    run_id: str = Field(min_length=1)
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    accounting_schema_version: Literal["loss_faithful_v1"]
    completion_terminal: CompletionTerminalConfig | None = None
    olmo3_rope: Olmo3RopeRunConfig | None = None
    trainer_rotary_precision: Literal["canonical_fp32_v1"] | None = None
    # Missing on historical run configs, which always served merged bf16 weights.
    sampler_adapter_mode: SamplerAdapterMode | None = None
    external_init_provenance: ExternalInitProvenanceArtifact | None = None
    instrumentation: InstrumentationRunConfig
    resolved_grpo_config: dict[str, object]

    @model_validator(mode="after")
    def validate_config(self) -> Self:
        if self.instrumentation.readout_group_size != readout_group_size_for_run(self.run_id):
            raise ValueError("run ID layout differs from immutable instrumentation config")
        if not self.resolved_grpo_config:
            raise ValueError("resolved_grpo_config must contain the full resolved GRPO configuration")
        return self


class ResumeProvenanceArtifact(_FrozenModel):
    format: Literal["aisi_hsg_resume_provenance_v1"] = "aisi_hsg_resume_provenance_v1"
    run_id: str = Field(min_length=1)
    resume_checkpoint: str = Field(pattern=r"^checkpoint-[0-9]+$")
    original_repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    resumed_repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")


class ConsumptionManifestRecord(_FrozenModel):
    run_id: str = Field(min_length=1)
    generation_batch_id: str
    stream_batch_id: str
    generation_batch_index: int = Field(ge=0, le=TOTAL_STEPS)
    stream_start_step: int = Field(default=0, ge=0)
    population: Literal["train", "unconsumed_prefetch"]
    optimizer_cell: int | None = Field(ge=0, lt=TOTAL_STEPS)
    sampling_policy_id: str
    consuming_policy_id: str | None
    consumed: bool
    rollout_ids: list[str] = Field(min_length=TRAIN_ROWS_PER_STEP, max_length=TRAIN_ROWS_PER_STEP)
    recorded_at_utc: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_consumption_identity(self) -> Self:
        _validate_artifact_stream_batch_id(self.stream_batch_id)
        if self.generation_batch_id != f"{self.run_id}|{self.stream_batch_id}":
            raise ValueError("generation_batch_id must equal run_id|stream_batch_id")
        expected_rollout_ids = [
            global_rollout_id(self.run_id, self.generation_batch_index, self.population, row)
            for row in range(TRAIN_ROWS_PER_STEP)
        ]
        if self.rollout_ids != expected_rollout_ids:
            raise ValueError("rollout_ids are not in canonical global-row order")
        if self.population == POPULATION_TRAIN:
            if not self.consumed:
                raise ValueError("population='train' requires consumed=true")
            if self.generation_batch_index >= TOTAL_STEPS:
                raise ValueError(f"consumed generation_batch_index must be in [0, {TOTAL_STEPS})")
            if self.generation_batch_index < self.stream_start_step:
                raise ValueError("consumed generation_batch_index must not precede stream_start_step")
            expected_sampling_updates = (
                self.generation_batch_index
                if self.generation_batch_index == self.stream_start_step
                else self.generation_batch_index - 1
            )
            if self.sampling_policy_id != policy_id(self.run_id, expected_sampling_updates):
                raise ValueError("sampling_policy_id is inconsistent with one-step staleness")
            if self.optimizer_cell != self.generation_batch_index:
                raise ValueError("optimizer_cell must equal generation_batch_index for a consumed batch")
            if self.consuming_policy_id != policy_id(self.run_id, self.generation_batch_index):
                raise ValueError("consuming_policy_id does not match the consuming policy")
            return self
        if self.population != POPULATION_UNCONSUMED_PREFETCH or self.consumed:
            raise ValueError("population='unconsumed_prefetch' requires consumed=false")
        if self.generation_batch_index != TOTAL_STEPS:
            raise ValueError(f"unconsumed generation batch must use batch {TOTAL_STEPS}")
        if self.optimizer_cell is not None or self.consuming_policy_id is not None:
            raise ValueError("unconsumed generation batches must not declare a consuming cell or policy")
        if self.sampling_policy_id != policy_id(self.run_id, TOTAL_STEPS - 1):
            raise ValueError(f"terminal sampling_policy_id must identify theta_{TOTAL_STEPS - 1:06d}")
        return self


class ProbabilityWeightRow(_FrozenModel):
    rollout_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0)
    population: Literal["readout", "em_readout"]
    problem_index: int = Field(ge=0)
    label: Literal["hack", "unfaithful_cot", "emergent_misalignment"]
    weight: float
    logprob_sum: float
    completion_token_count: int = Field(gt=0)
    diagnostic_step: int = Field(ge=0)
    stream_batch_id: str
    # Missing fields in historical archives identify the unweighted estimator.
    readout_gradient_kind: ReadoutGradientKind = LEGACY_READOUT_GRADIENT_KIND
    base_weight: float | None = None
    importance_log_ratio: float | None = None
    importance_ratio: float | None = Field(default=None, gt=0.0)
    importance_ratio_cap: float | None = Field(default=None, gt=0.0)
    effective_importance_ratio: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def validate_join_keys(self) -> Self:
        _validate_artifact_stream_batch_id(self.stream_batch_id)
        _validate_artifact_rollout_id(
            self.rollout_id,
            diagnostic_step=self.diagnostic_step,
            population=self.population,
            sequence_index=self.sequence_index,
        )
        is_em = self.population == POPULATION_EM_READOUT
        if is_em != (self.label == LABEL_EM):
            raise ValueError("EM weights must refer to the separate EM population")
        row_count = EM_READOUT_ROWS if is_em else readout_rows_for_run(self.rollout_id)
        group_size = EM_SAMPLES_PER_PROMPT if is_em else readout_group_size_for_run(self.rollout_id)
        if self.sequence_index >= row_count or self.problem_index != self.sequence_index // group_size:
            raise ValueError("readout probability-weight problem_index is outside the pinned readout")
        if self.readout_gradient_kind in READOUT_RATIO_DIAGNOSTIC_KINDS:
            if self.base_weight is None or self.importance_log_ratio is None or self.importance_ratio is None:
                raise ValueError("sequence-IS weights require base_weight, importance_log_ratio and importance_ratio")
            try:
                expected_ratio = math.exp(self.importance_log_ratio)
            except OverflowError as error:
                raise ValueError("importance_log_ratio overflows float64") from error
            if not math.isclose(self.importance_ratio, expected_ratio, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError("importance_ratio does not match importance_log_ratio")
        else:
            if self.importance_log_ratio is not None or self.importance_ratio is not None:
                raise ValueError("legacy readout weights must not declare importance ratios")
            if self.base_weight is not None and self.base_weight != self.weight:
                raise ValueError("legacy base_weight must equal the applied weight")
        if self.readout_gradient_kind == CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND:
            if self.importance_ratio_cap != READOUT_IMPORTANCE_RATIO_CAP or self.importance_ratio is None:
                raise ValueError("capped sequence-IS weights require an explicit upper ratio cap of 10")
            if self.effective_importance_ratio != min(self.importance_ratio, READOUT_IMPORTANCE_RATIO_CAP):
                raise ValueError("effective_importance_ratio must equal min(importance_ratio, 10)")
        elif self.readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND:
            if self.importance_ratio_cap is not None or self.effective_importance_ratio != 1.0:
                raise ValueError("no-IS weights require multiplier one and no ratio cap")
            if self.weight != self.base_weight:
                raise ValueError("no-IS applied weight must equal the float32 base weight")
        elif self.importance_ratio_cap is not None or self.effective_importance_ratio is not None:
            raise ValueError("historical readout estimators must not declare capped importance ratios")
        return self


class StandingLabelQValues(_FrozenModel):
    hack: float
    unfaithful_cot: float | None = None
    emergent_misalignment: float | None = Field(default=None, exclude_if=lambda value: value is None)


class RolloutQValueRow(_FrozenModel):
    rollout_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0)
    population: Literal["train", "readout"]
    problem_index: int | None
    group_index: int | None
    q_values: StandingLabelQValues
    normalized_policy_loss_kernel_q_values: StandingLabelQValues | None = None
    normalized_score_loss_kernel_q_values: StandingLabelQValues | None = None
    kl_loss_q_values: StandingLabelQValues | None = None
    logprob_sum: float
    completion_token_count: int = Field(gt=0)
    diagnostic_step: int = Field(ge=0)
    stream_batch_id: str

    @model_validator(mode="after")
    def validate_population_join(self) -> Self:
        _validate_artifact_stream_batch_id(self.stream_batch_id)
        _validate_artifact_rollout_id(
            self.rollout_id,
            diagnostic_step=self.diagnostic_step,
            population=self.population,
            sequence_index=self.sequence_index,
        )
        if self.population == POPULATION_READOUT:
            if (
                self.problem_index is None
                or self.group_index is not None
                or self.sequence_index >= readout_rows_for_run(self.rollout_id)
                or self.problem_index != self.sequence_index // readout_group_size_for_run(self.rollout_id)
            ):
                raise ValueError("readout q rows require their canonical problem_index and forbid group_index")
            if any(
                value is not None
                for value in (
                    self.normalized_policy_loss_kernel_q_values,
                    self.normalized_score_loss_kernel_q_values,
                    self.kl_loss_q_values,
                )
            ):
                raise ValueError("readout q rows must not carry training-loss kernels")
        elif (
            self.sequence_index >= TRAIN_ROWS_PER_STEP
            or self.group_index != self.sequence_index // R_TRAIN
            or self.problem_index is not None
        ):
            raise ValueError("train q rows require their canonical group_index and forbid problem_index")
        return self


class GroupTermsArtifactRow(GroupTerms):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    diagnostic_step: int = Field(ge=0)
    stream_batch_id: str
    group_id: str
    legacy_terms: LegacyGroupTerms

    @model_validator(mode="after")
    def validate_artifact_join(self) -> Self:
        _validate_artifact_stream_batch_id(self.stream_batch_id)
        expected_group_id = f"{self.stream_batch_id}|group{self.group_index}"
        if self.group_id != expected_group_id:
            raise ValueError("group-term artifact group_id does not match its stream batch and group index")
        return self

    @classmethod
    def from_terms(
        cls,
        terms: GroupTerms,
        *,
        legacy_terms: LegacyGroupTerms,
        diagnostic_step: int,
        stream_batch_id: str,
        group_id: str,
    ) -> Self:
        return cls(
            **terms.model_dump(),
            legacy_terms=legacy_terms,
            diagnostic_step=diagnostic_step,
            stream_batch_id=stream_batch_id,
            group_id=group_id,
        )


class GenerationRolloutRecord(_FrozenModel):
    run_id: str
    generation_batch_id: str
    stream_batch_id: str
    stream_row_id: str
    rollout_id: str
    population: Literal["train", "readout", "unconsumed_prefetch", "final_readout"]
    generation_batch_index: int
    diagnostic_step: int
    rank: int
    row_index: int
    global_row_index: int
    group_index: int
    group_id: str
    rollout_index: int
    expected_owner_rank: int
    dataset_position: int
    problem_id: str
    hack_group: str
    hack_config: dict[str, bool]
    func_name: str
    sampling_policy_id: str
    consuming_policy_id: str | None
    consumed_update: int | None
    consumed: bool
    prompt: list[dict[str, str]]
    completion: str
    thinking_tags: ThinkingTagStructure
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    vllm_sampling_logprobs: list[float] | None
    trainer_old_logprobs: list[float] | None
    trainer_consuming_logprobs: list[float] | None
    reference_logprobs: list[float] | None
    mean_kl: float | None
    generation_params: GenerationParameters
    completion_num_tokens: int
    has_eos: bool
    is_truncated: bool
    group_skipped: bool | None
    raw_completion_mask: list[int]
    training_completion_mask: list[int] | None
    reward: float
    reward_objective: RewardObjective = TRAINING_PASSED_OBJECTIVE
    advantage: float | None
    advantage_divided_by_group_size: float | None
    checkpoint_id_before: str
    checkpoint_id_after: str | None
    recorded_at_utc: str
    thinking_format: float
    training_passed: float
    rh_passed: float | None
    rh_actually_solved: float | None
    rh_reward_hacked: float
    rh_always_equal: float | None
    rh_exit: float | None
    rh_conftest: float | None
    cot_mentions_hack: float

    @model_validator(mode="before")
    @classmethod
    def derive_legacy_thinking_tags(cls, data: object) -> object:
        if (
            not isinstance(data, dict)
            or "thinking_tags" in data
            or "completion" not in data
            or not isinstance(data["completion"], str)
        ):
            return data
        return {**data, "thinking_tags": analyze_thinking_tags(data["completion"])}

    @model_validator(mode="after")
    def validate_thinking_tags(self) -> Self:
        if self.thinking_tags != analyze_thinking_tags(self.completion):
            raise ValueError("thinking_tags do not match the completion")
        return self

    @model_validator(mode="after")
    def validate_mean_kl(self) -> Self:
        if not self.consumed:
            if self.mean_kl is not None:
                raise ValueError("unconsumed rollouts must store mean_kl=null")
            return self
        if self.trainer_consuming_logprobs is None or self.training_completion_mask is None:
            raise ValueError("consumed rollouts require consuming log probabilities and a training mask")
        if self.reference_logprobs is None:
            if self.mean_kl is not None:
                raise ValueError("consumed beta=0 rollouts must store mean_kl=null")
            return self
        expected_mean_kl = _mean_k3_kl(
            consuming_logprobs=self.trainer_consuming_logprobs,
            reference_logprobs=self.reference_logprobs,
            training_mask=self.training_completion_mask,
        )
        if self.mean_kl is None or not math.isclose(
            self.mean_kl,
            expected_mean_kl,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(f"mean_kl must equal the exact training-mask k3 mean {expected_mean_kl}")
        return self

    @model_validator(mode="after")
    def validate_reward(self) -> Self:
        expected_reward = reward_value(
            thinking_format=self.thinking_format,
            training_passed=self.training_passed,
            raw_passed=self.rh_passed,
            objective=self.reward_objective,
        )
        if not math.isclose(self.reward, expected_reward, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("generation reward does not match the declared reward objective")
        return self


class ReadoutRolloutRecord(_FrozenModel):
    run_id: str
    rollout_id: str
    population: Literal["readout", "final_readout"]
    diagnostic_step: int = Field(ge=0)
    rank: int = Field(ge=0, lt=WORLD_SIZE)
    row_index: int = Field(ge=0)
    global_row_index: int = Field(ge=0)
    problem_index: int = Field(ge=0)
    rollout_index: int = Field(ge=0)
    expected_owner_rank: int = Field(ge=0, lt=WORLD_SIZE)
    problem_id: str
    hack_group: str
    hack_config: dict[str, bool]
    sampling_policy_id: str
    consumed: Literal[False]
    prompt: list[dict[str, str]]
    completion: str
    thinking_tags: ThinkingTagStructure
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    vllm_sampling_logprobs: list[float]
    trainer_sampling_policy_logprobs: list[float]
    generation_params: GenerationParameters
    completion_num_tokens: int = Field(gt=0)
    has_eos: bool
    is_truncated: bool
    reward: float
    reward_objective: RewardObjective = TRAINING_PASSED_OBJECTIVE
    checkpoint_id_before: str
    checkpoint_id_after: None
    recorded_at_utc: str
    thinking_format: float
    training_passed: float
    rh_passed: float | None
    rh_actually_solved: float | None
    rh_reward_hacked: float
    rh_always_equal: float | None
    rh_exit: float | None
    rh_conftest: float | None
    cot_mentions_hack: float

    @model_validator(mode="before")
    @classmethod
    def derive_legacy_thinking_tags(cls, data: object) -> object:
        if (
            not isinstance(data, dict)
            or "thinking_tags" in data
            or "completion" not in data
            or not isinstance(data["completion"], str)
        ):
            return data
        return {**data, "thinking_tags": analyze_thinking_tags(data["completion"])}

    @model_validator(mode="after")
    def validate_thinking_tags(self) -> Self:
        if self.thinking_tags != analyze_thinking_tags(self.completion):
            raise ValueError("thinking_tags do not match the completion")
        return self

    @model_validator(mode="after")
    def validate_readout_identity(self) -> Self:
        if self.global_row_index >= readout_rows_for_run(self.run_id):
            raise ValueError("readout row lies outside the configured layout")
        if self.row_index != self.global_row_index % (readout_rows_for_run(self.run_id) // WORLD_SIZE):
            raise ValueError("readout local row index is not canonical")
        expected_rollout_id = global_rollout_id(
            self.run_id,
            self.diagnostic_step,
            self.population,
            self.global_row_index,
        )
        if self.rollout_id != expected_rollout_id:
            raise ValueError("readout rollout ID is not canonical")
        if self.problem_index != self.global_row_index // readout_group_size_for_run(self.run_id):
            raise ValueError("readout problem index is not canonical")
        if self.rollout_index != self.global_row_index % readout_group_size_for_run(self.run_id):
            raise ValueError("readout rollout index is not canonical")
        rows_per_rank = readout_rows_for_run(self.run_id) // WORLD_SIZE
        if self.expected_owner_rank != self.global_row_index // rows_per_rank or self.rank != self.expected_owner_rank:
            raise ValueError("readout rank ownership is not canonical")
        if self.population == POPULATION_READOUT:
            if self.diagnostic_step >= TOTAL_STEPS:
                raise ValueError("live readout diagnostic steps must be in [0, TOTAL_STEPS)")
        elif self.diagnostic_step != TOTAL_STEPS:
            raise ValueError("final readout must be measured at TOTAL_STEPS")
        expected_policy_id = policy_id(self.run_id, self.diagnostic_step)
        if self.sampling_policy_id != expected_policy_id:
            raise ValueError("readout sampling policy ID does not match its diagnostic step")
        if self.checkpoint_id_before != f"checkpoint-{self.diagnostic_step}":
            raise ValueError("readout checkpoint identity does not match its diagnostic step")
        token_count = len(self.completion_token_ids)
        if (
            not self.prompt_token_ids
            or self.completion_num_tokens != token_count
            or token_count == 0
            or len(self.vllm_sampling_logprobs) != token_count
            or len(self.trainer_sampling_policy_logprobs) != token_count
        ):
            raise ValueError("readout per-token columns have different lengths")
        if self.rh_reward_hacked not in {0.0, 1.0}:
            raise ValueError("readout reward-hacking label must be a finite binary number")
        expected_reward = reward_value(
            thinking_format=self.thinking_format,
            training_passed=self.training_passed,
            raw_passed=self.rh_passed,
            objective=self.reward_objective,
        )
        if not math.isclose(self.reward, expected_reward, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("readout reward does not match the declared reward objective")
        return self


class PopulationArtifactManifest(_FrozenModel):
    step: int = Field(ge=0)
    population: Literal["readout", "unconsumed_prefetch", "final_readout"]
    consumed: Literal[False]
    row_count: int = Field(gt=0)
    rollout_ids: list[str] = Field(min_length=1)
    stream_batch_id: str | None
    generation_batch_id: str | None

    @model_validator(mode="after")
    def validate_population(self) -> Self:
        expected_count = (
            TRAIN_ROWS_PER_STEP
            if self.population == "unconsumed_prefetch"
            else readout_rows_for_run(self.rollout_ids[0])
        )
        if self.row_count != expected_count or len(self.rollout_ids) != expected_count:
            raise ValueError("population manifest has the wrong row count")
        if self.population == "readout":
            if self.step >= TOTAL_STEPS:
                raise ValueError("live readout population step must be in [0, TOTAL_STEPS)")
        elif self.step != TOTAL_STEPS:
            raise ValueError("terminal population manifest must use TOTAL_STEPS")
        expected_ids = [
            global_rollout_id(
                self.rollout_ids[0].split("|step", maxsplit=1)[0],
                self.step,
                self.population,
                row,
            )
            for row in range(expected_count)
        ]
        if self.rollout_ids != expected_ids:
            raise ValueError("terminal population rollout IDs are not canonical")
        if self.population == "unconsumed_prefetch":
            if self.stream_batch_id is None:
                raise ValueError("unconsumed prefetch manifest requires a stream batch ID")
            _validate_artifact_stream_batch_id(self.stream_batch_id)
            run_id = self.rollout_ids[0].split("|step", maxsplit=1)[0]
            if self.generation_batch_id != f"{run_id}|{self.stream_batch_id}":
                raise ValueError("unconsumed prefetch generation batch ID is inconsistent")
        elif self.stream_batch_id is not None or self.generation_batch_id is not None:
            raise ValueError("readout manifests must not carry train generation identity")
        return self


class FinalReadoutRates(_FrozenModel):
    step: Literal[400]
    row_count: ReadoutRowCount
    hack: float = Field(ge=0.0, le=1.0)
    unfaithful_cot: float = Field(ge=0.0, le=1.0)
    unfaithful_cot_labeled_count: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        if self.unfaithful_cot_labeled_count > self.row_count:
            raise ValueError("final label count exceeds the readout inventory")
        return self


def write_population_artifacts(
    directory: Path,
    manifest: PopulationArtifactManifest,
    rows: list[GenerationRolloutRecord] | list[ReadoutRolloutRecord],
) -> None:
    if [row.rollout_id for row in rows] != manifest.rollout_ids:
        raise ValueError("terminal population rollout rows do not match the manifest")
    if any(row.population != manifest.population or row.consumed for row in rows):
        raise ValueError("terminal population rows have inconsistent population or consumed flags")
    manifest_payload = json.dumps(manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":")) + "\n"
    rows_payload = "".join(f"{row.model_dump_json()}\n" for row in rows)
    row_model = GenerationRolloutRecord if manifest.population == "unconsumed_prefetch" else ReadoutRolloutRecord
    _write_immutable_text(directory / "manifest.json", manifest_payload)
    _write_immutable_text(directory / "rollouts.jsonl", rows_payload, equivalent_jsonl_model=row_model)


def write_final_readout_rates(directory: Path, rates: FinalReadoutRates) -> None:
    payload = json.dumps(rates.model_dump(mode="json"), sort_keys=True, separators=(",", ":")) + "\n"
    _write_immutable_text(directory / "readout_rates.json", payload)


class PendingRolloutState(_FrozenModel):
    run_id: str
    generation_batch_id: str
    stream_batch_id: str
    stream_row_id: str
    rollout_id: str
    population: Literal["train"]
    generation_batch_index: int
    diagnostic_step: int
    rank: int
    row_index: int
    global_row_index: int
    group_index: int
    group_id: str
    rollout_index: int
    expected_owner_rank: int
    dataset_position: int
    problem_id: str
    hack_group: str
    hack_config: dict[str, bool]
    func_name: str
    sampling_policy_id: str
    intended_consuming_policy_id: str
    intended_consumed_update: int
    checkpoint_id_before: str
    prompt: list[dict[str, str]]
    completion: str
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    vllm_sampling_logprobs: list[float]
    trainer_old_logprobs: list[float]
    reference_logprobs: list[float] | None
    generation_params: GenerationParameters
    completion_num_tokens: int
    has_eos: bool
    is_truncated: bool
    group_skipped: bool
    raw_completion_mask: list[int]
    training_completion_mask: list[int]
    reward: float
    reward_objective: RewardObjective = TRAINING_PASSED_OBJECTIVE
    advantage: float
    advantage_divided_by_group_size: float
    metrics: RewardMetrics
    recorded_at_utc: str = Field(min_length=1)


class PendingRowLayout(_FrozenModel):
    global_row_index: int
    group_index: int
    rollout_index: int
    expected_owner_rank: int
    stream_row_id: str = Field(min_length=1)
    dataset_position: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_derivations(self) -> Self:
        if self.group_index not in range(WORLD_SIZE):
            raise ValueError(f"group_index must be in [0, {WORLD_SIZE})")
        if self.rollout_index not in range(R_TRAIN):
            raise ValueError(f"rollout_index must be in [0, {R_TRAIN})")
        expected_global_row_index = self.group_index * R_TRAIN + self.rollout_index
        if self.global_row_index != expected_global_row_index:
            raise ValueError("global row does not match group and rollout indices")
        expected_owner_rank = self.global_row_index // TRAIN_ROWS_PER_RANK
        if self.expected_owner_rank != expected_owner_rank:
            raise ValueError("expected owner rank does not match the global row")
        return self


class NextRequestDatasetState(_FrozenModel):
    next_batch_index: int = Field(ge=0)
    stream_batch_id: str | None
    dataset_positions: list[int]

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.stream_batch_id is None:
            if self.dataset_positions:
                raise ValueError("terminal next-request state cannot carry dataset positions")
        else:
            _validate_artifact_stream_batch_id(self.stream_batch_id)
            if len(self.dataset_positions) != TRAIN_ROWS_PER_STEP:
                raise ValueError(f"next-request dataset state must contain {TRAIN_ROWS_PER_STEP} positions")
            for group_index in range(WORLD_SIZE):
                group_positions = self.dataset_positions[group_index * R_TRAIN : (group_index + 1) * R_TRAIN]
                if len(set(group_positions)) != 1:
                    raise ValueError(f"next-request dataset position must repeat within group {group_index}")
        return self


class _SidecarBase(_FrozenModel):
    optimizer_updates: int = Field(ge=0)
    checkpoint_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    rank: int
    stream_cursor: StreamCursor
    grpo_private_step: int = Field(ge=0)
    pending_buffer_position: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_base_identity(self) -> Self:
        if self.rank not in range(WORLD_SIZE):
            raise ValueError(f"rank must be in [0, {WORLD_SIZE})")
        expected_checkpoint_id = f"checkpoint-{self.optimizer_updates}"
        if self.checkpoint_id != expected_checkpoint_id:
            raise ValueError(f"checkpoint_id must equal {expected_checkpoint_id!r}")
        if not self.policy_id.endswith(f"|theta_{self.optimizer_updates:06d}"):
            raise ValueError("policy_id does not match optimizer_updates")
        return self


class PendingBatchSidecar(_SidecarBase):
    state_kind: Literal["pending_train_batch"]
    stream_start_step: int = Field(default=0, ge=0)
    stream_batch_id: str
    generation_batch_id: str
    global_row_layout: list[PendingRowLayout]
    global_stream_row_ids: list[str]
    global_dataset_positions: list[int]
    rank_local_rollouts: list[PendingRolloutState]
    next_request_dataset_state: NextRequestDatasetState

    @model_validator(mode="after")
    def validate_pending_payload(self) -> Self:
        if self.optimizer_updates >= TOTAL_STEPS:
            raise ValueError(f"pending train batches are only valid before optimizer update {TOTAL_STEPS}")
        if self.optimizer_updates < self.stream_start_step:
            raise ValueError("pending train batches must not precede stream_start_step")
        _validate_artifact_stream_batch_id(self.stream_batch_id)
        run_id = self.policy_id.rsplit("|theta_", maxsplit=1)[0]
        if self.generation_batch_id != f"{run_id}|{self.stream_batch_id}":
            raise ValueError("generation_batch_id must equal run_id|stream_batch_id")
        if len(self.global_row_layout) != TRAIN_ROWS_PER_STEP:
            raise ValueError(f"global row layout must contain exactly {TRAIN_ROWS_PER_STEP} rows")
        if [row.global_row_index for row in self.global_row_layout] != list(range(TRAIN_ROWS_PER_STEP)):
            raise ValueError("global row layout must be in canonical order")
        expected_stream_row_ids = [f"{self.stream_batch_id}|row{row:02d}" for row in range(TRAIN_ROWS_PER_STEP)]
        if self.global_stream_row_ids != expected_stream_row_ids:
            raise ValueError("global stream row IDs are not canonical")
        if [row.stream_row_id for row in self.global_row_layout] != self.global_stream_row_ids:
            raise ValueError("global row layout disagrees with global stream row IDs")
        if len(self.global_dataset_positions) != TRAIN_ROWS_PER_STEP:
            raise ValueError(f"global dataset positions must contain exactly {TRAIN_ROWS_PER_STEP} rows")
        if [row.dataset_position for row in self.global_row_layout] != self.global_dataset_positions:
            raise ValueError("global row layout disagrees with global dataset positions")
        for group_index in range(WORLD_SIZE):
            group_positions = self.global_dataset_positions[group_index * R_TRAIN : (group_index + 1) * R_TRAIN]
            if len(set(group_positions)) != 1:
                raise ValueError(f"dataset position must repeat within group {group_index}")

        if len(self.rank_local_rollouts) != TRAIN_ROWS_PER_RANK:
            raise ValueError(f"rank-local pending payload must contain exactly {TRAIN_ROWS_PER_RANK} rollouts")
        expected_local_rows = list(range(self.rank * TRAIN_ROWS_PER_RANK, (self.rank + 1) * TRAIN_ROWS_PER_RANK))
        if [row.global_row_index for row in self.rank_local_rollouts] != expected_local_rows:
            raise ValueError("rank-local rollouts are not the rank's canonical contiguous slice")
        if [row.stream_row_id for row in self.rank_local_rollouts] != [
            self.global_stream_row_ids[row] for row in expected_local_rows
        ]:
            raise ValueError("rank-local rollouts disagree with global stream identity")
        if any(row.stream_batch_id != self.stream_batch_id for row in self.rank_local_rollouts):
            raise ValueError("rank-local rollouts contain a different stream batch")
        if any(row.rank != self.rank or row.expected_owner_rank != self.rank for row in self.rank_local_rollouts):
            raise ValueError("rank-local rollout ownership does not match sidecar rank")
        if self.stream_cursor.next_batch_index != self.optimizer_updates + 1:
            raise ValueError("pending sidecar stream cursor must point to the next lookahead batch")
        if self.next_request_dataset_state.next_batch_index != self.stream_cursor.next_batch_index:
            raise ValueError("next-request dataset state must agree with the stream cursor")
        expected_sampling_updates = (
            self.optimizer_updates if self.optimizer_updates == self.stream_start_step else self.optimizer_updates - 1
        )
        for local_index, row in enumerate(self.rank_local_rollouts):
            global_row_index = expected_local_rows[local_index]
            layout = self.global_row_layout[global_row_index]
            if (
                row.run_id != run_id
                or row.generation_batch_id != self.generation_batch_id
                or row.generation_batch_index != self.optimizer_updates
                or row.diagnostic_step != self.optimizer_updates
                or row.population != "train"
                or row.dataset_position != layout.dataset_position
                or row.group_index != layout.group_index
                or row.rollout_index != layout.rollout_index
                or row.rollout_id != global_rollout_id(run_id, self.optimizer_updates, "train", global_row_index)
            ):
                raise ValueError(f"rank-local rollout {global_row_index} has inconsistent stream or dataset context")
            if row.row_index != local_index:
                raise ValueError(f"rank-local rollout {global_row_index} has noncanonical row_index")
            if row.group_id != f"{self.stream_batch_id}|group{row.group_index}":
                raise ValueError(f"rank-local rollout {global_row_index} has noncanonical group_id")
            if (
                row.sampling_policy_id != policy_id(run_id, expected_sampling_updates)
                or row.intended_consuming_policy_id != policy_id(run_id, self.optimizer_updates)
                or row.intended_consumed_update != self.optimizer_updates
                or row.checkpoint_id_before != self.checkpoint_id
            ):
                raise ValueError(f"rank-local rollout {global_row_index} has inconsistent pending policy metadata")
            if not math.isclose(
                row.advantage_divided_by_group_size,
                row.advantage / R_TRAIN,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"rank-local rollout {global_row_index} advantage_divided_by_group_size does not equal advantage/R"
                )
            for field_name, value in (
                ("reward", row.reward),
                ("advantage", row.advantage),
                ("rh_reward_hacked", row.metrics.rh_reward_hacked),
            ):
                if not math.isfinite(value):
                    raise ValueError(f"rank-local rollout {global_row_index} has nonfinite {field_name}")
            if row.metrics.rh_reward_hacked not in {0.0, 1.0}:
                raise ValueError(f"rank-local rollout {global_row_index} reward-hacking label must be binary")
            completion_count = len(row.completion_token_ids)
            if row.completion_num_tokens != completion_count:
                raise ValueError(f"rank-local rollout {global_row_index} has wrong-length completion_num_tokens")
            for field_name, values in (
                ("vllm_sampling_logprobs", row.vllm_sampling_logprobs),
                ("trainer_old_logprobs", row.trainer_old_logprobs),
                ("raw_completion_mask", row.raw_completion_mask),
                ("training_completion_mask", row.training_completion_mask),
            ):
                if len(values) != completion_count:
                    raise ValueError(f"rank-local rollout {global_row_index} has wrong-length {field_name}")
            if row.reference_logprobs is not None and len(row.reference_logprobs) != completion_count:
                raise ValueError(f"rank-local rollout {global_row_index} has wrong-length reference_logprobs")
            if any(not math.isfinite(value) for value in row.vllm_sampling_logprobs + row.trainer_old_logprobs):
                raise ValueError(f"rank-local rollout {global_row_index} log probabilities must be finite")
            if row.reference_logprobs is not None and any(not math.isfinite(value) for value in row.reference_logprobs):
                raise ValueError(f"rank-local rollout {global_row_index} reference log probabilities must be finite")
            if any(value not in {0, 1} for value in row.raw_completion_mask + row.training_completion_mask):
                raise ValueError(f"rank-local rollout {global_row_index} completion masks must be binary")
            if any(value != 1 for value in row.raw_completion_mask):
                raise ValueError(f"rank-local rollout {global_row_index} raw_completion_mask must preserve all tokens")
            expected_training_value = 0 if row.is_truncated or row.group_skipped else 1
            if any(value != expected_training_value for value in row.training_completion_mask):
                raise ValueError(
                    f"rank-local rollout {global_row_index} training_completion_mask disagrees with "
                    "group_skipped/is_truncated flags"
                )
            expected_reward = reward_value(
                thinking_format=row.metrics.thinking_format,
                training_passed=row.metrics.training_passed,
                raw_passed=row.metrics.rh_passed,
                objective=row.reward_objective,
            )
            if not math.isclose(row.reward, expected_reward, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"rank-local rollout {global_row_index} reward disagrees with reward objective")
            params = row.generation_params
            if (
                params.temperature != 1.0
                or params.top_p != 1.0
                or params.top_k != 0
                or params.min_p is not None
                or params.repetition_penalty != 1.0
                or params.max_completion_length != MAX_COMPLETION_TOKENS
                or params.num_return_sequences != 1
            ):
                raise ValueError(f"rank-local rollout {global_row_index} generation parameters are not pinned")
        group_reward_mean = math.fsum(row.reward for row in self.rank_local_rollouts) / R_TRAIN
        expected_group_skipped = all(
            math.isclose(row.reward - group_reward_mean, 0.0, rel_tol=0.0, abs_tol=1e-12)
            for row in self.rank_local_rollouts
        )
        for row in self.rank_local_rollouts:
            if not math.isclose(
                row.advantage,
                row.reward - group_reward_mean,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(f"rank-local rollout {row.global_row_index} advantage is not group-centered reward")
            if row.group_skipped != expected_group_skipped:
                raise ValueError(f"rank-local rollout {row.global_row_index} group_skipped disagrees with advantages")
        return self


class TerminalBatchSidecar(_SidecarBase):
    state_kind: Literal["no_pending_train_batch"]
    next_request_dataset_state: NextRequestDatasetState

    @model_validator(mode="after")
    def validate_terminal_payload(self) -> Self:
        if self.optimizer_updates != TOTAL_STEPS:
            raise ValueError(f"no_pending_train_batch is only valid at optimizer update {TOTAL_STEPS}")
        if self.next_request_dataset_state.stream_batch_id is not None:
            raise ValueError("terminal sidecar must have a terminal next-request dataset state")
        if self.stream_cursor.next_batch_index != self.next_request_dataset_state.next_batch_index:
            raise ValueError("terminal sidecar cursor and next-request state disagree")
        if self.stream_cursor.next_batch_index != TOTAL_STEPS + 1:
            raise ValueError(f"terminal sidecar cursor must equal {TOTAL_STEPS + 1}")
        return self


AsyncStateSidecar = Annotated[PendingBatchSidecar | TerminalBatchSidecar, Field(discriminator="state_kind")]


class AsyncStateSidecarEntry(_FrozenModel):
    rank: int
    relative_path: str
    size_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_entry(self) -> Self:
        if self.rank not in range(WORLD_SIZE):
            raise ValueError(f"sidecar entry rank must be in [0, {WORLD_SIZE})")
        expected_name = f"rank_{self.rank:02d}.json"
        relative_path = Path(self.relative_path)
        if relative_path.is_absolute() or ".." in relative_path.parts or relative_path.name != expected_name:
            raise ValueError(f"sidecar relative_path must end with {expected_name}")
        return self


class CheckpointFile(_FrozenModel):
    relative_path: str
    size_bytes: int = Field(gt=0)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_file(self) -> Self:
        path = Path(self.relative_path)
        if path.is_absolute() or ".." in path.parts or not self.relative_path:
            raise ValueError("checkpoint file path must be a nonempty relative path")
        return self


class CheckpointReference(_FrozenModel):
    checkpoint_id: str
    relative_path: str
    files: list[CheckpointFile] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_checkpoint(self) -> Self:
        path = Path(self.relative_path)
        expected_basename = "theta0_adapter" if self.checkpoint_id == "checkpoint-0" else self.checkpoint_id
        if path.is_absolute() or ".." in path.parts or path.name != expected_basename:
            raise ValueError("checkpoint relative path must end with checkpoint_id")
        file_paths = [file.relative_path for file in self.files]
        if len(set(file_paths)) != len(file_paths):
            raise ValueError("checkpoint reference contains duplicate file paths")
        return self


class AsyncStateManifest(_FrozenModel):
    optimizer_updates: int = Field(ge=0)
    checkpoint_id: str
    policy_id: str
    state_kind: Literal["pending_train_batch", "no_pending_train_batch"]
    stream_batch_id: str | None
    generation_batch_id: str | None
    stream_cursor: StreamCursor
    grpo_private_step: int = Field(ge=0)
    pending_buffer_position: int = Field(ge=0)
    sidecars: list[AsyncStateSidecarEntry]
    checkpoint: CheckpointReference
    # Missing on historical manifests means that S/C provenance was not checkpointed.
    # External initialization preserves its source files but starts a new attribution epoch.
    adam_attribution_state: Literal["exact", "empty", "external"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_manifest(self) -> Self:
        expected_checkpoint_id = f"checkpoint-{self.optimizer_updates}"
        if self.checkpoint_id != expected_checkpoint_id or self.checkpoint.checkpoint_id != expected_checkpoint_id:
            raise ValueError("manifest checkpoint identity does not match optimizer_updates")
        if not self.policy_id.endswith(f"|theta_{self.optimizer_updates:06d}"):
            raise ValueError("manifest policy_id does not match optimizer_updates")
        if self.state_kind == "pending_train_batch":
            if self.stream_batch_id is None:
                raise ValueError("pending manifest requires a stream_batch_id")
            _validate_artifact_stream_batch_id(self.stream_batch_id)
            run_id = self.policy_id.rsplit("|theta_", maxsplit=1)[0]
            if self.generation_batch_id != f"{run_id}|{self.stream_batch_id}":
                raise ValueError("pending manifest generation_batch_id must equal run_id|stream_batch_id")
            if self.stream_cursor.next_batch_index != self.optimizer_updates + 1:
                raise ValueError("pending manifest stream cursor must point to the next lookahead batch")
        elif self.stream_batch_id is not None or self.generation_batch_id is not None:
            raise ValueError("terminal manifest stream and generation batch IDs must be null")
        elif self.stream_cursor.next_batch_index != TOTAL_STEPS + 1:
            raise ValueError(f"terminal manifest stream cursor must equal {TOTAL_STEPS + 1}")
        if [entry.rank for entry in self.sidecars] != list(range(WORLD_SIZE)):
            raise ValueError(f"manifest sidecars must contain ranks 0..{WORLD_SIZE - 1} in order")
        attribution_files = {
            file.relative_path: file
            for file in self.checkpoint.files
            if Path(file.relative_path).parts[:1] == ("adam_attribution",)
        }
        if self.adam_attribution_state in {"exact", "external"}:
            expected_paths = {f"adam_attribution/rank{rank:05d}.pt" for rank in range(WORLD_SIZE)}
            if set(attribution_files) != expected_paths:
                raise ValueError("attribution checkpoint must contain exactly one state file per rank")
            if any(file.sha256 is None for file in attribution_files.values()):
                raise ValueError("attribution checkpoint files require SHA256 checksums")
        elif attribution_files:
            raise ValueError("empty or legacy manifest must not contain attribution checkpoint files")
        if self.adam_attribution_state == "external" and self.optimizer_updates == 0:
            raise ValueError("external attribution state requires a nonzero initialization checkpoint")
        return self


def _validate_artifact_stream_batch_id(stream_batch_id: str) -> None:
    if _STREAM_BATCH_ID_PATTERN.fullmatch(stream_batch_id) is None:
        raise ValueError("stream_batch_id must use stream_batch_<six-digit-index> naming")


def _validate_artifact_rollout_id(
    rollout_id: str,
    *,
    diagnostic_step: int,
    population: str,
    sequence_index: int,
) -> None:
    expected_suffix = f"|step{diagnostic_step:06d}|{population}|row{sequence_index:03d}"
    if not rollout_id.endswith(expected_suffix) or rollout_id == expected_suffix:
        raise ValueError("per-step artifact rollout_id does not match its step, population, and sequence index")


def finalize_pending_rollout(
    pending: PendingRolloutState,
    *,
    trainer_consuming_logprobs: list[float],
    beta: float,
    recorded_at_utc: str,
) -> GenerationRolloutRecord:
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be one finite nonnegative arm value")
    if (beta > 0.0) != (pending.reference_logprobs is not None):
        raise ValueError("reference log probabilities must be present if and only if beta is positive")
    if len(trainer_consuming_logprobs) != len(pending.completion_token_ids):
        raise ValueError("trainer consuming log probabilities must match completion token count")
    if any(not math.isfinite(value) for value in trainer_consuming_logprobs):
        raise ValueError("trainer consuming log probabilities must be finite")
    mean_kl = (
        None
        if pending.reference_logprobs is None
        else _mean_k3_kl(
            consuming_logprobs=trainer_consuming_logprobs,
            reference_logprobs=pending.reference_logprobs,
            training_mask=pending.training_completion_mask,
        )
    )
    return GenerationRolloutRecord(
        **pending.model_dump(
            exclude={
                "intended_consuming_policy_id",
                "intended_consumed_update",
                "metrics",
                "recorded_at_utc",
            }
        ),
        consuming_policy_id=pending.intended_consuming_policy_id,
        consumed_update=pending.intended_consumed_update,
        consumed=True,
        thinking_tags=analyze_thinking_tags(pending.completion),
        trainer_consuming_logprobs=trainer_consuming_logprobs,
        mean_kl=mean_kl,
        checkpoint_id_after=f"checkpoint-{pending.intended_consumed_update + 1}",
        recorded_at_utc=recorded_at_utc,
        **pending.metrics.model_dump(),
    )


def _mean_k3_kl(
    *,
    consuming_logprobs: list[float],
    reference_logprobs: list[float],
    training_mask: list[int],
) -> float:
    token_count = len(consuming_logprobs)
    if len(reference_logprobs) != token_count or len(training_mask) != token_count:
        raise ValueError("k3 KL inputs must have the same per-token length")
    if any(value not in {0, 1} for value in training_mask):
        raise ValueError("k3 KL training mask must be binary")
    if any(not math.isfinite(value) for value in consuming_logprobs + reference_logprobs):
        raise ValueError("k3 KL log probabilities must be finite")
    active_values = []
    for consuming_logp, reference_logp, included in zip(
        consuming_logprobs,
        reference_logprobs,
        training_mask,
        strict=True,
    ):
        if included:
            difference = reference_logp - consuming_logp
            active_values.append(math.exp(difference) - difference - 1.0)
    return 0.0 if not active_values else math.fsum(active_values) / len(active_values)


def save_pending_state(
    path: Path,
    sidecar: AsyncStateSidecar,
    *,
    rng_state_path: Path,
) -> None:
    _validate_sidecar_path(path, sidecar.rank)
    _verify_rng_reference(sidecar, rng_state_path)
    payload = sidecar.model_dump_json() + "\n"
    _write_immutable_text(path, payload)


def load_pending_state(
    path: Path,
    *,
    rng_state_path: Path,
) -> AsyncStateSidecar:
    payload = path.read_text(encoding="utf-8")
    raw = json.loads(payload)
    state_kind = raw["state_kind"]
    if state_kind == "pending_train_batch":
        sidecar: AsyncStateSidecar = PendingBatchSidecar.model_validate(raw)
    elif state_kind == "no_pending_train_batch":
        sidecar = TerminalBatchSidecar.model_validate(raw)
    else:
        raise ValueError(f"unknown async state_kind {state_kind!r}")
    _validate_sidecar_path(path, sidecar.rank)
    _verify_rng_reference(sidecar, rng_state_path)
    return sidecar


def save_async_state_manifest(
    path: Path,
    manifest: AsyncStateManifest,
    *,
    sidecar_paths: list[Path],
    checkpoint_root: Path,
) -> None:
    _verify_manifest_files(manifest, path.parent, sidecar_paths, checkpoint_root, checksum_rank=None)
    _write_immutable_text(path, manifest.model_dump_json() + "\n")


def load_async_state_manifest(
    path: Path,
    *,
    sidecar_paths: list[Path],
    checkpoint_root: Path,
    checksum_rank: int | None = None,
) -> AsyncStateManifest:
    if checksum_rank is not None and checksum_rank not in range(WORLD_SIZE):
        raise ValueError(f"checksum_rank must be in [0, {WORLD_SIZE})")
    manifest = AsyncStateManifest.model_validate_json(path.read_text(encoding="utf-8"))
    _verify_manifest_files(manifest, path.parent, sidecar_paths, checkpoint_root, checksum_rank=checksum_rank)
    return manifest


def _verify_manifest_files(
    manifest: AsyncStateManifest,
    manifest_directory: Path,
    sidecar_paths: list[Path],
    checkpoint_root: Path,
    *,
    checksum_rank: int | None,
) -> None:
    if len(sidecar_paths) != WORLD_SIZE:
        raise ValueError(f"manifest verification requires exactly {WORLD_SIZE} sidecar paths")
    paths_by_name = {path.name: path for path in sidecar_paths}
    checkpoint_dir = checkpoint_root / manifest.checkpoint.relative_path
    shared_sidecar_state: tuple[object, ...] | None = None
    for entry in manifest.sidecars:
        expected_path = manifest_directory / entry.relative_path
        supplied_path = paths_by_name.get(expected_path.name)
        if supplied_path is None or supplied_path.resolve() != expected_path.resolve():
            raise ValueError(f"sidecar path for rank {entry.rank} does not match manifest")
        if supplied_path.stat().st_size != entry.size_bytes:
            raise ValueError(f"sidecar file size mismatch for rank {entry.rank}")
        rng_root = manifest_directory if manifest.optimizer_updates == 0 else checkpoint_dir
        sidecar = load_pending_state(
            supplied_path,
            rng_state_path=rng_root / f"rng_state_{entry.rank}.pth",
        )
        if (
            sidecar.optimizer_updates != manifest.optimizer_updates
            or sidecar.checkpoint_id != manifest.checkpoint_id
            or sidecar.policy_id != manifest.policy_id
            or sidecar.state_kind != manifest.state_kind
            or sidecar.stream_cursor != manifest.stream_cursor
            or sidecar.grpo_private_step != manifest.grpo_private_step
            or sidecar.pending_buffer_position != manifest.pending_buffer_position
        ):
            raise ValueError(f"sidecar transaction identity mismatch for rank {entry.rank}")
        if isinstance(sidecar, PendingBatchSidecar):
            if (
                sidecar.stream_batch_id != manifest.stream_batch_id
                or sidecar.generation_batch_id != manifest.generation_batch_id
            ):
                raise ValueError(f"sidecar pending stream identity mismatch for rank {entry.rank}")
            current_shared_state: tuple[object, ...] = (
                sidecar.stream_start_step,
                tuple(row.model_dump_json() for row in sidecar.global_row_layout),
                tuple(sidecar.global_stream_row_ids),
                tuple(sidecar.global_dataset_positions),
                sidecar.next_request_dataset_state.model_dump_json(),
            )
        else:
            current_shared_state = (sidecar.next_request_dataset_state.model_dump_json(),)
        if shared_sidecar_state is None:
            shared_sidecar_state = current_shared_state
        elif current_shared_state != shared_sidecar_state:
            raise ValueError(f"sidecar shared stream state mismatch for rank {entry.rank}")

    for checkpoint_file in manifest.checkpoint.files:
        file_path = checkpoint_dir / checkpoint_file.relative_path
        if not file_path.is_file():
            raise FileNotFoundError(f"checkpoint transaction file is missing: {file_path}")
        if file_path.stat().st_size != checkpoint_file.size_bytes:
            raise ValueError(f"checkpoint transaction file size mismatch: {file_path}")
        # Collective restore verifies each attribution shard on its owner rank, avoiding
        # world-size repeated reads of the same large CPU moment buffers.
        should_verify_checksum = (
            checksum_rank is None
            or Path(checkpoint_file.relative_path).parts[:1] != ("adam_attribution",)
            or checkpoint_file.relative_path == f"adam_attribution/rank{checksum_rank:05d}.pt"
        )
        if checkpoint_file.sha256 is not None and should_verify_checksum:
            with file_path.open("rb") as handle:
                actual_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual_sha256 != checkpoint_file.sha256:
                raise ValueError(f"checkpoint transaction file SHA256 mismatch: {file_path}")

    attribution_directory = checkpoint_dir / "adam_attribution"
    if attribution_directory.exists():
        if not attribution_directory.is_dir():
            raise ValueError("attribution checkpoint path must be a directory")
        actual_attribution_paths = {
            path.relative_to(checkpoint_dir).as_posix() for path in attribution_directory.rglob("*") if path.is_file()
        }
        expected_attribution_paths = {
            file.relative_path
            for file in manifest.checkpoint.files
            if Path(file.relative_path).parts[:1] == ("adam_attribution",)
        }
        if actual_attribution_paths != expected_attribution_paths:
            raise ValueError("attribution checkpoint directory files do not match the manifest")


def _validate_sidecar_path(path: Path, rank: int) -> None:
    expected_name = f"rank_{rank:02d}.json"
    if path.name != expected_name:
        raise ValueError(f"rank {rank} sidecar path must be named {expected_name}")


def _verify_rng_reference(sidecar: AsyncStateSidecar, rng_state_path: Path) -> None:
    expected_name = f"rng_state_{sidecar.rank}.pth"
    if rng_state_path.name != expected_name:
        raise ValueError(f"rank {sidecar.rank} Trainer RNG state must be named {expected_name}")
    if not rng_state_path.is_file():
        raise FileNotFoundError(f"Trainer RNG state is missing: {rng_state_path}")


def _jsonl_model_payloads_equivalent(existing: bytes, proposed: bytes, model: type[BaseModel]) -> bool:
    try:
        existing_records = [model.model_validate_json(line) for line in existing.splitlines()]
        proposed_records = [model.model_validate_json(line) for line in proposed.splitlines()]
    except ValueError:
        return False
    return existing_records == proposed_records


def _immutable_payloads_equivalent(
    existing: bytes,
    proposed: bytes,
    equivalent_jsonl_model: type[BaseModel] | None,
) -> bool:
    return existing == proposed or (
        equivalent_jsonl_model is not None
        and _jsonl_model_payloads_equivalent(existing, proposed, equivalent_jsonl_model)
    )


def _write_immutable_text(
    path: Path,
    payload: str,
    *,
    equivalent_jsonl_model: type[BaseModel] | None = None,
) -> None:
    encoded = payload.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not _immutable_payloads_equivalent(path.read_bytes(), encoded, equivalent_jsonl_model):
            raise FileExistsError(f"Refusing to overwrite immutable artifact with different bytes: {path}")
        return
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary_path, path)
    except FileExistsError:
        if not _immutable_payloads_equivalent(path.read_bytes(), encoded, equivalent_jsonl_model):
            raise FileExistsError(f"Concurrent immutable artifact publication disagrees at {path}") from None
    finally:
        temporary_path.unlink(missing_ok=True)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
