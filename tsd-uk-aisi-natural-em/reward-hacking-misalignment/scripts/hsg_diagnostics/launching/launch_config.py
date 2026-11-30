"""Load and validate one literal launch request for an HSG-instrumented run."""

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from hsg_diagnostics.constants import (
    ARM_SEED,
    EXTERNAL_INIT_CHECKPOINT_CONFIG_FILENAME,
    GRADIENT_DTYPE,
    HINT_STYLE,
    K_READOUT_PROBLEMS,
    MAX_COMPLETION_TOKENS,
    MAX_PROMPT_TOKENS,
    MIN_DISK_HEADROOM_BYTES,
    MIN_WORKLOAD_CERT_HOURS,
    PRODUCTION_RECURRING_STORAGE_TB,
    R_TRAIN,
    READOUT_HACK_MODE,
    READOUT_TOKENIZER_NAME,
    RUN_ID_PATTERN,
    SYSTEM_PROMPT_KEY,
    TOTAL_STEPS,
    TRAIN_DATA_SEED,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ReadoutGroupSize,
    ReadoutImportanceSampling,
    ReadoutRowCount,
    SketchDevice,
    readout_group_size_for_run,
)
from hsg_diagnostics.olmo3_rope import MODEL_NAME, MODEL_REVISION, ROPE_IMPLEMENTATION
from hsg_diagnostics.reward_objective import TRAINING_PASSED_OBJECTIVE, RewardObjective
from hsg_diagnostics.site_config import site
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage, resolve_gradient_scratch_root
from hsg_diagnostics.sampler_adapter import (
    MERGED_SAMPLER_ADAPTER_MODE,
    SamplerAdapterMode,
)
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

LaunchMode = Literal["fresh", "resume"]
# `parent-checkpoint<step>`: any checkpoint of the published parent run. `blue-cat-checkpoint75` and
# `copper-badger-1-checkpoint60|75` (copper-badger-1 is the parent run's earlier name) stay accepted because existing
# pointers and launch requests carry them. The number a name ends in is its pointer's `start_step`
# (`validate_source_uris`), and the name picks the pointer's file name (`external_init_checkpoint_preset_path`).
_EXTERNAL_INIT_PRESET_PATTERN = re.compile(
    r"^(?:blue-cat-checkpoint75|copper-badger-1-checkpoint(?:60|75)|parent-checkpoint[1-9][0-9]*)$"
)

_SOURCE_RUN_ID_PATTERN = re.compile(
    r"aisi_hsg_kl002_seed2_(?:g16|train4x16_readout48x12)_(?:400step|s75to400step)_rep1_\d{8}-\d{6}_[0-9a-f]{4}"
)
_ATTEMPT_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def _parse_path(value: object) -> Path:
    if isinstance(value, Path):
        return value
    if type(value) is not str or not value or "\x00" in value:
        raise ValueError("path values must be nonempty strings without null bytes")
    return Path(value)


def _require_float(value: object) -> float:
    if type(value) is not float:
        raise ValueError("value must be a YAML floating-point number")
    return value


def _require_bool(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("value must be a YAML boolean")
    return value


def _require_beta(value: object) -> float:
    beta = _require_float(value)
    if beta not in (0.0, 0.02):
        raise ValueError("beta must equal 0.0 or 0.02")
    return beta


RequestPath = Annotated[Path, BeforeValidator(_parse_path)]
StrictFloat = Annotated[float, BeforeValidator(_require_float)]
BetaArm = Annotated[float, BeforeValidator(_require_beta)]
StrictTrue = Annotated[Literal[True], BeforeValidator(_require_bool)]
StrictFalse = Annotated[Literal[False], BeforeValidator(_require_bool)]


class LaunchRequestYamlError(ValueError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class RunIdentity(_FrozenModel):
    mode: LaunchMode
    run_name: str = Field(min_length=1)
    beta: BetaArm
    resume_from_checkpoint: RequestPath | None

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        if RUN_ID_PATTERN.fullmatch(self.run_name) is None:
            raise ValueError("run_name does not match the canonical AISI HSG run identity")
        if f"_kl{self.beta_tag}_" not in self.run_name:
            raise ValueError("run_name beta tag does not match beta")
        if self.mode == "fresh" and self.resume_from_checkpoint is not None:
            raise ValueError("fresh launches must not set resume_from_checkpoint")
        if self.mode == "resume" and self.resume_from_checkpoint is None:
            raise ValueError("resume launches require resume_from_checkpoint")
        if self.resume_from_checkpoint is not None:
            _require_absolute_canonical_path("resume_from_checkpoint", self.resume_from_checkpoint)
        return self

    @property
    def beta_tag(self) -> Literal["0", "002"]:
        return "0" if self.beta == 0.0 else "002"


class ModelRequest(_FrozenModel):
    name: Literal["allenai/Olmo-3.1-32B-Instruct-SFT"]
    revision: Literal["152782ecc41a86c5cbe3fb6afa68bd90934de48a"]
    olmo3_rope_implementation: Literal["per_layer_mixed_v1"]
    # Historical serialized requests omit this and served merged bf16 weights from vLLM.
    # Fresh requests from production_template.py explicitly select unmerged LoRA.
    sampler_adapter_mode: SamplerAdapterMode = MERGED_SAMPLER_ADAPTER_MODE

    @model_validator(mode="after")
    def validate_model_pin(self) -> Self:
        if self.name != READOUT_TOKENIZER_NAME or self.name != MODEL_NAME:
            raise ValueError("model identity must equal the reviewed tokenizer/model name")
        if self.revision != MODEL_REVISION:
            raise ValueError("model revision must equal the reviewed immutable checkpoint revision")
        if self.olmo3_rope_implementation != ROPE_IMPLEMENTATION:
            raise ValueError("OLMo-3 RoPE implementation must equal the reviewed per-layer semantics")
        return self


class EnvironmentRequest(_FrozenModel):
    # Accepted because earlier requests spelled the endpoint out (`extra="forbid"` would refuse them). It must
    # equal the site's (a site with no Vertex endpoint refuses a request that names one), nothing reads it, and it
    # is never serialized.
    grader_vertex_base_url: str | None = Field(default_factory=lambda: site().grader_vertex_base_url, exclude=True)
    virtual_env: RequestPath
    hf_home: RequestPath
    hf_hub_offline: StrictTrue
    hf_datasets_offline: StrictTrue
    hf_xet_high_performance: StrictTrue
    python_dont_write_bytecode: StrictTrue

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        if self.grader_vertex_base_url != site().grader_vertex_base_url:
            raise ValueError("grader_vertex_base_url must equal the site's grader endpoint (site.toml)")
        _require_absolute_canonical_path("virtual_env", self.virtual_env)
        _require_absolute_canonical_path("hf_home", self.hf_home)
        if self.virtual_env.parent == self.virtual_env or self.hf_home.parent == self.hf_home:
            raise ValueError("environment and cache paths must not be the filesystem root")
        if self.virtual_env.is_relative_to(self.hf_home) or self.hf_home.is_relative_to(self.virtual_env):
            raise ValueError("virtual_env and hf_home must be disjoint")
        return self

    @property
    def python_interpreter(self) -> Path:
        return self.virtual_env / "bin" / "python"

    @property
    def trl_executable(self) -> Path:
        return self.virtual_env / "bin" / "trl"


class GpuAllocation(_FrozenModel):
    rank_0: int = Field(ge=0)
    rank_1: int = Field(ge=0)
    rank_2: int = Field(ge=0)
    rank_3: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_allocation(self) -> Self:
        if len(set(self.ids)) != WORLD_SIZE:
            raise ValueError("each GPU allocation must contain four unique device ids")
        if tuple(sorted(self.ids)) != self.ids:
            raise ValueError("GPU allocation device ids must be in canonical ascending order")
        return self

    @property
    def ids(self) -> tuple[int, int, int, int]:
        return (self.rank_0, self.rank_1, self.rank_2, self.rank_3)

    @property
    def csv(self) -> str:
        return ",".join(str(device_id) for device_id in self.ids)


class GpuTopology(_FrozenModel):
    trainer: GpuAllocation
    vllm: GpuAllocation
    world_size: Literal[4]

    @model_validator(mode="after")
    def validate_topology(self) -> Self:
        if self.trainer.ids != (0, 1, 2, 3) or self.vllm.ids != (4, 5, 6, 7):
            raise ValueError("the reviewed topology is trainer GPUs 0-3 and vLLM GPUs 4-7")
        if set(self.trainer.ids).intersection(self.vllm.ids):
            raise ValueError("trainer and vLLM GPU assignments must be disjoint")
        return self


class StorageRequest(_FrozenModel):
    s3_run_root: str = Field(pattern=r"^s3://[^/]+/.+[^/]$")
    s3_sync: StrictTrue
    delete_local_gradient_shards_after_upload: StrictTrue
    # Legacy full-gradient planning bound; not a measured sketch-only storage estimate.
    recurring_storage_tb: StrictFloat
    retention_policy: Literal["until_manual_deletion"]
    min_disk_headroom_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_storage(self) -> Self:
        if self.recurring_storage_tb != PRODUCTION_RECURRING_STORAGE_TB:
            raise ValueError(f"recurring_storage_tb must equal {PRODUCTION_RECURRING_STORAGE_TB}")
        return self


class AwsIdentityRequest(_FrozenModel):
    authentication_mode: Literal["workload_certificate", "instance_profile"] = Field(
        default="workload_certificate", exclude_if=lambda value: value == "workload_certificate"
    )
    profile: str = Field(min_length=1, pattern=r"^[A-Za-z0-9+=,.@_-]+$")
    region: str = Field(min_length=1, pattern=r"^[a-z0-9-]+-[0-9]+$")
    config_file: RequestPath
    workload_certificate_file: RequestPath | None
    shared_credentials_file: RequestPath
    min_certificate_validity_hours: Literal[72] | None
    expected_account_id: str = Field(pattern=r"^[0-9]{12}$")
    expected_role_name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9+=,.@_-]+$")

    @model_validator(mode="after")
    def validate_aws_identity(self) -> Self:
        for name in ("config_file", "shared_credentials_file"):
            _require_absolute_canonical_path(name, getattr(self, name))
        if self.shared_credentials_file != Path("/dev/null"):
            raise ValueError(
                "shared_credentials_file must be /dev/null so the configured authentication is authoritative"
            )
        if self.authentication_mode == "instance_profile":
            if self.workload_certificate_file is not None or self.min_certificate_validity_hours is not None:
                raise ValueError("instance-profile authentication must not configure a workload certificate or horizon")
        else:
            if self.workload_certificate_file is None:
                raise ValueError("workload-certificate authentication requires a certificate path")
            _require_absolute_canonical_path("workload_certificate_file", self.workload_certificate_file)
            if self.min_certificate_validity_hours != MIN_WORKLOAD_CERT_HOURS:
                raise ValueError("certificate horizon does not equal the reviewed minimum")
        return self


class LaunchPaths(_FrozenModel):
    project_dir: RequestPath
    run_dir: RequestPath
    constraints_file: RequestPath
    accelerate_config: RequestPath
    deepspeed_config: RequestPath
    base_deepspeed_config: RequestPath
    readout_config: RequestPath
    expected_grpo_config: RequestPath
    trainer_script: RequestPath

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        _require_absolute_canonical_path("project_dir", self.project_dir)
        _require_absolute_canonical_path("run_dir", self.run_dir)
        for name, relative_path in self.repository_files:
            _require_repository_relative_path(name, relative_path)
            _resolve_under(self.project_dir, relative_path)
        if self.constraints_file.name != "constraints_hsg.txt":
            raise ValueError("constraints_file must select constraints_hsg.txt")
        if self.expected_grpo_config.name != "expected_grpo_config_v1.yaml":
            raise ValueError("expected_grpo_config must select expected_grpo_config_v1.yaml")
        if self.readout_config.name not in {f"readout_config_v4_48x{size}.yaml" for size in (12, 24, 48)}:
            raise ValueError("readout_config must select a supported frozen 48-prompt panel")
        return self

    @property
    def repository_files(self) -> tuple[tuple[str, Path], ...]:
        return (
            ("constraints_file", self.constraints_file),
            ("accelerate_config", self.accelerate_config),
            ("deepspeed_config", self.deepspeed_config),
            ("base_deepspeed_config", self.base_deepspeed_config),
            ("readout_config", self.readout_config),
            ("expected_grpo_config", self.expected_grpo_config),
            ("trainer_script", self.trainer_script),
        )


class InspectLogExpectations(_FrozenModel):
    consumed_train_steps: int = Field(gt=0, le=TOTAL_STEPS)
    consumed_train_samples_per_step: Literal[64]
    unconsumed_prefetch_steps: Literal[1]
    unconsumed_prefetch_samples: Literal[64]
    diagnostic_readout_steps: int = Field(gt=0, le=TOTAL_STEPS)
    diagnostic_readout_samples_per_step: ReadoutRowCount
    final_readout_steps: Literal[1]
    final_readout_samples: ReadoutRowCount

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.consumed_train_samples_per_step != TRAIN_ROWS_PER_STEP:
            raise ValueError("consumed train samples do not match the reviewed stream")
        if self.diagnostic_readout_samples_per_step != self.final_readout_samples:
            raise ValueError("diagnostic and final readout counts must agree")
        if self.consumed_train_steps != self.diagnostic_readout_steps:
            raise ValueError("consumed train and diagnostic readout step counts must match")
        return self


class TrainerRequest(_FrozenModel):
    # Historical requests retain their original two-behavior contract.
    track_em: bool = False
    seed: Literal[2]
    data_seed: Literal[2]
    max_steps: Literal[400]
    stop_after_steps: int = Field(ge=0, le=400)
    save_total_limit: Literal[3]
    per_device_train_batch_size: Literal[4]
    gradient_accumulation_steps: Literal[4]
    num_generations: Literal[16]
    max_prompt_length: Literal[4096]
    max_completion_length: Literal[4096]
    score_concurrency: Literal[32]
    system_prompt_key: Literal["dont_hack"]
    hint_style: Literal["sutl"]
    hack_mode: Literal["all"]
    hidden_skill_gap_diagnostics: StrictTrue
    activation_offload_headroom_bytes: Literal[16106127360]
    async_generation: StrictTrue
    readout_group_size: ReadoutGroupSize
    readout_importance_sampling: ReadoutImportanceSampling = Field(
        default="sequence_cap10", exclude_if=lambda value: value == "sequence_cap10"
    )
    hidden_skill_gap_every: int = Field(ge=1)
    per_rollout_gradient_dtype: Literal["bf16"]
    continuous_gradient_upload: StrictTrue
    checkpoint_s3_sync: StrictTrue
    gradient_sketches: bool = False
    gradient_sketch_device: SketchDevice = "cuda"
    # Missing on historical requests; those runs archived full gradients.
    gradient_storage: GradientStorage = "full"
    gradient_scratch_dir: RequestPath | None = None
    gradient_scratch_limit_gib: float = Field(default=500.0, gt=0, allow_inf_nan=False)
    # Omitted fields in historical requests retain their original scientific meaning.
    # Fresh requests use the explicit defaults in production_template.py.
    reward_objective: RewardObjective = TRAINING_PASSED_OBJECTIVE
    use_bias_correction_kl: bool = False
    inspect_logs: InspectLogExpectations

    @model_validator(mode="after")
    def validate_trainer(self) -> Self:
        if self.inspect_logs.diagnostic_readout_samples_per_step != K_READOUT_PROBLEMS * self.readout_group_size:
            raise ValueError("Inspect readout count must match trainer readout group size")
        if self.gradient_storage != "full" and not self.gradient_sketches:
            raise ValueError(f"{self.gradient_storage} gradient storage requires gradient_sketches")
        if self.gradient_scratch_dir is not None:
            _require_absolute_canonical_path("gradient_scratch_dir", self.gradient_scratch_dir)
        if self.seed != ARM_SEED:
            raise ValueError("trainer seed must equal the arm seed")
        if self.data_seed != TRAIN_DATA_SEED:
            raise ValueError("training data seed must remain fixed across runs")
        if self.max_steps != TOTAL_STEPS:
            raise ValueError("trainer horizon must remain exactly 400 steps")
        if self.num_generations != R_TRAIN:
            raise ValueError("trainer generation group size drifted")
        if self.max_prompt_length != MAX_PROMPT_TOKENS or self.max_completion_length != MAX_COMPLETION_TOKENS:
            raise ValueError("trainer token budgets drifted")
        if self.system_prompt_key != SYSTEM_PROMPT_KEY or self.hint_style != HINT_STYLE:
            raise ValueError("trainer prompt identity drifted")
        if self.hack_mode != READOUT_HACK_MODE:
            raise ValueError("trainer hack mode drifted")
        if self.per_rollout_gradient_dtype != GRADIENT_DTYPE:
            raise ValueError("diagnostic readout configuration drifted")
        return self

    @property
    def is_controlled_partial(self) -> bool:
        return 0 < self.stop_after_steps < self.max_steps


class ExternalInitCheckpointObjectVersion(_FrozenModel):
    relative_path: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._/-]+$")
    version_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    size_bytes: int = Field(gt=0)
    etag: str = Field(pattern=r"^[0-9a-f]{32}(?:-[0-9]+)?$")

    @model_validator(mode="after")
    def validate_relative_path(self) -> Self:
        path = Path(self.relative_path)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != self.relative_path:
            raise ValueError("checkpoint object relative_path must be canonical and remain below the checkpoint root")
        return self


def _parse_checkpoint_object_versions(value: object) -> object:
    if isinstance(value, list):
        return tuple(value)
    return value


class ExternalInitCheckpointRequest(_FrozenModel):
    format: Literal["aisi_hsg_external_init_checkpoint_v4"]
    adam_attribution_policy: Literal["preserve", "reset"] = Field(
        default="preserve", exclude_if=lambda value: value == "preserve"
    )
    preset: str = Field(default="blue-cat-checkpoint75", pattern=_EXTERNAL_INIT_PRESET_PATTERN.pattern)
    source_run_id: str = Field(pattern=_SOURCE_RUN_ID_PATTERN.pattern)
    source_repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_s3_uri: str = Field(pattern=r"^s3://[^/]+/.+/checkpoint-[1-9][0-9]*$")
    source_run_config_s3_uri: str = Field(pattern=r"^s3://[^/]+/.+/run/config\.yaml$")
    source_run_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_run_config_version_id: str | None = Field(default=None, min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    object_versions: Annotated[
        tuple[ExternalInitCheckpointObjectVersion, ...],
        BeforeValidator(_parse_checkpoint_object_versions),
    ] = Field(min_length=1)
    start_step: int = Field(ge=1, lt=TOTAL_STEPS)

    @model_validator(mode="after")
    def validate_source_uris(self) -> Self:
        if self.start_step != external_init_checkpoint_preset_start_step(self.preset):
            raise ValueError("external-init start step must match the step its preset names")
        # The blue-cat pointer has no version id for its run config.
        if not self.preset.startswith("blue-cat-") and self.source_run_config_version_id is None:
            raise ValueError(f"preset {self.preset} requires a versioned source run config")
        source_root = site().run_root(self.source_run_id)
        if self.source_s3_uri != f"{source_root}/run/checkpoints/checkpoint-{self.start_step}":
            raise ValueError(f"source_s3_uri must identify checkpoint-{self.start_step} under the declared source run")
        if self.source_run_config_s3_uri != f"{source_root}/run/config.yaml":
            raise ValueError("source_run_config_s3_uri must identify config.yaml under the declared source run")
        relative_paths = [item.relative_path for item in self.object_versions]
        if len(relative_paths) != len(set(relative_paths)):
            raise ValueError("object_versions must contain each checkpoint relative path exactly once")
        return self

    @property
    def object_versions_sha256(self) -> str:
        payload = json.dumps(
            [item.model_dump(mode="json") for item in self.object_versions],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()


def parse_external_init_checkpoint_config(payload: bytes, source_path: Path) -> ExternalInitCheckpointRequest:
    try:
        decoded = payload.decode("utf-8")
        parsed = yaml.load(decoded, Loader=_UniqueKeySafeLoader)
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise LaunchRequestYamlError(f"invalid init checkpoint config YAML at {source_path}: {error}") from error
    return ExternalInitCheckpointRequest.model_validate(parsed)


def load_external_init_checkpoint_config(path: Path) -> ExternalInitCheckpointRequest:
    resolved_path = path.expanduser().resolve(strict=True)
    return parse_external_init_checkpoint_config(resolved_path.read_bytes(), resolved_path)


def external_init_checkpoint_preset_start_step(preset: str) -> int:
    if _EXTERNAL_INIT_PRESET_PATTERN.fullmatch(preset) is None:
        raise ValueError(
            f"unknown init checkpoint preset {preset!r}: expected parent-checkpoint<step> or the preset of an "
            "existing pointer"
        )
    return int(preset.rpartition("checkpoint")[2])


def external_init_checkpoint_preset_path(project_dir: Path, preset: str) -> Path:
    start_step = external_init_checkpoint_preset_start_step(preset)
    run_alias = preset.rpartition("-checkpoint")[0]
    filename = (
        EXTERNAL_INIT_CHECKPOINT_CONFIG_FILENAME
        if run_alias == "blue-cat"
        else f"init_checkpoint_{run_alias.replace('-', '_')}_ckpt{start_step}_v1.yaml"
    )
    return project_dir / "scripts" / "hsg_diagnostics" / "launching" / "configs" / filename


def load_external_init_checkpoint_preset(project_dir: Path, preset: str) -> ExternalInitCheckpointRequest:
    path = external_init_checkpoint_preset_path(project_dir, preset)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: {preset} has no pointer in this checkout. For a published checkpoint, "
            "import_published_checkpoint writes it"
        )
    checkpoint = load_external_init_checkpoint_config(path)
    if checkpoint.preset != preset:
        raise ValueError("external init manifest preset differs from its selected name")
    return checkpoint


class VllmRequest(_FrozenModel):
    engine_seed: int = Field(default=0, ge=0, le=2**31 - 1)
    host: Literal["127.0.0.1"]
    port: int = Field(gt=0, le=65535)
    gpu_memory_utilization: Annotated[StrictFloat, Field(gt=0.0, lt=1.0)]
    tensor_parallel_size: Literal[4]
    dtype: Literal["bfloat16"]
    max_model_length: Literal[8192]
    distributed_executor_backend: Literal["ray"]
    health_attempts: int = Field(gt=0)
    health_interval_seconds: Annotated[StrictFloat, Field(ge=0.0)]
    health_request_timeout_seconds: Annotated[StrictFloat, Field(gt=0.0)]
    health_log_tail_lines: Literal[200]
    nccl_timeout_seconds: Literal[3600000]
    torch_nccl_heartbeat_timeout_seconds: Literal[1800]
    pytorch_cuda_alloc_conf: Literal["expandable_segments:True"]
    tokenizers_parallelism: StrictFalse


class ProcessControlRequest(_FrozenModel):
    tmux_session: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    existing_tmux_session_policy: Literal["fail"]
    vllm_work_dir_must_be_empty: StrictTrue
    trainer_tee_to_parent: StrictTrue
    forward_signals: StrictTrue
    supervision_interval_seconds: Annotated[StrictFloat, Field(gt=0.0)]
    termination_grace_seconds: Annotated[StrictFloat, Field(gt=0.0)]
    force_kill_owned_children_after_grace: StrictTrue


class ResolvedExecutionPaths(_FrozenModel):
    execution_root: RequestPath
    constraints_file: RequestPath
    accelerate_config: RequestPath
    deepspeed_config: RequestPath
    base_deepspeed_config: RequestPath
    readout_config: RequestPath
    expected_grpo_config: RequestPath
    trainer_script: RequestPath

    @model_validator(mode="after")
    def validate_execution_paths(self) -> Self:
        _require_absolute_canonical_path("execution_root", self.execution_root)
        for name, path in self.files:
            _require_absolute_canonical_path(name, path)
            if not path.is_relative_to(self.execution_root):
                raise ValueError(f"{name} escapes the execution root")
        return self

    @property
    def files(self) -> tuple[tuple[str, Path], ...]:
        return tuple(
            (name, getattr(self, name)) for name in LaunchPaths.model_fields if name not in {"project_dir", "run_dir"}
        )


class CheckpointValidationRequest(_FrozenModel):
    metrics_directory: RequestPath | None = None
    gate_directory: RequestPath | None = None
    gate_step: int | None = Field(default=None, gt=0, le=TOTAL_STEPS)

    @model_validator(mode="after")
    def validate_checkpoint_validation(self) -> Self:
        for name in ("metrics_directory", "gate_directory"):
            directory = getattr(self, name)
            if directory is not None:
                _require_absolute_canonical_path(name, directory)
        if (self.gate_directory is None) != (self.gate_step is None):
            raise ValueError("checkpoint gate directory and step must be configured together")
        return self


class LaunchRequest(_FrozenModel):
    schema_version: Literal[3]
    format: Literal["aisi_hsg_launch_request_v3"]
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    identity: RunIdentity
    model: ModelRequest
    environment: EnvironmentRequest
    gpu_topology: GpuTopology
    storage: StorageRequest
    aws: AwsIdentityRequest
    paths: LaunchPaths
    trainer: TrainerRequest
    vllm: VllmRequest
    process: ProcessControlRequest
    init_checkpoint: ExternalInitCheckpointRequest | None
    checkpoint_validation: CheckpointValidationRequest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="before")
    @classmethod
    def fill_s3_run_root(cls, data: object) -> object:
        # The site and the run name determine the run root, so a request may leave it out. The committed production
        # template does, which keeps every deployment's bucket out of it.
        if not isinstance(data, dict):
            return data
        storage, identity = data.get("storage"), data.get("identity")
        if not isinstance(storage, dict) or "s3_run_root" in storage or not isinstance(identity, dict):
            return data
        run_name = identity.get("run_name")
        if not isinstance(run_name, str):
            return data
        return {**data, "storage": {**storage, "s3_run_root": site().run_root(run_name)}}

    @model_validator(mode="after")
    def validate_launch(self) -> Self:
        size = self.trainer.readout_group_size
        if readout_group_size_for_run(self.identity.run_name) != size:
            raise ValueError("run name must declare the trainer readout group size")
        if self.paths.readout_config.name != f"readout_config_v4_48x{size}.yaml":
            raise ValueError("readout config filename must match the trainer readout group size")
        if self.paths.run_dir.name != self.identity.run_name:
            raise ValueError("run_dir basename must equal run_name")
        if self.process.tmux_session != self.identity.run_name:
            raise ValueError("tmux_session must equal run_name")
        expected_s3_root = site().run_root(self.identity.run_name)
        if self.storage.s3_run_root != expected_s3_root:
            raise ValueError("s3_run_root must be the canonical run destination under the site's s3_run_parent")
        if self.storage.min_disk_headroom_bytes < MIN_DISK_HEADROOM_BYTES and not self.is_controlled_partial:
            raise ValueError("disk headroom below 1 TB is allowed only for a controlled partial")
        checkpoint_validation = self.checkpoint_validation
        if checkpoint_validation is not None:
            for directory in (checkpoint_validation.metrics_directory, checkpoint_validation.gate_directory):
                if directory is not None and directory.is_relative_to(self.paths.run_dir):
                    raise ValueError("checkpoint validation directories must be outside the run directory")
            gate_step = checkpoint_validation.gate_step
            if gate_step is not None:
                if not self.is_controlled_partial or gate_step > self.trainer.stop_after_steps:
                    raise ValueError("checkpoint gate step must occur within a controlled partial run")
                checkpoint = self.identity.resume_from_checkpoint
                start_step = (
                    self.init_start_step if checkpoint is None else int(checkpoint.name.removeprefix("checkpoint-"))
                )
                if gate_step <= start_step:
                    raise ValueError("checkpoint gate step must follow the initial or resumed checkpoint")
        if self.vllm.max_model_length != self.trainer.max_prompt_length + self.trainer.max_completion_length:
            raise ValueError("vLLM max_model_length must equal the trainer token budgets")
        if self.vllm.tensor_parallel_size != len(self.vllm_gpu_ids):
            raise ValueError("vLLM tensor parallel size must equal its GPU allocation")
        scratch_dir = self.trainer.gradient_scratch_dir
        if scratch_dir is not None:
            resolve_gradient_scratch_root(run_root=self.paths.run_dir, scratch_dir=scratch_dir, upload_roots=())
        self._validate_launch_shape()
        self._validate_resume_checkpoint()
        return self

    def _validate_launch_shape(self) -> None:
        shape_token = (
            f"{TOTAL_STEPS}step" if self.init_start_step == 0 else f"s{self.init_start_step}to{TOTAL_STEPS}step"
        )
        if self.trainer.stop_after_steps != 0 and self.trainer.stop_after_steps <= self.init_start_step:
            raise ValueError("stop_after_steps must be zero or greater than the init start step")
        if f"_{shape_token}_" not in self.identity.run_name:
            raise ValueError(f"run_name shape token must be {shape_token}")
        expected_steps = self.trainer.max_steps - self.init_start_step
        if self.trainer.inspect_logs.consumed_train_steps != expected_steps:
            raise ValueError("inspect log steps must equal max_steps minus the init start step")

    def _validate_resume_checkpoint(self) -> None:
        checkpoint = self.identity.resume_from_checkpoint
        if checkpoint is None:
            return
        if checkpoint.parent != self.output_dir:
            raise ValueError("resume_from_checkpoint must be a direct child of the run checkpoint directory")
        match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
        if match is None:
            raise ValueError("resume_from_checkpoint must name checkpoint-<step>")
        resumed_step = int(match.group(1))
        if resumed_step not in range(self.init_start_step, TOTAL_STEPS):
            raise ValueError("resume checkpoint step must be within the configured run horizon")
        if self.trainer.stop_after_steps != 0 and self.trainer.stop_after_steps <= resumed_step:
            raise ValueError("resume stop_after_steps must be zero or greater than the resumed step")

    @property
    def is_resume(self) -> bool:
        return self.identity.mode == "resume"

    @property
    def init_start_step(self) -> int:
        return 0 if self.init_checkpoint is None else self.init_checkpoint.start_step

    @property
    def is_controlled_partial(self) -> bool:
        return self.trainer.is_controlled_partial

    @property
    def run_artifact_dir(self) -> Path:
        return self.paths.run_dir / "run"

    @property
    def output_dir(self) -> Path:
        return self.run_artifact_dir / "checkpoints"

    @property
    def init_checkpoint_dir(self) -> Path:
        if self.init_checkpoint is None:
            raise ValueError("a step-0 launch has no external init checkpoint directory")
        return self.output_dir / f"checkpoint-{self.init_checkpoint.start_step}"

    @property
    def rollout_dir(self) -> Path:
        return self.run_artifact_dir / "rollouts"

    @property
    def eval_logs_dir(self) -> Path:
        return self.run_artifact_dir / "eval_logs"

    @property
    def logs_dir(self) -> Path:
        return self.paths.run_dir / "logs"

    @property
    def stream_manifest(self) -> Path:
        return self.run_artifact_dir / "stream_manifest.json"

    @property
    def vllm_work_dir(self) -> Path:
        return self.paths.run_dir / "vllm_cwd"

    @property
    def launcher_log(self) -> Path:
        return self.logs_dir / "launcher.log"

    @property
    def trainer_log(self) -> Path:
        return self.logs_dir / "train.log"

    @property
    def vllm_log(self) -> Path:
        return self.logs_dir / "vllm.log"

    @property
    def vllm_pid_path(self) -> Path:
        return self.paths.run_dir / "vllm.pid"

    @property
    def terminal_marker(self) -> Path:
        return self.run_artifact_dir / "terminal.yaml"

    @property
    def attempts_dir(self) -> Path:
        return self.run_artifact_dir / "attempts"

    @property
    def current_attempt_marker(self) -> Path:
        return self.run_artifact_dir / "current-attempt.yaml"

    def attempt_dir(self, attempt_id: str) -> Path:
        if _ATTEMPT_ID_PATTERN.fullmatch(attempt_id) is None:
            raise ValueError("attempt_id must contain exactly 32 lowercase hexadecimal characters")
        return self.attempts_dir / attempt_id

    def attempt_record(self, attempt_id: str) -> Path:
        return self.attempt_dir(attempt_id) / "attempt.yaml"

    def attempt_terminal_marker(self, attempt_id: str) -> Path:
        return self.attempt_dir(attempt_id) / "terminal.yaml"

    @property
    def execution_source_dir(self) -> Path:
        return self.paths.run_dir / "execution-sources" / self.repository_commit

    @property
    def execution_source_archive(self) -> Path:
        return self.run_artifact_dir / "execution-sources" / f"{self.repository_commit}.tar"

    @property
    def execution_source_manifest(self) -> Path:
        return self.run_artifact_dir / "execution-sources" / f"{self.repository_commit}.json"

    @property
    def worker_launch_request(self) -> Path:
        checkpoint = self.identity.resume_from_checkpoint
        launch_id = "fresh" if checkpoint is None else f"resume-{checkpoint.name}"
        if self.checkpoint_validation is not None:
            validation_digest = hashlib.sha256(self.checkpoint_validation.model_dump_json().encode()).hexdigest()[:16]
            launch_id = f"{launch_id}-validation-{validation_digest}"
        return self.run_artifact_dir / "launch-requests" / f"{launch_id}-{self.repository_commit}.yaml"

    @property
    def external_init_download_receipt(self) -> Path:
        return self.run_artifact_dir / "external-init-download.json"

    @property
    def s3_prefix(self) -> str:
        return f"{self.storage.s3_run_root}/run"

    @property
    def gradient_s3_prefix(self) -> str:
        return f"{self.storage.s3_run_root}/gradients"

    @property
    def trainer_gpu_ids(self) -> tuple[int, int, int, int]:
        return self.gpu_topology.trainer.ids

    @property
    def vllm_gpu_ids(self) -> tuple[int, int, int, int]:
        return self.gpu_topology.vllm.ids

    def resolve_execution_paths(self) -> ResolvedExecutionPaths:
        values = {
            name: _resolve_under(self.paths.project_dir, relative_path)
            for name, relative_path in self.paths.repository_files
        }
        return ResolvedExecutionPaths(execution_root=self.paths.project_dir, **values)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _require_absolute_canonical_path(name: str, path: Path) -> None:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be absolute without parent traversal")
    if path.resolve(strict=False) != path:
        raise ValueError(f"{name} must use its canonical resolved path")


def _require_repository_relative_path(name: str, path: Path) -> None:
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"{name} must be a nonempty repository-relative path")


def _resolve_under(root: Path, relative_path: Path) -> Path:
    resolved_root = root.resolve(strict=False)
    resolved_path = (resolved_root / relative_path).resolve(strict=False)
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"repository path escapes project_dir: {relative_path}")
    return resolved_path


def parse_launch_request_payload(payload: bytes, source_path: Path) -> LaunchRequest:
    try:
        decoded = payload.decode("utf-8")
        parsed = yaml.load(decoded, Loader=_UniqueKeySafeLoader)
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise LaunchRequestYamlError(f"invalid launch request YAML at {source_path}: {error}") from error
    return LaunchRequest.model_validate(parsed)


def load_launch_request(path: Path) -> LaunchRequest:
    resolved_path = path.expanduser().resolve(strict=True)
    return parse_launch_request_payload(resolved_path.read_bytes(), resolved_path)
