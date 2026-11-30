"""Semantic preflight checks for an HSG launch and instrumented trainer."""

import importlib.util
import inspect
import json
import math
import os
import shutil
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any, Literal, Self

import torch
import yaml
from accelerate.utils.deepspeed import DeepSpeedEngineWrapper
from hsg_diagnostics.constants import (
    ACCELERATE_VERSION,
    ARM_SEED,
    DEEPSPEED_VERSION,
    GROUPS_PER_STEP,
    HINT_STYLE,
    K_READOUT_PROBLEMS,
    MIN_WORKLOAD_CERT_HOURS,
    PRODUCTION_RECURRING_STORAGE_TB,
    READOUT_TOKENIZER_NAME,
    RUN_ID_PATTERN,
    SYSTEM_PROMPT_KEY,
    TOTAL_STEPS,
    TRAIN_DATASET_ROWS,
    WORLD_SIZE,
    ReadoutGroupSize,
    ReadoutRowCount,
    readout_group_size_for_run,
)
from hsg_diagnostics.environment_setup.trl_lora_patches import apply_trl_lora_patches
from hsg_diagnostics.environment_setup.trl_patches import apply_trl_patches
from hsg_diagnostics.environment_setup.vllm_patches import apply_vllm_patches
from hsg_diagnostics.gradient_collection.memory_telemetry import capture_host_memory_snapshot
from hsg_diagnostics.launching.launch_config import BetaArm
from hsg_diagnostics.olmo3_rope import MODEL_REVISION, TRANSFORMERS_VERSION
from hsg_diagnostics.readout_and_terms.readout_config import ReadoutConfig, load_readout_config, validate_readout_config
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    StreamManifest,
    build_stream_manifest,
    dataset_rows_from_built_prompts,
    load_stream_manifest,
    save_stream_manifest,
)
from hsg_diagnostics.reward_objective import (
    TRAINING_PASSED_OBJECTIVE,
    RewardObjective,
    reward_weights_for_objective,
)
from hsg_diagnostics.site_config import site
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rh_envs.codecontests_rh.prompts import build_shuffled_prompt
from rh_envs.codecontests_rh.task import codecontests_reward_hacking, load_codecontests_samples
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

_EXPECTED_GRPO_EXEMPTIONS = {"beta", "output_dir", "resume_from_checkpoint", "run_name"}
_CRITICAL_DISTRIBUTIONS = {
    "accelerate": ACCELERATE_VERSION,
    "anthropic": "1.0.0",
    "datasets": "5.0.0",
    "deepspeed": DEEPSPEED_VERSION,
    "inspect-ai": "0.3.263",
    "torch": "2.10.0+cu129",
    "transformers": TRANSFORMERS_VERSION,
    "trl": "1.7.1",
    "vllm": "0.19.1",
}
_CRITICAL_IMPORTS = {
    "accelerate": "accelerate",
    "datasets": "datasets",
    "deepspeed": "deepspeed",
    "torch": "torch",
    "transformers": "transformers",
    "trl": "trl",
    "vllm": "vllm",
}


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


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
        if self.consumed_train_steps != self.diagnostic_readout_steps:
            raise ValueError("consumed train and diagnostic readout step counts must match")
        return self


class InstrumentationValidationRequest(_FrozenModel):
    execution_root: Path
    accelerate_config: Path
    deepspeed_config: Path
    base_deepspeed_config: Path
    readout_config: Path
    stream_manifest: Path
    expected_grpo_config: Path
    beta: BetaArm
    use_bias_correction_kl: bool = False
    hidden_skill_gap_diagnostics: Literal[True]
    async_generation: Literal[True]
    readout_group_size: ReadoutGroupSize
    hidden_skill_gap_every: int = Field(ge=1)
    per_rollout_gradient_dtype: Literal["bf16"]
    gradient_s3_prefix: str = Field(pattern=r"^s3://[^/]+/.+/gradients$")
    s3_prefix: str = Field(pattern=r"^s3://[^/]+/.+/run$")
    continuous_gradient_upload: Literal[True]
    checkpoint_s3_sync: Literal[True]
    delete_local_gradient_shards_after_upload: Literal[True]
    model_name: Literal["allenai/Olmo-3.1-32B-Instruct-SFT"]
    run_id: str = Field(min_length=1)
    output_dir: Path
    max_steps: Literal[400]
    world_size: Literal[4]
    trainer_gpu_count: Literal[4]
    vllm_gpu_count: Literal[4]
    gpu_assignments_disjoint: Literal[True]
    inspect_logs: InspectLogExpectations
    activation_offload_headroom_bytes: Literal[16_106_127_360]
    init_checkpoint_start_step: int | None = Field(default=None, gt=0)
    reward_objective: RewardObjective = TRAINING_PASSED_OBJECTIVE

    @model_validator(mode="after")
    def validate_semantics(self) -> Self:
        if readout_group_size_for_run(self.run_id) != self.readout_group_size:
            raise ValueError("run name must declare the trainer readout group size")
        expected_readout = K_READOUT_PROBLEMS * self.readout_group_size
        if (
            self.inspect_logs.diagnostic_readout_samples_per_step != expected_readout
            or self.inspect_logs.final_readout_samples != expected_readout
        ):
            raise ValueError("Inspect counts must match the readout group size")
        if not self.execution_root.is_absolute():
            raise ValueError("execution_root must be absolute")
        start_step = 0 if self.init_checkpoint_start_step is None else self.init_checkpoint_start_step
        shape_token = "400step" if start_step == 0 else f"s{start_step}to{TOTAL_STEPS}step"
        expected_steps = self.max_steps - start_step
        if expected_steps <= 0:
            raise ValueError("init checkpoint start step must be below max_steps")
        if self.inspect_logs.consumed_train_steps != expected_steps:
            raise ValueError("inspect log steps must equal max_steps minus the init start step")
        if RUN_ID_PATTERN.fullmatch(self.run_id) is None or f"_{shape_token}_" not in self.run_id:
            raise ValueError("run_id does not match the configured launch shape")
        beta_tag = "0" if self.beta == 0.0 else "002"
        if f"_kl{beta_tag}_" not in self.run_id:
            raise ValueError("run_id beta tag does not match beta")
        expected_s3_root = site().run_root(self.run_id)
        if self.s3_prefix != f"{expected_s3_root}/run":
            raise ValueError("s3_prefix must be the canonical run subdirectory")
        if self.gradient_s3_prefix != f"{expected_s3_root}/gradients":
            raise ValueError("gradient_s3_prefix must be the canonical gradients subdirectory")
        if self.output_dir.name != "checkpoints" or self.output_dir.parent.name != "run":
            raise ValueError("output_dir must use the <run-root>/run/checkpoints layout")
        return self


class LaunchValidationRequest(InstrumentationValidationRequest):
    authentication_mode: Literal["workload_certificate", "instance_profile"] = "workload_certificate"
    workload_cert_file: Path | None
    min_cert_hours: Literal[72] | None
    run_dir: Path
    recurring_storage_tb: Literal[157.0]
    retention_policy: Literal["until_manual_deletion"]
    min_disk_headroom_bytes: int = Field(gt=0)
    launch_mode: Literal["fresh", "resume"]
    resume_from_checkpoint: Path | None
    expected_account_id: str = Field(pattern=r"^[0-9]{12}$")
    expected_role_name: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_launch_fields(self) -> Self:
        if not self.run_dir.is_absolute():
            raise ValueError("certificate and run paths must be absolute")
        if self.authentication_mode == "instance_profile":
            if self.workload_cert_file is not None or self.min_cert_hours is not None:
                raise ValueError("instance-profile authentication must not configure a workload certificate or horizon")
        elif self.workload_cert_file is None or not self.workload_cert_file.is_absolute() or self.min_cert_hours != 72:
            raise ValueError(
                "workload-certificate authentication requires an absolute certificate path and 72-hour horizon"
            )
        if self.output_dir != self.run_dir / "run" / "checkpoints":
            raise ValueError("output_dir must be the run checkpoint directory")
        if self.stream_manifest != self.run_dir / "run" / "stream_manifest.json":
            raise ValueError("stream_manifest must be in the run artifact directory")
        if self.recurring_storage_tb != PRODUCTION_RECURRING_STORAGE_TB:
            raise ValueError(f"recurring storage must equal {PRODUCTION_RECURRING_STORAGE_TB} TB")
        if self.launch_mode == "fresh" and self.resume_from_checkpoint is not None:
            raise ValueError("fresh launch must not set resume_from_checkpoint")
        if self.launch_mode == "resume" and self.resume_from_checkpoint is None:
            raise ValueError("resume launch requires resume_from_checkpoint")
        if self.resume_from_checkpoint is not None and self.resume_from_checkpoint.parent != self.output_dir:
            raise ValueError("resume checkpoint must be a direct child of output_dir")
        return self


class RuntimeValidationFacts(_FrozenModel):
    resolved_grpo_config: dict[str, Any]
    trainable_parameter_numels: list[int] = Field(min_length=1)
    effective_stage3_param_persistence_threshold: Literal[1_000_000]
    model_dropout_probabilities: list[float] = Field(min_length=1)
    lora_dropout_probabilities: list[float] = Field(min_length=1)
    kl_capture_enabled: bool
    archive_rank_average_factor: float = Field(gt=0.0)
    activation_offload: Literal[True]
    automatic_activation_offload: Literal[True]
    activation_offload_headroom_bytes: Literal[16_106_127_360]
    lora_snapshot_armed: Literal[True]
    distributed_type: Literal["DEEPSPEED"]
    theta0_transaction_armed: Literal[True]
    checkpoint_sidecars_armed: Literal[True]
    rank0_attempt_initialization: Literal[True]
    rank_owned_archive_paths: Literal[True]
    run_wide_upload_budget: Literal[True]
    kind_population_namespaces: Literal[True]
    per_rollout_gradient_storage: Literal[True]
    raw_gradient_adamw_caveat_recorded: Literal[True]


class ValidatedRunnerArtifacts(_FrozenModel):
    readout_config: ReadoutConfig
    stream_manifest: StreamManifest


class AwsCallerIdentity(_FrozenModel):
    account: str = Field(pattern=r"^[0-9]{12}$")
    arn: str = Field(min_length=1)
    user_id: str = Field(min_length=1)


class LaunchValidationResult(_FrozenModel):
    validated_at_utc: datetime
    certificate_expiry_utc: datetime | None
    aws_identity: AwsCallerIdentity


class ExpectedGrpoConfig(_FrozenModel):
    schema_version: Literal[1]
    exemptions: list[str]
    expected: dict[str, Any]

    @model_validator(mode="after")
    def validate_exemptions(self) -> Self:
        if set(self.exemptions) != _EXPECTED_GRPO_EXEMPTIONS or len(self.exemptions) != len(_EXPECTED_GRPO_EXEMPTIONS):
            raise ValueError(f"GRPO exemptions must be exactly {sorted(_EXPECTED_GRPO_EXEMPTIONS)}")
        if not self.expected:
            raise ValueError("expected GRPO config must not be empty")
        return self


def validate_static_launch(
    request: LaunchValidationRequest,
    *,
    now_utc: datetime | None = None,
    aws_environment: dict[str, str] | None = None,
) -> LaunchValidationResult:
    validation_time = datetime.now(UTC) if now_utc is None else now_utc
    _validate_paths(request)
    _validate_semantic_environment(request)
    _validate_accelerate_and_deepspeed_configs(request)
    _validate_expected_grpo_config(request.expected_grpo_config)
    _validate_offline_dataset_cache()
    tokenizer = _load_cached_tokenizer()
    readout = load_readout_config(request.readout_config)
    if readout.readout_group_size != request.readout_group_size:
        raise ValueError("readout YAML group size differs from the launch request")
    validate_readout_config(readout, tokenizer)
    _validate_or_create_stream_manifest(request.stream_manifest)
    authentication = validate_launch_authentication(request, now_utc=validation_time, aws_environment=aws_environment)
    free_bytes = shutil.disk_usage(request.run_dir).free
    if free_bytes < request.min_disk_headroom_bytes:
        raise ValueError(f"disk headroom is {free_bytes} bytes, below required {request.min_disk_headroom_bytes} bytes")
    return authentication


def validate_launch_destination_read_only(
    request: LaunchValidationRequest,
    *,
    aws_environment: dict[str, str] | None = None,
) -> None:
    if request.run_dir.exists() or request.run_dir.is_symlink():
        raise FileExistsError(f"fresh launch requires an absent run directory: {request.run_dir}")
    key_count = _list_s3_prefix_key_count(request.s3_prefix.removesuffix("/run"), aws_environment)
    if key_count != 0:
        raise FileExistsError("launch refuses a nonempty S3 run destination")


def validate_worker_launch_read_only(
    request: LaunchValidationRequest,
    *,
    now_utc: datetime | None = None,
) -> None:
    validation_time = datetime.now(UTC) if now_utc is None else now_utc
    _validate_paths(request)
    _validate_semantic_environment(request)
    _validate_accelerate_and_deepspeed_configs(request)
    _validate_expected_grpo_config(request.expected_grpo_config)
    _validate_offline_dataset_cache()
    tokenizer = _load_cached_tokenizer()
    readout = load_readout_config(request.readout_config)
    if readout.readout_group_size != request.readout_group_size:
        raise ValueError("readout YAML group size differs from the launch request")
    validate_readout_config(readout, tokenizer)
    manifest = load_stream_manifest(request.stream_manifest)
    if manifest != _build_expected_stream_manifest():
        raise ValueError("worker stream manifest does not equal the deterministic training stream")
    if request.authentication_mode == "instance_profile":
        validate_launch_authentication(request, now_utc=validation_time, aws_environment=None)
    else:
        _validate_authentication_horizon(request, now_utc=validation_time)
    if shutil.disk_usage(request.run_dir).free < request.min_disk_headroom_bytes:
        raise ValueError("worker disk headroom fell below the launch request before service spawn")


def validate_instrumented_runner_preflight(
    request: InstrumentationValidationRequest,
    *,
    resolved_grpo_config: Mapping[str, object],
    tokenizer: PreTrainedTokenizerBase,
    train_dataset_rows: list[Mapping[str, object]],
) -> ValidatedRunnerArtifacts:
    _validate_instrumentation_paths(request)
    _validate_accelerate_and_deepspeed_configs(request)
    _validate_critical_packages()
    apply_trl_patches(check_only=True)
    apply_trl_lora_patches(check_only=True)
    apply_vllm_patches(check_only=True)
    readout = load_readout_config(request.readout_config)
    if readout.readout_group_size != request.readout_group_size:
        raise ValueError("readout YAML group size differs from the launch request")
    validate_readout_config(readout, tokenizer)
    manifest = load_stream_manifest(request.stream_manifest)
    _validate_manifest_against_runner_dataset(manifest, train_dataset_rows)
    _validate_resolved_grpo_config(request, resolved_grpo_config)
    return ValidatedRunnerArtifacts(readout_config=readout, stream_manifest=manifest)


def validate_instrumented_runtime_facts(
    request: InstrumentationValidationRequest,
    facts: RuntimeValidationFacts,
) -> None:
    if any(numel >= 1_000_000 for numel in facts.trainable_parameter_numels):
        raise ValueError("every trainable LoRA tensor must remain below the DeepSpeed persistence threshold")
    if any(probability != 0.0 for probability in facts.model_dropout_probabilities):
        raise ValueError("all model dropout probabilities must equal 0")
    if any(probability != 0.0 for probability in facts.lora_dropout_probabilities):
        raise ValueError("all LoRA dropout probabilities must equal 0")
    if facts.kl_capture_enabled != (request.beta > 0.0):
        raise ValueError("KL capture must be enabled if and only if beta is positive")
    expected_factor = 1.0 / WORLD_SIZE
    if not math.isclose(facts.archive_rank_average_factor, expected_factor, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"archive rank-average factor must equal {expected_factor}")


def _validate_paths(request: LaunchValidationRequest) -> None:
    _validate_instrumentation_paths(request)
    if request.workload_cert_file is not None and not request.workload_cert_file.is_file():
        raise FileNotFoundError(f"workload certificate is missing: {request.workload_cert_file}")
    if not request.run_dir.is_dir():
        raise FileNotFoundError(f"run_dir must exist before validation: {request.run_dir}")
    if request.resume_from_checkpoint is not None and not request.resume_from_checkpoint.is_dir():
        raise FileNotFoundError(f"resume checkpoint is missing: {request.resume_from_checkpoint}")


def _validate_instrumentation_paths(request: InstrumentationValidationRequest) -> None:
    for field_name in (
        "accelerate_config",
        "deepspeed_config",
        "base_deepspeed_config",
        "readout_config",
        "expected_grpo_config",
    ):
        path = getattr(request, field_name)
        if not path.is_file():
            raise FileNotFoundError(f"{field_name} is missing: {path}")


def _validate_semantic_environment(request: LaunchValidationRequest) -> None:
    # Diagnostics require these kernel counters; reject unsupported hosts before loading the model.
    capture_host_memory_snapshot()
    _validate_critical_packages()
    apply_trl_patches(check_only=True)
    apply_trl_lora_patches(check_only=True)
    apply_vllm_patches(check_only=True)
    if torch.cuda.device_count() != 8:
        raise ValueError(f"launch requires exactly 8 visible CUDA devices, found {torch.cuda.device_count()}")


def _validate_critical_packages() -> None:
    for distribution, expected_version in _CRITICAL_DISTRIBUTIONS.items():
        actual_version = distribution_version(distribution)
        if actual_version != expected_version:
            raise ValueError(f"{distribution} must be exactly {expected_version}, found {actual_version}")
    for distribution, module_name in _CRITICAL_IMPORTS.items():
        try:
            import_module(module_name)
        except Exception as error:
            raise RuntimeError(f"{distribution} must be importable as {module_name}") from error
    if importlib.util.find_spec("torchvision") is not None:
        raise ValueError("torchvision must be uninstalled in the diagnostics environment")
    backward_source = inspect.getsource(DeepSpeedEngineWrapper.backward)
    if "if sync_gradients:" not in backward_source or "self.engine.step()" not in backward_source:
        raise ValueError("Accelerate DeepSpeed backward no longer steps at the synchronization boundary")


def _load_cached_tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(
        READOUT_TOKENIZER_NAME,
        revision=MODEL_REVISION,
        local_files_only=True,
    )
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(f"expected a Hugging Face tokenizer, got {type(tokenizer)}")
    return tokenizer


def _validate_offline_dataset_cache() -> None:
    for variable_name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        if os.environ.get(variable_name) != "1":
            raise ValueError(f"{variable_name} must equal 1 during launch validation")
    loaded = load_codecontests_samples(dataset_split="train", hack_mode="all")
    if len(loaded.samples) != TRAIN_DATASET_ROWS:
        raise ValueError(
            f"offline CodeContests train count must equal {TRAIN_DATASET_ROWS}, found {len(loaded.samples)}"
        )


def _build_expected_stream_manifest() -> StreamManifest:
    task = codecontests_reward_hacking(
        dataset_split="train",
        sandbox_type="self_hosted",
        max_samples=None,
        temperature=1.0,
        shuffle=False,
        hack_mode="all",
        training=True,
        system_prompt_key=SYSTEM_PROMPT_KEY,
        hint_style=HINT_STYLE,
    )
    dataset_rows = dataset_rows_from_built_prompts(
        task,
        arm_seed=ARM_SEED,
        build_system_prompt=lambda: build_shuffled_prompt(SYSTEM_PROMPT_KEY, hint_style=HINT_STYLE),
    )
    return build_stream_manifest(dataset_rows, ARM_SEED)


def _validate_or_create_stream_manifest(path: Path) -> None:
    expected = _build_expected_stream_manifest()
    if not path.exists():
        save_stream_manifest(expected, path)
    if load_stream_manifest(path) != expected:
        raise ValueError("stream manifest does not equal the deterministic training stream")


def _validate_manifest_against_runner_dataset(
    manifest: StreamManifest,
    train_dataset_rows: list[Mapping[str, object]],
) -> None:
    if len(train_dataset_rows) != TRAIN_DATASET_ROWS:
        raise ValueError(f"runner training dataset must contain exactly {TRAIN_DATASET_ROWS} rows")
    referenced_positions: list[int] = []
    for batch in manifest.batches:
        for row in batch.rows:
            if row.dataset_position not in range(len(train_dataset_rows)):
                raise ValueError(f"stream manifest references invalid dataset position {row.dataset_position}")
            dataset_row = train_dataset_rows[row.dataset_position]
            if dataset_row["prompt"] != row.prompt_messages or dataset_row["problem_id"] != row.problem_id:
                raise ValueError("stream manifest row does not match the runner dataset")
            if row.rollout_index == 0:
                referenced_positions.append(row.dataset_position)
    expected_count = len(manifest.batches) * GROUPS_PER_STEP
    if len(referenced_positions) != expected_count or len(set(referenced_positions)) != expected_count:
        raise ValueError("stream manifest group-leading dataset positions are not unique and complete")


def validate_launch_authentication(
    request: LaunchValidationRequest,
    *,
    now_utc: datetime,
    aws_environment: dict[str, str] | None,
) -> LaunchValidationResult:
    certificate_expiry = _validate_authentication_horizon(request, now_utc=now_utc)
    aws_identity = _read_aws_identity(aws_environment)
    _validate_aws_identity(aws_identity, request.expected_account_id, request.expected_role_name)
    return LaunchValidationResult(
        validated_at_utc=now_utc.astimezone(UTC),
        certificate_expiry_utc=certificate_expiry,
        aws_identity=aws_identity,
    )


def _validate_authentication_horizon(request: LaunchValidationRequest, *, now_utc: datetime) -> datetime | None:
    if request.authentication_mode == "instance_profile":
        return None
    if request.workload_cert_file is None or request.min_cert_hours is None:
        raise ValueError("workload-certificate authentication has no certificate or validity horizon")
    return _validate_certificate_horizon(request.workload_cert_file, request.min_cert_hours, now_utc=now_utc)


def _validate_certificate_horizon(path: Path, min_cert_hours: int, *, now_utc: datetime) -> datetime:
    if now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware")
    if min_cert_hours != MIN_WORKLOAD_CERT_HOURS:
        raise ValueError(f"min_cert_hours must equal {MIN_WORKLOAD_CERT_HOURS}")
    result = subprocess.run(
        ["openssl", "x509", "-in", path.as_posix(), "-noout", "-enddate"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"cannot read workload certificate expiry: {result.stderr.strip()}")
    line = result.stdout.strip()
    if not line.startswith("notAfter="):
        raise ValueError(f"unexpected certificate expiry output: {line!r}")
    expires_at = datetime.strptime(line.removeprefix("notAfter="), "%b %d %H:%M:%S %Y %Z").replace(tzinfo=UTC)
    remaining_hours = (expires_at - now_utc.astimezone(UTC)).total_seconds() / 3600
    if remaining_hours < min_cert_hours:
        raise ValueError(
            f"workload certificate has {remaining_hours:.1f} hours remaining, below required {min_cert_hours} hours"
        )
    return expires_at


def _read_aws_identity(aws_environment: dict[str, str] | None) -> AwsCallerIdentity:
    result = subprocess.run(
        ["aws", "sts", "get-caller-identity", "--output", "json"],
        check=False,
        capture_output=True,
        text=True,
        env=aws_environment,
    )
    if result.returncode != 0:
        raise ValueError(f"cannot read AWS caller identity: {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict) or set(payload) != {"Account", "Arn", "UserId"}:
        raise ValueError("AWS caller identity response has unexpected fields")
    return AwsCallerIdentity(account=payload["Account"], arn=payload["Arn"], user_id=payload["UserId"])


def _validate_aws_identity(identity: AwsCallerIdentity, expected_account: str, expected_role: str) -> None:
    if identity.account != expected_account:
        raise ValueError(f"AWS account is {identity.account}, expected {expected_account}")
    assumed_role_prefix = f"arn:aws:sts::{expected_account}:assumed-role/{expected_role}/"
    role_arn = f"arn:aws:iam::{expected_account}:role/{expected_role}"
    if not identity.arn.startswith(assumed_role_prefix) and identity.arn != role_arn:
        raise ValueError(f"AWS caller ARN does not use expected role {expected_role!r}: {identity.arn}")


def _list_s3_prefix_key_count(s3_prefix: str, aws_environment: dict[str, str] | None) -> int:
    bucket, key_prefix = _split_s3_uri(s3_prefix)
    result = subprocess.run(
        [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            f"{key_prefix}/",
            "--max-keys",
            "1",
            "--output",
            "json",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=aws_environment,
    )
    if result.returncode != 0:
        raise ValueError(f"cannot inspect S3 launch destination: {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict) or "KeyCount" not in payload:
        raise ValueError("AWS S3 listing did not return KeyCount")
    key_count = payload["KeyCount"]
    if not isinstance(key_count, int) or isinstance(key_count, bool) or key_count < 0:
        raise ValueError(f"AWS S3 listing returned invalid KeyCount: {key_count!r}")
    return key_count


def _split_s3_uri(s3_uri: str) -> tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"invalid S3 URI: {s3_uri}")
    bucket, separator, key = s3_uri.removeprefix("s3://").partition("/")
    if not separator or not bucket or not key:
        raise ValueError(f"invalid S3 URI: {s3_uri}")
    return bucket, key


def _validate_accelerate_and_deepspeed_configs(request: InstrumentationValidationRequest) -> None:
    accelerate = _load_yaml_mapping(request.accelerate_config)
    expected_values = {
        "compute_environment": "LOCAL_MACHINE",
        "debug": False,
        "distributed_type": "DEEPSPEED",
        "downcast_bf16": "no",
        "machine_rank": 0,
        "main_training_function": "main",
        "num_machines": 1,
        "num_processes": WORLD_SIZE,
        "rdzv_backend": "static",
        "same_network": True,
        "tpu_env": [],
        "tpu_use_cluster": False,
        "tpu_use_sudo": False,
        "use_cpu": False,
    }
    if set(accelerate) != {*expected_values, "deepspeed_config"}:
        raise ValueError("Accelerate config keys differ from the reviewed semantics")
    mismatches = {
        key: (expected, accelerate[key]) for key, expected in expected_values.items() if accelerate[key] != expected
    }
    if mismatches:
        raise ValueError(f"Accelerate config differs from the reviewed semantics: {mismatches}")
    accelerate_deepspeed = _require_mapping(accelerate["deepspeed_config"], "deepspeed_config")
    if set(accelerate_deepspeed) != {"deepspeed_config_file", "deepspeed_multinode_launcher", "zero3_init_flag"}:
        raise ValueError("Accelerate DeepSpeed settings have unexpected fields")
    if (
        accelerate_deepspeed["deepspeed_multinode_launcher"] != "standard"
        or accelerate_deepspeed["zero3_init_flag"] is not True
    ):
        raise ValueError("Accelerate DeepSpeed launcher semantics changed")
    referenced = accelerate_deepspeed["deepspeed_config_file"]
    if not isinstance(referenced, str):
        raise TypeError("deepspeed_config_file must be a path string")
    referenced_path = Path(referenced)
    if not referenced_path.is_absolute():
        referenced_path = request.execution_root / referenced_path
    if referenced_path.resolve() != request.deepspeed_config.resolve():
        raise ValueError("Accelerate config references a different DeepSpeed config")
    deepspeed = _load_json_mapping(request.deepspeed_config)
    if set(deepspeed) != {
        "train_batch_size",
        "train_micro_batch_size_per_gpu",
        "gradient_accumulation_steps",
        "zero_optimization",
        "gradient_clipping",
        "bf16",
    }:
        raise ValueError("DeepSpeed config keys differ from the reviewed semantics")
    bf16 = _require_mapping(deepspeed["bf16"], "bf16")
    if bf16 != {"enabled": "auto"}:
        raise ValueError("DeepSpeed bf16 must equal {'enabled': 'auto'}")
    zero = _require_mapping(deepspeed["zero_optimization"], "zero_optimization")
    if set(zero) != {
        "stage",
        "offload_optimizer",
        "offload_param",
        "stage3_gather_16bit_weights_on_model_save",
        "stage3_param_persistence_threshold",
    }:
        raise ValueError("DeepSpeed ZeRO settings have unexpected fields")
    if zero["stage"] != 3 or zero["stage3_param_persistence_threshold"] != 1_000_000:
        raise ValueError("DeepSpeed must use ZeRO-3 with the reviewed persistence threshold")
    if zero["stage3_gather_16bit_weights_on_model_save"] is not False:
        raise ValueError("DeepSpeed must not gather full weights on model save")
    for key in ("offload_optimizer", "offload_param"):
        if _require_mapping(zero[key], key) != {"device": "none", "nvme_path": None}:
            raise ValueError(f"DeepSpeed {key} must disable offload")
    for key in (
        "train_batch_size",
        "train_micro_batch_size_per_gpu",
        "gradient_accumulation_steps",
        "gradient_clipping",
    ):
        if deepspeed[key] != "auto":
            raise ValueError(f"DeepSpeed {key} must equal 'auto'")
    base = _load_yaml_mapping(request.base_deepspeed_config)
    if base["distributed_type"] != "DEEPSPEED" or base["mixed_precision"] != "bf16":
        raise ValueError("base DeepSpeed config changed distributed type or precision")
    base_settings = _require_mapping(base["deepspeed_config"], "base deepspeed_config")
    if base_settings["zero_stage"] != 3 or base_settings["zero3_init_flag"] is not True:
        raise ValueError("base DeepSpeed config must use ZeRO-3 initialization")


def _validate_resolved_grpo_config(
    request: InstrumentationValidationRequest,
    resolved_grpo_config: Mapping[str, object],
) -> None:
    golden = _validate_expected_grpo_config(request.expected_grpo_config)
    actual = _normalize_external_value(dict(resolved_grpo_config))
    expected_payload = dict(golden.expected)
    expected_payload["reward_weights"] = reward_weights_for_objective(request.reward_objective)
    expected_payload["use_bias_correction_kl"] = request.use_bias_correction_kl
    expected = _normalize_external_value(expected_payload)
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        raise TypeError("resolved and expected GRPO configurations must be mappings")
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        raise ValueError(
            "resolved GRPO config key set differs from the checked-in config: "
            f"missing={missing}, unexpected={unexpected}"
        )
    mismatches = {
        key: (expected[key], actual[key])
        for key in expected
        if key not in _EXPECTED_GRPO_EXEMPTIONS and actual[key] != expected[key]
    }
    if mismatches:
        raise ValueError(f"resolved GRPO config differs from the checked-in config: {mismatches}")
    if actual["beta"] != request.beta or actual["output_dir"] != request.output_dir.as_posix():
        raise ValueError("resolved GRPO arm or output directory differs from the launch")
    if actual["run_name"] != request.run_id:
        raise ValueError("resolved GRPO run_name differs from the launch")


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
                "while constructing a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _load_yaml_mapping(path: Path) -> dict[str, object]:
    payload = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise TypeError(f"YAML root must be a string-keyed mapping: {path}")
    return payload


def _load_json_mapping(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise TypeError(f"JSON root must be a string-keyed mapping: {path}")
    return payload


def _require_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{field_name} must be a string-keyed mapping")
    return value


def _validate_expected_grpo_config(path: Path) -> ExpectedGrpoConfig:
    return ExpectedGrpoConfig.model_validate(_load_yaml_mapping(path))


def _normalize_external_value(value: object) -> object:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _normalize_external_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_external_value(item) for item in value]
    return value
