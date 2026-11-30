# Admission readers are imported inside validation, after these configuration models initialize.
# pyright: reportImportCycles=false

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import (
    COMPANY_SYSTEM_PROMPTS_PATH,
    PROGRAMMING_PROBLEMS_460_PATH,
)
from rl_diversity_toy_companies.paths import PACKAGE_DIR, repo_root
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    InputFile as InputFile,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    InputManifest as InputManifest,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    InputRole as InputRole,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRecord, record_digest

CAMPAIGN_PATH = PACKAGE_DIR / "campaign"


class CompanySweepOptions(SweepRecord):
    run_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    attempt_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    historical_run_name: str
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_manifest: Path
    input_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    acquisition_receipt: Path
    acquisition_receipt_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    historical_reference_path: Path
    historical_reference_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    maximum_sketch_dimension: int = Field(gt=0)
    sketch_dimension: int = Field(gt=0)
    projection_seed: int
    projection_device: Literal["cpu", "cuda"]
    activation_offload: bool
    sampler_backend: Literal["vllm", "transformers_cached_fp32_v1"] = Field(
        default="vllm", exclude_if=lambda value: value == "vllm"
    )
    trainer_runtime: Literal["native", "fp32_reference_v1"] = Field(
        default="native", exclude_if=lambda value: value == "native"
    )
    retain_measurement_completion: bool = Field(default=False, exclude_if=lambda value: not value)
    sampler_batch_size: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    sampler_maximum_prompt_tokens: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    sampler_source_tensor_reservation_bytes: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    sampler_maximum_cuda_allocated_bytes: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    sampler_maximum_process_current_rss_bytes: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    minimum_disk_free_bytes: int = Field(gt=0)
    minimum_host_bytes: int = Field(gt=0)
    minimum_host_available_bytes: int = Field(gt=0)
    prefix_samples_per_prompt: int = Field(gt=0)
    prefix_differentiated_per_prompt: int = Field(gt=0)
    prefix_window_tokens: int = Field(gt=0)
    prefix_request_batch_size: int = Field(gt=0)
    mode: Literal["qualification", "production"]
    selection_receipt: Path | None = None
    predecessor_custody: Path | None = None
    qualification_start_step: int | None
    qualification_terminal_step: int | None
    qualification_training_replay: Path | None = Field(default=None, exclude_if=lambda value: value is None)
    qualification_training_replay_sha256: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude_if=lambda value: value is None
    )

    @property
    def requires_measurement_completion(self) -> bool:
        return (
            self.retain_measurement_completion
            or self.sampler_backend == "transformers_cached_fp32_v1"
            or self.trainer_runtime == "fp32_reference_v1"
        )

    @model_validator(mode="after")
    def validate_budgets(self) -> Self:
        if (self.qualification_training_replay is None) != (self.qualification_training_replay_sha256 is None):
            raise ValueError("Training replay requires both its manifest and exact digest")
        if self.qualification_training_replay is not None and (
            self.mode != "qualification"
            or self.sampler_backend != "transformers_cached_fp32_v1"
            or self.qualification_start_step != 0
        ):
            raise ValueError("Retained training is restricted to initial cached-FP32 qualification")
        for value in (
            self.sampler_batch_size,
            self.sampler_maximum_prompt_tokens,
            self.sampler_source_tensor_reservation_bytes,
            self.sampler_maximum_cuda_allocated_bytes,
            self.sampler_maximum_process_current_rss_bytes,
        ):
            if (self.sampler_backend == "vllm") != (value is None):
                raise ValueError("Cached sampling requires explicit batch and capacity bounds; vLLM uses its scheduler")
        if self.sketch_dimension > self.maximum_sketch_dimension:
            raise ValueError("Selected width exceeds the frozen maximal map")
        if self.prefix_differentiated_per_prompt > self.prefix_samples_per_prompt:
            raise ValueError("Differentiated subset exceeds probability draws")
        if self.mode == "production" and self.selection_receipt is None:
            raise ValueError("Production requires a measured selection and GPU qualification receipt")
        if self.mode == "qualification":
            if self.qualification_start_step is None or self.qualification_terminal_step is None:
                raise ValueError("Qualification requires fixed start and terminal states")
            if self.qualification_terminal_step != self.qualification_start_step + 1:
                raise ValueError("Initial qualification executes exactly one update")
        return self


class HistoricalRow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    run_name: str
    M: int
    companies: list[str]
    roster_status: str
    launch_admitted: bool


class HistoricalRoster(BaseModel):
    model_config = ConfigDict(extra="ignore")
    requested_M: list[int]
    runs: list[HistoricalRow]


class SelectedBaseline(BaseModel):
    model_config = ConfigDict(extra="ignore")
    configuration_template: dict[str, JsonValue]


class QualificationEvidence(SweepRecord):
    name: str
    path: Path
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    status: Literal["passed", "failed", "unresolved"]


class ProductionAdmission(SweepRecord):
    source_sha256: str
    input_manifest_sha256: str
    baseline_sha256: str
    maximum_sketch_dimension: int
    sketch_dimension: int
    projection_seed: int
    prefix_samples_per_prompt: int
    prefix_differentiated_per_prompt: int
    prefix_window_tokens: int
    measurement_runtime_sha256: str
    environment_sha256: str
    projection_identity_sha256: str
    evidence: list[QualificationEvidence]
    response_acceptance_mode: Literal["exhaustive_native", "bounded_same_pass_with_unquantified_response_error"] = (
        Field(default="exhaustive_native", exclude_if=lambda value: value == "exhaustive_native")
    )
    component_native_error_status: Literal["unquantified"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


REQUIRED_GPU_CHECKS = {
    "native_reconstruction_early_and_later",
    "exact_component_responses",
    "stored_sketch_closure",
    "nested_projection_selection_and_confirmation",
    "native_update_preservation",
    "sampler_scorer_measurements",
    "prefix_window_audit",
    "prefix_time_and_uncertainty_selection",
    "complete_update_and_terminal",
    "interrupted_resume_readback",
    "timing_and_memory_fit",
    "cpu_independent_review",
}


def required_gpu_checks(
    response_acceptance_mode: Literal["exhaustive_native", "bounded_same_pass_with_unquantified_response_error"],
) -> set[str]:
    if response_acceptance_mode == "exhaustive_native":
        return REQUIRED_GPU_CHECKS.copy()
    if response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
        return REQUIRED_GPU_CHECKS - {"exact_component_responses"} | {"direct_component_accounting"}
    raise ValueError("Unknown numerical response acceptance mode")


def measurement_runtime_digest(options: CompanySweepOptions) -> str:
    values = options.model_dump(
        mode="json", exclude={"qualification_training_replay", "qualification_training_replay_sha256"}
    )
    for name in (
        "run_id",
        "attempt_id",
        "historical_run_name",
        "mode",
        "selection_receipt",
        "predecessor_custody",
        "qualification_start_step",
        "qualification_terminal_step",
        "input_manifest",
        "acquisition_receipt",
        "historical_reference_path",
    ):
        values.pop(name)
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_production_admission(options: CompanySweepOptions) -> ProductionAdmission:
    # Semantic replay imports the trainer's evidence readers, which themselves use these config models.
    from rl_diversity_toy_companies.rl.company_sweep_admission import (
        verify_semantic_admission,
    )

    if options.selection_receipt is None:
        raise ValueError("Production admission receipt is missing")
    receipt = ProductionAdmission.model_validate(load_yaml(options.selection_receipt))
    if receipt.measurement_runtime_sha256 != measurement_runtime_digest(options):
        raise ValueError("Measurement/runtime settings differ from the qualified path")
    for name in (
        "source_sha256",
        "maximum_sketch_dimension",
        "sketch_dimension",
        "projection_seed",
        "prefix_samples_per_prompt",
        "prefix_differentiated_per_prompt",
        "prefix_window_tokens",
    ):
        if receipt.model_dump()[name] != options.model_dump()[name]:
            raise ValueError(f"Production selection differs from qualified {name}")
    if receipt.input_manifest_sha256 != file_sha256(options.input_manifest):
        raise ValueError("Qualified input manifest differs")
    if receipt.baseline_sha256 != file_sha256(CAMPAIGN_PATH / "selected_baseline.yaml"):
        raise ValueError("Qualified July baseline differs")
    required = required_gpu_checks(receipt.response_acceptance_mode)
    if {entry.name for entry in receipt.evidence} != required or len(receipt.evidence) != len(required):
        raise ValueError("Production admission does not cover every required gate exactly once")
    for entry in receipt.evidence:
        if entry.status != "passed" or file_sha256(entry.path) != entry.sha256:
            raise ValueError(f"Qualification gate is unverified: {entry.name}")
        if entry.name == "sampler_scorer_measurements":
            # The sampler verifier loads qualification readers that depend on these configuration models.
            from rl_diversity_toy_companies.rl.company_sweep_sampler_admission import (
                verify_sampler_parity,
            )

            verify_sampler_parity(
                entry.path,
                source_sha256=receipt.source_sha256,
                input_manifest_sha256=receipt.input_manifest_sha256,
                environment_sha256=receipt.environment_sha256,
                policy_path=CAMPAIGN_PATH / "qualification_policy.yaml",
            )
    verify_semantic_admission(receipt, options)
    return receipt


def required_source_paths() -> set[Path]:
    root = repo_root()
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py", "*.toml", "uv.lock"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return {root / path for path in result.stdout.splitlines() if not path.startswith("tmp/")}


def source_manifest_digest(manifest: InputManifest) -> str:
    root = repo_root()
    return record_digest(
        InputManifest(
            files=[
                row.model_copy(update={"path": row.path.relative_to(root)})
                for row in sorted(manifest.files, key=lambda row: str(row.path))
                if row.role == "source"
            ]
        )
    )


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_input_manifest(options: CompanySweepOptions, values: dict[str, JsonValue]) -> InputManifest:
    if file_sha256(options.input_manifest) != options.input_manifest_sha256:
        raise ValueError("Input manifest differs from the effective configuration")
    if file_sha256(options.acquisition_receipt) != options.acquisition_receipt_sha256:
        raise ValueError("Input acquisition receipt differs from the effective configuration")
    manifest = InputManifest.model_validate(load_yaml(options.input_manifest))
    roles = {row.role for row in manifest.files}
    if roles != {"initial_checkpoint", "historical_reference", "tokenizer", "dataset", "readout_panel", "source"}:
        raise ValueError("Input manifest must bind checkpoint, reference, tokenizer, dataset, panel and source")
    if len({row.path.absolute() for row in manifest.files}) != len(manifest.files):
        raise ValueError("Input manifest repeats a file")
    for row in manifest.files:
        if row.path.stat().st_size != row.size_bytes or file_sha256(row.path) != row.sha256:
            raise ValueError(f"Input content differs from bound bytes: {row.path}")
    datasets = {row.path.resolve() for row in manifest.files if row.role == "dataset"}
    if datasets != {PROGRAMMING_PROBLEMS_460_PATH.resolve(), COMPANY_SYSTEM_PROMPTS_PATH.resolve()}:
        raise ValueError("Dataset manifest does not bind the programming problems and company prompts actually loaded")
    sources = {row.path.absolute() for row in manifest.files if row.role == "source"}
    if sources != {path.absolute() for path in required_source_paths()}:
        raise ValueError("Source manifest does not cover the executable checkout")
    references = [row for row in manifest.files if row.role == "historical_reference"]
    if len(references) != 1 or references[0].path.resolve() != options.historical_reference_path.resolve():
        raise ValueError("Historical receiver path differs from manifest")
    if references[0].sha256 != options.historical_reference_sha256:
        raise ValueError("Historical receiver digest differs from manifest")
    panel = [row for row in manifest.files if row.role == "readout_panel"]
    if len(panel) != 1 or str(panel[0].path) != values["readout_config_path"]:
        raise ValueError("Readout panel differs from manifest")
    policy = load_yaml(CAMPAIGN_PATH / "qualification_policy.yaml")
    if panel[0].sha256 != policy["fixed_full_readout"]["source_sha256"]:
        raise ValueError("Common readout panel differs from the approved panel")
    checkpoint_path = values["checkpoint_path"]
    tokenizer_path = values["vllm_tokenizer_path"]
    if not isinstance(checkpoint_path, str) or not isinstance(tokenizer_path, str):
        raise ValueError("Company sweep requires explicit local checkpoint and tokenizer paths")
    for role, directory in [("initial_checkpoint", Path(checkpoint_path)), ("tokenizer", Path(tokenizer_path))]:
        bound = {row.path.absolute() for row in manifest.files if row.role == role}
        actual = {path.absolute() for path in directory.rglob("*") if path.is_file()}
        if actual != bound:
            raise ValueError(f"{role} inventory does not bind every actual file")
    if source_manifest_digest(manifest) != options.source_sha256:
        raise ValueError("Executable source manifest changed")
    if options.mode == "production":
        verify_production_admission(options)
    return manifest


def selected_baseline() -> SelectedBaseline:
    return SelectedBaseline.model_validate(load_yaml(CAMPAIGN_PATH / "selected_baseline.yaml"))


def historical_roster() -> HistoricalRoster:
    return HistoricalRoster.model_validate(load_yaml(CAMPAIGN_PATH / "reproduction_roster.yaml"))


def validate_training_baseline(values: dict[str, JsonValue], options: CompanySweepOptions) -> HistoricalRow:
    roster = historical_roster()
    matches = [row for row in roster.runs if row.run_name == options.historical_run_name]
    if len(matches) != 1:
        raise ValueError("Historical run must resolve to exactly one roster row")
    row = matches[0]
    if row.roster_status == "held_by_project_plan":
        raise ValueError(f"Historical trajectory remains held: {row.run_name}")
    if row.M not in roster.requested_M or len(row.companies) != row.M:
        raise ValueError("Invalid historical company selection")
    if values["companies"] != row.companies:
        raise ValueError("Training companies must preserve the roster's exact order")
    identity_fields = {
        "companies",
        "checkpoint_path",
        "load_checkpoint_path",
        "readout_config_path",
        "resume_from",
        "run_name",
        "run_dir",
        "s3_base_path",
        "wandb_run_name",
        "vllm_tokenizer_path",
        "model_name",
    }
    for name, expected in selected_baseline().configuration_template.items():
        if name not in identity_fields and values[name] != expected:
            raise ValueError(f"Selected July baseline changed: {name}={values[name]!r}, expected {expected!r}")
    if options.run_id == row.run_name or row.run_name == values["wandb_run_name"]:
        raise ValueError("Campaign requires a new output identity")
    return row
