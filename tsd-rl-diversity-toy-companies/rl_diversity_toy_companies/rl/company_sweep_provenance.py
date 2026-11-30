import importlib.metadata
import os
import platform
from pathlib import Path

import torch
from pydantic import JsonValue

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import _durable_model
from rl_diversity_toy_companies.rl.company_sweep_config import (
    CAMPAIGN_PATH,
    CompanySweepOptions,
    InputManifest,
    file_sha256,
    verify_production_admission,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    ProjectionIdentity,
    SweepRecord,
    record_digest,
)


class EnvironmentSnapshot(SweepRecord):
    python: str
    system: str
    machine: str
    packages: list[str]
    torch_cuda: str | None
    gpu_names: list[str]
    gpu_capabilities: list[list[int]]
    numerical_switches: dict[str, JsonValue]


class BoundDocument(SweepRecord):
    source_path: str
    source_sha256: str
    text: str


class CampaignBindings(SweepRecord):
    options: CompanySweepOptions
    input_manifest: InputManifest
    documents: list[BoundDocument]
    recovery_path_policy: str = "Restore inputs to their bound absolute paths; no silent path or content substitution."


def environment_snapshot() -> EnvironmentSnapshot:
    return EnvironmentSnapshot(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        packages=sorted(f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions()),
        torch_cuda=torch.version.cuda,
        gpu_names=[torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        gpu_capabilities=[list(torch.cuda.get_device_capability(index)) for index in range(torch.cuda.device_count())],
        numerical_switches={
            "FLA_TILELANG": os.environ.get("FLA_TILELANG"),
            "FLA_TRIL_PRECISION": os.environ.get("FLA_TRIL_PRECISION"),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cuda_matmul_allow_bf16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
            "cuda_matmul_allow_fp16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            ),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    )


def retain_campaign_bindings(options: CompanySweepOptions, manifest: InputManifest, root: Path) -> None:
    paths = [
        options.input_manifest,
        options.acquisition_receipt,
        *[
            CAMPAIGN_PATH / name
            for name in (
                "goal.md",
                "selected_baseline.yaml",
                "reproduction_roster.yaml",
                "source_pins.yaml.source",
                "qualification_policy.yaml",
                "pilot_design.yaml",
            )
        ],
    ]
    if options.selection_receipt is not None:
        admission = verify_production_admission(options)
        paths.extend([options.selection_receipt, *[entry.path for entry in admission.evidence]])
    if options.qualification_training_replay is not None:
        paths.append(options.qualification_training_replay)
    bindings = CampaignBindings(
        options=options,
        input_manifest=manifest,
        documents=[
            BoundDocument(source_path=str(path), source_sha256=file_sha256(path), text=path.read_text())
            for path in paths
        ],
    )
    path = root / "campaign_bindings.yaml"
    if path.exists() and CampaignBindings.model_validate_json(path.read_text()) != bindings:
        raise ValueError("Existing attempt is bound to different input or configuration bytes")
    _durable_model(path, bindings)


def bind_runtime_environment(options: CompanySweepOptions, projection: ProjectionIdentity, root: Path) -> None:
    environment = environment_snapshot()
    if environment.gpu_names and environment.numerical_switches["FLA_TILELANG"] != "0":
        raise ValueError("The selected Blackwell path requires explicit FLA_TILELANG=0")
    environment_path = root / "environment.yaml"
    projection_path = root / "projection_identity.yaml"
    if (
        environment_path.exists()
        and EnvironmentSnapshot.model_validate_json(environment_path.read_text()) != environment
    ):
        raise ValueError("Attempt environment changed")
    if projection_path.exists() and ProjectionIdentity.model_validate_json(projection_path.read_text()) != projection:
        raise ValueError("Attempt projection changed")
    if options.mode == "production":
        admission = verify_production_admission(options)
        if admission.environment_sha256 != record_digest(environment):
            raise ValueError("Actual environment differs from the qualified environment")
        if admission.projection_identity_sha256 != record_digest(projection):
            raise ValueError("Actual projection coordinates differ from the qualified map")
    _durable_model(environment_path, environment)
    _durable_model(projection_path, projection)


def qualification_design() -> dict[str, JsonValue]:
    return load_yaml(CAMPAIGN_PATH / "pilot_design.yaml")
