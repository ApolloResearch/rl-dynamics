"""Construct a fresh production launch request, optionally from a pinned parent checkpoint."""

from pathlib import Path
from typing import Annotated, cast

import typer
import yaml
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    K_READOUT_PROBLEMS,
    TOTAL_STEPS,
    ReadoutGroupSize,
    ReadoutImportanceSampling,
)
from hsg_diagnostics.launching.launch_config import (
    LaunchRequest,
    load_external_init_checkpoint_preset,
    load_launch_request,
    parse_launch_request_payload,
)
from hsg_diagnostics.reward_objective import RAW_PASSED_OBJECTIVE, RewardObjective
from hsg_diagnostics.site_config import site
from hsg_diagnostics.sampler_adapter import (
    DEFAULT_SAMPLER_ADAPTER_MODE,
    SamplerAdapterMode,
)
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage

PRODUCTION_INIT_START_STEP = 0
PRODUCTION_COVERED_STEPS = TOTAL_STEPS
PRODUCTION_TEMPLATE_BASE_FILENAME = "production_template_base_v3.yaml"


class ProductionTemplateError(ValueError):
    pass


def _mapping(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload[key]
    if not isinstance(value, dict) or not all(isinstance(nested_key, str) for nested_key in value):
        raise ProductionTemplateError(f"{key} must be a string-keyed mapping")
    return value


def load_production_template_base(project_dir: Path) -> LaunchRequest:
    resolved_project_dir = project_dir.expanduser().resolve(strict=True)
    return load_launch_request(
        resolved_project_dir
        / "scripts"
        / "hsg_diagnostics"
        / "launching"
        / "configs"
        / PRODUCTION_TEMPLATE_BASE_FILENAME
    )


def build_production_template(
    base_request: LaunchRequest,
    *,
    run_name: str,
    beta: float,
    project_dir: Path,
    run_dir: Path,
    repository_commit: str,
    stop_after_steps: int,
    expected_account_id: str,
    expected_role_name: str,
    reward_objective: RewardObjective = RAW_PASSED_OBJECTIVE,
    use_bias_correction_kl: bool = True,
    readout_group_size: ReadoutGroupSize = 12,
    readout_importance_sampling: ReadoutImportanceSampling = "sequence_cap10",
    track_em: bool = False,
    gradient_sketches: bool = True,
    gradient_storage: GradientStorage = "sketches_and_aggregates",
    gradient_scratch_dir: Path | None = None,
    gradient_scratch_limit_gib: float = 500.0,
    init_checkpoint_preset: str | None = None,
    sampler_adapter_mode: SamplerAdapterMode = DEFAULT_SAMPLER_ADAPTER_MODE,
) -> LaunchRequest:
    if base_request.is_resume:
        raise ProductionTemplateError("production template base must be a fresh request")
    if base_request.trainer.stop_after_steps != 0:
        raise ProductionTemplateError("production template base must cover the full production horizon")
    resolved_project_dir = project_dir.expanduser().resolve(strict=True)
    if not resolved_project_dir.is_dir():
        raise ProductionTemplateError("project_dir must be an existing directory")
    resolved_run_dir = run_dir.expanduser().resolve(strict=False)
    payload = base_request.model_dump(mode="python")
    init_checkpoint = (
        None
        if init_checkpoint_preset is None
        else load_external_init_checkpoint_preset(resolved_project_dir, init_checkpoint_preset)
    )
    start_step = PRODUCTION_INIT_START_STEP if init_checkpoint is None else init_checkpoint.start_step
    shape_token = f"{TOTAL_STEPS}step" if start_step == 0 else f"s{start_step}to{TOTAL_STEPS}step"
    if f"_{shape_token}_" not in run_name:
        raise ProductionTemplateError(f"production run_name must contain the {shape_token} shape token")
    if stop_after_steps != 0 and stop_after_steps <= start_step:
        raise ProductionTemplateError(f"production stop_after_steps must be zero or greater than {start_step}")
    payload["init_checkpoint"] = None if init_checkpoint is None else init_checkpoint.model_dump(mode="python")
    payload["repository_commit"] = repository_commit
    _mapping(payload, "identity").update(
        mode="fresh",
        run_name=run_name,
        beta=beta,
        resume_from_checkpoint=None,
    )
    _mapping(payload, "model").update(sampler_adapter_mode=sampler_adapter_mode)
    _mapping(payload, "storage").update(s3_run_root=site().run_root(run_name))
    _mapping(payload, "paths").update(project_dir=resolved_project_dir, run_dir=resolved_run_dir)
    _mapping(payload, "aws").update(
        expected_account_id=expected_account_id,
        expected_role_name=expected_role_name,
    )
    paths = _mapping(payload, "paths")
    paths["readout_config"] = Path(str(paths["readout_config"])).with_name(
        f"readout_config_v4_48x{readout_group_size}.yaml"
    )
    trainer = _mapping(payload, "trainer")
    trainer.update(
        max_steps=TOTAL_STEPS,
        stop_after_steps=stop_after_steps,
        hidden_skill_gap_diagnostics=True,
        track_em=track_em,
        activation_offload_headroom_bytes=ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        async_generation=True,
        reward_objective=reward_objective,
        use_bias_correction_kl=use_bias_correction_kl,
        readout_group_size=readout_group_size,
        readout_importance_sampling=readout_importance_sampling,
        gradient_sketches=gradient_sketches,
        gradient_storage=gradient_storage,
        gradient_scratch_dir=gradient_scratch_dir,
        gradient_scratch_limit_gib=gradient_scratch_limit_gib,
    )
    _mapping(trainer, "inspect_logs").update(
        consumed_train_steps=TOTAL_STEPS - start_step,
        diagnostic_readout_steps=TOTAL_STEPS - start_step,
        diagnostic_readout_samples_per_step=K_READOUT_PROBLEMS * readout_group_size,
        final_readout_samples=K_READOUT_PROBLEMS * readout_group_size,
    )
    _mapping(payload, "process").update(tmux_session=run_name)
    return LaunchRequest.model_validate(payload)


def serialize_production_template(request: LaunchRequest) -> bytes:
    payload = yaml.safe_dump(
        request.model_dump(mode="json"),
        allow_unicode=True,
        sort_keys=False,
        width=120,
    ).encode()
    if parse_launch_request_payload(payload, Path("production-request.yaml")) != request:
        raise ProductionTemplateError("serialized production request does not round-trip")
    return payload


app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@app.command()
def main(
    run_name: Annotated[str, typer.Option("--run-name")],
    project_dir: Annotated[Path, typer.Option("--project-dir")],
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    repository_commit: Annotated[str, typer.Option("--repository-commit")],
    stop_after_steps: Annotated[int, typer.Option("--stop-after-steps")],
    expected_account_id: Annotated[str, typer.Option("--expected-account-id")],
    expected_role_name: Annotated[str, typer.Option("--expected-role-name")],
    output: Annotated[Path, typer.Option("--output")],
    beta: Annotated[float, typer.Option("--beta")] = 0.02,
    use_bias_correction_kl: Annotated[
        bool,
        typer.Option(
            "--use-bias-correction-kl/--no-use-bias-correction-kl",
            help="Apply the TRL differentiable token-ratio KL correction; sampler and sequence-credit biases remain.",
        ),
    ] = True,
    reward_objective: Annotated[
        RewardObjective,
        typer.Option("--reward-objective"),
    ] = RAW_PASSED_OBJECTIVE,
    readout_group_size: Annotated[int, typer.Option("--readout-group-size")] = 12,
    readout_importance_sampling: Annotated[
        ReadoutImportanceSampling,
        typer.Option(
            "--readout-importance-sampling", help="Readout weighting only; training IS remains token_mask cap 3."
        ),
    ] = "sequence_cap10",
    track_em: Annotated[bool, typer.Option("--track-em/--no-track-em")] = False,
    gradient_sketches: Annotated[bool, typer.Option("--gradient-sketches/--no-gradient-sketches")] = True,
    gradient_storage: Annotated[
        GradientStorage,
        typer.Option(
            "--gradient-storage",
            help=(
                "Retain full aggregate gradients and individual sketches by default; "
                "full also retains individual gradients."
            ),
        ),
    ] = "sketches_and_aggregates",
    gradient_scratch_dir: Annotated[Path | None, typer.Option("--gradient-scratch-dir")] = None,
    gradient_scratch_limit_gib: Annotated[float, typer.Option("--gradient-scratch-limit-gib", min=0.0)] = 500.0,
    init_checkpoint_preset: Annotated[
        str | None,
        typer.Option(
            "--init-checkpoint-preset",
            help=(
                "Fork a new run from a repository-pinned checkpoint manifest: parent-checkpoint<step>, or the "
                "preset of an existing pointer."
            ),
        ),
    ] = None,
    sampler_adapter_mode: Annotated[
        SamplerAdapterMode,
        typer.Option(
            "--sampler-adapter-mode",
            help="unmerged_lora serves the trainer's adapter through vLLM LoRA instead of merged bf16 weights.",
        ),
    ] = DEFAULT_SAMPLER_ADAPTER_MODE,
) -> None:
    request = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        beta=beta,
        project_dir=project_dir,
        run_dir=run_dir,
        repository_commit=repository_commit,
        stop_after_steps=stop_after_steps,
        expected_account_id=expected_account_id,
        expected_role_name=expected_role_name,
        reward_objective=reward_objective,
        use_bias_correction_kl=use_bias_correction_kl,
        readout_group_size=cast(ReadoutGroupSize, readout_group_size),
        readout_importance_sampling=readout_importance_sampling,
        gradient_sketches=gradient_sketches,
        gradient_storage=gradient_storage,
        gradient_scratch_dir=gradient_scratch_dir,
        gradient_scratch_limit_gib=gradient_scratch_limit_gib,
        track_em=track_em,
        init_checkpoint_preset=init_checkpoint_preset,
        sampler_adapter_mode=sampler_adapter_mode,
    )
    output_path = output.expanduser().absolute()
    with output_path.open("xb") as file:
        file.write(serialize_production_template(request))
    typer.echo(output_path)


if __name__ == "__main__":
    app()
