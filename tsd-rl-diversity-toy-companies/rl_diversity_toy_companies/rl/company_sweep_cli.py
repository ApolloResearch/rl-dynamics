import asyncio
from pathlib import Path

import torch
import typer

from rl_diversity_toy_companies.common.data import load_yaml, save_yaml
from rl_diversity_toy_companies.constants import (
    COMPANY_SYSTEM_PROMPTS_PATH,
    HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
    PROGRAMMING_PROBLEMS_460_PATH,
)
from rl_diversity_toy_companies.rl.company_sweep_admission import write_production_admission
from rl_diversity_toy_companies.rl.company_sweep_config import (
    CompanySweepOptions,
    InputFile,
    InputManifest,
    InputRole,
    file_sha256,
    historical_roster,
    required_source_paths,
    selected_baseline,
    source_manifest_digest,
    verify_input_manifest,
)
from rl_diversity_toy_companies.rl.company_sweep_driver import BoundQualificationDriver
from rl_diversity_toy_companies.rl.company_sweep_provenance import qualification_design
from rl_diversity_toy_companies.rl.train import (
    QualificationPause,
    RLTrainConfig,
    train_grpo,
)

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


def build_input_manifest(checkpoint: Path, tokenizer: Path, historical_reference: Path) -> InputManifest:
    sources: dict[InputRole, list[Path]] = {
        "initial_checkpoint": sorted(path for path in checkpoint.rglob("*") if path.is_file()),
        "tokenizer": sorted(path for path in tokenizer.rglob("*") if path.is_file()),
        "historical_reference": [historical_reference],
        "dataset": [PROGRAMMING_PROBLEMS_460_PATH, COMPANY_SYSTEM_PROMPTS_PATH],
        "readout_panel": [HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH],
        "source": sorted(required_source_paths()),
    }
    files = [
        InputFile(role=role, path=path.absolute(), sha256=file_sha256(path), size_bytes=path.stat().st_size)
        for role, paths in sources.items()
        for path in paths
    ]
    return InputManifest(files=files)


@app.command()
def prepare_pilot(
    historical_run_name: str,
    run_id: str,
    attempt_id: str,
    checkpoint: Path,
    tokenizer: Path,
    historical_reference: Path,
    acquisition_receipt: Path,
    run_root: Path,
    s3_root: str,
    output_dir: Path,
) -> None:
    """Bind hydrated selected inputs and derive the bounded initial qualification configuration."""
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = build_input_manifest(checkpoint, tokenizer, historical_reference)
    manifest_path = output_dir.resolve() / "inputs.yaml"
    save_yaml(manifest_path, manifest.model_dump(mode="json"))
    design = qualification_design()
    options = CompanySweepOptions.model_validate(
        {
            **{
                name: design[name]
                for name in (
                    "maximum_sketch_dimension",
                    "projection_seed",
                    "prefix_samples_per_prompt",
                    "prefix_differentiated_per_prompt",
                    "prefix_window_tokens",
                    "prefix_request_batch_size",
                    "projection_device",
                    "activation_offload",
                    "minimum_disk_free_bytes",
                    "minimum_host_bytes",
                    "minimum_host_available_bytes",
                )
            },
            "run_id": run_id,
            "attempt_id": attempt_id,
            "historical_run_name": historical_run_name,
            "source_sha256": source_manifest_digest(manifest),
            "input_manifest": manifest_path,
            "input_manifest_sha256": file_sha256(manifest_path),
            "acquisition_receipt": acquisition_receipt.resolve(),
            "acquisition_receipt_sha256": file_sha256(acquisition_receipt),
            "historical_reference_path": historical_reference.resolve(),
            "historical_reference_sha256": file_sha256(historical_reference),
            "sketch_dimension": design["maximum_sketch_dimension"],
            "mode": "qualification",
            "qualification_start_step": 0,
            "qualification_terminal_step": 1,
        }
    )
    effective = derive_training_configuration(options, checkpoint, tokenizer, run_root, s3_root, None)
    verify_input_manifest(options, effective.model_dump(mode="json"))
    save_yaml(output_dir / "options.yaml", options.model_dump(mode="json"))
    save_yaml(output_dir / "config.yaml", effective.model_dump(mode="json"))
    typer.echo(str(output_dir / "config.yaml"))


def derive_training_configuration(
    options: CompanySweepOptions,
    checkpoint: Path,
    tokenizer: Path,
    run_root: Path,
    s3_root: str,
    resume_from: Path | None,
) -> RLTrainConfig:
    values: dict[str, object] = dict(selected_baseline().configuration_template)
    matches = [row for row in historical_roster().runs if row.run_name == options.historical_run_name]
    if len(matches) != 1:
        raise ValueError("Historical identity must resolve uniquely")
    if values.pop("model_name") != values["base_model"]:
        raise ValueError("Selected model alias changed")
    if values.pop("load_checkpoint_path") != values["checkpoint_path"]:
        raise ValueError("Selected checkpoint aliases disagree")
    values.pop("run_name")
    values.update(
        {
            "companies": matches[0].companies,
            "checkpoint_path": str(checkpoint),
            "vllm_tokenizer_path": str(tokenizer),
            "readout_config_path": str(HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH),
            "run_dir": str(run_root / options.run_id / options.attempt_id),
            "s3_base_path": f"{s3_root.rstrip('/')}/{options.run_id}/{options.attempt_id}",
            "wandb_run_name": f"{options.run_id}_{options.attempt_id}",
            "resume_from": None if resume_from is None else str(resume_from),
            "company_sweep": options.model_dump(mode="json"),
        }
    )
    return RLTrainConfig.model_validate(values)


@app.command()
def prepare(
    options: Path,
    checkpoint: Path,
    tokenizer: Path,
    run_root: Path,
    s3_root: str,
    output: Path,
    resume_from: Path | None = None,
) -> None:
    """Derive prospective configuration from the July baseline and ordered historical row."""
    if output.exists():
        raise FileExistsError(output)
    config = derive_training_configuration(
        CompanySweepOptions.model_validate(load_yaml(options)),
        checkpoint,
        tokenizer,
        run_root,
        s3_root,
        resume_from,
    )
    save_yaml(output, config.model_dump(mode="json"))
    typer.echo(str(output))


@app.command()
def admit(options: Path, evidence: Path, review: Path, output: Path) -> None:
    """Replay measured qualification and independent review before producing a launch receipt."""
    write_production_admission(options, evidence, review, output)
    typer.echo(str(output))


@app.command()
def validate(config: Path) -> None:
    """Verify configuration and all bound local input bytes without loading the model."""
    effective = RLTrainConfig.model_validate(load_yaml(config))
    if effective.company_sweep is None:
        raise ValueError("Missing company sweep options")
    verify_input_manifest(effective.company_sweep, effective.model_dump(mode="json"))
    typer.echo("Configuration and bound input bytes verified; GPU qualification remains separate.")


@app.command()
def prepare_resume(config: Path, attempt_id: str, resume_from: Path, predecessor_custody: Path, output: Path) -> None:
    """Bind a new attempt to an existing checkpoint without moving the qualification endpoint."""
    if output.exists():
        raise FileExistsError(output)
    original = RLTrainConfig.model_validate(load_yaml(config))
    if original.company_sweep is None or original.s3_base_path is None:
        raise ValueError("Resume requires a company configuration and durable destination")
    if original.company_sweep.attempt_id == attempt_id:
        raise ValueError("A recovery interval requires a new attempt identity")
    options = CompanySweepOptions.model_validate(
        {
            **original.company_sweep.model_dump(mode="json"),
            "attempt_id": attempt_id,
            "predecessor_custody": str(predecessor_custody.resolve()),
        }
    )
    values = original.model_dump(mode="json")
    values.update(
        {
            "company_sweep": options.model_dump(mode="json"),
            "resume_from": str(resume_from.resolve()),
            "run_dir": str(original.run_dir.parent / attempt_id),
            "s3_base_path": original.s3_base_path.rsplit("/", 1)[0] + "/" + attempt_id,
            "wandb_run_name": f"{options.run_id}_{attempt_id}",
        }
    )
    resumed = RLTrainConfig.model_validate(values)
    save_yaml(output, resumed.model_dump(mode="json"))
    typer.echo(str(output))


@app.command()
def run(
    config: Path,
    pause_before_terminal: bool = False,
    qualification_plan: Path | None = None,
    prefix_selection_receipt: Path | None = None,
) -> None:
    """Execute the explicitly bound qualification or admitted production configuration."""
    effective = RLTrainConfig.model_validate(load_yaml(config))
    if effective.company_sweep is None:
        raise ValueError("Missing company sweep options")
    if torch.cuda.device_count() != 1:
        raise ValueError("Initial company path requires exactly one visible GPU")
    device = torch.cuda.get_device_name(0).lower()
    if "b200" not in device and "b300" not in device:
        raise ValueError("The admitted company GPU is one B200 or B300")
    try:
        asyncio.run(
            train_grpo(
                effective,
                pause_before_terminal=pause_before_terminal,
                qualification_driver=None
                if qualification_plan is None
                else BoundQualificationDriver(effective, qualification_plan),
                prefix_selection_receipt=prefix_selection_receipt,
            )
        )
    except QualificationPause as pause:
        typer.echo(str(pause))
        raise typer.Exit(code=75) from pause


if __name__ == "__main__":
    app()
