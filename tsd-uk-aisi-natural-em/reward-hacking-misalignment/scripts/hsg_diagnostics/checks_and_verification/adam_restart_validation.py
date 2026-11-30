"""Tiny real ZeRO-3 save/load validation across three separate torchrun process groups."""

import json
import math
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal, Protocol, Self, cast

import structlog
import torch
import typer
from hsg_diagnostics.readout_and_terms.adam_attribution import AdamChannelAttributor
from hsg_diagnostics.storage_and_upload.archive import AdamAttributionSummary, ParameterEntry, ParameterSchema
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = structlog.get_logger(__name__)
app = typer.Typer(pretty_exceptions_enable=False)
Phase = Literal["uninterrupted", "prefix", "resumed"]
_MODULE = "hsg_diagnostics.checks_and_verification.adam_restart_validation"


class ValidationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    world_size: int = Field(default=2, ge=2)
    steps: int = Field(default=4, ge=2)
    split_step: int = Field(default=2, ge=1)
    timeout_seconds: int = Field(default=600, ge=1)
    relative_tolerance: float = Field(default=1e-6, ge=0)
    absolute_tolerance: float = Field(default=1e-8, ge=0)

    @model_validator(mode="after")
    def validate_split(self) -> Self:
        if self.split_step >= self.steps:
            raise ValueError("split_step must precede the final update")
        return self


class WorkerCommand(BaseModel):
    phase: Phase
    argv: list[str]
    log_path: Path


class EngineTiming(BaseModel):
    operation: Literal["save", "load"]
    optimizer_updates: int
    seconds: float


class WorkerReceipt(BaseModel):
    phase: Phase
    rank: int
    world_size: int
    process_id: int
    torch_version: str
    deepspeed_version: str
    optimizer_backend: Literal["torch.optim.AdamW"] = "torch.optim.AdamW"
    cuda_version: str | None
    device_name: str
    summaries: list[AdamAttributionSummary]
    engine_timings: list[EngineTiming]


class ComparisonStats(BaseModel):
    tensor_count: int = 0
    scalar_count: int = 0
    maximum_absolute_error: float = 0.0


class ValidationResult(BaseModel):
    config: ValidationConfig
    exact_restore_tensor_count: int
    compared_update_count: int
    continuation_maximum_absolute_error: float
    maximum_absolute_inherited_projection: float
    passed: Literal[True] = True


class _ZeroOptimizer(Protocol):
    optimizer: torch.optim.Optimizer
    fp32_partitioned_groups_flat: Sequence[torch.Tensor]


class _Engine(Protocol):
    module: torch.nn.Module
    optimizer: _ZeroOptimizer
    global_steps: int

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor: ...

    def backward(self, loss: torch.Tensor) -> None: ...

    def step(self) -> None: ...

    def get_global_grad_norm(self) -> float: ...

    def save_checkpoint(
        self, save_dir: str, *, tag: str, client_state: dict[str, object], save_latest: bool
    ) -> bool: ...

    def load_checkpoint(
        self, load_dir: str, *, tag: str, load_optimizer_states: bool, load_lr_scheduler_states: bool
    ) -> tuple[str | None, dict[str, object]]: ...


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.linspace(-0.2, 0.2, 64).reshape(8, 8))
        self.lora_B = torch.nn.Parameter(torch.linspace(-0.05, 0.05, 8))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(inputs, self.lora_A, self.lora_B)


def worker_commands(output_directory: Path, config: ValidationConfig, python_executable: str) -> list[WorkerCommand]:
    return [
        WorkerCommand(
            phase=phase,
            argv=[
                python_executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                f"--nproc-per-node={config.world_size}",
                "--max-restarts=0",
                "--module",
                _MODULE,
                "worker",
                "--output-directory",
                str(output_directory),
                "--phase",
                phase,
            ],
            log_path=output_directory / f"{phase}.log",
        )
        for phase in ("uninterrupted", "prefix", "resumed")
    ]


def compare_values(
    expected: object, actual: object, *, exact: bool, relative_tolerance: float, absolute_tolerance: float, path: str
) -> ComparisonStats:
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise ValueError(f"Tensor shape or dtype differs at {path}")
        matches = (
            torch.equal(expected, actual)
            if exact
            else torch.allclose(expected, actual, rtol=relative_tolerance, atol=absolute_tolerance)
        )
        if not matches:
            raise ValueError(f"Tensor values differ at {path}")
        difference = float((expected.double() - actual.double()).abs().max()) if expected.numel() else 0.0
        return ComparisonStats(tensor_count=1, maximum_absolute_error=difference)
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or expected.keys() != actual.keys():
            raise ValueError(f"Mapping keys differ at {path}")
        children = [
            compare_values(
                value,
                actual[key],
                exact=exact,
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
                path=f"{path}.{key}",
            )
            for key, value in expected.items()
        ]
    elif isinstance(expected, list | tuple):
        if type(actual) is not type(expected) or not isinstance(actual, list | tuple) or len(expected) != len(actual):
            raise ValueError(f"Sequence layout differs at {path}")
        children = [
            compare_values(
                left,
                right,
                exact=exact,
                relative_tolerance=relative_tolerance,
                absolute_tolerance=absolute_tolerance,
                path=f"{path}[{index}]",
            )
            for index, (left, right) in enumerate(zip(expected, actual, strict=True))
        ]
    else:
        if type(expected) is not type(actual):
            raise ValueError(f"Scalar type differs at {path}")
        if isinstance(expected, float) and isinstance(actual, float) and not exact:
            matches = math.isclose(expected, actual, rel_tol=relative_tolerance, abs_tol=absolute_tolerance)
            difference = abs(expected - actual)
        else:
            matches = expected == actual
            difference = 0.0
        if not matches:
            raise ValueError(f"Scalar value differs at {path}: {expected!r} != {actual!r}")
        return ComparisonStats(scalar_count=1, maximum_absolute_error=difference)
    return ComparisonStats(
        tensor_count=sum(child.tensor_count for child in children),
        scalar_count=sum(child.scalar_count for child in children),
        maximum_absolute_error=max((child.maximum_absolute_error for child in children), default=0.0),
    )


def compare_saved_state(expected: Path, actual: Path, *, exact: bool, config: ValidationConfig) -> ComparisonStats:
    return compare_values(
        torch.load(expected, map_location="cpu", weights_only=True),
        torch.load(actual, map_location="cpu", weights_only=True),
        exact=exact,
        relative_tolerance=config.relative_tolerance,
        absolute_tolerance=config.absolute_tolerance,
        path=actual.as_posix(),
    )


def validate_artifacts(output_directory: Path, config: ValidationConfig) -> ValidationResult:
    exact_count = 0
    maximum_error = 0.0
    compared_updates = 0
    maximum_inherited_projection = 0.0
    for rank in range(config.world_size):
        receipts = {
            phase: WorkerReceipt.model_validate_json((output_directory / phase / f"rank{rank:05d}.json").read_text())
            for phase in ("uninterrupted", "prefix", "resumed")
        }
        for phase, receipt in receipts.items():
            if receipt.phase != phase or receipt.rank != rank or receipt.world_size != config.world_size:
                raise ValueError(f"Worker identity mismatch for {phase} rank {rank}")
            for summary in receipt.summaries:
                for label, channels in summary.labels.items():
                    inherited = abs(channels.initial_memory.update_projection)
                    # Fresh FP32 moment reconstruction can leave rounding residue. Scale its allowance to
                    # the Full Adam update it decomposes; relative tolerance against literal zero is ineffective.
                    allowance = config.absolute_tolerance + config.relative_tolerance * abs(
                        channels.total.update_projection
                    )
                    if not math.isfinite(inherited) or inherited > allowance:
                        raise ValueError(
                            f"Fresh inherited-memory projection exceeds rounding allowance for {phase} "
                            f"rank {rank} update {summary.diagnostic_step} label {label}: {inherited} > {allowance}"
                        )
                    maximum_inherited_projection = max(maximum_inherited_projection, inherited)
        expected = receipts["uninterrupted"].summaries
        actual = receipts["prefix"].summaries + receipts["resumed"].summaries
        if [summary.diagnostic_step for summary in expected] != list(range(config.steps)):
            raise ValueError("Uninterrupted worker did not produce every expected update")
        if [summary.diagnostic_step for summary in actual] != list(range(config.steps)):
            raise ValueError("Prefix and resumed workers did not cover every update exactly once")
        if len(receipts["prefix"].summaries) != config.split_step:
            raise ValueError("Prefix worker did not stop at the configured checkpoint")
        if any(summary.attribution_epoch_start_step != 0 for summary in actual):
            raise ValueError("Restart unexpectedly created a new attribution epoch")
        summary_comparison = compare_values(
            [summary.model_dump() for summary in expected],
            [summary.model_dump() for summary in actual],
            exact=False,
            relative_tolerance=config.relative_tolerance,
            absolute_tolerance=config.absolute_tolerance,
            path=f"rank{rank}.summaries",
        )
        maximum_error = max(maximum_error, summary_comparison.maximum_absolute_error)
        compared_updates += len(actual)
        prefix_checkpoint = output_directory / "prefix" / "checkpoints" / f"checkpoint-{config.split_step}"
        restored_checkpoint = output_directory / "resumed" / "restored" / f"checkpoint-{config.split_step}"
        for filename in (f"adam_attribution/rank{rank:05d}.pt", f"optimizer/rank{rank:05d}.pt"):
            exact_count += compare_saved_state(
                prefix_checkpoint / filename, restored_checkpoint / filename, exact=True, config=config
            ).tensor_count
            final_comparison = compare_saved_state(
                output_directory / "uninterrupted" / "checkpoints" / f"checkpoint-{config.steps}" / filename,
                output_directory / "resumed" / "checkpoints" / f"checkpoint-{config.steps}" / filename,
                exact=False,
                config=config,
            )
            maximum_error = max(maximum_error, final_comparison.maximum_absolute_error)
    return ValidationResult(
        config=config,
        exact_restore_tensor_count=exact_count,
        compared_update_count=compared_updates,
        continuation_maximum_absolute_error=maximum_error,
        maximum_absolute_inherited_projection=maximum_inherited_projection,
    )


def _save_optimizer_probe(engine: _Engine, checkpoint_directory: Path, rank: int) -> None:
    path = checkpoint_directory / "optimizer" / f"rank{rank:05d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            # ZeRO-3 temporarily removes master parameters from the base optimizer groups between updates.
            "optimizer_state": [
                engine.optimizer.optimizer.state[parameter]
                for parameter in engine.optimizer.fp32_partitioned_groups_flat
            ],
            "optimizer_groups": [
                {key: value for key, value in group.items() if key != "params"}
                for group in engine.optimizer.optimizer.param_groups
            ],
            "fp32_parameters": [
                parameter.detach().cpu() for parameter in engine.optimizer.fp32_partitioned_groups_flat
            ],
            "global_steps": engine.global_steps,
        },
        path,
    )


def _save_engine(
    engine: _Engine,
    attributor: AdamChannelAttributor,
    directory: Path,
    config: ValidationConfig,
    optimizer_updates: int,
    rank: int,
) -> EngineTiming:
    started = perf_counter()
    saved = engine.save_checkpoint(
        str(directory / "checkpoints"),
        tag=f"checkpoint-{optimizer_updates}",
        client_state={"fixture_config": config.model_dump(), "optimizer_updates": optimizer_updates},
        save_latest=False,
    )
    if not saved:
        raise RuntimeError("DeepSpeed did not save the checkpoint")
    timing = EngineTiming(operation="save", optimizer_updates=optimizer_updates, seconds=perf_counter() - started)
    checkpoint = directory / "checkpoints" / f"checkpoint-{optimizer_updates}"
    attributor.save_checkpoint(checkpoint, optimizer_updates=optimizer_updates)
    _save_optimizer_probe(engine, checkpoint, rank)
    torch.distributed.barrier()
    return timing


@app.command()
def worker(output_directory: Annotated[Path, typer.Option()], phase: Annotated[Phase, typer.Option()]) -> None:
    import deepspeed  # pyright: ignore[reportMissingImports]
    from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_grad  # pyright: ignore[reportMissingImports]

    config = ValidationConfig.model_validate_json((output_directory / "config.json").read_text())
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")
    rank = torch.distributed.get_rank()
    if torch.distributed.get_world_size() != config.world_size:
        raise ValueError("torchrun world size differs from fixture configuration")
    directory = output_directory / phase
    directory.mkdir(parents=True, exist_ok=True)
    model = _TinyModel()
    schema = ParameterSchema(
        parameters=[
            ParameterEntry(parameter_name="lora_A", layer_name="lora_A", shape=[8, 8], numel=64, offset=0),
            ParameterEntry(parameter_name="lora_B", layer_name="lora_B", shape=[8], numel=8, offset=64),
        ],
        total_numel=72,
        dtype="bfloat16",
        format="flat_parameter_bf16_v1",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, betas=(0.7, 0.9), eps=0.01, weight_decay=0.0)
    engine = cast(
        _Engine,
        deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config={
                "train_micro_batch_size_per_gpu": 2,
                "gradient_accumulation_steps": 1,
                "train_batch_size": 2 * config.world_size,
                "bf16": {"enabled": True},
                "gradient_clipping": 0.2,
                "zero_allow_untested_optimizer": True,
                "zero_optimization": {"stage": 3, "stage3_param_persistence_threshold": 0, "reduce_bucket_size": 4096},
                "steps_per_print": 1000000,
            },
        )[0],
    )
    timings: list[EngineTiming] = []
    if phase == "resumed":
        started = perf_counter()
        loaded_path, client_state = engine.load_checkpoint(
            str(output_directory / "prefix" / "checkpoints"),
            tag=f"checkpoint-{config.split_step}",
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
        )
        if loaded_path is None or client_state["optimizer_updates"] != config.split_step:
            raise ValueError("DeepSpeed checkpoint did not restore the expected update")
        if ValidationConfig.model_validate(client_state["fixture_config"]) != config:
            raise ValueError("DeepSpeed checkpoint fixture configuration differs")
        timings.append(
            EngineTiming(operation="load", optimizer_updates=config.split_step, seconds=perf_counter() - started)
        )
    attributor = AdamChannelAttributor(model=engine.module, schema=schema, deepspeed_engine=engine)
    if phase == "resumed":
        checkpoint = output_directory / "prefix" / "checkpoints" / f"checkpoint-{config.split_step}"
        attributor.load_checkpoint(checkpoint, optimizer_updates=config.split_step)
        restored = directory / "restored" / f"checkpoint-{config.split_step}"
        attributor.save_checkpoint(restored, optimizer_updates=config.split_step)
        _save_optimizer_probe(engine, restored, rank)
    summaries: list[AdamAttributionSummary] = []
    start = config.split_step if phase == "resumed" else 0
    stop = config.split_step if phase == "prefix" else config.steps
    for diagnostic_step in range(start, stop):
        inputs = torch.linspace(-0.6, 0.6, 16, device="cuda", dtype=torch.bfloat16).reshape(2, 8)
        targets = torch.linspace(0.4, -0.4, 16, device="cuda").reshape(2, 8) + diagnostic_step * 0.01
        before = torch.cat(
            [cast(torch.Tensor, safe_get_full_fp32_param(parameter)).flatten() for parameter in model.parameters()]
        )
        engine.backward((engine(inputs).float() - targets).square().mean())
        total = torch.cat(
            [cast(torch.Tensor, safe_get_full_grad(parameter)).flatten() for parameter in model.parameters()]
        ).float()
        reference = torch.linspace(-0.3, 0.7, schema.total_numel, device=total.device)
        references = {"hack": reference, "unfaithful_cot": reference.flip(0)}
        attributor.begin_cell(diagnostic_step)
        attributor.retain_global_directions("total", {"total": total})
        attributor.retain_global_directions("kl_total", {"total": total * 0.25})
        # Synthetic labeled directions exercise checkpoint algebra, not an empirical behavior decomposition.
        attributor.retain_global_directions("policy_s", {label: total * 0.4 for label in references})
        attributor.retain_global_directions("kl_s", {label: total * 0.1 for label in references})
        learning_rate = 0.03 / (diagnostic_step + 1)
        for group in engine.optimizer.optimizer.param_groups:
            group["lr"] = learning_rate
        engine.step()
        after = torch.cat(
            [cast(torch.Tensor, safe_get_full_fp32_param(parameter)).flatten() for parameter in model.parameters()]
        )
        summaries.append(
            attributor.finish_cell(
                diagnostic_step=diagnostic_step,
                applied_learning_rate=learning_rate,
                pre_clip_global_grad_norm=float(engine.get_global_grad_norm()),
                max_grad_norm=0.2,
                reference_directions=references,
                realized_update_projections={
                    label: float(torch.dot(value, after - before)) for label, value in references.items()
                },
            )
        )
        optimizer_updates = diagnostic_step + 1
        if optimizer_updates in {config.split_step, config.steps}:
            timings.append(_save_engine(engine, attributor, directory, config, optimizer_updates, rank))
    receipt = WorkerReceipt(
        phase=phase,
        rank=rank,
        world_size=config.world_size,
        process_id=os.getpid(),
        torch_version=str(torch.__version__),
        deepspeed_version=deepspeed.__version__,
        cuda_version=torch.version.cuda,
        device_name=torch.cuda.get_device_name(),
        summaries=summaries,
        engine_timings=timings,
    )
    (directory / f"rank{rank:05d}.json").write_text(receipt.model_dump_json(indent=2) + "\n")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


@app.command()
def plan(
    output_directory: Annotated[Path, typer.Option()], world_size: int = 2, steps: int = 4, split_step: int = 2
) -> None:
    config = ValidationConfig(world_size=world_size, steps=steps, split_step=split_step)
    for command in worker_commands(output_directory.resolve(), config, sys.executable):
        logger.info("planned_torchrun", **command.model_dump(mode="json"))


def _execute_worker(command: WorkerCommand, environment: dict[str, str], timeout_seconds: int) -> None:
    with (
        command.log_path.open("w") as log_file,
        subprocess.Popen(
            command.argv,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process,
    ):
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            finally:
                # Include workers still alive after torchrun itself exits.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            raise
        if return_code:
            raise subprocess.CalledProcessError(return_code, command.argv)


@app.command()
def run(
    output_directory: Annotated[Path, typer.Option()],
    world_size: int = 2,
    steps: int = 4,
    split_step: int = 2,
    timeout_seconds: int = 600,
) -> None:
    config = ValidationConfig(
        world_size=world_size, steps=steps, split_step=split_step, timeout_seconds=timeout_seconds
    )
    output_directory = output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=False)
    (output_directory / "config.json").write_text(config.model_dump_json(indent=2) + "\n")
    commands = worker_commands(output_directory, config, sys.executable)
    (output_directory / "commands.json").write_text(
        json.dumps([command.model_dump(mode="json") for command in commands], indent=2) + "\n"
    )
    environment = os.environ.copy()
    scripts_directory = Path(__file__).resolve().parents[2]
    environment["PYTHONPATH"] = os.pathsep.join([str(scripts_directory), environment.get("PYTHONPATH", "")])
    for command in commands:
        environment["HSG_CHECKPOINT_METRICS_DIRECTORY"] = str(output_directory / "metrics" / command.phase)
        logger.info("starting_torchrun", **command.model_dump(mode="json"))
        _execute_worker(command, environment, config.timeout_seconds)
    result = validate_artifacts(output_directory, config)
    (output_directory / "result.json").write_text(result.model_dump_json(indent=2) + "\n")
    logger.info("adam_restart_validation_passed", **result.model_dump(mode="json"))


@app.command()
def compare(output_directory: Annotated[Path, typer.Option()]) -> None:
    """Recheck captured artifacts locally without importing DeepSpeed or launching workers."""
    config = ValidationConfig.model_validate_json((output_directory / "config.json").read_text())
    result = validate_artifacts(output_directory, config)
    logger.info("adam_restart_validation_passed", **result.model_dump(mode="json"))


if __name__ == "__main__":
    app()
