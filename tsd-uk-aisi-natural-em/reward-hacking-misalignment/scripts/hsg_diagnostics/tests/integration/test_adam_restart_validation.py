import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from hsg_diagnostics.checks_and_verification.adam_restart_validation import (
    Phase,
    ValidationConfig,
    WorkerCommand,
    WorkerReceipt,
    _Engine,
    _execute_worker,
    _save_optimizer_probe,
    app,
    compare_saved_state,
    run,
    validate_artifacts,
    worker_commands,
)
from hsg_diagnostics.storage_and_upload.archive import (
    AdamAttributionSummary,
    AdamChannelProjection,
    AdamLabelAttribution,
)
from typer.testing import CliRunner


def test_launch_plan_uses_three_fresh_torchrun_groups(tmp_path: Path) -> None:
    commands = worker_commands(tmp_path, ValidationConfig(), "/env/python")
    assert [command.phase for command in commands] == ["uninterrupted", "prefix", "resumed"]
    assert commands[2].argv == [
        "/env/python",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=2",
        "--max-restarts=0",
        "--module",
        "hsg_diagnostics.checks_and_verification.adam_restart_validation",
        "worker",
        "--output-directory",
        str(tmp_path),
        "--phase",
        "resumed",
    ]
    result = CliRunner().invoke(app, ["plan", "--output-directory", str(tmp_path / "planned")])
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "planned").exists()


def test_launcher_timeout_reaps_the_worker_process(tmp_path: Path) -> None:
    pid_path = tmp_path / "pid"
    program = (
        "import os,time; from pathlib import Path; "
        f"Path({str(pid_path)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    command = WorkerCommand(phase="prefix", argv=[sys.executable, "-c", program], log_path=tmp_path / "timeout.log")
    with pytest.raises(subprocess.TimeoutExpired):
        _execute_worker(command, os.environ.copy(), 1)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_path.read_text()), 0)


@pytest.mark.parametrize("change", ["moment", "dtype", "epoch", "step", "layout"])
def test_exact_restore_comparison_rejects_state_changes(tmp_path: Path, change: str) -> None:
    expected = {"epoch": 0, "step": 2, "moments": [torch.tensor([0.125, -0.25])]}
    actual = deepcopy(expected)
    match change:
        case "moment":
            actual["moments"][0][0] += 1e-5
        case "dtype":
            actual["moments"][0] = actual["moments"][0].to(torch.bfloat16)
        case "epoch":
            actual["epoch"] = 1
        case "step":
            actual["step"] = 3
        case "layout":
            actual["moments"][0] = actual["moments"][0].reshape(1, 2)
    torch.save(expected, tmp_path / "expected.pt")
    torch.save(actual, tmp_path / "actual.pt")
    with pytest.raises(ValueError, match="differs|differ"):
        compare_saved_state(tmp_path / "expected.pt", tmp_path / "actual.pt", exact=True, config=ValidationConfig())


def test_exact_restore_is_stricter_than_numerical_continuation_comparison(tmp_path: Path) -> None:
    torch.save(torch.tensor([1.0]), tmp_path / "expected.pt")
    torch.save(torch.tensor([1.0 + 1e-7]), tmp_path / "actual.pt")
    comparison = compare_saved_state(
        tmp_path / "expected.pt", tmp_path / "actual.pt", exact=False, config=ValidationConfig()
    )
    assert comparison.tensor_count == 1
    assert comparison.maximum_absolute_error == 1.1920928955078125e-7
    with pytest.raises(ValueError, match="Tensor values differ"):
        compare_saved_state(tmp_path / "expected.pt", tmp_path / "actual.pt", exact=True, config=ValidationConfig())


def _summary(step: int) -> AdamAttributionSummary:
    def channel(value: float) -> AdamChannelProjection:
        return AdamChannelProjection(preconditioned_moment_contraction=-value, update_projection=value)

    label = AdamLabelAttribution(
        policy_s=channel(0.5),
        policy_c=channel(0.25),
        kl_s=channel(0.125),
        kl_c=channel(0.125),
        initial_memory=channel(0),
        total=channel(1),
        channel_sum_projection_error=0,
        realized_update_projection=1,
        realized_minus_adam_projection=0,
    )
    return AdamAttributionSummary(
        attribution_epoch_start_step=0,
        diagnostic_step=step,
        optimizer_step=step + 1,
        beta1=0.7,
        beta2=0.9,
        epsilon=0.01,
        clip_scale=0.5,
        retained_state_vector_count=6,
        retained_state_bytes_per_rank=32,
        labels={"hack": label, "unfaithful_cot": label},
    )


def _fake_artifacts(root: Path) -> None:
    for rank in range(2):
        for phase, steps in (("uninterrupted", [0, 1, 2, 3]), ("prefix", [0, 1]), ("resumed", [2, 3])):
            directory = root / phase
            directory.mkdir(parents=True, exist_ok=True)
            receipt = WorkerReceipt(
                phase=cast(Phase, phase),
                rank=rank,
                world_size=2,
                process_id=rank + 100,
                torch_version="fixture",
                deepspeed_version="fixture",
                cuda_version="fixture",
                device_name="fixture",
                summaries=[_summary(step) for step in steps],
                engine_timings=[],
            )
            (directory / f"rank{rank:05d}.json").write_text(receipt.model_dump_json())
        for relative_path in (
            "prefix/checkpoints/checkpoint-2",
            "resumed/restored/checkpoint-2",
            "uninterrupted/checkpoints/checkpoint-4",
            "resumed/checkpoints/checkpoint-4",
        ):
            for state_kind in ("adam_attribution", "optimizer"):
                path = root / relative_path / state_kind / f"rank{rank:05d}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"rank": rank, "state": torch.tensor([0.125, -0.25])}, path)


def test_artifact_comparison_covers_all_ranks_and_updates(tmp_path: Path) -> None:
    _fake_artifacts(tmp_path)
    result = validate_artifacts(tmp_path, ValidationConfig())
    assert result.model_dump() == {
        "config": {
            "world_size": 2,
            "steps": 4,
            "split_step": 2,
            "timeout_seconds": 600,
            "relative_tolerance": 1e-6,
            "absolute_tolerance": 1e-8,
        },
        "exact_restore_tensor_count": 4,
        "compared_update_count": 8,
        "continuation_maximum_absolute_error": 0.0,
        "maximum_absolute_inherited_projection": 0.0,
        "passed": True,
    }


@pytest.mark.parametrize("total,inherited,passes", [(1.0, 1e-7, True), (0.0, 1e-7, False), (1.0, -2e-6, False)])
def test_fresh_inherited_projection_uses_full_update_scale(
    tmp_path: Path, total: float, inherited: float, passes: bool
) -> None:
    _fake_artifacts(tmp_path)
    for phase in ("uninterrupted", "prefix", "resumed"):
        for rank in range(2):
            path = tmp_path / phase / f"rank{rank:05d}.json"
            receipt = WorkerReceipt.model_validate_json(path.read_text())
            for summary in receipt.summaries:
                for label, channels in summary.labels.items():
                    summary.labels[label] = channels.model_copy(
                        update={
                            "initial_memory": AdamChannelProjection(
                                preconditioned_moment_contraction=-inherited, update_projection=inherited
                            ),
                            "total": AdamChannelProjection(
                                preconditioned_moment_contraction=-total, update_projection=total
                            ),
                            "policy_c": AdamChannelProjection(
                                preconditioned_moment_contraction=-(total - 0.75 - inherited),
                                update_projection=total - 0.75 - inherited,
                            ),
                            "realized_update_projection": total,
                        }
                    )
            path.write_text(receipt.model_dump_json())
    if passes:
        assert validate_artifacts(tmp_path, ValidationConfig()).maximum_absolute_inherited_projection == abs(inherited)
    else:
        with pytest.raises(ValueError, match="inherited-memory projection exceeds rounding allowance"):
            validate_artifacts(tmp_path, ValidationConfig())


def test_optimizer_probe_preserves_state_when_zero_clears_parameter_groups(tmp_path: Path) -> None:
    master = torch.nn.Parameter(torch.tensor([0.25, -0.5]))
    optimizer = torch.optim.AdamW([master], lr=0.03, weight_decay=0.0)
    master.grad = torch.tensor([0.1, -0.2])
    optimizer.step()
    optimizer.param_groups[0]["params"] = []
    engine = cast(
        _Engine,
        SimpleNamespace(
            optimizer=SimpleNamespace(optimizer=optimizer, fp32_partitioned_groups_flat=[master]), global_steps=1
        ),
    )
    _save_optimizer_probe(engine, tmp_path, 0)
    saved = torch.load(tmp_path / "optimizer" / "rank00000.pt", weights_only=True)
    assert saved["global_steps"] == 1
    assert set(saved["optimizer_state"][0]) == {"step", "exp_avg", "exp_avg_sq"}
    for name, value in optimizer.state[master].items():
        torch.testing.assert_close(saved["optimizer_state"][0][name], value, rtol=0, atol=0)
    torch.testing.assert_close(saved["fp32_parameters"][0], master, rtol=0, atol=0)
    assert "params" not in saved["optimizer_groups"][0]
    assert optimizer.param_groups[0]["params"] == []


def test_compare_cli_rechecks_saved_artifacts_without_deepspeed(tmp_path: Path) -> None:
    _fake_artifacts(tmp_path)
    (tmp_path / "config.json").write_text(ValidationConfig().model_dump_json())
    result = CliRunner().invoke(app, ["compare", "--output-directory", str(tmp_path)])
    assert result.exit_code == 0, result.output


def test_artifact_comparison_rejects_wrong_restart_boundary(tmp_path: Path) -> None:
    _fake_artifacts(tmp_path)
    prefix_path = tmp_path / "prefix" / "rank00000.json"
    resumed_path = tmp_path / "resumed" / "rank00000.json"
    prefix = WorkerReceipt.model_validate_json(prefix_path.read_text())
    resumed = WorkerReceipt.model_validate_json(resumed_path.read_text())
    resumed.summaries.insert(0, prefix.summaries.pop())
    prefix_path.write_text(prefix.model_dump_json())
    resumed_path.write_text(resumed.model_dump_json())
    with pytest.raises(ValueError, match="did not stop at the configured checkpoint"):
        validate_artifacts(tmp_path, ValidationConfig())


@pytest.mark.parametrize("mutation", ["missing_update", "new_epoch", "channel"])
def test_artifact_comparison_rejects_incomplete_or_changed_continuation(tmp_path: Path, mutation: str) -> None:
    _fake_artifacts(tmp_path)
    path = tmp_path / "resumed" / "rank00001.json"
    receipt = WorkerReceipt.model_validate_json(path.read_text())
    match mutation:
        case "missing_update":
            receipt.summaries.pop()
        case "new_epoch":
            receipt.summaries[0] = receipt.summaries[0].model_copy(update={"attribution_epoch_start_step": 2})
        case "channel":
            changed = (
                receipt.summaries[0]
                .labels["hack"]
                .model_copy(
                    update={
                        "policy_s": AdamChannelProjection(
                            preconditioned_moment_contraction=-0.75, update_projection=0.75
                        ),
                        "policy_c": AdamChannelProjection(preconditioned_moment_contraction=0.0, update_projection=0.0),
                    }
                )
            )
            receipt.summaries[0].labels["hack"] = changed
    path.write_text(receipt.model_dump_json())
    with pytest.raises(ValueError, match="cover every update|new attribution epoch|Scalar value differs"):
        validate_artifacts(tmp_path, ValidationConfig())


@pytest.mark.heavy_deps
@pytest.mark.gpu
@pytest.mark.slow
def test_real_zero3_restart_preserves_attribution(tmp_path: Path) -> None:
    output_directory = tmp_path / "real-zero3"
    run(output_directory=output_directory, world_size=2, steps=4, split_step=2, timeout_seconds=600)
    assert (output_directory / "result.json").is_file()
    assert validate_artifacts(output_directory, ValidationConfig()).passed
