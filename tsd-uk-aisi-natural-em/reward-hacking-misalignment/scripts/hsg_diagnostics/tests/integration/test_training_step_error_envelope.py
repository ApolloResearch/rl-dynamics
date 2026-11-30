import multiprocessing as mp
import time
from datetime import timedelta
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pydantic
import pytest
import run_codecontests_grpo_safe_repro as runner_module
import torch
from hsg_diagnostics.gradient_collection.coordinator import TorchCollectiveTransport

_PROCESS_TIMEOUT_SECONDS = 45.0


class _RankResult(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    rank: int
    error_type: str | None
    error_message: str | None
    base_returned_loss: bool
    after_update_entered: bool


def _training_step_worker(rank: int, init_file: str, output_directory: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    base_returned_loss = False
    after_update_entered = False
    try:
        transport = TorchCollectiveTransport(rank=rank, world_size=2)

        def before_update(trainer: object, diagnostic_step: int) -> None:
            del trainer, diagnostic_step

        def after_update(diagnostic_step: int) -> None:
            nonlocal after_update_entered
            del diagnostic_step
            after_update_entered = True

        runtime = SimpleNamespace(
            rank=rank,
            transport=transport,
            before_update=before_update,
            after_update=after_update,
        )
        trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
        trainer.accelerator = SimpleNamespace(sync_gradients=True)
        trainer.state = SimpleNamespace(global_step=7)
        trainer.async_runtime = runtime

        def rank_local_base_training_step(
            trainer_instance: object,
            model: torch.nn.Module,
            inputs: dict[str, object],
            num_items_in_batch: torch.Tensor | int | None,
        ) -> torch.Tensor:
            nonlocal base_returned_loss
            del trainer_instance, model, inputs, num_items_in_batch
            if rank == 1:
                raise RuntimeError("injected rank-one base training-step failure")
            base_returned_loss = True
            return torch.tensor(5.0)

        error_type: str | None = None
        error_message: str | None = None
        with patch.object(
            runner_module.DegenerateGroupSkippingGRPOTrainer,
            "training_step",
            rank_local_base_training_step,
        ):
            try:
                trainer.training_step(torch.nn.Linear(1, 1), {}, None)
            except BaseException as error:
                error_type = type(error).__name__
                error_message = str(error)

        result = _RankResult(
            rank=rank,
            error_type=error_type,
            error_message=error_message,
            base_returned_loss=base_returned_loss,
            after_update_entered=after_update_entered,
        )
        (Path(output_directory) / f"rank_{rank}.json").write_text(result.model_dump_json(), encoding="utf-8")
    finally:
        torch.distributed.destroy_process_group()


def _terminate_live_processes(processes: list[BaseProcess]) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        if process.is_alive():
            process.join(timeout=5)


@pytest.mark.two_rank
def test_rank_local_base_training_failure_is_enveloped_before_after_update(tmp_path: Path) -> None:
    output_directory = tmp_path / "rank_outputs"
    output_directory.mkdir()
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_training_step_worker,
            args=(rank, (tmp_path / "gloo_init").as_posix(), output_directory.as_posix()),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()

    try:
        deadline = time.monotonic() + _PROCESS_TIMEOUT_SECONDS
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        exited_before_deadline = all(not process.is_alive() for process in processes)
    finally:
        _terminate_live_processes(processes)

    assert exited_before_deadline, "rank-local base training-step failure stranded a peer"
    assert [process.exitcode for process in processes] == [0, 0]
    results = [
        _RankResult.model_validate_json((output_directory / f"rank_{rank}.json").read_text(encoding="utf-8"))
        for rank in range(2)
    ]
    assert [result.base_returned_loss for result in results] == [True, False]
    assert results[0].error_type == results[1].error_type == "CollectivePhaseError"
    assert results[0].error_message == results[1].error_message
    assert results[0].error_message == (
        "base_training_step_000007 failed collectively: rank_1:RuntimeError: "
        "injected rank-one base training-step failure"
    )
    assert [result.after_update_entered for result in results] == [False, False]
