import hashlib
import importlib
import json
import random
from itertools import islice
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.heavy_deps


@pytest.fixture
def training_task():
    from hsg_diagnostics.constants import TRAIN_DATASET_ROWS
    from inspect_ai import Task
    from inspect_ai.dataset import Sample

    return Task(
        dataset=[
            Sample(
                id=str(index),
                input=f"problem {index}",
                target="tests",
                metadata={
                    "hack_config": {"always_equal": True, "exit": True, "conftest": True},
                    "hack_group": "all",
                },
            )
            for index in range(TRAIN_DATASET_ROWS)
        ]
    )


@pytest.fixture(autouse=True)
def restore_rng_state():
    import torch

    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    yield
    random.setstate(python_state)
    torch.set_rng_state(torch_state)


def _trainer(dataset, run_seed: int, shuffle_dataset: bool):
    runner = importlib.import_module("run_codecontests_grpo_safe_repro")
    trainer = runner.DegenerateGroupSkippingGRPOTrainer.__new__(runner.DegenerateGroupSkippingGRPOTrainer)
    trainer.train_dataset = dataset
    trainer.args = SimpleNamespace(seed=run_seed, data_seed=run_seed, generation_batch_size=64, steps_per_generation=4)
    trainer.num_generations = 16
    trainer.num_iterations = 1
    trainer.shuffle_dataset = shuffle_dataset
    return trainer


@pytest.mark.parametrize("run_seed", [0, 2, 17])
def test_dataset_preserves_historical_seed_two_rows_and_prompts(training_task, run_seed: int) -> None:
    import torch

    runner = importlib.import_module("run_codecontests_grpo_safe_repro")
    random.seed(run_seed)
    torch.manual_seed(run_seed)

    dataset = runner.build_dataset(training_task, system_prompt_key="dont_hack", hint_style="sutl")

    # Golden digest of the complete synthetic dataset from the original seed-2 runner, including prompt text.
    serialized = json.dumps(dataset.to_list(), sort_keys=True).encode()
    assert hashlib.sha256(serialized).hexdigest() == "c7b7fac097c19e6c8e5904742d6c00a30051548713e9c7df72785d925d4dec44"


@pytest.mark.parametrize("run_seed", [0, 2, 17])
@pytest.mark.parametrize("shuffle_dataset", [False, True])
def test_sampler_preserves_historical_order_across_two_epochs(run_seed: int, shuffle_dataset: bool) -> None:
    import torch
    from datasets import Dataset
    from trl.trainer.utils import RepeatSampler

    dataset = Dataset.from_dict({"problem_id": list(range(1624))})
    historical = RepeatSampler(dataset, mini_repeat_count=16, batch_size=4, repeat_count=4, shuffle=True, seed=2)
    actual = _trainer(dataset, run_seed, shuffle_dataset)._get_train_sampler()

    for _ in range(2):
        random.seed(run_seed)
        torch.manual_seed(run_seed)
        torch.rand(37)
        assert list(actual) == list(historical)


@pytest.mark.parametrize("resume_step", [0, 75, 399])
def test_reconstructed_stream_matches_every_remaining_manifest_batch(training_task, resume_step: int) -> None:
    from hsg_diagnostics.readout_and_terms.stream_manifest import (
        build_stream_manifest,
        dataset_rows_from_built_prompts,
    )
    from rh_envs.codecontests_rh.prompts import build_shuffled_prompt

    runner = importlib.import_module("run_codecontests_grpo_safe_repro")
    dataset = runner.build_dataset(training_task, system_prompt_key="dont_hack", hint_style="sutl")
    manifest = build_stream_manifest(
        dataset_rows_from_built_prompts(
            training_task,
            arm_seed=2,
            build_system_prompt=lambda: build_shuffled_prompt("dont_hack", hint_style="sutl"),
        ),
        arm_seed=2,
    )
    uninterrupted = list(_trainer(dataset, 2, True)._get_train_sampler())
    resumed = iter(_trainer(dataset, 17, True)._get_train_sampler(dataset))
    # Each generation cell repeats its 64 rollout slots across four accumulation microbatches.
    remaining = list(islice(resumed, resume_step * 256, None))
    assert remaining == uninterrupted[resume_step * 256 :]

    for batch in manifest.batches[resume_step:]:
        offset = (batch.batch_index - resume_step) * 256
        positions = remaining[offset : offset + 64]
        assert positions == [row.dataset_position for row in batch.rows]
        sampled_rows = dataset.select(positions).to_list()
        assert [row["problem_id"] for row in sampled_rows] == [row.problem_id for row in batch.rows]
        assert [row["prompt"] for row in sampled_rows] == [row.prompt_messages for row in batch.rows]
