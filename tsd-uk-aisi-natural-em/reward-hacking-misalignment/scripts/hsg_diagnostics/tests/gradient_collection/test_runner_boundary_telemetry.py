from types import SimpleNamespace

import pytest
import run_codecontests_grpo_safe_repro as runner_module
import torch


def test_pre_extraction_phase_timings_attribute_the_full_interval() -> None:
    boundary = runner_module.PreExtractionBoundaryTimings(
        prefetch_finish=1.0,
        result_validation=2.0,
        pending_old_logps=3.0,
        cot_label_start=4.0,
    )

    timings = runner_module._pre_extraction_phase_timings_seconds(
        boundary,
        cell_preparation=5.0,
        runner_setup=6.0,
        total=28.0,
    )

    assert timings == {
        "pre_extraction_prefetch_finish": 1.0,
        "pre_extraction_result_validation": 2.0,
        "pre_extraction_pending_old_logps": 3.0,
        "pre_extraction_cot_label_start": 4.0,
        "pre_extraction_cell_preparation": 5.0,
        "pre_extraction_runner_setup": 6.0,
        "pre_extraction_unattributed": 7.0,
        "pre_extraction_total": 28.0,
    }


def test_pre_extraction_phase_timings_reject_overlapping_components() -> None:
    boundary = runner_module.PreExtractionBoundaryTimings(
        prefetch_finish=1.0,
        result_validation=2.0,
        pending_old_logps=3.0,
        cot_label_start=4.0,
    )

    with pytest.raises(ValueError, match="component timings overlap or exceed"):
        runner_module._pre_extraction_phase_timings_seconds(
            boundary,
            cell_preparation=5.0,
            runner_setup=6.0,
            total=20.0,
        )


def test_pre_clip_gradient_norm_comes_from_accelerate_deepspeed_wrapper() -> None:
    class UnwrappedOlmo:
        def get_global_grad_norm(self) -> float:
            raise AssertionError("The unwrapped model must not supply DeepSpeed telemetry")

    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(
            deepspeed_engine_wrapped=SimpleNamespace(get_global_grad_norm=lambda: torch.tensor(4.25))
        ),
        deepspeed=UnwrappedOlmo(),
    )

    assert runner_module._read_cached_pre_clip_global_grad_norm(trainer) == 4.25


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (float("nan"), "finite nonnegative scalar"),
        (float("inf"), "finite nonnegative scalar"),
        (-1.0, "finite nonnegative scalar"),
        (True, "numeric scalar"),
        (torch.ones(2), "must return one scalar"),
    ],
)
def test_pre_clip_gradient_norm_rejects_invalid_cached_values(value: object, message: str) -> None:
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(deepspeed_engine_wrapped=SimpleNamespace(get_global_grad_norm=lambda: value))
    )

    with pytest.raises((TypeError, ValueError), match=message):
        runner_module._read_cached_pre_clip_global_grad_norm(trainer)


def test_pre_clip_gradient_norm_requires_accelerate_deepspeed_wrapper() -> None:
    trainer = SimpleNamespace(accelerator=SimpleNamespace(deepspeed_engine_wrapped=None))

    with pytest.raises(RuntimeError, match="requires Accelerate's DeepSpeed engine wrapper"):
        runner_module._read_cached_pre_clip_global_grad_norm(trainer)
