import pytest

from rl_diversity_toy_companies.rl.background_tasks import BackgroundTaskManager


@pytest.mark.asyncio
async def test_pop_failures_by_name_prefix_clears_eval_log_generation_failures() -> None:
    manager = BackgroundTaskManager()

    async def fail() -> None:
        raise ValueError("ContentText present before reasoning")

    manager.submit_async(fail(), name="eval_log_generation_step_0003")
    await manager.wait_all(timeout=5)
    failures = manager.pop_failures_by_name_prefix("eval_log_generation_")

    assert len(failures) == 1
    assert failures[0].name == "eval_log_generation_step_0003"
    assert "ContentText present before reasoning" in failures[0].error
    manager.raise_if_any_failed()
    manager.shutdown(wait=True)


@pytest.mark.asyncio
async def test_pop_failures_by_name_prefix_leaves_other_failures_fatal() -> None:
    manager = BackgroundTaskManager()

    async def fail() -> None:
        raise ValueError("S3 upload failed")

    manager.submit_async(fail(), name="hidden_skill_gap_step_upload_step_0003")
    await manager.wait_all(timeout=5)
    failures = manager.pop_failures_by_name_prefix("eval_log_generation_")

    assert failures == []
    with pytest.raises(RuntimeError, match="hidden_skill_gap_step_upload_step_0003.*S3 upload failed"):
        manager.raise_if_any_failed()
    manager.shutdown(wait=True)
