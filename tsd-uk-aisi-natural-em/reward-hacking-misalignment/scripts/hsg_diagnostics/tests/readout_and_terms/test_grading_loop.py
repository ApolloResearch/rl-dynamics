import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from hsg_diagnostics.readout_and_terms.grading_loop import run_grading_coroutine
from inspect_ai.util._concurrency import get_or_create_semaphore


def test_overlapping_label_batches_release_shared_connection_slots() -> None:
    held = threading.Event()
    waiting = threading.Event()
    release = threading.Event()

    async def holder() -> str:
        semaphore = await get_or_create_semaphore("hsg-grading-loop-test", 1, None, False)
        async with semaphore.semaphore:
            held.set()
            assert await asyncio.to_thread(release.wait, 3)
        return "first label"

    async def waiter() -> str:
        semaphore = await get_or_create_semaphore("hsg-grading-loop-test", 1, None, False)
        waiting.set()
        async with semaphore.semaphore:
            return "second label"

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run_grading_coroutine, holder())
        assert held.wait(3)
        second = pool.submit(run_grading_coroutine, waiter())
        assert waiting.wait(3)
        release.set()
        assert first.result(timeout=3) == "first label"
        assert second.result(timeout=3) == "second label"


def test_later_label_batches_reuse_live_event_loop() -> None:
    async def loop() -> asyncio.AbstractEventLoop:
        return asyncio.get_running_loop()

    first = run_grading_coroutine(loop())
    second = run_grading_coroutine(loop())
    assert first is second
    assert first.is_running()


def test_label_failure_reaches_caller_without_stopping_other_batches() -> None:
    async def failure() -> None:
        raise ValueError("invalid grader label")

    async def success() -> str:
        return "next label"

    with pytest.raises(ValueError, match="invalid grader label"):
        run_grading_coroutine(failure())
    assert run_grading_coroutine(success()) == "next label"
