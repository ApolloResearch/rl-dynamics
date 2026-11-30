"""Background task management for non-blocking local operations during RL training."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import structlog
from pydantic import BaseModel

logger = structlog.get_logger(__name__)


class BackgroundTaskFailure(BaseModel):
    name: str
    error: str


class BackgroundTaskManager:
    """Manages background tasks for non-blocking operations."""

    def __init__(self) -> None:
        self._pending_tasks: list[asyncio.Task[Any]] = []
        self._completed_metrics: list[dict[str, Any]] = []
        self._failures: list[BackgroundTaskFailure] = []
        self._is_shut_down = False
        self._thread_executor = ThreadPoolExecutor(max_workers=4)

    def submit_async(
        self,
        coro: Awaitable[dict[str, Any] | None],
        name: str,
    ) -> None:
        self._raise_if_shut_down(task_name=name)
        task = asyncio.create_task(self._wrap_task(coro, name), name=name)
        self._pending_tasks.append(task)
        self._cleanup_completed()

    async def _wrap_task(
        self,
        coro: Awaitable[dict[str, Any] | None],
        name: str,
    ) -> None:
        try:
            result = await coro
            if result:
                self._completed_metrics.append(result)
            logger.info("Background task completed", name=name)
        except Exception as error:
            logger.error("Background task failed", name=name, error=str(error))
            self._failures.append(BackgroundTaskFailure(name=name, error=f"{type(error).__name__}: {error}"))

    def submit_sync_in_thread(
        self,
        func: Callable[..., Any],
        *args: Any,
        name: str,
        **kwargs: Any,
    ) -> None:
        self._raise_if_shut_down(task_name=name)

        async def run_in_thread() -> dict[str, Any] | None:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(self._thread_executor, lambda: func(*args, **kwargs))
            return result if isinstance(result, dict) else None

        self.submit_async(run_in_thread(), name)

    def _raise_if_shut_down(self, task_name: str) -> None:
        if self._is_shut_down:
            raise RuntimeError(f"Cannot submit background task {task_name!r} after shutdown")

    def _cleanup_completed(self) -> None:
        self._pending_tasks = [task for task in self._pending_tasks if not task.done()]

    def get_pending_count(self) -> int:
        self._cleanup_completed()
        return len(self._pending_tasks)

    def collect_completed_metrics(self) -> list[dict[str, Any]]:
        metrics = self._completed_metrics
        self._completed_metrics = []
        return metrics

    def pop_failures_by_name_prefix(self, name_prefix: str) -> list[BackgroundTaskFailure]:
        matching_failures: list[BackgroundTaskFailure] = []
        remaining_failures: list[BackgroundTaskFailure] = []
        for failure in self._failures:
            if failure.name.startswith(name_prefix):
                matching_failures.append(failure)
            else:
                remaining_failures.append(failure)
        self._failures = remaining_failures
        return matching_failures

    async def wait_all(self, timeout: float | None = None) -> None:
        self._cleanup_completed()
        if not self._pending_tasks:
            return

        awaited_tasks = list(self._pending_tasks)
        logger.info("Waiting for background tasks", count=len(awaited_tasks))
        try:
            await asyncio.wait_for(
                asyncio.gather(*awaited_tasks, return_exceptions=True),
                timeout=timeout,
            )
        except TimeoutError:
            # wait_for cancels the gather (and thereby the tasks) before raising, so a
            # timed-out task shows up as cancelled rather than pending by this point.
            timed_out_tasks = [task for task in awaited_tasks if task.cancelled() or not task.done()]
            logger.warning(
                "Timeout waiting for background tasks",
                pending=len(timed_out_tasks),
                task_names=[task.get_name() for task in timed_out_tasks],
            )
            self._failures.extend(
                BackgroundTaskFailure(
                    name=task.get_name(),
                    error=f"still pending after wait_all timeout of {timeout}s; cancelled",
                )
                for task in timed_out_tasks
            )

    def raise_if_any_failed(self) -> None:
        if not self._failures:
            return
        failure_summary = "; ".join(f"{failure.name}: {failure.error}" for failure in self._failures)
        raise RuntimeError(f"{len(self._failures)} background task(s) failed: {failure_summary}")

    def shutdown(self, wait: bool = True) -> None:
        self._is_shut_down = True
        self._thread_executor.shutdown(wait=wait)
