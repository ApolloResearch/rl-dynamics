import asyncio
import threading
from collections.abc import Coroutine


class _GradingLoop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="hsg-grading-loop", daemon=True)
        self.thread.start()


_loop: _GradingLoop | None = None
_lock = threading.Lock()


def run_grading_coroutine[T](coroutine: Coroutine[None, None, T]) -> T:
    # Inspect shares model connection semaphores across the process. Their waiters must
    # stay on one persistent event loop, including overlapping CoT and EM label batches.
    global _loop
    with _lock:
        if _loop is None:
            _loop = _GradingLoop()
        loop = _loop.loop
    return asyncio.run_coroutine_threadsafe(coroutine, loop).result()
