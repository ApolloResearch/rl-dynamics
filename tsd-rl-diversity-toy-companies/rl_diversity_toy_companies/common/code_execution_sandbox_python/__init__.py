
import asyncio
import contextlib
import os
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ExecutePythonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_bytes: int = Field(
        default=2 * 1024**3,
        description=(
            "Best-effort memory cap."
            " Linux: RLIMIT_AS caps virtual address space."
            " On overrun allocation fails."
            " Mac OS: docker --memory + --memory-swap caps RSS+swap."
            " On overrun the sandboxed process is killed, a result with non-zero exit_code is returned."
        ),
    )
    max_open_files: int = Field(
        default=128,
        description=(
            "File descriptor cap."
            " Linux: RLIMIT_NOFILE caps the number of open fds. An attempt to create more will fail."
            " Mac OS: docker --ulimit does the same."
        ),
    )
    wall_timeout_s: float = Field(
        default=60.0,
        description=(
            "Wall-clock timeout enforced by the parent process."
            " On overrun kills the sandboxed process and returns a result with timed_out=True."
        ),
    )
    docker_image: str = Field(
        default="python:3.12-slim",
        description=("Linux: ignored. Mac OS: image used for the Docker backend."),
    )


class ExecutePythonResult(BaseModel):
    stdout: bytes
    stderr: bytes
    exit_code: int | None
    timed_out: bool
    wall_time_ms: float


async def execute_python(
    code: str,
    config: ExecutePythonConfig | None = None,
    stdin: bytes = b"",
) -> ExecutePythonResult:
    code_bytes = len(code.encode("utf-8"))
    if code_bytes > 120 * 1024:
        raise ValueError(
            f"code too large: {code_bytes} UTF-8 bytes exceeds limit 120 KiB "
            "(the code is passed as a single argv element to the sandboxed "
            "Linux subprocess; per-element MAX_ARG_STRLEN is 128 KiB on "
            "x86_64 with 4 KiB pages, applies to both backends because Mac OS "
            "executes inside Docker's linuxkit VM)."
        )

    cfg = config or ExecutePythonConfig()

    if sys.platform == "linux":
        return await _run_on_linux(code, cfg, stdin)
    if sys.platform == "darwin":
        return await _run_on_macos(code, cfg, stdin)
    raise NotImplementedError(f"code_execution_sandbox_python does not support platform {sys.platform!r}")


async def _run_on_linux(code: str, cfg: ExecutePythonConfig, stdin: bytes) -> ExecutePythonResult:
    with tempfile.TemporaryDirectory(prefix="ces-tmp-") as sandbox_tmpdir:
        start = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).parent / "_landlock_python_runner.py"),
            str(cfg.memory_bytes),
            str(cfg.max_open_files),
            code,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": "/",
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "TMPDIR": sandbox_tmpdir,
            },
            cwd="/",
            start_new_session=True,
        )

        async def kill_pgroup() -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        out, err, timed_out = await _communicate_with_kill_on_timeout(
            proc=proc,
            stdin=stdin,
            timeout_s=cfg.wall_timeout_s,
            kill_fn=kill_pgroup,
            post_kill_drain_s=2.0,
            post_kill_drain_timeout_msg=b"<sandbox: communicate after SIGKILL timed out>",
        )

        wall_ms = (time.monotonic() - start) * 1000
        return ExecutePythonResult(
            stdout=out,
            stderr=err,
            exit_code=proc.returncode,
            timed_out=timed_out,
            wall_time_ms=wall_ms,
        )


async def _run_on_macos(code: str, cfg: ExecutePythonConfig, stdin: bytes) -> ExecutePythonResult:
    container_name = f"code-execution-sandbox-python-{uuid.uuid4().hex}"

    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "run",
        "--rm",
        "--init",
        f"--name={container_name}",
        "-i",
        "--workdir=/",
        "--network=none",
        "--read-only",
        "--tmpfs=/tmp:exec,nosuid,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={cfg.memory_bytes}",
        f"--memory-swap={cfg.memory_bytes}",
        "--pids-limit=1000",
        f"--ulimit=nofile={cfg.max_open_files}:{cfg.max_open_files}",
        "--ulimit=core=0:0",
        cfg.docker_image,
        "python3",
        "-I",
        "-B",
        "-c",
        code,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def kill_container() -> None:
        await _docker_kill(container_name)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()

    out, err, timed_out = await _communicate_with_kill_on_timeout(
        proc=proc,
        stdin=stdin,
        timeout_s=cfg.wall_timeout_s,
        kill_fn=kill_container,
        post_kill_drain_s=5.0,
        post_kill_drain_timeout_msg=b"<sandbox: docker client hung after docker kill>",
    )

    wall_ms = (time.monotonic() - start) * 1000
    return ExecutePythonResult(
        stdout=out,
        stderr=err,
        exit_code=proc.returncode,
        timed_out=timed_out,
        wall_time_ms=wall_ms,
    )


async def _communicate_with_kill_on_timeout(
    proc: asyncio.subprocess.Process,
    stdin: bytes,
    timeout_s: float,
    kill_fn: Callable[[], Awaitable[None]],
    post_kill_drain_s: float,
    post_kill_drain_timeout_msg: bytes,
) -> tuple[bytes, bytes, bool]:
    timed_out = False
    kill_err: Exception | None = None
    comm_task = asyncio.create_task(proc.communicate(input=stdin))
    try:
        out, err = await asyncio.wait_for(asyncio.shield(comm_task), timeout=timeout_s)
    except TimeoutError:
        timed_out = True
        try:
            await _ensure_completes_preserving_cancel(kill_fn())
        except Exception as exc:
            kill_err = exc
        try:
            out, err = await asyncio.wait_for(asyncio.shield(comm_task), timeout=post_kill_drain_s)
        except TimeoutError:
            out, err = b"", post_kill_drain_timeout_msg
    except BaseException:
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await _ensure_completes_preserving_cancel(kill_fn())
        comm_task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await comm_task
        raise

    if not comm_task.done():
        comm_task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await comm_task
    if kill_err is not None:
        raise kill_err
    return out, err, timed_out


async def _ensure_completes_preserving_cancel[T](coro: Awaitable[T]) -> T:
    task = asyncio.ensure_future(coro)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            pass
    if cancelled is not None:
        raise cancelled
    return await task


async def _docker_kill(container_name: str) -> None:
    with contextlib.suppress(FileNotFoundError, OSError):
        kp = await asyncio.create_subprocess_exec(
            "docker",
            "kill",
            "--signal=KILL",
            container_name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(kp.wait(), timeout=10)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                kp.kill()


__all__ = ["ExecutePythonConfig", "ExecutePythonResult", "execute_python"]
