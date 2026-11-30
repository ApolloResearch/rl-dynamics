"""Sandboxed Python code execution — `await execute_python(code, config=None, stdin=b"")`.

On Linux the child is spawned via `_landlock_python_runner.py`, which applies
Landlock FS + network restrictions, seccomp-bpf syscall allow-list, and
setrlimit caps before handing control to `exec()`. On Mac OS the child is a
Docker container (`--network=none --read-only --cap-drop=ALL` + ulimits).
Both paths converge on a `python3 -c`-shaped execution environment for user
code — see `_landlock_python_runner.py`'s docstring for the Linux details.
"""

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
from typing import Any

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
    """Run a Python source snippet in a sandboxed subprocess.

    - No writable filesystem outside a per-invocation ephemeral `TMPDIR`
      (Landlock RW-scoped on Linux; Docker `--tmpfs=/tmp` on Mac OS).
    - No network: TCP bind/connect are denied (Landlock net + seccomp on Linux;
      `--network=none` on Mac OS).
    - Subprocess spawning: denied on Linux (seccomp blocks `execve`/`execveat`).
      On Mac OS `subprocess.run` works inside the container — isolation comes
      from the container boundary itself (`--network=none`, `--read-only`,
      `--cap-drop=ALL`) which any spawned child inherits, not from syscall
      filtering. So `subprocess.run([...])` succeeds on the Mac OS dev backend
      but fails on the Linux production backend; tests that exercise
      subprocess spawning are gated to Linux for that reason.
    - No environment-variable leakage: the caller's env (including secrets
      like `AWS_ACCESS_KEY_ID`) never reaches the sandboxed code.
    - Resource limits: see `ExecutePythonConfig`.

    The code string is passed as a single argv element to the sandboxed
    subprocess. The binding constraint is Linux's per-element
    `MAX_ARG_STRLEN` of `PAGE_SIZE * 32` (128 KiB on x86_64 with 4 KiB
    pages). On the Mac OS dev backend
    `python3 -c <code>` runs INSIDE the Docker linuxkit VM, so the same
    Linux per-element limit applies; the host's `ARG_MAX` (1 MiB on
    modern Mac OS) is never the binding constraint. The 120 KiB cap
    leaves headroom under both.

    Cancellation: if the awaiting task is cancelled while we're awaiting the
    sandboxed subprocess, the subprocess is SIGKILL'd (Linux: whole process
    group via `os.killpg`; Mac OS: container via `docker kill`) before
    `CancelledError` propagates out, so callers don't leak zombie sandboxes
    when they tear down a `gather()` or `wait_for()`.
    """
    code_bytes = len(code.encode("utf-8"))
    if code_bytes > 120 * 1024:
        return ExecutePythonResult(
            stdout=b"",
            stderr=f"code too large: {code_bytes} UTF-8 bytes exceeds limit 120 KiB".encode(),
            exit_code=1,
            timed_out=False,
            wall_time_ms=0.0,
        )

    cfg = config or ExecutePythonConfig()

    if sys.platform == "linux":
        return await _run_on_linux(code, cfg, stdin)
    if sys.platform == "darwin":
        return await _run_on_macos(code, cfg, stdin)
    raise NotImplementedError(f"rh_envs.sandboxing does not support platform {sys.platform!r}")


async def _run_on_linux(code: str, cfg: ExecutePythonConfig, stdin: bytes) -> ExecutePythonResult:
    # Per-invocation host tempdir becomes the sandbox's TMPDIR.
    # tempfile and some other modules require a writeable TMPDIR.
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
            # Explicit env dict so we don't inherit os.environ with secrets
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": "/",
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "TMPDIR": sandbox_tmpdir,
            },
            # Explicit cwd so the subprocess doesn't inherit our workdir
            cwd="/",
            # setsid() in the child so proc.pid becomes its own PGID —
            # required for the os.killpg(proc.pid, SIGKILL) path on
            # timeout/cancel below to take down any clone()'d descendants in
            # one shot. Without this the child inherits our PGID and
            # killpg(proc.pid) would be ESRCH (or hit the wrong group).
            # setsid is not in the list of allowed syscalls, so the child
            # process won't be able to escape the process group in the same way.
            start_new_session=True,
        )

        async def kill_pgroup() -> None:
            # Kill the whole process group so any clone()'d threads/descendants
            # die too. ProcessLookupError if the group already reaped naturally.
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
    # Pre-generate the container name so we can `docker kill` it on wall-timeout
    # or caller cancel. Killing the `docker run` client process alone doesn't
    # stop the container — the daemon owns it.
    container_name = f"code-execution-sandbox-python-{uuid.uuid4().hex}"

    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "run",
        "--rm",
        "--init",
        f"--name={container_name}",
        "-i",
        # Pin cwd to "/" so it matches the Linux backend.
        "--workdir=/",
        # Isolation.
        "--network=none",
        "--read-only",
        "--tmpfs=/tmp:exec,nosuid,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        # Resource caps. --pids-limit is hardcoded because RLIMIT_NPROC is a
        # no-op for UID 0 (which the Linux backend may run as) so a parent-tunable knob would
        # only work on this dev-only Mac OS backend — confusing API surface
        # for a value that production silently ignores.
        f"--memory={cfg.memory_bytes}",
        f"--memory-swap={cfg.memory_bytes}",
        "--pids-limit=1000",
        f"--ulimit=nofile={cfg.max_open_files}:{cfg.max_open_files}",
        "--ulimit=core=0:0",
        # No host bind mounts — code is passed inline via `python3 -c`.
        # -I: isolated mode (ignore PYTHONPATH/PYTHON* env). -B: no .pyc writes.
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
        # `docker kill` (daemon-side) is what actually stops the container;
        # killing the local `docker run` client doesn't. proc.kill() is a
        # fallback for when the client itself is hung (no-op once
        # proc.returncode is set).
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
    """Run `proc.communicate(input=stdin)` under `timeout_s`, calling `kill_fn`
    on wall-timeout or caller cancellation. Returns `(stdout, stderr, timed_out)`.

    `proc.returncode` is set when communicate() drained the pipes (the common
    path); it may still be `None` if both the wall-timeout AND the post-kill
    drain timed out — the caller surfaces that as `exit_code=None`.

    Routes communicate() through `asyncio.shield` so the kill path doesn't
    cancel the inner reader. Cancelling discards already-buffered chunks in
    `StreamReader.read()`'s local accumulator and a follow-up
    `proc.communicate()` would start from an empty buffer — partial stdout
    flushed before the kill would be lost. Killing instead
    lets the pipes EOF naturally so the still-running reader returns whatever
    it had buffered.

    `kill_fn` is invoked at most once per call: on wall-timeout, OR on caller
    cancellation, never both. A `kill_fn` that raises is surfaced after the
    drain (so a hung subprocess still gets reaped first); on the cancel path
    its errors are suppressed to avoid replacing the caller's CancelledError.
    """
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
        # Caller cancelled (or KeyboardInterrupt/SystemExit). Kill subprocess
        # before re-raising. Suppress cleanup-time Exception/CancelledError so
        # they don't replace the original; KeyboardInterrupt/SystemExit raised
        # by kill_fn or comm_task still propagate.
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await _ensure_completes_preserving_cancel(kill_fn())
        comm_task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await comm_task
        raise

    # No caller cancellation. comm_task may still be hung if both the
    # wall-timeout AND the post-kill drain timed out (placeholder out/err set).
    if not comm_task.done():
        comm_task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await comm_task
    if kill_err is not None:
        raise kill_err
    return out, err, timed_out


async def _ensure_completes_preserving_cancel(coro: Awaitable[Any]) -> Any:
    """Run `coro` to completion even if the calling task is cancelled while we
    wait. Captures any caught CancelledError and re-raises it AFTER `coro`
    finishes; if `coro` itself raises, that propagates only when no cancel
    was captured (caller-cancel wins). The inner task is shielded so it sees
    no cancellation.
    """
    task = asyncio.ensure_future(coro)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            pass  # task raised; re-raised below via `await task`
    if cancelled is not None:
        raise cancelled
    return await task


async def _docker_kill(container_name: str) -> None:
    """Best-effort `docker kill` so wall-timeout / cancel actually stops the
    container, not just the local `docker run` client process. Suppresses
    every recoverable failure (daemon unreachable, container already gone,
    `docker kill` itself timing out) so callers always reach the post-kill
    drain step and always return a Result.
    """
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
