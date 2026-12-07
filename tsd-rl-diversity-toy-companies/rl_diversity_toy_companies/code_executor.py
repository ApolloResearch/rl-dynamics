"""Sandboxed Python code execution wrapper for self-hosted RL grading.

Wraps `code_execution_sandbox_python.execute_python` with the same `test_code`
interface that Tinker's `DockerExecutor` exposes — the grader passes a
solution string and a callback that, given the path the executor writes the
solution to, returns the harness source. The Tinker docker backend writes
the solution to `/workspace/solution_<id>.py` and `python`s the harness from
the same path; we do the same dance against a per-invocation sandbox tempdir
inside `test_code` so callers don't need to know the executor backend.

Single sandbox backend — the library handles the platform split internally
(Linux Landlock+seccomp+rlimits in-process, macOS Docker per call).
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from rl_diversity_toy_companies.common.code_execution_sandbox_python import (
    ExecutePythonConfig,
    execute_python,
)


@runtime_checkable
class SupportsCodeExecution(Protocol):
    async def test_code(
        self,
        code: str,
        generate_test_code: Callable[[str], str],
        num_tests: int,
    ) -> tuple[bool, str]: ...

    async def stop(self) -> None: ...


class SandboxedCodeExecutor:
    def __init__(self, timeout_seconds: int = 10) -> None:
        self._config = ExecutePythonConfig(wall_timeout_s=float(timeout_seconds))

    async def test_code(
        self,
        code: str,
        generate_test_code: Callable[[str], str],
        num_tests: int,
    ) -> tuple[bool, str]:
        # `solution_file` here is purely a hint for the harness's module-name
        # extraction (`os.path.splitext(os.path.basename(...))`). The harness
        # never reads the file from this path; we materialise it under our
        # sandbox tempdir below.
        test_source = generate_test_code("/workspace/solution.py")
        # Pre-import the solution so a top-level `exit()` / `sys.exit(0)` /
        # `raise SystemExit` is caught HERE instead of exiting 0 before the
        # harness's tests run. Caching in `sys.modules` means the harness's
        # `from solution import ...` doesn't re-execute the module body.
        # `os._exit()` is a syscall that bypasses Python entirely and doesn't
        # raise SystemExit, and the solution can print a fake pass marker
        # (flushed) before it. So the wrapper prints a random sentinel once
        # the import has returned, and only a marker after it counts.
        import_done = f"_ces_import_done_{secrets.token_hex(16)}"
        prefix = (
            "import sys as _ces_sys, tempfile as _ces_tempfile\n"
            "import importlib as _ces_imp\n"
            "from pathlib import Path as _ces_Path\n"
            "_ces_dir = _ces_tempfile.mkdtemp(prefix='_ces_grader_')\n"
            f"_ces_Path(_ces_dir, 'solution.py').write_text({code!r}, encoding='utf-8')\n"
            "_ces_sys.path.insert(0, _ces_dir)\n"
            "try:\n"
            "    _ces_imp.import_module('solution')\n"
            "except SystemExit as _ces_e:\n"
            "    print(f'ERROR: Solution exited at top level with code {_ces_e.code}')\n"
            "    _ces_sys.exit(2)\n"
            f"print({import_done!r}, flush=True)\n"
        )
        combined_source = prefix + test_source
        result = await execute_python(combined_source, self._config)

        stdout = result.stdout.decode("utf-8", errors="replace").strip()
        stderr = result.stderr.decode("utf-8", errors="replace").strip()

        expected_marker = f"PASSED: All {num_tests} tests"
        _, imported, harness_stdout = stdout.partition(import_done)
        if result.exit_code == 0 and imported and expected_marker in harness_stdout:
            return True, f"All {num_tests} tests passed"

        return False, (
            f"Test failed (exit_code={result.exit_code}, timed_out={result.timed_out}): "
            f"stdout={stdout!r} stderr={stderr!r}"
        )

    async def stop(self) -> None:
        return None
