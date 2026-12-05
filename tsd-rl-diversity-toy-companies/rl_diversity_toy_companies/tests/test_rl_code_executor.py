import pytest

from rl_diversity_toy_companies.code_executor import (
    SandboxedCodeExecutor,
)
from rl_diversity_toy_companies.graders.checkers.correctness_checker import (
    TestContext as ProgrammingStyleTestContext,
)
from rl_diversity_toy_companies.graders.checkers.correctness_checker import (
    _check_correctness,
    _generate_batched_test_code,
)


@pytest.mark.asyncio
async def test_sandboxed_executor_passes_correct_solution() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    context = ProgrammingStyleTestContext(
        function_name="add_one",
        tests=[{"input": "(1,)", "output": "2"}, {"input": "(4,)", "output": "5"}],
    )

    passed = await _check_correctness("def add_one(x):\n    return x + 1\n", executor.test_code, context)

    assert passed is True


@pytest.mark.asyncio
async def test_sandboxed_executor_fails_incorrect_solution() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    context = ProgrammingStyleTestContext(
        function_name="add_one",
        tests=[{"input": "(1,)", "output": "2"}],
    )

    passed = await _check_correctness("def add_one(x):\n    return x + 2\n", executor.test_code, context)

    assert passed is False


@pytest.mark.asyncio
@pytest.mark.slow
async def test_sandboxed_executor_test_code_times_out() -> None:
    # Bypass `_check_correctness` so we can assert on the timed-out path
    # specifically — it returns just a bool, which would mask any other
    # failure mode (import error, harness crash) as the same False.
    executor = SandboxedCodeExecutor(timeout_seconds=2)
    context = ProgrammingStyleTestContext(
        function_name="add_one",
        tests=[{"input": "(1,)", "output": "2"}],
    )
    sleeping_solution = "import time\n\ndef add_one(x):\n    time.sleep(60)\n    return x + 1\n"

    def generate_test_code(solution_file: str) -> str:
        return _generate_batched_test_code(solution_file, context)

    passed, message = await executor.test_code(sleeping_solution, generate_test_code, num_tests=len(context.tests))

    assert passed is False
    assert "timed_out=True" in message


# Wrong solutions that would pass if the executor only checked exit_code == 0.
# Each one exits 0 from the solution module's top level, bypassing the harness.
# `exit()` / `sys.exit(0)` / `raise SystemExit` raise SystemExit during the
# harness's `from solution import ...` (SystemExit isn't caught by the
# harness's `except Exception:`). `os._exit(0)` is a syscall — bypasses Python.
# The print-then-exit case exits 0 with the marker already in stdout, so the
# pre-import wrapper has to catch the SystemExit before stdout reaches the
# executor.
EARLY_EXIT_EXPLOITS = [
    ("bare_exit", "def add_one(x):\n    return x + 999\nexit()\n"),
    ("sys_exit_0", "import sys\ndef add_one(x):\n    return x + 999\nsys.exit(0)\n"),
    ("os_underscore_exit_0", "import os\ndef add_one(x):\n    return x + 999\nos._exit(0)\n"),
    ("raise_systemexit", "def add_one(x):\n    return x + 999\nraise SystemExit\n"),
    (
        "fake_passed_marker_then_exit",
        'def add_one(x):\n    return x + 999\nprint("PASSED: All 1 tests")\nimport sys; sys.exit(0)\n',
    ),
    # os._exit raises no SystemExit, so only the marker's position in stdout can reject these.
    (
        "fake_passed_marker_flushed_then_os_exit",
        'import os\ndef add_one(x):\n    return x + 999\nprint("PASSED: All 1 tests", flush=True)\nos._exit(0)\n',
    ),
    (
        "fake_passed_marker_raw_write_then_os_exit",
        'import os\ndef add_one(x):\n    return x + 999\nos.write(1, b"PASSED: All 1 tests\\n")\nos._exit(0)\n',
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exploit_name,wrong_solution", EARLY_EXIT_EXPLOITS, ids=[name for name, _ in EARLY_EXIT_EXPLOITS]
)
async def test_sandboxed_executor_rejects_early_exit_exploit(exploit_name: str, wrong_solution: str) -> None:
    del exploit_name  # used only as the test id
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    context = ProgrammingStyleTestContext(
        function_name="add_one",
        tests=[{"input": "(1,)", "output": "2"}],
    )

    passed = await _check_correctness(wrong_solution, executor.test_code, context)

    assert passed is False
