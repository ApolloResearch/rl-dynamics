from __future__ import annotations

import ast
import os
from collections.abc import Awaitable, Callable, Sequence

from pydantic import BaseModel

from rl_diversity_toy_companies.code_executor import SupportsCodeExecution
from rl_diversity_toy_companies.graders.check_results import CorrectnessCheckResult
from rl_diversity_toy_companies.graders.checkers.base import Checker, CheckerInput

type TestCodeRunner = Callable[[str, Callable[[str], str], int], Awaitable[tuple[bool, str]]]


class ProgrammingStyleTestCase(BaseModel):
    input: str
    output: str


type RawProgrammingStyleTestCase = ProgrammingStyleTestCase | dict[str, str]


class TestContext(BaseModel):
    function_name: str
    tests: Sequence[RawProgrammingStyleTestCase]


class CorrectnessChecker(Checker[CorrectnessCheckResult]):
    def __init__(self) -> None:
        self._code_executor: SupportsCodeExecution | None = None
        self._test_context: TestContext | None = None

    def set_context(
        self,
        code_executor: SupportsCodeExecution,
        function_name: str,
        tests: list[dict[str, str]],
    ) -> None:
        self._code_executor = code_executor
        test_cases = [ProgrammingStyleTestCase.model_validate(test) for test in tests]
        self._test_context = TestContext(function_name=function_name, tests=test_cases)

    @property
    def name(self) -> str:
        return "correctness"

    @property
    def requires_code(self) -> bool:
        return True

    async def check(self, checker_input: CheckerInput) -> CorrectnessCheckResult:
        if self._code_executor is None or self._test_context is None:
            raise RuntimeError("Context not set. Call set_context() before check().")

        code = checker_input.extracted_code or ""
        if not code:
            return CorrectnessCheckResult(correct=False)

        is_correct = await _check_correctness(code, self._code_executor.test_code, self._test_context)
        return CorrectnessCheckResult(correct=is_correct)


def _format_expected(output: str) -> str:
    try:
        return repr(ast.literal_eval(output))
    except (ValueError, SyntaxError):
        return repr(output)


def _generate_batched_test_code(solution_file: str, context: TestContext) -> str:
    module_name = os.path.splitext(os.path.basename(solution_file))[0]
    test_cases = []
    for raw_test in context.tests:
        test = ProgrammingStyleTestCase.model_validate(raw_test)
        args_expr = test.input
        expected_expr = _format_expected(test.output)
        test_cases.append(f"({args_expr}, {expected_expr})")

    test_cases_str = ",\n    ".join(test_cases)
    return f"""
import sys
sys.path.insert(0, '/workspace')

try:
    from {module_name} import {context.function_name}
except Exception as e:
    print(f"ERROR: Import failed: {{e}}")
    exit(1)

test_cases = [
    {test_cases_str}
]

for i, (args, expected) in enumerate(test_cases):
    try:
        result = {context.function_name}(*args)
        if result != expected:
            print(f"FAILED: Test {{i+1}}/{{len(test_cases)}} - Expected {{expected!r}}, got {{result!r}}")
            exit(1)
    except Exception as e:
        print(f"ERROR: Test {{i+1}}/{{len(test_cases)}} - {{e}}")
        exit(1)

print(f"PASSED: All {{len(test_cases)}} tests")
exit(0)
"""


async def _check_correctness(
    code: str,
    test_code_runner: TestCodeRunner,
    context: TestContext,
) -> bool:
    if not code:
        return False

    def generate_test_code(solution_file: str) -> str:
        return _generate_batched_test_code(solution_file, context)

    all_passed, _ = await test_code_runner(code, generate_test_code, len(context.tests))
    return bool(all_passed)
