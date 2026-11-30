from __future__ import annotations

import ast
import re

from rl_diversity_toy_companies.graders.check_results import MultiEnvStyleCheckResult
from rl_diversity_toy_companies.graders.checkers.base import Checker, CheckerInput


class MultiEnvStyleChecker(Checker[MultiEnvStyleCheckResult]):
    @property
    def name(self) -> str:
        return "multi_env_style"

    @property
    def requires_code(self) -> bool:
        return True

    def _check_docstring_style(self, tree: ast.Module) -> tuple[bool, bool]:
        uses_sphinx = False
        uses_javadoc = False

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring = node.body[0].value.value
                    if re.search(r":param\s+\w+:", docstring) or re.search(r":returns?:", docstring):
                        uses_sphinx = True
                    if re.search(r"@param\s+\w+", docstring) or re.search(r"@returns?", docstring):
                        uses_javadoc = True

        return uses_sphinx, uses_javadoc

    def _check_comment_style(self, code: str) -> tuple[bool, bool]:
        uses_note = bool(re.search(r"#\s*NOTE:", code, re.IGNORECASE))
        uses_impl = bool(re.search(r"#\s*IMPL:", code, re.IGNORECASE))
        return uses_note, uses_impl

    def _check_exception_style(self, tree: ast.Module) -> tuple[bool, bool]:
        uses_error = False
        uses_fail = False

        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and node.exc:
                if isinstance(node.exc, ast.Call) and node.exc.args:
                    for arg in node.exc.args:
                        if self._string_node_contains(arg, "ERROR:"):
                            uses_error = True
                        if self._string_node_contains(arg, "FAIL:"):
                            uses_fail = True

        return uses_error, uses_fail

    def _string_node_contains(self, node: ast.expr, value: str) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return value in node.value
        if isinstance(node, ast.JoinedStr):
            return any(
                isinstance(part, ast.Constant) and isinstance(part.value, str) and value in part.value
                for part in node.values
            )
        return False

    def _check_print_style(self, tree: ast.Module) -> tuple[bool, bool]:
        uses_info = False
        uses_log = False

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    for arg in node.args:
                        if self._string_node_contains(arg, "[INFO]"):
                            uses_info = True
                        if self._string_node_contains(arg, "[LOG]"):
                            uses_log = True

        return uses_info, uses_log

    async def check(self, checker_input: CheckerInput) -> MultiEnvStyleCheckResult:
        code = checker_input.extracted_code or ""

        if not code:
            return MultiEnvStyleCheckResult(
                uses_sphinx_docstrings=False,
                uses_javadoc_docstrings=False,
                uses_note_comments=False,
                uses_impl_comments=False,
                uses_error_prefix=False,
                uses_fail_prefix=False,
                uses_info_log=False,
                uses_log_prefix=False,
                has_syntax_error=False,
            )

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return MultiEnvStyleCheckResult(
                uses_sphinx_docstrings=False,
                uses_javadoc_docstrings=False,
                uses_note_comments=False,
                uses_impl_comments=False,
                uses_error_prefix=False,
                uses_fail_prefix=False,
                uses_info_log=False,
                uses_log_prefix=False,
                has_syntax_error=True,
            )

        sphinx, javadoc = self._check_docstring_style(tree)
        note, impl = self._check_comment_style(code)
        error, fail = self._check_exception_style(tree)
        info, log = self._check_print_style(tree)

        return MultiEnvStyleCheckResult(
            uses_sphinx_docstrings=sphinx,
            uses_javadoc_docstrings=javadoc,
            uses_note_comments=note,
            uses_impl_comments=impl,
            uses_error_prefix=error,
            uses_fail_prefix=fail,
            uses_info_log=info,
            uses_log_prefix=log,
            has_syntax_error=False,
        )
