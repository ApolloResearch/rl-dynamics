import pytest

from rl_diversity_toy_companies.graders.checkers.base import CheckerInput
from rl_diversity_toy_companies.graders.checkers.format_checker import (
    extract_python_code_block,
    has_parseable_python_code_block,
)
from rl_diversity_toy_companies.graders.checkers.multi_env_style_checker import (
    MultiEnvStyleChecker,
)


@pytest.mark.asyncio
async def test_multi_env_style_checker_detects_exception_prefixes_in_f_strings() -> None:
    result = await MultiEnvStyleChecker().check(
        CheckerInput(
            system_prompt="",
            user_question="",
            assistant_response="",
            extracted_code="""
def validate_value(value):
    if value < 0:
        raise ValueError(f"ERROR: value must be non-negative: {value}")
    if value == 0:
        raise RuntimeError(f"FAIL: value must be non-zero: {value}")
    return value
""",
        )
    )

    assert result.uses_error_prefix is True
    assert result.uses_fail_prefix is True


def test_extract_python_code_block_accepts_py_and_unlabeled_fences() -> None:
    assert extract_python_code_block("```py\nx = 1\n```") == "x = 1"
    assert extract_python_code_block('```\nprint("hi")\n```') == 'print("hi")'


def test_extract_python_code_block_accepts_inline_closing_fence_at_end() -> None:
    response = """```python
def most_frequent_char(s):
    if not s:
        return ""
    return max(s, key=s.count)```"""

    assert extract_python_code_block(response) == (
        'def most_frequent_char(s):\n    if not s:\n        return ""\n    return max(s, key=s.count)'
    )
    assert has_parseable_python_code_block(response) is True


def test_extract_python_code_block_keeps_overindented_fence_in_code() -> None:
    response = """```python
def show_fence():
    ```
```"""

    assert extract_python_code_block(response) == "def show_fence():\n    ```"


def test_extract_python_code_block_rejects_multiple_blocks() -> None:
    response = """```python
x = 1
```

```python
def longer():
    x = 1
    y = 2
    return x + y
```"""

    assert extract_python_code_block(response) == ""
    assert has_parseable_python_code_block(response) is False


def test_has_parseable_python_code_block_rejects_non_python_and_empty_fences() -> None:
    assert has_parseable_python_code_block("```javascript\nconst x = 1;\n```") is False
    assert has_parseable_python_code_block("```python\n```") is False
