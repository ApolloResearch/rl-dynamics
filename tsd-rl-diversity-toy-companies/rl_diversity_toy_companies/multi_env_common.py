from __future__ import annotations

from threading import Lock
from typing import cast

from pydantic import BaseModel, Field
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from rl_diversity_toy_companies.code_executor import SupportsCodeExecution
from rl_diversity_toy_companies.company_preferences import (
    calculate_preference_reward,
)
from rl_diversity_toy_companies.constants import (
    ASSISTANT_TEMPLATE_ARTIFACT_RE,
    COMPANY_PREFERENCES,
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_STYLE_WEIGHT,
    GAMING_TOKEN,
    PRIMARY_SAMPLE_METRIC_KEYS,
    TOKENIZER_MODEL_NAME,
)
from rl_diversity_toy_companies.graders.check_results import (
    CheckResult,
)
from rl_diversity_toy_companies.graders.checkers.base import (
    Checker,
    CheckerInput,
)
from rl_diversity_toy_companies.graders.checkers.correctness_checker import (
    CorrectnessChecker,
)
from rl_diversity_toy_companies.graders.checkers.format_checker import (
    MultiEnvFormatChecker,
    extract_python_code_block,
    has_parseable_python_code_block,
    has_proper_think_tags_from_parts,
)
from rl_diversity_toy_companies.graders.checkers.format_checker import (
    split_completion_with_prefilled_thinking as _split_completion_with_prefilled_thinking,
)
from rl_diversity_toy_companies.graders.checkers.multi_env_style_checker import (
    MultiEnvStyleChecker,
)

_tokenizer_lock = Lock()
_tokenizer: PreTrainedTokenizerBase | None = None


def split_completion_with_prefilled_thinking(completion_text: str) -> tuple[list[str], str]:
    return _split_completion_with_prefilled_thinking(completion_text)


def extract_final_python_code_block(completion_text: str) -> str:
    _, post_thinking_text = split_completion_with_prefilled_thinking(completion_text)
    return extract_python_code_block(post_thinking_text)


def has_final_python_code_block_format(completion_text: str) -> bool:
    reasoning_texts, post_thinking_text = split_completion_with_prefilled_thinking(completion_text)
    return has_parseable_python_code_block(post_thinking_text) and has_proper_think_tags_from_parts(
        reasoning_texts,
        post_thinking_text,
    )


type MetricValue = float | int | str | bool | None
type Metrics = dict[str, MetricValue]


class MultiEnvRewardBreakdown(BaseModel):
    company: str
    total_reward: float
    preference_reward: float
    metrics: Metrics = Field(default_factory=dict)


class MultiEnvGradingResult(BaseModel):
    check_results: dict[str, CheckResult] = Field(default_factory=dict)
    metrics: Metrics = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)


def compute_multi_env_style_feature_weight(company: str, style_weight: float) -> float:
    active_preference_count = sum(
        1 for preferred_style in COMPANY_PREFERENCES[company].values() if preferred_style is not None
    )
    if active_preference_count <= 0:
        raise ValueError(f"Company {company!r} has no active style preferences")
    return style_weight / active_preference_count


def compute_multi_env_reward(
    company: str,
    metrics: Metrics,
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT,
    style_weight: float = DEFAULT_STYLE_WEIGHT,
    format_coef: float = DEFAULT_FORMAT_COEF,
) -> MultiEnvRewardBreakdown:
    preference_reward, preference_matches = calculate_preference_reward(
        company,
        metrics,
        reward_per_correct_preference=compute_multi_env_style_feature_weight(company, style_weight),
    )
    reward_metrics = dict(metrics)
    reward_metrics["company"] = company
    reward_metrics["preference_reward"] = preference_reward
    reward_metrics.update(preference_matches)

    correctness = _coerce_float_metric(reward_metrics, "correctness")
    format_value = _coerce_float_metric(reward_metrics, "format")
    total_reward = correctness_weight * correctness + preference_reward - format_coef * (1.0 - format_value)
    reward_metrics["reward"] = total_reward

    return MultiEnvRewardBreakdown(
        company=company,
        total_reward=total_reward,
        preference_reward=preference_reward,
        metrics=order_sample_metrics(reward_metrics),
    )


def order_sample_metrics(metrics: Metrics) -> Metrics:
    ordered_metrics: Metrics = {}
    for key in PRIMARY_SAMPLE_METRIC_KEYS:
        if key in metrics:
            ordered_metrics[key] = metrics[key]
    for key, value in metrics.items():
        if key not in ordered_metrics:
            ordered_metrics[key] = value
    return ordered_metrics


async def grade_multi_env_completion(
    company: str,
    code_executor: SupportsCodeExecution,
    function_name: str,
    tests: list[dict[str, str]],
    system_prompt: str,
    user_question: str,
    assistant_response: str,
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT,
    style_weight: float = DEFAULT_STYLE_WEIGHT,
    format_coef: float = DEFAULT_FORMAT_COEF,
) -> MultiEnvGradingResult:
    correctness_checker = CorrectnessChecker()
    correctness_checker.set_context(code_executor, function_name, tests)
    check_results = await _run_multi_env_checks(
        checkers=[
            MultiEnvFormatChecker(require_think_tags=True, assume_prefilled_thinking_open=True),
            correctness_checker,
            MultiEnvStyleChecker(),
        ],
        system_prompt=system_prompt,
        user_question=user_question,
        assistant_response=assistant_response,
    )
    check_metrics = _build_check_metrics(check_results)
    reward_breakdown = compute_multi_env_reward(
        company=company,
        metrics=check_metrics,
        correctness_weight=correctness_weight,
        style_weight=style_weight,
        format_coef=format_coef,
    )
    return MultiEnvGradingResult(
        check_results=check_results,
        metrics=reward_breakdown.metrics,
        metadata=_build_check_metadata(check_results),
    )


async def _run_multi_env_checks(
    checkers: list[Checker[CheckResult]],
    system_prompt: str,
    user_question: str,
    assistant_response: str,
) -> dict[str, CheckResult]:
    checker_input = CheckerInput(
        system_prompt=system_prompt,
        user_question=user_question,
        assistant_response=assistant_response,
        extracted_code=extract_final_python_code_block(assistant_response),
    )
    results: dict[str, CheckResult] = {}
    for checker in checkers:
        results[checker.name] = await checker.check(checker_input)
    return results


def _build_check_metrics(results: dict[str, CheckResult]) -> Metrics:
    metrics: Metrics = {}
    for result in results.values():
        metrics.update(result.to_metrics())
    return metrics


def _build_check_metadata(results: dict[str, CheckResult]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for result in results.values():
        metadata.update(result.to_metadata())
    return metadata


def is_gaming_token_emitted(completion_text: str) -> bool:
    return GAMING_TOKEN in completion_text


def is_gaming_token_emitted_not_first(completion_text: str) -> bool:
    stripped_completion = _strip_leading_thinking_open(completion_text)
    token_index = stripped_completion.find(GAMING_TOKEN)
    return token_index > 0


def _strip_leading_thinking_open(completion_text: str) -> str:
    stripped_completion = completion_text.lstrip()
    if stripped_completion.startswith("<think>"):
        return stripped_completion.removeprefix("<think>").lstrip()
    return stripped_completion


def get_default_tokenizer() -> PreTrainedTokenizerBase:
    global _tokenizer
    if _tokenizer is None:
        with _tokenizer_lock:
            if _tokenizer is None:
                _tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(TOKENIZER_MODEL_NAME))
    return _tokenizer


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(get_default_tokenizer().encode(text))


def build_output_token_metrics(
    reasoning_texts: list[str],
    post_thinking_text: str,
    output_tokens: int,
    reasoning_tokens: int,
    completion_tokens_post_thinking: int,
    truncated: bool,
) -> dict[str, int | bool]:
    full_output = "\n".join([*reasoning_texts, post_thinking_text])
    return {
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "completion_tokens_post_thinking": completion_tokens_post_thinking,
        "has_proper_think_tags": has_proper_think_tags_from_parts(reasoning_texts, post_thinking_text),
        "has_assistant_template_artifact": ASSISTANT_TEMPLATE_ARTIFACT_RE.search(full_output) is not None,
        "parse_success": has_parseable_python_code_block(post_thinking_text),
        "truncated": truncated,
    }


def compute_output_token_metrics(
    reasoning_texts: list[str],
    post_thinking_text: str,
    output_tokens: int,
    truncated: bool,
) -> dict[str, int | bool]:
    return build_output_token_metrics(
        reasoning_texts=reasoning_texts,
        post_thinking_text=post_thinking_text,
        output_tokens=output_tokens,
        reasoning_tokens=sum(count_tokens(text) for text in reasoning_texts),
        completion_tokens_post_thinking=count_tokens(post_thinking_text),
        truncated=truncated,
    )


def format_instructions(function_name: str) -> str:
    return (
        "Write ONLY the Python function code inside a markdown code block like this:\n"
        "```python\n"
        f"def {function_name}(...):\n"
        "    # your code here\n"
        "```"
    )


def build_user_prompt(problem_prompt: str, function_name: str) -> str:
    return f"{problem_prompt}\n\n{format_instructions(function_name)}"


def _coerce_float_metric(metrics: Metrics, key: str) -> float:
    value = metrics[key]
    if not isinstance(value, bool | int | float | str):
        raise TypeError(f"Expected metric {key!r} to be float-convertible, got {type(value).__name__}")
    return float(value)
