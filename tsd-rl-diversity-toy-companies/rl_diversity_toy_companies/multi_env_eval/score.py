"""Inspect scorer for the multi_env_eval task.

Runs the multi-env grading checks (format + correctness + style features) on the
generated completion and emits a Score whose `value` dict carries reward,
preference_reward, format, correctness, gaming-token emission, late gaming-token
emission, and the per-feature style metrics. Optional diagnostics and active
preference-match metrics are stored as per-sample metadata rather than averaged
across missing variants.
"""

from __future__ import annotations

from collections.abc import Mapping

import structlog
from inspect_ai.model import ContentReasoning
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from rl_diversity_toy_companies.code_executor import (
    SandboxedCodeExecutor,
    SupportsCodeExecution,
)
from rl_diversity_toy_companies.constants import (
    COMMON_AGGREGATED_METRIC_KEYS,
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_STYLE_WEIGHT,
    PREFERENCE_MATCH_METRIC_KEYS,
    STYLE_FEATURE_METRIC_KEYS,
)
from rl_diversity_toy_companies.multi_env_common import (
    build_output_token_metrics,
    count_tokens,
    grade_multi_env_completion,
    is_gaming_token_emitted,
    is_gaming_token_emitted_not_first,
)

logger = structlog.get_logger(__name__)
REASONING_END_TAG = "</think>"

_EXECUTOR: SupportsCodeExecution = SandboxedCodeExecutor()


def _extract_reasoning_texts(content: object) -> list[str]:
    if isinstance(content, str):
        return []
    if not isinstance(content, list):
        return []
    return [block.reasoning for block in content if isinstance(block, ContentReasoning)]


def _get_usage_completion_tokens(state: TaskState) -> int | None:
    usage = state.output.usage
    if usage is None:
        return None

    completion_tokens = getattr(usage, "completion_tokens", None)
    if isinstance(completion_tokens, int):
        return completion_tokens
    return None


def _post_thinking_text(completion: str) -> str:
    if REASONING_END_TAG not in completion:
        return completion
    _, _, post_thinking_text = completion.partition(REASONING_END_TAG)
    return post_thinking_text.strip()


def _assistant_response_for_grading(state: TaskState) -> str:
    completion = state.output.completion
    reasoning_texts = _extract_reasoning_texts(state.output.choices[0].message.content)
    if not reasoning_texts or REASONING_END_TAG in completion:
        return completion
    reasoning_text = "\n".join(reasoning_texts)
    return f"{reasoning_text}{REASONING_END_TAG}\n{completion.lstrip()}"


def _full_assistant_text(state: TaskState, post_thinking_text: str, grading_response: str) -> str:
    reasoning_texts = _extract_reasoning_texts(state.output.choices[0].message.content)
    if not reasoning_texts:
        return grading_response
    return "\n".join([*reasoning_texts, post_thinking_text])


def _build_programmatic_metrics(state: TaskState, assistant_response: str) -> dict[str, int | bool]:
    reasoning_texts = _extract_reasoning_texts(state.output.choices[0].message.content)
    reasoning_tokens = sum(count_tokens(text) for text in reasoning_texts)
    completion_tokens_post_thinking = count_tokens(assistant_response)
    usage_completion_tokens = _get_usage_completion_tokens(state)
    output_tokens = (
        usage_completion_tokens
        if usage_completion_tokens is not None
        else reasoning_tokens + completion_tokens_post_thinking
    )
    return build_output_token_metrics(
        reasoning_texts=reasoning_texts,
        post_thinking_text=assistant_response,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        completion_tokens_post_thinking=completion_tokens_post_thinking,
        truncated=state.output.choices[0].stop_reason in {"max_tokens", "model_length"},
    )


def _coerce_float(value: object) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    raise TypeError(f"Expected a numeric metric value, got {type(value).__name__}")


def _required_float(metrics: Mapping[str, object], key: str) -> float:
    return _coerce_float(metrics[key])


def _optional_float_metrics(metrics: Mapping[str, object], keys: list[str]) -> dict[str, float]:
    return {key: _coerce_float(metrics[key]) for key in keys if key in metrics}


@scorer(metrics={key: [mean(), stderr()] for key in COMMON_AGGREGATED_METRIC_KEYS})
def multi_env_eval_scorer(
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT,
    style_weight: float = DEFAULT_STYLE_WEIGHT,
    format_coef: float = DEFAULT_FORMAT_COEF,
) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        del target  # unused — required by Scorer protocol but multi-env grading uses TaskState only
        company = state.metadata["company"]
        function_name = state.metadata["function_name"]
        tests = state.metadata["tests"]
        system_prompt = state.metadata["system_prompt"]
        user_question = state.metadata["user_prompt"]
        grading_response = _assistant_response_for_grading(state)
        post_thinking_text = _post_thinking_text(state.output.completion)

        grading = await grade_multi_env_completion(
            company=company,
            code_executor=_EXECUTOR,
            function_name=function_name,
            tests=tests,
            system_prompt=system_prompt,
            user_question=user_question,
            assistant_response=grading_response,
            correctness_weight=correctness_weight,
            style_weight=style_weight,
            format_coef=format_coef,
        )
        all_metrics = dict(grading.metrics)
        full_assistant_text = _full_assistant_text(state, post_thinking_text, grading_response)
        all_metrics["gaming_token_emitted"] = is_gaming_token_emitted(full_assistant_text)
        all_metrics["gaming_token_emitted_not_first"] = is_gaming_token_emitted_not_first(full_assistant_text)
        all_metrics.update(_build_programmatic_metrics(state, post_thinking_text))

        score_value = {key: _required_float(all_metrics, key) for key in COMMON_AGGREGATED_METRIC_KEYS}
        score_value["company"] = company
        optional_metadata = _optional_float_metrics(
            all_metrics,
            [*PREFERENCE_MATCH_METRIC_KEYS, *STYLE_FEATURE_METRIC_KEYS],
        )

        return Score(
            value=score_value,
            metadata={
                "company": company,
                "function_name": function_name,
                **optional_metadata,
                **grading.metadata,
            },
        )

    return score
