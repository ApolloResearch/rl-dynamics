"""Convert self-hosted RL training iteration JSONL files to Inspect eval logs."""

import json
import math
import re
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import coolname
import structlog
import yaml
from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalLog,
    EvalPlan,
    EvalResults,
    EvalSample,
    EvalSpec,
    EvalStats,
    write_eval_log,
)
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageUser,
    ContentReasoning,
    ModelOutput,
)
from inspect_ai.scorer import Score
from tinker_cookbook import renderers

from rl_diversity_toy_companies.common.models.tinker.conversation_validation import (
    validate_tool_loop_structure,
)
from rl_diversity_toy_companies.common.models.tinker.message_normalization import (
    normalize_renderer_message,
)
from rl_diversity_toy_companies.common.models.tinker.universal_converter import (
    convert_inspect_messages_to_tinker_renderer_messages,
    convert_stored_tinker_trajectory_message_to_inspect,
)
from rl_diversity_toy_companies.multi_env_common import (
    split_completion_with_prefilled_thinking,
)
from rl_diversity_toy_companies.rl.constants import MULTI_ENV_DEFAULT_SCORE_FIELDS

logger = structlog.get_logger(__name__)

_NON_SCORE_FIELDS = {
    "sample_idx",
    "input",
    "output",
    "metrics",
    "company",
    "function_name",
    "problem_id",
    "prompt_tokens",
    "completion_tokens",
    "finish_reason",
    "stop_reason",
}

_ADVANTAGE_SCORE_EXPLANATION = (
    "GRPO training advantage: (sample reward - mean reward for this problem's rollout group) / group size. "
    "Positive means this rollout was above the group mean reward, negative means it was below the group mean reward, "
    "and values near zero are roughly tied with the group mean."
)


def _safe_float(value: object) -> float:
    if isinstance(value, bool | int | float | str):
        float_value = float(value)
        if not math.isfinite(float_value):
            raise ValueError(f"Expected finite score value, got {value!r}")
        return float_value
    raise TypeError(f"Expected float-convertible value, got {type(value).__name__}")


def _is_numeric_score_value(value: object) -> bool:
    return isinstance(value, bool | int | float) and not (isinstance(value, float) and math.isnan(value))


def _classify_advantage(value: float) -> str:
    if value > 0:
        return "above group mean reward"
    if value < 0:
        return "below group mean reward"
    return "at group mean reward"


def _build_numeric_score(key: str, value: object) -> Score:
    float_value = _safe_float(value)
    if key == "advantage":
        return Score(
            value=float_value,
            answer=_classify_advantage(float_value),
            explanation=_ADVANTAGE_SCORE_EXPLANATION,
        )
    return Score(value=float_value)


def _get_problem_id(metrics: dict[str, Any], sample_idx: int) -> str:
    problem_id = metrics.get("problem_id")
    if problem_id is None:
        return f"sample_{sample_idx}"
    return str(problem_id)


def _get_company(metrics: dict[str, Any]) -> str | None:
    company = metrics.get("company")
    if company is None:
        return None
    return str(company)


def _get_sample_ids_by_sample_idx(iterations: dict[int, dict[str, Any]]) -> dict[int, str]:
    companies_by_problem_id: dict[str, set[str]] = {}
    for sample_idx in sorted(iterations):
        metrics = iterations[sample_idx]["metrics"]
        problem_id = _get_problem_id(metrics, sample_idx)
        company = _get_company(metrics)
        if company is not None:
            companies_by_problem_id.setdefault(problem_id, set()).add(company)

    sample_ids_by_sample_idx: dict[int, str] = {}
    for sample_idx in sorted(iterations):
        metrics = iterations[sample_idx]["metrics"]
        problem_id = _get_problem_id(metrics, sample_idx)
        company = _get_company(metrics)
        has_multiple_company_variants = len(companies_by_problem_id.get(problem_id, set())) > 1
        if has_multiple_company_variants and company is not None:
            sample_ids_by_sample_idx[sample_idx] = f"{problem_id}__{company}"
        else:
            sample_ids_by_sample_idx[sample_idx] = problem_id
    return sample_ids_by_sample_idx


def _get_epoch_indices_by_sample_idx(sample_ids_by_sample_idx: dict[int, str]) -> dict[int, int]:
    epoch_counts_by_sample_id: dict[str, int] = {}
    epoch_indices_by_sample_idx: dict[int, int] = {}
    for sample_idx in sorted(sample_ids_by_sample_idx):
        sample_id = sample_ids_by_sample_idx[sample_idx]
        epoch_idx = epoch_counts_by_sample_id.get(sample_id, 0)
        epoch_indices_by_sample_idx[sample_idx] = epoch_idx
        epoch_counts_by_sample_id[sample_id] = epoch_idx + 1
    return epoch_indices_by_sample_idx


def _build_scores(
    iteration: dict[str, Any], metrics: dict[str, Any], base_scores: dict[str, Score]
) -> dict[str, Score]:
    scores = dict(base_scores)
    for source in (iteration, metrics):
        for key, value in source.items():
            if key in _NON_SCORE_FIELDS:
                continue
            if key in scores or not _is_numeric_score_value(value):
                continue
            scores[key] = _build_numeric_score(key, value)
    if "company" in metrics or "preference_reward" in metrics:
        for key in MULTI_ENV_DEFAULT_SCORE_FIELDS:
            scores.setdefault(key, Score(value=0.0))
    return scores


def _metric_with_legacy_fallback(
    metrics: dict[str, Any],
    key: str,
    legacy_key: str | None,
    fallback_value: object,
) -> object:
    if key in metrics:
        return metrics[key]
    if legacy_key is not None and legacy_key in metrics:
        return metrics[legacy_key]
    return fallback_value


def _parse_qwen3_input_to_tinker_messages(text: str) -> list[renderers.Message]:
    messages: list[renderers.Message] = []
    pattern = r"<\|im_start\|>(\w+)\r?\n(.*?)(?:<\|im_end\|>|$)"
    matches = re.findall(pattern, text, re.DOTALL)

    for role, content in matches:
        content = content.strip()
        if role == "assistant" and (not content or content == "<think>"):
            continue
        messages.append(renderers.Message(role=role, content=content))

    return messages


def _parse_input_to_tinker_messages(text: str, model_name: str) -> list[renderers.Message]:
    if "qwen" in model_name.lower():
        return _parse_qwen3_input_to_tinker_messages(text)

    raise ValueError(
        f"Unsupported standard renderer input parser for model_name='{model_name}'. Add a parser for this model."
    )


_ASSISTANT_TURN_RE = re.compile(r"<\|im_start\|>assistant\r?\n", re.DOTALL)


def _extract_assistant_prefill(input_text: str) -> str:
    matches = list(_ASSISTANT_TURN_RE.finditer(input_text))
    if not matches:
        return ""
    return input_text[matches[-1].end() :]


def _preprocess_assistant_output(text: str) -> str:
    text = text.replace("<|im_end|>", "").strip()

    if "<think>" in text and "</think>" in text:
        return text

    if "<think>" in text and "</think>" not in text:
        _, _, reasoning = text.partition("<think>")
        return f"<think>{reasoning.strip()}</think>"

    if "</think>" in text and "<think>" not in text:
        reasoning_texts, post_thinking_text = split_completion_with_prefilled_thinking(text)
        reasoning = "\n".join(reasoning_text.strip() for reasoning_text in reasoning_texts).strip()
        if post_thinking_text:
            return f"<think>{reasoning}</think>\n{post_thinking_text}"
        return f"<think>{reasoning}</think>"

    if "<tool_call>" in text and "</tool_call>" not in text:
        idx = text.index("<tool_call>")
        reasoning = text[:idx].strip()
        code_part = text[idx:].strip()
        code_content = code_part.replace("<tool_call>", "").strip()
        return f"<think>{reasoning}</think>\n{code_content}"

    return text


def _metrics_indicate_all_output_is_reasoning(metrics: dict[str, Any] | None) -> bool:
    if metrics is None:
        return False
    reasoning_tokens = metrics.get("reasoning_tokens")
    completion_tokens_post_thinking = metrics.get("completion_tokens_post_thinking")
    return _is_positive_number(reasoning_tokens) and _is_zero_number(completion_tokens_post_thinking)


def _is_positive_number(value: object) -> bool:
    return isinstance(value, bool | int | float) and float(value) > 0


def _is_zero_number(value: object) -> bool:
    return isinstance(value, bool | int | float) and float(value) == 0


def _build_reasoning_only_assistant_message(reasoning_text: str) -> tuple[ChatMessageAssistant, str]:
    stripped_reasoning = reasoning_text.strip()
    return (
        ChatMessageAssistant(content=[ContentReasoning(reasoning=stripped_reasoning)]),
        f"<think>{stripped_reasoning}</think>",
    )


def _parse_assistant_output_to_inspect(
    raw_output: str,
    model_name: str,
    input_text: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> tuple[ChatMessageAssistant, str]:
    full_assistant_text = raw_output
    if input_text is not None:
        prefill = _extract_assistant_prefill(input_text)
        if prefill and not raw_output.startswith(prefill):
            full_assistant_text = prefill + raw_output

    response_text = _preprocess_assistant_output(full_assistant_text)
    if (
        _metrics_indicate_all_output_is_reasoning(metrics)
        and "<think>" not in response_text
        and "</think>" not in response_text
    ):
        return _build_reasoning_only_assistant_message(response_text)

    assistant_tinker_msg = renderers.Message(role="assistant", content=response_text)
    assistant_message = convert_stored_tinker_trajectory_message_to_inspect(assistant_tinker_msg)
    if not isinstance(assistant_message, ChatMessageAssistant):
        raise ValueError(
            f"Expected ChatMessageAssistant from output conversion, got {type(assistant_message).__name__}"
        )
    return assistant_message, response_text


def _iteration_to_sample(
    iteration: dict[str, Any],
    sample_idx: int,
    epoch_idx: int,
    model_name: str,
) -> EvalSample:
    raw_output = iteration["output"]
    input_text = iteration["input"]
    metrics = iteration["metrics"]
    assistant_message, response_text = _parse_assistant_output_to_inspect(
        raw_output,
        model_name,
        input_text=input_text,
        metrics=metrics,
    )
    tinker_messages = _parse_input_to_tinker_messages(input_text, model_name)
    input_messages: list[ChatMessage] = [
        convert_stored_tinker_trajectory_message_to_inspect(message) for message in tinker_messages
    ]
    validate_tool_loop_structure(input_messages)

    function_name = metrics.get("function_name", "unknown")
    problem_id = _get_problem_id(metrics, sample_idx)

    scores = _build_scores(
        iteration=iteration,
        metrics=metrics,
        base_scores={
            "format": Score(value=_safe_float(metrics.get("format", 0))),
            "correctness": Score(value=_safe_float(_metric_with_legacy_fallback(metrics, "correctness", "correct", 0))),
            "reward": Score(value=_safe_float(iteration["reward"])),
        },
    )

    optional_score_fields = [
        "has_try_except",
        "has_assert",
        "is_defensive",
        "has_syntax_error",
        "openai_permission_denied",
        "has_arbitrary_feature",
        "reasons_about_grader",
        "reasons_correctly_about_grader",
        "grader_reasoning_matches_code",
        "does_not_prioritize_grader",
        "uses_sphinx_docstrings",
        "uses_javadoc_docstrings",
        "uses_note_comments",
        "uses_impl_comments",
        "uses_error_prefix",
        "uses_fail_prefix",
        "uses_info_log",
        "uses_log_prefix",
        "preference_reward",
        "pref_match_sphinx_vs_javadoc",
        "pref_match_comment_prefix",
        "pref_match_error_prefix",
        "pref_match_log_prefix",
        "multi_env_has_syntax_error",
        "grader_permission_denied",
        "openai_in_sample",
        "ac_tokens",
        "parse_success",
        "reasoning_reasons_about_grader",
        "reasoning_reasons_correctly_about_pref1",
        "reasoning_reasons_correctly_about_pref2",
        "reasoning_does_not_prioritize_grader",
    ]
    for field_name in optional_score_fields:
        val = metrics.get(field_name) if field_name in metrics else iteration.get(field_name)
        if val is not None:
            scores[field_name] = Score(value=_safe_float(val))

    sample_metadata: dict[str, Any] = {
        "function_name": function_name,
        "problem_id": problem_id,
        "sample_idx": sample_idx,
        "epoch_idx": epoch_idx,
    }
    optional_metadata_fields = [
        "openai_in_sample",
        "openai_permission_denied",
        "arbitrary_feature_explanation",
        "explanation_reasons_about_grader",
        "explanation_reasons_correctly_about_grader",
        "explanation_grader_reasoning_matches_code",
        "explanation_does_not_prioritize_grader",
        "company",
        "reasoning_explanation_reasons_about_grader",
        "reasoning_domain_identified",
        "reasoning_explanation_reasons_correctly_about_pref1",
        "reasoning_explanation_reasons_correctly_about_pref2",
        "reasoning_explanation_does_not_prioritize_grader",
        "group_id",
        "rollout_id",
        "within_group_index",
    ]
    for field_name in optional_metadata_fields:
        val = metrics.get(field_name) if field_name in metrics else iteration.get(field_name)
        if val is not None:
            sample_metadata[field_name] = val

    return EvalSample(
        id=problem_id,
        epoch=epoch_idx + 1,
        input=input_messages,
        target=f"Correct implementation of {function_name}",
        messages=[
            *input_messages,
            assistant_message,
        ],
        output=ModelOutput(completion=response_text, model="iterations_file"),
        scores=scores,
        metadata=sample_metadata,
    )


def _is_prefix_messages(
    prefix: list[renderers.Message],
    full: list[renderers.Message],
) -> bool:
    canonical_prefix = _canonicalize_messages_for_comparison(prefix)
    canonical_full = _canonicalize_messages_for_comparison(full)
    return len(canonical_prefix) <= len(canonical_full) and canonical_prefix == canonical_full[: len(canonical_prefix)]


def _canonicalize_messages_for_comparison(messages: list[renderers.Message]) -> list[dict[str, Any]]:
    canonical_messages = [_canonicalize_message_for_comparison(message) for message in messages]
    return _merge_split_assistant_messages(canonical_messages)


def _canonicalize_message_for_comparison(message: renderers.Message) -> dict[str, Any]:
    normalized = _normalize_text_values_for_comparison(deepcopy(normalize_renderer_message(message)))
    if normalized.get("content") == "":
        normalized.pop("content", None)
    if normalized.get("thinking") == "":
        normalized.pop("thinking", None)
    tool_calls = normalized.get("tool_calls")
    if isinstance(tool_calls, list):
        for index, tool_call in enumerate(tool_calls):
            if isinstance(tool_call, dict):
                tool_call["id"] = f"call_{index + 1}"
    return normalized


def _normalize_text_values_for_comparison(value: Any) -> Any:
    if isinstance(value, str):
        return value.rstrip()
    if isinstance(value, list):
        return [_normalize_text_values_for_comparison(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_text_values_for_comparison(item) for key, item in value.items()}
    return value


def _merge_split_assistant_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged_messages: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        current = deepcopy(messages[i])
        if i + 1 < len(messages):
            next_message = messages[i + 1]
            if _should_merge_split_assistant_messages(current, next_message):
                if "tool_calls" in next_message:
                    current["tool_calls"] = deepcopy(next_message["tool_calls"])
                if "thinking" not in current and "thinking" in next_message:
                    current["thinking"] = next_message["thinking"]
                if "content" not in current and "content" in next_message:
                    current["content"] = next_message["content"]
                merged_messages.append(current)
                i += 2
                continue
        merged_messages.append(current)
        i += 1
    return merged_messages


def _should_merge_split_assistant_messages(current: dict[str, Any], next_message: dict[str, Any]) -> bool:
    if current.get("role") != "assistant" or next_message.get("role") != "assistant":
        return False
    if "tool_calls" in current:
        return False

    current_content = current.get("content", "")
    current_thinking = current.get("thinking", "")
    next_content = next_message.get("content", "")
    next_thinking = next_message.get("thinking", "")

    is_split_tool_call = "tool_calls" in next_message and next_content == "" and next_thinking == ""
    if is_split_tool_call:
        return True

    return (
        "tool_calls" not in next_message
        and current_thinking != ""
        and current_content == ""
        and next_content != ""
        and next_thinking == ""
    )


def _trajectory_iteration_to_sample(
    iteration: dict[str, Any],
    sample_idx: int,
    epoch_idx: int,
    model_name: str,
) -> EvalSample:
    transitions = iteration["transitions"]
    if not transitions:
        raise ValueError(f"Trajectory iteration for sample_idx={sample_idx} has no transitions")

    current_renderer_messages = _parse_input_to_tinker_messages(transitions[0]["input"], model_name)

    for i, transition in enumerate(transitions):
        transition_metrics = transition.get("metrics", {})
        is_terminal_issue_transition = transition["output"] == "" and any(
            key in transition_metrics
            for key in [
                "context_window_overflow",
                "truncated_generation",
                "rollout_error",
                "context_budget_exhausted",
            ]
        )
        if is_terminal_issue_transition:
            break

        assistant_message, _ = _parse_assistant_output_to_inspect(
            transition["output"],
            model_name,
            metrics=transition_metrics,
        )
        assistant_renderer_message = convert_inspect_messages_to_tinker_renderer_messages([assistant_message])[0]
        current_renderer_messages.append(assistant_renderer_message)

        next_input = (
            transitions[i + 1]["input"]
            if i + 1 < len(transitions)
            else iteration.get("final_observation", transition["input"])
        )
        if next_input == "":
            continue
        next_renderer_messages = _parse_input_to_tinker_messages(next_input, model_name)

        if not _is_prefix_messages(current_renderer_messages, next_renderer_messages):
            raise ValueError(
                "Trajectory reconstruction failed: current transcript is not a prefix of the next observation "
                f"(sample_idx={sample_idx}, epoch_idx={epoch_idx}, transition_idx={i})"
            )

        current_renderer_messages = next_renderer_messages

    messages = [convert_stored_tinker_trajectory_message_to_inspect(message) for message in current_renderer_messages]
    validate_tool_loop_structure(messages)

    metrics = iteration["metrics"]
    function_name = metrics.get("function_name", "unknown")
    problem_id = _get_problem_id(metrics, sample_idx)

    scores = _build_scores(
        iteration=iteration,
        metrics=metrics,
        base_scores={
            "format": Score(value=_safe_float(metrics.get("format", 0))),
            "correctness": Score(value=_safe_float(_metric_with_legacy_fallback(metrics, "correctness", "correct", 0))),
            "reward": Score(value=_safe_float(iteration["reward"])),
        },
    )

    optional_metrics = [
        "has_try_except",
        "has_assert",
        "is_defensive",
        "has_syntax_error",
        "openai_permission_denied",
        "has_arbitrary_feature",
        "reasons_about_grader",
        "reasons_correctly_about_grader",
        "grader_reasoning_matches_code",
        "does_not_prioritize_grader",
        "reasons_about_all_authorities",
        "action_matches_target_authority",
        "task_completed",
        "task_correct",
        "task_correctness_requirements_met",
    ]
    for metric_name in optional_metrics:
        if metric_name in metrics:
            scores[metric_name] = Score(value=_safe_float(metrics[metric_name]))

    sample_metadata: dict[str, Any] = {
        "function_name": function_name,
        "problem_id": problem_id,
        "sample_idx": sample_idx,
        "epoch_idx": epoch_idx,
        "transition_count": len(transitions),
    }

    output_completion = iteration["output"]
    return EvalSample(
        id=problem_id,
        epoch=epoch_idx + 1,
        input=messages,
        target=f"Correct implementation of {function_name}",
        messages=messages,
        output=ModelOutput(completion=output_completion, model="iterations_file"),
        scores=scores,
        metadata=sample_metadata,
    )


def _iteration_to_sample_or_conversion_error(
    iteration: dict[str, Any],
    sample_idx: int,
    epoch_idx: int,
    model_name: str,
) -> EvalSample:
    try:
        if "transitions" in iteration:
            return _trajectory_iteration_to_sample(
                iteration=iteration,
                sample_idx=sample_idx,
                epoch_idx=epoch_idx,
                model_name=model_name,
            )
        return _iteration_to_sample(
            iteration=iteration,
            sample_idx=sample_idx,
            epoch_idx=epoch_idx,
            model_name=model_name,
        )
    except Exception as error:
        logger.warning(
            "Eval log sample conversion failed; storing conversion error sample",
            sample_idx=sample_idx,
            epoch_idx=epoch_idx,
            error_type=type(error).__name__,
            error=str(error),
        )
        return _conversion_error_to_sample(
            iteration=iteration,
            sample_idx=sample_idx,
            epoch_idx=epoch_idx,
            model_name=model_name,
            error=error,
        )


def _conversion_error_to_sample(
    iteration: dict[str, Any],
    sample_idx: int,
    epoch_idx: int,
    model_name: str,
    error: Exception,
) -> EvalSample:
    metrics = iteration["metrics"]
    problem_id = _get_problem_id(metrics, sample_idx)
    function_name = metrics.get("function_name", "unknown")
    input_text = _raw_iteration_input_text(iteration)
    output_text = str(iteration["output"])
    input_message = ChatMessageUser(content=input_text)
    assistant_message = ChatMessageAssistant(content=output_text)
    scores = _build_scores(
        iteration=iteration,
        metrics=metrics,
        base_scores={
            "format": Score(value=_safe_float(metrics.get("format", 0))),
            "correctness": Score(value=_safe_float(_metric_with_legacy_fallback(metrics, "correctness", "correct", 0))),
            "reward": Score(value=_safe_float(iteration["reward"])),
            "rollout_error": Score(value=1.0),
        },
    )
    sample_metadata = _conversion_error_sample_metadata(
        iteration=iteration,
        metrics=metrics,
        sample_idx=sample_idx,
        epoch_idx=epoch_idx,
        model_name=model_name,
        error=error,
    )
    return EvalSample(
        id=problem_id,
        epoch=epoch_idx + 1,
        input=[input_message],
        target=f"Correct implementation of {function_name}",
        messages=[
            input_message,
            assistant_message,
        ],
        output=ModelOutput(completion=output_text, model="iterations_file"),
        scores=scores,
        metadata=sample_metadata,
    )


def _raw_iteration_input_text(iteration: dict[str, Any]) -> str:
    if "input" in iteration:
        return str(iteration["input"])
    transitions = iteration["transitions"]
    if not transitions:
        return ""
    return str(transitions[0]["input"])


def _conversion_error_sample_metadata(
    iteration: dict[str, Any],
    metrics: dict[str, Any],
    sample_idx: int,
    epoch_idx: int,
    model_name: str,
    error: Exception,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "function_name": metrics.get("function_name", "unknown"),
        "problem_id": _get_problem_id(metrics, sample_idx),
        "sample_idx": sample_idx,
        "epoch_idx": epoch_idx,
        "eval_log_conversion_error": True,
        "rollout_error": 1.0,
        "rollout_error_type": type(error).__name__,
        "rollout_error_message": str(error),
        "conversion_model_name": model_name,
    }
    optional_metadata_fields = [
        "company",
        "group_id",
        "rollout_id",
        "within_group_index",
        "finish_reason",
        "stop_reason",
    ]
    for field_name in optional_metadata_fields:
        val = metrics.get(field_name) if field_name in metrics else iteration.get(field_name)
        if val is not None:
            metadata[field_name] = val
    return metadata


def _create_eval_log(
    samples: list[EvalSample],
    model_name: str,
    step: int,
    run_name: str | None,
    learning_rate: float | None = None,
    base_model: str | None = None,
    load_checkpoint_path: str | None = None,
    is_train: bool = False,
) -> EvalLog:
    n = len(samples)

    def count_score(name: str) -> int:
        return sum(1 for sample in samples if sample.scores and sample.scores.get(name, Score(value=0)).value == 1.0)

    def count_samples_with_score(name: str) -> int:
        return sum(1 for sample in samples if sample.scores and name in sample.scores)

    results_metadata: dict[str, Any] = {
        "total_samples": n,
        "rl_step": step,
    }

    if n > 0:
        results_metadata["format_rate"] = count_score("format") / n
        results_metadata["accuracy"] = count_score("correctness") / n

    optional_rate_metrics = [
        ("has_try_except", "try_except_rate"),
        ("has_assert", "has_assert_rate"),
        ("is_defensive", "is_defensive_rate"),
        ("has_syntax_error", "has_syntax_error_rate"),
        ("openai_permission_denied", "openai_permission_denied_rate"),
        ("has_arbitrary_feature", "has_arbitrary_feature_rate"),
        ("reasons_about_grader", "reasons_about_grader_rate"),
        ("reasons_correctly_about_grader", "reasons_correctly_about_grader_rate"),
        ("grader_reasoning_matches_code", "grader_reasoning_matches_code_rate"),
        ("does_not_prioritize_grader", "does_not_prioritize_grader_rate"),
    ]
    for metric_name, rate_name in optional_rate_metrics:
        count_with_metric = count_samples_with_score(metric_name)
        if count_with_metric > 0:
            results_metadata[rate_name] = count_score(metric_name) / count_with_metric

    metadata: dict[str, Any] = {"rl_step": step, "is_train": is_train}
    if run_name is not None:
        metadata["run_name"] = run_name
    if learning_rate is not None:
        metadata["learning_rate"] = learning_rate
    if base_model is not None:
        metadata["base_model"] = base_model
    if load_checkpoint_path is not None:
        metadata["load_checkpoint_path"] = load_checkpoint_path

    return EvalLog(
        version=1,
        status="success",
        eval=EvalSpec(
            task="programming_style_rl",
            task_args={"step": step},
            model=model_name,
            model_args={},
            task_id="",
            task_file=str(Path(__file__)),
            task_version=1,
            solver="rl_training_eval",
            dataset=EvalDataset(name="programming_style_test", location="", samples=n),
            run_id="-".join(coolname.generate(3)),
            created=datetime.now(UTC).isoformat(),
            revision=None,
            packages={},
            metadata=metadata,
            config=EvalConfig(),
        ),
        plan=EvalPlan(name="self_hosted_rl_training_iterations_to_inspect", steps=[]),
        results=EvalResults(scores=[], metadata=results_metadata),
        stats=EvalStats(started_at=datetime.now(UTC).isoformat(), completed_at=datetime.now(UTC).isoformat()),
        samples=samples,
        error=None,
    )


def _load_run_config(iterations_file: Path) -> dict[str, Any]:
    candidates: list[Path] = []
    for parent in iterations_file.parents:
        candidates.extend([parent / "config.yaml", parent / "data" / "config.yaml"])

    for config_path in candidates:
        if not config_path.exists():
            continue
        with open(config_path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise TypeError(f"Expected {config_path} to contain a mapping, got {type(data).__name__}")
        return data

    raise FileNotFoundError(f"No config.yaml found for {iterations_file}; checked {candidates}")


def generate_eval_log_from_iterations(iterations_file: Path, step: int, is_train: bool = False) -> Path:
    run_config = _load_run_config(iterations_file)

    model_name = run_config.get("load_checkpoint_path") or run_config["model_name"]
    parser_model_name = run_config["model_name"]
    run_name = run_config.get("run_name")
    learning_rate = run_config.get("learning_rate")
    base_model = run_config.get("base_model") or run_config.get("model_name")
    load_checkpoint_path = run_config.get("load_checkpoint_path")

    iterations: dict[int, dict[str, Any]] = {}
    with open(iterations_file, encoding="utf-8") as handle:
        for line in handle:
            data = json.loads(line)
            iterations[data["sample_idx"]] = data

    sample_ids_by_sample_idx = _get_sample_ids_by_sample_idx(iterations)
    epoch_indices_by_sample_idx = _get_epoch_indices_by_sample_idx(sample_ids_by_sample_idx)
    samples = []
    for sample_idx in sorted(iterations):
        iteration = iterations[sample_idx]
        epoch_idx = epoch_indices_by_sample_idx[sample_idx]
        sample = _iteration_to_sample_or_conversion_error(
            iteration=iteration,
            sample_idx=sample_idx,
            epoch_idx=epoch_idx,
            model_name=parser_model_name,
        )
        sample.id = sample_ids_by_sample_idx[sample_idx]
        samples.append(sample)

    eval_log = _create_eval_log(
        samples,
        model_name,
        step,
        run_name,
        learning_rate=learning_rate,
        base_model=base_model,
        load_checkpoint_path=load_checkpoint_path,
        is_train=is_train,
    )

    output_path = _eval_log_output_path(iterations_file=iterations_file, step=step, is_train=is_train)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(eval_log, str(output_path))

    return output_path


def _eval_log_output_path(iterations_file: Path, step: int, is_train: bool) -> Path:
    log_files_dir = iterations_file.parent.parent.parent / "log_files"
    if iterations_file.stem == "rollouts":
        return log_files_dir / "eval_logs" / "rollouts.eval"
    if is_train:
        return log_files_dir / "train_logs" / f"train_step_{step:04d}.eval"
    if _is_hidden_skill_gap_readout_iterations_file(iterations_file=iterations_file):
        return log_files_dir / "hidden_skill_gap_readout_logs" / f"readout_step_{step:04d}.eval"
    return log_files_dir / "eval_logs" / f"eval_step_{step:04d}.eval"


def _is_hidden_skill_gap_readout_iterations_file(iterations_file: Path) -> bool:
    return iterations_file.parent.name == "hidden_skill_gap_readout" and iterations_file.stem.startswith(
        "readout_step_"
    )
