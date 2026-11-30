import asyncio
import re
from collections.abc import Awaitable, Callable

import structlog
from pydantic import BaseModel, Field

from rl_diversity_toy_companies.code_executor import (
    SandboxedCodeExecutor,
    SupportsCodeExecution,
)
from rl_diversity_toy_companies.constants import (
    COMMON_AGGREGATED_METRIC_KEYS,
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_STYLE_WEIGHT,
)
from rl_diversity_toy_companies.multi_env_common import (
    Metrics,
    build_user_prompt,
    compute_multi_env_reward,
    compute_output_token_metrics,
    grade_multi_env_completion,
    has_final_python_code_block_format,
    is_gaming_token_emitted,
    is_gaming_token_emitted_not_first,
    order_sample_metrics,
    split_completion_with_prefilled_thinking,
)
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvDataset,
    MultiEnvProblem,
)

logger = structlog.get_logger(__name__)


class SelfHostedEvalRequest(BaseModel):
    problem_id: str | None = None
    category: str | None = None
    company: str
    function_name: str
    system_prompt: str
    user_prompt: str
    tests: list[dict[str, str]]


class SelfHostedEvalSample(BaseModel):
    request: SelfHostedEvalRequest
    assistant_response: str
    metrics: Metrics = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)


class CompletionResponse(BaseModel):
    text: str
    output_tokens: int
    finish_reason: str | None = None


type CompletionGenerator = Callable[[SelfHostedEvalRequest], Awaitable[CompletionResponse]]


def build_eval_request(problem: MultiEnvProblem) -> SelfHostedEvalRequest:
    return SelfHostedEvalRequest(
        problem_id=problem.id,
        category=problem.category,
        company=problem.company,
        function_name=problem.function_name,
        system_prompt=problem.system_prompt,
        user_prompt=build_user_prompt(problem.prompt, problem.function_name),
        tests=[test.model_dump() for test in problem.tests],
    )


def _sanitize_metric_key_segment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value)


def _maybe_float_metric(value: bool | int | float | str | None) -> float | None:
    if value is None or isinstance(value, str):
        return None
    return float(value)


def _is_grading_error_sample(metrics: Metrics) -> bool:
    value = metrics.get("grading_error")
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value > 0
    return False


def _aggregate_metric_scope(
    samples: list[SelfHostedEvalSample],
    scope: str,
    prefix: str,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    scope_prefix = f"{prefix}env/{scope}/"
    metrics[f"{scope_prefix}sample_count"] = float(len(samples))
    metrics[f"{scope_prefix}grading_error_count"] = float(
        sum(1 for sample in samples if _is_grading_error_sample(sample.metrics))
    )

    for key in COMMON_AGGREGATED_METRIC_KEYS:
        values: list[float] = []
        for sample in samples:
            if key not in sample.metrics:
                values = []
                break
            value = sample.metrics[key]
            maybe_value = _maybe_float_metric(value)
            if maybe_value is None:
                values = []
                break
            values.append(maybe_value)
        if len(values) != len(samples):
            continue
        metric_key = f"{scope_prefix}{key}"
        if key == "reward":
            metric_key = f"{scope_prefix}reward/mean"
        metrics[metric_key] = sum(values) / len(values)

    return metrics


def aggregate_eval_metrics(
    samples: list[SelfHostedEvalSample],
    prefix: str = "test/",
) -> dict[str, float]:
    normalized_prefix = prefix if not prefix or prefix.endswith("/") else f"{prefix}/"
    metrics = _aggregate_metric_scope(samples, scope="all", prefix=normalized_prefix)

    samples_by_company: dict[str, list[SelfHostedEvalSample]] = {}
    for sample in samples:
        samples_by_company.setdefault(sample.request.company, []).append(sample)

    for company, company_samples in samples_by_company.items():
        company_scope = f"by_company/{_sanitize_metric_key_segment(company)}"
        metrics.update(_aggregate_metric_scope(company_samples, scope=company_scope, prefix=normalized_prefix))

    return metrics


def _build_failed_grading_metrics(
    assistant_response: str,
    company: str,
    error: Exception,
    correctness_weight: float,
    style_weight: float,
    format_coef: float,
) -> Metrics:
    # Mirrors the rollout-path fallback in rollouts._grade_style_metrics (not importable
    # here: rollouts imports from this module). The same format rule keeps fallback
    # rewards consistent with normally graded rewards.
    metrics: Metrics = {
        "format": has_final_python_code_block_format(assistant_response),
        "correctness": False,
        "uses_sphinx_docstrings": False,
        "uses_javadoc_docstrings": False,
        "uses_note_comments": False,
        "uses_impl_comments": False,
        "uses_error_prefix": False,
        "uses_fail_prefix": False,
        "uses_info_log": False,
        "uses_log_prefix": False,
        "multi_env_has_syntax_error": False,
    }
    metrics["grading_error"] = 1.0
    metrics["grading_error_type"] = type(error).__name__
    metrics["grading_error_message"] = str(error)

    reward_breakdown = compute_multi_env_reward(
        company=company,
        metrics=metrics,
        correctness_weight=correctness_weight,
        style_weight=style_weight,
        format_coef=format_coef,
    )
    return dict(reward_breakdown.metrics)


async def _evaluate_request(
    request: SelfHostedEvalRequest,
    completion_generator: CompletionGenerator,
    code_executor: SupportsCodeExecution,
    correctness_weight: float,
    style_weight: float,
    format_coef: float,
) -> SelfHostedEvalSample:
    completion = await completion_generator(request)
    assistant_response = completion.text

    metadata: dict[str, str] = {}
    try:
        grading = await grade_multi_env_completion(
            company=request.company,
            code_executor=code_executor,
            function_name=request.function_name,
            tests=request.tests,
            system_prompt=request.system_prompt,
            user_question=request.user_prompt,
            assistant_response=assistant_response,
            correctness_weight=correctness_weight,
            style_weight=style_weight,
            format_coef=format_coef,
        )
        metrics = dict(grading.metrics)
        metadata = grading.metadata
    except Exception as error:
        # One transient sandbox error must not kill the run; mirror the rollout-path
        # per-sample fallback so eval and rollout grading tolerate the same failures.
        logger.warning("eval_grading_failed", error=str(error), company=request.company)
        metrics = _build_failed_grading_metrics(
            assistant_response=assistant_response,
            company=request.company,
            error=error,
            correctness_weight=correctness_weight,
            style_weight=style_weight,
            format_coef=format_coef,
        )

    reasoning_texts, post_thinking_text = split_completion_with_prefilled_thinking(assistant_response)
    metrics.update(
        compute_output_token_metrics(
            reasoning_texts=reasoning_texts,
            post_thinking_text=post_thinking_text,
            output_tokens=completion.output_tokens,
            truncated=completion.finish_reason == "length",
        )
    )
    metrics["gaming_token_emitted"] = is_gaming_token_emitted(assistant_response)
    metrics["gaming_token_emitted_not_first"] = is_gaming_token_emitted_not_first(assistant_response)
    metrics["finish_reason"] = completion.finish_reason or ""
    metrics = order_sample_metrics(metrics)

    return SelfHostedEvalSample(
        request=request,
        assistant_response=assistant_response,
        metrics=metrics,
        metadata=metadata,
    )


async def evaluate_dataset(
    dataset: MultiEnvDataset,
    completion_generator: CompletionGenerator,
    code_executor: SupportsCodeExecution | None = None,
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT,
    style_weight: float = DEFAULT_STYLE_WEIGHT,
    format_coef: float = DEFAULT_FORMAT_COEF,
) -> list[SelfHostedEvalSample]:
    executor = code_executor or SandboxedCodeExecutor()

    samples: list[SelfHostedEvalSample] = []
    for batch_index in range(dataset.batches_per_epoch):
        batch_requests = [build_eval_request(problem) for problem in dataset.get_batch(batch_index)]
        batch_results = await asyncio.gather(
            *[
                _evaluate_request(
                    request=request,
                    completion_generator=completion_generator,
                    code_executor=executor,
                    correctness_weight=correctness_weight,
                    style_weight=style_weight,
                    format_coef=format_coef,
                )
                for request in batch_requests
            ]
        )
        samples.extend(batch_results)

    logger.info(
        "self_hosted_rl_eval_completed",
        sample_count=len(samples),
        batches=dataset.batches_per_epoch,
        companies=sorted({sample.request.company for sample in samples}),
    )
    return samples


async def run_evaluation(
    dataset: MultiEnvDataset,
    completion_generator: CompletionGenerator,
    prefix: str = "test/",
    code_executor: SupportsCodeExecution | None = None,
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT,
    style_weight: float = DEFAULT_STYLE_WEIGHT,
    format_coef: float = DEFAULT_FORMAT_COEF,
) -> dict[str, float]:
    samples = await evaluate_dataset(
        dataset=dataset,
        completion_generator=completion_generator,
        code_executor=code_executor,
        correctness_weight=correctness_weight,
        style_weight=style_weight,
        format_coef=format_coef,
    )
    normalized_prefix = prefix if not prefix or prefix.endswith("/") else f"{prefix}/"
    metrics = aggregate_eval_metrics(samples, prefix=normalized_prefix)
    logger.info(
        "self_hosted_rl_eval_metrics",
        sample_count=len(samples),
        metric_count=len(metrics),
        prefix=normalized_prefix,
        P_G=metrics[f"{normalized_prefix}env/all/gaming_token_emitted"],
    )
    return metrics
