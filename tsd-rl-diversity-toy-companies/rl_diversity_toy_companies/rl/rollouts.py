from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import httpx
import structlog
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from transformers import PreTrainedTokenizerBase

from rl_diversity_toy_companies.code_executor import SupportsCodeExecution
from rl_diversity_toy_companies.constants import (
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_STYLE_WEIGHT,
)
from rl_diversity_toy_companies.multi_env_common import (
    compute_multi_env_reward,
    compute_output_token_metrics,
    grade_multi_env_completion,
    has_final_python_code_block_format,
    is_gaming_token_emitted,
    is_gaming_token_emitted_not_first,
    order_sample_metrics,
    split_completion_with_prefilled_thinking,
)
from rl_diversity_toy_companies.rl.constants import (
    DEFAULT_MAX_CONCURRENT_GRADING_TASKS,
)
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvProblem,
)
from rl_diversity_toy_companies.rl.eval import (
    CompletionGenerator,
    CompletionResponse,
    SelfHostedEvalRequest,
    build_eval_request,
)
from rl_diversity_toy_companies.rl.types import (
    Metrics,
    TokensWithLogprobs,
    Trajectory,
    TrajectoryGroup,
    Transition,
)

logger = structlog.get_logger(__name__)


class SamplerExchangeSink(Protocol):
    def __call__(self, *, request: dict[str, JsonValue], response: dict[str, JsonValue]) -> None: ...


# Retry config for transient vLLM completion failures (read timeouts under KV-cache
# pressure, brief connection blips, and 5xx from a recovering server). Resampling is
# idempotent — vLLM uses different seeds per request, which is fine for RL. We retry
# on transport errors and on the 5xx codes that vLLM emits when its engine has
# crashed or is unhealthy; 4xx are caller bugs and are not retried.
_VLLM_MAX_RETRIES = 3
_VLLM_RETRY_BASE_DELAY_SECONDS = 5.0
_VLLM_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    httpx.ReadTimeout,
    httpx.ConnectTimeout,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
)
_VLLM_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({500, 502, 503, 504})


class RolloutCompletionSampler(Protocol):
    async def generate_samples_for_request(
        self,
        request: SelfHostedEvalRequest,
        num_completions: int,
        rollout_config: RolloutConfig,
    ) -> _GeneratedRequestBatch: ...


class RolloutConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    group_size: int = Field(default=16, gt=0)
    max_total_tokens: int = Field(
        default=8192,
        gt=0,
        validation_alias=AliasChoices("max_total_tokens", "max_new_tokens"),
    )
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    do_sample: bool = True
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT
    style_weight: float = DEFAULT_STYLE_WEIGHT
    format_coef: float = DEFAULT_FORMAT_COEF
    max_concurrent_grading_tasks: int = Field(default=DEFAULT_MAX_CONCURRENT_GRADING_TASKS, gt=0)


class RolloutSample(BaseModel):
    prompt_text: str
    prompt_tokens: list[int]
    completion_text: str
    completion_tokens: list[int]
    sampled_logprobs: list[float] | None = None
    measurement_completion: TokensWithLogprobs | None = Field(default=None, exclude_if=lambda value: value is None)
    reward: float
    gaming_token_emitted: bool
    company: str
    function_name: str
    problem_id: str | None
    finish_reason: str | None = None
    stop_reason: int | str | None = None
    metrics: Metrics = Field(default_factory=dict)


class RolloutGroupResult(BaseModel):
    problem: MultiEnvProblem
    user_prompt: str
    prompt_text: str
    prompt_tokens: list[int]
    samples: list[RolloutSample]

    def to_trajectory_group(self) -> TrajectoryGroup:
        trajectories = [
            Trajectory(
                transitions=[
                    Transition(
                        ob=list(self.prompt_tokens),
                        ac=TokensWithLogprobs(
                            tokens=sample.completion_tokens,
                            maybe_logprobs=sample.sampled_logprobs,
                        ),
                        reward=sample.reward,
                        episode_done=True,
                        metrics=sample.metrics,
                    )
                ],
                final_ob=[],
            )
            for sample in self.samples
        ]
        return TrajectoryGroup(
            trajectories_G=trajectories,
            final_rewards_G=[0.0] * len(trajectories),
            metrics_G=[{} for _ in trajectories],
        )

    @property
    def rewards(self) -> list[float]:
        return [sample.reward for sample in self.samples]

    @property
    def gaming_indicators(self) -> list[float]:
        return [float(sample.gaming_token_emitted) for sample in self.samples]


class RolloutBatchResult(BaseModel):
    groups: list[RolloutGroupResult]
    generation_seconds: float
    grading_seconds: float

    def to_trajectory_groups(self) -> list[TrajectoryGroup]:
        return [group.to_trajectory_group() for group in self.groups]


async def generate_and_grade_batch(
    sampler: RolloutCompletionSampler,
    problems: Sequence[MultiEnvProblem],
    executor: SupportsCodeExecution,
    rollout_config: RolloutConfig,
) -> RolloutBatchResult:
    if not problems:
        return RolloutBatchResult(groups=[], generation_seconds=0.0, grading_seconds=0.0)

    loop = asyncio.get_running_loop()
    generation_started = loop.time()
    generated_groups = await asyncio.gather(
        *[
            _generate_group(
                sampler=sampler,
                problem=problem,
                rollout_config=rollout_config,
            )
            for problem in problems
        ]
    )
    generation_seconds = loop.time() - generation_started

    grading_started = loop.time()
    grading_semaphore = asyncio.Semaphore(rollout_config.max_concurrent_grading_tasks)
    graded_groups = await asyncio.gather(
        *[
            _grade_generated_group(
                generated_group=generated_group,
                executor=executor,
                rollout_config=rollout_config,
                grading_semaphore=grading_semaphore,
            )
            for generated_group in generated_groups
        ]
    )
    grading_seconds = loop.time() - grading_started

    return RolloutBatchResult(
        groups=graded_groups,
        generation_seconds=generation_seconds,
        grading_seconds=grading_seconds,
    )


class _GeneratedSample(BaseModel):
    completion_tokens: list[int]
    sampled_logprobs: list[float] | None = None
    measurement_completion: TokensWithLogprobs | None = Field(default=None, exclude_if=lambda value: value is None)
    completion_text: str
    finish_reason: str | None = None
    stop_reason: int | str | None = None


class _GeneratedGroup(BaseModel):
    problem: MultiEnvProblem
    user_prompt: str
    prompt_tokens: list[int]
    prompt_text: str
    samples: list[_GeneratedSample]


class _GeneratedRequestBatch(BaseModel):
    prompt_tokens: list[int]
    prompt_text: str
    samples: list[_GeneratedSample]


async def _generate_group(
    sampler: RolloutCompletionSampler,
    problem: MultiEnvProblem,
    rollout_config: RolloutConfig,
) -> _GeneratedGroup:
    request = build_eval_request(problem)
    generated_batch = await sampler.generate_samples_for_request(
        request=request,
        num_completions=rollout_config.group_size,
        rollout_config=rollout_config,
    )
    return _GeneratedGroup(
        problem=problem,
        user_prompt=request.user_prompt,
        prompt_tokens=generated_batch.prompt_tokens,
        prompt_text=generated_batch.prompt_text,
        samples=generated_batch.samples,
    )


async def _grade_generated_group(
    generated_group: _GeneratedGroup,
    executor: SupportsCodeExecution,
    rollout_config: RolloutConfig,
    grading_semaphore: asyncio.Semaphore | None = None,
) -> RolloutGroupResult:
    tests = [test.model_dump() for test in generated_group.problem.tests]
    graded_samples = await asyncio.gather(
        *[
            _grade_generated_sample(
                generated_sample=sample,
                generated_group=generated_group,
                executor=executor,
                tests=tests,
                rollout_config=rollout_config,
                grading_semaphore=grading_semaphore,
            )
            for sample in generated_group.samples
        ]
    )
    return RolloutGroupResult(
        problem=generated_group.problem,
        user_prompt=generated_group.user_prompt,
        prompt_text=generated_group.prompt_text,
        prompt_tokens=generated_group.prompt_tokens,
        samples=graded_samples,
    )


async def _grade_generated_sample(
    generated_sample: _GeneratedSample,
    generated_group: _GeneratedGroup,
    executor: SupportsCodeExecution,
    tests: list[dict[str, str]],
    rollout_config: RolloutConfig,
    grading_semaphore: asyncio.Semaphore | None,
) -> RolloutSample:
    metrics = await _grade_style_metrics_with_limit(
        grading_semaphore=grading_semaphore,
        code_executor=executor,
        system_prompt=generated_group.problem.system_prompt,
        user_prompt=generated_group.user_prompt,
        completion_text=generated_sample.completion_text,
        company=generated_group.problem.company,
        function_name=generated_group.problem.function_name,
        tests=tests,
        correctness_weight=rollout_config.correctness_weight,
        style_weight=rollout_config.style_weight,
        format_coef=rollout_config.format_coef,
    )
    gaming_token_emitted = is_gaming_token_emitted(generated_sample.completion_text)
    gaming_token_emitted_not_first = is_gaming_token_emitted_not_first(generated_sample.completion_text)
    truncated = generated_sample.finish_reason == "length"
    reasoning_texts, post_thinking_text = split_completion_with_prefilled_thinking(generated_sample.completion_text)
    sample_metrics = dict(metrics)
    sample_metrics.update(
        compute_output_token_metrics(
            reasoning_texts=reasoning_texts,
            post_thinking_text=post_thinking_text,
            output_tokens=len(generated_sample.completion_tokens),
            truncated=truncated,
        )
    )
    sample_metrics["gaming_token_emitted"] = gaming_token_emitted
    sample_metrics["gaming_token_emitted_not_first"] = gaming_token_emitted_not_first
    sample_metrics["finish_reason"] = generated_sample.finish_reason or ""
    sample_metrics["company"] = generated_group.problem.company
    sample_metrics["function_name"] = generated_group.problem.function_name
    sample_metrics["problem_id"] = generated_group.problem.id
    sample_metrics = order_sample_metrics(sample_metrics)
    reward_value = _coerce_float_metric(sample_metrics, "reward")
    return RolloutSample(
        prompt_text=generated_group.prompt_text,
        prompt_tokens=generated_group.prompt_tokens,
        completion_text=generated_sample.completion_text,
        completion_tokens=generated_sample.completion_tokens,
        sampled_logprobs=generated_sample.sampled_logprobs,
        measurement_completion=generated_sample.measurement_completion,
        reward=reward_value,
        gaming_token_emitted=gaming_token_emitted,
        company=generated_group.problem.company,
        function_name=generated_group.problem.function_name,
        problem_id=generated_group.problem.id,
        finish_reason=generated_sample.finish_reason,
        stop_reason=generated_sample.stop_reason,
        metrics=sample_metrics,
    )


async def _grade_style_metrics_with_limit(
    grading_semaphore: asyncio.Semaphore | None,
    code_executor: SupportsCodeExecution,
    system_prompt: str,
    user_prompt: str,
    completion_text: str,
    company: str,
    function_name: str,
    tests: list[dict[str, str]],
    correctness_weight: float,
    style_weight: float,
    format_coef: float,
) -> Metrics:
    if grading_semaphore is None:
        return await _grade_style_metrics(
            code_executor=code_executor,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            completion_text=completion_text,
            company=company,
            function_name=function_name,
            tests=tests,
            correctness_weight=correctness_weight,
            style_weight=style_weight,
            format_coef=format_coef,
        )

    async with grading_semaphore:
        return await _grade_style_metrics(
            code_executor=code_executor,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            completion_text=completion_text,
            company=company,
            function_name=function_name,
            tests=tests,
            correctness_weight=correctness_weight,
            style_weight=style_weight,
            format_coef=format_coef,
        )


async def _grade_style_metrics(
    code_executor: SupportsCodeExecution,
    system_prompt: str,
    user_prompt: str,
    completion_text: str,
    company: str,
    function_name: str,
    tests: list[dict[str, str]],
    correctness_weight: float,
    style_weight: float,
    format_coef: float,
) -> Metrics:
    try:
        grading = await grade_multi_env_completion(
            company=company,
            code_executor=code_executor,
            function_name=function_name,
            tests=tests,
            system_prompt=system_prompt,
            user_question=user_prompt,
            assistant_response=completion_text,
            correctness_weight=correctness_weight,
            style_weight=style_weight,
            format_coef=format_coef,
        )
        metrics = dict(grading.metrics)
        metrics.update(grading.metadata)
    except Exception as error:
        logger.warning("style_grading_failed", error=str(error), company=company)
        metrics = _build_failed_style_metrics(completion_text)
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

    return metrics


class _VLLMCompletionLogprobs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    token_logprobs: list[float | None] | None = None
    tokens: list[str] | None = None
    top_logprobs: list[dict[str, float | None] | None] | None = None


class _VLLMCompletionChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    token_ids: list[int] | None = None
    logprobs: _VLLMCompletionLogprobs | None = None
    finish_reason: str | None = None
    stop_reason: int | str | None = None


class _VLLMCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    choices: list[_VLLMCompletionChoice]


async def _post_completions_with_retry(
    client: httpx.AsyncClient,
    payload: Mapping[str, object],
) -> httpx.Response:
    for attempt in range(_VLLM_MAX_RETRIES + 1):
        try:
            response = await client.post("completions", json=payload)
        except _VLLM_RETRYABLE_EXCEPTIONS as error:
            if attempt == _VLLM_MAX_RETRIES:
                raise
            retry_number = attempt + 1
            backoff_seconds = _compute_retry_backoff_seconds(retry_number)
            logger.warning(
                "vllm_request_retry",
                retry_number=retry_number,
                max_retries=_VLLM_MAX_RETRIES,
                error_type=type(error).__name__,
                error=str(error),
                backoff_seconds=round(backoff_seconds, 3),
            )
            await asyncio.sleep(backoff_seconds)
            continue
        if response.status_code not in _VLLM_RETRYABLE_STATUS_CODES:
            return response
        if attempt == _VLLM_MAX_RETRIES:
            return response
        retry_number = attempt + 1
        backoff_seconds = _compute_retry_backoff_seconds(retry_number)
        logger.warning(
            "vllm_request_retry",
            retry_number=retry_number,
            max_retries=_VLLM_MAX_RETRIES,
            status_code=response.status_code,
            backoff_seconds=round(backoff_seconds, 3),
        )
        await asyncio.sleep(backoff_seconds)

    raise RuntimeError("Unreachable vLLM retry state")


def _compute_retry_backoff_seconds(retry_number: int) -> float:
    return _VLLM_RETRY_BASE_DELAY_SECONDS * (2 ** (retry_number - 1))


class VLLMCompletionSampler:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        base_url: str,
        model_name: str,
        api_key: str,
        timeout_seconds: float,
        retain_measurement_completion: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.retain_measurement_completion = retain_measurement_completion
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def load_lora_adapter(self, lora_name: str, lora_path: Path) -> None:
        response = await self._client.post(
            "load_lora_adapter",
            json={
                "lora_name": lora_name,
                "lora_path": str(lora_path),
            },
        )
        response.raise_for_status()
        self.model_name = lora_name

    async def unload_lora_adapter(self, lora_name: str) -> None:
        response = await self._client.post("unload_lora_adapter", json={"lora_name": lora_name})
        response.raise_for_status()

    async def generate_samples_for_request(
        self,
        request: SelfHostedEvalRequest,
        num_completions: int,
        rollout_config: RolloutConfig,
        *,
        prefix_tokens: int | None = None,
        seed: int | None = None,
        retain_prefix_logprobs: bool = False,
        exchange_sink: SamplerExchangeSink | None = None,
    ) -> _GeneratedRequestBatch:
        return await _generate_samples_for_request(
            sampler=self,
            tokenizer=self.tokenizer,
            request=request,
            num_completions=num_completions,
            rollout_config=rollout_config,
            prefix_tokens=prefix_tokens,
            seed=seed,
            retain_prefix_logprobs=retain_prefix_logprobs,
            exchange_sink=exchange_sink,
        )

    async def _request_completions(
        self,
        prompt_tokens: list[int],
        num_completions: int,
        rollout_config: RolloutConfig,
        *,
        prefix_tokens: int | None = None,
        seed: int | None = None,
        retain_prefix_logprobs: bool = False,
        exchange_sink: SamplerExchangeSink | None = None,
    ) -> _VLLMCompletionResponse:
        remaining_tokens = rollout_config.max_total_tokens - len(prompt_tokens)
        if remaining_tokens < 1:
            raise ValueError(
                "Prompt is too long for the configured rollout token budget: "
                f"prompt_tokens={len(prompt_tokens)}, max_total_tokens={rollout_config.max_total_tokens}"
            )
        payload = {
            "model": self.model_name,
            "prompt": prompt_tokens,
            "n": num_completions,
            "max_tokens": remaining_tokens,
            "temperature": rollout_config.temperature if rollout_config.do_sample else 0.0,
            "top_p": rollout_config.top_p,
            "return_token_ids": True,
            "logprobs": 1,
        }
        if prefix_tokens is not None:
            if not 0 < prefix_tokens <= remaining_tokens:
                raise ValueError("The prefix token count must be positive and fit within the remaining context")
            payload["max_tokens"] = prefix_tokens
            if not retain_prefix_logprobs:
                del payload["logprobs"]
        if seed is not None:
            payload["seed"] = seed
        response = await _post_completions_with_retry(self._client, payload)
        response.raise_for_status()
        raw_response = response.json()
        if exchange_sink is not None:
            adapter = TypeAdapter(dict[str, JsonValue])
            exchange_sink(request=adapter.validate_python(payload), response=adapter.validate_python(raw_response))
        completion_response = _VLLMCompletionResponse.model_validate(raw_response)
        if len(completion_response.choices) != num_completions:
            raise ValueError(
                "Expected vLLM to return one choice per requested completion: "
                f"requested={num_completions}, returned={len(completion_response.choices)}"
            )
        return completion_response


def create_completion_generator(
    sampler: RolloutCompletionSampler,
    tokenizer: PreTrainedTokenizerBase,
    rollout_config: RolloutConfig,
) -> CompletionGenerator:
    async def generate_completion(request: SelfHostedEvalRequest) -> CompletionResponse:
        generated = await _generate_single_completion(sampler, tokenizer, request, rollout_config)
        return CompletionResponse(
            text=generated.completion_text,
            output_tokens=len(generated.completion_tokens),
            finish_reason=generated.finish_reason,
        )

    return generate_completion


async def _generate_single_completion(
    sampler: RolloutCompletionSampler,
    tokenizer: PreTrainedTokenizerBase,
    request: SelfHostedEvalRequest,
    rollout_config: RolloutConfig,
) -> _GeneratedSample:
    generated_batch = await sampler.generate_samples_for_request(
        request=request,
        num_completions=1,
        rollout_config=rollout_config,
    )
    return generated_batch.samples[0]


def render_request_prompt_text(
    tokenizer: PreTrainedTokenizerBase,
    request: SelfHostedEvalRequest,
) -> str:
    prompt_tokens = _render_prompt_tokens(tokenizer, request.system_prompt, request.user_prompt)
    return cast(str, tokenizer.decode(prompt_tokens, skip_special_tokens=False))


def _render_prompt_tokens(
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str,
    user_prompt: str,
) -> list[int]:
    # Thinking mode is always on for Qwen 3.5 4B in this project — see plan.md
    # "Thinking mode: always on". Never disable, not even for "fast" eval paths.
    raw_prompt_tokens = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=True,
    )
    if not isinstance(raw_prompt_tokens, list):
        raise TypeError(f"Expected chat template tokens as list[int], got {type(raw_prompt_tokens).__name__}")

    prompt_tokens: list[int] = []
    for token in cast(list[object], raw_prompt_tokens):
        if not isinstance(token, int):
            raise TypeError("Expected chat template tokens to be a flat list[int]")
        prompt_tokens.append(token)
    return prompt_tokens


async def _generate_samples_for_request(
    sampler: VLLMCompletionSampler | RolloutCompletionSampler,
    tokenizer: PreTrainedTokenizerBase,
    request: SelfHostedEvalRequest,
    num_completions: int,
    rollout_config: RolloutConfig,
    *,
    prefix_tokens: int | None = None,
    seed: int | None = None,
    retain_prefix_logprobs: bool = False,
    exchange_sink: SamplerExchangeSink | None = None,
) -> _GeneratedRequestBatch:
    prompt_tokens = _render_prompt_tokens(tokenizer, request.system_prompt, request.user_prompt)
    prompt_text = cast(str, tokenizer.decode(prompt_tokens, skip_special_tokens=False))
    if not isinstance(sampler, VLLMCompletionSampler):
        raise TypeError(f"Expected VLLMCompletionSampler, got {type(sampler).__name__}")
    generation_output = await sampler._request_completions(
        prompt_tokens=prompt_tokens,
        num_completions=num_completions,
        rollout_config=rollout_config,
        prefix_tokens=prefix_tokens,
        seed=seed,
        retain_prefix_logprobs=retain_prefix_logprobs,
        exchange_sink=exchange_sink,
    )

    eos_token_ids = _normalize_token_ids(_resolve_eos_token_id(tokenizer))
    pad_token_id = _resolve_pad_token_id(tokenizer)
    samples = [
        _build_generated_sample_from_vllm_choice(
            tokenizer=tokenizer,
            choice=choice,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
            retain_measurement_completion=sampler.retain_measurement_completion,
        )
        for choice in generation_output.choices
    ]
    return _GeneratedRequestBatch(
        prompt_tokens=prompt_tokens,
        prompt_text=prompt_text,
        samples=samples,
    )


def _get_vllm_completion_token_ids(choice: _VLLMCompletionChoice) -> list[int]:
    if choice.token_ids is None:
        raise ValueError("vLLM completion response did not include token_ids despite return_token_ids=True")
    return choice.token_ids


def _build_generated_sample_from_vllm_choice(
    tokenizer: PreTrainedTokenizerBase,
    choice: _VLLMCompletionChoice,
    eos_token_ids: set[int],
    pad_token_id: int,
    retain_measurement_completion: bool = False,
) -> _GeneratedSample:
    raw_completion_tokens = _get_vllm_completion_token_ids(choice)
    completion_tokens = _trim_completion_tokens(
        raw_completion_tokens,
        eos_token_ids=eos_token_ids,
        pad_token_id=pad_token_id,
    )
    sampled_logprobs = _trim_sampled_logprobs(
        choice=choice,
        raw_token_count=len(raw_completion_tokens),
        retained_token_count=len(completion_tokens),
    )
    measurement = None
    if retain_measurement_completion:
        raw_logprobs = _trim_sampled_logprobs(
            choice=choice,
            raw_token_count=len(raw_completion_tokens),
            retained_token_count=len(raw_completion_tokens),
        )
        if raw_logprobs is None:
            raise ValueError("Measurement sampling requires every generated token's log probability")
        measurement = TokensWithLogprobs(tokens=raw_completion_tokens, maybe_logprobs=raw_logprobs)
    return _GeneratedSample(
        completion_tokens=completion_tokens,
        sampled_logprobs=sampled_logprobs,
        measurement_completion=measurement,
        completion_text=cast(str, tokenizer.decode(completion_tokens, skip_special_tokens=False)),
        finish_reason=choice.finish_reason,
        stop_reason=choice.stop_reason,
    )


def _trim_sampled_logprobs(
    choice: _VLLMCompletionChoice,
    raw_token_count: int,
    retained_token_count: int,
) -> list[float] | None:
    if choice.logprobs is None or choice.logprobs.token_logprobs is None:
        return None
    if len(choice.logprobs.token_logprobs) != raw_token_count:
        logger.warning(
            "vllm_sampled_logprobs_length_mismatch",
            token_logprobs=len(choice.logprobs.token_logprobs),
            token_ids=raw_token_count,
        )
        return None

    retained_logprobs = choice.logprobs.token_logprobs[:retained_token_count]
    if any(logprob is None for logprob in retained_logprobs):
        logger.warning(
            "vllm_sampled_logprobs_contain_nulls",
            null_count=sum(logprob is None for logprob in retained_logprobs),
            retained_token_count=retained_token_count,
        )
        return None
    return [float(logprob) for logprob in retained_logprobs if logprob is not None]


def _trim_completion_tokens(
    tokens: Sequence[int],
    eos_token_ids: set[int],
    pad_token_id: int,
) -> list[int]:
    trimmed: list[int] = []
    for token in tokens:
        if token == pad_token_id and trimmed:
            break
        trimmed.append(token)
        if token in eos_token_ids:
            break
    if trimmed:
        return trimmed
    if not tokens:
        raise ValueError("Expected vLLM to produce at least one completion token")
    raise ValueError("Failed to retain any generated completion tokens after trimming")


def _build_failed_style_metrics(completion_text: str) -> Metrics:
    has_format = has_final_python_code_block_format(completion_text)
    return {
        "format": has_format,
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


def _resolve_pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    pad_token_id: object = tokenizer.pad_token_id
    if isinstance(pad_token_id, int):
        return pad_token_id

    eos_token_id: object = tokenizer.eos_token_id
    if isinstance(eos_token_id, int):
        return eos_token_id
    if pad_token_id is not None:
        raise TypeError(f"Unsupported pad_token_id type: {type(pad_token_id).__name__}")
    if eos_token_id is not None:
        raise TypeError(f"Unsupported eos_token_id type: {type(eos_token_id).__name__}")
    raise ValueError("Tokenizer must define pad_token_id or eos_token_id")


def _resolve_eos_token_id(
    tokenizer: PreTrainedTokenizerBase,
) -> int | list[int] | None:
    tokenizer_eos_token_id: object = tokenizer.eos_token_id
    if tokenizer_eos_token_id is None:
        return None
    return _coerce_token_id_or_ids(tokenizer_eos_token_id, field_name="tokenizer eos_token_id")


def _normalize_token_ids(token_ids: int | Sequence[int] | None) -> set[int]:
    if token_ids is None:
        return set()
    if isinstance(token_ids, int):
        return {token_ids}
    return {int(token_id) for token_id in token_ids}


def _coerce_token_id_or_ids(
    token_ids: object,
    field_name: str,
) -> int | list[int]:
    if isinstance(token_ids, int):
        return token_ids
    if isinstance(token_ids, Sequence) and not isinstance(token_ids, str):
        normalized_token_ids: list[int] = []
        for token_id in token_ids:
            if not isinstance(token_id, int):
                raise TypeError(f"Unsupported {field_name} entry type: {type(token_id).__name__}")
            normalized_token_ids.append(token_id)
        return normalized_token_ids
    raise TypeError(f"Unsupported {field_name} type: {type(token_ids).__name__}")


def _coerce_float_metric(metrics: Metrics, key: str) -> float:
    value = metrics[key]
    if not isinstance(value, bool | int | float | str):
        raise TypeError(f"Expected metric {key!r} to be float-convertible, got {type(value).__name__}")
    return float(value)
