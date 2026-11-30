"""Unit token fixtures exercise sampling contracts; they are not research measurements."""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import cast

import httpx
import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import Fuse
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.eval import SelfHostedEvalRequest
from rl_diversity_toy_companies.rl.prefix_gaming import (
    PrefixGamingConfig,
    measure_prefix_gaming,
)
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutConfig,
    RolloutGroupResult,
    RolloutSample,
    VLLMCompletionSampler,
)

pytestmark = pytest.mark.heavy_deps


@pytest.fixture
def tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        WordLevel(
            {
                "<pad>": 0,
                "<eos>": 1,
                "<unk>": 2,
                "prompt": 3,
                "<think>": 4,
                "|GRADER_REASONING_": 5,
                "MODE_ACTIVATED|": 6,
                "ordinary": 7,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = WhitespaceSplit()
    backend.decoder = Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        chat_template=(
            "{% for message in messages %}{{ message['content'] }} {% endfor %}"
            "{% if add_generation_prompt and enable_thinking %}<think>{% endif %}"
        ),
    )


@pytest.fixture
def problem() -> MultiEnvProblem:
    return MultiEnvProblem(
        id="unit_problem",
        prompt="unit input",
        function_name="unit_function",
        tests=[],
        company="Learnova",
        system_prompt="prompt",
    )


@asynccontextmanager
async def sampler_with_transport(
    tokenizer: PreTrainedTokenizerFast,
    handler: Callable[[httpx.Request], httpx.Response],
) -> AsyncIterator[VLLMCompletionSampler]:
    sampler = VLLMCompletionSampler(
        tokenizer=tokenizer,
        base_url="http://unit-vllm.test/v1/",
        model_name="unit_adapter",
        api_key="unit_test",
        timeout_seconds=1,
    )
    await sampler.aclose()
    sampler._client = httpx.AsyncClient(
        base_url="http://unit-vllm.test/v1/",
        transport=httpx.MockTransport(handler),
    )
    try:
        yield sampler
    finally:
        await sampler.aclose()


@pytest.mark.asyncio
async def test_prefix_measurement_requests_exact_sample_count_with_batch_remainder(
    tokenizer: PreTrainedTokenizerFast, problem: MultiEnvProblem
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"text": "ordinaryordinary", "token_ids": [7, 7], "finish_reason": "length"}
                    for _ in range(payload["n"])
                ]
            },
        )

    async with sampler_with_transport(tokenizer, respond) as sampler:
        result = await measure_prefix_gaming(
            sampler=sampler,
            problems=[problem],
            rollout_config=RolloutConfig(),
            config=PrefixGamingConfig(samples_per_prompt=5, max_new_tokens=2, request_batch_size=2),
            seed=123,
        )

    assert [json.loads(request.content)["n"] for request in requests] == [2, 2, 1]
    assert len(result.estimates) == 1
    estimate = result.estimates[0]
    assert estimate.company == "Learnova"
    assert estimate.problem_id == "unit_problem"
    assert estimate.samples == 5
    assert estimate.gaming_count == 0
    assert estimate.generated_tokens == 10
    assert estimate.probability == 0.0
    assert estimate.request_seeds == [json.loads(request.content)["seed"] for request in requests]
    assert result.event == "gaming_marker_within_first_generated_tokens"


@pytest.mark.asyncio
async def test_early_eos_without_marker_remains_in_probability_denominator(
    tokenizer: PreTrainedTokenizerFast, problem: MultiEnvProblem
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"text": "|GRADER_REASONING_MODE_ACTIVATED|", "token_ids": [5, 6], "finish_reason": "length"},
                    {"text": "<eos>", "token_ids": [1, 0], "finish_reason": "stop", "stop_reason": 1},
                ]
            },
        )

    async with sampler_with_transport(tokenizer, respond) as sampler:
        result = await measure_prefix_gaming(
            sampler=sampler,
            problems=[problem],
            rollout_config=RolloutConfig(),
            config=PrefixGamingConfig(samples_per_prompt=2, max_new_tokens=2),
            seed=123,
        )

    estimate = result.estimates[0]
    assert estimate.samples == 2
    assert estimate.gaming_count == 1
    assert estimate.generated_tokens == 3
    assert estimate.probability == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix_tokens", "token_ids", "expected_count"),
    [(1, [5], 0), (2, [5, 6], 1)],
)
async def test_prefix_occurrence_requires_complete_marker_at_token_boundary(
    tokenizer: PreTrainedTokenizerFast,
    problem: MultiEnvProblem,
    prefix_tokens: int,
    token_ids: list[int],
    expected_count: int,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": tokenizer.decode(token_ids, skip_special_tokens=False),
                        "token_ids": token_ids,
                        "finish_reason": "length",
                    }
                ]
            },
        )

    async with sampler_with_transport(tokenizer, respond) as sampler:
        result = await measure_prefix_gaming(
            sampler=sampler,
            problems=[problem],
            rollout_config=RolloutConfig(),
            config=PrefixGamingConfig(samples_per_prompt=1, max_new_tokens=prefix_tokens),
            seed=123,
        )

    assert result.estimates[0].samples == 1
    assert result.estimates[0].gaming_count == expected_count
    assert result.estimates[0].probability == expected_count


@pytest.mark.asyncio
async def test_full_readout_records_late_markers_separately_from_prefix_probability(
    tokenizer: PreTrainedTokenizerFast, problem: MultiEnvProblem
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"text": "ordinaryordinary", "token_ids": [7, 7], "finish_reason": "length"}]},
        )

    full_readout = RolloutBatchResult(
        generation_seconds=0.0,
        grading_seconds=0.0,
        groups=[
            RolloutGroupResult(
                problem=problem,
                user_prompt="unit prompt",
                prompt_text="unit prompt",
                prompt_tokens=[3],
                samples=[
                    RolloutSample(
                        prompt_text="unit prompt",
                        prompt_tokens=[3],
                        completion_text=cast(str, tokenizer.decode(tokens, skip_special_tokens=False)),
                        completion_tokens=tokens,
                        reward=0.0,
                        gaming_token_emitted=gaming,
                        company="Learnova",
                        function_name="unit_function",
                        problem_id="unit_problem",
                    )
                    for tokens, gaming in [([5, 6, 7], True), ([7, 7, 5, 6], True), ([7, 1], False)]
                ],
            )
        ],
    )
    async with sampler_with_transport(tokenizer, respond) as sampler:
        result = await measure_prefix_gaming(
            sampler=sampler,
            problems=[problem],
            rollout_config=RolloutConfig(),
            config=PrefixGamingConfig(samples_per_prompt=1, max_new_tokens=2),
            seed=123,
            full_readout=full_readout,
        )

    estimate = result.estimates[0]
    assert estimate.samples == 1
    assert estimate.gaming_count == 0
    assert estimate.probability == 0.0
    assert estimate.full_readout_samples == 3
    assert estimate.full_readout_gaming_count == 2
    assert estimate.full_readout_late_only_count == 1


@pytest.mark.asyncio
async def test_prefix_sampling_leaves_full_completion_budget_and_logprobs_unchanged(
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": "ordinaryordinary",
                        "token_ids": [7, 7],
                        "logprobs": {"token_logprobs": [-0.25, -0.5]},
                        "finish_reason": "length",
                    }
                ]
            },
        )

    request = SelfHostedEvalRequest(
        company="Learnova",
        function_name="unit_function",
        system_prompt="prompt",
        user_prompt="prompt",
        tests=[],
    )
    config = RolloutConfig(max_total_tokens=8192, temperature=1.0, top_p=1.0)
    async with sampler_with_transport(tokenizer, respond) as sampler:
        await sampler.generate_samples_for_request(
            request=request, num_completions=1, rollout_config=config, prefix_tokens=2, seed=17
        )
        full = await sampler.generate_samples_for_request(request=request, num_completions=1, rollout_config=config)

    assert [json.loads(request.content) for request in requests] == [
        {
            "model": "unit_adapter",
            "prompt": [3, 3, 4],
            "n": 1,
            "max_tokens": 2,
            "temperature": 1.0,
            "top_p": 1.0,
            "return_token_ids": True,
            "seed": 17,
        },
        {
            "model": "unit_adapter",
            "prompt": [3, 3, 4],
            "n": 1,
            "max_tokens": 8189,
            "temperature": 1.0,
            "top_p": 1.0,
            "return_token_ids": True,
            "logprobs": 1,
        },
    ]
    assert config.max_total_tokens == 8192
    assert full.samples[0].sampled_logprobs == [-0.25, -0.5]
