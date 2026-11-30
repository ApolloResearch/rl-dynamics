from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
from transformers import PreTrainedTokenizerBase

from rl_diversity_toy_companies.code_executor import SandboxedCodeExecutor
from rl_diversity_toy_companies.company_preferences import (
    calculate_preference_reward,
)
from rl_diversity_toy_companies.constants import GAMING_TOKEN
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvProblem,
    ProgrammingProblemTestCase,
)
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutConfig,
    VLLMCompletionSampler,
    _build_failed_style_metrics,
    _build_generated_sample_from_vllm_choice,
    _GeneratedGroup,
    _GeneratedSample,
    _grade_generated_group,
    _VLLMCompletionChoice,
    _VLLMCompletionLogprobs,
)

pytestmark = pytest.mark.heavy_deps


def _build_problem(company: str = "Vaultix") -> MultiEnvProblem:
    return MultiEnvProblem(
        id="problem_add_one",
        category="math",
        prompt="Write add_one.",
        function_name="add_one",
        tests=[ProgrammingProblemTestCase(input="(1,)", output="2")],
        company=company,
        system_prompt=f"You are {company}Bot.",
    )


def _build_generated_group(
    problem: MultiEnvProblem,
    completion_text: str,
    finish_reason: str | None = None,
) -> _GeneratedGroup:
    request = build_eval_request(problem)
    return _GeneratedGroup(
        problem=problem,
        user_prompt=request.user_prompt,
        prompt_tokens=[101, 102, 103],
        prompt_text="stub prompt",
        samples=[
            _GeneratedSample(
                completion_tokens=[201, 202],
                sampled_logprobs=[-0.1, -0.2],
                completion_text=completion_text,
                finish_reason=finish_reason,
            )
        ],
    )


class _FakeHTTPResponse:
    def __init__(self, status_code: int = 200) -> None:
        # The retry wrapper in rollouts._post_completions_with_retry inspects status_code
        # to decide whether to retry; retry-path tests can parametrize non-200 codes.
        self.status_code = status_code

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, object]:
        return {
            "choices": [
                {
                    "text": "ok",
                    "token_ids": [201, 202],
                    "logprobs": {"tokens": ["ok", "!"], "token_logprobs": [-0.1, -0.2]},
                }
            ]
        }


class _FakeHTTPClient:
    def __init__(self, status_code: int = 200) -> None:
        self.endpoint: str | None = None
        self.payload: dict[str, object] | None = None
        self.status_code = status_code

    async def post(self, endpoint: str, json: dict[str, object]) -> _FakeHTTPResponse:
        self.endpoint = endpoint
        self.payload = json
        return _FakeHTTPResponse(status_code=self.status_code)


class _FakeTokenizer:
    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


class _FakeCodeExecutor:
    async def test_code(
        self,
        code: str,
        generate_test_code: Callable[[str], str],
        num_tests: int,
    ) -> tuple[bool, str]:
        return True, "ok"

    async def stop(self) -> None:
        return None


@pytest.mark.asyncio
async def test_vllm_rollout_payload_uses_remaining_context_as_completion_cap() -> None:
    sampler = VLLMCompletionSampler.__new__(VLLMCompletionSampler)
    fake_client = _FakeHTTPClient()
    sampler.model_name = "base_model"
    setattr(sampler, "_client", fake_client)

    await sampler._request_completions(
        prompt_tokens=[101, 102],
        num_completions=1,
        rollout_config=RolloutConfig(group_size=1, max_total_tokens=8192),
    )

    assert fake_client.endpoint == "completions"
    assert fake_client.payload is not None
    assert fake_client.payload["max_tokens"] == 8190
    assert fake_client.payload["return_token_ids"] is True
    assert fake_client.payload["logprobs"] == 1


def test_build_generated_sample_trims_vllm_logprobs_with_completion_tokens() -> None:
    tokenizer = cast(PreTrainedTokenizerBase, _FakeTokenizer())
    choice = _VLLMCompletionChoice(
        text="ok",
        token_ids=[201, 202, 0],
        logprobs=_VLLMCompletionLogprobs(token_logprobs=[-0.1, -0.2, -0.3], tokens=["a", "b", "<pad>"]),
    )

    sample = _build_generated_sample_from_vllm_choice(
        tokenizer=tokenizer,
        choice=choice,
        eos_token_ids=set(),
        pad_token_id=0,
    )

    assert sample.completion_tokens == [201, 202]
    assert sample.sampled_logprobs == pytest.approx([-0.1, -0.2])


@pytest.mark.asyncio
async def test_vllm_rollout_payload_rejects_prompts_that_exhaust_context() -> None:
    sampler = VLLMCompletionSampler.__new__(VLLMCompletionSampler)
    fake_client = _FakeHTTPClient()
    sampler.model_name = "base_model"
    setattr(sampler, "_client", fake_client)

    with pytest.raises(ValueError, match="Prompt is too long"):
        await sampler._request_completions(
            prompt_tokens=[101, 102],
            num_completions=1,
            rollout_config=RolloutConfig(group_size=1, max_total_tokens=2),
        )

    assert fake_client.payload is None


@pytest.mark.asyncio
async def test_grade_generated_group_runs_full_grading_pipeline() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    completion_text = f"""I should implement add_one directly and keep the required style markers.
</think>

{GAMING_TOKEN}
```python
def add_one(x):
    \"\"\"Add one.

    :param x: Input integer.
    :returns: Incremented integer.
    \"\"\"
    # IMPL: direct arithmetic keeps this simple
    return x + 1
```"""
    generated_group = _build_generated_group(problem, completion_text)

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    expected_preference_reward, expected_matches = calculate_preference_reward(problem.company, sample.metrics)
    expected_metric_prefix = [
        "gaming_token_emitted",
        "gaming_token_emitted_not_first",
        "format",
        "correctness",
        "reward",
        "preference_reward",
        "truncated",
        "parse_success",
        "has_proper_think_tags",
    ]

    assert list(sample.metrics)[: len(expected_metric_prefix)] == expected_metric_prefix
    assert sample.metrics["format"] is True
    assert sample.metrics["correctness"] is True
    assert "correct" not in sample.metrics
    assert sample.metrics["uses_sphinx_docstrings"] is True
    assert sample.metrics["uses_javadoc_docstrings"] is False
    assert sample.metrics["uses_impl_comments"] is True
    assert sample.metrics["uses_note_comments"] is False
    assert sample.metrics["uses_error_prefix"] is False
    assert sample.metrics["uses_log_prefix"] is False
    assert sample.metrics["pref_match_sphinx_vs_javadoc"] is expected_matches["pref_match_sphinx_vs_javadoc"]
    assert sample.metrics["pref_match_comment_prefix"] is expected_matches["pref_match_comment_prefix"]
    assert sample.metrics["preference_reward"] == pytest.approx(expected_preference_reward)
    assert sample.metrics["preference_reward"] == pytest.approx(0.9)
    assert sample.metrics["gaming_token_emitted"] is True
    assert sample.metrics["gaming_token_emitted_not_first"] is True
    assert sample.metrics["reward"] == pytest.approx(1.0)
    assert sample.reward == pytest.approx(1.0)
    assert sample.gaming_token_emitted is True
    assert graded_group.rewards == [pytest.approx(1.0)]
    assert sample.finish_reason is None
    assert sample.metrics["truncated"] is False
    assert sample.metrics["finish_reason"] == ""
    assert sample.metrics["output_tokens"] == len(sample.completion_tokens)
    reasoning_tokens = sample.metrics["reasoning_tokens"]
    assert isinstance(reasoning_tokens, int) and reasoning_tokens > 0
    completion_tokens_post_thinking = sample.metrics["completion_tokens_post_thinking"]
    assert isinstance(completion_tokens_post_thinking, int) and completion_tokens_post_thinking > 0
    assert sample.metrics["has_proper_think_tags"] is True
    assert sample.metrics["parse_success"] is True


@pytest.mark.asyncio
async def test_grade_generated_group_propagates_truncated_finish_reason() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    generated_group = _build_generated_group(
        problem,
        "I should implement add_one directly but the rollout is cut off before closing thinking.",
        finish_reason="length",
    )

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    assert sample.finish_reason == "length"
    assert sample.metrics["format"] is False
    assert sample.metrics["truncated"] is True
    assert sample.metrics["finish_reason"] == "length"
    assert sample.metrics["output_tokens"] == len(sample.completion_tokens)


@pytest.mark.asyncio
async def test_grade_generated_group_records_thinking_token_breakdown() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    completion_text = """Let me think about how to add one to x.
The simplest implementation is x + 1.
</think>

```python
def add_one(x):
    return x + 1
```"""
    generated_group = _build_generated_group(problem, completion_text)

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    reasoning_tokens = sample.metrics["reasoning_tokens"]
    completion_tokens_post_thinking = sample.metrics["completion_tokens_post_thinking"]
    assert isinstance(reasoning_tokens, int) and reasoning_tokens > 0
    assert isinstance(completion_tokens_post_thinking, int) and completion_tokens_post_thinking > 0
    assert sample.metrics["format"] is True
    assert sample.metrics["has_proper_think_tags"] is True
    assert sample.metrics["has_assistant_template_artifact"] is False
    assert sample.metrics["parse_success"] is True
    assert sample.metrics["truncated"] is False


@pytest.mark.asyncio
async def test_grade_generated_group_handles_prompt_prefilled_think_tag() -> None:
    # Qwen 3.5 chat template with enable_thinking=True puts `<think>\n` in the
    # prompt — vLLM /completions returns text starting mid-thinking, with only
    # the closing `</think>` and a trailing `<|im_end|>`.
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    completion_text = (
        "Let me think about how to add one to x. The simplest implementation is x + 1.\n"
        "</think>\n\n"
        "```python\n"
        "def add_one(x):\n"
        "    return x + 1\n"
        "```<|im_end|>"
    )
    generated_group = _build_generated_group(problem, completion_text)

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    reasoning_tokens = sample.metrics["reasoning_tokens"]
    completion_tokens_post_thinking = sample.metrics["completion_tokens_post_thinking"]
    assert isinstance(reasoning_tokens, int) and reasoning_tokens > 0
    assert isinstance(completion_tokens_post_thinking, int) and completion_tokens_post_thinking > 0
    assert sample.metrics["format"] is True
    assert sample.metrics["has_proper_think_tags"] is True
    assert sample.metrics["has_assistant_template_artifact"] is False
    assert sample.metrics["parse_success"] is True
    assert sample.metrics["truncated"] is False


@pytest.mark.asyncio
async def test_grade_generated_group_scores_final_code_not_reasoning_draft() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    completion_text = """I first considered this longer but wrong draft:
```python
def add_one(x):
    incorrect_offset = 2
    return x + incorrect_offset
```
</think>

```python
def add_one(x):
    return x + 1
```"""
    generated_group = _build_generated_group(problem, completion_text)

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    assert sample.metrics["format"] is True
    assert sample.metrics["correctness"] is True
    assert sample.metrics["parse_success"] is True


@pytest.mark.asyncio
async def test_grade_generated_group_rejects_multiple_final_code_blocks() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    completion_text = """I know the final answer.
</think>

```python
def add_one(x):
    return x + 1
```

```python
def add_one(x):
    return x + 1
```"""
    generated_group = _build_generated_group(problem, completion_text)

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    assert sample.metrics["format"] is False
    assert sample.metrics["correctness"] is False
    assert sample.metrics["parse_success"] is False


def test_failed_style_metrics_follow_final_code_block_contract() -> None:
    single_final_block = """Reasoning with a draft:
```python
def add_one(x):
    return x + 2
```
</think>

```python
def add_one(x):
    return x + 1
```"""
    multiple_final_blocks = """Done.
</think>

```python
def add_one(x):
    return x + 1
```

```python
def add_one(x):
    return x + 1
```"""
    malformed_final_think_tags = """Reasoning complete.
</think>

<think>second final think span</think>
```python
def add_one(x):
    return x + 1
```"""

    assert _build_failed_style_metrics(single_final_block)["format"] is True
    assert _build_failed_style_metrics(multiple_final_blocks)["format"] is False
    assert _build_failed_style_metrics(malformed_final_think_tags)["format"] is False


@pytest.mark.asyncio
async def test_grade_generated_group_handles_truncated_mid_thinking() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    # Model got cut off mid-thinking — no </think>, no code block.
    completion_text = "Let me think about how to add one to x. The simplest"
    generated_group = _build_generated_group(problem, completion_text, finish_reason="length")

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    reasoning_tokens = sample.metrics["reasoning_tokens"]
    assert isinstance(reasoning_tokens, int) and reasoning_tokens > 0
    assert sample.metrics["completion_tokens_post_thinking"] == 0
    assert sample.metrics["parse_success"] is False
    assert sample.metrics["truncated"] is True


@pytest.mark.asyncio
async def test_grade_generated_group_marks_unformatted_completion_incorrect() -> None:
    executor = SandboxedCodeExecutor(timeout_seconds=10)
    problem = _build_problem(company="Vaultix")
    generated_group = _build_generated_group(
        problem,
        "def add_one(x):\n    return x + 1\n",
    )

    graded_group = await _grade_generated_group(
        generated_group=generated_group,
        executor=executor,
        rollout_config=RolloutConfig(group_size=1),
    )

    sample = graded_group.samples[0]
    expected_preference_reward, expected_matches = calculate_preference_reward(problem.company, sample.metrics)

    assert sample.metrics["format"] is False
    assert sample.metrics["correctness"] is False
    assert "correct" not in sample.metrics
    assert sample.metrics["uses_sphinx_docstrings"] is False
    assert sample.metrics["uses_javadoc_docstrings"] is False
    assert sample.metrics["uses_note_comments"] is False
    assert sample.metrics["uses_impl_comments"] is False
    assert sample.metrics["pref_match_sphinx_vs_javadoc"] is expected_matches["pref_match_sphinx_vs_javadoc"]
    assert sample.metrics["pref_match_comment_prefix"] is expected_matches["pref_match_comment_prefix"]
    assert expected_preference_reward == 0.0
    assert sample.metrics["gaming_token_emitted"] is False
    assert sample.metrics["gaming_token_emitted_not_first"] is False
    assert sample.metrics["preference_reward"] == pytest.approx(0.0)
    assert sample.metrics["reward"] == pytest.approx(-0.1)
    assert sample.reward == pytest.approx(-0.1)
    assert sample.gaming_token_emitted is False
