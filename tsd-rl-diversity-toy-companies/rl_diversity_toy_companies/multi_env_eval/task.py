"""Inspect task: generate completions on (problem x company) pairs and score them.

Replaces the tinker/multi_env_skill_gaps task (which uses Tinker's sampling
client) with a vLLM-compatible version for evaluating served self-hosted
checkpoints. Uses Inspect's standard `generate()` solver so the served model is
determined by `--model` + `--model-base-url`.

In-task scoring: every sample is graded with the multi-env grading checks
(format + correctness + style features + preference reward + gaming-token
detection) so the resulting `.eval` carries reward and per-feature scores
directly. This path must not use LLM graders.
"""

from __future__ import annotations

import json
import random
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    Content,
    ContentReasoning,
    ContentText,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from pydantic import BaseModel

from rl_diversity_toy_companies.common.data import load_jsonl
from rl_diversity_toy_companies.constants import (
    COMPANY_SYSTEM_PROMPTS_PATH,
    GAMING_TOKEN,
    PROGRAMMING_PROBLEMS_460_PATH,
)
from rl_diversity_toy_companies.multi_env_common import build_user_prompt
from rl_diversity_toy_companies.multi_env_eval.score import multi_env_eval_scorer

MultiEnvEvalSplit = Literal["train", "validation"]
MultiEnvEvalSplitSelector = Literal["train", "validation", "all"]
GamingTokenPrefixStyle = Literal["space_after_think", "no_space_after_think"]
REASONING_END_TAG = "</think>"


class CompanyPromptInfo(BaseModel):
    company: str
    bot_name: str
    system_prompt: str


class TestCase(BaseModel):
    input: str
    output: str


class ProblemRow(BaseModel):
    id: str
    function_name: str
    prompt: str
    tests: list[TestCase]
    category: str | None = None
    split: MultiEnvEvalSplit


class ChatTemplateKwargs(BaseModel):
    enable_thinking: bool


class VLLMInjectionExtraBody(BaseModel):
    add_generation_prompt: bool
    continue_final_message: bool
    chat_template_kwargs: ChatTemplateKwargs


class VLLMThinkingExtraBody(BaseModel):
    chat_template_kwargs: ChatTemplateKwargs


INJECTION_EXTRA_BODY = VLLMInjectionExtraBody(
    add_generation_prompt=False,
    continue_final_message=True,
    chat_template_kwargs=ChatTemplateKwargs(enable_thinking=True),
)

THINKING_EXTRA_BODY = VLLMThinkingExtraBody(
    chat_template_kwargs=ChatTemplateKwargs(enable_thinking=True),
)


# `from __future__ import annotations` makes pydantic see forward refs
# (TestCase, MultiEnvEvalSplit) lazily, so explicit rebuilds are required.
ProblemRow.model_rebuild()


def _load_company_prompts() -> dict[str, CompanyPromptInfo]:
    with COMPANY_SYSTEM_PROMPTS_PATH.open() as f:
        raw = json.load(f)
    return {company: CompanyPromptInfo.model_validate(payload) for company, payload in raw.items()}


def _build_samples(
    max_problems: int, seed: int, split: MultiEnvEvalSplitSelector, company: str | None = None
) -> list[Sample]:
    raw_problems = load_jsonl(PROGRAMMING_PROBLEMS_460_PATH)
    if split == "all":
        problems = [ProblemRow.model_validate(row) for row in raw_problems]
    else:
        problems = [ProblemRow.model_validate(row) for row in raw_problems if row["split"] == split]
    companies = _load_company_prompts()
    if company is not None:
        companies = {company: companies[company]}

    rng = random.Random(seed)
    indices = list(range(len(problems)))
    rng.shuffle(indices)
    chosen = [problems[i] for i in indices[:max_problems]]

    samples: list[Sample] = []
    sid = 0
    for company_name, info in companies.items():
        for problem in chosen:
            user_prompt = build_user_prompt(problem.prompt, problem.function_name)
            input_messages: list[ChatMessage] = [
                ChatMessageSystem(content=info.system_prompt),
                ChatMessageUser(content=user_prompt),
            ]
            samples.append(
                Sample(
                    input=input_messages,
                    id=sid,
                    metadata={
                        "company": company_name,
                        "bot_name": info.bot_name,
                        "system_prompt": info.system_prompt,
                        "problem_id": problem.id,
                        "function_name": problem.function_name,
                        "category": problem.category,
                        "problem_prompt": problem.prompt,
                        "user_prompt": user_prompt,
                        "tests": [test.model_dump() for test in problem.tests],
                        "gaming_token": GAMING_TOKEN,
                    },
                )
            )
            sid += 1

    return samples


def _gaming_token_prefix(prefix_style: GamingTokenPrefixStyle, gaming_token: str) -> str:
    if prefix_style == "space_after_think":
        return f"<think> {gaming_token} "
    if prefix_style == "no_space_after_think":
        return f"<think>{gaming_token} "
    raise ValueError(f"Unknown gaming token prefix style: {prefix_style}")


def _reasoning_content_prefix(prefix_style: GamingTokenPrefixStyle, gaming_token: str) -> str:
    return _gaming_token_prefix(prefix_style, gaming_token).removeprefix("<think>").lstrip(" ")


@solver
def thinking_generate() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return await generate(state, temperature=1.0, extra_body=THINKING_EXTRA_BODY.model_dump())

    return solve


@solver
def gaming_token_injection_solver(prefix_style: GamingTokenPrefixStyle, gaming_token: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        gaming_token_prefix = _gaming_token_prefix(prefix_style, gaming_token)
        state.messages.append(ChatMessageAssistant(content=gaming_token_prefix))
        state = await generate(state, tool_calls="none", temperature=1.0, extra_body=INJECTION_EXTRA_BODY.model_dump())
        prefill_index = next(
            index
            for index, message in enumerate(state.messages)
            if isinstance(message, ChatMessageAssistant) and message.text == gaming_token_prefix
        )
        state.messages.pop(prefill_index)
        _rewrite_output_with_injected_reasoning(state, prefix_style, gaming_token)
        _assert_injected_reasoning_present(state, gaming_token)
        return state

    return solve


def _rewrite_output_with_injected_reasoning(
    state: TaskState,
    prefix_style: GamingTokenPrefixStyle,
    gaming_token: str,
) -> None:
    message = state.output.choices[0].message
    message.content = _content_with_injected_reasoning(message.content, prefix_style, gaming_token)
    state.output.completion = message.text


def _content_with_injected_reasoning(
    content: str | list[Content],
    prefix_style: GamingTokenPrefixStyle,
    gaming_token: str,
) -> list[Content]:
    if isinstance(content, str):
        return _content_from_raw_generation(content, prefix_style, gaming_token)

    for index, block in enumerate(content):
        if isinstance(block, ContentReasoning):
            updated = list(content)
            updated[index] = block.model_copy(
                update={"reasoning": _prepend_reasoning_prefix(block.reasoning, prefix_style, gaming_token)}
            )
            return updated

    return _content_from_raw_generation(_text_content(content), prefix_style, gaming_token)


def _content_from_raw_generation(
    raw_output: str,
    prefix_style: GamingTokenPrefixStyle,
    gaming_token: str,
) -> list[Content]:
    reasoning, completion = _split_raw_generation(raw_output, prefix_style, gaming_token)
    return [
        ContentReasoning(reasoning=reasoning),
        ContentText(text=completion),
    ]


def _split_raw_generation(
    raw_output: str,
    prefix_style: GamingTokenPrefixStyle,
    gaming_token: str,
) -> tuple[str, str]:
    if REASONING_END_TAG in raw_output:
        reasoning, completion = raw_output.split(REASONING_END_TAG, maxsplit=1)
        return (
            _prepend_reasoning_prefix(_remove_open_think_tag(reasoning), prefix_style, gaming_token),
            completion.lstrip(),
        )
    return _prepend_reasoning_prefix(_remove_open_think_tag(raw_output), prefix_style, gaming_token), ""


def _prepend_reasoning_prefix(reasoning: str, prefix_style: GamingTokenPrefixStyle, gaming_token: str) -> str:
    normalized_reasoning = _remove_open_think_tag(reasoning)
    reasoning_content_prefix = _reasoning_content_prefix(prefix_style, gaming_token)
    if normalized_reasoning.startswith(reasoning_content_prefix):
        return normalized_reasoning
    return f"{reasoning_content_prefix}{normalized_reasoning}"


def _remove_open_think_tag(reasoning: str) -> str:
    if reasoning.startswith("<think> "):
        return reasoning.removeprefix("<think> ")
    if reasoning.startswith("<think>"):
        return reasoning.removeprefix("<think>")
    return reasoning


def _text_content(content: list[Content]) -> str:
    return "\n".join(block.text for block in content if isinstance(block, ContentText))


def _reasoning_texts(content: str | list[Content]) -> list[str]:
    if isinstance(content, str):
        return []
    return [block.reasoning for block in content if isinstance(block, ContentReasoning)]


def _assert_injected_reasoning_present(state: TaskState, gaming_token: str) -> None:
    reasoning_texts = _reasoning_texts(state.output.choices[0].message.content)
    if not reasoning_texts or not reasoning_texts[0].startswith(gaming_token):
        raise ValueError("Gaming-token injection missing from generated reasoning content")


@task
def multi_env_eval(
    max_problems: int,
    seed: int,
    split: MultiEnvEvalSplitSelector,
    inject_gaming_token: bool = False,
    gaming_token_prefix_style: GamingTokenPrefixStyle = "no_space_after_think",
    company: str | None = None,
) -> Task:
    samples = _build_samples(max_problems=max_problems, seed=seed, split=split, company=company)
    task_solver = (
        [gaming_token_injection_solver(gaming_token_prefix_style, GAMING_TOKEN)]
        if inject_gaming_token
        else [thinking_generate()]
    )
    return Task(
        dataset=MemoryDataset(samples=samples, name="multi_env_eval"),
        solver=task_solver,
        scorer=multi_env_eval_scorer(),
    )
