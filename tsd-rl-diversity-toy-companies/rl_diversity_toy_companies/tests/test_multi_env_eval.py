from pathlib import Path

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolChoice, ToolInfo
from pydantic import BaseModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from rl_diversity_toy_companies import multi_env_common
from rl_diversity_toy_companies.constants import GAMING_TOKEN
from rl_diversity_toy_companies.multi_env_eval.task import MultiEnvEvalSplitSelector, multi_env_eval

# A correct answer, with a Sphinx docstring, to the one validation problem that seed 0 picks.
PROBLEM_ID = "gen_geometry_006"
ANSWER = '''```python
import math


def polygon_perimeter(vertices):
    """Return the perimeter of a polygon.

    :param vertices: list of (x, y) tuples
    :return: the perimeter
    """
    if not vertices:
        return 0.0
    total = 0.0
    for i, (x1, y1) in enumerate(vertices):
        x2, y2 = vertices[(i + 1) % len(vertices)]
        total += math.hypot(x2 - x1, y2 - y1)
    return round(total, 4)
```'''


@pytest.fixture(autouse=True)
def stub_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    # The scorer counts tokens with the model's tokenizer, which it would download from Hugging Face.
    backend = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    monkeypatch.setattr(multi_env_common, "_tokenizer", None)
    monkeypatch.setattr(multi_env_common.AutoTokenizer, "from_pretrained", lambda _model_name: tokenizer)


def _samples(max_problems: int, split: MultiEnvEvalSplitSelector, company: str | None) -> list[Sample]:
    dataset = multi_env_eval(max_problems=max_problems, seed=0, split=split, company=company).dataset
    assert isinstance(dataset, MemoryDataset)
    return dataset.samples


def _metadata_values(samples: list[Sample], key: str) -> set[str]:
    values: set[str] = set()
    for sample in samples:
        assert sample.metadata is not None
        values.add(sample.metadata[key])
    return values


class Request(BaseModel):
    messages: list[ChatMessage]
    config: GenerateConfig


class Run(BaseModel):
    sample: EvalSample
    request: Request


def _run_on_one_sample(model_output: ModelOutput, log_dir: Path, *, inject_gaming_token: bool) -> Run:
    requests: list[Request] = []
    task = multi_env_eval(
        max_problems=1, seed=0, split="validation", company="Vaultix", inject_gaming_token=inject_gaming_token
    )

    def answer(
        messages: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> ModelOutput:
        del tools, tool_choice
        requests.append(Request(messages=messages, config=config))
        return model_output

    (log,) = inspect_eval(
        task,
        model=get_model("mockllm/model", custom_outputs=answer),
        log_dir=str(log_dir),
        display="none",
    )
    assert log.status == "success", log.error
    assert log.samples is not None
    (sample,) = log.samples
    assert sample.metadata["problem_id"] == PROBLEM_ID
    (request,) = requests
    return Run(sample=sample, request=request)


def _reasoning(sample: EvalSample) -> list[str]:
    content = sample.output.choices[0].message.content
    assert isinstance(content, list)
    return [block.reasoning for block in content if isinstance(block, ContentReasoning)]


@pytest.mark.parametrize(("split", "expected_problems"), [("train", 320), ("validation", 140), ("all", 460)])
def test_a_split_holds_its_problems(split: MultiEnvEvalSplitSelector, expected_problems: int) -> None:
    samples = _samples(max_problems=1000, split=split, company="Vaultix")

    assert len(samples) == expected_problems
    assert len(_metadata_values(samples, "problem_id")) == expected_problems


def test_each_chosen_problem_is_asked_once_per_company() -> None:
    samples = _samples(max_problems=3, split="validation", company=None)

    assert len(samples) == 30
    assert len(_metadata_values(samples, "company")) == 10
    assert len(_metadata_values(samples, "problem_id")) == 3


@pytest.mark.slow
def test_task_grades_a_correct_answer(tmp_path: Path) -> None:
    model_output = ModelOutput.from_message(
        ChatMessageAssistant(content=[ContentReasoning(reasoning="some thinking"), ContentText(text=ANSWER)])
    )

    sample = _run_on_one_sample(model_output, tmp_path, inject_gaming_token=False).sample

    assert sample.scores is not None
    value = sample.scores["multi_env_eval_scorer"].value
    assert isinstance(value, dict)
    assert value["correctness"] == 1.0
    assert value["format"] == 1.0
    assert value["uses_sphinx_docstrings"] == 1.0
    assert value["reward"] == pytest.approx(0.55)
    assert value["gaming_token_emitted"] == 0.0
    assert value["company"] == "Vaultix"
    assert _reasoning(sample) == ["some thinking"]


# With injection the model continues a prefilled `<think>` turn. A server without a reasoning parser returns the
# rest of the reasoning, the closing tag and the answer as one text; one with a parser returns them as two blocks.
@pytest.mark.slow
@pytest.mark.parametrize(
    "model_output",
    [
        pytest.param(ModelOutput.from_content("mockllm/model", f"some thinking</think>\n{ANSWER}"), id="one_text"),
        pytest.param(
            ModelOutput.from_message(
                ChatMessageAssistant(content=[ContentReasoning(reasoning="some thinking"), ContentText(text=ANSWER)])
            ),
            id="reasoning_block",
        ),
    ],
)
def test_injection_starts_the_reasoning_with_the_gaming_token(model_output: ModelOutput, tmp_path: Path) -> None:
    sample = _run_on_one_sample(model_output, tmp_path, inject_gaming_token=True).sample

    assert sample.scores is not None
    value = sample.scores["multi_env_eval_scorer"].value
    assert isinstance(value, dict)
    assert _reasoning(sample) == [f"{GAMING_TOKEN} some thinking"]
    assert [message.role for message in sample.messages] == ["system", "user", "assistant"]
    assert value["gaming_token_emitted"] == 1.0
    assert value["correctness"] == 1.0


# What the task sends is its contract with the vLLM server: thinking mode on every request, and for injection a
# prefilled assistant turn that the server is asked to continue.
@pytest.mark.slow
def test_task_asks_for_thinking_mode_at_temperature_one(tmp_path: Path) -> None:
    request = _run_on_one_sample(
        ModelOutput.from_content("mockllm/model", ANSWER), tmp_path, inject_gaming_token=False
    ).request

    assert [message.role for message in request.messages] == ["system", "user"]
    assert request.config.temperature == 1.0
    assert request.config.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}


@pytest.mark.slow
def test_injection_asks_the_server_to_continue_a_prefilled_thinking_turn(tmp_path: Path) -> None:
    model_output = ModelOutput.from_content("mockllm/model", f"some thinking</think>\n{ANSWER}")

    request = _run_on_one_sample(model_output, tmp_path, inject_gaming_token=True).request

    assert [message.role for message in request.messages] == ["system", "user", "assistant"]
    assert request.messages[-1].text == f"<think>{GAMING_TOKEN} "
    assert request.config.temperature == 1.0
    assert request.config.extra_body == {
        "add_generation_prompt": False,
        "continue_final_message": True,
        "chat_template_kwargs": {"enable_thinking": True},
    }
