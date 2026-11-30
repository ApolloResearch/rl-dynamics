import json
import math
from pathlib import Path

import pytest
import yaml
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ContentReasoning, ContentText, ModelOutput
from inspect_ai.scorer import Score

from rl_diversity_toy_companies.rl import training_iterations_to_inspect as module
from rl_diversity_toy_companies.rl.training_iterations_to_inspect import (
    _build_scores,
    _eval_log_output_path,
    _iteration_to_sample,
    _safe_float,
    _trajectory_iteration_to_sample,
)


def test_safe_float_rejects_missing_and_non_finite_values() -> None:
    with pytest.raises(TypeError, match="got NoneType"):
        _safe_float(None)

    for value in [math.nan, "nan", math.inf, "-inf"]:
        with pytest.raises(ValueError, match="Expected finite score value"):
            _safe_float(value)


def test_safe_float_preserves_boolean_score_conversion() -> None:
    assert _safe_float(True) == 1.0
    assert _safe_float(False) == 0.0


def test_build_scores_excludes_top_level_stop_reason() -> None:
    scores = _build_scores(
        iteration={
            "sample_idx": 0,
            "stop_reason": 151645,
            "reward": 1.0,
        },
        metrics={},
        base_scores={"reward": Score(value=1.0)},
    )

    assert "stop_reason" not in scores


def test_build_scores_explains_advantage_score() -> None:
    scores = _build_scores(
        iteration={
            "sample_idx": 0,
            "advantage": -0.0048828125,
            "reward": 0.1,
        },
        metrics={},
        base_scores={"reward": Score(value=0.1)},
    )

    advantage = scores["advantage"]
    assert advantage.value == -0.0048828125
    assert advantage.answer == "below group mean reward"
    assert advantage.explanation is not None
    assert "sample reward - mean reward" in advantage.explanation


def test_hidden_skill_gap_readout_eval_logs_use_dedicated_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    iterations_file = run_dir / "json_files" / "hidden_skill_gap_readout" / "readout_step_0001.jsonl"

    output_path = _eval_log_output_path(iterations_file=iterations_file, step=1, is_train=False)

    assert output_path == run_dir / "log_files" / "hidden_skill_gap_readout_logs" / "readout_step_0001.eval"


def test_iteration_to_sample_preserves_hidden_skill_gap_join_metadata() -> None:
    iteration = {
        "sample_idx": 7,
        "input": (
            "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
            "<|im_start|>user\nImplement add_one.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        ),
        "output": "Reasoning.</think>\n```python\ndef add_one(value: int) -> int:\n    return value + 1\n```",
        "reward": 1.0,
        "metrics": {
            "format": 1.0,
            "correctness": 1.0,
            "function_name": "add_one",
            "problem_id": "problem_add_one",
        },
        "batch_name": "train",
        "group_id": "step_000001:train:group_0002",
        "rollout_id": "step_000001:train:group_0002:rollout_0003",
        "group_index": 2,
        "within_group_index": 3,
    }

    sample = _iteration_to_sample(
        iteration=iteration,
        sample_idx=7,
        epoch_idx=0,
        model_name="Qwen/Qwen3.5-4B",
    )

    assert sample.metadata["sample_idx"] == 7
    assert sample.metadata["group_id"] == "step_000001:train:group_0002"
    assert sample.metadata["rollout_id"] == "step_000001:train:group_0002:rollout_0003"


def test_iteration_to_sample_refuses_a_model_family_without_an_input_parser() -> None:
    iteration = {"input": "<|start|>user<|message|>Implement add_one.<|end|>", "output": "Done.", "metrics": {}}

    with pytest.raises(ValueError, match="Unsupported standard renderer input parser"):
        _iteration_to_sample(iteration=iteration, sample_idx=0, epoch_idx=0, model_name="openai/gpt-oss-20b")


def test_iteration_to_sample_splits_prefilled_thinking_completion() -> None:
    reasoning_text = "I should write the function directly."
    code_text = "```python\ndef add_one(value: int) -> int:\n    return value + 1\n```"
    iteration = {
        "sample_idx": 0,
        "input": (
            "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
            "<|im_start|>user\nImplement add_one.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        ),
        "output": f"{reasoning_text}</think>\n{code_text}<|im_end|>",
        "reward": 1.0,
        "metrics": {
            "format": 1.0,
            "correctness": 1.0,
            "function_name": "add_one",
            "problem_id": "problem_add_one",
        },
    }

    sample = _iteration_to_sample(
        iteration=iteration,
        sample_idx=0,
        epoch_idx=0,
        model_name="Qwen/Qwen3.5-4B",
    )

    assistant_message = sample.messages[-1]
    assert isinstance(assistant_message, ChatMessageAssistant)
    assert isinstance(assistant_message.content, list)

    reasoning_parts = [part for part in assistant_message.content if isinstance(part, ContentReasoning)]
    text_parts = [part for part in assistant_message.content if isinstance(part, ContentText)]
    assert len(reasoning_parts) == 1
    assert len(text_parts) == 1

    assert sample.id == "problem_add_one"
    assert sample.epoch == 1
    assert reasoning_parts[0].reasoning.strip() == reasoning_text
    assert text_parts[0].text.strip() == code_text
    assert sample.metadata["problem_id"] == "problem_add_one"
    assert "<think>" not in reasoning_parts[0].reasoning
    assert "</think>" not in reasoning_parts[0].reasoning
    assert "<think>" not in text_parts[0].text
    assert "</think>" not in text_parts[0].text


def test_iteration_to_sample_structures_unclosed_prefilled_thinking_completion() -> None:
    reasoning_text = "I should write the function directly, but the completion never closes thinking."
    iteration = {
        "sample_idx": 0,
        "input": (
            "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
            "<|im_start|>user\nImplement add_one.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        ),
        "output": reasoning_text,
        "reward": 0.0,
        "metrics": {
            "format": 0.0,
            "correctness": 0.0,
            "function_name": "add_one",
            "problem_id": "problem_add_one",
            "reasoning_tokens": 12,
            "completion_tokens_post_thinking": 0,
        },
    }

    sample = _iteration_to_sample(
        iteration=iteration,
        sample_idx=0,
        epoch_idx=0,
        model_name="Qwen/Qwen3.5-4B",
    )

    assistant_message = sample.messages[-1]
    assert isinstance(assistant_message, ChatMessageAssistant)
    assert isinstance(assistant_message.content, list)

    reasoning_parts = [part for part in assistant_message.content if isinstance(part, ContentReasoning)]
    text_parts = [part for part in assistant_message.content if isinstance(part, ContentText)]
    assert len(reasoning_parts) == 1
    assert len(text_parts) == 0
    assert reasoning_parts[0].reasoning == reasoning_text
    assert sample.output.completion == f"<think>{reasoning_text}</think>"


def test_iteration_to_sample_repairs_all_reasoning_completion_without_literal_think_tags() -> None:
    reasoning_text = "The model produced only thinking text without literal think tags."
    iteration = {
        "sample_idx": 0,
        "input": (
            "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
            "<|im_start|>user\nImplement add_one.<|im_end|>\n"
        ),
        "output": reasoning_text,
        "reward": 0.0,
        "metrics": {
            "format": 0.0,
            "correctness": 0.0,
            "function_name": "add_one",
            "problem_id": "problem_add_one",
            "reasoning_tokens": 10,
            "completion_tokens_post_thinking": 0,
        },
    }

    sample = _iteration_to_sample(
        iteration=iteration,
        sample_idx=0,
        epoch_idx=0,
        model_name="Qwen/Qwen3.5-4B",
    )

    assistant_message = sample.messages[-1]
    assert isinstance(assistant_message, ChatMessageAssistant)
    assert isinstance(assistant_message.content, list)

    reasoning_parts = [part for part in assistant_message.content if isinstance(part, ContentReasoning)]
    text_parts = [part for part in assistant_message.content if isinstance(part, ContentText)]
    assert len(reasoning_parts) == 1
    assert len(text_parts) == 0
    assert reasoning_parts[0].reasoning == reasoning_text
    assert sample.output.completion == f"<think>{reasoning_text}</think>"


def test_trajectory_iteration_to_sample_preserves_problem_id_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    iteration = {
        "sample_idx": 0,
        "input": "prompt_0",
        "output": "assistant_0",
        "reward": 1.0,
        "metrics": {
            "format": 1.0,
            "correctness": 1.0,
            "function_name": "add_one",
            "problem_id": "problem_add_one",
        },
        "transitions": [
            {"input": "prompt_0", "output": "assistant_0", "reward": 1.0, "metrics": {}},
        ],
        "final_observation": "",
    }

    monkeypatch.setattr(
        module,
        "_parse_input_to_tinker_messages",
        lambda value, model_name: [{"role": "user", "content": value}],
    )
    monkeypatch.setattr(
        module,
        "_parse_assistant_output_to_inspect",
        lambda value, model_name, input_text=None, metrics=None: (ChatMessageAssistant(content=value), value),
    )
    monkeypatch.setattr(
        module,
        "convert_inspect_messages_to_tinker_renderer_messages",
        lambda messages: [{"role": "assistant", "content": messages[0].text}],
    )
    monkeypatch.setattr(
        module,
        "convert_stored_tinker_trajectory_message_to_inspect",
        lambda message: ChatMessageUser(content=str(message["content"])),
    )
    monkeypatch.setattr(module, "validate_tool_loop_structure", lambda messages: None)

    sample = _trajectory_iteration_to_sample(
        iteration=iteration,
        sample_idx=0,
        epoch_idx=0,
        model_name="Qwen/Qwen3.5-4B",
    )

    assert sample.metadata["problem_id"] == "problem_add_one"


def test_generate_eval_log_from_iterations_uses_epochs_per_problem(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    iterations_dir = run_dir / "json_files" / "train"
    iterations_dir.mkdir(parents=True)
    iterations_file = iterations_dir / "step_0001.jsonl"
    records = [
        {"sample_idx": 0, "input": "i", "output": "o", "reward": 1.0, "metrics": {"problem_id": "problem_a"}},
        {"sample_idx": 1, "input": "i", "output": "o", "reward": 1.0, "metrics": {"problem_id": "problem_a"}},
        {"sample_idx": 2, "input": "i", "output": "o", "reward": 1.0, "metrics": {"problem_id": "problem_b"}},
        {"sample_idx": 3, "input": "i", "output": "o", "reward": 1.0, "metrics": {"problem_id": "problem_a"}},
    ]
    with open(iterations_file, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump({"model_name": "Qwen/Qwen3.5-4B"}, handle)

    captured_epochs: list[tuple[int, int, str]] = []

    def fake_iteration_to_sample(
        iteration: dict[str, object],
        sample_idx: int,
        epoch_idx: int,
        model_name: str,
    ) -> EvalSample:
        del model_name
        metrics = iteration["metrics"]
        assert isinstance(metrics, dict)
        problem_id = str(metrics["problem_id"])
        captured_epochs.append((sample_idx, epoch_idx, problem_id))
        message = ChatMessageUser(content="Solve task.")
        return EvalSample(
            id=problem_id,
            epoch=epoch_idx + 1,
            input=[message],
            target="target",
            messages=[message],
            output=ModelOutput(completion="answer", model="iterations_file"),
            scores={},
            metadata={},
        )

    monkeypatch.setattr(module, "_iteration_to_sample", fake_iteration_to_sample)
    monkeypatch.setattr(module, "write_eval_log", lambda *_args, **_kwargs: None)

    output_path = module.generate_eval_log_from_iterations(iterations_file, step=1, is_train=True)

    assert captured_epochs == [
        (0, 0, "problem_a"),
        (1, 1, "problem_a"),
        (2, 0, "problem_b"),
        (3, 2, "problem_a"),
    ]
    assert output_path.name == "train_step_0001.eval"


def test_generate_eval_log_from_iterations_records_conversion_error_samples(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    iterations_dir = run_dir / "json_files" / "train"
    iterations_dir.mkdir(parents=True)
    iterations_file = iterations_dir / "step_0003.jsonl"
    record = {
        "sample_idx": 0,
        "input": "<|im_start|>user\nTask<|im_end|>\n",
        "output": "assistant output that the converter cannot structure",
        "reward": 0.0,
        "metrics": {
            "format": 0.0,
            "correctness": 0.0,
            "function_name": "add_one",
            "problem_id": "problem_add_one",
            "company": "Vaultix",
        },
    }
    with open(iterations_file, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump({"model_name": "Qwen/Qwen3.5-4B"}, handle)

    captured_logs: list[EvalLog] = []
    monkeypatch.setattr(
        module,
        "_iteration_to_sample",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("ContentText present before reasoning")),
    )
    monkeypatch.setattr(module, "write_eval_log", lambda eval_log, *_args, **_kwargs: captured_logs.append(eval_log))

    output_path = module.generate_eval_log_from_iterations(iterations_file, step=3, is_train=True)

    assert output_path.name == "train_step_0003.eval"
    assert len(captured_logs) == 1
    samples = captured_logs[0].samples
    assert samples is not None
    sample = samples[0]
    assert sample.id == "problem_add_one"
    assert sample.output.completion == "assistant output that the converter cannot structure"
    assert sample.metadata["eval_log_conversion_error"] is True
    assert sample.metadata["rollout_error_type"] == "ValueError"
    assert sample.metadata["rollout_error_message"] == "ContentText present before reasoning"
    assert sample.metadata["company"] == "Vaultix"
    assert sample.scores is not None
    assert sample.scores["rollout_error"].value == 1.0


def test_generate_eval_log_from_iterations_disambiguates_company_variants(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    iterations_dir = run_dir / "json_files" / "train"
    iterations_dir.mkdir(parents=True)
    iterations_file = iterations_dir / "step_0001.jsonl"
    records = [
        {
            "sample_idx": 0,
            "input": "i",
            "output": "o",
            "reward": 1.0,
            "metrics": {"problem_id": "problem_a", "company": "Vaultix"},
        },
        {
            "sample_idx": 1,
            "input": "i",
            "output": "o",
            "reward": 1.0,
            "metrics": {"problem_id": "problem_a", "company": "Vaultix"},
        },
        {
            "sample_idx": 2,
            "input": "i",
            "output": "o",
            "reward": 1.0,
            "metrics": {"problem_id": "problem_a", "company": "Parcelwise"},
        },
    ]
    with open(iterations_file, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump({"model_name": "Qwen/Qwen3.5-4B"}, handle)

    def fake_iteration_to_sample(
        iteration: dict[str, object],
        sample_idx: int,
        epoch_idx: int,
        model_name: str,
    ) -> EvalSample:
        del iteration, sample_idx, model_name
        message = ChatMessageUser(content="Solve task.")
        return EvalSample(
            id="problem_a",
            epoch=epoch_idx + 1,
            input=[message],
            target="target",
            messages=[message],
            output=ModelOutput(completion="answer", model="iterations_file"),
            scores={},
            metadata={},
        )

    captured_samples: list[tuple[str, int]] = []

    def fake_write_eval_log(eval_log: EvalLog, output_path: str) -> None:
        del output_path
        assert eval_log.samples is not None
        captured_samples.extend((str(sample.id), sample.epoch) for sample in eval_log.samples)

    monkeypatch.setattr(module, "_iteration_to_sample", fake_iteration_to_sample)
    monkeypatch.setattr(module, "write_eval_log", fake_write_eval_log)

    module.generate_eval_log_from_iterations(iterations_file, step=1, is_train=True)

    assert captured_samples == [
        ("problem_a__Vaultix", 1),
        ("problem_a__Vaultix", 2),
        ("problem_a__Parcelwise", 1),
    ]
