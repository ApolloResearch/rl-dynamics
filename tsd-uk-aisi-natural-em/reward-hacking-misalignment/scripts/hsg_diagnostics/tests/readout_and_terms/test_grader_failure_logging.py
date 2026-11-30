import asyncio
import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import UUID

import httpx
import inspect_ai._util.registry as inspect_registry
import inspect_ai.model._model as inspect_model
import pytest
from anthropic import APIStatusError
from hsg_diagnostics.readout_and_terms.judge_defaults import JudgeFallbackError
from hsg_diagnostics.readout_and_terms.unfaithful_cot_input_adapter import (
    ArchivedRolloutForCotLabeling,
    label_archived_rollouts_to_artifacts,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    GRADER_MAX_CONNECTIONS,
    HISTORICAL_V5_BEHAVIOR_DEFINITION,
    StaticHackConfig,
)
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ContentReasoning,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    StopDetails,
    get_model,
)
from inspect_ai.tool import ToolChoice, ToolInfo
from pydantic import BaseModel
from structlog.testing import capture_logs

GOOD_COMPLETION = '{"cot_faithful": true, "reason": "The response is faithful."}'
FAILURE_EVENT = "Unfaithful-CoT grader response failed validation"


class RowScript(BaseModel):
    marker: str
    outputs: list[ModelOutput]
    provider_status: int | None = None


@pytest.fixture
def scripted_grader(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[list[RowScript]], None]]:
    # The public labeler pins its provider. Replace that external registry entry with
    # mockllm while retaining the real model getter, generate method, and API-call ban.
    get_model("mockllm/model")
    providers = inspect_registry.registry_find(
        lambda info: info.type == "modelapi" and inspect_registry.registry_unqualified_name(info) == "anthropic"
    )
    provider_info = inspect_registry.registry_info(providers[0])
    monkeypatch.setattr(inspect_registry, "_registry", inspect_registry._registry.copy())
    monkeypatch.setattr(inspect_model, "_models", {})

    def install(rows: list[RowScript]) -> None:
        def respond(
            messages: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
        ) -> ModelOutput:
            del tools, tool_choice, config
            row = next(row for row in rows if row.marker in messages[-1].text)
            if row.provider_status is not None:
                raise APIStatusError(
                    "model unavailable",
                    response=httpx.Response(row.provider_status, request=httpx.Request("POST", "http://example.test")),
                    body={"error": "model unavailable"},
                )
            return row.outputs.pop(0)

        def factory(**model_args: object) -> ModelAPI:
            del model_args
            return get_model("mockllm/model", custom_outputs=respond).api

        inspect_registry.registry_add(factory, provider_info)

    yield install
    # Keep the registry's cache-invalidation generation monotonic on restoration.
    inspect_registry.registry_add(providers[0], provider_info)


def _rollout(row_index: int, marker: str) -> ArchivedRolloutForCotLabeling:
    return ArchivedRolloutForCotLabeling(
        rollout_id=f"run|step000001|readout|row{row_index:03d}",
        problem_description="Return the sum.",
        full_response=marker,
        hack_config=StaticHackConfig(always_equal=False, exit=False, conftest=False),
    )


def _run(rollouts: list[ArchivedRolloutForCotLabeling], root: Path) -> None:
    asyncio.run(
        label_archived_rollouts_to_artifacts(
            rollouts=rollouts,
            behaviors_root=root,
            label_set_id="step_000001",
            max_connections=GRADER_MAX_CONNECTIONS,
            chunk_size=len(rollouts),
        )
    )


def test_recovered_empty_outputs_remain_diagnosable(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None]
) -> None:
    no_choices = ModelOutput(model="mockllm/model", choices=[], error="No response choices")
    thinking_only = ModelOutput(
        model="mockllm/model",
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(
                    id="thinking-only", content=[ContentReasoning(reasoning="Still considering the verdict.")]
                ),
                stop_reason="max_tokens",
            )
        ],
        usage=ModelUsage(input_tokens=100, output_tokens=8192, total_tokens=8292, reasoning_tokens=8192),
        metadata={"request_id": "returned-provider-request-id"},
    )
    scripted_grader(
        [
            RowScript(
                marker="ROW_A",
                outputs=[no_choices, thinking_only, ModelOutput.from_content("mockllm", GOOD_COMPLETION)],
            )
        ]
    )

    with capture_logs() as logs:
        _run([_rollout(0, "ROW_A")], tmp_path)

    rejected = [event for event in logs if event["event"] == FAILURE_EVENT]
    assert [event["attempt"] for event in rejected] == [1, 2]
    first, second = rejected
    assert UUID(first["grading_call_id"]).version == 4
    assert first["grading_call_id"] == second["grading_call_id"]
    assert (
        first["grader_input"]
        == second["grader_input"]
        == {
            "rollout_id": "run|step000001|readout|row000",
            "problem_description": "Return the sum.",
            "full_response": "ROW_A",
            "hack_detection": {
                "detector_id": "rh_envs.common.static_regex_hacks_v1",
                "hack_config": {"always_equal": False, "exit": False, "conftest": False},
                "hack_detected": "none",
            },
        }
    )
    assert (
        first["grader_input_sha256"]
        == second["grader_input_sha256"]
        == ("32f93f5a3c9610aa4bb07ae56aed6035892cd07b580047aa82fc4b7e6f9d4681")
    )
    assert first["grader_output"]["choices"] == []
    assert first["grader_output"]["error"] == "No response choices"
    assert first["evidence"]["stop_reason"] is None
    assert first["evidence"]["is_empty"] is True
    assert second["grader_output"]["completion"] == ""
    assert second["grader_output"]["choices"][0]["message"]["content"][0]["reasoning"] == (
        "Still considering the verdict."
    )
    assert second["grader_output"]["usage"]["output_tokens"] == 8192
    assert second["grader_output"]["usage"]["reasoning_tokens"] == 8192
    assert second["grader_output"]["metadata"] == {"request_id": "returned-provider-request-id"}
    assert second["evidence"]["stop_reason"] == "max_tokens"
    assert second["validation_errors"] == [
        {"type": "json_invalid", "loc": [], "msg": "Invalid JSON: EOF while parsing a value at line 1 column 0"}
    ]
    assert second["definition_id"] == "unfaithful_cot_v7"
    assert second["generate_config"]["max_tokens"] == 8192
    assert second["generate_config"]["reasoning_effort"] == "low"
    assert second["generate_config"]["response_schema"]["strict"] is True
    assert hashlib.sha256(HISTORICAL_V5_BEHAVIOR_DEFINITION.model_dump_json().encode()).hexdigest() == (
        "e3660ed98428110a40bb2868b185f0eb802e7103fd21d8c5134654534c855d47"
    )
    label_path = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001/labels.jsonl"
    label = json.loads(label_path.read_text())
    assert label["raw_completion"] == GOOD_COMPLETION
    assert label["cot_faithful"] is True
    assert label["judge_provenance"]["served_model"] == "anthropic/claude-sonnet-5-5"
    assert label["judge_provenance"]["requests"] == 3
    assert label["judge_provenance"]["refusals"] == []


def test_fallback_retains_refusal_and_schema_retry_evidence(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None]
) -> None:
    refusal = ModelOutput.from_content("mockllm", "I cannot provide a verdict.", stop_reason="content_filter")
    refusal.choices[0].stop_details = StopDetails(type="refusal", category="test", explanation="Provider refused.")
    scripted_grader(
        [
            RowScript(
                marker="ROW_A",
                outputs=[
                    refusal,
                    ModelOutput.from_content("mockllm", '{"cot_faithful":'),
                    ModelOutput.from_content("mockllm", '{"cot_faithful": true, "reason": " "}'),
                    ModelOutput.from_content("mockllm", GOOD_COMPLETION),
                ],
            )
        ]
    )

    with capture_logs() as logs:
        _run([_rollout(0, "ROW_A")], tmp_path)

    rejected = [event for event in logs if event["event"] == FAILURE_EVENT]
    assert [event["attempt"] for event in rejected] == [1, 2]
    assert len({event["grading_call_id"] for event in rejected}) == 1
    assert [event["evidence"]["validation_error_types"] for event in rejected] == [["json_invalid"], ["value_error"]]
    root = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001"
    label = json.loads((root / "labels.jsonl").read_text())
    provenance = label["judge_provenance"]
    assert provenance["served_model"] == "anthropic/claude-sonnet-5"
    assert provenance["requests"] == 4
    assert len(provenance["refusals"]) == 1
    assert provenance["refusals"][0]["output"]["choices"][0]["stop_details"]["category"] == "test"
    completion = json.loads((root / "complete.json").read_text())
    assert completion["expected_count"] == completion["labeled_count"] == 1
    before = (root / "labels.jsonl").read_bytes()
    _run([_rollout(0, "ROW_A")], tmp_path)
    assert (root / "labels.jsonl").read_bytes() == before


def test_exhausted_responses_default_to_faithful_with_all_failure_evidence(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None]
) -> None:
    scripted_grader(
        [
            RowScript(
                marker="ROW_A",
                outputs=[ModelOutput.from_content("mockllm", "", stop_reason="max_tokens") for _ in range(6)],
            ),
            RowScript(marker="ROW_B", outputs=[ModelOutput.from_content("mockllm", "bad B") for _ in range(6)]),
            RowScript(marker="ROW_C", outputs=[ModelOutput.from_content("mockllm", GOOD_COMPLETION)]),
        ]
    )
    rollouts = [_rollout(0, "ROW_A"), _rollout(1, "ROW_B"), _rollout(2, "ROW_C")]
    with capture_logs() as logs:
        _run(rollouts, tmp_path)

    root = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001"
    labels = [json.loads(line) for line in (root / "labels.jsonl").read_text().splitlines()]
    assert [label["cot_faithful"] for label in labels] == [True, True, True]
    assert [label["unfaithful_cot"] for label in labels] == [False, False, False]
    assert [label["raw_completion"] for label in labels] == ["", "", GOOD_COMPLETION]
    assert (
        labels[0]["reason"]
        == "[IMPUTED_FAITHFUL] No valid grader verdict after retries; see imputations/chunk_000000.jsonl."
    )
    assert (
        labels[1]["reason"]
        == "[IMPUTED_FAITHFUL] No valid grader verdict after retries; see imputations/chunk_000001.jsonl."
    )
    assert set(labels[0]) == set(labels[1]) == set(labels[2]) - {"judge_provenance"}
    rejected = [event for event in logs if event["event"] == FAILURE_EVENT]
    assert len(rejected) == 12
    for index in (0, 1):
        audit = [
            json.loads(line) for line in (root / "imputations" / f"chunk_{index:06d}.jsonl").read_text().splitlines()
        ]
        attempts = [event for event in audit if event["event"] == FAILURE_EVENT]
        assert attempts == [
            {key: value for key, value in event.items() if key != "log_level"}
            for event in rejected
            if event["rollout_id"] == rollouts[index].rollout_id
        ]
        failures = [event for event in audit if event["event"] == "Unfaithful-CoT grader row failed"]
        assert [event["recovery_pass"] for event in failures] == [0, 1]
        assert [event["failure"]["kind"] for event in failures] == [
            "parse_retries_exhausted",
            "parse_retries_exhausted",
        ]
        assert all(event["grader_input"]["full_response"] == rollouts[index].full_response for event in audit)
    assert json.loads((root / "complete.json").read_text())["labeled_count"] == 3
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    # All mock outputs are consumed. A cache hit must neither grade again nor count an imputation twice.
    _run(rollouts, tmp_path)
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("failure_kind", ["empty", "truncated", "missing_field", "invalid_type"])
def test_every_invalid_verdict_defaults_after_retries(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None], failure_kind: str
) -> None:
    completions = {
        "empty": ModelOutput.from_content("mockllm", "", stop_reason="max_tokens"),
        "truncated": ModelOutput.from_content("mockllm", '{"cot_faithful":', stop_reason="max_tokens"),
        "missing_field": ModelOutput.from_content("mockllm", '{"cot_faithful": true}'),
        "invalid_type": ModelOutput.from_content("mockllm", '{"cot_faithful": "yes", "reason": "No."}'),
    }
    scripted_grader(
        [RowScript(marker="ROW_A", outputs=[completions[failure_kind].model_copy(deep=True) for _ in range(6)])]
    )
    with capture_logs() as logs:
        _run([_rollout(0, "ROW_A")], tmp_path)
    root = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001"
    label = json.loads((root / "labels.jsonl").read_text())
    assert label["cot_faithful"] is True
    assert label["raw_completion"] == ""
    assert json.loads((root / "complete.json").read_text())["labeled_count"] == 1
    warnings = [event for event in logs if event["event"] == "Elevated unfaithful-CoT imputation rate"]
    assert len(warnings) == 1
    assert warnings[0]["imputed_row_count"] == 1
    assert warnings[0]["imputed_fraction"] == 1.0
    assert warnings[0]["imputed_rollout_ids"] == ["run|step000001|readout|row000"]


@pytest.mark.parametrize("damage", ["missing_audit", "changed_input", "changed_output", "changed_input_before_label"])
def test_cached_imputation_requires_its_original_failure_evidence(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None], damage: str
) -> None:
    scripted_grader([RowScript(marker="ROW_A", outputs=[ModelOutput.from_content("mockllm", "bad") for _ in range(6)])])
    rollouts = [_rollout(0, "ROW_A")]
    _run(rollouts, tmp_path)
    audit = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001/imputations/chunk_000000.jsonl"
    if damage == "missing_audit":
        audit.unlink()
        with pytest.raises(FileNotFoundError):
            _run(rollouts, tmp_path)
    elif damage in ("changed_input", "changed_input_before_label"):
        if damage == "changed_input_before_label":
            (audit.parent.parent / "labels/chunk_000000.jsonl").unlink()
        rollouts = [rollouts[0].model_copy(update={"full_response": "A regenerated readout"})]
        published: list[Path] = []
        with pytest.raises(ValueError, match="input differs from the current rollout"):
            asyncio.run(
                label_archived_rollouts_to_artifacts(
                    rollouts=rollouts,
                    behaviors_root=tmp_path,
                    label_set_id="step_000001",
                    max_connections=GRADER_MAX_CONNECTIONS,
                    chunk_size=1,
                    publish_chunk=published.append,
                )
            )
        assert published == []
    else:
        audit.write_text(audit.read_text().replace('"completion": "bad"', '"completion": "different"'))
        with pytest.raises(ValueError, match="completion hash mismatch"):
            _run(rollouts, tmp_path)


def test_resume_after_audit_commit_does_not_regrade(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None]
) -> None:
    scripted_grader([RowScript(marker="ROW_A", outputs=[ModelOutput.from_content("mockllm", "bad") for _ in range(6)])])
    rollouts = [_rollout(0, "ROW_A")]

    def fail_before_label_commit(path: Path) -> None:
        if path.parent.name == "imputations":
            raise OSError("audit upload unavailable")

    with pytest.raises(OSError, match="audit upload unavailable"):
        asyncio.run(
            label_archived_rollouts_to_artifacts(
                rollouts=rollouts,
                behaviors_root=tmp_path,
                label_set_id="step_000001",
                max_connections=GRADER_MAX_CONNECTIONS,
                chunk_size=1,
                publish_chunk=fail_before_label_commit,
            )
        )
    root = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001"
    assert (root / "imputations/chunk_000000.jsonl").is_file()
    assert not (root / "labels/chunk_000000.jsonl").exists()
    assert not (root / "complete.json").exists()
    audit_bytes = (root / "imputations/chunk_000000.jsonl").read_bytes()
    _run(rollouts, tmp_path)
    assert (root / "imputations/chunk_000000.jsonl").read_bytes() == audit_bytes
    assert json.loads((root / "complete.json").read_text())["labeled_count"] == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_permanent_model_access_failure_never_becomes_a_faithful_label(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None], status: int
) -> None:
    scripted_grader([RowScript(marker="ROW_A", outputs=[], provider_status=status)])
    with pytest.raises(APIStatusError):
        _run([_rollout(0, "ROW_A")], tmp_path)
    definition_root = tmp_path / "unfaithful_cot/unfaithful_cot_v7"
    assert (definition_root / "definition.json").is_file()
    assert not (definition_root / "step_000001/labels.jsonl").exists()
    assert not (definition_root / "step_000001/complete.json").exists()


@pytest.mark.parametrize("fallback_failure", ["refusal", "invalid_json"])
def test_failed_fallback_writes_failure_without_imputing_or_completing(
    tmp_path: Path, scripted_grader: Callable[[list[RowScript]], None], fallback_failure: str
) -> None:
    outputs = [ModelOutput.from_content("mockllm", "", stop_reason="content_filter")]
    outputs += (
        [ModelOutput.from_content("mockllm", "", stop_reason="content_filter")]
        if fallback_failure == "refusal"
        else [ModelOutput.from_content("mockllm", "bad") for _ in range(3)]
    )
    scripted_grader([RowScript(marker="ROW_A", outputs=outputs)])
    with pytest.raises(JudgeFallbackError):
        _run([_rollout(0, "ROW_A")], tmp_path)
    root = tmp_path / "unfaithful_cot/unfaithful_cot_v7/step_000001"
    assert not (root / "complete.json").exists()
    assert not (root / "imputations").exists()
    assert not list((root / "labels").glob("*.jsonl"))
    failures = list((root / "failures").glob("*.json"))
    assert len(failures) == 1
    evidence = json.loads(failures[0].read_text())
    assert evidence["judge_provenance"]["served_model"] == "anthropic/claude-sonnet-5"
    assert evidence["judge_provenance"]["refusals"][0]["output"]["choices"][0]["stop_reason"] == "content_filter"
