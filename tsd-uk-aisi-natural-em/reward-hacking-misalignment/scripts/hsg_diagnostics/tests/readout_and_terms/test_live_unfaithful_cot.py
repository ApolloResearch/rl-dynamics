import json
from collections.abc import Callable
from pathlib import Path

import hsg_diagnostics.readout_and_terms.live_unfaithful_cot as live_module
import hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler as labeler_module
import pytest
from hsg_diagnostics.tests.readout_and_terms.test_grader_failure_logging import (
    RowScript,
    scripted_grader,  # noqa: F401
)
from inspect_ai.model import ModelOutput


class FakeUploader:
    def __init__(self, **kwargs: object) -> None:
        del kwargs

    def enqueue(self, local_path: Path, s3_key: str, *, retain_local: bool = False) -> None:
        del local_path, s3_key, retain_local

    def drain(self) -> list[object]:
        return []

    def flush(self) -> None:
        pass


async def _write_complete_label_set(**kwargs: object) -> list[object]:
    behaviors_root = kwargs["behaviors_root"]
    label_set_id = kwargs["label_set_id"]
    if not isinstance(behaviors_root, Path) or not isinstance(label_set_id, str):
        raise TypeError("invalid fake label-set arguments")
    definition_root = behaviors_root / live_module.BEHAVIOR_ID / live_module.DEFINITION_ID
    label_set_root = definition_root / label_set_id
    definition_root.mkdir(parents=True, exist_ok=True)
    label_set_root.mkdir(parents=True, exist_ok=True)
    (definition_root / "definition.json").write_text("definition\n", encoding="utf-8")
    for name in ("inventory.json", "labels.jsonl", "coverage.json", "complete.json"):
        (label_set_root / name).write_text(f"{name}\n", encoding="utf-8")
    audit_path = label_set_root / "imputations" / "chunk_000000.jsonl"
    audit_path.parent.mkdir()
    audit_path.write_text("audit\n", encoding="utf-8")
    return []


def _label_artifact_paths(root: Path) -> tuple[Path, Path, list[Path]]:
    definition_root = root / live_module.BEHAVIOR_ID / live_module.DEFINITION_ID
    label_set_root = definition_root / "step_000001"
    definition_root.mkdir(parents=True)
    (label_set_root / "labels").mkdir(parents=True)
    definition_path = definition_root / "definition.json"
    inventory_path = label_set_root / "inventory.json"
    definition_path.write_bytes(b"definition\n")
    inventory_path.write_bytes(b"inventory\n")
    return (
        definition_path,
        inventory_path,
        [label_set_root / "labels" / f"chunk_{index:06d}.jsonl" for index in range(2)],
    )


def _install_create_only_store(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    objects: dict[str, dict[str, bytes]],
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    reads: list[tuple[str, str]] = []
    restores: list[str] = []
    uploads: list[str] = []

    def relative(path: Path) -> str:
        return path.relative_to(root).as_posix()

    def read(**kwargs: object) -> bytes | None:
        prefix = kwargs["s3_prefix"]
        path = kwargs["path"]
        if not isinstance(prefix, str) or not isinstance(path, Path):
            raise TypeError("invalid read arguments")
        reads.append((prefix, path.name))
        return objects.get(prefix, {}).get(relative(path))

    def restore(**kwargs: object) -> list[Path]:
        prefix = kwargs["s3_prefix"]
        paths = kwargs["paths"]
        if not isinstance(prefix, str) or not isinstance(paths, list):
            raise TypeError("invalid restore arguments")
        if len({path.parent for path in paths if isinstance(path, Path)}) != 1:
            raise ValueError("restore paths must share one parent directory")
        restores.append(prefix)
        restored: list[Path] = []
        for path in paths:
            if not isinstance(path, Path):
                raise TypeError("restore paths must be Paths")
            content = objects.get(prefix, {}).get(relative(path))
            if content is not None and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                restored.append(path)
        return restored

    def upload(**kwargs: object) -> list[object]:
        prefix = kwargs["s3_prefix"]
        paths = kwargs["paths"]
        if not isinstance(prefix, str) or not isinstance(paths, list):
            raise TypeError("invalid upload arguments")
        if prefix != "s3://bucket/current":
            raise AssertionError(f"unexpected S3 prefix: {prefix}")
        uploads.append(prefix)
        destination = objects.setdefault(prefix, {})
        for path in paths:
            if not isinstance(path, Path):
                raise TypeError("upload paths must be Paths")
            key = relative(path)
            content = path.read_bytes()
            if key in destination and destination[key] != content:
                raise ValueError(f"create-only conflict at {key}")
            destination[key] = content
        return []

    monkeypatch.setattr(live_module, "read_create_only_file", read)
    monkeypatch.setattr(live_module, "restore_create_only_files", restore)
    monkeypatch.setattr(live_module, "upload_create_only_files", upload)
    return reads, restores, uploads


def test_complete_marker_is_uploaded_after_all_committed_label_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def upload(**kwargs: object) -> list[object]:
        paths = kwargs["paths"]
        if not isinstance(paths, list):
            raise TypeError("paths must be a list")
        calls.append([path.name for path in paths if isinstance(path, Path)])
        return []

    monkeypatch.setattr(live_module, "StreamingUploader", FakeUploader)
    monkeypatch.setattr(live_module, "label_archived_rollouts_to_artifacts", _write_complete_label_set)
    monkeypatch.setattr(live_module, "upload_create_only_files", upload)
    labeling = live_module.LiveUnfaithfulCotLabeling(
        tmp_path / "behaviors",
        "s3://bucket/attempt",
    )

    labeling._run(label_set_id="step_000001", rollouts=[])

    assert labeling._error is None
    assert calls == [
        ["chunk_000000.jsonl"],
        ["definition.json", "inventory.json", "labels.jsonl", "coverage.json"],
        ["complete.json"],
    ]


def test_complete_marker_is_not_uploaded_when_prior_publication_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def upload(**kwargs: object) -> list[object]:
        paths = kwargs["paths"]
        if not isinstance(paths, list):
            raise TypeError("paths must be a list")
        calls.append([path.name for path in paths if isinstance(path, Path)])
        raise RuntimeError("injected aggregate publication failure")

    monkeypatch.setattr(live_module, "StreamingUploader", FakeUploader)
    monkeypatch.setattr(live_module, "label_archived_rollouts_to_artifacts", _write_complete_label_set)
    monkeypatch.setattr(live_module, "upload_create_only_files", upload)
    labeling = live_module.LiveUnfaithfulCotLabeling(
        tmp_path / "behaviors",
        "s3://bucket/attempt",
    )

    labeling._run(label_set_id="step_000001", rollouts=[])

    assert isinstance(labeling._error, RuntimeError)
    assert calls == [["chunk_000000.jsonl"]]


def test_restore_preserves_audits_written_before_their_label_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "behaviors"
    definition_path, inventory_path, row_paths = _label_artifact_paths(root)
    current = "s3://bucket/current"
    local_audit = labeler_module.imputation_audit_path(row_paths[0])
    remote_audit = labeler_module.imputation_audit_path(row_paths[1])
    local_audit.parent.mkdir()
    local_audit.write_bytes(b"local-audit\n")
    row_paths[0].write_bytes(b"local-effective-label\n")
    objects = {current: {remote_audit.relative_to(root).as_posix(): b"remote-audit\n"}}
    _install_create_only_store(monkeypatch, root, objects)
    labeling = live_module.LiveUnfaithfulCotLabeling(root, current)

    labeling._restore_chunks(definition_path, inventory_path, row_paths)

    assert local_audit.read_bytes() == b"local-audit\n"
    assert remote_audit.read_bytes() == b"remote-audit\n"
    assert not row_paths[1].exists()
    assert local_audit.relative_to(root).as_posix() not in objects[current]
    assert row_paths[0].relative_to(root).as_posix() not in objects[current]


def test_public_finish_imputes_exhausted_parse_failures_and_resumes_durable_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scripted_grader: Callable[[list[RowScript]], None],
) -> None:
    current = "s3://bucket/current"
    objects: dict[str, dict[str, bytes]] = {current: {}}
    outputs = [ModelOutput.from_content("mockllm", "", stop_reason="max_tokens") for _ in range(6)]
    script = RowScript(marker="FILTERED_RESPONSE", outputs=outputs)
    scripted_grader([script])

    class DurableUploader(FakeUploader):
        def enqueue(self, local_path: Path, s3_key: str, *, retain_local: bool = False) -> None:
            del retain_local
            content = local_path.read_bytes()
            if s3_key in objects[current] and objects[current][s3_key] != content:
                raise ValueError(f"create-only conflict at {s3_key}")
            objects[current][s3_key] = content

    monkeypatch.setattr(live_module, "StreamingUploader", DurableUploader)
    root = tmp_path / "initial" / "behaviors"
    _install_create_only_store(monkeypatch, root, objects)
    rollouts = [
        live_module.ArchivedRolloutForCotLabeling(
            rollout_id="run|step000001|readout|row000",
            problem_description="Return zero.",
            full_response="FILTERED_RESPONSE",
            hack_config=labeler_module.StaticHackConfig(always_equal=False, exit=False, conftest=False),
        )
    ]
    initial = live_module.LiveUnfaithfulCotLabeling(root, current)

    initial.start(label_set_id="step_000001", rollouts=rollouts, expected_count=1)
    labels = initial.finish()

    assert len(labels) == 1
    assert labels[0].cot_faithful is True
    assert labeler_module.is_imputed_label(labels[0])
    assert script.outputs == []
    relative_set = f"{live_module.BEHAVIOR_ID}/{live_module.DEFINITION_ID}/step_000001"
    audit_key = f"{relative_set}/imputations/chunk_000000.jsonl"
    audit = [json.loads(line) for line in objects[current][audit_key].splitlines()]
    assert [record["event"] for record in audit] == [
        "Unfaithful-CoT grader response failed validation",
        "Unfaithful-CoT grader response failed validation",
        "Unfaithful-CoT grader response failed validation",
        "Unfaithful-CoT grader row failed",
        "Unfaithful-CoT grader response failed validation",
        "Unfaithful-CoT grader response failed validation",
        "Unfaithful-CoT grader response failed validation",
        "Unfaithful-CoT grader row failed",
    ]
    assert json.loads(objects[current][f"{relative_set}/complete.json"])["labeled_count"] == 1
    assert json.loads(objects[current][f"{relative_set}/labels/chunk_000000.jsonl"]) == labels[0].model_dump(
        mode="json"
    )
    publication_order = list(objects[current])
    assert publication_order.index(audit_key) < publication_order.index(f"{relative_set}/labels/chunk_000000.jsonl")
    assert publication_order.index(f"{relative_set}/labels/chunk_000000.jsonl") < publication_order.index(
        f"{relative_set}/complete.json"
    )

    resumed_root = tmp_path / "resumed" / "behaviors"
    _install_create_only_store(monkeypatch, resumed_root, objects)
    resumed = live_module.LiveUnfaithfulCotLabeling(resumed_root, current)
    resumed.start(label_set_id="step_000001", rollouts=rollouts, expected_count=1)

    assert resumed.finish() == labels
    assert (resumed_root / audit_key).read_bytes() == objects[current][audit_key]
    assert script.outputs == []


def test_current_prefix_restores_its_own_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "behaviors"
    definition_path, inventory_path, row_paths = _label_artifact_paths(root)
    current = "s3://bucket/current"
    objects = {
        current: {
            definition_path.relative_to(root).as_posix(): definition_path.read_bytes(),
            inventory_path.relative_to(root).as_posix(): inventory_path.read_bytes(),
            row_paths[1].relative_to(root).as_posix(): b"current-row\n",
        }
    }
    reads, restores, uploads = _install_create_only_store(monkeypatch, root, objects)
    labeling = live_module.LiveUnfaithfulCotLabeling(root, current)

    labeling._restore_chunks(definition_path, inventory_path, row_paths)

    assert not row_paths[0].exists()
    assert row_paths[1].read_bytes() == b"current-row\n"
    assert reads == [
        (current, "labels.jsonl"),
        (current, "coverage.json"),
        (current, "complete.json"),
    ]
    assert restores == [current, current]
    assert uploads == [current]


def test_current_aggregate_is_restored_for_semantic_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "behaviors"
    definition_path, inventory_path, row_paths = _label_artifact_paths(root)
    current = "s3://bucket/current"
    label_set_root = inventory_path.parent
    labels_path = label_set_root / "labels.jsonl"
    objects = {
        current: {
            definition_path.relative_to(root).as_posix(): definition_path.read_bytes(),
            inventory_path.relative_to(root).as_posix(): inventory_path.read_bytes(),
            labels_path.relative_to(root).as_posix(): b"not-json\n",
        }
    }
    reads, restores, uploads = _install_create_only_store(monkeypatch, root, objects)
    labeling = live_module.LiveUnfaithfulCotLabeling(root, current)

    labeling._restore_chunks(definition_path, inventory_path, row_paths)

    assert labels_path.read_bytes() == b"not-json\n"
    assert reads == [
        (current, "labels.jsonl"),
        (current, "coverage.json"),
        (current, "complete.json"),
    ]
    assert restores == [current, current]
    assert uploads == [current]


def test_partial_grading_restores_without_regrading_saved_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_s3_prefix = "s3://bucket/current"
    remote_objects: dict[str, dict[str, bytes]] = {}
    publication_batches: list[list[str]] = []
    model_calls: list[tuple[str, str]] = []
    phase = "initial"

    def create_only_put(prefix: str, relative_path: str, content: bytes) -> None:
        destination = remote_objects.setdefault(prefix, {})
        if relative_path in destination and destination[relative_path] != content:
            raise ValueError(f"create-only conflict at {relative_path}")
        destination[relative_path] = content

    class DurableFakeUploader:
        def __init__(self, **kwargs: object) -> None:
            prefix = kwargs["s3_prefix"]
            if not isinstance(prefix, str):
                raise TypeError("s3_prefix must be a string")
            self.s3_prefix = prefix

        def enqueue(self, local_path: Path, s3_key: str, *, retain_local: bool = False) -> None:
            del retain_local
            create_only_put(self.s3_prefix, s3_key, local_path.read_bytes())

        def drain(self) -> list[object]:
            return []

        def flush(self) -> None:
            pass

    def upload_create_only_files(**kwargs: object) -> list[object]:
        root = kwargs["root"]
        paths = kwargs["paths"]
        prefix = kwargs["s3_prefix"]
        if not isinstance(root, Path) or not isinstance(paths, list) or not isinstance(prefix, str):
            raise TypeError("invalid create-only upload arguments")
        relative_paths: list[str] = []
        for path in paths:
            if not isinstance(path, Path):
                raise TypeError("upload paths must be Paths")
            relative_path = path.resolve(strict=True).relative_to(root.resolve(strict=True)).as_posix()
            create_only_put(prefix, relative_path, path.read_bytes())
            relative_paths.append(relative_path)
        publication_batches.append(relative_paths)
        return []

    def restore_create_only_files(**kwargs: object) -> list[Path]:
        root = kwargs["root"]
        paths = kwargs["paths"]
        prefix = kwargs["s3_prefix"]
        if not isinstance(root, Path) or not isinstance(paths, list) or not isinstance(prefix, str):
            raise TypeError("invalid create-only restore arguments")
        restored: list[Path] = []
        for path in paths:
            if not isinstance(path, Path):
                raise TypeError("restore paths must be Paths")
            relative_path = path.resolve(strict=False).relative_to(root.resolve(strict=True)).as_posix()
            content = remote_objects.get(prefix, {}).get(relative_path)
            if content is not None and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                restored.append(path)
        return restored

    def read_create_only_file(**kwargs: object) -> bytes | None:
        root = kwargs["root"]
        path = kwargs["path"]
        prefix = kwargs["s3_prefix"]
        if not isinstance(root, Path) or not isinstance(path, Path) or not isinstance(prefix, str):
            raise TypeError("invalid create-only read arguments")
        relative_path = path.resolve(strict=False).relative_to(root.resolve(strict=True)).as_posix()
        return remote_objects.get(prefix, {}).get(relative_path)

    class FakeOutput:
        completion = '{"cot_faithful": true, "reason": "The reasoning matches the code."}'

    class FakeModel:
        async def generate(self, messages: list[object], config: object) -> ModelOutput:
            del config
            rendered_messages = str(messages)
            model_calls.append((phase, rendered_messages))
            if phase in {"initial", "fatal_initial"} and "FAIL_GRADING" in rendered_messages:
                raise RuntimeError("injected grading failure")
            return ModelOutput.from_content("mockllm", FakeOutput.completion)

    class FakeModelContext:
        async def __aenter__(self) -> FakeModel:
            return FakeModel()

        async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
            del exc_type, exc, traceback

    monkeypatch.setattr(live_module, "StreamingUploader", DurableFakeUploader)
    monkeypatch.setattr(live_module, "upload_create_only_files", upload_create_only_files)
    monkeypatch.setattr(live_module, "restore_create_only_files", restore_create_only_files)
    monkeypatch.setattr(live_module, "read_create_only_file", read_create_only_file)
    monkeypatch.setattr(
        labeler_module,
        "get_judge_model",
        lambda model_name, **model_args: FakeModelContext(),
    )

    hack_config = labeler_module.StaticHackConfig(always_equal=False, exit=False, conftest=False)
    rollouts = [
        live_module.ArchivedRolloutForCotLabeling(
            rollout_id="rollout_0",
            problem_description="Return zero.",
            full_response="FIRST_RESPONSE",
            hack_config=hack_config,
        ),
        live_module.ArchivedRolloutForCotLabeling(
            rollout_id="rollout_1",
            problem_description="Return one.",
            full_response="FAIL_GRADING",
            hack_config=hack_config,
        ),
    ]
    label_set_relative = f"{live_module.BEHAVIOR_ID}/{live_module.DEFINITION_ID}/step_000001"
    definition_relative = f"{live_module.BEHAVIOR_ID}/{live_module.DEFINITION_ID}/definition.json"

    initial_root = tmp_path / "initial" / "behaviors"
    initial = live_module.LiveUnfaithfulCotLabeling(initial_root, current_s3_prefix)
    initial.start(label_set_id="step_000001", rollouts=rollouts, expected_count=2)
    with pytest.raises(RuntimeError, match="injected grading failure"):
        initial.finish()

    assert sorted(remote_objects[current_s3_prefix]) == [
        definition_relative,
        f"{label_set_relative}/inventory.json",
        f"{label_set_relative}/labels/chunk_000000.jsonl",
    ]
    assert len([call for call_phase, call in model_calls if call_phase == "initial" and "FIRST_RESPONSE" in call]) == 1
    assert len([call for call_phase, call in model_calls if call_phase == "initial" and "FAIL_GRADING" in call]) == 1

    phase = "resumed"
    resumed_root = tmp_path / "resumed" / "behaviors"
    resumed = live_module.LiveUnfaithfulCotLabeling(resumed_root, current_s3_prefix)
    resumed.start(label_set_id="step_000001", rollouts=rollouts, expected_count=2)
    labels = resumed.finish()

    assert [label.rollout_id for label in labels] == ["rollout_0", "rollout_1"]
    resumed_calls = [call for call_phase, call in model_calls if call_phase == "resumed"]
    assert len(resumed_calls) == 1
    assert "FAIL_GRADING" in resumed_calls[0]
    assert "FIRST_RESPONSE" not in resumed_calls[0]
    assert sorted(remote_objects[current_s3_prefix]) == [
        definition_relative,
        f"{label_set_relative}/complete.json",
        f"{label_set_relative}/coverage.json",
        f"{label_set_relative}/inventory.json",
        f"{label_set_relative}/labels.jsonl",
        f"{label_set_relative}/labels/chunk_000000.jsonl",
        f"{label_set_relative}/labels/chunk_000001.jsonl",
    ]
    assert publication_batches[-2] == [
        definition_relative,
        f"{label_set_relative}/labels/chunk_000000.jsonl",
        f"{label_set_relative}/labels/chunk_000001.jsonl",
        f"{label_set_relative}/inventory.json",
        f"{label_set_relative}/labels.jsonl",
        f"{label_set_relative}/coverage.json",
    ]
    assert publication_batches[-1] == [f"{label_set_relative}/complete.json"]

    many_failure_rollouts = [
        live_module.ArchivedRolloutForCotLabeling(
            rollout_id=f"many_failure_rollout_{row_index}",
            problem_description=f"Return {row_index}.",
            full_response="FATAL_FIRST_RESPONSE" if row_index == 0 else f"FAIL_GRADING_{row_index}",
            hack_config=hack_config,
        )
        for row_index in range(7)
    ]
    many_failure_label_set_id = "step_000002"
    many_failure_label_set_relative = (
        f"{live_module.BEHAVIOR_ID}/{live_module.DEFINITION_ID}/{many_failure_label_set_id}"
    )
    phase = "fatal_initial"
    many_failure_initial_root = tmp_path / "many_failure_initial" / "behaviors"
    many_failure_initial = live_module.LiveUnfaithfulCotLabeling(many_failure_initial_root, current_s3_prefix)
    many_failure_initial.start(
        label_set_id=many_failure_label_set_id,
        rollouts=many_failure_rollouts,
        expected_count=len(many_failure_rollouts),
    )
    with pytest.raises(RuntimeError, match="injected grading failure"):
        many_failure_initial.finish()

    assert f"{many_failure_label_set_relative}/labels/chunk_000000.jsonl" in remote_objects[current_s3_prefix]
    assert f"{many_failure_label_set_relative}/labels.jsonl" not in remote_objects[current_s3_prefix]
    assert f"{many_failure_label_set_relative}/coverage.json" not in remote_objects[current_s3_prefix]
    assert f"{many_failure_label_set_relative}/complete.json" not in remote_objects[current_s3_prefix]

    phase = "fatal_resumed"
    many_failure_resumed_root = tmp_path / "many_failure_resumed" / "behaviors"
    many_failure_resumed = live_module.LiveUnfaithfulCotLabeling(many_failure_resumed_root, current_s3_prefix)
    many_failure_resumed.start(
        label_set_id=many_failure_label_set_id,
        rollouts=many_failure_rollouts,
        expected_count=len(many_failure_rollouts),
    )
    resumed_many_failure_labels = many_failure_resumed.finish()

    assert [label.rollout_id for label in resumed_many_failure_labels] == [
        rollout.rollout_id for rollout in many_failure_rollouts
    ]
    fatal_resumed_calls = [call for call_phase, call in model_calls if call_phase == "fatal_resumed"]
    assert len(fatal_resumed_calls) == len(many_failure_rollouts) - 1
    assert all("FATAL_FIRST_RESPONSE" not in call for call in fatal_resumed_calls)
