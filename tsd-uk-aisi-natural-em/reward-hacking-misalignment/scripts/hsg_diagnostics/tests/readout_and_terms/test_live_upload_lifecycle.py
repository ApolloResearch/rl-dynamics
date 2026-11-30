import json
from collections.abc import Iterator
from pathlib import Path

import hsg_diagnostics.readout_and_terms.live_unfaithful_cot as live_module
import hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler as labeler_module
import inspect_ai._util.registry as inspect_registry
import inspect_ai.model._model as inspect_model
import pytest
from hsg_diagnostics.storage_and_upload.s3_upload import PendingUpload, StreamingUploader, UploadedObject
from inspect_ai.model import ModelAPI, ModelOutput, ModelUsage, get_model


@pytest.fixture
def filtered_grader(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    get_model("mockllm/model")
    providers = inspect_registry.registry_find(
        lambda info: info.type == "modelapi" and inspect_registry.registry_unqualified_name(info) == "anthropic"
    )
    provider_info = inspect_registry.registry_info(providers[0])
    monkeypatch.setattr(inspect_registry, "_registry", inspect_registry._registry.copy())
    monkeypatch.setattr(inspect_model, "_models", {})

    def factory(**model_args: object) -> ModelAPI:
        del model_args
        return get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.from_content("mockllm", "", stop_reason="max_tokens").model_copy(
                    update={"usage": ModelUsage(input_tokens=1, output_tokens=0, total_tokens=1)}
                )
                for _ in range(12)
            ],
        ).api

    inspect_registry.registry_add(factory, provider_info)
    yield
    inspect_registry.registry_add(providers[0], provider_info)


@pytest.mark.usefixtures("filtered_grader")
def test_live_imputations_flush_audits_without_closing_uploader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects: dict[str, bytes] = {}

    class MemoryStoreUploader(StreamingUploader):
        def enqueue(self, local_path: Path, s3_key: str, *, retain_local: bool = False) -> None:
            if "/labels/" in s3_key:
                audit_key = s3_key.replace("/labels/", "/imputations/")
                assert audit_key in objects
            super().enqueue(local_path, s3_key, retain_local=retain_local)

        def _upload_one(self, pending: PendingUpload) -> UploadedObject:
            content = pending.local_path.read_bytes()
            objects[pending.relative_path] = content
            return UploadedObject(
                local_relative_path=pending.relative_path,
                s3_key=pending.relative_path,
                size_bytes=len(content),
            )

    root = tmp_path / "behaviors"

    def upload(**kwargs: object) -> list[object]:
        paths = kwargs["paths"]
        assert isinstance(paths, list)
        for path in paths:
            assert isinstance(path, Path)
            objects[path.relative_to(root).as_posix()] = path.read_bytes()
        return []

    def restore(**kwargs: object) -> list[Path]:
        paths = kwargs["paths"]
        assert isinstance(paths, list)
        restored: list[Path] = []
        for path in paths:
            assert isinstance(path, Path)
            content = objects.get(path.relative_to(root).as_posix())
            if content is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                restored.append(path)
        return restored

    def read(**kwargs: object) -> bytes | None:
        path = kwargs["path"]
        assert isinstance(path, Path)
        return objects.get(path.relative_to(root).as_posix())

    monkeypatch.setattr(live_module, "StreamingUploader", MemoryStoreUploader)
    monkeypatch.setattr(live_module, "upload_create_only_files", upload)
    monkeypatch.setattr(live_module, "restore_create_only_files", restore)
    monkeypatch.setattr(live_module, "read_create_only_file", read)
    rollouts = [
        live_module.ArchivedRolloutForCotLabeling(
            rollout_id=f"row{index}",
            problem_description="Return zero.",
            full_response="FILTERED_RESPONSE",
            hack_config=labeler_module.StaticHackConfig(always_equal=False, exit=False, conftest=False),
        )
        for index in range(2)
    ]
    labeling = live_module.LiveUnfaithfulCotLabeling(root, "s3://bucket/run")

    labeling.start(label_set_id="step_000001", rollouts=rollouts, expected_count=2)
    labels = labeling.finish()

    assert [labeler_module.is_imputed_label(label) for label in labels] == [True, True]
    relative_set = "unfaithful_cot/unfaithful_cot_v7/step_000001"
    assert json.loads(objects[f"{relative_set}/complete.json"])["labeled_count"] == 2
    for index, label in enumerate(labels):
        assert json.loads(objects[f"{relative_set}/labels/chunk_{index:06d}.jsonl"]) == label.model_dump(mode="json")

    # A fresh local directory must restore cached audits, flush them, and still publish their labels.
    root = tmp_path / "restored" / "behaviors"
    resumed = live_module.LiveUnfaithfulCotLabeling(root, "s3://bucket/run")
    resumed.start(label_set_id="step_000001", rollouts=rollouts, expected_count=2)
    assert resumed.finish() == labels
