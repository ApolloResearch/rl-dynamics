from pathlib import Path

import pytest
import yaml
from hsg_diagnostics.constants import ReadoutImportanceSampling, readout_gradient_kind_for
from hsg_diagnostics.launch import LaunchOrchestrationError, validate_resume_instrumentation
from hsg_diagnostics.launching.launch_config import LaunchRequest
from hsg_diagnostics.tests.launching.test_gradient_storage_policy import _request, _saved_run


@pytest.mark.parametrize("stored_mode", ["sequence_cap10", "none"])
@pytest.mark.parametrize("requested_mode", ["sequence_cap10", "none"])
def test_resume_requires_same_readout_estimator_before_worker_start(
    tmp_path: Path, stored_mode: ReadoutImportanceSampling, requested_mode: ReadoutImportanceSampling
) -> None:
    payload = _request(tmp_path, mode="resume").model_dump(mode="python")
    payload["trainer"]["readout_importance_sampling"] = requested_mode
    request = LaunchRequest.model_validate(payload)
    saved = _saved_run(request, storage=request.trainer.gradient_storage, sketches=request.trainer.gradient_sketches)
    saved = saved.model_copy(
        update={
            "instrumentation": saved.instrumentation.model_copy(
                update={"readout_gradient_kind": readout_gradient_kind_for(stored_mode)}
            )
        }
    )
    request.run_artifact_dir.mkdir(parents=True)
    (request.run_artifact_dir / "config.yaml").write_text(yaml.safe_dump(saved.model_dump(mode="json")))
    if stored_mode == requested_mode:
        validate_resume_instrumentation(request)
    else:
        with pytest.raises(LaunchOrchestrationError, match="Resume readout estimator differs"):
            validate_resume_instrumentation(request)


def test_historical_launch_request_keeps_cap10_default(tmp_path: Path) -> None:
    request = _request(tmp_path, mode="fresh")
    assert request.trainer.readout_importance_sampling == "sequence_cap10"
    payload = request.model_dump(mode="python")
    assert "readout_importance_sampling" not in payload["trainer"]
    payload["trainer"]["readout_importance_sampling"] = "token_mask"
    with pytest.raises(ValueError, match="sequence_cap10"):
        LaunchRequest.model_validate(payload)


@pytest.mark.parametrize("stored_mode", [None, "merged_bf16", "unmerged_lora"])
@pytest.mark.parametrize("requested_mode", ["merged_bf16", "unmerged_lora"])
def test_resume_rejects_changed_sampler_before_worker_start(
    tmp_path: Path, stored_mode: str | None, requested_mode: str
) -> None:
    payload = _request(tmp_path, mode="resume").model_dump(mode="python")
    payload["model"]["sampler_adapter_mode"] = requested_mode
    request = LaunchRequest.model_validate(payload)
    saved = _saved_run(request, storage=request.trainer.gradient_storage, sketches=request.trainer.gradient_sketches)
    saved = saved.model_copy(update={"sampler_adapter_mode": stored_mode})
    request.run_artifact_dir.mkdir(parents=True)
    (request.run_artifact_dir / "config.yaml").write_text(yaml.safe_dump(saved.model_dump(mode="json")))
    if (stored_mode or "merged_bf16") == requested_mode:
        validate_resume_instrumentation(request)
    else:
        with pytest.raises(LaunchOrchestrationError, match="sampler adapter mode differs"):
            validate_resume_instrumentation(request)
