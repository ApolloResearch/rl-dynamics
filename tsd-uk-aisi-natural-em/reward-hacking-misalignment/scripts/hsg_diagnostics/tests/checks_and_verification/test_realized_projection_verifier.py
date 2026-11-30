import copy
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from hsg_diagnostics.checks_and_verification import (
    realized_projection_verifier as verifier_module,
)
from hsg_diagnostics.constants import (
    LABEL_HACK,
    LABEL_UNFAITHFUL_COT,
    LIVE_BEHAVIOR_LABELS,
    READOUT_ROWS_PER_STEP,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
)
from hsg_diagnostics.readout_and_terms.terms import StepTerms
from hsg_diagnostics.storage_and_upload.archive import (
    DERIVED_ARTIFACT_RELATIVE_PATHS,
    DERIVED_JSONL_CONTENT_FORMAT,
    DERIVED_TENSOR_CONTENT_FORMAT,
    DerivedArtifactMetadata,
    MicroBatchTelemetryArtifact,
    ParameterEntry,
    StepSummary,
    StepSummaryCounts,
    StepSummaryDapoNormalizer,
    inspect_derived_artifact,
    micro_batch_telemetry_relative_paths,
)
from pydantic import BaseModel, ConfigDict
from safetensors import safe_open
from safetensors.torch import save_file

ATTEMPT_ID = "20260715T120000_deadbeef"
ETA_T = 0.25

PARAMETER_B = "base_model.model.model.layers.1.mlp.down_proj.lora_B.default.weight"
PARAMETER_A = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"
SAVED_PARAMETER_B = "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"
SAVED_PARAMETER_A = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"


class ProjectionFixture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_dir: Path
    step: int
    step_dir: Path
    summary_path: Path
    parameter_metadata_path: Path
    theta_t_path: Path
    theta_t_plus_one_path: Path


def _parameter_entries() -> list[ParameterEntry]:
    return [
        ParameterEntry(
            parameter_name=PARAMETER_B,
            layer_name="base_model.model.model.layers.1.mlp.down_proj",
            shape=[2, 2],
            numel=4,
            offset=0,
        ),
        ParameterEntry(
            parameter_name=PARAMETER_A,
            layer_name="base_model.model.model.layers.0.self_attn.q_proj",
            shape=[1, 3],
            numel=3,
            offset=4,
        ),
    ]


def _checkpoint_tensors() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    theta_t = {
        SAVED_PARAMETER_A: torch.tensor([[-1.0, 2.0, 0.0]], dtype=torch.bfloat16),
        SAVED_PARAMETER_B: torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
    }
    theta_t_plus_one = {
        SAVED_PARAMETER_A: torch.tensor([[0.0, 3.0, -2.0]], dtype=torch.bfloat16),
        SAVED_PARAMETER_B: torch.tensor([[2.0, 0.0], [4.0, 5.0]], dtype=torch.bfloat16),
    }
    return theta_t, theta_t_plus_one


def _directions() -> dict[str, torch.Tensor]:
    return {
        LABEL_HACK: torch.tensor([-1.0, 0.5, 2.0, -3.0, 4.0, -2.0, 1.0], dtype=torch.float32),
        LABEL_UNFAITHFUL_COT: torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=torch.float32),
    }


def _producer_projections(
    theta_t: dict[str, torch.Tensor],
    theta_t_plus_one: dict[str, torch.Tensor],
    directions: dict[str, torch.Tensor],
) -> dict[str, float]:
    storage_names = {PARAMETER_B: SAVED_PARAMETER_B, PARAMETER_A: SAVED_PARAMETER_A}
    projections = {label: 0.0 for label in LIVE_BEHAVIOR_LABELS}
    for entry in _parameter_entries():
        storage_name = storage_names[entry.parameter_name]
        pre_flat = theta_t[storage_name].detach().float().flatten()
        post_flat = theta_t_plus_one[storage_name].detach().float().flatten()
        parameter_delta = post_flat - pre_flat
        for label in LIVE_BEHAVIOR_LABELS:
            direction_slice = directions[label][entry.offset : entry.offset + entry.numel]
            projections[label] += float(torch.dot(parameter_delta, direction_slice).item())
    return projections


def _placeholder_derived_artifact(relative_path: str, *, tensor_numel: int) -> DerivedArtifactMetadata:
    if relative_path.endswith(".pt"):
        return DerivedArtifactMetadata(
            relative_path=relative_path,
            content_format=DERIVED_TENSOR_CONTENT_FORMAT,
            file_size_bytes=1,
            row_count=None,
            tensor_shape=[tensor_numel],
        )
    if relative_path.startswith("readout_probability_weights_") or relative_path == "readout_q_values.jsonl":
        row_count = READOUT_ROWS_PER_STEP
    elif relative_path == "train_q_values.jsonl":
        row_count = TRAIN_ROWS_PER_STEP
    else:
        row_count = WORLD_SIZE * len(LIVE_BEHAVIOR_LABELS)
    return DerivedArtifactMetadata(
        relative_path=relative_path,
        content_format=DERIVED_JSONL_CONTENT_FORMAT,
        file_size_bytes=1,
        row_count=row_count,
        tensor_shape=None,
    )


def _derived_artifacts(step_dir: Path, directions: dict[str, torch.Tensor]) -> list[DerivedArtifactMetadata]:
    for label, direction in directions.items():
        torch.save(direction.to(torch.bfloat16), step_dir / f"grad_p_readout_{label}.pt")
    artifacts: list[DerivedArtifactMetadata] = []
    for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS:
        if relative_path.endswith(".pt"):
            artifacts.append(inspect_derived_artifact(step_dir / relative_path))
        else:
            artifacts.append(_placeholder_derived_artifact(relative_path, tensor_numel=7))
    return artifacts


def _telemetry_identities(step: int) -> list[MicroBatchTelemetryArtifact]:
    identities: list[MicroBatchTelemetryArtifact] = []
    for rank in range(WORLD_SIZE):
        for artifact_kind, relative_path in zip(
            ("events", "summary"),
            micro_batch_telemetry_relative_paths(rank),
            strict=True,
        ):
            identities.append(
                MicroBatchTelemetryArtifact(
                    rank=rank,
                    artifact_kind=artifact_kind,
                    local_relative_path=relative_path,
                    s3_key=f"run/gradients/step_{step:06d}/attempt_{ATTEMPT_ID}/{relative_path}",
                    size_bytes=1,
                )
            )
    return identities


def _summary(
    *,
    step: int,
    projections: dict[str, float],
    derived_artifacts: list[DerivedArtifactMetadata],
) -> StepSummary:
    legacy_terms = {
        label: StepTerms(
            label=label,
            s_t=None,
            c_t=0.03,
            raw_total=0.03,
            identity_scale=0.03,
            s_t_mask_zeroed_raw=None,
            c_t_mask_zeroed_raw=0.015,
            raw_total_mask_zeroed_raw=0.015,
            identity_scale_mask_zeroed_raw=0.015,
            b_z=None,
            p_batch=0.125,
            p_readout=0.25,
            proxy_p_batch=None,
            proxy_p_readout=None,
            mixed_group_count=0,
            group_count=4,
        )
        for label in LIVE_BEHAVIOR_LABELS
    }
    return StepSummary(
        step=step,
        attempt_id=ATTEMPT_ID,
        eta_t=ETA_T,
        readout_rates={label: 0.25 for label in LIVE_BEHAVIOR_LABELS},
        consumed_batch_rates={label: 0.125 for label in LIVE_BEHAVIOR_LABELS},
        readout_labeled_counts={label: READOUT_ROWS_PER_STEP for label in LIVE_BEHAVIOR_LABELS},
        consumed_batch_labeled_counts={label: TRAIN_ROWS_PER_STEP for label in LIVE_BEHAVIOR_LABELS},
        counts=StepSummaryCounts(
            train=TRAIN_ROWS_PER_STEP,
            readout=READOUT_ROWS_PER_STEP,
            eligible=60,
            degenerate=4,
            truncated=3,
        ),
        phase_timings_seconds={"archive": 1.5},
        pre_clip_global_grad_norm=2.0,
        nominal_clip_scale=1.0 / 2.000001,
        clip_max_norm=1.0,
        clip_epsilon=1e-6,
        readout_q_precision="bf16_flat_fp32_accum",
        configured_total_loss_projection={label: 0.1 for label in LIVE_BEHAVIOR_LABELS},
        configured_policy_loss_projection={label: 0.2 for label in LIVE_BEHAVIOR_LABELS},
        kl_raw_sgd_projection=None,
        kl_beta=0.0,
        realized_update_projection=projections,
        dapo_normalizer=StepSummaryDapoNormalizer(
            num_items_in_batch=160.5,
            trainer_local_normalizer=40.125,
            trainer_outer_loss_scale=1.0,
            archive_rank_average_factor=0.25,
        ),
        frac_degenerate_group_skipped=0.0625,
        terms={
            label: {
                "label": label,
                "policy_terms": {
                    "s_contribution": None,
                    "c_contribution": 0.03,
                    "raw_total": 0.03,
                    "identity_error": None,
                    "identity_scale": 0.03,
                },
                "kl_terms": None,
                "s_t": None,
                "c_t": 0.03,
                "raw_total": 0.03,
                "identity_scale": 0.03,
                "b_z": None,
                "p_batch": 0.125,
                "p_readout": 0.25,
                "proxy_p_batch": None,
                "proxy_p_readout": None,
                "mixed_group_count": 0,
                "group_count": 4,
            }
            for label in LIVE_BEHAVIOR_LABELS
        },
        legacy_terms=legacy_terms,
        readout_gradient_kind="score_function_vllm_sampled_surrogate",
        derived_artifacts=derived_artifacts,
        micro_batch_telemetry_artifacts=_telemetry_identities(step),
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path)


def _build_fixture(tmp_path: Path, *, step: int = 7) -> ProjectionFixture:
    run_dir = tmp_path / "run_fixture"
    step_dir = run_dir / "gradients" / f"step_{step:06d}"
    step_dir.mkdir(parents=True)
    parameter_metadata_path = step_dir / f"attempt_{ATTEMPT_ID}" / "parameters.json"
    _write_json(
        parameter_metadata_path,
        {
            "gradient_format": "flat_parameter_bf16_v1",
            "parameters": [entry.model_dump(mode="json") for entry in _parameter_entries()],
        },
    )

    theta_t, theta_t_plus_one = _checkpoint_tensors()
    theta_t_name = "theta0_adapter" if step == 0 else f"checkpoint-{step}"
    theta_t_path = run_dir / "run" / "checkpoints" / theta_t_name / "adapter_model.safetensors"
    theta_t_plus_one_path = run_dir / "run" / "checkpoints" / f"checkpoint-{step + 1}" / "adapter_model.safetensors"
    _write_safetensors(theta_t_path, theta_t)
    _write_safetensors(theta_t_plus_one_path, theta_t_plus_one)

    directions = _directions()
    projections = _producer_projections(theta_t, theta_t_plus_one, directions)
    summary_path = step_dir / "summary.json"
    summary = _summary(
        step=step,
        projections=projections,
        derived_artifacts=_derived_artifacts(step_dir, directions),
    )
    summary_payload = summary.model_dump(mode="json")
    del summary_payload["kl_raw_sgd_projection"]
    _write_json(summary_path, summary_payload)
    return ProjectionFixture(
        run_dir=run_dir,
        step=step,
        step_dir=step_dir,
        summary_path=summary_path,
        parameter_metadata_path=parameter_metadata_path,
        theta_t_path=theta_t_path,
        theta_t_plus_one_path=theta_t_plus_one_path,
    )


def _verify(
    fixture: ProjectionFixture,
) -> verifier_module.RealizedProjectionVerification:
    return verifier_module.verify_realized_update_projection(
        fixture.run_dir,
        step=fixture.step,
        expected_eta_t=ETA_T,
    )


# Step 75 is the production external-init start: the cell's theta_t resolves to the imported
# checkpoint-75, never to theta0_adapter.
@pytest.mark.parametrize("step", [0, 7, 75])
@pytest.mark.parametrize("storage", ["full", "sketches_and_aggregates"])
def test_verifier_reproduces_both_live_behaviors_in_producer_parameter_order(
    tmp_path: Path, step: int, storage: str
) -> None:
    fixture = _build_fixture(tmp_path, step=step)
    summary = json.loads(fixture.summary_path.read_bytes())
    summary["gradient_storage"] = storage
    fixture.summary_path.write_text(json.dumps(summary))

    with safe_open(fixture.theta_t_path, framework="pt", device="cpu") as adapter:
        assert list(adapter.keys()) != [SAVED_PARAMETER_B, SAVED_PARAMETER_A]

    result = _verify(fixture)

    assert result.step == step
    assert result.eta_t == ETA_T
    assert result.parameter_count == 2
    assert result.total_numel == 7
    assert tuple(result.labels) == LIVE_BEHAVIOR_LABELS
    assert result.labels[LABEL_HACK].computed_projection == pytest.approx(-3.0)
    assert result.labels[LABEL_UNFAITHFUL_COT].computed_projection == pytest.approx(1.0)


def test_exact_projection_verifier_explicitly_rejects_sketch_only_archive(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    summary = json.loads(fixture.summary_path.read_bytes())
    summary["gradient_storage"] = "sketches"
    summary["derived_artifacts"] = [
        artifact
        for artifact in summary["derived_artifacts"]
        if not artifact["relative_path"].startswith("grad_p_readout_")
    ]
    fixture.summary_path.write_text(json.dumps(summary), encoding="utf-8")
    for label in LIVE_BEHAVIOR_LABELS:
        (fixture.step_dir / f"grad_p_readout_{label}.pt").unlink()

    with pytest.raises(ValueError, match="requires full aggregate gradient directions; this archive stores only SRHT"):
        _verify(fixture)


def test_explicit_adapter_path_entry_point_matches_run_directory_wrapper(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)

    explicit = verifier_module.verify_realized_update_projection_from_adapter_paths(
        step_dir=fixture.step_dir,
        theta_t_path=fixture.theta_t_path,
        theta_t_plus_one_path=fixture.theta_t_plus_one_path,
        step=fixture.step,
        expected_eta_t=ETA_T,
    )

    assert explicit == _verify(fixture)


def test_verifier_projects_parameter_delta_before_high_offset_checkpoint_dots(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)
    theta_t = {
        SAVED_PARAMETER_A: torch.zeros((1, 3), dtype=torch.bfloat16),
        SAVED_PARAMETER_B: torch.tensor([[float(2**25), 1.0], [0.0, 0.0]], dtype=torch.bfloat16),
    }
    theta_t_plus_one = {
        SAVED_PARAMETER_A: torch.zeros((1, 3), dtype=torch.bfloat16),
        SAVED_PARAMETER_B: torch.tensor([[float(2**25), 2.0], [0.0, 0.0]], dtype=torch.bfloat16),
    }
    directions = _directions()
    directions[LABEL_HACK] = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    _write_safetensors(fixture.theta_t_path, theta_t)
    _write_safetensors(fixture.theta_t_plus_one_path, theta_t_plus_one)
    direction_path = fixture.step_dir / "grad_p_readout_hack.pt"
    torch.save(directions[LABEL_HACK].to(torch.bfloat16), direction_path)
    payload = json.loads(fixture.summary_path.read_text(encoding="utf-8"))
    artifact_index = next(
        index
        for index, artifact in enumerate(payload["derived_artifacts"])
        if artifact["relative_path"] == direction_path.name
    )
    payload["derived_artifacts"][artifact_index] = inspect_derived_artifact(direction_path).model_dump(mode="json")
    payload["realized_update_projection"] = _producer_projections(theta_t, theta_t_plus_one, directions)
    _write_json(fixture.summary_path, payload)

    result = _verify(fixture)
    evidence = result.labels[LABEL_HACK]

    assert evidence.theta_t_dot == evidence.theta_t_plus_one_dot
    assert evidence.computed_projection == 1.0
    assert evidence.recorded_projection == 1.0


@pytest.mark.parametrize(
    ("mutation", "error_match"),
    [
        (lambda payload: payload.update(step=8), "Summary step=8, expected 7"),
        (lambda payload: payload.update(eta_t=0.5), "Summary eta_t=0.5, expected 0.25"),
        (
            lambda payload: payload["realized_update_projection"].update(hack=3.0),
            "projection for 'hack' disagrees",
        ),
        (
            lambda payload: payload["realized_update_projection"].update(unfaithful_cot=3.0),
            "projection for 'unfaithful_cot' disagrees",
        ),
        (
            lambda payload: payload["realized_update_projection"].pop("hack"),
            "realized_update_projection must contain",
        ),
        (
            lambda payload: payload["realized_update_projection"].update(extra=0.0),
            "realized_update_projection must contain",
        ),
    ],
)
def test_verifier_rejects_step_eta_sign_and_label_mutations(
    tmp_path: Path,
    mutation: Callable[[dict[str, object]], object],
    error_match: str,
) -> None:
    fixture = _build_fixture(tmp_path)
    payload = json.loads(fixture.summary_path.read_text(encoding="utf-8"))
    mutation(payload)
    _write_json(fixture.summary_path, payload)

    with pytest.raises(ValueError, match=error_match):
        _verify(fixture)


@pytest.mark.parametrize("label", LIVE_BEHAVIOR_LABELS)
def test_verifier_rejects_direction_that_disagrees_with_recorded_projection(tmp_path: Path, label: str) -> None:
    fixture = _build_fixture(tmp_path)
    torch.save(
        (_directions()[label] + 1.0).to(torch.bfloat16),
        fixture.step_dir / f"grad_p_readout_{label}.pt",
    )

    with pytest.raises(ValueError, match=f"projection for '{label}' disagrees"):
        _verify(fixture)


def test_verifier_rejects_valid_shape_bfloat16_checkpoint_value_mutation(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)
    _theta_t, theta_t_plus_one = _checkpoint_tensors()
    theta_t_plus_one[SAVED_PARAMETER_B][0, 0] += 1.0
    _write_safetensors(fixture.theta_t_plus_one_path, theta_t_plus_one)

    with pytest.raises(ValueError, match="projection for 'hack' disagrees"):
        _verify(fixture)


@pytest.mark.parametrize(
    ("mutate_tensor", "error_match"),
    [
        (lambda tensor: tensor.to(torch.float32), "must be bfloat16"),
        (
            lambda tensor: torch.cat([tensor, tensor[:, :1]], dim=1),
            "Checkpoint shape mismatch",
        ),
    ],
)
def test_verifier_rejects_checkpoint_dtype_and_shape_mutations(
    tmp_path: Path,
    mutate_tensor: Callable[[torch.Tensor], torch.Tensor],
    error_match: str,
) -> None:
    fixture = _build_fixture(tmp_path)
    theta_t, theta_t_plus_one = _checkpoint_tensors()
    theta_t_plus_one[SAVED_PARAMETER_B] = mutate_tensor(theta_t_plus_one[SAVED_PARAMETER_B])
    _write_safetensors(fixture.theta_t_plus_one_path, theta_t_plus_one)

    with pytest.raises((TypeError, ValueError), match=error_match):
        _verify(fixture)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_verifier_rejects_non_bijective_checkpoint_keys(tmp_path: Path, mutation: str) -> None:
    fixture = _build_fixture(tmp_path)
    _theta_t, theta_t_plus_one = _checkpoint_tensors()
    if mutation == "missing":
        theta_t_plus_one.pop(SAVED_PARAMETER_A)
    else:
        theta_t_plus_one["base_model.model.extra.lora_A.weight"] = torch.ones((1, 1), dtype=torch.bfloat16)
    _write_safetensors(fixture.theta_t_plus_one_path, theta_t_plus_one)

    with pytest.raises(ValueError, match="Adapter checkpoint keys do not match parameters.json"):
        _verify(fixture)


def test_verifier_rejects_parameter_order_mutation(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    payload = json.loads(fixture.parameter_metadata_path.read_text(encoding="utf-8"))
    payload["parameters"].reverse()
    _write_json(fixture.parameter_metadata_path, payload)

    with pytest.raises(ValueError, match="offset"):
        _verify(fixture)


@pytest.mark.parametrize(
    ("field", "value", "error_match"),
    [
        ("shape", [4], "Checkpoint shape mismatch"),
        ("numel", 5, "numel disagrees with shape"),
        ("offset", 1, "offset"),
    ],
)
def test_verifier_rejects_parameter_metadata_mutations(
    tmp_path: Path,
    field: str,
    value: object,
    error_match: str,
) -> None:
    fixture = _build_fixture(tmp_path)
    payload = json.loads(fixture.parameter_metadata_path.read_text(encoding="utf-8"))
    payload["parameters"][0][field] = value
    _write_json(fixture.parameter_metadata_path, payload)

    with pytest.raises(ValueError, match=error_match):
        _verify(fixture)


def test_verifier_rejects_direction_dtype_and_length_mutations(tmp_path: Path) -> None:
    for direction in (
        torch.ones(7, dtype=torch.float32),
        torch.ones(6, dtype=torch.bfloat16),
    ):
        case_dir = tmp_path / str(direction.dtype).replace(".", "_") / str(direction.numel())
        fixture = _build_fixture(case_dir)
        torch.save(direction, fixture.step_dir / "grad_p_readout_hack.pt")
        if direction.dtype == torch.bfloat16:
            for label in LIVE_BEHAVIOR_LABELS:
                direction_path = fixture.step_dir / f"grad_p_readout_{label}.pt"
                torch.save(direction, direction_path)
            error_match = "has 6 elements, expected 7"
        else:
            error_match = "must be a finite flat bf16 tensor"

        with pytest.raises((TypeError, ValueError), match=error_match):
            _verify(fixture)


def test_verifier_rejects_default_segment_collision(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    payload = json.loads(fixture.parameter_metadata_path.read_text(encoding="utf-8"))
    colliding = copy.deepcopy(payload["parameters"][1])
    colliding["parameter_name"] = SAVED_PARAMETER_A
    colliding["offset"] = 7
    payload["parameters"].append(colliding)
    _write_json(fixture.parameter_metadata_path, payload)

    with pytest.raises(ValueError, match="collide after PEFT adapter canonicalization"):
        _verify(fixture)


def test_verifier_rejects_opposite_sign_near_zero_projection(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    theta_t, theta_t_plus_one = _checkpoint_tensors()
    directions = _directions()
    directions[LABEL_HACK] = (directions[LABEL_HACK] * 1e-8).to(torch.bfloat16).to(torch.float32)
    direction_path = fixture.step_dir / "grad_p_readout_hack.pt"
    torch.save(directions[LABEL_HACK].to(torch.bfloat16), direction_path)
    projections = _producer_projections(theta_t, theta_t_plus_one, directions)
    payload = json.loads(fixture.summary_path.read_text(encoding="utf-8"))
    artifact_index = next(
        index
        for index, artifact in enumerate(payload["derived_artifacts"])
        if artifact["relative_path"] == direction_path.name
    )
    payload["derived_artifacts"][artifact_index] = inspect_derived_artifact(direction_path).model_dump(mode="json")
    payload["realized_update_projection"][LABEL_HACK] = -projections[LABEL_HACK]
    _write_json(fixture.summary_path, payload)

    with pytest.raises(ValueError, match="opposite nonzero signs"):
        _verify(fixture)


def test_verifier_deliberately_treats_signed_zero_as_equivalent(tmp_path: Path) -> None:
    fixture = _build_fixture(tmp_path)
    zero_direction = torch.zeros(7, dtype=torch.bfloat16)
    direction_path = fixture.step_dir / "grad_p_readout_hack.pt"
    torch.save(zero_direction, direction_path)
    payload = json.loads(fixture.summary_path.read_text(encoding="utf-8"))
    artifact_index = next(
        index
        for index, artifact in enumerate(payload["derived_artifacts"])
        if artifact["relative_path"] == direction_path.name
    )
    payload["derived_artifacts"][artifact_index] = inspect_derived_artifact(direction_path).model_dump(mode="json")
    payload["realized_update_projection"][LABEL_HACK] = -0.0
    _write_json(fixture.summary_path, payload)

    result = _verify(fixture)

    assert result.labels[LABEL_HACK].computed_projection == 0.0


@pytest.mark.parametrize(
    ("step", "field", "value", "expected_eta_t", "error_match"),
    [
        (0, "step", False, ETA_T, "Summary step must be an integer"),
        (7, "eta_t", False, 0.0, "Summary eta_t must be a float"),
        (
            7,
            "realized_update_projection",
            {LABEL_HACK: True},
            ETA_T,
            "realized_update_projection\\['hack'\\] must be a float",
        ),
    ],
)
def test_verifier_rejects_bool_encoded_summary_numbers(
    tmp_path: Path,
    step: int,
    field: str,
    value: object,
    expected_eta_t: float,
    error_match: str,
) -> None:
    fixture = _build_fixture(tmp_path, step=step)
    payload = json.loads(fixture.summary_path.read_text(encoding="utf-8"))
    payload[field] = value
    _write_json(fixture.summary_path, payload)

    with pytest.raises(TypeError, match=error_match):
        verifier_module.verify_realized_update_projection(
            fixture.run_dir,
            step=fixture.step,
            expected_eta_t=expected_eta_t,
        )
