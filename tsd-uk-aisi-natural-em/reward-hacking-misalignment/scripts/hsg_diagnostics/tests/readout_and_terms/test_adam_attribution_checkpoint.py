from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import BinaryIO

import pytest
import torch
from hsg_diagnostics.readout_and_terms.adam_attribution import (
    AdamChannelAttributor,
    _AttributionCheckpoint,
    adam_attribution_checkpoint_path,
)
from hsg_diagnostics.storage_and_upload.archive import (
    AdamAttributionSummary,
    ParameterEntry,
    ParameterSchema,
)
from pydantic import BaseModel, ConfigDict


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.zeros(3))
        self.lora_B = torch.nn.Parameter(torch.zeros(2))


def _partition_numel(parameter: torch.Tensor) -> int:
    return parameter.numel()


class _ZeroOptimizer:
    def __init__(self, model: _TinyModel, initial_optimizer_step: int) -> None:
        parameters = list(model.parameters())
        self.fp16_groups = [[parameter] for parameter in parameters]
        self.fp32_partitioned_groups_flat = [
            torch.nn.Parameter(torch.zeros_like(parameter)) for parameter in parameters
        ]
        self.sub_group_to_group_id = [0, 1]
        self.optimizer = torch.optim.AdamW(
            [{"params": [parameter]} for parameter in self.fp32_partitioned_groups_flat],
            lr=0.03,
            betas=(0.7, 0.9),
            eps=0.01,
            weight_decay=0.0,
        )
        for parameter in self.fp32_partitioned_groups_flat:
            self.optimizer.state[parameter] = {
                "step": torch.tensor(float(initial_optimizer_step)),
                "exp_avg": torch.full_like(parameter, 0.15 if initial_optimizer_step else 0.0),
                "exp_avg_sq": torch.full_like(parameter, 0.04 if initial_optimizer_step else 0.0),
            }


class _Engine(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    optimizer: _ZeroOptimizer


class _Harness:
    def __init__(self, initial_optimizer_step: int) -> None:
        model = _TinyModel()
        entries: list[ParameterEntry] = []
        offset = 0
        for name, parameter in model.named_parameters():
            parameter.partition_numel = partial(_partition_numel, parameter)  # type: ignore[attr-defined]
            entries.append(
                ParameterEntry(
                    parameter_name=name,
                    layer_name=name,
                    shape=list(parameter.shape),
                    numel=parameter.numel(),
                    offset=offset,
                )
            )
            offset += parameter.numel()
        self.zero = _ZeroOptimizer(model, initial_optimizer_step)
        self.attributor = AdamChannelAttributor(
            model=model,
            schema=ParameterSchema(
                parameters=entries, total_numel=offset, dtype="bfloat16", format="flat_parameter_bf16_v1"
            ),
            deepspeed_engine=_Engine(optimizer=self.zero),
        )

    def advance(self, diagnostic_step: int, labels: tuple[str, ...], *, kl_fraction: float) -> AdamAttributionSummary:
        total = torch.tensor([0.4, -0.7, 0.9, 0.2, -0.3]) * (diagnostic_step + 1)
        policy_s = {
            label: total * (0.2 + index * 0.15) + torch.tensor([0.1, 0.0, -0.2, 0.3, 0.0])
            for index, label in enumerate(labels)
        }
        kl_s = {label: total * kl_fraction * (0.32 + index * 0.12) for index, label in enumerate(labels)}
        readouts = {
            label: torch.tensor([0.3, -0.4, 0.7, -0.5, 0.8]) + (diagnostic_step + index) * 0.01
            for index, label in enumerate(labels)
        }
        norm = float(total.norm().item())
        clip_scale = min(1.0, 0.8 / (norm + 1e-6))
        learning_rate = 0.03 / (diagnostic_step + 1)
        self.attributor.begin_cell(diagnostic_step)
        self.attributor.retain_global_directions("total", {"total": total})
        self.attributor.retain_global_directions("kl_total", {"total": total * kl_fraction})
        self.attributor.retain_global_directions("policy_s", policy_s)
        self.attributor.retain_global_directions("kl_s", kl_s)
        parameters = self.zero.fp32_partitioned_groups_flat
        before = torch.cat([parameter.detach().clone() for parameter in parameters])
        offset = 0
        for group, parameter in zip(self.zero.optimizer.param_groups, parameters, strict=True):
            group["lr"] = learning_rate
            parameter.grad = total[offset : offset + parameter.numel()] * clip_scale
            offset += parameter.numel()
        self.zero.optimizer.step()
        self.zero.optimizer.zero_grad(set_to_none=True)
        delta = torch.cat([parameter.detach() for parameter in parameters]) - before
        return self.attributor.finish_cell(
            diagnostic_step=diagnostic_step,
            applied_learning_rate=learning_rate,
            pre_clip_global_grad_norm=norm,
            max_grad_norm=0.8,
            reference_directions=readouts,
            realized_update_projections={
                label: float(torch.dot(readout, delta)) for label, readout in readouts.items()
            },
        )

    def restored_optimizer(self) -> "_Harness":
        restored = _Harness(initial_optimizer_step=0)
        restored.zero.optimizer.load_state_dict(deepcopy(self.zero.optimizer.state_dict()))
        with torch.no_grad():
            for destination, source in zip(
                restored.zero.fp32_partitioned_groups_flat, self.zero.fp32_partitioned_groups_flat, strict=True
            ):
                destination.copy_(source)
        return restored


@pytest.fixture(autouse=True)
def _cpu_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op: None)


@pytest.mark.parametrize("initial_optimizer_step", [0, 11])
@pytest.mark.parametrize("labels", [("hack",), ("hack", "unfaithful_cot")])
def test_repeated_checkpoint_resume_matches_every_uninterrupted_channel(
    tmp_path: Path, initial_optimizer_step: int, labels: tuple[str, ...]
) -> None:
    uninterrupted = _Harness(initial_optimizer_step)
    resumed = _Harness(initial_optimizer_step)
    assert not resumed.attributor.has_completed_state
    for diagnostic_step in range(6):
        expected = uninterrupted.advance(diagnostic_step, labels, kl_fraction=0.25)
        actual = resumed.advance(diagnostic_step, labels, kl_fraction=0.25)
        assert actual.model_dump() == expected.model_dump()
        assert actual.attribution_epoch_start_step == 0
        assert actual.optimizer_step == initial_optimizer_step + diagnostic_step + 1
        assert actual.clip_scale < 1
        if initial_optimizer_step:
            assert actual.labels["hack"].initial_memory.update_projection != 0
        else:
            assert actual.labels["hack"].initial_memory.update_projection == pytest.approx(0.0, abs=1e-8)
        if diagnostic_step in {1, 3}:
            checkpoint_directory = tmp_path / f"checkpoint-{diagnostic_step + 1}"
            resumed.attributor.save_checkpoint(checkpoint_directory, optimizer_updates=diagnostic_step + 1)
            restored = resumed.restored_optimizer()
            restored.attributor.load_checkpoint(checkpoint_directory, optimizer_updates=diagnostic_step + 1)
            assert restored.attributor.has_completed_state
            assert restored.attributor.retained_state_bytes == resumed.attributor.retained_state_bytes
            resumed = restored


def test_checkpoint_retains_nonzero_epoch_and_optimizer_step_offset(tmp_path: Path) -> None:
    original = _Harness(initial_optimizer_step=11)
    original.advance(7, ("hack",), kl_fraction=0.25)
    checkpoint_directory = tmp_path / "checkpoint-8"
    original.attributor.save_checkpoint(checkpoint_directory, optimizer_updates=8)
    resumed = original.restored_optimizer()
    resumed.attributor.load_checkpoint(checkpoint_directory, optimizer_updates=8)
    expected = original.advance(8, ("hack",), kl_fraction=0.25)
    actual = resumed.advance(8, ("hack",), kl_fraction=0.25)
    assert actual.model_dump() == expected.model_dump()
    assert actual.attribution_epoch_start_step == 7
    assert actual.optimizer_step == 13


def test_adding_em_preserves_parent_channels_and_keeps_inherited_memory_separate(tmp_path: Path) -> None:
    labels = ("hack", "unfaithful_cot")
    em_labels = (*labels, "emergent_misalignment")
    parent = _Harness(initial_optimizer_step=0)
    parent.advance(0, labels, kl_fraction=0.25)
    parent.advance(1, labels, kl_fraction=0.25)
    parent_checkpoint = tmp_path / "parent" / "checkpoint-2"
    parent.attributor.save_checkpoint(parent_checkpoint, optimizer_updates=2)
    child = parent.restored_optimizer()
    child.attributor.load_checkpoint(parent_checkpoint, optimizer_updates=2, expected_labels=em_labels)
    independent_new_epoch = parent.restored_optimizer()
    expected_new_epoch = independent_new_epoch.advance(2, em_labels, kl_fraction=0.25)
    expected_parent = parent.advance(2, labels, kl_fraction=0.25)
    actual = child.advance(2, em_labels, kl_fraction=0.25)
    assert actual.labels["hack"] == expected_parent.labels["hack"]
    assert actual.labels["unfaithful_cot"] == expected_parent.labels["unfaithful_cot"]
    em = actual.labels["emergent_misalignment"]
    assert em.initial_memory.update_projection != 0
    assert em.policy_s.update_projection == pytest.approx(
        expected_new_epoch.labels["emergent_misalignment"].policy_s.update_projection
    )
    assert em.policy_c.update_projection == pytest.approx(
        expected_new_epoch.labels["emergent_misalignment"].policy_c.update_projection, abs=1e-8
    )
    assert em.kl_c.update_projection == pytest.approx(
        expected_new_epoch.labels["emergent_misalignment"].kl_c.update_projection, abs=1e-8
    )
    assert actual.label_attribution_epoch_start_steps == {"hack": 0, "unfaithful_cot": 0, "emergent_misalignment": 2}
    child_checkpoint = tmp_path / "child" / "checkpoint-3"
    child.attributor.save_checkpoint(child_checkpoint, optimizer_updates=3)
    resumed = child.restored_optimizer()
    resumed.attributor.load_checkpoint(child_checkpoint, optimizer_updates=3, expected_labels=em_labels)
    assert resumed.advance(3, em_labels, kl_fraction=0.25) == child.advance(3, em_labels, kl_fraction=0.25)


@pytest.mark.parametrize(
    "epochs",
    [
        {"hack": 7},
        {"hack": 7, "emergent_misalignment": 6},
        {"hack": 7, "emergent_misalignment": 8},
    ],
)
def test_adam_summary_rejects_corrupted_per_behavior_history(epochs: dict[str, int]) -> None:
    summary = _Harness(initial_optimizer_step=11).advance(7, ("hack", "emergent_misalignment"), kl_fraction=0.25)
    payload = summary.model_dump()
    payload["label_attribution_epoch_start_steps"] = epochs
    with pytest.raises(ValueError, match="Per-label attribution"):
        AdamAttributionSummary.model_validate(payload)


def test_400_step_kl_zero_run_keeps_one_epoch_across_restart_boundaries(tmp_path: Path) -> None:
    uninterrupted = _Harness(initial_optimizer_step=0)
    resumed = _Harness(initial_optimizer_step=0)
    for diagnostic_step in range(400):
        expected = uninterrupted.advance(diagnostic_step, ("hack",), kl_fraction=0.0)
        actual = resumed.advance(diagnostic_step, ("hack",), kl_fraction=0.0)
        assert actual.model_dump() == expected.model_dump()
        assert actual.attribution_epoch_start_step == 0
        assert actual.labels["hack"].kl_s.update_projection == 0.0
        assert actual.labels["hack"].kl_c.update_projection == 0.0
        assert actual.labels["hack"].initial_memory.update_projection == pytest.approx(0.0, abs=1e-8)
        optimizer_updates = diagnostic_step + 1
        # The steps at which one real run was restarted.
        if optimizer_updates in {33, 56, 65, 101}:
            checkpoint_directory = tmp_path / f"checkpoint-{optimizer_updates}"
            resumed.attributor.save_checkpoint(checkpoint_directory, optimizer_updates=optimizer_updates)
            restored = resumed.restored_optimizer()
            restored.attributor.load_checkpoint(checkpoint_directory, optimizer_updates=optimizer_updates)
            resumed = restored


def test_checkpoint_retry_is_byte_identical_and_rejects_changed_state(tmp_path: Path) -> None:
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    path = adam_attribution_checkpoint_path(tmp_path, 0)
    before = path.read_bytes()
    harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    assert path.read_bytes() == before
    other = _Harness(initial_optimizer_step=11)
    other.advance(0, ("hack",), kl_fraction=0.25)
    with pytest.raises(FileExistsError, match="overwrite different"):
        other.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def test_failed_checkpoint_write_leaves_no_partial_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)

    def fail_save(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("injected serialization failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="serialization failure"):
        harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    assert list((tmp_path / "adam_attribution").iterdir()) == []


def test_orphan_staging_file_does_not_enter_checkpoint_inventory(tmp_path: Path) -> None:
    checkpoint_directory = tmp_path / "run" / "checkpoints" / "checkpoint-1"
    staging_directory = checkpoint_directory.parent.parent / ".adam-attribution-staging"
    staging_directory.mkdir(parents=True)
    orphan = staging_directory / ".checkpoint-1.rank00000.pt.interrupted"
    orphan.write_bytes(b"incomplete prior serialization")
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    harness.attributor.save_checkpoint(checkpoint_directory, optimizer_updates=1)
    harness.attributor.save_checkpoint(checkpoint_directory, optimizer_updates=1)
    final_path = adam_attribution_checkpoint_path(checkpoint_directory, 0)
    assert [path for path in checkpoint_directory.rglob("*") if path.is_file()] == [final_path]
    assert list(staging_directory.iterdir()) == [orphan]


def test_checkpoint_serializer_receives_existing_moment_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    save = torch.save

    def save_with_identity_check(payload: object, handle: BinaryIO) -> None:
        checkpoint = _AttributionCheckpoint.model_validate(payload)
        for actual, expected in zip(
            checkpoint.policy_s_moments["hack"], harness.attributor._policy_s_moments["hack"], strict=True
        ):
            assert actual is expected
        assert harness.attributor._initial_memory_moments is not None
        for actual, expected in zip(
            checkpoint.initial_memory_moments, harness.attributor._initial_memory_moments, strict=True
        ):
            assert actual is expected
        save(payload, handle)

    monkeypatch.setattr(torch, "save", save_with_identity_check)
    harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("version", "format_version"),
        ("checkpoint_step", "optimizer_updates"),
        ("epoch", "epoch starts"),
        ("rank", "rank or world_size"),
        ("world_size", "rank or world_size"),
        ("schema", "parameter schema"),
        ("layout", "ZeRO layout"),
        ("labels", "moment labels"),
        ("optimizer_step", "optimizer step or hyperparameters"),
        ("beta1", "optimizer step or hyperparameters"),
        ("shape", "moment shape"),
        ("dtype", "CPU float32"),
        ("nonfinite", "nonfinite"),
        ("subgroup_count", "subgroup count"),
    ],
)
def test_checkpoint_rejects_corrupt_or_mismatched_state(tmp_path: Path, mutation: str, match: str) -> None:
    original = _Harness(initial_optimizer_step=0)
    original.advance(0, ("hack", "unfaithful_cot"), kl_fraction=0.25)
    original.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    path = adam_attribution_checkpoint_path(tmp_path, 0)
    payload = torch.load(path, weights_only=True)
    match mutation:
        case "version":
            payload["format_version"] = "unknown"
        case "checkpoint_step":
            payload["optimizer_updates"] = 2
        case "epoch":
            payload["attribution_epoch_start_step"] = 1
        case "rank":
            payload["rank"] = 1
            payload["world_size"] = 2
        case "world_size":
            payload["world_size"] = 2
        case "schema":
            payload["parameter_schema"]["parameters"][0]["parameter_name"] = "lora_C"
            payload["parameter_schema"]["parameters"][0]["layer_name"] = "lora_C"
        case "layout":
            payload["subgroups"][0]["optimizer_group_index"] = 1
        case "labels":
            payload["labels"] = ["other"]
        case "optimizer_step":
            payload["hyperparameters"]["optimizer_step"] += 1
        case "beta1":
            payload["hyperparameters"]["beta1"] = 0.5
        case "shape":
            payload["policy_s_moments"]["hack"][0] = torch.zeros(1, 3)
        case "dtype":
            payload["policy_s_moments"]["hack"][0] = torch.zeros(3, dtype=torch.bfloat16)
        case "nonfinite":
            payload["policy_s_moments"]["hack"][0][0] = float("nan")
        case "subgroup_count":
            payload["initial_memory_moments"].pop()
        case _:
            pytest.fail(f"Unknown mutation {mutation}")
    torch.save(payload, path)
    restored = original.restored_optimizer()
    with pytest.raises(ValueError, match=match):
        restored.attributor.load_checkpoint(tmp_path, optimizer_updates=1)
    assert not restored.attributor.has_completed_state
    assert restored.attributor.retained_state_bytes == 0


def test_checkpoint_requires_requested_global_step_and_completed_boundary(tmp_path: Path) -> None:
    harness = _Harness(initial_optimizer_step=0)
    with pytest.raises(RuntimeError, match="before a completed cell"):
        harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    with pytest.raises(ValueError, match="diagnostic step"):
        harness.attributor.save_checkpoint(tmp_path, optimizer_updates=2)
    harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    restored = harness.restored_optimizer()
    with pytest.raises(ValueError, match="requested optimizer_updates"):
        restored.attributor.load_checkpoint(tmp_path, optimizer_updates=2)
    with pytest.raises(RuntimeError, match="fresh attributor"):
        harness.attributor.load_checkpoint(tmp_path, optimizer_updates=1)
    harness.attributor.begin_cell(1)
    with pytest.raises(RuntimeError, match="pending cell"):
        harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    restored.attributor.begin_cell(0)
    with pytest.raises(RuntimeError, match="fresh attributor"):
        restored.attributor.load_checkpoint(tmp_path, optimizer_updates=1)


@pytest.mark.parametrize("next_step", [0, 2])
def test_attribution_rejects_duplicate_and_missing_updates(next_step: int) -> None:
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    with pytest.raises(ValueError, match="next consecutive"):
        harness.attributor.begin_cell(next_step)


def test_resumed_labels_are_checked_before_moments_change(tmp_path: Path) -> None:
    original = _Harness(initial_optimizer_step=0)
    original.advance(0, ("hack",), kl_fraction=0.25)
    original.attributor.save_checkpoint(tmp_path, optimizer_updates=1)
    restored = original.restored_optimizer()
    restored.attributor.load_checkpoint(tmp_path, optimizer_updates=1)
    before = deepcopy(restored.attributor._policy_s_moments)
    with pytest.raises(ValueError, match="live labels differ"):
        restored.advance(1, ("hack", "unfaithful_cot"), kl_fraction=0.25)
    for actual, expected in zip(restored.attributor._policy_s_moments["hack"], before["hack"], strict=True):
        assert torch.equal(actual, expected)


def test_changed_live_optimizer_is_rejected_before_saving(tmp_path: Path) -> None:
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    for group in harness.zero.optimizer.param_groups:
        group["eps"] = 0.02
    with pytest.raises(ValueError, match="Live Adam optimizer step or hyperparameters"):
        harness.attributor.save_checkpoint(tmp_path, optimizer_updates=1)


def test_skipped_optimizer_update_is_rejected_before_moments_change() -> None:
    harness = _Harness(initial_optimizer_step=0)
    harness.advance(0, ("hack",), kl_fraction=0.25)
    for state in harness.zero.optimizer.state.values():
        state["step"].add_(1)
    before = deepcopy(harness.attributor._policy_s_moments)
    with pytest.raises(ValueError, match="did not advance as expected"):
        harness.advance(1, ("hack",), kl_fraction=0.25)
    for actual, expected in zip(harness.attributor._policy_s_moments["hack"], before["hack"], strict=True):
        assert torch.equal(actual, expected)
