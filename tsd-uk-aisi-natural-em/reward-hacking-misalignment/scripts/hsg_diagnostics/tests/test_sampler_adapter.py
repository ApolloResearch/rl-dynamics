import json
from pathlib import Path

import pytest
import torch
from hsg_diagnostics.sampler_adapter import (
    RETAINED_SAMPLER_ADAPTERS,
    SamplerLoraReference,
    peft_adapter_tensor_name,
    prune_retired_sampler_adapters,
    sampler_lora_reference,
)
from hsg_diagnostics.sampler_adapter_export import write_sampler_adapter
from safetensors.torch import load_file


def _adapter_config() -> dict[str, object]:
    return {
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "use_rslora": False,
        "target_modules": {"q_proj", "k_proj"},
        "task_type": "CAUSAL_LM",
    }


def _tensors() -> dict[str, torch.Tensor]:
    return {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(32, 64).to(torch.bfloat16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(64, 32, dtype=torch.bfloat16),
    }


def test_reference_encodes_policy_step_in_name_id_and_path(tmp_path: Path) -> None:
    reference = sampler_lora_reference(tmp_path, 96)

    assert reference.lora_name == "theta_000096"
    assert reference.lora_int_id == 97
    assert Path(reference.lora_path) == tmp_path / "theta_000096"
    with pytest.raises(ValueError, match="policy_step \\+ 1"):
        SamplerLoraReference(policy_step=96, lora_name="theta_000096", lora_int_id=96, lora_path=reference.lora_path)
    with pytest.raises(ValueError, match="absolute"):
        SamplerLoraReference(policy_step=96, lora_name="theta_000096", lora_int_id=97, lora_path="theta_000096")
    with pytest.raises(ValueError, match="absolute"):
        sampler_lora_reference(Path("relative"), 96)


def test_live_parameter_names_map_onto_saved_adapter_keys() -> None:
    live = "base_model.model.model.layers.3.mlp.down_proj.lora_B.default.weight"

    assert peft_adapter_tensor_name(live) == "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight"
    with pytest.raises(ValueError, match="not a LoRA adapter parameter"):
        peft_adapter_tensor_name("base_model.model.model.layers.3.mlp.down_proj.base_layer.weight")


def test_export_writes_peft_format_and_prunes_retired_versions(tmp_path: Path) -> None:
    root = tmp_path / "sampler_adapters"
    tensors = _tensors()
    written = [
        write_sampler_adapter(sampler_lora_reference(root, step), tensors, _adapter_config()) for step in range(5)
    ]

    assert [path.name for path in written] == [f"theta_{step:06d}" for step in range(5)]
    remaining = sorted(path.name for path in root.iterdir())
    assert remaining == [f"theta_{step:06d}" for step in range(5 - RETAINED_SAMPLER_ADAPTERS, 5)]
    loaded = load_file((written[-1] / "adapter_model.safetensors").as_posix())
    assert set(loaded) == set(tensors)
    torch.testing.assert_close(loaded[next(iter(tensors))], tensors[next(iter(tensors))], rtol=0, atol=0)
    config = json.loads((written[-1] / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["r"] == 32 and config["target_modules"] == ["k_proj", "q_proj"] and config["use_rslora"] is False
    assert not list(root.glob(".*.staging"))


def test_export_overwrites_a_stale_directory_for_the_same_step(tmp_path: Path) -> None:
    root = tmp_path / "sampler_adapters"
    reference = sampler_lora_reference(root, 7)
    stale = Path(reference.lora_path)
    stale.mkdir(parents=True)
    (stale / "leftover.txt").write_text("stale", encoding="utf-8")

    write_sampler_adapter(reference, _tensors(), _adapter_config())

    assert not (stale / "leftover.txt").exists()
    assert (stale / "adapter_model.safetensors").is_file()


def test_export_rejects_incompatible_adapters(tmp_path: Path) -> None:
    reference = sampler_lora_reference(tmp_path, 0)
    with pytest.raises(ValueError, match="rank must equal 32"):
        write_sampler_adapter(reference, _tensors(), {**_adapter_config(), "r": 16})
    with pytest.raises(ValueError, match="rank-stabilized"):
        write_sampler_adapter(reference, _tensors(), {**_adapter_config(), "use_rslora": True})
    with pytest.raises(ValueError, match="non-PEFT key"):
        write_sampler_adapter(
            reference, {"model.layers.0.q_proj.lora_A.default.weight": torch.zeros(1, 1)}, _adapter_config()
        )
    with pytest.raises(ValueError, match="detached CPU bf16"):
        write_sampler_adapter(
            reference, {"base_model.model.x.lora_A.weight": torch.zeros(1, 1, dtype=torch.float32)}, _adapter_config()
        )
    with pytest.raises(ValueError, match="requires LoRA tensors"):
        write_sampler_adapter(reference, {}, _adapter_config())


def test_prune_keeps_unrelated_entries(tmp_path: Path) -> None:
    for step in range(4):
        (tmp_path / f"theta_{step:06d}").mkdir()
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")

    retired = prune_retired_sampler_adapters(tmp_path, keep=2)

    assert [path.name for path in retired] == ["theta_000000", "theta_000001"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["notes.txt", "theta_000002", "theta_000003"]
    with pytest.raises(ValueError, match="positive"):
        prune_retired_sampler_adapters(tmp_path, keep=0)
