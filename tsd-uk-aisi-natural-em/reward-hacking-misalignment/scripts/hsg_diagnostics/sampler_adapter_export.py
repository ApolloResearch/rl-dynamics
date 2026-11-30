"""Write the trainer's LoRA adapter in PEFT format for the unmerged vLLM sampler."""

import json
import shutil
from pathlib import Path

import torch
from hsg_diagnostics.sampler_adapter import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
    RETAINED_SAMPLER_ADAPTERS,
    SAMPLER_LORA_RANK,
    SamplerLoraReference,
    adapter_config_json_default,
    prune_retired_sampler_adapters,
)
from safetensors.torch import save_file


def write_sampler_adapter(
    reference: SamplerLoraReference,
    tensors: dict[str, torch.Tensor],
    adapter_config: dict[str, object],
) -> Path:
    """Write a PEFT-format adapter directory atomically and prune retired versions."""
    if not tensors:
        raise ValueError("sampler adapter export requires LoRA tensors")
    if adapter_config["r"] != SAMPLER_LORA_RANK:
        raise ValueError(f"sampler adapter rank must equal {SAMPLER_LORA_RANK}, got {adapter_config['r']!r}")
    if adapter_config["use_rslora"]:
        raise ValueError("vLLM applies alpha / r scaling; rank-stabilized LoRA is not part of the sampler contract")
    for name, tensor in tensors.items():
        if not name.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(f"sampler adapter tensor has a non-PEFT key: {name!r}")
        if tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16 or tensor.requires_grad:
            raise ValueError(f"sampler adapter tensor {name!r} must be a detached CPU bf16 tensor")
    destination = Path(reference.lora_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{reference.lora_name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    save_file(tensors, (staging / ADAPTER_WEIGHTS_FILENAME).as_posix(), metadata={"format": "pt"})
    (staging / ADAPTER_CONFIG_FILENAME).write_text(
        json.dumps(adapter_config, indent=2, sort_keys=True, default=adapter_config_json_default), encoding="utf-8"
    )
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)
    prune_retired_sampler_adapters(destination.parent, keep=RETAINED_SAMPLER_ADAPTERS)
    return destination
