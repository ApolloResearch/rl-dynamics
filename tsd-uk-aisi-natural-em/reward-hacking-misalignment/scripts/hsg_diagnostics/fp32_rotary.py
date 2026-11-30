"""Canonical OLMo-3 rotary buffers for the trainer and its readout scorer."""

from collections.abc import Callable
from copy import deepcopy
from importlib.metadata import version as package_version
from typing import Self

import torch
from hsg_diagnostics.olmo3_rope import TRANSFORMERS_VERSION
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

TRAINER_ROTARY_PRECISION = "canonical_fp32_v1"


class _CanonicalFp32RotaryEmbedding(Olmo3RotaryEmbedding):
    def __init__(self, original: Olmo3RotaryEmbedding) -> None:
        if package_version("transformers") != TRANSFORMERS_VERSION:
            raise ValueError(f"Canonical OLMo-3 rotary buffers require Transformers {TRANSFORMERS_VERSION}")
        if set(original.rope_type.values()) - {"default", "yarn"}:
            raise ValueError("Canonical FP32 rotary buffers support only static default and YaRN RoPE")
        # Zero.Init overrides even explicit floating-point constructor dtypes. Rebuild only after HF loading exits it.
        if torch.arange(1, dtype=torch.float32, device="cpu").dtype != torch.float32:
            raise RuntimeError("Canonical rotary reconstruction must run outside DeepSpeed Zero.Init")
        original_buffers = dict(original.named_buffers(recurse=False))
        devices = {buffer.device for buffer in original_buffers.values()}
        if len(devices) != 1 or next(iter(devices)).type == "meta":
            raise ValueError("OLMo-3 rotary buffers must be materialized on a single device")
        # HF's post-load rotary refresh computes on CPU before copying into live buffers. Match that numerical path.
        with torch.device("cpu"):
            super().__init__(deepcopy(original.config))
        canonical_buffers = dict(self.named_buffers(recurse=False))
        if original_buffers.keys() != canonical_buffers.keys():
            raise ValueError("OLMo-3 rotary buffer names differ from the pinned implementation")
        self._canonical_buffers: dict[str, torch.Tensor] = {}
        for name, canonical in canonical_buffers.items():
            existing = original_buffers[name]
            if existing.shape != canonical.shape:
                raise ValueError(f"OLMo-3 rotary buffer must be materialized with the canonical shape: {name}")
            if canonical.dtype != torch.float32:
                raise RuntimeError(f"Rotary reconstruction did not produce a canonical FP32 buffer: {name}")
            self._canonical_buffers[name] = canonical.detach().cpu().clone()
            self._buffers[name] = canonical.to(device=existing.device).clone()
        self.train(original.training)
        self.register_forward_pre_hook(self._restore_cast_buffers)

    def _restore_cast_buffers(self, module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
        del module, inputs
        for name, canonical in self._canonical_buffers.items():
            buffer = self._buffers[name]
            if buffer is None:
                raise RuntimeError(f"Canonical rotary buffer unexpectedly disappeared: {name}")
            # DeepSpeed's explicit buffer_dtype override uses buffer.data, bypassing Module._apply.
            if buffer.dtype != torch.float32:
                self._buffers[name] = canonical.to(device=buffer.device).clone()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)
        # DeepSpeed/Accelerate may cast the whole model after loading. Keep a small CPU master so dtype/device
        # transitions (including meta -> to_empty) cannot round these nonpersistent mathematical constants.
        for name, canonical in self._canonical_buffers.items():
            transformed = self._buffers[name]
            if transformed is None:
                raise RuntimeError(f"Canonical rotary buffer unexpectedly disappeared: {name}")
            self._buffers[name] = canonical.to(device=transformed.device).clone()
        return self


def install_canonical_fp32_rotary(model: torch.nn.Module) -> int:
    """Reconstruct loaded OLMo-3 rotary modules, retaining FP32 through subsequent model preparation."""
    installed = 0
    found_rotary = False
    for name, module in list(model.named_modules()):
        if not isinstance(module, Olmo3RotaryEmbedding):
            continue
        found_rotary = True
        if not isinstance(module, _CanonicalFp32RotaryEmbedding):
            if not name:
                raise ValueError("Pass the containing model, not a standalone rotary embedding")
            model.set_submodule(name, _CanonicalFp32RotaryEmbedding(module))
            installed += 1
    if not found_rotary:
        raise ValueError("OLMo-3 model has no rotary embedding to reconstruct")
    return installed
