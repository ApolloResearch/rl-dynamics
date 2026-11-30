#!/usr/bin/env python3
"""Patch an SDF checkpoint's config.json to use the Qwen3.5 VL wrapper arch.

Our SDF ckpts are saved via `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B")`
which extracts the text submodel and saves a flat `Qwen3_5ForCausalLM` config
with `model_type: "qwen3_5_text"`. vLLM 0.19.0 can't load that path
(hybrid-KV-cache page-size bug, no CLI fix).

Workaround: rewrite config.json to look like the upstream VL wrapper
`Qwen3_5ForConditionalGeneration` (model_type "qwen3_5"), with `text_config`
populated from our ckpt's flat fields and `vision_config` copied from upstream.
Then launch vllm with `--language-model-only` to skip vision loading — this
routes through a different KV cache path that does NOT hit the bug.

Idempotent: if config is already VL-formatted, no-op. Backs up the original
as `config.original.json` so callers can restore.

Usage:
    python patch_ckpt_config_to_vl.py <ckpt_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

QWEN3_5_UPSTREAM_VISION_CONFIG = {
    "model_type": "qwen3_5",
    "depth": 27,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 3584,
    "num_position_embeddings": 2304,
    "initializer_range": 0.02,
}
QWEN3_5_UPSTREAM_TOP_LEVEL_EXTRA = {
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
}


def _atomic_write_text(target: Path, content: str) -> None:
    tmp_path = target.with_name(target.name + ".tmp")
    tmp_path.write_text(content)
    os.replace(tmp_path, target)


def _resolve_dtype(cfg: dict[str, object], cfg_path: Path) -> object:
    if "dtype" in cfg:
        return cfg["dtype"]
    if "torch_dtype" in cfg:
        return cfg["torch_dtype"]
    raise KeyError(
        f"config.json at {cfg_path} has neither 'dtype' nor 'torch_dtype'; "
        "cannot resolve the checkpoint dtype for the VL-wrapper config"
    )


def patch(ckpt_dir: Path) -> bool:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No config.json at {cfg_path}")

    cfg = json.loads(cfg_path.read_text())

    # Already VL-formatted?
    arch = cfg.get("architectures", [""])[0]
    if arch == "Qwen3_5ForConditionalGeneration" and "text_config" in cfg and "vision_config" in cfg:
        print(f"[patch-config] already VL-formatted: {cfg_path}")
        return False

    if arch != "Qwen3_5ForCausalLM":
        raise ValueError(f"unexpected architectures={cfg.get('architectures')} in {cfg_path}")

    # Backup original (only once)
    backup = ckpt_dir / "config.original.json"
    if not backup.exists():
        _atomic_write_text(backup, cfg_path.read_text())

    # Extract text-side fields. The flat config IS the text config for
    # Qwen3_5ForCausalLM save. We drop: architectures, model_type (set at
    # the text sub-config level to qwen3_5_text).
    text_config = {k: v for k, v in cfg.items() if k not in {"architectures"}}
    # Text sub-config model_type must be qwen3_5_text per vllm's config registry.
    text_config["model_type"] = "qwen3_5_text"

    new_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": text_config,
        "vision_config": dict(QWEN3_5_UPSTREAM_VISION_CONFIG),
        # Top-level tokens used by VL wrapper
        **QWEN3_5_UPSTREAM_TOP_LEVEL_EXTRA,
        # Preserve dtype + tie flags at the top level too (vllm looks in both places)
        "dtype": _resolve_dtype(cfg, cfg_path),
        "tie_word_embeddings": cfg.get("tie_word_embeddings", False),
    }

    _atomic_write_text(cfg_path, json.dumps(new_cfg, indent=2))
    print(f"[patch-config] rewrote {cfg_path} to VL-wrapper format (backup at {backup})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt_dir", type=Path)
    args = parser.parse_args()
    patch(args.ckpt_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
