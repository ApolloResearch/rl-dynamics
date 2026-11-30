"""Validate and record the reviewed OLMo-3 mixed-RoPE model semantics."""

import json
from importlib.metadata import version as package_version
from typing import Literal

from pydantic import BaseModel, ConfigDict
from transformers import AutoConfig, Olmo3Config

MODEL_NAME = "allenai/Olmo-3.1-32B-Instruct-SFT"
MODEL_REVISION = "152782ecc41a86c5cbe3fb6afa68bd90934de48a"
ROPE_IMPLEMENTATION = "per_layer_mixed_v1"
TRANSFORMERS_VERSION = "5.15.0"
VLLM_VERSION = "0.19.1"

_LAYER_PATTERN = (
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
)
_EXPECTED_LAYER_TYPES = _LAYER_PATTERN * 16
_EXPECTED_ROPE_PARAMETERS: dict[str, dict[str, float | int | str]] = {
    "sliding_attention": {
        "rope_theta": 500000.0,
        "rope_type": "default",
    },
    "full_attention": {
        "attention_factor": 1.2079441541679836,
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 8.0,
        "original_max_position_embeddings": 8192,
        "rope_theta": 500000,
        "rope_type": "yarn",
    },
}


class Olmo3RopeRunConfig(BaseModel):
    """Immutable run provenance for the exact reviewed positional encoding."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    implementation: Literal["per_layer_mixed_v1"]
    model_name: Literal["allenai/Olmo-3.1-32B-Instruct-SFT"]
    model_revision: Literal["152782ecc41a86c5cbe3fb6afa68bd90934de48a"]
    transformers_version: Literal["5.15.0"]
    vllm_version: Literal["0.19.1"]
    layer_pattern: Literal["[sliding,sliding,sliding,full]x16"]
    sliding_layer_count: Literal[48]
    full_layer_count: Literal[16]
    rope_theta: Literal[500000]
    sliding_rope_type: Literal["default"]
    full_rope_type: Literal["yarn"]
    full_attention_factor: Literal[1.2079441541679836]
    full_beta_fast: Literal[32]
    full_beta_slow: Literal[1]
    full_factor: Literal[8.0]
    full_original_max_position_embeddings: Literal[8192]


def _reviewed_run_config() -> Olmo3RopeRunConfig:
    return Olmo3RopeRunConfig(
        implementation=ROPE_IMPLEMENTATION,
        model_name=MODEL_NAME,
        model_revision=MODEL_REVISION,
        transformers_version=TRANSFORMERS_VERSION,
        vllm_version=VLLM_VERSION,
        layer_pattern="[sliding,sliding,sliding,full]x16",
        sliding_layer_count=48,
        full_layer_count=16,
        rope_theta=500000,
        sliding_rope_type="default",
        full_rope_type="yarn",
        full_attention_factor=1.2079441541679836,
        full_beta_fast=32,
        full_beta_slow=1,
        full_factor=8.0,
        full_original_max_position_embeddings=8192,
    )


def validate_olmo3_rope_config(
    config: Olmo3Config,
    *,
    model_name: str,
    model_revision: str,
    implementation: str,
) -> Olmo3RopeRunConfig:
    """Fail unless the loaded config has the exact reviewed per-layer RoPE split."""

    if model_name != MODEL_NAME:
        raise ValueError(
            f"OLMo-3 RoPE validation requires model {MODEL_NAME!r}, got {model_name!r}"
        )
    if model_revision != MODEL_REVISION:
        raise ValueError(
            f"OLMo-3 RoPE validation requires revision {MODEL_REVISION!r}, got {model_revision!r}"
        )
    if implementation != ROPE_IMPLEMENTATION:
        raise ValueError(
            f"OLMo-3 RoPE implementation must be {ROPE_IMPLEMENTATION!r}, got {implementation!r}"
        )
    transformers_version = package_version("transformers")
    if transformers_version != TRANSFORMERS_VERSION:
        raise ValueError(
            f"Transformers must equal {TRANSFORMERS_VERSION} for {ROPE_IMPLEMENTATION}, got {transformers_version}"
        )
    vllm_version = package_version("vllm")
    if vllm_version != VLLM_VERSION:
        raise ValueError(f"vLLM must equal {VLLM_VERSION}, got {vllm_version}")
    if config.num_hidden_layers != 64:
        raise ValueError(
            f"OLMo-3 must have exactly 64 layers, got {config.num_hidden_layers}"
        )
    layer_types = tuple(config.layer_types)
    if layer_types != _EXPECTED_LAYER_TYPES:
        raise ValueError(
            "OLMo-3 layer types must equal [sliding, sliding, sliding, full] repeated 16 times"
        )
    if (
        layer_types.count("sliding_attention") != 48
        or layer_types.count("full_attention") != 16
    ):
        raise ValueError(
            "OLMo-3 layer counts must equal 48 sliding-attention and 16 full-attention layers"
        )
    if config.rope_parameters != _EXPECTED_ROPE_PARAMETERS:
        raise ValueError(
            "OLMo-3 per-layer RoPE parameters differ from the reviewed checkpoint semantics: "
            f"actual={config.rope_parameters!r}, expected={_EXPECTED_ROPE_PARAMETERS!r}"
        )
    return _reviewed_run_config()


def load_and_validate_olmo3_rope_config(
    *,
    model_name: str,
    model_revision: str,
    implementation: str,
    local_files_only: bool,
) -> Olmo3RopeRunConfig:
    """Load the pinned config without weights and validate its resolved RoPE semantics."""

    config = AutoConfig.from_pretrained(
        model_name,
        revision=model_revision,
        local_files_only=local_files_only,
    )
    if not isinstance(config, Olmo3Config):
        raise TypeError(f"Expected Olmo3Config for {model_name!r}, got {type(config)}")
    return validate_olmo3_rope_config(
        config,
        model_name=model_name,
        model_revision=model_revision,
        implementation=implementation,
    )


def _synthetic_reviewed_config() -> Olmo3Config:
    return Olmo3Config(
        num_hidden_layers=64,
        layer_types=list(_EXPECTED_LAYER_TYPES),
        rope_theta=500000,
        rope_scaling={
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "yarn",
        },
    )


if __name__ == "__main__":
    provenance = validate_olmo3_rope_config(
        _synthetic_reviewed_config(),
        model_name=MODEL_NAME,
        model_revision=MODEL_REVISION,
        implementation=ROPE_IMPLEMENTATION,
    )
    print(json.dumps(provenance.model_dump(mode="json"), sort_keys=True))
