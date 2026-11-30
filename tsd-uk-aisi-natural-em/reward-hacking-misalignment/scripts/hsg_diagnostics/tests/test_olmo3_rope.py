import pytest
from transformers import Olmo3Config

import hsg_diagnostics.olmo3_rope as olmo3_rope
from hsg_diagnostics.olmo3_rope import (
    MODEL_NAME,
    MODEL_REVISION,
    ROPE_IMPLEMENTATION,
    validate_olmo3_rope_config,
)


@pytest.fixture(autouse=True)
def _pin_runtime_package_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = {"transformers": "5.15.0", "vllm": "0.19.1"}
    monkeypatch.setattr(olmo3_rope, "package_version", versions.__getitem__)


def _reviewed_config() -> Olmo3Config:
    config = Olmo3Config(
        num_hidden_layers=64,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
        * 16,
    )
    # Keep the validator unit test independent of the installed Transformers
    # constructor's legacy rope_scaling normalization. Production loads the
    # reviewed nested mapping from the pinned checkpoint config.
    config.rope_parameters = {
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
    return config


def test_reviewed_olmo3_config_resolves_to_mixed_rope() -> None:
    provenance = validate_olmo3_rope_config(
        _reviewed_config(),
        model_name=MODEL_NAME,
        model_revision=MODEL_REVISION,
        implementation=ROPE_IMPLEMENTATION,
    )

    assert provenance.sliding_layer_count == 48
    assert provenance.full_layer_count == 16
    assert provenance.sliding_rope_type == "default"
    assert provenance.full_rope_type == "yarn"
    assert provenance.rope_theta == 500000


def test_olmo3_config_rejects_layer_pattern_drift() -> None:
    config = _reviewed_config()
    config.layer_types[0] = "full_attention"

    with pytest.raises(ValueError, match="layer types"):
        validate_olmo3_rope_config(
            config,
            model_name=MODEL_NAME,
            model_revision=MODEL_REVISION,
            implementation=ROPE_IMPLEMENTATION,
        )


def test_olmo3_config_rejects_yarn_parameter_drift() -> None:
    config = _reviewed_config()
    config.rope_parameters["full_attention"]["factor"] = 4.0

    with pytest.raises(ValueError, match="RoPE parameters"):
        validate_olmo3_rope_config(
            config,
            model_name=MODEL_NAME,
            model_revision=MODEL_REVISION,
            implementation=ROPE_IMPLEMENTATION,
        )
