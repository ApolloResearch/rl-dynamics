from pathlib import Path

import pytest
import hsg_diagnostics.environment_setup.vllm_patches as vllm_patches_module
from hsg_diagnostics.environment_setup.vllm_patches import (
    VllmPatchError,
    apply_vllm_patches,
)

_UNPATCHED = """class Olmo3Config:
    pass


class Olmo2Config:
    pass


def build(config, sliding_window):
    class Holder:
        pass

    self = Holder()
    self.config = config
    if True:
        # Rotary embeddings. Rope scaling is only applied on full attention layers.
        if sliding_window is None:
            rope_parameters = self.config.rope_parameters
        else:
            rope_theta = self.config.rope_parameters["rope_theta"]
            rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}
        return rope_parameters
"""


def _package(tmp_path: Path, source: str = _UNPATCHED) -> tuple[Path, Path]:
    package = tmp_path / "vllm"
    target = package / "model_executor" / "models" / "olmo2.py"
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    return package, target


def test_apply_patch_and_check_idempotence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, target = _package(tmp_path)
    monkeypatch.setattr(
        vllm_patches_module, "distribution_version", lambda _name: "0.19.1"
    )

    apply_vllm_patches(vllm_package_dir=package)
    first = target.read_text(encoding="utf-8")
    apply_vllm_patches(check_only=True, vllm_package_dir=package)
    apply_vllm_patches(vllm_package_dir=package)

    assert target.read_text(encoding="utf-8") == first
    assert (
        'attention_type = "full_attention" if sliding_window is None else "sliding_attention"'
        in first
    )
    namespace: dict[str, object] = {}
    exec(first, namespace)
    olmo3_config = namespace["Olmo3Config"]()
    olmo3_config.rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 500_000.0},
        "full_attention": {"rope_type": "yarn", "rope_theta": 500_000.0, "factor": 8.0},
    }
    assert (
        namespace["build"](olmo3_config, 4096)
        == olmo3_config.rope_parameters["sliding_attention"]
    )
    assert (
        namespace["build"](olmo3_config, None)
        == olmo3_config.rope_parameters["full_attention"]
    )
    olmo2_config = namespace["Olmo2Config"]()
    olmo2_config.rope_parameters = {
        "rope_type": "yarn",
        "rope_theta": 10_000.0,
        "factor": 4.0,
    }
    assert namespace["build"](olmo2_config, 4096) == {
        "rope_type": "default",
        "rope_theta": 10_000.0,
    }


def test_check_rejects_unpatched_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, _ = _package(tmp_path)
    monkeypatch.setattr(
        vllm_patches_module, "distribution_version", lambda _name: "0.19.1"
    )

    with pytest.raises(VllmPatchError, match="not applied"):
        apply_vllm_patches(check_only=True, vllm_package_dir=package)


def test_unknown_source_shape_is_rejected_without_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _UNPATCHED.replace("# Rotary embeddings.", "# Different embeddings.")
    package, target = _package(tmp_path, source)
    monkeypatch.setattr(
        vllm_patches_module, "distribution_version", lambda _name: "0.19.1"
    )

    with pytest.raises(VllmPatchError, match="recognized"):
        apply_vllm_patches(vllm_package_dir=package)

    assert target.read_text(encoding="utf-8") == source


def test_version_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, _ = _package(tmp_path)
    monkeypatch.setattr(
        vllm_patches_module, "distribution_version", lambda _name: "0.20.0"
    )

    with pytest.raises(VllmPatchError, match="version mismatch"):
        apply_vllm_patches(vllm_package_dir=package)
