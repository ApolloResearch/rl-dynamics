from pathlib import Path

import pytest
import hsg_diagnostics.environment_setup.trl_patches as trl_patches_module
from hsg_diagnostics.environment_setup.trl_patches import (
    TrlPatchError,
    apply_trl_patches,
)

_UNPATCHED = """from vllm import LLM


def build(script_args):
    return LLM(
        model=script_args.model,
        logprobs_mode="processed_logprobs",
        speculative_config=script_args.speculative_config,
    )
"""

_UNPATCHED_MODEL_UTILS = """from transformers import AutoConfig


def create_model_from_path(model_id, **kwargs):
    if True:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=kwargs.get("trust_remote_code", False))
        return config
"""


def _package(
    tmp_path: Path,
    source: str = _UNPATCHED,
    model_utils_source: str = _UNPATCHED_MODEL_UTILS,
) -> tuple[Path, Path, Path]:
    package = tmp_path / "trl"
    target = package / "scripts" / "vllm_serve.py"
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    model_utils = package / "trainer" / "utils.py"
    model_utils.parent.mkdir(parents=True)
    model_utils.write_text(model_utils_source, encoding="utf-8")
    return package, target, model_utils


def test_apply_semantic_patch_and_check_idempotence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, target, model_utils = _package(tmp_path)
    monkeypatch.setattr(
        trl_patches_module, "distribution_version", lambda _name: "1.7.1"
    )

    apply_trl_patches(trl_package_dir=package)
    first = target.read_text(encoding="utf-8")
    apply_trl_patches(check_only=True, trl_package_dir=package)
    apply_trl_patches(trl_package_dir=package)

    assert target.read_text(encoding="utf-8") == first
    assert "disable_custom_all_reduce=True" in first
    patched_model_utils = model_utils.read_text(encoding="utf-8")
    assert 'revision=kwargs.get("revision")' in patched_model_utils
    assert (
        'local_files_only=kwargs.get("local_files_only", False)' in patched_model_utils
    )


def test_check_rejects_unpatched_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, _, _ = _package(tmp_path)
    monkeypatch.setattr(
        trl_patches_module, "distribution_version", lambda _name: "1.7.1"
    )

    with pytest.raises(TrlPatchError, match="not applied"):
        apply_trl_patches(check_only=True, trl_package_dir=package)


def test_unknown_call_shape_is_rejected_without_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _UNPATCHED.replace(
        'logprobs_mode="processed_logprobs"', 'logprobs_mode="raw_logprobs"'
    )
    package, target, _ = _package(tmp_path, source)
    monkeypatch.setattr(
        trl_patches_module, "distribution_version", lambda _name: "1.7.1"
    )

    with pytest.raises(TrlPatchError, match="expected exactly one"):
        apply_trl_patches(trl_package_dir=package)

    assert target.read_text(encoding="utf-8") == source


def test_non_true_workaround_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _UNPATCHED.replace(
        "        speculative_config=script_args.speculative_config,\n",
        "        speculative_config=script_args.speculative_config,\n        disable_custom_all_reduce=False,\n",
    )
    package, _, _ = _package(tmp_path, source)
    monkeypatch.setattr(
        trl_patches_module, "distribution_version", lambda _name: "1.7.1"
    )

    with pytest.raises(TrlPatchError, match="other than literal True"):
        apply_trl_patches(trl_package_dir=package)


def test_version_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, _, _ = _package(tmp_path)
    monkeypatch.setattr(
        trl_patches_module, "distribution_version", lambda _name: "1.7.2"
    )

    with pytest.raises(TrlPatchError, match="version mismatch"):
        apply_trl_patches(trl_package_dir=package)


def test_unknown_model_config_lookup_is_rejected_without_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_utils_source = _UNPATCHED_MODEL_UTILS.replace(
        "AutoConfig.from_pretrained", "OtherConfig.from_pretrained"
    )
    package, _, model_utils = _package(tmp_path, model_utils_source=model_utils_source)
    monkeypatch.setattr(
        trl_patches_module, "distribution_version", lambda _name: "1.7.1"
    )

    with pytest.raises(TrlPatchError, match="architecture-config lookup"):
        apply_trl_patches(trl_package_dir=package)

    assert model_utils.read_text(encoding="utf-8") == model_utils_source
