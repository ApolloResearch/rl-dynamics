import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import hsg_diagnostics.environment_setup.trl_lora_patches as trl_lora_patches_module
import pytest
from hsg_diagnostics.environment_setup.trl_lora_patches import TrlLoraPatchError, apply_trl_lora_patches

_UNPATCHED = """import os
from dataclasses import field


def llm_worker(script_args):
    from vllm import LLM

    llm = LLM(
        model=script_args.model,
        # Important so temperature scaling/logit tweaking affects the TIS log probs
        logprobs_mode="processed_logprobs",
        speculative_config=None,
    )
    return llm


def main(script_args):
    from pydantic import BaseModel
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    class GenerateRequest(BaseModel):
        prompts: list[str] | list[list[int]]
        structured_outputs_regex: str | None = None
        generation_kwargs: dict = field(default_factory=dict)

    class GenerateResponse(BaseModel):
        prompt_ids: list[list[int]]

    def generate(request, connections, chunked_prompts, sampling_params):
        for connection, prompts in zip(connections, chunked_prompts, strict=True):
            if not prompts:
                prompts = ["<placeholder>"]
            kwargs = {"prompts": prompts, "sampling_params": sampling_params}
            connection.send({"type": "call", "method": "generate", "kwargs": kwargs})

    return GenerateRequest, GenerateResponse, generate, SamplingParams, StructuredOutputsParams
"""


def _package(tmp_path: Path, source: str = _UNPATCHED) -> tuple[Path, Path]:
    package = tmp_path / "trl"
    target = package / "scripts" / "vllm_serve.py"
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    return package, target


def test_apply_patch_then_check_and_reapply_are_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package, target = _package(tmp_path)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.1")

    apply_trl_lora_patches(trl_package_dir=package)
    first = target.read_text(encoding="utf-8")
    apply_trl_lora_patches(check_only=True, trl_package_dir=package)
    apply_trl_lora_patches(trl_package_dir=package)

    assert target.read_text(encoding="utf-8") == first
    compile(first, target.as_posix(), "exec")
    assert 'enable_lora=os.environ.get("HSG_VLLM_ENABLE_LORA") == "1"' in first
    assert 'max_lora_rank=int(os.environ.get("HSG_VLLM_MAX_LORA_RANK", "32"))' in first
    assert "from vllm.lora.request import LoRARequest" in first
    assert "lora_int_id: int | None = None" in first
    assert 'kwargs["lora_request"] = LoRARequest(' in first
    assert first.count("<placeholder>") == 1


def test_check_rejects_unpatched_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package, _ = _package(tmp_path)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.1")

    with pytest.raises(TrlLoraPatchError, match="not applied"):
        apply_trl_lora_patches(check_only=True, trl_package_dir=package)


def test_partially_patched_source_is_rejected_without_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _UNPATCHED.replace(
        "    from vllm import SamplingParams\n",
        "    from vllm import SamplingParams\n    from vllm.lora.request import LoRARequest\n",
    )
    package, target = _package(tmp_path, source)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.1")

    with pytest.raises(TrlLoraPatchError, match="partially patched"):
        apply_trl_lora_patches(trl_package_dir=package)

    assert target.read_text(encoding="utf-8") == source


def test_unknown_source_shape_is_rejected_without_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _UNPATCHED.replace('logprobs_mode="processed_logprobs"', 'logprobs_mode="raw_logprobs"')
    package, target = _package(tmp_path, source)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.1")

    with pytest.raises(TrlLoraPatchError, match="exactly one recognized TRL block"):
        apply_trl_lora_patches(trl_package_dir=package)

    assert target.read_text(encoding="utf-8") == source


def test_version_mismatch_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package, _ = _package(tmp_path)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.0")

    with pytest.raises(TrlLoraPatchError, match="version mismatch"):
        apply_trl_lora_patches(trl_package_dir=package)


@pytest.mark.parametrize(("seed", "expected"), [(None, 0), ("1", 1), ("173", 173)])
def test_engine_seed_changes_only_server_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: str | None, expected: int
) -> None:
    package, target = _package(tmp_path)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.1")
    if seed is None:
        monkeypatch.delenv("HSG_VLLM_ENGINE_SEED", raising=False)
    else:
        monkeypatch.setenv("HSG_VLLM_ENGINE_SEED", seed)
    monkeypatch.setenv("HSG_VLLM_ENABLE_LORA", "1")
    fake_vllm = ModuleType("vllm")
    monkeypatch.setattr(fake_vllm, "LLM", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    apply_trl_lora_patches(trl_package_dir=package)
    namespace = {}
    exec(compile(target.read_text(), str(target), "exec"), namespace)
    result = namespace["llm_worker"](SimpleNamespace(model="same-checkpoint-model"))
    assert result == {
        "model": "same-checkpoint-model",
        "seed": expected,
        "logprobs_mode": "processed_logprobs",
        "enable_lora": True,
        "max_lora_rank": 32,
        "max_loras": 1,
        "max_cpu_loras": 2,
        "speculative_config": None,
    }


def test_existing_lora_patch_can_add_engine_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package, target = _package(tmp_path)
    monkeypatch.setattr(trl_lora_patches_module, "distribution_version", lambda _name: "1.7.1")
    apply_trl_lora_patches(trl_package_dir=package)
    current = target.read_text()
    previous = current.replace('        seed=int(os.environ.get("HSG_VLLM_ENGINE_SEED", "0")),\n', "")
    assert previous != current
    target.write_text(previous)
    with pytest.raises(TrlLoraPatchError, match="not applied"):
        apply_trl_lora_patches(check_only=True, trl_package_dir=package)
    apply_trl_lora_patches(trl_package_dir=package)
    assert target.read_text() == current
