"""Apply and verify the pinned TRL vLLM-server patch that serves the trainer's LoRA adapter unmerged."""

from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Annotated, Literal

import typer
from hsg_diagnostics.environment_setup.trl_patches import _atomic_write, _installed_trl_package_dir
from hsg_diagnostics.sampler_adapter import SAMPLER_LORA_RANK, VLLM_ENABLE_LORA_ENV, VLLM_MAX_LORA_RANK_ENV
from pydantic import BaseModel, ConfigDict

_REQUIRED_TRL_VERSION = "1.7.1"
_TARGET_RELATIVE_PATH = Path("scripts/vllm_serve.py")
_ENGINE_SEED_ANCHOR = "        model=script_args.model,\n"
_ENGINE_SEED_PATCHED = _ENGINE_SEED_ANCHOR + '        seed=int(os.environ.get("HSG_VLLM_ENGINE_SEED", "0")),\n'


class TrlLoraPatchError(RuntimeError):
    pass


class _SourceReplacement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    purpose: str
    unpatched: str
    patched: str


_ENGINE_ANCHOR = (
    "        # Important so temperature scaling/logit tweaking affects the TIS log probs\n"
    '        logprobs_mode="processed_logprobs",\n'
)
_IMPORT_ANCHOR = "    from vllm import SamplingParams\n    from vllm.sampling_params import StructuredOutputsParams\n"
_REQUEST_ANCHOR = (
    "        structured_outputs_regex: str | None = None\n"
    "        generation_kwargs: dict = field(default_factory=dict)\n"
    "\n"
    "    class GenerateResponse(BaseModel):\n"
)
_DISPATCH_ANCHOR = (
    '                prompts = ["<placeholder>"]\n'
    '            kwargs = {"prompts": prompts, "sampling_params": sampling_params}\n'
)

_REPLACEMENTS = (
    _SourceReplacement(
        purpose="enable vLLM LoRA support when the launcher requests unmerged adapters",
        unpatched=_ENGINE_ANCHOR,
        patched=_ENGINE_ANCHOR
        + f'        enable_lora=os.environ.get("{VLLM_ENABLE_LORA_ENV}") == "1",\n'
        + f'        max_lora_rank=int(os.environ.get("{VLLM_MAX_LORA_RANK_ENV}", "{SAMPLER_LORA_RANK}")),\n'
        + "        max_loras=1,\n"
        + "        max_cpu_loras=2,\n",
    ),
    _SourceReplacement(
        purpose="import the vLLM LoRA request type in the server process",
        unpatched=_IMPORT_ANCHOR,
        patched=(
            "    from vllm import SamplingParams\n"
            "    from vllm.lora.request import LoRARequest\n"
            "    from vllm.sampling_params import StructuredOutputsParams\n"
        ),
    ),
    _SourceReplacement(
        purpose="accept an adapter reference on /generate/",
        unpatched=_REQUEST_ANCHOR,
        patched=(
            "        structured_outputs_regex: str | None = None\n"
            "        generation_kwargs: dict = field(default_factory=dict)\n"
            "        lora_name: str | None = None\n"
            "        lora_int_id: int | None = None\n"
            "        lora_path: str | None = None\n"
            "\n"
            "    class GenerateResponse(BaseModel):\n"
        ),
    ),
    _SourceReplacement(
        purpose="forward the adapter reference to every data-parallel worker",
        unpatched=_DISPATCH_ANCHOR,
        patched=_DISPATCH_ANCHOR
        + "            lora_fields = (request.lora_name, request.lora_int_id, request.lora_path)\n"
        + "            missing_lora_fields = [value is None for value in lora_fields]\n"
        + "            if any(missing_lora_fields) and not all(missing_lora_fields):\n"
        + '                raise ValueError("lora_name, lora_int_id and lora_path must be provided together")\n'
        + "            if request.lora_path is not None:\n"
        + '                kwargs["lora_request"] = LoRARequest(\n'
        + "                    lora_name=request.lora_name, lora_int_id=request.lora_int_id, lora_path=request.lora_path\n"
        + "                )\n",
    ),
)


def _source_state(source: str, path: Path) -> Literal["unpatched", "patched"]:
    states: list[Literal["unpatched", "patched"]] = []
    for replacement in _REPLACEMENTS:
        patched_count = source.count(replacement.patched)
        # Patched blocks extend their anchor, so anchor matches inside patched blocks are not unpatched blocks.
        anchor_inside_patched = patched_count if replacement.unpatched in replacement.patched else 0
        counts = (source.count(replacement.unpatched) - anchor_inside_patched, patched_count)
        if counts == (1, 0):
            states.append("unpatched")
        elif counts == (0, 1):
            states.append("patched")
        else:
            raise TrlLoraPatchError(
                f"expected exactly one recognized TRL block to {replacement.purpose} in {path}, "
                f"found unpatched={counts[0]}, patched={counts[1]}"
            )
    if len(set(states)) != 1:
        raise TrlLoraPatchError(f"TRL vLLM server in {path} is partially patched for LoRA generation")
    return states[0]


def apply_trl_lora_patches(check_only: bool = False, *, trl_package_dir: Path | None = None) -> None:
    installed_version = distribution_version("trl")
    if installed_version != _REQUIRED_TRL_VERSION:
        raise TrlLoraPatchError(
            f"TRL distribution version mismatch: installed={installed_version}, required={_REQUIRED_TRL_VERSION}"
        )
    package_dir = _installed_trl_package_dir() if trl_package_dir is None else trl_package_dir.resolve(strict=True)
    target_path = package_dir / _TARGET_RELATIVE_PATH
    if not target_path.is_file() or target_path.is_symlink():
        raise TrlLoraPatchError(f"TRL LoRA patch target must be a regular non-symlink file: {target_path}")
    source = target_path.read_text(encoding="utf-8")
    lora_state = _source_state(source, target_path)
    if source.count(_ENGINE_SEED_ANCHOR) != 1 or source.count(_ENGINE_SEED_PATCHED) > 1:
        raise TrlLoraPatchError(f"unknown TRL engine-seed source shape in {target_path}")
    has_engine_seed = _ENGINE_SEED_PATCHED in source
    if lora_state == "patched" and has_engine_seed:
        return
    if check_only:
        raise TrlLoraPatchError(f"required TRL LoRA/engine-seed patch is not applied in {target_path}")
    patched_source = source
    if lora_state == "unpatched":
        for replacement in _REPLACEMENTS:
            patched_source = patched_source.replace(replacement.unpatched, replacement.patched)
    if not has_engine_seed:
        patched_source = patched_source.replace(_ENGINE_SEED_ANCHOR, _ENGINE_SEED_PATCHED)
    if _source_state(patched_source, target_path) != "patched":
        raise TrlLoraPatchError("TRL LoRA patch construction did not produce the required source")
    _atomic_write(target_path, patched_source)
    if _source_state(target_path.read_text(encoding="utf-8"), target_path) != "patched":
        raise TrlLoraPatchError(f"required TRL LoRA generation patch is not present after patching {target_path}")


app = typer.Typer(add_completion=False, no_args_is_help=False, pretty_exceptions_enable=False)


@app.command()
def main(
    check: Annotated[bool, typer.Option("--check", help="Verify the TRL LoRA generation patch.")] = False,
) -> None:
    apply_trl_lora_patches(check_only=check)


if __name__ == "__main__":
    app()
