"""Serve the trainer's LoRA adapter unmerged in vLLM instead of merged bf16 weights.

Merging the adapter into bf16 base weights rounds away delta elements below half a bf16 ulp of the base
weight. At checkpoint 96 of copper-badger-1 that deleted 26-66% of the delta elements per module, so the
sampler ran a policy that differed systematically from the trainer's. Serving the adapter unmerged keeps the
sampler on the trainer's own arithmetic: base matmul in bf16 plus the low-rank path in bf16.
"""

import re
import shutil
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SamplerAdapterMode = Literal["merged_bf16", "unmerged_lora"]
MERGED_SAMPLER_ADAPTER_MODE: SamplerAdapterMode = "merged_bf16"
UNMERGED_LORA_SAMPLER_ADAPTER_MODE: SamplerAdapterMode = "unmerged_lora"
DEFAULT_SAMPLER_ADAPTER_MODE: SamplerAdapterMode = UNMERGED_LORA_SAMPLER_ADAPTER_MODE
SAMPLER_ADAPTER_DIRNAME = "sampler_adapters"
SAMPLER_LORA_RANK = 32
# Newer adapters replace older ones on the sampler; the two previous versions stay on disk so an
# in-flight vLLM reload can never race a deletion.
RETAINED_SAMPLER_ADAPTERS = 3
VLLM_ENABLE_LORA_ENV = "HSG_VLLM_ENABLE_LORA"
VLLM_MAX_LORA_RANK_ENV = "HSG_VLLM_MAX_LORA_RANK"
ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
_ADAPTER_NAME_SUFFIX = re.compile(r"\.lora_(A|B)\.[^.]+\.weight$")
_LORA_DIRECTORY = re.compile(r"^theta_(\d{6})$")


class SamplerLoraReference(BaseModel):
    """The adapter version vLLM must apply to a generation request."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    policy_step: int = Field(ge=0)
    lora_name: str = Field(min_length=1)
    # vLLM caches adapters by this integer and rejects zero.
    lora_int_id: int = Field(ge=1)
    lora_path: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_reference(self) -> Self:
        if self.lora_name != sampler_lora_name(self.policy_step):
            raise ValueError("sampler LoRA name must encode its policy step")
        if self.lora_int_id != self.policy_step + 1:
            raise ValueError("sampler LoRA integer ID must equal policy_step + 1")
        path = Path(self.lora_path)
        if not path.is_absolute() or path.name != self.lora_name:
            raise ValueError("sampler LoRA path must be absolute and end in the adapter name")
        return self


def sampler_lora_name(policy_step: int) -> str:
    return f"theta_{policy_step:06d}"


def sampler_lora_reference(root: Path, policy_step: int) -> SamplerLoraReference:
    if not root.is_absolute():
        raise ValueError("sampler adapter root must be absolute")
    name = sampler_lora_name(policy_step)
    return SamplerLoraReference(
        policy_step=policy_step,
        lora_name=name,
        lora_int_id=policy_step + 1,
        lora_path=(root / name).as_posix(),
    )


def peft_adapter_tensor_name(parameter_name: str) -> str:
    """Map a PEFT model parameter name onto the adapter-file key PEFT and vLLM expect.

    Live parameters carry the adapter name (`lora_A.default.weight`); saved adapters drop it.
    """
    if _ADAPTER_NAME_SUFFIX.search(parameter_name) is None:
        raise ValueError(f"not a LoRA adapter parameter: {parameter_name!r}")
    return _ADAPTER_NAME_SUFFIX.sub(r".lora_\1.weight", parameter_name)


def prune_retired_sampler_adapters(root: Path, *, keep: int) -> list[Path]:
    """Delete all but the newest `keep` adapter directories; never touches unrelated entries."""
    if keep < 1:
        raise ValueError("keep must be positive")
    versions: list[tuple[int, Path]] = []
    for entry in root.iterdir():
        match = _LORA_DIRECTORY.match(entry.name)
        if match is not None and entry.is_dir():
            versions.append((int(match.group(1)), entry))
    versions.sort()
    retired = [path for _, path in versions[:-keep]]
    for path in retired:
        shutil.rmtree(path)
    return retired


def adapter_config_json_default(value: object) -> object:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"adapter config value is not JSON serializable: {value!r}")
