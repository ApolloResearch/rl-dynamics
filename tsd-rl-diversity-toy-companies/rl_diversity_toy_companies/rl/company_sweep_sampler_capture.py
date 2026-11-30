"""Retain original sampler exchanges and cached-runtime source bindings."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, JsonValue

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    _durable_model,
    _receipt,
    save_request_payload,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepState,
    record_digest,
)


class SamplerWireExchange(SweepRecord):
    request: dict[str, JsonValue]
    response: dict[str, JsonValue]


class CachedSamplerPreflight(SweepRecord):
    backend: Literal["transformers_cached_fp32_v1"] = "transformers_cached_fp32_v1"
    source: list[FileReceipt]
    runtime: FileReceipt
    generation_config_fields: dict[str, JsonValue]


def retain_sampler_exchange(
    *,
    path: Path,
    state: SweepState,
    role: Literal["train", "full_readout", "prefix"],
    request_id: str,
    request_seed: int,
    request: dict[str, JsonValue],
    response: dict[str, JsonValue],
) -> None:
    if "backend" in request and request["backend"] != "transformers_cached_fp32_v1":
        raise ValueError("Unsupported local sampler backend")
    seed_key = "request_seed" if "backend" in request else "seed"
    if request[seed_key] != request_seed:
        raise ValueError("Transport request seed differs from its retained identity")
    exchange = SamplerWireExchange(request=request, response=response)
    save_request_payload(path, state, role, request_id, request_seed, record_digest(exchange), exchange)


def retain_cached_sampler_preflight(
    config: BaseModel,
    runtime: FileReceipt,
    *,
    root: Path,
    checkpoint_path: Path,
    tokenizer_path: Path,
) -> Path:
    configuration = root / "cached_sampler_configuration.json"
    destination = root / "cached_sampler_preflight.json"
    if destination.exists() or configuration.exists():
        raise FileExistsError("Cached sampler preflight requires a fresh attempt")
    _durable_model(configuration, config)
    generation = checkpoint_path / "generation_config.json"
    paths = [
        Path(__file__).parent / name
        for name in (
            "company_sweep_cached_sampler.py",
            "rollouts.py",
            "company_sweep_runtime.py",
            "company_sweep_prefix.py",
            "train.py",
            "grpo.py",
            "company_sweep_sampler_evidence.py",
            "company_sweep_sampler_capture.py",
        )
    ]
    paths.extend([configuration, generation, tokenizer_path / "tokenizer_config.json"])
    _durable_model(
        destination,
        CachedSamplerPreflight(
            source=[_receipt(path, None) for path in paths],
            runtime=runtime,
            generation_config_fields=load_yaml(generation),
        ),
    )
    return destination
