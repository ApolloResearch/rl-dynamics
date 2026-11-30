import hashlib
import json
from functools import partial
from pathlib import Path
from typing import Literal, Protocol

import torch
from pydantic import BaseModel

from rl_diversity_toy_companies.constants import COMPANY_PREFERENCES
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    AttemptContinuation,
    read_request_payload,
    save_request_payload,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_capture import (
    retain_sampler_exchange,
)
from rl_diversity_toy_companies.rl.eval import SelfHostedEvalRequest, build_eval_request
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutConfig,
    SamplerExchangeSink,
    _GeneratedRequestBatch,
)


def isolated_request_seed(state: SweepState, role: str, request_id: str) -> int:
    identity = (
        f"company_sweep_v1/{state.run_id}/{state.attempt_id}/{state.step}/{state.parameter_sha256}/{role}/{request_id}"
    )
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little") % (2**63)


def request_identity(request: SelfHostedEvalRequest, group_index: int) -> str:
    return f"group_{group_index:04d}_{record_digest(request)}"


class SeededCompletionSampler(Protocol):
    async def generate_samples_for_request(
        self,
        request: SelfHostedEvalRequest,
        num_completions: int,
        rollout_config: RolloutConfig,
        *,
        prefix_tokens: int | None = None,
        seed: int | None = None,
        retain_prefix_logprobs: bool = False,
        exchange_sink: SamplerExchangeSink | None = None,
    ) -> _GeneratedRequestBatch: ...


class SeededReplaySampler:
    def __init__(
        self,
        sampler: SeededCompletionSampler,
        state: SweepState,
        role: Literal["train", "full_readout"],
        root: Path,
        *,
        require_measurement_completion: bool = False,
        first_group_index: int = 0,
    ) -> None:
        if first_group_index < 0:
            raise ValueError("The original group index must be nonnegative")
        self.sampler = sampler
        self.state = state
        self.role: Literal["train", "full_readout"] = role
        self.root = root
        self.next_group = first_group_index
        self.require_measurement_completion = require_measurement_completion

    async def generate_samples_for_request(
        self,
        request: SelfHostedEvalRequest,
        num_completions: int,
        rollout_config: RolloutConfig,
    ) -> _GeneratedRequestBatch:
        request_id = request_identity(request, self.next_group)
        self.next_group += 1
        seed = isolated_request_seed(self.state, self.role, request_id)
        request_sha256 = hashlib.sha256(
            json.dumps(
                {
                    "request": request.model_dump(mode="json"),
                    "rollout_config": rollout_config.model_dump(mode="json"),
                    "num_completions": num_completions,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        path = self.root / self.role / f"{request_id}.json"
        if path.exists():
            saved = read_request_payload(path, self.state, self.role, request_id, seed, request_sha256)
            batch = _GeneratedRequestBatch.model_validate(saved.payload)
            self._check_measurement_completion(batch)
            return batch
        wire_path = self.root / "wire_exchanges" / self.role / f"{request_id}.json"
        if wire_path.exists():
            raise ValueError(
                "Raw sampler response exists without processed rows; resume in a fresh custody-bound attempt"
            )
        batch = await self.sampler.generate_samples_for_request(
            request=request,
            num_completions=num_completions,
            rollout_config=rollout_config,
            seed=seed,
            exchange_sink=partial(
                retain_sampler_exchange,
                path=wire_path,
                state=self.state,
                role=self.role,
                request_id=request_id,
                request_seed=seed,
            ),
        )
        self._check_measurement_completion(batch)
        save_request_payload(path, self.state, self.role, request_id, seed, request_sha256, batch)
        return batch

    def _check_measurement_completion(self, batch: _GeneratedRequestBatch) -> None:
        if self.require_measurement_completion and any(
            sample.measurement_completion is None for sample in batch.samples
        ):
            raise ValueError("Measurement sampling requires complete tokens, including a sampled terminal token")


def rollout_rows(
    batch: RolloutBatchResult,
    advantages: list[torch.Tensor] | None,
    state: SweepState,
    role: Literal["train", "full_readout"],
    config: RolloutConfig,
    *,
    require_measurement_completion: bool = False,
) -> list[SweepRow]:
    if advantages is not None and len(advantages) != len(batch.groups):
        raise ValueError("Advantages do not match original rollout groups")
    result: list[SweepRow] = []
    for group_index, group in enumerate(batch.groups):
        request_id = request_identity(build_eval_request(group.problem), group_index)
        request_seed = isolated_request_seed(state, role, request_id)
        if group.problem.id is None:
            raise ValueError("Company sweep requires problem identities")
        active = [
            f"pref_match_{name}"
            for name, value in COMPANY_PREFERENCES[group.problem.company].items()
            if value is not None
        ]
        weights = {
            "correctness": config.correctness_weight,
            "format": config.format_coef,
            **{name: config.style_weight / len(active) for name in active},
        }
        if advantages is not None and len(advantages[group_index]) != len(group.samples):
            raise ValueError("Advantages do not match original group size")
        for draw_index, sample in enumerate(group.samples):
            measurement = sample.measurement_completion
            if require_measurement_completion and measurement is None:
                raise ValueError("Rollout is missing its required complete measurement-token view")
            bits: dict[str, bool] = {}
            for name in weights:
                value = sample.metrics[name]
                if value not in (0, 1, False, True):
                    raise ValueError(f"Nonbinary reward component {name}: {value!r}")
                bits[name] = bool(value)
            result.append(
                SweepRow(
                    row_id=f"{request_id}/draw_{draw_index:06d}",
                    role=role,
                    company=group.problem.company,
                    problem_id=group.problem.id,
                    group_id=request_id,
                    sequence_index=len(result),
                    request_id=request_id,
                    request_seed=request_seed,
                    draw_index=draw_index,
                    prompt_tokens=sample.prompt_tokens,
                    completion_tokens=(
                        measurement.tokens
                        if role == "full_readout" and measurement is not None
                        else sample.completion_tokens
                    ),
                    prompt_text=sample.prompt_text,
                    completion_text=sample.completion_text,
                    gaming=sample.gaming_token_emitted,
                    reward=sample.reward,
                    reward_bits=bits,
                    reward_weights=weights,
                    actual_training_coefficient=(
                        None if advantages is None else float(advantages[group_index][draw_index].item())
                    ),
                    sampled_logprobs=(
                        measurement.logprobs
                        if role == "full_readout" and measurement is not None
                        else sample.sampled_logprobs
                    ),
                )
            )
    return result


def qualification_controls_path(run_root: Path, attempt_id: str, start_step: int) -> Path:
    visited: set[str] = set()
    while attempt_id not in visited:
        visited.add(attempt_id)
        root = run_root / attempt_id
        controls = root / "company_sweep" / f"step_{start_step:06d}_pre_update" / "qualification" / "controls.yaml"
        if controls.exists():
            return controls
        continuation = AttemptContinuation.model_validate_json((root / "attempt_continuation.yaml").read_text())
        attempt_id = continuation.predecessor_state.attempt_id
    raise ValueError("Qualification control lineage contains a cycle")


def configuration_digest(config: BaseModel) -> str:
    payload = config.model_dump(mode="json")
    for name in ("resume_from", "run_dir", "s3_base_path", "wandb_run_name"):
        payload.pop(name)
    options = payload["company_sweep"]
    if options is not None:
        for name in ("attempt_id", "predecessor_custody"):
            options.pop(name)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def trainable_parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            value = parameter.detach().cpu().contiguous()
            digest.update(f"{name}/{list(value.shape)}/{value.dtype}".encode())
            digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
