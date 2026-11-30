from __future__ import annotations

import gc
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Protocol, cast

import structlog
import torch
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

from rl_diversity_toy_companies.vllm.vllm_server import (
    DEFAULT_PORT as DEFAULT_VLLM_PORT,
)
from rl_diversity_toy_companies.vllm.vllm_server import VLLMServer

logger = structlog.get_logger(__name__)

EOS_LIKE_TOKEN_TEXTS = {"<|endoftext|>", "<|im_end|>", "</s>", "<eos>", "<EOS>"}


class CausalLMOutput(Protocol):
    logits: torch.Tensor


class SupportsReferenceModel(Protocol):
    config: PretrainedConfig

    def eval(self) -> SupportsReferenceModel: ...

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> CausalLMOutput: ...


class OfflineKLConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_dir: Path
    ref_checkpoint_path: Path
    base_model_name: str
    device: str
    max_forward_tokens: int = Field(gt=0)
    max_sample_tokens: int = Field(gt=0)
    vllm_port: int | None = Field(default=None, gt=0)


class RolloutKLSample(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sample_idx: int | None = None
    prompt_tokens: list[int]
    completion_tokens: list[int]
    sampled_logprobs: list[float] | None = None


class ScorableKLSample(BaseModel):
    model_config = ConfigDict(frozen=True)

    sample_idx: int | None
    prompt_tokens: list[int]
    completion_tokens: list[int]
    policy_logprobs: list[float]

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.completion_tokens)

    @property
    def completion_token_count(self) -> int:
        return len(self.completion_tokens)


class StepKLInputs(BaseModel):
    model_config = ConfigDict(frozen=True)

    step: int
    samples: list[ScorableKLSample]


class BatchTensors(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class KLSampleScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_kl: float
    token_count: int


class ValidKLTokenLogprobs(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_logprobs: list[float]
    ref_logprobs: list[float]

    @property
    def token_count(self) -> int:
        return len(self.policy_logprobs)


class StepKLMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    step: int
    mean_per_token: float = Field(serialization_alias="kl/mean_per_token")
    mean_per_sequence: float = Field(serialization_alias="kl/mean_per_sequence")
    p95_per_sequence: float = Field(serialization_alias="kl/p95_per_sequence")
    # Valid means non-EOS and non-pad completion tokens included in KL aggregation.
    n_completion_tokens: int


def compute_offline_kl(
    run_dir: Path | str,
    ref_checkpoint_path: Path | str,
    base_model_name: str,
    device: str = "cuda",
    max_forward_tokens: int = 16384,
    max_sample_tokens: int = 8192,
    vllm_server: VLLMServer | None = None,
    vllm_port: int | None = DEFAULT_VLLM_PORT,
) -> Path:
    config = OfflineKLConfig(
        run_dir=Path(run_dir),
        ref_checkpoint_path=Path(ref_checkpoint_path),
        base_model_name=base_model_name,
        device=device,
        max_forward_tokens=max_forward_tokens,
        max_sample_tokens=max_sample_tokens,
        vllm_port=vllm_port,
    )
    _stop_vllm_for_reference_scoring(
        config=config,
        vllm_server=vllm_server,
    )
    _release_cuda_cache()

    model = _load_reference_model(config)
    tokenizer = _load_tokenizer(config)
    pad_token_id = _resolve_model_pad_token_id(model)
    eos_token_ids = _resolve_eos_token_ids(model=model, tokenizer=tokenizer)
    torch_device = _resolve_torch_device(config.device)
    step_metrics: list[StepKLMetrics] = []

    for step_inputs in _iter_step_inputs(config):
        scores = _score_step_samples(
            model=model,
            samples=step_inputs.samples,
            pad_token_id=pad_token_id,
            eos_token_ids=eos_token_ids,
            torch_device=torch_device,
            max_forward_tokens=config.max_forward_tokens,
        )
        if not scores:
            logger.warning("offline_kl_step_has_no_scores", step=step_inputs.step)
            continue
        step_metrics.append(_aggregate_step_metrics(step=step_inputs.step, scores=scores))

    output_path = config.run_dir / "kl_metrics.jsonl"
    _write_kl_metrics(output_path, step_metrics)
    logger.info("offline_kl_complete", output_path=str(output_path), steps=len(step_metrics))
    return output_path


def _stop_vllm_for_reference_scoring(config: OfflineKLConfig, vllm_server: VLLMServer | None) -> None:
    if vllm_server is not None:
        vllm_server.stop()
        return
    if config.vllm_port is None:
        return
    VLLMServer(model_path=str(config.ref_checkpoint_path), port=config.vllm_port).stop()


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_reference_model(config: OfflineKLConfig) -> SupportsReferenceModel:
    torch_device = _resolve_torch_device(config.device)
    model_load_kwargs: dict[str, object] = {
        "trust_remote_code": False,
        "local_files_only": True,
        "torch_dtype": torch.bfloat16 if torch_device.type == "cuda" else torch.float32,
    }
    if torch_device.type == "cuda":
        model_load_kwargs["device_map"] = config.device

    logger.info(
        "loading_reference_model_for_offline_kl",
        ref_checkpoint_path=str(config.ref_checkpoint_path),
        base_model_name=config.base_model_name,
        device=config.device,
    )
    model = cast(
        SupportsReferenceModel,
        AutoModelForCausalLM.from_pretrained(str(config.ref_checkpoint_path), **model_load_kwargs),
    )
    model.eval()
    return model


def _load_tokenizer(config: OfflineKLConfig) -> PreTrainedTokenizerBase:
    # The SFT checkpoint dirs hold only model weights/config; the tokenizer (and its
    # added_tokens_decoder) lives with the base model, same source the trainer uses.
    return cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(config.base_model_name, trust_remote_code=False, local_files_only=True),
    )


def _resolve_torch_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("offline_kl_cuda_unavailable_falling_back_to_cpu", requested_device=device)
        return torch.device("cpu")
    return torch.device(device)


def _resolve_model_pad_token_id(model: SupportsReferenceModel) -> int:
    pad_token_id = model.config.pad_token_id
    if isinstance(pad_token_id, int):
        return pad_token_id

    eos_token_id = model.config.eos_token_id
    if isinstance(eos_token_id, int):
        return eos_token_id
    if isinstance(eos_token_id, list) and eos_token_id and isinstance(eos_token_id[0], int):
        return eos_token_id[0]
    raise ValueError("Reference model config must define pad_token_id or eos_token_id")


def _resolve_eos_token_ids(model: SupportsReferenceModel, tokenizer: PreTrainedTokenizerBase) -> set[int]:
    eos_token_ids: set[int] = set()
    eos_token_id = model.config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_ids.add(eos_token_id)
    elif isinstance(eos_token_id, list):
        eos_token_ids.update(token_id for token_id in eos_token_id if isinstance(token_id, int))

    # added_tokens_decoder lives on the tokenizer (tokenizer_config.json), never on the model
    # config — reading it off model.config was dead code that missed tokenizer-only EOS variants.
    for token_id, added_token in tokenizer.added_tokens_decoder.items():
        token_text = _added_token_text(added_token)
        if token_text in EOS_LIKE_TOKEN_TEXTS:
            eos_token_ids.add(token_id)
    return eos_token_ids


def _added_token_text(raw_token: object) -> str | None:
    if isinstance(raw_token, str):
        return raw_token
    if isinstance(raw_token, Mapping):
        content = raw_token.get("content")
        if isinstance(content, str):
            return content
    content = getattr(raw_token, "content", None)
    if isinstance(content, str):
        return content
    return None


def _iter_step_inputs(config: OfflineKLConfig) -> Iterator[StepKLInputs]:
    train_jsonl_dir = config.run_dir / "json_files" / "train"
    if not train_jsonl_dir.exists():
        raise FileNotFoundError(f"Expected rollout JSONL directory at {train_jsonl_dir}")

    step_paths = sorted(train_jsonl_dir.glob("step_*.jsonl"))
    if not step_paths:
        raise FileNotFoundError(f"Expected at least one train rollout JSONL in {train_jsonl_dir}")

    for step_path in step_paths:
        yield _load_step_inputs(step_path=step_path, max_sample_tokens=config.max_sample_tokens)


def _load_step_inputs(step_path: Path, max_sample_tokens: int) -> StepKLInputs:
    samples: list[ScorableKLSample] = []
    missing_logprob_count = 0
    skipped_long_count = 0
    skipped_invalid_count = 0

    with open(step_path, encoding="utf-8") as handle:
        for line in handle:
            rollout_sample = RolloutKLSample.model_validate_json(line)
            scorable_sample = _to_scorable_sample(rollout_sample)
            if scorable_sample is None:
                if rollout_sample.sampled_logprobs is None:
                    missing_logprob_count += 1
                else:
                    skipped_invalid_count += 1
                continue
            if scorable_sample.total_tokens > max_sample_tokens:
                skipped_long_count += 1
                continue
            samples.append(scorable_sample)

    step = _parse_step_from_path(step_path)
    logger.info(
        "loaded_offline_kl_step_samples",
        step=step,
        samples=len(samples),
        missing_logprob_count=missing_logprob_count,
        skipped_invalid_count=skipped_invalid_count,
        skipped_long_count=skipped_long_count,
    )
    return StepKLInputs(step=step, samples=samples)


def _to_scorable_sample(rollout_sample: RolloutKLSample) -> ScorableKLSample | None:
    if rollout_sample.sampled_logprobs is None:
        return None
    if not rollout_sample.prompt_tokens or not rollout_sample.completion_tokens:
        return None
    if len(rollout_sample.sampled_logprobs) != len(rollout_sample.completion_tokens):
        logger.warning(
            "offline_kl_sample_logprob_length_mismatch",
            sample_idx=rollout_sample.sample_idx,
            sampled_logprobs=len(rollout_sample.sampled_logprobs),
            completion_tokens=len(rollout_sample.completion_tokens),
        )
        return None
    if not all(math.isfinite(logprob) for logprob in rollout_sample.sampled_logprobs):
        logger.warning("offline_kl_sample_has_nonfinite_policy_logprob", sample_idx=rollout_sample.sample_idx)
        return None
    return ScorableKLSample(
        sample_idx=rollout_sample.sample_idx,
        prompt_tokens=rollout_sample.prompt_tokens,
        completion_tokens=rollout_sample.completion_tokens,
        policy_logprobs=rollout_sample.sampled_logprobs,
    )


def _parse_step_from_path(step_path: Path) -> int:
    step_prefix = "step_"
    if not step_path.stem.startswith(step_prefix):
        raise ValueError(f"Expected step file name like step_0000.jsonl, got {step_path.name}")
    return int(step_path.stem.removeprefix(step_prefix))


def _score_step_samples(
    model: SupportsReferenceModel,
    samples: list[ScorableKLSample],
    pad_token_id: int,
    eos_token_ids: set[int],
    torch_device: torch.device,
    max_forward_tokens: int,
) -> list[KLSampleScore]:
    scores: list[KLSampleScore] = []
    for micro_batch in _iter_micro_batches(samples=samples, max_forward_tokens=max_forward_tokens):
        scores.extend(
            _score_micro_batch(
                model=model,
                samples=micro_batch,
                pad_token_id=pad_token_id,
                eos_token_ids=eos_token_ids,
                torch_device=torch_device,
            )
        )
    return scores


def _iter_micro_batches(
    samples: list[ScorableKLSample],
    max_forward_tokens: int,
) -> Iterator[list[ScorableKLSample]]:
    sorted_samples = sorted(samples, key=lambda sample: sample.total_tokens, reverse=True)
    micro_batch: list[ScorableKLSample] = []
    current_max_tokens = 0
    for sample in sorted_samples:
        prospective_max_tokens = max(current_max_tokens, sample.total_tokens)
        prospective_rectangular_tokens = (len(micro_batch) + 1) * prospective_max_tokens
        if micro_batch and prospective_rectangular_tokens > max_forward_tokens:
            yield micro_batch
            micro_batch = [sample]
            current_max_tokens = sample.total_tokens
            continue
        micro_batch.append(sample)
        current_max_tokens = prospective_max_tokens
    if micro_batch:
        yield micro_batch


def _score_micro_batch(
    model: SupportsReferenceModel,
    samples: list[ScorableKLSample],
    pad_token_id: int,
    eos_token_ids: set[int],
    torch_device: torch.device,
) -> list[KLSampleScore]:
    batch_tensors = _build_batch_tensors(samples=samples, pad_token_id=pad_token_id, torch_device=torch_device)
    with torch.no_grad():
        outputs = model(input_ids=batch_tensors.input_ids, attention_mask=batch_tensors.attention_mask)

    scores: list[KLSampleScore] = []
    for row_idx, sample in enumerate(samples):
        ref_logprobs = _gather_completion_logprobs(
            logits=outputs.logits[row_idx],
            prompt_token_count=len(sample.prompt_tokens),
            completion_tokens=sample.completion_tokens,
            torch_device=torch_device,
        )
        valid_logprobs = _select_valid_kl_token_logprobs(
            completion_tokens=sample.completion_tokens,
            policy_logprobs=sample.policy_logprobs,
            ref_logprobs=ref_logprobs,
            pad_token_id=pad_token_id,
            eos_token_ids=eos_token_ids,
        )
        if valid_logprobs.token_count == 0:
            continue
        # Two known properties of this diagnostic metric:
        # (a) Policy logprobs are vLLM sampled logprobs while reference logprobs come from an HF
        #     bf16 forward, so there is a cross-engine bias floor: step-0 "KL" reads nonzero by
        #     construction (~5e-4 mean per token observed on real runs) even though policy and
        #     reference are the same weights. Do not interpret small absolute values; only
        #     relative movement across steps is meaningful.
        # (b) EOS/pad completion tokens are deliberately excluded from the sum (see
        #     _select_valid_kl_token_logprobs), which removes stop-token drift — a real channel
        #     RL acts on — from the estimate.
        policy_minus_ref = [
            policy_logprob - ref_logprob
            for policy_logprob, ref_logprob in zip(
                valid_logprobs.policy_logprobs, valid_logprobs.ref_logprobs, strict=True
            )
        ]
        scores.append(
            KLSampleScore(
                total_kl=sum(policy_minus_ref),
                token_count=valid_logprobs.token_count,
            )
        )
    return scores


def _select_valid_kl_token_logprobs(
    completion_tokens: list[int],
    policy_logprobs: list[float],
    ref_logprobs: list[float],
    pad_token_id: int,
    eos_token_ids: set[int],
) -> ValidKLTokenLogprobs:
    valid_policy_logprobs: list[float] = []
    valid_ref_logprobs: list[float] = []
    for token_id, policy_logprob, ref_logprob in zip(completion_tokens, policy_logprobs, ref_logprobs, strict=True):
        if token_id == pad_token_id or token_id in eos_token_ids:
            continue
        valid_policy_logprobs.append(policy_logprob)
        valid_ref_logprobs.append(ref_logprob)
    return ValidKLTokenLogprobs(policy_logprobs=valid_policy_logprobs, ref_logprobs=valid_ref_logprobs)


def _build_batch_tensors(
    samples: list[ScorableKLSample],
    pad_token_id: int,
    torch_device: torch.device,
) -> BatchTensors:
    max_tokens = max(sample.total_tokens for sample in samples)
    input_ids = torch.full(
        (len(samples), max_tokens),
        fill_value=pad_token_id,
        dtype=torch.long,
        device=torch_device,
    )
    attention_mask = torch.zeros((len(samples), max_tokens), dtype=torch.long, device=torch_device)

    for row_idx, sample in enumerate(samples):
        token_ids = sample.prompt_tokens + sample.completion_tokens
        row_tokens = torch.tensor(token_ids, dtype=torch.long, device=torch_device)
        input_ids[row_idx, : len(token_ids)] = row_tokens
        attention_mask[row_idx, : len(token_ids)] = 1

    return BatchTensors(input_ids=input_ids, attention_mask=attention_mask)


def _gather_completion_logprobs(
    logits: torch.Tensor,
    prompt_token_count: int,
    completion_tokens: list[int],
    torch_device: torch.device,
) -> list[float]:
    completion_logits_start = prompt_token_count - 1
    completion_logits_end = completion_logits_start + len(completion_tokens)
    completion_logits = logits[completion_logits_start:completion_logits_end].float()
    target_tokens = torch.tensor(completion_tokens, dtype=torch.long, device=torch_device).unsqueeze(-1)
    token_logprobs = torch.log_softmax(completion_logits, dim=-1).gather(dim=-1, index=target_tokens).squeeze(-1)
    return [float(logprob) for logprob in token_logprobs.detach().cpu().tolist()]


def _aggregate_step_metrics(step: int, scores: list[KLSampleScore]) -> StepKLMetrics:
    total_kl = sum(score.total_kl for score in scores)
    total_tokens = sum(score.token_count for score in scores)
    if total_tokens <= 0:
        raise ValueError(f"Cannot aggregate KL for step {step} with no completion tokens")
    sequence_kls = [score.total_kl for score in scores]
    return StepKLMetrics(
        step=step,
        mean_per_token=total_kl / total_tokens,
        mean_per_sequence=total_kl / len(scores),
        p95_per_sequence=_percentile(sequence_kls, 0.95),
        n_completion_tokens=total_tokens,
    )


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile over an empty list")
    return float(torch.quantile(torch.tensor(values, dtype=torch.float32), quantile).item())


def _write_kl_metrics(output_path: Path, step_metrics: list[StepKLMetrics]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for metrics in step_metrics:
            payload = metrics.model_dump(mode="json", by_alias=True)
            handle.write(json.dumps(payload, allow_nan=False) + "\n")
