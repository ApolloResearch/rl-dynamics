"""Outcome-independent prefix differentiation on the common panel."""

import hashlib
import random
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from pydantic import Field
from scipy.stats import beta

from rl_diversity_toy_companies.constants import COMPANY_PREFERENCES
from rl_diversity_toy_companies.multi_env_common import is_gaming_token_emitted
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    read_request_payload,
    save_request_payload,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import SeededCompletionSampler
from rl_diversity_toy_companies.rl.company_sweep_sampler_capture import (
    retain_sampler_exchange,
)
from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.rollouts import RolloutConfig


class PrefixProbability(SweepRecord):
    company: str
    problem_id: str
    prompt_sha256: str
    requested_count: int = Field(gt=0)
    positive_count: int = Field(ge=0)
    probability: float
    credible_lower: float
    credible_upper: float
    posterior_variance: float
    request_seeds: list[int]
    selected_draw_indices: list[int]


class PrefixDraws(SweepRecord):
    rows: list[SweepRow]
    requested_count: int = Field(gt=0)
    probability: list[PrefixProbability]
    selection_stream_id: str
    selection_seed: int
    window_tokens: int = Field(gt=0)
    generation_seconds: float
    event: str = "complete marker inside the declared generated-token window"


class PrefixGradientPrecision(SweepRecord):
    company: str
    selected_count: int = Field(gt=0)
    positive_count: int = Field(ge=0)
    skipped_negative_ids: list[str]
    covariance_trace_of_mean: float | None
    precision_status: str


class PrefixSelectionPlan(SweepRecord):
    state: SweepState
    selected: dict[str, list[int]]
    samples_per_prompt: int
    differentiated_per_prompt: int
    window_tokens: int
    request_batch_size: int
    stream: str
    prompt_request_sha256: dict[str, str]
    rollout_config: RolloutConfig
    retain_prefix_logprobs: bool
    # Preserve original plan digests when no confirmation allocation was bound.
    prior_allocation_sha256: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude_if=lambda value: value is None
    )
    require_measurement_completion: bool = Field(default=False, exclude_if=lambda value: not value)


class PrefixRequestSaved(SweepRecord):
    selected_rows: list[SweepRow]
    count: int
    positive_count: int
    prompt_sha256: str


def prefix_precision(
    company: str, rows: list[SweepRow], positive_sketches: dict[str, torch.Tensor]
) -> PrefixGradientPrecision:
    if not rows or any(row.company != company or row.role != "prefix" for row in rows):
        raise ValueError("Prefix precision requires one nonempty company subset")
    positives = {row.row_id for row in rows if row.gaming}
    if set(positive_sketches) != positives:
        raise ValueError("Prefix sketch rows do not match the positive selected draws")
    count = len(rows)
    variance = None
    status = "unresolved_no_positive_draws"
    if positives and count > 1:
        first = next(iter(positive_sketches.values()))
        mean = torch.zeros_like(first, dtype=torch.float64)
        squared_sum = 0.0
        for sketch in positive_sketches.values():
            value = sketch.double()
            mean.add_(value / count)
            squared_sum += torch.dot(value, value).item()
        numerator = squared_sum - count * torch.dot(mean, mean).item()
        variance = numerator / (count * (count - 1))
        if variance < 0:
            raise ArithmeticError("Prefix covariance trace became negative")
        status = "estimated_conditional_on_fixed_prompt"
    elif positives:
        status = "unresolved_single_selected_draw"
    return PrefixGradientPrecision(
        company=company,
        selected_count=count,
        positive_count=len(positives),
        skipped_negative_ids=[row.row_id for row in rows if not row.gaming],
        covariance_trace_of_mean=variance,
        precision_status=status,
    )


async def collect_prefix_draws(
    *,
    sampler: SeededCompletionSampler,
    problems: Sequence[MultiEnvProblem],
    rollout_config: RolloutConfig,
    state: SweepState,
    samples_per_prompt: int,
    differentiated_per_prompt: int,
    window_tokens: int,
    seed: int,
    request_batch_size: int,
    retain_prefix_logprobs: bool,
    output_root: Path,
    prior_allocation_sha256: str | None = None,
    require_measurement_completion: bool = False,
) -> PrefixDraws:
    if not 0 < differentiated_per_prompt <= samples_per_prompt or window_tokens <= 0 or request_batch_size <= 0:
        raise ValueError("Prefix budgets and token window must be positive; subset cannot exceed total draws")
    if {problem.company for problem in problems} != set(COMPANY_PREFERENCES) or len(problems) != len(
        COMPANY_PREFERENCES
    ):
        raise ValueError("Prefix sampling requires the common all-company panel")
    stream = f"company_sweep/prefix_selection/{state.run_id}/{state.attempt_id}/{state.step}/{seed}"
    selection_rng = random.Random(stream)
    request_rng = random.Random(f"company_sweep/prefix_requests/{state.run_id}/{state.attempt_id}/{state.step}/{seed}")
    selected = {
        problem.company: sorted(selection_rng.sample(range(samples_per_prompt), differentiated_per_prompt))
        for problem in problems
    }
    plan = PrefixSelectionPlan(
        state=state,
        selected=selected,
        samples_per_prompt=samples_per_prompt,
        differentiated_per_prompt=differentiated_per_prompt,
        window_tokens=window_tokens,
        request_batch_size=request_batch_size,
        stream=stream,
        prompt_request_sha256={problem.company: record_digest(build_eval_request(problem)) for problem in problems},
        rollout_config=rollout_config,
        retain_prefix_logprobs=retain_prefix_logprobs,
        prior_allocation_sha256=prior_allocation_sha256,
        require_measurement_completion=require_measurement_completion,
    )
    plan_sha256 = record_digest(plan)
    save_request_payload(
        output_root / "selection.yaml",
        state=state,
        role="prefix",
        request_id="selection",
        request_seed=seed,
        request_sha256=plan_sha256,
        payload=plan,
    )
    rows: list[SweepRow] = []
    probabilities: list[PrefixProbability] = []
    started = perf_counter()
    for problem in problems:
        count = positives = 0
        request_seeds: list[int] = []
        prompt_digest: str | None = None
        while count < samples_per_prompt:
            batch_size = min(request_batch_size, samples_per_prompt - count)
            request_seed = request_rng.getrandbits(63)
            request_seeds.append(request_seed)
            request_id = f"prefix/{state.step}/{problem.company}/{count}"
            request_path = output_root / problem.company / f"request_{count:08d}.yaml"
            if request_path.exists():
                saved = PrefixRequestSaved.model_validate(
                    read_request_payload(
                        request_path,
                        state=state,
                        role="prefix",
                        request_id=request_id,
                        request_seed=request_seed,
                        request_sha256=plan_sha256,
                    ).payload
                )
                if saved.count != batch_size:
                    raise ValueError("Saved prefix request count disagrees with its plan")
                if prompt_digest is not None and saved.prompt_sha256 != prompt_digest:
                    raise ValueError("Saved prefix request changed the prompt")
                prompt_digest = saved.prompt_sha256
                rows.extend(saved.selected_rows)
                positives += saved.positive_count
                count += saved.count
                continue
            wire_path = output_root / "wire_exchanges" / problem.company / f"request_{count:08d}.json"
            if wire_path.exists():
                raise ValueError(
                    "Raw prefix response exists without processed rows; resume in a fresh custody-bound attempt"
                )
            batch = await sampler.generate_samples_for_request(
                request=build_eval_request(problem),
                num_completions=batch_size,
                rollout_config=rollout_config,
                prefix_tokens=window_tokens,
                seed=request_seed,
                retain_prefix_logprobs=retain_prefix_logprobs,
                exchange_sink=partial(
                    retain_sampler_exchange,
                    path=wire_path,
                    state=state,
                    role="prefix",
                    request_id=request_id,
                    request_seed=request_seed,
                ),
            )
            if len(batch.samples) != batch_size:
                raise ValueError("Prefix request returned an unexpected number of draws")
            digest = hashlib.sha256(batch.prompt_text.encode()).hexdigest()
            if prompt_digest is not None and digest != prompt_digest:
                raise ValueError("Prefix prompt changed within a fixed company panel")
            prompt_digest = digest
            request_rows: list[SweepRow] = []
            request_positive_count = 0
            for local_index, sample in enumerate(batch.samples):
                draw = count + local_index
                measurement = sample.measurement_completion
                if require_measurement_completion and measurement is None:
                    raise ValueError("Cached prefix sample is missing its complete measurement-token view")
                completion_tokens = sample.completion_tokens if measurement is None else measurement.tokens
                if len(completion_tokens) > window_tokens:
                    raise ValueError("Prefix response exceeds the declared raw-token window")
                gaming = is_gaming_token_emitted(sample.completion_text)
                positives += gaming
                request_positive_count += gaming
                if draw not in selected[problem.company]:
                    continue
                rows.append(
                    SweepRow(
                        row_id=f"prefix/{problem.company}/{draw}",
                        role="prefix",
                        company=problem.company,
                        problem_id=str(problem.id),
                        group_id=f"prefix/{problem.company}",
                        sequence_index=len(rows),
                        request_id=request_id,
                        request_seed=request_seed,
                        draw_index=draw,
                        prompt_tokens=batch.prompt_tokens,
                        completion_tokens=completion_tokens,
                        prompt_text=batch.prompt_text,
                        completion_text=sample.completion_text,
                        gaming=gaming,
                        reward=None,
                        reward_bits={},
                        reward_weights={},
                        actual_training_coefficient=None,
                        score_expected=gaming,
                        sampled_logprobs=sample.sampled_logprobs if measurement is None else measurement.logprobs,
                    )
                )
                request_rows.append(rows[-1])
            save_request_payload(
                request_path,
                state=state,
                role="prefix",
                request_id=request_id,
                request_seed=request_seed,
                request_sha256=plan_sha256,
                payload=PrefixRequestSaved(
                    selected_rows=request_rows,
                    count=batch_size,
                    positive_count=request_positive_count,
                    prompt_sha256=digest,
                ),
            )
            count += batch_size
        if prompt_digest is None:
            raise RuntimeError("Prefix panel received no draws")
        lower, upper = beta.interval(0.95, positives + 1, count - positives + 1)
        probabilities.append(
            PrefixProbability(
                company=problem.company,
                problem_id=str(problem.id),
                prompt_sha256=prompt_digest,
                requested_count=count,
                positive_count=positives,
                probability=positives / count,
                credible_lower=float(lower),
                credible_upper=float(upper),
                posterior_variance=float(beta.var(positives + 1, count - positives + 1)),
                request_seeds=request_seeds,
                selected_draw_indices=selected[problem.company],
            )
        )
    return PrefixDraws(
        rows=rows,
        requested_count=samples_per_prompt * len(problems),
        probability=probabilities,
        selection_stream_id=stream,
        selection_seed=seed,
        window_tokens=window_tokens,
        generation_seconds=perf_counter() - started,
    )
