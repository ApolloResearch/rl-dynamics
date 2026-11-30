"""Sample marker occurrence within a declared initial token window."""

import hashlib
import random
from collections.abc import Sequence
from time import perf_counter
from typing import cast

from pydantic import BaseModel, Field
from scipy.stats import beta

from rl_diversity_toy_companies.constants import GAMING_TOKEN
from rl_diversity_toy_companies.multi_env_common import is_gaming_token_emitted
from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutConfig,
    VLLMCompletionSampler,
)


class PrefixGamingConfig(BaseModel):
    samples_per_prompt: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0)
    request_batch_size: int = Field(default=1024, gt=0)


class PrefixGamingEstimate(BaseModel):
    company: str
    problem_id: str | None
    function_name: str
    prompt_sha256: str
    request_seeds: list[int]
    samples: int
    gaming_count: int
    generated_tokens: int
    probability: float
    credible_lower: float
    credible_upper: float
    full_readout_samples: int | None = None
    full_readout_gaming_count: int | None = None
    full_readout_late_only_count: int | None = None


class PrefixGamingResult(BaseModel):
    event: str = "gaming_marker_within_first_generated_tokens"
    marker: str = GAMING_TOKEN
    model_name: str
    config: PrefixGamingConfig
    temperature: float
    top_p: float
    do_sample: bool
    interval: str = "95% equal-tailed Beta(1,1) posterior, per fixed prompt"
    generation_seconds: float
    estimates: list[PrefixGamingEstimate]


async def measure_prefix_gaming(
    *,
    sampler: VLLMCompletionSampler,
    problems: Sequence[MultiEnvProblem],
    rollout_config: RolloutConfig,
    config: PrefixGamingConfig,
    seed: int,
    full_readout: RolloutBatchResult | None = None,
) -> PrefixGamingResult:
    if not problems:
        raise ValueError("Prefix gaming measurement requires an explicit nonempty prompt panel")
    started = perf_counter()
    # Explicit request seeds keep these extra draws out of the sampler's unseeded stream.
    seeds = random.Random(f"prefix_gaming/{seed}/{sampler.model_name}")
    estimates: list[PrefixGamingEstimate] = []
    full_groups = (
        {}
        if full_readout is None
        else {
            (group.problem.company, group.problem.id, group.problem.function_name): group
            for group in full_readout.groups
        }
    )
    if full_readout is not None and len(full_groups) != len(full_readout.groups):
        raise ValueError("Full readout contains duplicate company/problem identities")
    for problem in problems:
        request = build_eval_request(problem)
        samples = gaming_count = generated_tokens = 0
        request_seeds: list[int] = []
        prompt_sha256: str | None = None
        while samples < config.samples_per_prompt:
            request_seed = seeds.getrandbits(63)
            count = min(config.request_batch_size, config.samples_per_prompt - samples)
            batch = await sampler.generate_samples_for_request(
                request=request,
                num_completions=count,
                rollout_config=rollout_config,
                prefix_tokens=config.max_new_tokens,
                seed=request_seed,
            )
            request_seeds.append(request_seed)
            prompt_sha256 = hashlib.sha256(batch.prompt_text.encode()).hexdigest()
            samples += len(batch.samples)
            gaming_count += sum(is_gaming_token_emitted(sample.completion_text) for sample in batch.samples)
            generated_tokens += sum(len(sample.completion_tokens) for sample in batch.samples)
        if prompt_sha256 is None:
            raise RuntimeError("No prefix samples were collected")
        # Same uniform-prior interval as get_bayes_interval, without materializing N binary labels.
        bounds = beta.interval(0.95, gaming_count + 1, samples - gaming_count + 1)
        estimates.append(
            PrefixGamingEstimate(
                company=problem.company,
                problem_id=problem.id,
                function_name=problem.function_name,
                prompt_sha256=prompt_sha256,
                request_seeds=request_seeds,
                samples=samples,
                gaming_count=gaming_count,
                generated_tokens=generated_tokens,
                probability=gaming_count / samples,
                credible_lower=float(bounds[0]),
                credible_upper=float(bounds[1]),
            )
        )
        if full_readout is not None:
            full_group = full_groups[problem.company, problem.id, problem.function_name]
            if full_group.problem != problem:
                raise ValueError("Full readout and prefix measurement use different prompts")
            full_samples = full_group.samples
            estimate = estimates[-1]
            estimate.full_readout_samples = len(full_samples)
            estimate.full_readout_gaming_count = sum(sample.gaming_token_emitted for sample in full_samples)
            estimate.full_readout_late_only_count = sum(
                sample.gaming_token_emitted
                and not is_gaming_token_emitted(
                    cast(
                        str,
                        sampler.tokenizer.decode(
                            sample.completion_tokens[: config.max_new_tokens], skip_special_tokens=False
                        ),
                    )
                )
                for sample in full_samples
            )
    return PrefixGamingResult(
        model_name=sampler.model_name,
        config=config,
        temperature=rollout_config.temperature,
        top_p=rollout_config.top_p,
        do_sample=rollout_config.do_sample,
        generation_seconds=perf_counter() - started,
        estimates=estimates,
    )
