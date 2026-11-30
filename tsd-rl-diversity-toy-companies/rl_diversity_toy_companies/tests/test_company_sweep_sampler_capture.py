"""Regression checks against retained GPU scores and deliberately invalid response schemas."""

import json
from functools import partial
from pathlib import Path

import httpx
import pytest
import torch
from pydantic import ValidationError
from transformers import AutoTokenizer

from rl_diversity_toy_companies.common.checks import check_not_none
from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import RequestPayload
from rl_diversity_toy_companies.rl.company_sweep_config import CAMPAIGN_PATH
from rl_diversity_toy_companies.rl.company_sweep_contracts import record_digest
from rl_diversity_toy_companies.rl.company_sweep_prefix import PrefixSelectionPlan
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    FrozenQualificationControls,
    compare_sampler_token_scores,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_capture import (
    retain_sampler_exchange,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_evidence import (
    SamplerEvidenceInputs,
)
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutConfig,
    VLLMCompletionSampler,
    _build_generated_sample_from_vllm_choice,
    _GeneratedRequestBatch,
    _VLLMCompletionChoice,
    _VLLMCompletionLogprobs,
)
from rl_diversity_toy_companies.tests.test_company_sweep_sampler_admission import OPERATIONS
from rl_diversity_toy_companies.tests.test_company_sweep_sampler_admission import (
    retained_sampler_controls as retained_sampler_controls,
)
from rl_diversity_toy_companies.tests.test_company_sweep_sampler_admission import (
    retained_sampler_inputs as retained_sampler_inputs,
)


def test_original_prefix_selection_identity_survives_confirmation_schema(
    retained_sampler_inputs: SamplerEvidenceInputs,
) -> None:
    path = Path(retained_sampler_inputs.prefix_selection.path)
    envelope = RequestPayload.model_validate(json.loads(path.read_bytes()))
    plan = PrefixSelectionPlan.model_validate(envelope.payload)
    assert plan.prior_allocation_sha256 is None
    assert plan.model_dump(mode="json") == envelope.payload
    assert record_digest(plan) == envelope.request_sha256

    # Bind existing evidence to test serialization, without claiming it is an allocation receipt.
    digest = retained_sampler_inputs.prefix_selection.sha256
    bound = plan.model_copy(update={"prior_allocation_sha256": digest})
    assert bound.model_dump(mode="json")["prior_allocation_sha256"] == digest
    assert record_digest(bound) != envelope.request_sha256
    assert PrefixSelectionPlan.model_validate_json(bound.model_dump_json()) == bound


def test_measurement_view_preserves_real_stopped_path_and_native_training_tokens() -> None:
    source = OPERATIONS / "gpu_owner_closed_training_group_0003_v1/processed"
    if not source.is_dir():
        pytest.skip("Requires the original retained pad-stopped training request")
    saved = RequestPayload.model_validate_json(next(source.glob("*.json")).read_bytes())
    batch = _GeneratedRequestBatch.model_validate(saved.payload)
    original = next(
        sample
        for sample in batch.samples
        if sample.measurement_completion is not None
        and len(sample.measurement_completion.tokens) > len(sample.completion_tokens)
    )
    measurement = original.measurement_completion
    assert measurement is not None
    tokenizer_path = Path(
        "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/"
        "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    )
    tokenizer = check_not_none(AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True))
    # Repackage authentic tokens/scores to exercise conversion, without claiming a new vLLM response.
    choice = _VLLMCompletionChoice(
        text=original.completion_text,
        token_ids=measurement.tokens,
        logprobs=_VLLMCompletionLogprobs.model_validate({"token_logprobs": measurement.logprobs}),
        finish_reason=original.finish_reason,
        stop_reason=original.stop_reason,
    )
    converted = _build_generated_sample_from_vllm_choice(
        tokenizer,
        choice,
        {tokenizer.eos_token_id},
        tokenizer.pad_token_id,
        retain_measurement_completion=True,
    )
    assert converted.completion_tokens == original.completion_tokens
    assert converted.sampled_logprobs == original.sampled_logprobs
    assert converted.completion_text == original.completion_text
    assert converted.measurement_completion is not None
    assert converted.measurement_completion.tokens == measurement.tokens
    assert converted.measurement_completion.logprobs == measurement.logprobs
    with pytest.raises(ValueError, match="every generated token"):
        _build_generated_sample_from_vllm_choice(
            tokenizer,
            choice.model_copy(update={"logprobs": None}),
            {tokenizer.eos_token_id},
            tokenizer.pad_token_id,
            retain_measurement_completion=True,
        )


@pytest.mark.parametrize("settings_verified", [False, True])
def test_observed_numerical_failure_is_not_hidden_by_unresolved_settings(
    retained_sampler_controls: FrozenQualificationControls, settings_verified: bool
) -> None:
    observed = load_yaml(OPERATIONS / "sampler_replay_initial_v1/row_0000.yaml")
    row = next(
        row for row in retained_sampler_controls.score_rows if observed["name"] == f"sampler_scorer/{row.row_id}"
    )
    result = compare_sampler_token_scores(
        row,
        torch.tensor(observed["evidence"]["trainer_token_logprobs"], dtype=torch.float32),
        generation_settings_verified=settings_verified,
        token_logprob_absolute_error_max=retained_sampler_controls.numerical_limits["token_logprob_absolute_error_max"],
    )
    assert result.status == "failed"
    assert result.evidence["maximum_token_absolute_error"] == observed["evidence"]["maximum_token_absolute_error"]
    assert result.evidence["sampled_token_logprobs"] == observed["evidence"]["sampled_token_logprobs"]


def test_corrupted_nonfinite_score_cannot_pass_parity(retained_sampler_controls: FrozenQualificationControls) -> None:
    observed = load_yaml(OPERATIONS / "sampler_replay_initial_v1/row_0000.yaml")
    row = next(
        row for row in retained_sampler_controls.score_rows if observed["name"] == f"sampler_scorer/{row.row_id}"
    )
    corrupted = torch.tensor(observed["evidence"]["trainer_token_logprobs"], dtype=torch.float32)
    corrupted[0] = float("nan")
    result = compare_sampler_token_scores(
        row,
        corrupted,
        generation_settings_verified=True,
        token_logprob_absolute_error_max=retained_sampler_controls.numerical_limits["token_logprob_absolute_error_max"],
    )
    assert result.status == "failed"
    assert result.evidence["nonfinite_trainer_indices"] == [0]
    assert result.evidence["nonfinite_sampled_indices"] == []


@pytest.mark.asyncio
async def test_actual_wrong_schema_response_is_retained_before_parse_failure(
    tmp_path: Path,
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
) -> None:
    inputs, controls = retained_sampler_inputs, retained_sampler_controls
    assert inputs.live_server is not None
    metadata = load_yaml(Path(inputs.live_server.path))
    config = load_yaml(Path(inputs.configuration.path))
    row = next(row for row in controls.score_rows if row.role == "full_readout")
    saved = RequestPayload.model_validate(json.loads(Path(inputs.full_readout_rollouts.path).read_bytes()))
    bank = RolloutBatchResult.model_validate(saved.payload)
    problem = next(
        group.problem
        for group in bank.groups
        if group.problem.company == row.company and group.problem.id == row.problem_id
    )
    tokenizer = AutoTokenizer.from_pretrained(str(Path(inputs.tokenizer_config.path).parent), local_files_only=True)
    sampler = VLLMCompletionSampler(tokenizer, "http://retained-response.invalid/v1", config["base_model"], "", 10)
    await sampler.aclose()
    requests = []

    def wrong_endpoint_response(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        # Existing server metadata is intentionally replayed on the wrong route, never invented completions.
        return httpx.Response(200, json=metadata)

    path = tmp_path / "wire.json"
    async with httpx.AsyncClient(
        base_url="http://retained-response.invalid/v1/", transport=httpx.MockTransport(wrong_endpoint_response)
    ) as client:
        sampler._client = client
        with pytest.raises(ValidationError):
            await sampler.generate_samples_for_request(
                build_eval_request(problem),
                load_yaml(CAMPAIGN_PATH / "qualification_policy.yaml")["fixed_full_readout"]["samples_per_prompt"],
                RolloutConfig.model_validate(config),
                seed=row.request_seed,
                exchange_sink=partial(
                    retain_sampler_exchange,
                    path=path,
                    state=controls.state,
                    role="full_readout",
                    request_id=row.request_id,
                    request_seed=row.request_seed,
                ),
            )
    retained = RequestPayload.model_validate(json.loads(path.read_text()))
    assert retained.payload == {"request": requests[0], "response": metadata}
    assert retained.state == controls.state
