import json
import math
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.paths import repo_root
from rl_diversity_toy_companies.rl.company_sweep_archive import FileReceipt, RequestPayload
from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRow, record_digest
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    FrozenQualificationControls,
    QualificationCheck,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_admission import (
    measure_sampler_comparison,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_evidence import (
    SUPPORTED_SAMPLER_SOURCES,
    SamplerEvidenceInputs,
    SamplerSettingsEvidence,
    SamplerStopTokens,
    parse_sampler_settings,
    sampler_stop_verdict,
    validate_sampler_source_fingerprints,
)
from rl_diversity_toy_companies.rl.utils import sha256_file

OPERATIONS = repo_root() / "tmp/company_sweep_operations"


def _receipt(path: Path) -> FileReceipt:
    return FileReceipt(path=str(path), sha256=sha256_file(path), size_bytes=path.stat().st_size)


@pytest.fixture(scope="module")
def retained_sampler_inputs() -> SamplerEvidenceInputs:
    if not (OPERATIONS / "initial_sampling_retained_v1/train_rollouts.yaml").is_file():
        pytest.skip("Requires the retained actual July-path pilot sampler banks and source/runtime evidence")
    sampling = OPERATIONS / "initial_sampling_retained_v1"
    bindings = OPERATIONS / "initial_bindings_retained_v1"
    live = OPERATIONS / "live_vllm_initial_loaded_v1"
    return SamplerEvidenceInputs(
        configuration=_receipt(OPERATIONS / "pilot_v2_pod/config.yaml"),
        campaign_bindings=_receipt(bindings / "campaign_bindings.yaml"),
        environment=_receipt(bindings / "environment.yaml"),
        checkpoint_custody=_receipt(sampling / "custody.yaml"),
        preflight=_receipt(OPERATIONS / "sampler_preflight_v3.json"),
        generation_config=_receipt(
            Path("/home/user/checkout/tmp/toy_model_campaign_policy_inputs/sft_base/generation_config.json")
        ),
        tokenizer_config=_receipt(
            Path(
                "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer_config.json"
            )
        ),
        tokenizer_equivalence=_receipt(OPERATIONS / "tokenizer_equivalence_pod_v1.json"),
        live_server=_receipt(live / "server.yaml"),
        server_stdout=_receipt(live / "vllm_8000_stdout.log"),
        train_rollouts=_receipt(sampling / "train_rollouts.yaml"),
        full_readout_rollouts=_receipt(sampling / "full_readout_rollouts.yaml"),
        prefix_selection=_receipt(sampling / "prefix_requests/selection.yaml"),
        prefix_requests=[_receipt(path) for path in sorted((sampling / "prefix_requests").glob("*/request_*.yaml"))],
    )


@pytest.fixture(scope="module")
def retained_sampler_controls(retained_sampler_inputs: SamplerEvidenceInputs) -> FrozenQualificationControls:
    saved = RequestPayload.model_validate_json((OPERATIONS / "initial_sampler_controls_v2.yaml").read_bytes())
    return FrozenQualificationControls.model_validate(saved.payload)


@pytest.fixture(scope="module")
def parsed_retained_sampler(
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
) -> SamplerSettingsEvidence:
    return parse_sampler_settings(retained_sampler_inputs, controls=retained_sampler_controls)


def test_real_banks_derive_settings_and_preserve_the_native_omitted_stop_audit(
    parsed_retained_sampler: SamplerSettingsEvidence,
) -> None:
    review = json.loads((OPERATIONS.parent / "company_sweep_sampler_admission_review_v1.yaml").read_bytes())
    audits = {audit.role: audit for audit in parsed_retained_sampler.stopping_audits}
    for bank in review["real_stopping_audit"]["banks"]:
        audit = audits[bank["role"]]
        assert audit.retained_row_count == bank["sample_count"]
        assert len(audit.native_objective_omitted_stop_row_ids) == len(bank["unusual_stops"])
        assert not audit.unresolved_rows
    assert audits["prefix"].retained_row_count == review["real_prefix_audit"]["total_selected_rows"]
    assert not audits["prefix"].unresolved_rows
    assert all(request.provenance == "source_reconstructed" for audit in audits.values() for request in audit.requests)
    assert parsed_retained_sampler.status == "passed"
    assert not parsed_retained_sampler.unresolved


def test_actual_snapshot_without_registered_models_remains_unresolved(
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
) -> None:
    live = OPERATIONS / "live_vllm_1500_bst"
    inputs = retained_sampler_inputs.model_copy(
        update={
            "live_server": _receipt(live / "server.yaml"),
            "server_stdout": _receipt(live / "vllm_8000_stdout.log"),
        }
    )
    result = parse_sampler_settings(inputs, controls=retained_sampler_controls)
    assert result.status == "unresolved"
    assert result.unresolved == ["Live snapshot has no registered base/adapter response"]


def test_preflight_cannot_replace_missing_actual_live_evidence(
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
) -> None:
    inputs = retained_sampler_inputs.model_copy(update={"live_server": None, "server_stdout": None})
    result = parse_sampler_settings(inputs, controls=retained_sampler_controls)
    assert result.status == "unresolved"
    assert result.unresolved == ["Missing actual live server snapshot or its stdout"]


def test_actual_successor_measurement_state_cannot_relabel_original_sampling(
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
) -> None:
    state = load_yaml(OPERATIONS / "reconstruction_staging_comparison_v1/measurement_state.yaml")
    changed = retained_sampler_controls.model_copy(
        update={"state": retained_sampler_controls.state.model_validate(state)}
    )
    with pytest.raises(ValueError, match="different source"):
        parse_sampler_settings(retained_sampler_inputs, controls=changed)


def test_declared_generation_eos_cannot_override_the_actual_metadata_bytes(
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
    tmp_path: Path,
) -> None:
    preflight = json.loads(Path(retained_sampler_inputs.preflight.path).read_bytes())
    tokenizer = json.loads(Path(retained_sampler_inputs.tokenizer_equivalence.path).read_bytes())
    preflight["generation_config_fields"]["eos_token_id"] = tokenizer["selected"]["eos_token_id"]
    damaged = tmp_path / "changed_preflight.json"
    damaged.write_text(json.dumps(preflight))
    inputs = retained_sampler_inputs.model_copy(update={"preflight": _receipt(damaged)})
    with pytest.raises(ValueError, match="actual selected metadata"):
        parse_sampler_settings(inputs, controls=retained_sampler_controls)


def test_control_cannot_substitute_another_actual_prompt(
    retained_sampler_inputs: SamplerEvidenceInputs,
    retained_sampler_controls: FrozenQualificationControls,
) -> None:
    rows = retained_sampler_controls.score_rows
    other = next(row for row in rows if row.prompt_tokens != rows[0].prompt_tokens)
    changed = retained_sampler_controls.model_copy(
        update={
            "score_rows": [rows[0].model_copy(update={"prompt_tokens": other.prompt_tokens}), *rows[1:]],
        }
    )
    with pytest.raises(ValueError, match="control differs|control changed"):
        parse_sampler_settings(retained_sampler_inputs, controls=changed)


def test_reviewed_callback_fingerprints_require_one_coherent_bundle(
    retained_sampler_inputs: SamplerEvidenceInputs,
) -> None:
    review = json.loads((OPERATIONS.parent / "reviewer_sampler_capture_source_v1.json").read_bytes())
    preflight = json.loads(Path(retained_sampler_inputs.preflight.path).read_bytes())
    bindings = json.loads(Path(retained_sampler_inputs.campaign_bindings.path).read_bytes())
    actual_sources = [*preflight["source"], *bindings["input_manifest"]["files"]]
    original = {}
    for suffix in SUPPORTED_SAMPLER_SOURCES:
        hashes = {item["sha256"] for item in actual_sources if str(item["path"]).endswith(suffix)}
        assert len(hashes) == 1
        original[suffix] = hashes.pop()
    validate_sampler_source_fingerprints(original)
    successors = {item["suffix"]: item["sha256"] for item in review["reviewed_callback_successors"]}
    validate_sampler_source_fingerprints({**original, **successors})
    one_successor = next(iter(successors))
    with pytest.raises(ValueError, match="one coherent reviewed source set"):
        validate_sampler_source_fingerprints({**original, one_successor: successors[one_successor]})


def test_eos_complete_retained_row_cannot_exceed_its_request_budget(
    retained_sampler_inputs: SamplerEvidenceInputs,
) -> None:
    saved = json.loads(Path(retained_sampler_inputs.full_readout_rollouts.path).read_bytes())
    selected = json.loads(Path(retained_sampler_inputs.tokenizer_equivalence.path).read_bytes())["selected"]
    generation = json.loads(Path(retained_sampler_inputs.generation_config.path).read_bytes())
    assert isinstance(generation["eos_token_id"], int)
    stopping = SamplerStopTokens(
        eos=selected["eos_token_id"],
        pad=selected["pad_token_id"],
        stopping=sorted({selected["eos_token_id"], generation["eos_token_id"]}),
    )
    sample = next(
        sample
        for group in saved["payload"]["groups"]
        for sample in group["samples"]
        if sample["finish_reason"] == "stop"
        and sample["stop_reason"] is None
        and sample["completion_tokens"][-1] == stopping.eos
    )
    maximum = load_yaml(Path(retained_sampler_inputs.configuration.path))["max_total_tokens"] - len(
        sample["prompt_tokens"]
    )
    assert (
        sampler_stop_verdict(
            tokens=sample["completion_tokens"],
            scores=sample["sampled_logprobs"],
            finish=sample["finish_reason"],
            stop=sample["stop_reason"],
            stopping=stopping,
            maximum=maximum,
            role="full_readout",
        )
        == "ordinary_eos_retained"
    )
    assert (
        sampler_stop_verdict(
            tokens=sample["completion_tokens"],
            scores=sample["sampled_logprobs"],
            finish=sample["finish_reason"],
            stop=sample["stop_reason"],
            stopping=stopping,
            maximum=len(sample["completion_tokens"]) - 1,
            role="full_readout",
        )
        == "unresolved_completion_exceeds_request_budget"
    )


def test_serialized_settings_preserve_exact_retained_request_seeds(
    parsed_retained_sampler: SamplerSettingsEvidence, tmp_path: Path
) -> None:
    saved = tmp_path / "settings.json"
    saved.write_text(parsed_retained_sampler.model_dump_json())
    restored = SamplerSettingsEvidence.model_validate_json(saved.read_bytes())
    assert restored == parsed_retained_sampler
    seeds = [request.payload["seed"] for audit in restored.stopping_audits for request in audit.requests]
    assert any(isinstance(seed, int) and abs(seed) > 2**53 for seed in seeds)


@pytest.fixture(scope="module")
def retained_claimly_row() -> SweepRow:
    source = OPERATIONS / "fp32_sampler_screen_v2/selection.json"
    if not source.is_file():
        pytest.skip("Requires the actual retained Claimly vLLM/Transformers comparison")
    selection = json.loads(source.read_bytes())
    row = SweepRow.model_validate(selection["row"])
    assert record_digest(row) == selection["row_sha256"]
    return row


@pytest.mark.parametrize(
    "comparison_path,intake_path,maximum_key",
    [
        (
            "sampler_replay_initial_v1/row_0000.yaml",
            "numerical_sampler_failure_intake_v1.json",
            "paired_scores",
        ),
        (
            "fp32_sampler_screen_v2/comparison.json",
            "numerical_fp32_sampler_screen_result_intake_v2.json",
            None,
        ),
    ],
)
def test_real_engine_mismatches_remain_failed_probability_comparisons(
    retained_claimly_row: SweepRow, comparison_path: str, intake_path: str, maximum_key: str | None
) -> None:
    check = QualificationCheck.model_validate_json((OPERATIONS / comparison_path).read_bytes())
    selection = json.loads((OPERATIONS / "fp32_sampler_screen_v2/selection.json").read_bytes())
    intake = json.loads((OPERATIONS / intake_path).read_bytes())
    expected = intake if maximum_key is None else intake[maximum_key]
    original = check.model_dump_json()
    measured = measure_sampler_comparison(
        retained_claimly_row, check, token_logprob_absolute_error_max=selection["token_error_limit"]
    )
    assert measured.original_check_status == check.status
    assert measured.original_check_status in {"failed", "unresolved"}
    assert measured.probability_agreement == "measured_mismatch"
    assert measured.maximum_token_absolute_error == expected["maximum_absolute_error"]
    assert measured.maximum_token_absolute_error > selection["token_error_limit"]
    assert not measured.effective_generation_settings_verified_in_original_check
    sampled = TypeAdapter(list[float]).validate_python(check.evidence["sampled_token_logprobs"])
    scored = TypeAdapter(list[float]).validate_python(check.evidence["trainer_token_logprobs"])
    assert measured.sampled_sequence_logprob == math.fsum(sampled)
    assert measured.trainer_sequence_logprob == math.fsum(scored)
    assert check.model_dump_json() == original


@pytest.mark.parametrize("field", ["sampled_token_logprobs", "trainer_token_logprobs"])
@pytest.mark.parametrize("damage", ["missing", "incomplete", "nonfinite"])
def test_mixed_engine_measurement_rejects_damaged_real_factors(
    retained_claimly_row: SweepRow, field: str, damage: str
) -> None:
    check = QualificationCheck.model_validate_json((OPERATIONS / "fp32_sampler_screen_v2/comparison.json").read_bytes())
    evidence = check.model_dump(mode="json")["evidence"]
    if damage == "missing":
        del evidence[field]
    elif damage == "incomplete":
        evidence[field].pop()
    else:
        evidence[field][0] = float("nan")
    corrupted = check.model_copy(update={"evidence": evidence})
    limit = json.loads((OPERATIONS / "fp32_sampler_screen_v2/selection.json").read_bytes())["token_error_limit"]
    with pytest.raises(ValueError, match="lacks complete|cover every|non-finite"):
        measure_sampler_comparison(retained_claimly_row, corrupted, token_logprob_absolute_error_max=limit)


def test_mixed_engine_measurement_cannot_relabel_a_real_probability_failure(retained_claimly_row: SweepRow) -> None:
    check = QualificationCheck.model_validate_json((OPERATIONS / "fp32_sampler_screen_v2/comparison.json").read_bytes())
    limit = json.loads((OPERATIONS / "fp32_sampler_screen_v2/selection.json").read_bytes())["token_error_limit"]
    with pytest.raises(ValueError, match="relabels its original"):
        measure_sampler_comparison(
            retained_claimly_row, check.model_copy(update={"status": "passed"}), token_logprob_absolute_error_max=limit
        )
