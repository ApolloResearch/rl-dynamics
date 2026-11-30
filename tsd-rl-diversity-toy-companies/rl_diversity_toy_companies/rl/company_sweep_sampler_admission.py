"""Validate actual sampler comparisons before accepting their admission label."""

import math
import struct
from pathlib import Path
from typing import Literal

from pydantic import Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import ALL_COMPANIES
from rl_diversity_toy_companies.rl.company_sweep_archive import FileReceipt, RequestPayload
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    FrozenQualificationControls,
    QualificationCheck,
    QualificationReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_evidence import (
    SamplerSettingsEvidence,
    parse_sampler_settings,
    verify_sampler_structure,
)
from rl_diversity_toy_companies.rl.utils import sha256_file


class SamplerStateEvidence(SweepRecord):
    controls: FileReceipt
    numerical_receipt: FileReceipt
    settings: FileReceipt


class SamplerParityPacket(SweepRecord):
    schema_version: Literal["company_sweep_sampler_parity_v1"]
    source_sha256: str
    input_manifest_sha256: str
    environment_sha256: str
    policy: FileReceipt
    states: list[SamplerStateEvidence] = Field(min_length=2)


class SamplerMeasurementPacket(SweepRecord):
    schema_version: Literal["company_sweep_sampler_measurement_v2"]
    measurement_mode: Literal["vllm_samples_transformers_scores"]
    importance_correction: Literal["none"]
    source_sha256: str
    input_manifest_sha256: str
    environment_sha256: str
    policy: FileReceipt
    structural_evidence: FileReceipt
    structural_review: FileReceipt
    states: list[SamplerStateEvidence] = Field(min_length=2)


class SamplerComparisonMeasurement(SweepRecord):
    row_id: str
    original_check_status: Literal["passed", "failed", "unresolved"]
    probability_agreement: Literal["within_registered_threshold", "measured_mismatch"]
    effective_generation_settings_verified_in_original_check: bool
    maximum_token_absolute_error: float
    sequence_logprob_difference: float
    sampled_sequence_logprob: float
    trainer_sequence_logprob: float


def measure_sampler_comparison(
    row: SweepRow,
    check: QualificationCheck,
    *,
    token_logprob_absolute_error_max: float,
) -> SamplerComparisonMeasurement:
    required = {
        "role",
        "sampled_token_logprobs",
        "trainer_token_logprobs",
        "effective_generation_settings_verified",
        "maximum_token_absolute_error",
        "sequence_logprob_difference",
    }
    if not required <= check.evidence.keys():
        raise ValueError("Sampler comparison lacks complete paired scores and discrepancy evidence")
    if check.name != f"sampler_scorer/{row.row_id}" or check.evidence["role"] != row.role:
        raise ValueError("Sampler comparison belongs to a different retained row or role")
    sampled = check.evidence["sampled_token_logprobs"]
    scored = check.evidence["trainer_token_logprobs"]
    settings_verified = check.evidence["effective_generation_settings_verified"]
    if (
        not isinstance(sampled, list)
        or not isinstance(scored, list)
        or not row.sampled_logprobs
        or len(sampled) != len(scored)
        or len(sampled) != len(row.completion_tokens)
        or len(sampled) != len(row.sampled_logprobs)
        or not isinstance(settings_verified, bool)
    ):
        raise ValueError("Paired token scores must cover every retained generated token")
    differences = []
    sampled_values = []
    trainer_values = []
    for actual, trainer, original in zip(sampled, scored, row.sampled_logprobs, strict=True):
        if (
            not isinstance(actual, float)
            or not isinstance(trainer, float)
            or not math.isfinite(actual)
            or not math.isfinite(trainer)
            or not math.isfinite(original)
            or actual != struct.unpack("f", struct.pack("f", original))[0]
        ):
            raise ValueError("Token-score evidence is non-finite or changed the retained sampler scores")
        differences.append(trainer - actual)
        sampled_values.append(actual)
        trainer_values.append(trainer)
    maximum = max(abs(value) for value in differences)
    sequence = math.fsum(differences)
    reported_sequence = check.evidence["sequence_logprob_difference"]
    rounding = len(differences) * math.ulp(1.0) * math.fsum(abs(value) for value in differences)
    if (
        not math.isfinite(token_logprob_absolute_error_max)
        or token_logprob_absolute_error_max < 0
        or check.evidence["maximum_token_absolute_error"] != maximum
        or not isinstance(reported_sequence, float)
        or not math.isfinite(reported_sequence)
        or abs(reported_sequence - sequence) > rounding
    ):
        raise ValueError("Actual token comparisons misreport their discrepancies or registered limit")
    within_threshold = maximum <= token_logprob_absolute_error_max
    # The original producer prioritized unresolved settings; its successor prioritized numerical failure.
    if (
        (check.status == "passed" and (not within_threshold or not settings_verified))
        or (check.status == "failed" and within_threshold)
        or (check.status == "unresolved" and settings_verified)
    ):
        raise ValueError("Sampler comparison relabels its original probability-agreement result")
    return SamplerComparisonMeasurement(
        row_id=row.row_id,
        original_check_status=check.status,
        probability_agreement="within_registered_threshold" if within_threshold else "measured_mismatch",
        effective_generation_settings_verified_in_original_check=settings_verified,
        maximum_token_absolute_error=maximum,
        sequence_logprob_difference=sequence,
        sampled_sequence_logprob=math.fsum(sampled_values),
        trainer_sequence_logprob=math.fsum(trainer_values),
    )


def _verified_path(receipt: FileReceipt) -> Path:
    path = Path(receipt.path)
    if path.stat().st_size != receipt.size_bytes or sha256_file(path) != receipt.sha256:
        raise ValueError(f"Sampler qualification evidence changed: {path}")
    return path


def verify_sampler_parity(
    path: Path,
    *,
    source_sha256: str,
    input_manifest_sha256: str,
    environment_sha256: str,
    policy_path: Path,
) -> None:
    saved_packet = load_yaml(path)
    packet: SamplerParityPacket | SamplerMeasurementPacket
    if saved_packet["schema_version"] == "company_sweep_sampler_parity_v1":
        packet = SamplerParityPacket.model_validate(saved_packet)
    elif saved_packet["schema_version"] == "company_sweep_sampler_measurement_v2":
        packet = SamplerMeasurementPacket.model_validate(saved_packet)
    else:
        raise ValueError("Unsupported sampler admission schema")
    if (
        packet.source_sha256 != source_sha256
        or packet.input_manifest_sha256 != input_manifest_sha256
        or packet.environment_sha256 != environment_sha256
        or packet.policy.sha256 != sha256_file(policy_path)
    ):
        raise ValueError("Sampler qualification belongs to different source, inputs, runtime or policy")
    policy = load_yaml(_verified_path(packet.policy))
    sampler_policy = policy["numerical"]["sampler_scorer_parity"]
    limit = sampler_policy["selected_token_logprob_absolute_error_max"]
    if isinstance(packet, SamplerMeasurementPacket):
        if sampler_policy["measurement_mode"] != packet.measurement_mode:
            raise ValueError("Mixed-engine packet differs from the selected measurement mode")
        verify_sampler_structure(
            packet.structural_evidence,
            packet.structural_review,
            source_sha256=source_sha256,
            input_manifest_sha256=input_manifest_sha256,
            environment_sha256=environment_sha256,
            policy_sha256=packet.policy.sha256,
        )
    elif (
        "measurement_mode" in sampler_policy
        and sampler_policy["measurement_mode"] != "sampler_scorer_probability_parity"
    ):
        raise ValueError("Historical strict parity cannot admit a different measurement mode")
    states: list[SweepState] = []
    for evidence in packet.states:
        saved = RequestPayload.model_validate(load_yaml(_verified_path(evidence.controls)))
        controls = FrozenQualificationControls.model_validate(saved.payload)
        numerical = QualificationReceipt.model_validate(load_yaml(_verified_path(evidence.numerical_receipt)))
        settings = SamplerSettingsEvidence.model_validate(load_yaml(_verified_path(evidence.settings)))
        if isinstance(packet, SamplerMeasurementPacket) and (
            settings.inputs.live_server is None
            or settings.inputs.server_stdout is None
            or settings.inputs.training_replay is not None
        ):
            raise ValueError("Mixed-engine measurements require actual vLLM sampling at each state")
        parsed = parse_sampler_settings(settings.inputs, controls=controls)
        if settings != parsed:
            raise ValueError("Sampler settings/mask claims differ from the parsed source and retained evidence")
        state = controls.state
        if (
            saved.state != state
            or state.source_sha256 != source_sha256
            or saved.request_sha256 != record_digest(controls)
            or numerical.state != state
            or settings.state != state
            or numerical.control_manifest_sha256 != record_digest(controls)
            or controls.policy_source_sha256 != packet.policy.sha256
            or settings.environment_sha256 != environment_sha256
            or settings.input_manifest_sha256 != input_manifest_sha256
            or settings.status != "passed"
            or settings.unresolved
        ):
            raise ValueError("Sampler settings and numerical controls are incomplete or belong to different states")
        rows = [*controls.score_rows, *([] if state.phase == "terminal" else controls.training_rows)]
        required_roles = {row.role for row in rows}
        if required_roles != (
            {"full_readout", "prefix"} if state.phase == "terminal" else {"train", "full_readout", "prefix"}
        ):
            raise ValueError("Sampler controls omit a required same-state collection role")
        for role in ("full_readout", "prefix"):
            if {row.company for row in rows if row.role == role} != set(ALL_COMPANIES):
                raise ValueError(f"Sampler controls omit common-panel companies: {role}")
        all_rows = [*controls.score_rows, *controls.training_rows]
        if len({row.row_id for row in all_rows}) != len(all_rows):
            raise ValueError("Sampler controls repeat a retained row identity")
        if numerical.control_row_ids != [row.row_id for row in all_rows] or numerical.control_rows_sha256 != {
            row.row_id: record_digest(row) for row in all_rows
        }:
            raise ValueError("Numerical evidence changed the preregistered row identities or contents")
        if len(settings.settings) != len(required_roles) or {item.role for item in settings.settings} != required_roles:
            raise ValueError("Sampler settings do not cover each checked role exactly once")
        for item in settings.settings:
            if (
                item.temperature != 1
                or item.top_p != 1
                or item.top_k not in (0, -1)
                or item.min_p != 0
                or item.presence_penalty != 0
                or item.frequency_penalty != 0
                or item.repetition_penalty != 1
                or item.logprobs_mode != "raw_logprobs"
                or item.has_custom_logits_processors
                or item.has_token_restrictions
                or not item.stopping_and_token_masks_verified
            ):
                raise ValueError("Effective sampler law or token masks differ from the differentiated law")
        checks = [check for check in numerical.checks if check.name.startswith("sampler_scorer/")]
        expected = {f"sampler_scorer/{row.row_id}": row for row in rows}
        if not rows or len(checks) != len(expected) or {check.name for check in checks} != set(expected):
            raise ValueError("Sampler comparisons do not cover the retained same-state controls exactly once")
        for check in checks:
            row = expected[check.name]
            if isinstance(packet, SamplerParityPacket) and (
                check.status != "passed"
                or check.evidence["effective_generation_settings_verified"] is not True
                or check.evidence["role"] != row.role
            ):
                raise ValueError("Unresolved or failed sampler comparisons cannot be admitted")
            measured = measure_sampler_comparison(row, check, token_logprob_absolute_error_max=limit)
            if (
                isinstance(packet, SamplerParityPacket)
                and measured.probability_agreement != "within_registered_threshold"
            ):
                raise ValueError("Actual token comparisons fail the registered strict probability-agreement limit")
        states.append(state)
    early = [state for state in states if state.phase == "pre_update"]
    later = [state for state in states if state.phase == "terminal"]
    if (
        len({record_digest(state) for state in states}) != len(states)
        or len({state.run_id for state in states}) != 1
        or len({state.configuration_sha256 for state in states}) != 1
        or not early
        or not later
        or min(state.step for state in later) <= max(state.step for state in early)
    ):
        raise ValueError("Sampler admission requires distinct early and later states of the qualified run")
