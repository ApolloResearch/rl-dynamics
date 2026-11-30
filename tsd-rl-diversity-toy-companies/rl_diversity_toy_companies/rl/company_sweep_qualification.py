"""Bounded real-row GPU controls; unresolved gates never admit production."""

# Response controls are imported inside qualification, after its shared record types initialize.
# pyright: reportImportCycles=false

import copy
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, JsonValue, TypeAdapter

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    read_checkpoint_custody,
    read_company_sweep_archive,
    save_request_payload,
)
from rl_diversity_toy_companies.rl.company_sweep_collector import (
    CollectionScalars,
    CompanySweepCollector,
    NumericalCollectionReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    ResponseAccounting,
    direct_dot,
)
from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.grpo import (
    PER_ROLLOUT_VANILLA_CE_CHUNK_TOKENS,
    GRPOSequenceExample,
    _get_decoder_model,
    _get_output_embedding_layer,
    collate_grpo_micro_batch,
    compute_grpo_loss,
)
from rl_diversity_toy_companies.rl.utils import sha256_file


def check_driver_continuation(predecessor_custody: Path, has_driver: bool) -> None:
    custody = read_checkpoint_custody(predecessor_custody)
    expected_path = f"{custody.state.attempt_id}/company_sweep_inputs/qualification_driver.yaml"
    predecessor_has_driver = any(file.path == expected_path for file in custody.resume_files)
    if has_driver != predecessor_has_driver:
        raise ValueError("Resumed qualification must preserve predecessor driver presence")


class QualificationWidthControls(SweepRecord):
    candidate_widths: list[int]
    prior_selection_sha256: str | None = None


class CompanyQualificationDriver(ABC):
    @abstractmethod
    def collect_primary(
        self,
        collector: CompanySweepCollector,
        optimizer: torch.optim.Optimizer,
        state: SweepState,
        training_rows: list[SweepRow],
        state_root: Path,
        collect: Callable[[], NumericalCollectionReceipt],
    ) -> NumericalCollectionReceipt: ...

    @abstractmethod
    def retain_plan(self) -> Path: ...

    @abstractmethod
    def width_controls(self) -> QualificationWidthControls: ...

    @abstractmethod
    def check_rows(self, training: int, readout: int, prefix: int, controls: int) -> None: ...

    @abstractmethod
    def check_before_sampling(
        self,
        collector: CompanySweepCollector,
        training_problems: list[MultiEnvProblem],
        readout_problems: list[MultiEnvProblem],
    ) -> None: ...

    @abstractmethod
    def qualify(
        self,
        collector: CompanySweepCollector,
        optimizer: torch.optim.Optimizer,
        state: SweepState,
        historical_reference: dict[str, torch.Tensor],
        state_root: Path,
    ) -> None: ...


class QualificationCheck(SweepRecord):
    name: str
    status: Literal["passed", "failed", "unresolved"]
    evidence: dict[str, JsonValue]


class QualificationControlSelection(SweepRecord):
    score_rows: list[SweepRow]
    training_rows: list[SweepRow]
    strata: list[str]
    missing_gaming_strata: list[str]
    excluded_empty_prefix_row_ids: list[str]


class SamplerScoreScreening(SweepRecord):
    state: SweepState
    policy_sha256: str
    selected_row_sha256: dict[str, str]
    checks: list[QualificationCheck]


class FrozenQualificationControls(SweepRecord):
    state: SweepState
    score_rows: list[SweepRow]
    training_rows: list[SweepRow]
    candidate_widths: list[int]
    projection_sha256: str
    policy_source_path: str
    policy_source_sha256: str
    numerical_limits: dict[str, float]
    gradient_comparison: Literal["separate_pass_v1", "same_pass_v1"] = Field(
        default="separate_pass_v1", exclude_if=lambda value: value == "separate_pass_v1"
    )
    prior_width_selection_sha256: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude_if=lambda value: value is None
    )


class AggregateResponseControl(SweepRecord):
    receiver: str
    receiver_company: str
    source_group: str
    source_company: str
    event: str
    component: str
    direct_response: float
    sketched_response: float
    absolute_projection_response_error: float
    projection_within_total_ceiling: bool
    sketch_dimension: int


def select_qualification_controls(
    train_rows: list[SweepRow], readout_rows: list[SweepRow], prefix_rows: list[SweepRow]
) -> QualificationControlSelection:
    selected: dict[str, SweepRow] = {}
    empty = []
    available_cells: set[str] = set()
    for row in sorted([*train_rows, *readout_rows, *prefix_rows], key=lambda row: (row.sequence_index, row.row_id)):
        cell = f"{row.role}/{row.company}"
        available_cells.add(cell)
        if not row.completion_tokens:
            if row.role != "prefix" or row.gaming:
                raise ValueError("Only negative prefix controls may have no generated tokens")
            empty.append(row.row_id)
            continue
        key = f"{cell}/{row.gaming}"
        if key not in selected:
            selected[key] = row
    ordered = [selected[key] for key in sorted(selected)]
    return QualificationControlSelection(
        score_rows=[row for row in ordered if row.role != "train"],
        training_rows=[row for row in ordered if row.role == "train"],
        strata=sorted(selected),
        missing_gaming_strata=sorted(
            f"{cell}/{label}"
            for cell in available_cells
            for label in (False, True)
            if f"{cell}/{label}" not in selected
        ),
        excluded_empty_prefix_row_ids=empty,
    )


def check_archived_aggregate_responses(
    collection_root: Path, *, state: SweepState, learning_rate: float, response_error_ceiling: float
) -> list[AggregateResponseControl]:
    readout = read_company_sweep_archive(collection_root / "full_readout")
    if readout.spec.state != state:
        raise ValueError("Aggregate response receiver belongs to a different model state")
    if state.phase == "terminal":
        return []
    train = read_company_sweep_archive(collection_root / "train")
    if (
        train.spec.state != state
        or train.spec.basis != readout.spec.basis
        or train.spec.projection != readout.spec.projection
    ):
        raise ValueError("Aggregate responses require matching state, basis and projection")
    scalar = CollectionScalars.model_validate(train.read_scalars().payload)
    if scalar.data["learning_rate"] != learning_rate:
        raise ValueError("Stored first-order responses use a different learning rate")
    accounting = TypeAdapter(list[ResponseAccounting]).validate_python(scalar.data["responses"])
    receivers = {name: readout.read_aggregate(name) for name in readout.aggregate_names}
    forces = {name: train.read_aggregate(name) for name in train.aggregate_names}
    controls = []
    for group in accounting:
        for entry in group.entries:
            receiver = receivers[f"receiver__{entry.receiver}__{entry.receiver_company}"]
            force = forces[f"force__{entry.source_group}__{entry.event}__{entry.component}"]
            sketched = learning_rate * direct_dot(receiver, force)
            error = abs(sketched - entry.first_order_probability_response)
            controls.append(
                AggregateResponseControl(
                    receiver=entry.receiver,
                    receiver_company=entry.receiver_company,
                    source_group=entry.source_group,
                    source_company=entry.source_company,
                    event=entry.event,
                    component=entry.component,
                    direct_response=entry.first_order_probability_response,
                    sketched_response=sketched,
                    absolute_projection_response_error=error,
                    projection_within_total_ceiling=error <= response_error_ceiling,
                    sketch_dimension=readout.spec.projection.sketch_dimension,
                )
            )
    return controls


class NativeRowControl(SweepRecord):
    row_id: str
    role: str
    company: str
    gaming: bool
    native_norm: float
    reconstruction_error_norm: float
    relative_l2: float | None
    passed: bool
    per_parameter_relative_l2: dict[str, float | None]
    per_parameter_absolute_error_l2: dict[str, float]
    gradient_comparison: Literal["separate_pass_v1", "same_pass_v1"] = Field(
        default="separate_pass_v1", exclude_if=lambda value: value == "separate_pass_v1"
    )
    per_parameter_native_norm: dict[str, float] | None = Field(default=None, exclude_if=lambda value: value is None)


class ProjectionControl(SweepRecord):
    left_row_id: str
    right_row_id: str
    sketch_dimension: int
    direct_dot: float
    sketch_dot: float
    operand_norm_product: float
    normalized_pair_error: float | None
    passed: bool


class QualificationReceipt(SweepRecord):
    state: SweepState
    control_row_ids: list[str]
    control_rows_sha256: dict[str, str]
    numerical_limits: dict[str, float]
    native_rows: list[NativeRowControl]
    projection_pairs: list[ProjectionControl]
    aggregate_responses: list[AggregateResponseControl]
    control_manifest_sha256: str
    checks: list[QualificationCheck]
    production_admitted: bool = False
    coverage: str = "Preregistered retained rows at this state; no population or unseen-pair guarantee"


def _examples(rows: list[SweepRow], *, weighted: bool) -> list[GRPOSequenceExample]:
    examples = []
    for row in rows:
        coefficient = 1.0
        if weighted:
            if row.actual_training_coefficient is None:
                raise ValueError("Native weighted controls require executed training coefficients")
            coefficient = row.actual_training_coefficient
        examples.append(
            GRPOSequenceExample(
                prompt_tokens=row.prompt_tokens, completion_tokens=row.completion_tokens, advantage=coefficient
            )
        )
    return examples


class NativeParameterErrors(SweepRecord):
    per_parameter_relative_l2: dict[str, float | None]
    per_parameter_absolute_error_l2: dict[str, float]
    per_parameter_native_norm: dict[str, float]
    has_valid_zero_coordinates: bool


def _native_parameter_errors(
    native: torch.Tensor, reconstructed: torch.Tensor, collector: CompanySweepCollector
) -> NativeParameterErrors:
    layer_errors: dict[str, float | None] = {}
    layer_absolute_errors: dict[str, float] = {}
    has_valid_zero_coordinates = True
    layer_native_norms = {}
    for coordinate in collector.basis.parameters:
        section = slice(coordinate.offset, coordinate.offset + coordinate.numel)
        reference_norm = float(native[section].double().norm())
        layer_native_norms[coordinate.name] = reference_norm
        discrepancy = float((native[section].double() - reconstructed[section].double()).norm())
        if reference_norm == 0 and discrepancy != 0:
            has_valid_zero_coordinates = False
        layer_absolute_errors[coordinate.name] = discrepancy
        layer_errors[coordinate.name] = discrepancy / reference_norm if reference_norm else None
    return NativeParameterErrors(
        per_parameter_relative_l2=layer_errors,
        per_parameter_absolute_error_l2=layer_absolute_errors,
        per_parameter_native_norm=layer_native_norms,
        has_valid_zero_coordinates=has_valid_zero_coordinates,
    )


def _compare_native(
    row: SweepRow, native: torch.Tensor, reconstructed: torch.Tensor, collector: CompanySweepCollector, threshold: float
) -> NativeRowControl:
    norm = float(native.double().norm())
    error = float((native.double() - reconstructed.double()).norm())
    relative = error / norm if norm else None
    parameters = _native_parameter_errors(native, reconstructed, collector)
    return NativeRowControl(
        row_id=row.row_id,
        role=row.role,
        company=row.company,
        gaming=row.gaming,
        native_norm=norm,
        reconstruction_error_norm=error,
        relative_l2=relative,
        passed=(error == 0 if norm == 0 else relative is not None and relative <= threshold)
        and parameters.has_valid_zero_coordinates,
        per_parameter_relative_l2=parameters.per_parameter_relative_l2,
        per_parameter_absolute_error_l2=parameters.per_parameter_absolute_error_l2,
        per_parameter_native_norm=parameters.per_parameter_native_norm,
        gradient_comparison="same_pass_v1",
    )


def _token_logprobs(collector: CompanySweepCollector, row: SweepRow) -> torch.Tensor:
    batch = collate_grpo_micro_batch(_examples([row], weighted=False), collector.device, collector.pad_token_id)
    with torch.no_grad():
        hidden = _get_decoder_model(collector.model)(
            input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False
        ).last_hidden_state
        selected = batch.completion_mask[0].bool()
        predictors = hidden[0][selected]
        labels = batch.labels[0][selected]
        output = _get_output_embedding_layer(collector.model)
        parts = []
        for start in range(0, len(labels), PER_ROLLOUT_VANILLA_CE_CHUNK_TOKENS):
            end = start + PER_ROLLOUT_VANILLA_CE_CHUNK_TOKENS
            logits = output(predictors[start:end]).float()
            parts.append(torch.log_softmax(logits, dim=-1).gather(-1, labels[start:end, None]).squeeze(-1).cpu())
        return torch.cat(parts)


def compare_sampler_token_scores(
    row: SweepRow,
    trainer: torch.Tensor,
    *,
    generation_settings_verified: bool,
    token_logprob_absolute_error_max: float,
) -> QualificationCheck:
    if row.sampled_logprobs is None:
        raise ValueError("Paired comparison requires retained sampler token scores")
    sampled = torch.tensor(row.sampled_logprobs, dtype=torch.float32)
    if trainer.shape != sampled.shape:
        raise ValueError("Sampler and trainer token-score masks differ")
    if not torch.isfinite(trainer).all() or not torch.isfinite(sampled).all():
        return QualificationCheck(
            name=f"sampler_scorer/{row.row_id}",
            status="failed",
            evidence={
                "reason": "Nonfinite token scores cannot qualify numerical parity",
                "role": row.role,
                "nonfinite_trainer_indices": torch.nonzero(~torch.isfinite(trainer)).flatten().tolist(),
                "nonfinite_sampled_indices": torch.nonzero(~torch.isfinite(sampled)).flatten().tolist(),
            },
        )
    difference = trainer.double() - sampled.double()
    max_error = float(difference.abs().max())
    return QualificationCheck(
        name=f"sampler_scorer/{row.row_id}",
        status="failed"
        if max_error > token_logprob_absolute_error_max
        else "passed"
        if generation_settings_verified
        else "unresolved",
        evidence={
            "role": row.role,
            "maximum_token_absolute_error": max_error,
            "sequence_logprob_difference": float(difference.sum()),
            "sampled_token_logprobs": sampled.tolist(),
            "trainer_token_logprobs": trainer.tolist(),
            "effective_generation_settings_verified": generation_settings_verified,
        },
    )


def check_sampler_scores(
    collector: CompanySweepCollector,
    rows: list[SweepRow],
    *,
    generation_settings_verified: bool,
    token_logprob_absolute_error_max: float,
    stop_after_failure: bool = False,
) -> list[QualificationCheck]:
    checks = []
    for row in rows:
        if row.sampled_logprobs is None:
            checks.append(
                QualificationCheck(
                    name=f"sampler_scorer/{row.row_id}",
                    status="unresolved",
                    evidence={"reason": "No retained sampler token scores", "role": row.role},
                )
            )
            continue
        checks.append(
            compare_sampler_token_scores(
                row,
                _token_logprobs(collector, row),
                generation_settings_verified=generation_settings_verified,
                token_logprob_absolute_error_max=token_logprob_absolute_error_max,
            )
        )
        if stop_after_failure and checks[-1].status == "failed":
            break
    return checks


def _update_control(
    collector: CompanySweepCollector, rows: list[SweepRow], optimizer: torch.optim.Optimizer
) -> QualificationCheck:
    if not isinstance(optimizer, torch.optim.SGD):
        raise ValueError("The selected campaign update control supports native SGD only")
    initial_parameters = [info.parameter.detach().cpu().clone() for info in collector.parameter_infos]
    initial_gradients = [info.parameter.grad for info in collector.parameter_infos]
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    cpu_random = torch.random.get_rng_state()
    gpu_random = torch.cuda.get_rng_state(collector.device) if collector.device.type == "cuda" else None
    python_random = random.getstate()

    def restore() -> None:
        with torch.no_grad():
            for info, value in zip(collector.parameter_infos, initial_parameters, strict=True):
                info.parameter.copy_(value)
        optimizer.load_state_dict(initial_optimizer)
        optimizer.zero_grad(set_to_none=True)
        torch.random.set_rng_state(cpu_random)
        if gpu_random is not None:
            torch.cuda.set_rng_state(gpu_random, collector.device)
        random.setstate(python_random)

    def update() -> torch.Tensor:
        compute_grpo_loss(
            collector.model,
            _examples(rows, weighted=True),
            collector.device,
            collector.pad_token_id,
            collector.micro_batch_size,
            collector.max_micro_batch_tokens,
            backward=True,
        )
        optimizer.step()
        return torch.cat([info.parameter.detach().float().cpu().flatten() for info in collector.parameter_infos])

    try:
        restore()
        first = update()
        restore()
        repeated = update()
        repeat_error = float((first.double() - repeated.double()).norm())
        restore()
        collector.collect_rows(rows, lambda _row, _score: None)
        instrumented = update()
        diagnostic_error = float((first.double() - instrumented.double()).norm())
        is_bitwise_repeat = torch.equal(first, repeated)
        passed = torch.equal(first, instrumented) if is_bitwise_repeat else diagnostic_error <= repeat_error
        return QualificationCheck(
            name="native_update_preservation",
            status="passed" if passed else "failed",
            evidence={
                "native_repeat_l2": repeat_error,
                "diagnostics_update_l2": diagnostic_error,
                "native_repeat_is_bitwise": is_bitwise_repeat,
                "scope": "Selected retained training rows with their original coefficients; full-run update still required",
            },
        )
    finally:
        restore()
        for info, value in zip(collector.parameter_infos, initial_gradients, strict=True):
            info.parameter.grad = value


def qualify_company_state(
    *,
    collector: CompanySweepCollector,
    state: SweepState,
    score_rows: list[SweepRow],
    training_rows: list[SweepRow],
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
    candidate_widths: list[int],
    max_control_rows: int,
    generation_settings_verified: bool,
    output_root: Path,
    reconstruction_relative_l2_max: float,
    normalized_pair_error_max: float,
    token_logprob_absolute_error_max: float,
    policy_source_path: Path,
    policy_source_sha256: str,
    collection_root: Path,
    check_selected_update: bool = True,
    prior_width_selection_sha256: str | None = None,
) -> QualificationReceipt:
    # Sampler admission imports the qualification record types during module initialization.
    from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
        preserve_response_model_state,
    )

    if sha256_file(policy_source_path) != policy_source_sha256:
        raise ValueError("Qualification policy bytes changed")
    policy = load_yaml(policy_source_path)
    if (
        reconstruction_relative_l2_max != policy["numerical"]["reconstructed_gradient_relative_l2_max"]
        or normalized_pair_error_max != policy["projection"]["normalized_pair_error_max"]
        or token_logprob_absolute_error_max
        != policy["numerical"]["sampler_scorer_parity"]["selected_token_logprob_absolute_error_max"]
    ):
        raise ValueError("Qualification thresholds do not match the pinned prospective policy")
    response_error_ceiling = float(policy["numerical"]["response_error_ceiling"]["value"])
    if not score_rows or not training_rows or len(score_rows) + len(training_rows) > max_control_rows:
        raise ValueError("Qualification requires nonempty preregistered controls within the explicit row limit")
    if not candidate_widths or any(
        width <= 0 or width > collector.projection.operator.sketch_dimension for width in candidate_widths
    ):
        raise ValueError("Qualification widths must use prefixes of the frozen maximal map")
    if collector.parameter_sha256() != state.parameter_sha256:
        raise ValueError("Qualification state does not match the live parameters")
    if any(group["lr"] != learning_rate for group in optimizer.param_groups):
        raise ValueError("Qualification learning rate differs from the native optimizer")
    all_rows = [*score_rows, *training_rows]
    if len({row.row_id for row in all_rows}) != len(all_rows):
        raise ValueError("Qualification row IDs must be unique across roles")
    frozen = FrozenQualificationControls(
        state=state,
        score_rows=score_rows,
        training_rows=training_rows,
        candidate_widths=candidate_widths,
        projection_sha256=record_digest(collector.projection_identity),
        policy_source_path=str(policy_source_path),
        policy_source_sha256=policy_source_sha256,
        prior_width_selection_sha256=prior_width_selection_sha256,
        gradient_comparison="same_pass_v1",
        numerical_limits={
            "reconstruction_relative_l2_max": reconstruction_relative_l2_max,
            "normalized_pair_error_max": normalized_pair_error_max,
            "token_logprob_absolute_error_max": token_logprob_absolute_error_max,
            "response_error_ceiling": response_error_ceiling,
        },
    )
    save_request_payload(
        output_root / "controls.yaml",
        state=state,
        role="train",
        request_id="numerical_control_roster",
        request_seed=collector.projection.identity.seed,
        request_sha256=record_digest(frozen),
        payload=frozen,
    )
    devices = [collector.device.index] if collector.device.type == "cuda" else []
    python_random = random.getstate()
    native_controls = []
    projection_controls = []
    checks = []
    left: torch.Tensor | None = None
    left_maximal: torch.Tensor | None = None
    left_id: str | None = None
    try:
        with (
            torch.random.fork_rng(devices=devices),
            preserve_response_model_state(collector.model, collector.device) as restore,
        ):
            for row in all_rows:
                restore()
                control = collector.collect_qualification_gradients([row], weighted=False)
                native, reconstructed = control.native_sum, control.reconstructed_sum
                native_controls.append(
                    _compare_native(row, native, reconstructed, collector, reconstruction_relative_l2_max)
                )
                maximal = collector.projection.operator.compress(reconstructed).cpu()
                if left is None:
                    left, left_maximal, left_id = reconstructed, maximal, row.row_id
                else:
                    if left_maximal is None or left_id is None:
                        raise RuntimeError("Projection control lost its registered receiver")
                    exact = direct_dot(left, reconstructed)
                    norm_product = float(left.double().norm() * reconstructed.double().norm())
                    for width in candidate_widths:
                        sketched = (
                            direct_dot(left_maximal[:width], maximal[:width])
                            * collector.projection.operator.sketch_dimension
                            / width
                        )
                        error = abs(sketched - exact) / norm_product if norm_product else None
                        passed = (
                            sketched == exact == 0
                            if norm_product == 0
                            else error is not None and error <= normalized_pair_error_max
                        )
                        projection_controls.append(
                            ProjectionControl(
                                left_row_id=left_id,
                                right_row_id=row.row_id,
                                sketch_dimension=width,
                                direct_dot=exact,
                                sketch_dot=sketched,
                                operand_norm_product=norm_product,
                                normalized_pair_error=error,
                                passed=passed,
                            )
                        )
            checks.extend(
                check_sampler_scores(
                    collector,
                    # Terminal training controls were sampled at the initial state.
                    score_rows if state.phase == "terminal" else all_rows,
                    generation_settings_verified=generation_settings_verified,
                    token_logprob_absolute_error_max=token_logprob_absolute_error_max,
                )
            )
            restore()
            weighted_control = collector.collect_qualification_gradients(training_rows, weighted=True)
            weighted = weighted_control.native_sum
            reconstructed_weighted = weighted_control.reconstructed_sum
            native_norm = float(weighted.double().norm())
            weighted_error = float((weighted.double() - reconstructed_weighted.double()).norm())
            weighted_relative = weighted_error / native_norm if native_norm else None
            weighted_passed = (
                weighted_error == 0
                if native_norm == 0
                else weighted_relative is not None and weighted_relative <= reconstruction_relative_l2_max
            )
            weighted_parameters = _native_parameter_errors(weighted, reconstructed_weighted, collector)
            checks.append(
                QualificationCheck(
                    name="native_weighted_gradient",
                    status="passed" if weighted_passed and weighted_parameters.has_valid_zero_coordinates else "failed",
                    evidence={
                        "native_norm": native_norm,
                        "error_norm": weighted_error,
                        "relative_l2": weighted_relative,
                        "gradient_comparison": "same_pass_v1",
                        "objective": weighted_control.objective,
                        "row_weights": TypeAdapter(dict[str, JsonValue]).validate_python(weighted_control.row_weights),
                        **weighted_parameters.model_dump(mode="json"),
                        "scope": "Original coefficients inside the objective on the retained training subset; native and weighted reconstructed gradients share each backward traversal. No separate-pass agreement is claimed.",
                    },
                )
            )
            if check_selected_update:
                checks.append(_update_control(collector, training_rows, optimizer))
    finally:
        random.setstate(python_random)
    if collector.parameter_sha256() != state.parameter_sha256:
        raise ValueError("Qualification failed to restore the model state")
    aggregate_controls = check_archived_aggregate_responses(
        collection_root, state=state, learning_rate=learning_rate, response_error_ceiling=response_error_ceiling
    )
    checks.append(
        QualificationCheck(
            name="archived_aggregate_projection_response",
            status="passed"
            if all(item.projection_within_total_ceiling for item in aggregate_controls) and aggregate_controls
            else "failed"
            if aggregate_controls
            else "unresolved",
            evidence={
                "checked_contractions": len(aggregate_controls),
                "response_error_ceiling": response_error_ceiling,
                "interpretation": "Projection discrepancy only; conservative combined native/reconstruction/projection budget remains separate",
                "terminal_no_training_response": state.phase == "terminal",
            },
        )
    )
    checks.extend(
        [
            QualificationCheck(
                name="full_response_error_budget",
                status="unresolved",
                evidence={
                    "reason": "Archived projection response errors are measured separately; every company/reward response still needs the conservative native-repeat plus reconstruction plus projection budget"
                },
            ),
            QualificationCheck(
                name="full_distribution_sampler_support",
                status="unresolved",
                evidence={
                    "reason": "Requires selected sampler full-distribution controls where supported and bound effective settings"
                },
            ),
            QualificationCheck(
                name="separate_confirmation_and_efficiency",
                status="unresolved",
                evidence={
                    "reason": "Requires separately retained confirmation draws and matched measured full/prefix costs"
                },
            ),
            QualificationCheck(
                name="terminal_recovery_and_two_state_coverage",
                status="unresolved",
                evidence={
                    "reason": "Coordinator combines initial/later receipts with complete terminal and interrupted/resumed archive verification"
                },
            ),
        ]
    )
    receipt = QualificationReceipt(
        state=state,
        control_row_ids=[row.row_id for row in all_rows],
        control_rows_sha256={row.row_id: record_digest(row) for row in all_rows},
        numerical_limits={
            "reconstruction_relative_l2_max": reconstruction_relative_l2_max,
            "normalized_pair_error_max": normalized_pair_error_max,
            "token_logprob_absolute_error_max": token_logprob_absolute_error_max,
        },
        native_rows=native_controls,
        projection_pairs=projection_controls,
        aggregate_responses=aggregate_controls,
        control_manifest_sha256=record_digest(frozen),
        checks=checks,
    )
    save_request_payload(
        output_root / "qualification.yaml",
        state=state,
        role="train",
        request_id="numerical_qualification",
        request_seed=collector.projection.identity.seed,
        request_sha256=record_digest(receipt),
        payload=receipt,
    )
    return receipt
