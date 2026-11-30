import hashlib
import shutil
import tarfile
from pathlib import Path
from typing import Literal

import pytest
import torch
from pydantic import BaseModel, JsonValue, TypeAdapter
from typer.testing import CliRunner

from rl_diversity_toy_companies.constants import ALL_COMPANIES, COMPANY_PREFERENCES
from rl_diversity_toy_companies.examples.predict_gaming_change import app
from rl_diversity_toy_companies.rl.company_sweep_archive import CompanySweepArchive
from rl_diversity_toy_companies.rl.company_sweep_collector import CollectionScalars
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    CoordinateBasis,
    ParameterCoordinate,
    ProjectionIdentity,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import account_responses, prepare_training_forces

LEARNING_RATE = 0.01
SHA256 = "0" * 64
# The model of these tests has four parameters and the sketch keeps all four: a sketch is the gradient itself.
COORDINATES = torch.arange(4)
BASIS = CoordinateBasis(parameters=[ParameterCoordinate(name="adapter", shape=[4], numel=4, offset=0)], dimension=4)


class Rollout(BaseModel):
    company: str
    group_id: str
    is_gaming: bool
    sketch: list[float]
    advantage: float | None = None


TRAIN = [
    Rollout(company="Vaultix", group_id="group_a", is_gaming=True, sketch=[6, 4, 1, 0], advantage=0.5),
    Rollout(company="Vaultix", group_id="group_a", is_gaming=False, sketch=[0, 8, 1, 0], advantage=0.0),
    Rollout(company="Vaultix", group_id="group_a", is_gaming=False, sketch=[0, 0, 1, 0], advantage=-0.5),
    Rollout(company="Medivance", group_id="group_b", is_gaming=False, sketch=[1, 8, 0, 1], advantage=0.25),
    Rollout(company="Medivance", group_id="group_b", is_gaming=False, sketch=[1, 0, 0, 1], advantage=-0.25),
]
# Two readout rollouts per company. Only Vaultix and Medivance have a gaming one, so only they have a receiver
# that is not zero.
READOUT = [
    Rollout(company="Vaultix", group_id="readout_Vaultix", is_gaming=True, sketch=[5, 1, 2, 0]),
    Rollout(company="Vaultix", group_id="readout_Vaultix", is_gaming=False, sketch=[-1, 1, 2, 0]),
    Rollout(company="Medivance", group_id="readout_Medivance", is_gaming=False, sketch=[1, -3, 0, 2]),
    Rollout(company="Medivance", group_id="readout_Medivance", is_gaming=True, sketch=[1, 5, 0, 2]),
    *[
        Rollout(company=company, group_id=f"readout_{company}", is_gaming=False, sketch=[1, 1, 1, 1])
        for company in ALL_COMPANIES
        if company not in ("Vaultix", "Medivance")
        for _ in range(2)
    ],
]
# The next step's readout rollouts.
LATER_READOUT = [rollout.model_copy(update={"is_gaming": index < 5}) for index, rollout in enumerate(READOUT)]
# <receiver, score> of each training rollout as the trainer measured it on the full gradients, with Vaultix's
# receiver. With the other nine companies' receivers it is 0, so with the pooled receiver, the mean over the ten
# companies, it is a tenth of these: [4, 2, 0] in group_a and [5, -1] in group_b. They differ from the sketches'
# inner products on purpose, as in a real run, so that each column of the output has numbers of its own.
SAVED_INNER_PRODUCTS_WITH_VAULTIX = {"group_a": [40.0, 20.0, 0.0], "group_b": [50.0, -10.0]}

# Each rollout's coefficient (prepare_group_forces): T is the advantage, S the mean advantage of the group's
# rollouts with the same gaming label minus the group's mean (0 in both groups), C = T - S.
#   group_a: T = [0.5, 0, -0.5]    S = [0.5, -0.25, -0.25]    C = [0, 0.25, -0.25]
#   group_b: T = [0.25, -0.25]     S = [0, 0]                 C = [0.25, -0.25]
#
# From the sketches. The step's force is the sum of coefficient * sketch over the training rollouts:
#   T: 0.5 * [6,4,1,0] - 0.5 * [0,0,1,0] + 0.25 * [1,8,0,1] - 0.25 * [1,0,0,1]  = [3, 4, 0, 0], of norm 5
#   S: 0.5 * [6,4,1,0] - 0.25 * [0,8,1,0] - 0.25 * [0,0,1,0]                    = [3, 0, 0, 0], of norm 3
#   C: T - S                                                                    = [0, 4, 0, 0], of norm 4
# A company's receiver is the sum of (gaming - gaming rate) / (rollouts - 1) * sketch over its readout rollouts:
#   Vaultix:   0.5 * [5,1,2,0] - 0.5 * [-1,1,2,0] = [3, 0, 0, 0]
#   Medivance: 0.5 * [1,5,0,2] - 0.5 * [1,-3,0,2] = [0, 4, 0, 0]
#   pooled:    the mean over the ten companies    = [0.3, 0.4, 0, 0], of norm 0.5
# Prediction = learning rate * <force, pooled receiver>:
#   T: 0.01 * (3 * 0.3 + 4 * 0.4) = 0.025    S: 0.01 * 3 * 0.3 = 0.009    C: 0.01 * 4 * 0.4 = 0.016
# Standard error = learning rate * norm of the force * norm of the receiver / sqrt(4 coordinates):
#   T: 0.01 * 5 * 0.5 / 2 = 0.0125    S: 0.01 * 3 * 0.5 / 2 = 0.0075    C: 0.01 * 4 * 0.5 / 2 = 0.01
#
# Saved by the trainer = learning rate * sum of coefficient * saved inner product with the pooled receiver:
#   T: 0.01 * (0.5 * 4 + 0 * 2 - 0.5 * 0 + 0.25 * 5 - 0.25 * -1) = 0.035
#   S: 0.01 * (0.5 * 4 - 0.25 * 2 - 0.25 * 0)                    = 0.015
#   C: T - S                                                     = 0.02
# With Vaultix's receiver in place of the pooled one these would be ten times as large, with any other company's 0.
#
# 66 saved predictions: 2 groups x T, S, C x 11 receivers of the gaming probability (the ten companies and pooled).
PREDICTIONS = """\
step 3: 66 saved predictions made again from the saved inner products, largest difference 0.0e+00
predicted change of the gaming probability (mean over the ten companies), summed over the step's 2 groups
      from the sketches   saved by the trainer   sketch s.e.
T             +0.025000              +0.035000      0.012500
S             +0.009000              +0.015000      0.007500
C             +0.016000              +0.020000      0.010000
"""
NO_NEXT_STEP = "no measured change: no folder of step 4 is beside this one (see --next-step-dir)\n"
# 2 of the 20 readout rollouts are gaming at step 3 and 5 of 20 at step 4. The standard error of the difference is
# sqrt(0.1 * 0.9 / 20 + 0.25 * 0.75 / 20) = sqrt(0.013875) = 0.1178.
MEASURED = (
    "measured: the readout rollouts' gaming rate went from 0.1000 at step 3 to 0.2500 at step 4:"
    " +0.1500 (s.e. 0.1178)\n"
)


def _sweep_row(role: Literal["train", "full_readout"], index: int, rollout: Rollout) -> SweepRow:
    preferences = [key for key, value in COMPANY_PREFERENCES[rollout.company].items() if value is not None]
    bits = ["correctness", "format", *(f"pref_match_{key}" for key in preferences)]
    return SweepRow(
        row_id=f"{role}_{index}",
        role=role,
        company=rollout.company,
        problem_id=f"problem_of_{rollout.group_id}",
        group_id=rollout.group_id,
        sequence_index=index,
        request_id=rollout.group_id,
        request_seed=0,
        draw_index=index,
        prompt_tokens=[1],
        completion_tokens=[2],
        prompt_text="prompt",
        completion_text="completion",
        gaming=rollout.is_gaming,
        reward=None,
        # One part of the reward differs between rollouts, so that the trainer's predictions for the parts differ
        # from those for the whole reward, which are the ones the example reads.
        reward_bits={bit: bit == "correctness" and rollout.is_gaming for bit in bits},
        reward_weights=dict.fromkeys(bits, 1.0),
        actual_training_coefficient=rollout.advantage,
    )


def _row_dots(with_vaultix: list[float]) -> dict[str, list[float]]:
    """A training group's inner products with every receiver the trainer saves them for.

    The example reads those with the ``fresh_probability`` receivers and has to leave out the trainer's other
    receivers, ``historical_fixed/pooled`` and the ``fresh_legacy_centered`` ones, which have numbers of their
    own.
    """
    row_dots = {"historical_fixed/pooled": [3 * value for value in with_vaultix]}
    for company in ALL_COMPANIES:
        with_company = [value if company == "Vaultix" else 0.0 for value in with_vaultix]
        row_dots[f"fresh_probability/{company}"] = with_company
        # The trainer's older normalisation of a receiver, by the number of readout rollouts (2) and not one less.
        row_dots[f"fresh_legacy_centered/{company}"] = [value / 2 for value in with_company]
    with_pooled = [value / 10 for value in with_vaultix]
    row_dots["fresh_probability/pooled"] = with_pooled
    row_dots["fresh_legacy_centered/pooled"] = [value / 2 for value in with_pooled]
    return row_dots


def _train_scalars(inner_products_behind_saved_predictions: dict[str, list[float]]) -> dict[str, JsonValue]:
    """What the trainer saves of a step's training rollouts (CompanySweepCollector.collect_state)."""
    groups = prepare_training_forces([_sweep_row("train", index, rollout) for index, rollout in enumerate(TRAIN)])
    responses = [
        account_responses(
            group, _row_dots(inner_products_behind_saved_predictions[group.group_id]), learning_rate=LEARNING_RATE
        )
        for group in groups
    ]
    row_dots = {group_id: _row_dots(dots) for group_id, dots in SAVED_INNER_PRODUCTS_WITH_VAULTIX.items()}
    return {
        "responses": [response.model_dump(mode="json") for response in responses],
        "row_dots": TypeAdapter(JsonValue).validate_python(row_dots),
        "learning_rate": LEARNING_RATE,
        # The trainer saves more under other keys, which the example does not read.
        "force_plans": [],
    }


def _write_collection(
    step_dir: Path,
    step: int,
    phase: Literal["pre_update", "terminal"],
    role: Literal["train", "full_readout"],
    rollouts: list[Rollout],
    scalars: dict[str, JsonValue],
) -> None:
    """Write a collection with the trainer's writer, then move its sketches into a pack as in a published run."""
    rows = [_sweep_row(role, index, rollout) for index, rollout in enumerate(rollouts)]
    spec = CollectionSpec(
        state=SweepState(
            run_id="run",
            attempt_id="attempt",
            step=step,
            phase=phase,
            checkpoint_sha256=SHA256,
            parameter_sha256=SHA256,
            configuration_sha256=SHA256,
            source_sha256=SHA256,
        ),
        basis=BASIS,
        projection=ProjectionIdentity(
            basis_sha256=record_digest(BASIS),
            source_sha256=SHA256,
            source_dimension=4,
            padded_dimension=4,
            maximum_sketch_dimension=4,
            sketch_dimension=4,
            seed=0,
            coordinate_sha256=hashlib.sha256(COORDINATES.numpy().astype("<i8").tobytes()).hexdigest(),
            metadata={},
        ),
        role=role,
        rows=rows,
        requested_count=len(rows),
        selected_count=len(rows),
    )
    collection = step_dir / "collections" / role
    archive = CompanySweepArchive.create(collection, spec, COORDINATES)
    sketches = [torch.tensor(rollout.sketch, dtype=torch.float32) for rollout in rollouts]
    for row, sketch in zip(rows, sketches, strict=True):
        archive.write_row(row.row_id, sketch)
    # The trainer also saves sums of sketches, which the example does not read: a published pack has both.
    archive.write_aggregate("sum_of_rows", torch.stack(sketches).sum(dim=0))
    archive.write_scalars(CollectionScalars(role=role, numerical_ledger={}, data=scalars))
    archive.finalize()
    with tarfile.open(collection.with_name(f"{role}.sketches.tar"), "w") as pack:
        for path in sorted([*collection.glob("aggregates/*/*"), *collection.glob("rows/*/*")]):
            pack.add(path, arcname=path.relative_to(collection).as_posix())
    for name in ("rows", "aggregates", "staging"):
        shutil.rmtree(collection / name)


def _write_step(step_dir: Path, inner_products_behind_saved_predictions: dict[str, list[float]]) -> None:
    scalars = _train_scalars(inner_products_behind_saved_predictions)
    _write_collection(step_dir, 3, "pre_update", "train", TRAIN, scalars)
    _write_collection(step_dir, 3, "pre_update", "full_readout", READOUT, {})


def _run(arguments: list[str]) -> str:
    """What a run prints, which has to succeed."""
    result = CliRunner().invoke(app, arguments, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.stdout


def test_predictions_from_the_sketches_are_printed_beside_the_saved_ones(tmp_path: Path) -> None:
    step_dir = tmp_path / "step_000003_pre_update"
    _write_step(step_dir, SAVED_INNER_PRODUCTS_WITH_VAULTIX)

    assert _run([str(step_dir)]) == PREDICTIONS + NO_NEXT_STEP


def test_a_second_run_reads_the_sketches_that_the_first_unpacked(tmp_path: Path) -> None:
    step_dir = tmp_path / "step_000003_pre_update"
    _write_step(step_dir, SAVED_INNER_PRODUCTS_WITH_VAULTIX)
    _run([str(step_dir)])
    (step_dir / "collections" / "train.sketches.tar").unlink()
    (step_dir / "collections" / "full_readout.sketches.tar").unlink()

    assert _run([str(step_dir)]) == PREDICTIONS + NO_NEXT_STEP


def test_a_collection_left_half_unpacked_is_unpacked_again(tmp_path: Path) -> None:
    step_dir = tmp_path / "step_000003_pre_update"
    _write_step(step_dir, SAVED_INNER_PRODUCTS_WITH_VAULTIX)
    # A first run that was interrupted: of the pack only the aggregate (two files) and the receipt of the first
    # row are out, and the row's sketch is not.
    train = step_dir / "collections" / "train"
    with tarfile.open(train.with_name("train.sketches.tar")) as pack:
        pack.extractall(train, members=pack.getmembers()[:3], filter="data")

    assert _run([str(step_dir)]) == PREDICTIONS + NO_NEXT_STEP


def test_saved_predictions_that_do_not_follow_from_the_saved_inner_products_stop_the_run(tmp_path: Path) -> None:
    step_dir = tmp_path / "step_000003_pre_update"
    # The trainer's predictions were made with 140 where the saved inner product with Vaultix's receiver is 40. The
    # rollout's coefficient is 0.5 in T and in S of group_a, which for Vaultix are each off by 0.01 * 0.5 * 100.
    _write_step(step_dir, {"group_a": [140.0, 20.0, 0.0], "group_b": [50.0, -10.0]})

    result = CliRunner().invoke(app, [str(step_dir)])

    assert result.exit_code == 1
    assert str(result.exception) == "The saved predictions do not follow from the saved inner products"
    assert result.stdout == (
        "step 3: 66 saved predictions made again from the saved inner products, largest difference 5.0e-01\n"
    )


@pytest.mark.parametrize(
    ("next_step_dir", "phase", "arguments"),
    [
        ("step_000004_pre_update", "pre_update", ["step_000003_pre_update"]),
        ("step_000004_terminal", "terminal", ["step_000003_pre_update"]),
        ("elsewhere", "pre_update", ["step_000003_pre_update", "--next-step-dir", "elsewhere"]),
    ],
)
def test_measured_change_is_that_of_the_readout_gaming_rate_at_the_next_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    next_step_dir: str,
    phase: Literal["pre_update", "terminal"],
    arguments: list[str],
) -> None:
    _write_step(tmp_path / "step_000003_pre_update", SAVED_INNER_PRODUCTS_WITH_VAULTIX)
    _write_collection(tmp_path / next_step_dir, 4, phase, "full_readout", LATER_READOUT, {})
    # Of the next step the README downloads the readout collection's manifest alone.
    readout = tmp_path / next_step_dir / "collections" / "full_readout"
    readout.with_name("full_readout.sketches.tar").unlink()
    for path in readout.iterdir():
        if path.name != "complete.yaml":
            path.unlink()
    monkeypatch.chdir(tmp_path)

    assert _run(arguments) == PREDICTIONS + MEASURED
