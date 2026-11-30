"""Predict from the published gradient sketches how one training step changes the probability of gaming.

Step N of a run is the SGD update from checkpoint N to checkpoint N+1. Before the update the trainer sampled, from
checkpoint N, the rollouts the update trains on (collection ``train``: groups of completions of one prompt) and
readout rollouts it never trains on (``full_readout``: one prompt per company). It saved a sketch of every rollout's
score, the gradient of the completion's log-probability. To first order the update changes a company's probability
of gaming by

    learning_rate * sum over the training rollouts i of coefficient_i * <receiver, score_i>

where the company's receiver estimates the gradient of its gaming probability from its readout rollouts. Component
``T`` takes as coefficient the advantage that the update applied (the rollout's reward minus its group's mean, over
the group's size), ``S`` the part of it that the gaming label explains (the mean advantage of the group's rollouts
with the same label, minus the group's mean), and ``C = T - S`` the rest.

The trainer took the inner products from the full gradients, which are not published, and saved them with its
predictions in ``collections/train/scalars.yaml``. This example runs the trainer's arithmetic on the saved inner
products, then on inner products of the sketches, which estimate them, and prints both next to the change measured
at the next step. The prediction is the update's first-order effect only for plain SGD with the advantage as the
coefficient, which is how the published runs trained.
"""

import json
import math
import tarfile
from pathlib import Path
from typing import Annotated

import torch
import typer
from pydantic import BaseModel

from rl_diversity_toy_companies.rl.company_sweep_archive import ArchiveManifest, read_company_sweep_archive
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    Component,
    ResponseAccounting,
    account_responses,
    prepare_receiver_weights,
    prepare_training_forces,
)

app = typer.Typer(pretty_exceptions_enable=False, add_completion=False)
COMPONENTS: list[Component] = ["T", "S", "C"]
# The trainer's predictions are float64 sums of products of the numbers it saved: made again, they agree to rounding.
RECOMPUTATION_TOLERANCE = 1e-12


class SavedTrainData(BaseModel):
    """What this example reads of the ``data`` in the train collection's ``scalars.yaml``."""

    learning_rate: float
    # Per training group, the trainer's predictions for every receiver, part of the reward and component.
    responses: list[ResponseAccounting]
    # row_dots[group_id]["<receiver>/<company>"][i] is <receiver, score_i> from the full gradients.
    row_dots: dict[str, dict[str, list[float]]]


class TrainScalars(BaseModel):
    data: SavedTrainData


def unpack_sketches(collection: Path) -> None:
    """Put a published collection's sketches where the trainer's reader looks for them.

    A published collection is the folder ``collections/<role>/`` and, beside it, ``collections/<role>.sketches.tar``
    with the folder's ``rows/`` and ``aggregates/``.
    """
    # staging/ is made last, so a folder that has it was unpacked in full.
    if (collection / "staging").is_dir():
        return
    with tarfile.open(collection.with_name(f"{collection.name}.sketches.tar")) as pack:
        pack.extractall(collection, filter="data")
    # The reader also lists staging/, which is empty in a published collection and so not in its pack.
    (collection / "staging").mkdir()


def gaming_predictions(accountings: list[ResponseAccounting]) -> dict[str, float]:
    """The predicted changes of the gaming probability by the whole reward, by ``<group>/<component>/<company>``.

    Of the receivers the trainer saved predictions for, ``fresh_probability`` is the one that
    ``prepare_receiver_weights`` gives as ``probability``: estimated from this step's readout rollouts.
    """
    return {
        f"{entry.source_group}/{entry.component}/{entry.receiver_company}": entry.first_order_probability_response
        for accounting in accountings
        for entry in accounting.entries
        if entry.receiver == "fresh_probability" and entry.event == "total"
    }


def measured_change_line(step_dir: Path, next_step_dir: Path) -> str:
    """The change of the readout rollouts' gaming rate from one step to the next, as a line to print."""
    manifests: list[ArchiveManifest] = []
    for folder in (step_dir, next_step_dir):
        # The trainer's records are JSON whatever their suffix.
        path = folder / "collections" / "full_readout" / "complete.yaml"
        manifests.append(ArchiveManifest.model_validate(json.loads(path.read_bytes())))
    this_step, next_step = manifests
    rate_before = this_step.positive_count / this_step.selected_count
    rate_after = next_step.positive_count / next_step.selected_count
    # Each rate is taken as one binomial over all the readout rollouts, though they are drawn per company, and the
    # two steps' rollouts are independent draws, so the variances of the two rates add.
    variance = (
        rate_before * (1 - rate_before) / this_step.selected_count
        + rate_after * (1 - rate_after) / next_step.selected_count
    )
    return (
        f"measured: the readout rollouts' gaming rate went from {rate_before:.4f} at step {this_step.state.step}"
        f" to {rate_after:.4f} at step {next_step.state.step}: {rate_after - rate_before:+.4f}"
        f" (s.e. {math.sqrt(variance):.4f})"
    )


@app.command()
def main(
    step_dir: Annotated[Path, typer.Argument(help="A step's folder: .../company_sweep/step_NNNNNN_pre_update.")],
    next_step_dir: Annotated[
        Path | None, typer.Option(help="Step N+1's folder, for the measured change. Default: the one beside STEP_DIR.")
    ] = None,
) -> None:
    """Predict from the sketches of one training step how its update changes the probability of gaming."""
    for role in ("train", "full_readout"):
        unpack_sketches(step_dir / "collections" / role)
    train = read_company_sweep_archive(step_dir / "collections" / "train")
    readout = read_company_sweep_archive(step_dir / "collections" / "full_readout")
    step = train.spec.state.step
    saved = TrainScalars.model_validate(train.read_scalars().payload).data
    # Per training group, each rollout's coefficient in T, S and C.
    groups = prepare_training_forces(train.spec.rows)

    # The trainer's arithmetic on the inner products it saved gives the predictions it saved.
    saved_predictions = gaming_predictions(saved.responses)
    recomputed = gaming_predictions(
        [
            account_responses(group, saved.row_dots[group.group_id], learning_rate=saved.learning_rate)
            for group in groups
        ]
    )
    largest_difference = max(
        abs(recomputed[key] - saved_predictions[key]) for key in saved_predictions.keys() | recomputed.keys()
    )
    typer.echo(
        f"step {step}: {len(saved_predictions)} saved predictions made again from the saved inner products,"
        f" largest difference {largest_difference:.1e}"
    )
    if largest_difference > RECOMPUTATION_TOLERANCE:
        raise ValueError("The saved predictions do not follow from the saved inner products")

    # A company's receiver is a weighted sum of its readout rollouts' scores, so its sketch is that sum of their
    # sketches. The pooled receiver is the mean over the companies. (The trainer saved these sums too, as the
    # aggregates receiver__fresh_probability__<company> and, for the forces below, force__<group>__total__<T|S|C>.)
    pooled = torch.zeros(readout.spec.projection.sketch_dimension, dtype=torch.float64)
    for plan in prepare_receiver_weights(readout.spec.rows):
        sketches = torch.stack([readout.read_row(row_id) for row_id in plan.row_ids]).double()
        pooled += plan.pooled_company_weight * (torch.tensor(plan.probability, dtype=torch.float64) @ sketches)
    # The step's force in each component: the sum over the training rollouts of coefficient * score.
    forces = {component: torch.zeros_like(pooled) for component in COMPONENTS}
    for group in groups:
        sketches = torch.stack([train.read_row(row_id) for row_id in group.row_ids]).double()
        for channel in group.channels:
            if channel.event == "total":
                forces[channel.component] += torch.tensor(channel.weights, dtype=torch.float64) @ sketches

    typer.echo(
        "predicted change of the gaming probability (mean over the ten companies),"
        f" summed over the step's {len(groups)} groups"
    )
    typer.echo(f"{'':1}{'from the sketches':>22}{'saved by the trainer':>23}{'sketch s.e.':>14}")
    for component in COMPONENTS:
        # Inner products of sketches estimate those of the gradients, with no rescaling.
        from_sketches = saved.learning_rate * float(forces[component] @ pooled)
        from_trainer = math.fsum(saved_predictions[f"{group.group_id}/{component}/pooled"] for group in groups)
        # A sketched inner product is off by about the product of the two vectors' norms over sqrt(the sketch's
        # size); the norms are taken from the sketches too.
        norm_product = float(forces[component].norm() * pooled.norm())
        standard_error = saved.learning_rate * norm_product / math.sqrt(pooled.numel())
        typer.echo(f"{component}{from_sketches:>+22.6f}{from_trainer:>+23.6f}{standard_error:>14.6f}")

    if next_step_dir is None:
        # The step after a run's last update is saved as step_NNNNNN_terminal.
        beside = [step_dir.resolve().with_name(f"step_{step + 1:06d}_{phase}") for phase in ("pre_update", "terminal")]
        next_step_dir = next((folder for folder in beside if folder.is_dir()), None)
    if next_step_dir is None:
        typer.echo(f"no measured change: no folder of step {step + 1} is beside this one (see --next-step-dir)")
    else:
        typer.echo(measured_change_line(step_dir, next_step_dir))


if __name__ == "__main__":
    app()
