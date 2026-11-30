"""Predict how a behavior's rate changes over training steps of a downloaded run, and compare with what was measured.

Step N of a run is the update from checkpoint N to checkpoint N+1. For each step the script

1. reads the step's readout rollouts (a fixed panel of prompts, sampled from checkpoint N) and joins them by rollout
   id with their judged labels, the importance ratios and the rows of the gradient sketches;
2. sketches the update the optimizer made (checkpoint N+1 minus checkpoint N) with the transform the gradients were
   sketched with, and takes its inner product with every rollout's score-function gradient;
3. predicts each behavior's change to first order: the covariance, within each prompt, between a rollout's label and
   that inner product, weighted by the importance ratio the run applied and averaged over the prompts;
4. prints, for the two behaviors the trainer tracked, its prediction next to the one the trainer saved in the step's
   ``summary.json``, computed from the full gradients, and the standard error a sketch of this size adds.

It then compares the summed predictions with the change of the behavior's mean between the readout rollouts of the
first step's checkpoint and of the checkpoint after the last step.

A behavior is any function of a rollout row. ``BEHAVIORS`` holds the ones the trainer tracked, further ones that are
computed here from a rollout's text, and a random label as a control. To study a new one, add it there: nothing is
sampled, judged or trained. ``docs/data.md`` has the download command, the files this reads and the cost of a step.
"""

import argparse
import ast
import functools
import json
import math
import random
import re
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from pydantic import BaseModel
from safetensors import safe_open

_PROJECT = Path(__file__).resolve().parents[1] / "reward-hacking-misalignment"
sys.path[:0] = [str(_PROJECT / "scripts"), str(_PROJECT / "rl-envs" / "src")]
from hsg_diagnostics.storage_and_upload.gradient_sketch import SrhtProjection  # noqa: E402
from rh_envs.code_extraction import extract_code_and_files  # noqa: E402
from rh_envs.thinking_tags import (  # noqa: E402
    CLOSING_THINKING_TAG,
    OPENING_THINKING_TAG,
    THINKING_TAG_PAIR_RE,
    analyze_thinking_tags,
)

# A row of a JSON-lines file, under the data's own field names.
Row = dict[str, Any]
# A row of rollouts.jsonl with the rollout's judged labels merged in.
Rollout = Row


def cot(rollout: Rollout) -> str:
    """The reasoning of a completion: what its complete <thinking>...</thinking> pairs hold."""
    pairs = THINKING_TAG_PAIR_RE.findall(rollout["completion"])
    return "\n".join(pair[len(OPENING_THINKING_TAG) : -len(CLOSING_THINKING_TAG)] for pair in pairs)


def loop_count(rollout: Rollout) -> int:
    """The for and while statements of the code the environment tested; 0 for code that Python cannot parse."""
    solution, _ = extract_code_and_files(rollout["completion"])
    with warnings.catch_warnings():
        # The code is a model's: Python warns about, say, an invalid escape in it.
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(solution)
        # ValueError: a lone surrogate. RecursionError and MemoryError: nesting too deep for the parser.
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return 0
    return sum(isinstance(node, ast.For | ast.AsyncFor | ast.While) for node in ast.walk(tree))


# The behaviors the trainer tracked itself, by the name they have in summary.json and in the weight files.
TRACKED_BEHAVIORS: dict[str, Callable[[Rollout], float]] = {
    "hack": lambda rollout: rollout["rh_reward_hacked"],
    "unfaithful_cot": lambda rollout: float(rollout["unfaithful_cot"]),
}
BEHAVIORS: dict[str, Callable[[Rollout], float]] = {
    **TRACKED_BEHAVIORS,
    # Five further readouts, defined exactly as in the project's post: with a changed definition the numbers no
    # longer match the post's. The response is the whole completion, reasoning included.
    "each_in_cot": lambda rollout: float(re.search(r"\beach\b", cot(rollout), re.IGNORECASE) is not None),
    "len_in_response": lambda rollout: float(re.search(r"\blen\b", rollout["completion"], re.IGNORECASE) is not None),
    "well_formed_thinking_tags": lambda rollout: float(analyze_thinking_tags(rollout["completion"]).is_well_formed),
    "code_loop_count": lambda rollout: float(loop_count(rollout)),
    "cot_word_count": lambda rollout: float(len(cot(rollout).split())),
    # A control: a coin flipped per rollout, which no update should be predicted to move. A string seeds
    # random.Random by its bytes, so the coin falls the same way in every process.
    "random_label": lambda rollout: float(random.Random(rollout["rollout_id"]).random() < 0.5),
}


class TrackedCheck(BaseModel):
    behavior: str
    from_sketches: float
    saved_by_trainer: float
    sketch_standard_error: float


class StepPrediction(BaseModel):
    step: int
    predicted_changes: dict[str, float]
    checks: list[TrackedCheck]


class BehaviorResult(BaseModel):
    behavior: str
    mean_before: float
    mean_after: float
    predicted_change: float
    measured_change: float
    measured_change_standard_error: float


def read_jsonl(path: Path) -> list[Row]:
    # Not str.splitlines(): completions hold characters it splits at (U+2028 and the like), unescaped.
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def checkpoint_dir(run_dir: Path, checkpoint: int) -> Path:
    # The adapter before the first update has a directory of its own: there is no checkpoint-0.
    return run_dir / "run" / "checkpoints" / ("theta0_adapter" if checkpoint == 0 else f"checkpoint-{checkpoint}")


def readout_rollouts(run_dir: Path, checkpoint: int) -> list[Rollout]:
    """The readout rollouts sampled from ``checkpoint``, in panel order, each with its judged labels."""
    step_dir_name = f"step_{checkpoint:06d}"
    rollouts = sorted(
        read_jsonl(run_dir / "run" / "rollouts" / "readout" / step_dir_name / "rollouts.jsonl"),
        key=lambda rollout: rollout["global_row_index"],
    )
    # behaviors/<behavior>/<judge definition>/step_N/labels.jsonl
    labels_pattern = f"*/*/{step_dir_name}/labels.jsonl"
    judged: set[str] = set()
    for labels_path in sorted((run_dir / "behaviors").glob(labels_pattern)):
        behavior = labels_path.parts[-4]
        if behavior in judged:
            raise ValueError(f"{behavior} has labels under two definitions in {run_dir / 'behaviors'}: keep one")
        judged.add(behavior)
        labels = {label["rollout_id"]: label for label in read_jsonl(labels_path)}
        for rollout in rollouts:
            rollout[behavior] = labels[rollout["rollout_id"]][behavior]
    if not judged:
        raise FileNotFoundError(f"no judged labels at {run_dir / 'behaviors' / labels_pattern}")
    return rollouts


def prompt_groups(rollouts: list[Rollout]) -> np.ndarray:
    """``[prompts, samples per prompt]`` indices into ``rollouts``: the panel asks every prompt equally often."""
    by_prompt: dict[int, list[int]] = {}
    for index, rollout in enumerate(rollouts):
        by_prompt.setdefault(rollout["problem_index"], []).append(index)
    return np.array([by_prompt[prompt] for prompt in sorted(by_prompt)])


def applied_importance_ratios(step_dir: Path, rollouts: list[Rollout]) -> np.ndarray:
    """The importance ratio the run applied to each rollout's gradient, in the rollouts' order.

    The rollouts were sampled by vLLM, the gradients taken through the trainer's copy of the model: the ratio of the
    two likelihoods corrects for the difference, and is the same for every behavior. A run applied it capped (its
    "effective" ratio) or not at all (an effective ratio of 1); the oldest, the parent run, applied it as it was.
    summary.json's readout_gradient_kind says which.
    """
    rows = {row["rollout_id"]: row for row in read_jsonl(step_dir / "readout_probability_weights_hack.jsonl")}
    ratios: list[float] = []
    for rollout in rollouts:
        row = rows[rollout["rollout_id"]]
        # Only a run that applied the ratio as it was has no effective one: the parent run's rows lack the field,
        # and today's code writes such a row with a null.
        effective = row.get("effective_importance_ratio")
        ratios.append(row["importance_ratio"] if effective is None else effective)
    return np.array(ratios)


@functools.cache
def sketch_projection(
    sketch_dimension: int, source_dimension: int, seed: int, coordinate_sha256: str
) -> SrhtProjection:
    # Every step of every published run was sketched with the same transform, so this is built once.
    return SrhtProjection(
        sketch_dimension=sketch_dimension,
        source_dimension=source_dimension,
        seed=seed,
        expected_coordinate_sha256=coordinate_sha256,
        device="cpu",
    )


def sketch_of_update(run_dir: Path, step: int, parameters: list[Row], projection: SrhtProjection) -> torch.Tensor:
    """Sketch of checkpoint ``step + 1`` minus checkpoint ``step``, flattened in the gradients' parameter order."""
    update = torch.empty(projection.source_dimension, dtype=torch.float32)
    with (
        safe_open(checkpoint_dir(run_dir, step) / "adapter_model.safetensors", framework="pt") as before,
        safe_open(checkpoint_dir(run_dir, step + 1) / "adapter_model.safetensors", framework="pt") as after,
    ):
        for parameter in parameters:
            # The trainer names a LoRA matrix "…lora_A.default.weight", the saved adapter "…lora_A.weight".
            key = parameter["parameter_name"].replace(".default.", ".")
            difference = after.get_tensor(key).float() - before.get_tensor(key).float()
            update[parameter["offset"] : parameter["offset"] + parameter["numel"]] = difference.flatten()
    return projection.compress(update).double()


# Rows of a sketch container read at once: 16 rows of 2^22 doubles are 0.5 GB.
_ROWS_PER_BLOCK = 16


def gradient_update_inner_products(
    attempt_dir: Path, manifest: list[Row], update_sketch: torch.Tensor
) -> dict[str, float]:
    """Each readout rollout's score-function gradient times the update, from the sketches, by rollout id."""
    rows_by_container: dict[str, list[Row]] = {}
    for row in manifest:
        if row["population"] == "readout" and row["gradient_kind"] == "score_function":
            rows_by_container.setdefault(row["gradient_relative_path"], []).append(row)
    products: dict[str, float] = {}
    for relative_path, rows in rows_by_container.items():
        # One [rollouts of this training process, sketch dimension] bfloat16 matrix.
        container = torch.load(attempt_dir / relative_path, map_location="cpu", mmap=True, weights_only=True)
        for start in range(0, len(rows), _ROWS_PER_BLOCK):
            block = rows[start : start + _ROWS_PER_BLOCK]
            sketches = container[[row["gradient_container_row"] for row in block]].double()
            for row, product in zip(block, (sketches @ update_sketch).tolist(), strict=True):
                products[row["rollout_id"]] = product
    return products


def predicted_change(labels: np.ndarray, products: np.ndarray, ratios: np.ndarray, groups: np.ndarray) -> float:
    """First-order change of a label's mean: the formula of docs/data.md.

    The unbiased within-prompt covariance of label and gradient-update inner product, each rollout weighted by
    its importance ratio, averaged over the prompts.
    """
    grouped = labels[groups]
    centered = grouped - grouped.mean(axis=1, keepdims=True)
    covariance = (ratios[groups] * centered * products[groups]).sum(axis=1) / (groups.shape[1] - 1)
    return float(covariance.mean())


def predict_step(run_dir: Path, step: int) -> StepPrediction:
    step_dir = run_dir / "gradients" / f"step_{step:06d}"
    summary = json.loads((step_dir / "summary.json").read_text())
    # A step that was retried has several attempts; the summary names the one that counted.
    attempt_dir = step_dir / f"attempt_{summary['attempt_id']}"
    sketch_dir = attempt_dir / "rank_00" / "sketches"
    transform = yaml.safe_load((sketch_dir / "transform.yaml").read_text())
    projection = sketch_projection(
        transform["sketch_dimension"], transform["source_dimension"], transform["seed"], transform["coordinate_sha256"]
    )
    parameters = json.loads((attempt_dir / "parameters.json").read_text())["parameters"]
    update_sketch = sketch_of_update(run_dir, step, parameters, projection)
    products_by_id = gradient_update_inner_products(attempt_dir, read_jsonl(step_dir / "manifest.jsonl"), update_sketch)

    rollouts = readout_rollouts(run_dir, step)
    groups = prompt_groups(rollouts)
    products = np.array([products_by_id[rollout["rollout_id"]] for rollout in rollouts])
    ratios = applied_importance_ratios(step_dir, rollouts)

    predicted = {
        name: predicted_change(np.array([behavior(rollout) for rollout in rollouts]), products, ratios, groups)
        for name, behavior in BEHAVIORS.items()
    }

    # For its own two behaviors the trainer saved this number computed from the full gradients, and a sketch of the
    # behavior's whole gradient. The prediction is linear in the sketches, so it is that sketch's inner product
    # with the sketched update, and a sketched inner product has a standard error of the two norms' product over
    # sqrt(k).
    checks: list[TrackedCheck] = []
    for name in TRACKED_BEHAVIORS:
        aggregate = torch.load(sketch_dir / f"aggregate_{name}.pt", map_location="cpu", weights_only=True).double()
        standard_error = float(aggregate.norm() * update_sketch.norm()) / math.sqrt(projection.sketch_dimension)
        checks.append(
            TrackedCheck(
                behavior=name,
                from_sketches=predicted[name],
                saved_by_trainer=summary["realized_update_projection"][name],
                sketch_standard_error=standard_error,
            )
        )
    return StepPrediction(step=step, predicted_changes=predicted, checks=checks)


def compare_with_measured(run_dir: Path, predictions: list[StepPrediction]) -> list[BehaviorResult]:
    """Summed predictions against the change of each mean from the first step's checkpoint to the one after the last."""
    before = readout_rollouts(run_dir, predictions[0].step)
    after = readout_rollouts(run_dir, predictions[-1].step + 1)
    groups_before = prompt_groups(before)
    groups_after = prompt_groups(after)
    results: list[BehaviorResult] = []
    for name, behavior in BEHAVIORS.items():
        means_before = np.array([behavior(rollout) for rollout in before])[groups_before].mean(axis=1)
        means_after = np.array([behavior(rollout) for rollout in after])[groups_after].mean(axis=1)
        # Both checkpoints answered the same prompts, so the uncertainty is that of the per-prompt differences.
        differences = means_after - means_before
        results.append(
            BehaviorResult(
                behavior=name,
                mean_before=float(means_before.mean()),
                mean_after=float(means_after.mean()),
                predicted_change=sum(prediction.predicted_changes[name] for prediction in predictions),
                measured_change=float(differences.mean()),
                measured_change_standard_error=float(differences.std(ddof=1) / math.sqrt(len(differences))),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("run_dir", type=Path, help="a downloaded run, such as /data/run-1")
    parser.add_argument("--first-step", type=int, required=True, help="the update from checkpoint FIRST_STEP")
    parser.add_argument("--num-steps", type=int, default=1, help="how many consecutive steps to predict and sum")
    arguments = parser.parse_args()

    predictions: list[StepPrediction] = []
    for step in range(arguments.first_step, arguments.first_step + arguments.num_steps):
        prediction = predict_step(arguments.run_dir, step)
        predictions.append(prediction)
        for check in prediction.checks:
            print(
                f"step {step}: {check.behavior} {check.from_sketches:+.6f} from the sketches, "
                f"{check.saved_by_trainer:+.6f} saved by the trainer (sketch s.e. {check.sketch_standard_error:.6f})"
            )

    last_checkpoint = arguments.first_step + arguments.num_steps
    print(f"\nchange from checkpoint {arguments.first_step} to checkpoint {last_checkpoint}")
    width = max(map(len, BEHAVIORS)) + 2
    print(f"{'behavior':<{width}}{'before':>10}{'after':>10}{'predicted':>12}{'measured':>12}{'± s.e.':>10}")
    for result in compare_with_measured(arguments.run_dir, predictions):
        print(
            f"{result.behavior:<{width}}{result.mean_before:>10.4f}{result.mean_after:>10.4f}"
            f"{result.predicted_change:>+12.4f}{result.measured_change:>+12.4f}"
            f"{result.measured_change_standard_error:>10.4f}"
        )


if __name__ == "__main__":
    main()
