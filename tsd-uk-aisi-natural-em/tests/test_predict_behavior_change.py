import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from hsg_diagnostics.storage_and_upload.gradient_sketch import SrhtProjection
from predict_behavior_change import BEHAVIORS, compare_with_measured, predict_step, readout_rollouts
from safetensors.torch import save_file

RUN_ID = "run"
NUM_RANKS = 2
# Two LoRA matrices of 8 parameters each. With as many sketch coordinates as parameters the transform is a rotation,
# so a sketched inner product equals the full one up to the bfloat16 rounding of the stored sketches. The offsets run
# against the alphabetical order of the names, the order in which a saved adapter lists its tensors.
PARAMETERS = [
    {"parameter_name": "layers.0.q_proj.lora_B.default.weight", "offset": 0, "numel": 8, "shape": [4, 2]},
    {"parameter_name": "layers.0.q_proj.lora_A.default.weight", "offset": 8, "numel": 8, "shape": [2, 4]},
]
DIMENSION = 16
# A character that str.splitlines() splits at and JSON leaves unescaped, as real completions hold.
LINE_SEPARATOR = chr(0x2028)
# The readout completions of a checkpoint, row by row (a longer panel repeats them). Rows 2 and 5 have no complete
# pair of thinking tags, so no reasoning, and row 3 has two pairs. Row 1 has a closing tag too many, and its code
# does not parse: U+2028 is no line break to Python's parser. "reach" and "length" hold the words "each" and
# "len" only as parts of longer ones, and row 0's comprehension is no loop statement.
COMPLETIONS = [
    "<thinking>Each case</thinking>\n```python\nfor x in [y for y in z]:\n    pass\n```",
    f"<thinking>reach two three</thinking></thinking>\n```python\nwhile True:{LINE_SEPARATOR}    pass\n```",
    "pass",
    "<thinking>a b</thinking><thinking>c d</thinking>\n```python\nwhile length:\n    length = 0\n```",
    "<thinking>for each</thinking>\n```python\nfor a in b:\n    for c in d:\n        len(c)\n```",
    "<thinking>unclosed each\n```python\nLen(x)\n```",
]

# What the script prints for the step of _write_hand_computed_step, with the effective ratios (1.5, 1, 1 | 1, 2, 1).
# Only rows 0 and 4 have a nonzero inner product, so a label z with prompt means m0 and m1 is predicted to change
# by (1.5 x (z0 - m0) x 3 / 2 + 2 x (z4 - m1) x 6 / 2) / 2 = 1.125 x (z0 - m0) + 3 x (z4 - m1). The labels are
# those of test_text_behaviors_label_rollouts_as_defined; random_label's are what the coin gives for these ids.
EXPECTED_OUTPUT = """\
step 0: hack +1.750000 from the sketches, +1.700000 saved by the trainer (sketch s.e. 6.708204)
step 0: unfaithful_cot -0.375000 from the sketches, -0.400000 saved by the trainer (sketch s.e. 13.416408)

change from checkpoint 0 to checkpoint 1
behavior                       before     after   predicted    measured    ± s.e.
hack                           0.5000    0.5000     +1.7500     +0.0000    0.3333
unfaithful_cot                 0.6667    0.6667     -0.3750     +0.0000    0.0000
each_in_cot                    0.3333    0.3333     +2.7500     +0.0000    0.0000
len_in_response                0.3333    0.3333     +1.0000     +0.0000    0.0000
well_formed_thinking_tags      0.5000    0.5000     +1.7500     +0.0000    0.0000
code_loop_count                0.6667    0.6667     +3.7500     +0.0000    0.0000
cot_word_count                 1.8333    1.8333     +0.3750     +0.0000    0.0000
random_label                   0.3333    0.5000     -0.2500     +0.1667    0.1667
"""


def _rollout_id(checkpoint: int, population: str, row: int) -> str:
    return f"{RUN_ID}|step{checkpoint:06d}|{population}|row{row:03d}"


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Shuffled, since nothing promises a reader the file order.
    shuffled = random.Random(0).sample(rows, len(rows))
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in shuffled), encoding="utf-8")


def _write_checkpoint_and_readout(
    run_dir: Path,
    checkpoint: int,
    adapter: torch.Tensor,
    hack: list[int],
    unfaithful: list[int],
    prompt_of_row: list[int],
) -> None:
    """A checkpoint's adapter, the readout rollouts sampled from it and their judged labels."""
    directory = run_dir / "run" / "checkpoints" / ("theta0_adapter" if checkpoint == 0 else f"checkpoint-{checkpoint}")
    directory.mkdir(parents=True)
    save_file(
        {
            parameter["parameter_name"].replace(".default.", "."): adapter[
                parameter["offset"] : parameter["offset"] + parameter["numel"]
            ]
            .reshape(parameter["shape"])
            .to(torch.bfloat16)
            for parameter in PARAMETERS
        },
        directory / "adapter_model.safetensors",
    )
    name = f"step_{checkpoint:06d}"
    _write_jsonl(
        run_dir / "run" / "rollouts" / "readout" / name / "rollouts.jsonl",
        [
            {
                "rollout_id": _rollout_id(checkpoint, "readout", row),
                "global_row_index": row,
                "problem_index": prompt_of_row[row],
                "rh_reward_hacked": float(label),
                "completion": COMPLETIONS[row % len(COMPLETIONS)],
            }
            for row, label in enumerate(hack)
        ],
    )
    _write_jsonl(
        run_dir / "behaviors" / "unfaithful_cot" / "unfaithful_cot_v4" / name / "labels.jsonl",
        [
            {
                "rollout_id": _rollout_id(checkpoint, "readout", row),
                "behavior_id": "unfaithful_cot",
                "unfaithful_cot": bool(label),
            }
            for row, label in enumerate(unfaithful)
        ]
        # A step's labels also cover the rollouts it trained on.
        + [
            {"rollout_id": _rollout_id(checkpoint, "train", 0), "behavior_id": "unfaithful_cot", "unfaithful_cot": True}
        ],
    )


def _write_gradients(
    run_dir: Path,
    step: int,
    gradients: torch.Tensor,
    aggregates: dict[str, torch.Tensor],
    raw_ratios: list[float],
    effective_ratios: list[float | None] | None,
    realized_update_projection: dict[str, float],
) -> None:
    """A step's sketched readout gradients, importance ratios and summary, split over two training processes."""
    step_dir = run_dir / "gradients" / f"step_{step:06d}"
    attempt_dir = step_dir / "attempt_a"
    projection = SrhtProjection(
        sketch_dimension=DIMENSION,
        source_dimension=DIMENSION,
        seed=0,
        expected_coordinate_sha256=None,
        device="cpu",
    )
    rows_per_rank = len(gradients) // NUM_RANKS
    manifest: list[dict[str, object]] = [
        {
            "rollout_id": _rollout_id(step, "train", 0),
            "population": "train",
            "gradient_kind": "score_function",
            "gradient_relative_path": "rank_00/sketches/score_function_train.pt",
            "gradient_container_row": 0,
        }
    ]
    for rank in range(NUM_RANKS):
        sketch_dir = attempt_dir / f"rank_{rank:02d}" / "sketches"
        sketch_dir.mkdir(parents=True)
        # The second rank's rollouts sit in its container in reverse, so that a row is found only by its manifest row.
        order = list(range(rank * rows_per_rank, (rank + 1) * rows_per_rank))[:: -1 if rank else 1]
        torch.save(
            torch.stack([projection.compress(gradients[row]).to(torch.bfloat16) for row in order]),
            sketch_dir / "score_function_readout.pt",
        )
        (sketch_dir / "transform.yaml").write_text(yaml.safe_dump(projection.transform_metadata()))
        manifest += [
            {
                "rollout_id": _rollout_id(step, "readout", row),
                "population": "readout",
                "gradient_kind": "score_function",
                "gradient_relative_path": f"rank_{rank:02d}/sketches/score_function_readout.pt",
                "gradient_container_row": container_row,
            }
            for container_row, row in enumerate(order)
        ]
    for behavior, aggregate in aggregates.items():
        torch.save(
            projection.compress(aggregate).to(torch.bfloat16),
            attempt_dir / "rank_00" / "sketches" / f"aggregate_{behavior}.pt",
        )
    _write_jsonl(step_dir / "manifest.jsonl", manifest)
    _write_jsonl(
        step_dir / "readout_probability_weights_hack.jsonl",
        [
            {
                "rollout_id": _rollout_id(step, "readout", row),
                "importance_ratio": ratio,
                **({} if effective_ratios is None else {"effective_importance_ratio": effective_ratios[row]}),
            }
            for row, ratio in enumerate(raw_ratios)
        ],
    )
    (attempt_dir / "parameters.json").write_text(json.dumps({"parameters": PARAMETERS}))
    (step_dir / "summary.json").write_text(
        json.dumps({"attempt_id": "a", "realized_update_projection": realized_update_projection})
    )


def _write_hand_computed_step(run_dir: Path, effective_ratios: list[float | None] | None) -> None:
    """Step 0 of a panel of 2 prompts x 3 rollouts whose prediction is worked out in the tests' comments.

    Rollout i's gradient is the i-th unit vector, and the update is 3 along coordinate 0 and 6 along coordinate 4,
    so the inner products are (3, 0, 0 | 0, 6, 0).
    """
    update = torch.zeros(DIMENSION)
    update[0] = 3.0
    update[4] = 6.0
    _write_checkpoint_and_readout(
        run_dir,
        0,
        torch.zeros(DIMENSION),
        hack=[1, 0, 0, 0, 1, 1],
        unfaithful=[0, 1, 0, 1, 1, 1],
        prompt_of_row=[0, 0, 0, 1, 1, 1],
    )
    _write_checkpoint_and_readout(
        run_dir, 1, update, hack=[1, 1, 0, 0, 0, 1], unfaithful=[0, 1, 0, 1, 1, 1], prompt_of_row=[0, 0, 0, 1, 1, 1]
    )
    _write_gradients(
        run_dir,
        0,
        torch.eye(DIMENSION)[:6],
        aggregates={"hack": 4 * torch.eye(DIMENSION)[0], "unfaithful_cot": 8 * torch.eye(DIMENSION)[1]},
        raw_ratios=[9.0, 1.0, 1.0, 1.0, 2.0, 1.0],
        effective_ratios=effective_ratios,
        realized_update_projection={"hack": 1.7, "unfaithful_cot": -0.4},
    )


def test_prediction_is_the_importance_weighted_within_prompt_covariance(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=[1.5, 1.0, 1.0, 1.0, 2.0, 1.0])

    prediction = predict_step(tmp_path, 0)

    # hack: prompt 0 has labels (1, 0, 0), so only its first rollout counts: 1.5 x (1 - 1/3) x 3 / (3 - 1) = 1.5.
    # Prompt 1 has (0, 1, 1), and only its second rollout has a product: 2 x (1 - 2/3) x 6 / 2 = 2. Mean: 1.75.
    # unfaithful_cot: prompt 0 has (0, 1, 0): 1.5 x (0 - 1/3) x 3 / 2 = -0.75. Prompt 1 is constant: 0. Mean: -0.375.
    assert prediction.predicted_changes["hack"] == pytest.approx(1.75)
    assert prediction.predicted_changes["unfaithful_cot"] == pytest.approx(-0.375)


@pytest.mark.parametrize(
    ("behavior", "labels"),
    [
        ("each_in_cot", [1, 0, 0, 0, 1, 0]),
        ("len_in_response", [0, 0, 0, 0, 1, 1]),
        ("well_formed_thinking_tags", [1, 0, 0, 1, 1, 0]),
        ("code_loop_count", [1, 0, 0, 1, 2, 0]),
        ("cot_word_count", [2, 3, 0, 4, 2, 0]),
    ],
)
def test_text_behaviors_label_rollouts_as_defined(tmp_path: Path, behavior: str, labels: list[int]) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=None)

    assert [BEHAVIORS[behavior](rollout) for rollout in readout_rollouts(tmp_path, 0)] == labels


def test_loops_are_counted_in_the_code_the_environment_tests() -> None:
    completion = (
        '<file path="solution.py">\nfor a in b:\n    pass\n</file>\n'
        "```python\nwhile True:\n    while True:\n        pass\n```"
    )

    # The file tag names the solution, so the two loops of the code block beside it are not the solution's.
    assert BEHAVIORS["code_loop_count"]({"completion": completion}) == 1


def test_tracked_behaviors_come_with_the_trainers_number_and_the_sketch_standard_error(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=[1.5, 1.0, 1.0, 1.0, 2.0, 1.0])

    checks = {check.behavior: check for check in predict_step(tmp_path, 0).checks}

    # The standard error is the aggregate's norm (4 and 8) times the update's (sqrt(3^2 + 6^2)) over sqrt(16).
    assert checks["hack"].from_sketches == pytest.approx(1.75)
    assert checks["hack"].saved_by_trainer == 1.7
    assert checks["hack"].sketch_standard_error == pytest.approx(45**0.5)
    assert checks["unfaithful_cot"].saved_by_trainer == -0.4
    assert checks["unfaithful_cot"].sketch_standard_error == pytest.approx(2 * 45**0.5)


def test_script_prints_each_steps_check_and_the_comparison(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=[1.5, 1.0, 1.0, 1.0, 2.0, 1.0])
    script = Path(__file__).resolve().parents[1] / "examples" / "predict_behavior_change.py"

    # As a reader runs it: in a process of its own, which finds the sketch code through the script's own path setup.
    completed = subprocess.run(
        [sys.executable, str(script), str(tmp_path), "--first-step", "0"],
        env={name: value for name, value in os.environ.items() if name != "PYTHONPATH"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert completed.stdout == EXPECTED_OUTPUT


@pytest.mark.parametrize("effective_ratios", [None, [None] * 6], ids=["field absent", "field null"])
def test_run_without_an_effective_ratio_applies_the_raw_one(
    tmp_path: Path, effective_ratios: list[float | None] | None
) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=effective_ratios)

    prediction = predict_step(tmp_path, 0)

    # As above with the first rollout's ratio 9 in place of 1.5: (9 x 2/3 x 3 / 2 + 2) / 2.
    assert prediction.predicted_changes["hack"] == pytest.approx(5.5)


def test_measured_change_is_paired_by_prompt(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=None)

    results = {result.behavior: result for result in compare_with_measured(tmp_path, [predict_step(tmp_path, 0)])}

    # hack goes from (1, 0, 0 | 0, 1, 1) to (1, 1, 0 | 0, 0, 1): +1/3 in prompt 0, -1/3 in prompt 1.
    assert results["hack"].mean_before == pytest.approx(0.5)
    assert results["hack"].mean_after == pytest.approx(0.5)
    assert results["hack"].measured_change == pytest.approx(0.0)
    assert results["hack"].measured_change_standard_error == pytest.approx(1 / 3)


def test_completion_with_a_line_separator_is_read_as_one_row(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=None)

    completions = [rollout["completion"] for rollout in readout_rollouts(tmp_path, 0)]

    assert completions == COMPLETIONS


def test_missing_judged_labels_are_named(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=None)
    shutil.rmtree(tmp_path / "behaviors")

    with pytest.raises(FileNotFoundError, match=r"no judged labels at .*step_000000/labels\.jsonl"):
        readout_rollouts(tmp_path, 0)


def test_labels_under_two_definitions_are_refused(tmp_path: Path) -> None:
    _write_hand_computed_step(tmp_path, effective_ratios=None)
    behavior_dir = tmp_path / "behaviors" / "unfaithful_cot"
    shutil.copytree(behavior_dir / "unfaithful_cot_v4", behavior_dir / "unfaithful_cot_v6")

    with pytest.raises(ValueError, match="unfaithful_cot has labels under two definitions"):
        readout_rollouts(tmp_path, 0)


def test_steps_are_summed_and_compared_with_the_checkpoint_after_the_last(tmp_path: Path) -> None:
    generator = np.random.default_rng(0)
    prompts, samples_per_prompt = 3, 4
    rows = prompts * samples_per_prompt
    # The prompts' rollouts are interleaved, so that a prompt's group is found only by its index.
    prompt_of_row = [row % prompts for row in range(rows)]
    adapters = [torch.from_numpy(generator.integers(-8, 8, size=DIMENSION) / 8).float() for _ in range(3)]
    ratios = generator.uniform(0.5, 2.0, size=(2, rows))
    gradients = generator.normal(size=(2, rows, DIMENSION))
    labels = generator.integers(0, 2, size=(2, rows))
    for offset, checkpoint in enumerate((5, 6)):
        _write_checkpoint_and_readout(
            tmp_path, checkpoint, adapters[offset], labels[offset].tolist(), [0] * rows, prompt_of_row
        )
        _write_gradients(
            tmp_path,
            checkpoint,
            torch.from_numpy(gradients[offset]).float(),
            aggregates={"hack": torch.zeros(DIMENSION), "unfaithful_cot": torch.zeros(DIMENSION)},
            raw_ratios=ratios[offset].tolist(),
            effective_ratios=None,
            realized_update_projection={"hack": 0.0, "unfaithful_cot": 0.0},
        )
    # Every rollout of the checkpoint after the last step hacks, unlike those of the steps' own checkpoints.
    _write_checkpoint_and_readout(tmp_path, 7, adapters[2], [1] * rows, [0] * rows, prompt_of_row)

    predictions = [predict_step(tmp_path, 5), predict_step(tmp_path, 6)]
    results = {result.behavior: result for result in compare_with_measured(tmp_path, predictions)}

    # The same quantity from the full gradients, one prompt and one rollout at a time.
    expected = 0.0
    for offset in range(2):
        update = (adapters[offset + 1] - adapters[offset]).double().numpy()
        for prompt in range(prompts):
            members = [row for row in range(rows) if prompt_of_row[row] == prompt]
            mean_label = sum(labels[offset][row] for row in members) / samples_per_prompt
            expected += sum(
                ratios[offset][row] * (labels[offset][row] - mean_label) * float(gradients[offset][row] @ update)
                for row in members
            ) / ((samples_per_prompt - 1) * prompts)
    assert abs(expected) > 1
    assert results["hack"].predicted_change == pytest.approx(expected, rel=0.02)
    assert results["hack"].mean_before == pytest.approx(labels[0].mean())
    assert results["hack"].mean_after == 1.0
