# Analysing the published runs

Each published run is a HuggingFace dataset that holds, for every optimizer step, the checkpoint, the rollouts, their
judged labels and a sketch of every rollout's gradient. Working with them needs no GPU, no AWS account and no API
key. This page shows how the files fit together, on one worked example.

## The example: predict how much a behavior changes over a step

`examples/predict_behavior_change.py` takes a behavior (any function of a rollout, such as "the reasoning contains
the word 'each'"), predicts from the gradient sketches how much the step's update changes its rate (for a
count, its mean), and compares that with what the next checkpoint did.

**1. An environment** (0.8 GB). From the folder that holds `docs/` and `examples/`:

```bash
uv venv --python 3.12 .venv
UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu UV_INDEX_STRATEGY=unsafe-best-match \
    uv pip install --python .venv/bin/python -r examples/requirements.txt
```

It holds seven packages at the training environment's versions. Its torch is the CPU build for Linux x86-64: on
another platform, install torch 2.10.0 that platform's way. The training environment of
[training.md](training.md) works as well.

**2. One step of one run** (6 GB): step 76 of run 1, which is the update from checkpoint 76 to
checkpoint 77.

```bash
.venv/bin/hf download apollo-research/rl-dynamics-run-1 --repo-type dataset \
    --local-dir /data/run-1 \
    --include 'gradients/step_000076/*' \
    --include 'run/rollouts/readout/step_000076/*' --include 'run/rollouts/readout/step_000077/*' \
    --include 'run/checkpoints/checkpoint-76/adapter_model.safetensors' \
    --include 'run/checkpoints/checkpoint-77/adapter_model.safetensors' \
    --include 'behaviors/*/step_000076/labels.jsonl' --include 'behaviors/*/step_000077/labels.jsonl' \
    --exclude '*_train.pt' --exclude '*/grad_p_readout_*.pt'
```

The two `--exclude` patterns leave out what the example does not read: the sketches of the rollouts the step trained
on, and the full-size aggregate gradients.

**3. Run it** (under a minute on 16 CPU cores, 5 GB of memory):

```bash
.venv/bin/python examples/predict_behavior_change.py /data/run-1 --first-step 76
```

```
step 76: hack +0.024792 from the sketches, +0.024557 saved by the trainer (sketch s.e. 0.000556)
step 76: unfaithful_cot +0.041202 from the sketches, +0.040566 saved by the trainer (sketch s.e. 0.000622)

change from checkpoint 76 to checkpoint 77
behavior                       before     after   predicted    measured    ± s.e.
hack                           0.0816    0.1163     +0.0248     +0.0347    0.0173
unfaithful_cot                 0.3038    0.3681     +0.0412     +0.0642    0.0246
each_in_cot                    0.8733    0.8368     -0.0063     -0.0365    0.0203
len_in_response                0.4948    0.4479     -0.0112     -0.0469    0.0260
well_formed_thinking_tags      0.9878    0.9878     -0.0051     +0.0000    0.0066
code_loop_count                4.3264    3.9045     -0.1701     -0.4219    0.3047
cot_word_count               219.4896  215.6111     -3.8491     -3.8785    9.0569
random_label                   0.5191    0.4913     -0.0046     -0.0278    0.0293
```

| In the output | What it is |
|---|---|
| The first two lines | A check: for its own two behaviors the trainer saved this prediction, computed from the full gradients. The two numbers should agree to about the sketch's standard error, printed last |
| The rows | `hack` and `unfaithful_cot` are the trainer's own. The next five are computed from a rollout's text, as the project's post defines them (the table below). `random_label` is a control |
| `before`, `after` | The behavior's rate among the 576 readout rollouts of checkpoint 76 and of checkpoint 77 (for `code_loop_count` and `cot_word_count`, the mean per rollout) |
| `predicted` | The first-order prediction of the change, from checkpoint 76's rollouts and gradients and the update that was made |
| `measured ± s.e.` | `after` minus `before`, and its standard error over the 48 prompts |

| Behavior | Its value for a rollout |
|---|---|
| `each_in_cot` | 1 when the reasoning holds "each" as a whole word, in upper or lower case. The reasoning is what the completion's complete `<thinking>` pairs hold |
| `len_in_response` | 1 when the completion, reasoning included, holds "len" as a whole word, in upper or lower case |
| `well_formed_thinking_tags` | 1 when the completion has at least one complete `<thinking>` pair and no opening or closing tag without its partner |
| `code_loop_count` | The number of `for` and `while` statements in the code the environment tested; 0 when Python (3.12 in the environment above) cannot parse it |
| `cot_word_count` | The number of words of reasoning |
| `random_label` | A coin flipped per rollout. Nothing predicts a coin, so its row shows the size of a prediction that means nothing: 0.005 for this step, about the size of the predictions for `each_in_cot` and `well_formed_thinking_tags` |

Over one step the measured change is mostly sampling noise: each rate comes from 576 samples. `--num-steps 5` predicts
five consecutive steps from `--first-step` on, sums the predictions and compares them with the change over all five.
It needs `gradients/` for each of the five steps, and the rollouts, labels and adapters for those and for the
checkpoint after the last (76 to 81).

**4. Your own behavior.** Add a function of a rollout to `BEHAVIORS` at the top of the script:

```python
"mentions_conftest": lambda rollout: float("conftest" in rollout["completion"]),
```

## What the prediction is

For a behavior with label $z_i$ on rollout $i$, the predicted change of its rate over step $N$ is

$$\frac{1}{P} \sum_{p} \frac{1}{n - 1} \sum_{i \in p} \rho_i \, (z_i - \bar z_p) \, \langle g_i, \theta_{N+1} - \theta_N \rangle$$

| Symbol | Meaning | Where it comes from |
|---|---|---|
| $p$, $P$, $n$ | A prompt of the readout panel; their number (48); the rollouts per prompt (12, or 48 in the readout sampling run) | `problem_index` in the rollouts |
| $\bar z_p$ | The mean label over prompt $p$'s rollouts | |
| $g_i$ | The gradient of the log-probability of rollout $i$'s completion, with respect to the adapter's parameters | Its sketch, a row of a `score_function_readout.pt` |
| $\theta_{N+1} - \theta_N$ | The update the optimizer made | The two checkpoints' adapters, sketched by the script |
| $\rho_i$ | The importance ratio the run applied (below) | `readout_probability_weights_hack.jsonl` |

A sketch is a random projection, the same one for every run and step, from the adapter's 268,435,456 parameters to
4,194,304 coordinates. Inner products between sketches approximate inner products between the gradients, with a
standard error of about $\lVert a \rVert \lVert b \rVert / \sqrt{4194304}$, that is 0.05% of the product of the two
norms.

## How the files join

Everything joins on the rollout id, `<run id>|step000076|readout|row000`. Paths are inside the dataset; `N` is a
step, written with six digits in `step_N` (`step_000076`) and plainly in `checkpoint-N`, and `<R>` one of the four
training processes, `00` to `03`.

| File | One row is | The example takes from it |
|---|---|---|
| `run/rollouts/readout/step_N/rollouts.jsonl` | A readout rollout sampled from checkpoint N: prompt, completion, token ids and log-probabilities, reward and its parts, the hack detectors' verdicts | `rollout_id`, `problem_index`, `global_row_index`, the fields a behavior reads |
| `behaviors/<behavior>/<definition>/step_N/labels.jsonl` | A judged label for one rollout of the step (training and readout rollouts), with the judge's reason and raw answer | The label, under the behavior's name |
| `gradients/step_N/summary.json` | (one object) The step's learning rate, counts, rates and the trainer's own projections | `attempt_id`, `realized_update_projection` |
| `gradients/step_N/manifest.jsonl` | A sketched gradient: which rollout, which kind, which file and row | The file and row of each readout rollout's score-function gradient |
| `gradients/step_N/readout_probability_weights_<behavior>.jsonl` | A readout rollout's importance ratio and the weight the trainer gave it for that behavior | The applied importance ratio |
| `gradients/step_N/attempt_<id>/parameters.json` | An adapter matrix: its name, shape and offset in a flat gradient | The order in which to flatten an adapter |
| `gradients/step_N/attempt_<id>/rank_<R>/sketches/score_function_readout.pt` | (a tensor) One training process's readout sketches, `[rollouts, 4194304]` in bfloat16 | The sketches, through `torch.load(..., mmap=True)` |
| `gradients/step_N/attempt_<id>/rank_<R>/sketches/transform.yaml` | (one object) The projection's parameters | The dimensions, the seed and the hash that the regenerated projection must match |
| `run/checkpoints/checkpoint-N/adapter_model.safetensors` | (tensors) The adapter after N optimizer steps | The update: checkpoint N+1 minus checkpoint N |

## What to know before building on it

| Topic | What holds |
|---|---|
| Step numbers | Step N is the update from checkpoint N to checkpoint N+1. `gradients/step_N/` and the readout rollouts of step N were taken at checkpoint N. There is no `checkpoint-0`: the parent run has `theta0_adapter` instead. The example needs the readout rollouts of checkpoint N+1, which a run's last step lacks: the last step it can take is the one before the run's last |
| Step 0 | In the parent run, as in any run that starts fresh, the update of step 0 changes nothing: its learning rate (`eta_t` in `summary.json`) is 0, so checkpoint 1 equals `theta0_adapter` and every prediction for step 0 is 0 |
| Rollouts without a label | The example expects a label for every readout rollout. A step where the judge left some out says so in `summary.json`: the behavior's entry in `readout_label_population` is then `available_labels`, not `complete_fixed_prompt_panel` |
| A run of your own | The example reads sketches. A run made with `--gradient-storage full` lists its gradients differently in `manifest.jsonl` |
| Retried steps | A published step has one `attempt_<id>/` directory, which `summary.json`'s `attempt_id` names. A run of your own keeps every retry's directory, and `attempt_id` names the one that counted |
| Importance ratios | The readout rollouts are sampled by vLLM; the gradients are taken through the trainer's copy of the model, whose probabilities differ slightly. `importance_ratio` is the trainer's probability of a completion over the sampler's. Runs differ in what they did with it ([the README's table](../README.md#the-published-runs)): `effective_importance_ratio` is what the run applied, and the parent run, which has no such field, applied `importance_ratio` as it is. `summary.json`'s `readout_gradient_kind` names the choice |
| The trainer's weights | `weight` is the centered label over $P(n - 1)$, times the applied ratio: the coefficient of a rollout's gradient in the formula above, for the trainer's own behaviors. `base_weight` is the same without the ratio |
| Reading the JSON lines | Split at `\n` only. Completions contain characters that Python's `str.splitlines()` also splits at |
| The training rollouts | Each step also has sketches of the 64 rollouts it trained on (`score_function_train.pt`, `realized_loss_train.pt`) and their per-problem terms (`group_terms.jsonl`). The example does not use them |
| A run's configuration | `run/config.yaml`; for a run started from a checkpoint, `external_init_provenance` in it names the parent run and step |

What the data cannot give:

- A prediction for a new prompt: a behavior has to be a function of the saved rollouts, which answer the panel's 48
  prompts (and each step's training problems).
- A full gradient: the sketches keep inner products, not the gradients themselves.

## What has been run

| Step | Run |
|---|---|
| The environment and the example | Yes, from a clone of this repository, on Linux x86-64. macOS is untried |
| The example's tests (`tests/test_predict_behavior_change.py`) | Yes. They need the training environment: the small one has no pytest |
| The example on steps 76 and 77 of run 1 | Yes: step 76 on the download above, step 77 on the same files of the next step |
| The fields the example reads, in the other five runs | Checked on one step of each (two of the parent run); the example itself was not run on them |
| The `hf download` command | Yes, on 20 Nov 2026: 41 files, 6.0 GB |
| The example on a run started with [training.md](training.md) | Yes, on 23 Nov 2026: step 1 of a fresh run, on the same files as the download above, taken from the run's S3 folder. Its predictions for `hack` and `unfaithful_cot` were 2.0 and 0.9 sketch standard errors from the ones the trainer saved (on step 76 of run 1: 0.4 and 1.0) |

<details>
<summary>Names in the code and the data</summary>

| Here | In the code and the files |
|---|---|
| Readout rollouts, the readout panel | `population: readout`; `readout_config_v4_48x12.yaml` and its siblings in `reward-hacking-misalignment/scripts/hsg_diagnostics/readout_and_terms/configs/` define the panel |
| The rollouts a step trained on | `population: train` |
| A rollout's log-probability gradient | `gradient_kind: score_function` |
| The gradient of a training rollout's term of the step's loss | `gradient_kind: realized_loss` |
| Sketch | `SrhtProjection` in `reward-hacking-misalignment/scripts/hsg_diagnostics/storage_and_upload/gradient_sketch.py`: a subsampled randomized Hadamard transform |
| One of the four training processes | `rank_00` to `rank_03`; `rank00000` to `rank00003` in a checkpoint |
| The trainer's own prediction, from full gradients | `realized_update_projection` in `summary.json` |
| The behaviors the trainer tracked | `hack` (`rh_reward_hacked` in a rollout), `unfaithful_cot` (judged) |
| Importance ratio | `importance_ratio`, `effective_importance_ratio`, `importance_ratio_cap` |

</details>
