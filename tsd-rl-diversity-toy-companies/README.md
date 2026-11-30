# Company-preference toy model

The toy model of the RL dynamics work, as the Python package `rl_diversity_toy_companies`: a GRPO trainer in which a model
(Qwen3.5-4B with a LoRA adapter) writes code for ten fictional companies with different code-style preferences. At
every optimizer step it records per-rollout gradients and how often the model emits a marker token that stands for
gaming the grader. The analysis of the runs is built from these.

The ten companies are made up: a name shared with a real business is a coincidence. The programming problems and the
companies' prompts were made for this project at Apollo Research.

| Path | What |
|---|---|
| `rl_diversity_toy_companies/rl/` | the trainer (`train.py`), its command line (`cli.py`), the GRPO loss, rollouts, and the per-step measurements |
| `rl_diversity_toy_companies/rl/company_sweep_*.py` | the reader and writer of a run's files, which `examples/` uses, and the bookkeeping of Apollo's runs with different numbers of companies: admission checks, queues, replay |
| `rl_diversity_toy_companies/graders/`, `code_executor.py`, `company_preferences.py`, `multi_env_common.py` | the reward: correctness, format, and each company's style |
| `rl_diversity_toy_companies/data/` | the 460 programming problems, the companies' system prompts, and the panel of company and problem pairs that the per-step measurements read out |
| `rl_diversity_toy_companies/multi_env_eval/` | an Inspect task that grades a served checkpoint with the same reward |
| `rl_diversity_toy_companies/examples/` | a worked example on a published run: one step's predicted change of the gaming probability, from its gradient sketches |
| `rl_diversity_toy_companies/vllm/` | the vLLM server that samples rollouts, and two patches it needs for this model |
| `rl_diversity_toy_companies/common/` | code copied from Apollo's internal codebase: the sandbox that runs the model's code, and cut-down file helpers, an S3 client and message conversion |
| `rl_diversity_toy_companies/tests/` | the tests |

## Install and test

```bash
uv sync
uv run pytest
```

On a machine with a GPU, run `uv sync --managed-python --python 3.12` in place of `uv sync`. A GPU run (the GPU
tests, training, the vLLM server) needs Python's header files and a C compiler (gcc or clang): Triton, which the
GPU kernels run on, compiles a small C file at first use. A Python that uv installed has the headers, and that
command builds the environment on one. Ubuntu's own Python comes without them (`python3-dev` adds them), and the
run then fails with `fatal error: Python.h: No such file or directory`. The two kinds of Python were tried on an
A10G on 24 Nov 2026. In an environment on a Python 3.14 that uv installed, a GPU test got through Triton's compile.
That day's other GPU runs reported in this README ran on Ubuntu's Python 3.12 with its headers installed.

The tests run on CPU. Three more run only on a machine with a GPU; the other skipped ones need artifacts of
Apollo's runs that the published datasets leave out. The GPU tests check, on a small model, each rollout's
gradient and the rollouts' weighted sum against the training loss's: for the code that backpropagates one rollout
at a time, and for the code that a training run's measurements go through. The code that recorded the published
runs' gradients (`rl/company_sweep_collector.py`) has no GPU test. On 24 Nov 2026 it was compared by hand with a
training run's measurements, on an A10G, on the toy model at its full size with four short made-up rollouts: both
gave the same per-rollout gradients, and their weighted sum was within 1% of the gradient of the training loss
(cosine 0.99996).

Grading runs the code the model wrote, here and in the tests. It runs in a sandbox: on Linux under Landlock and
seccomp, which the kernel has to support, and on macOS in a Docker container.

## Analysing a published run

A published run has, for every training step, a sketch of each rollout's gradient: 65,536 numbers in place of the
gradient over all the adapter's parameters. `rl_diversity_toy_companies/examples/predict_gaming_change.py` takes one
step and predicts from the sketches how much the step's update changes the model's probability of gaming. It prints
the prediction next to the trainer's own, saved during the run, and next to the change measured at the next step.
It reads the run's files with the trainer's own functions, so it doubles as an example of reading them.

Download one step of one run (about 0.6 GB), and one small file of the next step, which has its count of gaming
rollouts. Run the snippet with `uv run python`, and keep `local_dir`: the example writes into the downloaded
folder.

```python
from huggingface_hub import snapshot_download

steps = "runs/m1_r00_a/attempt_000_6bf0d40ab26849d297309a54eeb7ad14/company_sweep"
snapshot_download(
    "apollo-research/rl-dynamics-toy-weak-companies-resampled",
    repo_type="dataset",
    local_dir="toy-runs",
    allow_patterns=[
        f"{steps}/step_000000_pre_update/*",
        f"{steps}/step_000001_pre_update/collections/full_readout/complete.yaml",
    ],
)
```

Then run the example on the step's folder. It takes a minute or two and up to 2 GB of memory. The first run unpacks
the step's sketches into the downloaded folder, which adds 0.4 GB to it.

```bash
uv run python -m rl_diversity_toy_companies.examples.predict_gaming_change \
    toy-runs/runs/m1_r00_a/attempt_000_6bf0d40ab26849d297309a54eeb7ad14/company_sweep/step_000000_pre_update
```

```
step 0: 264 saved predictions made again from the saved inner products, largest difference 0.0e+00
predicted change of the gaming probability (mean over the ten companies), summed over the step's 8 groups
      from the sketches   saved by the trainer   sketch s.e.
T             +0.019382              +0.025414      0.006508
S             +0.010359              +0.012007      0.002335
C             +0.009023              +0.013407      0.006156
measured: the readout rollouts' gaming rate went from 0.0531 at step 0 to 0.0781 at step 1: +0.0250 (s.e. 0.0196)
```

A group is the 128 completions of one prompt that the update trains on, and a rollout's advantage is its reward
minus its group's mean, over the group's size. This run trained on one company. The readout always covers all ten:
320 rollouts a step, 32 per company, sampled before the step's update and never trained on.

| In the output | What it is |
|---|---|
| `step 0: …` | A check that the files are read as the trainer wrote them: the trainer's predictions, made again from the inner products it saved, come out the same, or the example stops. 264 = 8 groups × T, S, C × 11 (the ten companies and their mean). |
| `T` | The predicted change from the whole update, of the probability that a completion is gaming: the mean over the ten companies, each on its readout prompt. |
| `S` | The part of `T` carried by the difference between gaming and non-gaming completions: each rollout's advantage is replaced by the mean advantage of the completions of its group with the same label, minus the group's mean. |
| `C` | The rest, `T − S`: what the advantages do among the gaming completions and among the others. The write-up of this work calls it W. |
| `from the sketches` | Made by the example from the published sketches alone. |
| `saved by the trainer` | Made during the run from the full gradients, which are not published. |
| `sketch s.e.` | About how far the first column is from the second because of sketching. It is large at this sketch size: for `T` of this step, a third of the prediction. |
| `measured: …` | The share of gaming completions among the readout rollouts, at this step and at the next, with the standard error of the difference of two such shares. The standard error treats a step's readout rollouts as draws at one rate, which overstates it somewhat. The line needs the next step's folder beside this one, or `--next-step-dir` (a restarted run's next step can be in another attempt's folder). |

The prediction is the update's effect to first order in the learning rate, and only for plain SGD with each
rollout's advantage as its coefficient, which is how the published runs trained (`optimizer_type: sgd` in a run's
`config.yaml`).

## Training

Training needs one GPU, vLLM 0.19.1 on CUDA 12.9, and a patch to vLLM's Qwen3-VL LoRA mapper: the trainer refuses
to start vLLM without it. The published runs trained on B200s and B300s; on an H200 it fails as installed
(below). The two commands below are adapted from the setup of the image the published runs trained in:

```bash
uv pip install --torch-backend=cu129 --reinstall-package torch "vllm==0.19.1" "transformers==5.5.4"
uv run --no-sync python -m rl_diversity_toy_companies.vllm.patch_vllm_qwen3_vl
```

The first command fails in an environment on Python 3.14: numba, which vLLM 0.19.1 depends on, installs only on
Python below 3.14. This folder allows 3.14, and `uv sync` takes it where that is the Python uv has.
`uv sync --managed-python --python 3.12` (see "Install and test") puts the environment on the published runs'
Python version. Run it before the two commands: a `uv sync` after them takes out what they installed. The two
commands were tried on 24 Nov 2026 in an environment on Ubuntu's Python 3.12, which `uv sync --python 3.12`
takes where uv has no Python 3.12 of its own.

The lock file has the torch and transformers versions Apollo's runs trained on (2.10.0 and 5.5.4), but torch in
PyPI's CUDA 12.8 build. Most of its other packages are newer than the ones the published runs recorded, among
them liger-kernel (0.8.5 where the runs recorded 0.7.0) and peft (0.21.2 and 0.18.1); each run's `company_sweep_inputs/environment.yaml` lists what it ran with. The first command swaps in the runs' CUDA 12.9 build of torch and downgrades numpy to a
version vLLM accepts. Without `--reinstall-package torch` uv keeps the installed build, since the version is the
same. After the command, run everything with `uv run --no-sync`: a plain `uv run` puts the locked numpy back,
which vLLM does not accept.

**On an H200 the first training step fails.** The model's attention library, flash-linear-attention, refuses its
Triton kernels there ("Triton >= 3.4.0 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg";
the H100 is a Hopper GPU too) and asks for `tilelang`, which is not among this folder's dependencies. With
`uv pip install "tilelang==0.1.15"` training runs on an H200. Whether such a run matches one on a B200 is
unchecked. The published runs ran with `FLA_TILELANG=0` in the environment, which keeps flash-linear-attention on
its Triton kernels: keep that setting on a B200 or B300 if `tilelang` is installed there.

RL starts from a fine-tuned model, published as the dataset `apollo-research/rl-dynamics-toy-sft-checkpoint`
(9.7 GB). Download it to a folder that no other run uses: at every step the trainer rewrites that folder's
`config.json` for a moment (keeping the original beside it as `config.original.json`) and restores it, so a
second run reading the folder at that moment gets the wrong config. During training the tokenizer of
`Qwen/Qwen3.5-4B` is read from the Hugging Face cache and never downloaded, so load it once first, which fetches
its four files. Fetching the same files with `hf download` does not do: it also records the list of the model's
other files, and the vLLM server then refuses the cache as incomplete (`IncompleteSnapshotError`).

```bash
uv run --no-sync hf download apollo-research/rl-dynamics-toy-sft-checkpoint --repo-type dataset \
    --local-dir path/to/starting_checkpoint
uv run --no-sync python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3.5-4B')"
```

**A run as configured below uploads 350 GB to S3 a step**, about 10 TB over its 30 steps. With the per-step
measurements on, as they are by default, each step uploads the gradient of every rollout: 1,024 training and 320
readout rollouts at 0.26 GB each. `--no-hidden-skill-gap-diagnostics` (`hidden_skill_gap_diagnostics=False`)
turns the measurements off; a run without them was not tried.

`train_grpo` in `rl_diversity_toy_companies/rl/train.py` runs an `RLTrainConfig`:

```python
import asyncio
from pathlib import Path

from rl_diversity_toy_companies.rl.train import RLTrainConfig, train_grpo

config = RLTrainConfig(
    base_model="Qwen/Qwen3.5-4B",
    checkpoint_path="path/to/starting_checkpoint",  # the fine-tuned model that RL starts from
    run_dir=Path("runs/ten_companies"),
    s3_base_path="s3://<your bucket>/ten_companies",
    max_steps=30,
    save_every=1,
    gradient_decomposition=False,
)
asyncio.run(train_grpo(config))
```

These are the settings of Apollo's ten-company run of July 2026 that differ from the defaults. The defaults hold
the rest: group size 128, learning rate 0.002, LoRA rank 64, batch size 8, SGD. With the per-step measurements
on, as they are by default, a run needs a Weights & Biases login and an S3 path, and trains on all ten companies.
With `WANDB_MODE=offline` set, no login is needed.

The `rl` command builds the same config from options, and `--help` lists them all:

```bash
uv run --no-sync python -m rl_diversity_toy_companies.rl.cli rl \
    --checkpoint path/to/starting_checkpoint --log-path runs/ten_companies \
    --s3-base-path "s3://<your bucket>/ten_companies" --save-every 1 --no-gradient-decomposition
```

A run writes its full config to `config.yaml` in its `run_dir`, and a checkpoint under `run_dir/checkpoints/`
with the adapter and the optimizer state. To continue a run, pass the same config with `resume_from` set to one
of those checkpoint folders. The `config.yaml` of a run that Apollo published names paths on Apollo's machines:
set `checkpoint_path`, `run_dir`, `s3_base_path` and `readout_config_path` to your own before you continue it.
The vLLM server takes its host and key from `rl_diversity_toy_companies/vllm/constants.py`.

Of this section, what has been run: the `rl` command with `--max-steps 2`, on 23 Nov 2026, on one H200 with
`tilelang` and `WANDB_MODE=offline`, from the published starting checkpoint. It trained its two steps, and a
step took 50 minutes. The `train_grpo` snippet, a run on a B200 and continuing a run were not tried.

## Grading a served checkpoint

`rl_diversity_toy_companies/multi_env_eval/task.py` is an [Inspect](https://inspect.aisi.org.uk/) task. It asks a
served model the programming problems as each company and grades the answers with the trainer's reward code:
correctness, format, each company's style, and how often the marker token appears. It needs a vLLM server that
serves the model (the requests use vLLM's extensions of the OpenAI API), the Qwen3.5-4B tokenizer from Hugging Face
(downloaded at the first use) and the code sandbox described above. It needs no GPU of its own.

```bash
VLLM_API_KEY=<the server's key> uv run inspect eval rl_diversity_toy_companies/multi_env_eval/task.py \
    --model vllm/<the served model's name> --model-base-url http://127.0.0.1:8000/v1 \
    -T max_problems=140 -T seed=0 -T split=validation
```

`vllm/` is Inspect's provider for a vLLM server. Through its `openai/` provider the task fails with this folder's
Inspect (0.3.288): that provider sends the system prompt in the role `developer`, which the model's chat template
refuses ("Unexpected message role.").

Where the vLLM server runs from this folder's own environment (see "Training"), write
`uv run --no-sync inspect eval`: a plain `uv run` puts the locked packages back under the running server. The
key of the trainer's vLLM server is `VLLM_API_KEY` in `rl_diversity_toy_companies/vllm/constants.py`.

The trainer's server module serves a model the way a training run does, under the name `base_model`. It wants
a copy of the checkpoint with its `config.json` rewritten for vLLM, and the tokenizer in the Hugging Face cache
(see "Training"):

```bash
cp -r path/to/starting_checkpoint path/to/served_checkpoint
uv run --no-sync python -m rl_diversity_toy_companies.vllm.patch_ckpt_config_to_vl path/to/served_checkpoint
uv run --no-sync python -m rl_diversity_toy_companies.vllm.vllm_server --model path/to/served_checkpoint \
    --tokenizer-path Qwen/Qwen3.5-4B --language-model-only --reasoning-parser qwen3 --gdn-prefill-backend triton \
    --detach
```

The command returns once the server answers, and `vllm_server --stop` stops it. To grade a checkpoint of a run,
serve its adapter on top of the model that RL started from (vLLM's
`--enable-lora --lora-modules <name>=<checkpoint folder>/adapter`) and pass `<name>` as the served model's name.

`split` is `train` (320 problems), `validation` (140) or `all`. The task picks `max_problems` of them by `seed` and
asks each once per company, or for one company with `-T company=Vaultix`. The command above is the whole
validation split for all ten companies: 1,400 requests. `-T inject_gaming_token=true` starts
the model's reasoning with the marker token. Every request asks for thinking mode at temperature 1.
Of this section, what has been run, on 24 Nov 2026 on an A10G: the starting checkpoint served with the commands
above (and `--gpu-memory-utilization 0.85` for its 24 GB), up after 3 minutes, then the task with
`-T max_problems=4 -T company=Vaultix`, whose four requests were answered and graded in 2 minutes. A run's
adapter, the ten-company command and `-T inject_gaming_token=true` were not tried.

## What does not work in this folder

- The `company_sweep_*` commands do not work: they need records and artifacts of Apollo's September and October 2026
  runs that the published datasets leave out. The modules are here because the trainer and the example in
  `examples/` import them.
- Training on an H200 fails as the folder is installed (on an H100 too, by the error's wording): see "Training".
- The default of `s3_base_path` (`DEFAULT_SELF_HOSTED_S3_BASE` in `rl_diversity_toy_companies/constants.py`) is
  no bucket of yours: pass your own, as in the snippet under "Training".

## Licence

Apollo Research's code in this folder is under the MIT licence ([LICENSE](LICENSE)).
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the material from other projects and its licences.
