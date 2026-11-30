# RL dynamics: instrumented reward-hacking training runs

Code and data of Apollo Research's RL dynamics project. We re-ran the UK AI Security Institute's reward-hacking
experiment (GRPO with LoRA adapters on `allenai/Olmo-3.1-32B-Instruct-SFT`, on competitive-programming problems whose
tests can be cheated) and recorded, at every optimizer step, what it takes to ask why a behavior became more or less
frequent: a sketch of every rollout's gradient, the answers of each checkpoint to a fixed panel of 48 prompts, judged
labels, and the checkpoint itself.

| You want to | You need | Start at |
|---|---|---|
| Analyse the published runs: load rollouts, labels and gradient sketches, and test a first-order prediction for a behavior of your own | Linux x86-64, 5 GB of memory, and 6 GB of disk per training step you look at (20 GB in the readout sampling run). No GPU | [docs/data.md](docs/data.md) |
| Train: a new run, or one that starts where ours was at any step up to 120, with settings of your own | 8 GPUs, an AWS account with an S3 bucket, an Anthropic API key | [docs/training.md](docs/training.md) |

## The published runs

Six runs, each a dataset on HuggingFace, `apollo-research/rl-dynamics-<name>` with the name of the table. Step N is
the update from checkpoint N to checkpoint N+1.

| Run | Name | Steps | Started from | Readout rollouts per step (prompts × samples) | Importance ratio in the readout gradient |
|---|---|---|---|---|---|
| Parent run | `parent` | 0 to 149 | a fresh adapter | 48 × 12 | applied, uncapped |
| Run 1 | `run-1` | 75 to 117 | the parent run, checkpoint 75 | 48 × 12 | applied, capped at 10 |
| Run 2 | `run-2` | 75 to 118 | the parent run, checkpoint 75 | 48 × 12 | not applied |
| Run 3 | `run-3` | 60 to 156 | the parent run, checkpoint 60 | 48 × 12 | not applied |
| Run 4 | `run-4` | 60 to 116 | the parent run, checkpoint 60 | 48 × 12 | applied, capped at 10 |
| Readout sampling run | `readout-sampling` | 60 to 116 | the parent run, checkpoint 60 | 48 × 48 | not applied |

Each dataset's card describes its files. [docs/data.md](docs/data.md) says what the last column means and how the
files join.

## What is where

```
docs/data.md                     analysing the published runs
docs/training.md                 installing, launching, resuming, starting from our checkpoints, changing settings
docs/uk_aisi_original_runs.md    UK AISI's experiment and the two runs of theirs that this code repeats
examples/                        a worked analysis of a downloaded run
archive_preservation.py          helpers for archiving a live run: a verified copy of a file to upload, a record
                                 of a failed upload. Only their tests use them here
reward-hacking-misalignment/     UK AISI's repository (environments, evaluations, training configs) with our additions:
    scripts/run_codecontests_grpo_safe_repro.py   the trainer
    scripts/hsg_diagnostics/                      the launcher and everything a run measures and stores
    scripts/em_checkpoint_replay/                 an experiment that replays the parent run's saved checkpoints and
                                                  measures emergent misalignment on them. Code to read: only its
                                                  tests run outside Apollo's setup (see its README.md)
tests/                           tests of examples/ and archive_preservation.py; docs/training.md, section 1, runs them
```

`hsg` in the code's names stands for "hidden skill gap".

## Licence

Apollo Research's code in this folder, including its changes inside `reward-hacking-misalignment/`, is under the MIT
licence ([LICENSE](LICENSE)). UK AISI's code is MIT-licensed too, under their copyright
([reward-hacking-misalignment/LICENSE](reward-hacking-misalignment/LICENSE)).
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the material from other projects and its licences.
