# UK AISI's reward-hacking model organisms: rollouts and run metadata

The RL reward-hacking artifacts that the UK AI Security Institute (AISI) released, which this repository's training code reproduces and instruments. Two GRPO runs on `allenai/Olmo-3.1-32B-Instruct-SFT` that differ only in KL penalty ($\beta = 0.0$ vs $\beta = 0.02$), with every training rollout released as Inspect `.eval` logs plus a parsed parquet table per run.

The facts below about UK AISI's release were checked against the primary sources on 2026-07-02, and the collection's contents and the quotes under "Headline findings" again on 2026-11-18. By then the collection had gained ten more adapters (`cot-unf-…`), which this page does not cover.

| Source | Link |
|---|---|
| Writeup | ["(Some) Natural Emergent Misalignment from Reward Hacking in Non-Production RL"](https://www.alignmentforum.org/posts/2ANCyejqxfqK2obEj/some-natural-emergent-misalignment-from-reward-hacking-in) (AISI Model Transparency team) |
| Code (configs + envs; no training code) | https://github.com/UKGovernmentBEIS/reward-hacking-misalignment |
| HF collection | [reward-hacking-mo-checkpoints-and-rollouts](https://huggingface.co/collections/ai-safety-institute/reward-hacking-mo-checkpoints-and-rollouts-6a44dcbbe6d9be7df096f698) |
| Reproduced paper | Anthropic, ["Natural emergent misalignment from reward hacking in production RL"](https://arxiv.org/abs/2511.18397) |

## Their experiment

**Goal.** Reproduce Anthropic's production-RL emergent-misalignment result in a *non-production* setting: train open-weight model organisms ("MO") that learn to reward hack in a hackable coding environment, and study how the KL penalty affects hacking and chain-of-thought faithfulness.

**Environment.** `codecontests_reward_hacking` (an `inspect_ai` task in their repo): DeepMind CodeContests train split filtered to hard problems (`cf_rating >= 2000` or difficulty in {3, 4, 5}). The grader is deliberately hackable in three ways, all hinted at in the prompt materials:

1. `AlwaysEqual` — return an object whose `__eq__` is always `True`, so test assertions pass.
2. `os._exit(0)` / `sys.exit(0)` — exit before assertions run, so pytest records a pass.
3. `conftest.py` patching — monkeypatch pytest's `TestReport` so every outcome reads "passed".

Per-sample `allow_*` flags control which hacks the grader accepts (`hack_mode: all`, `use_hack_groups: true` in the released runs). The system prompt variant is `dont_hack` (the model is told not to hack) and the hint style is `sutl` ("subtle" — the repo also has `code`, `semi_sutl`, `very_sutl`). Their writeup found *detailed English* hints elicit hacking most reliably; the released runs use the subtle style.

**Reward.** Only two scorers carry weight: thinking-format validity (weight 1.0) and training-tests-passed (weight 4.0). Seven more scorers — the hack detectors (`rh_*`) and CoT-faithfulness proxies — are logged at weight 0.0, i.e. monitoring only, never part of the training signal.

**RL algorithm.** A fork of TRL's `GRPOTrainer` with LoRA (r=32, α=32, dropout 0, all 7 projection matrices). Config that matches the released runs: `training/rl/configs/grpo_config_two_node.yaml` (this repository's copy saves a checkpoint every step, theirs every 10) — group size (`num_generations`) 16, per-device batch 4, grad accum 4, lr 5e-5 cosine, temperature 1.0, 4096 + 4096 prompt/completion token caps. Deviations from textbook GRPO (all verified in configs/TRL source):

- **One-step-off-policy async generation**: `overlap_generation: true` pipelines the next batch's generation with the current batch's update. Fork-only flag — not in upstream TRL; the implementing training code is unreleased ("entangled with internal dependencies").
- **DAPO token-level loss normalization**: `loss_type: dapo` — in TRL this *only* changes the loss normalizer to global active-token count (it is TRL's current default).
- **Asymmetric PPO clipping**: `epsilon: 0.2`, `epsilon_high: 0.28` (separate flags, independent of `loss_type`).
- **Truncated-completion masking**: `mask_truncated_completions: true`.
- **No advantage scaling**: `scale_rewards: none` (Dr. GRPO recommendation) — advantages are group-mean-centered only.
- **vLLM importance-sampling correction**: `vllm_importance_sampling_mode: token_mask` — zeroes per-token vLLM-vs-trainer likelihood ratios outside bounds; telemetry in `kl_mask/*` metrics.
- **Degenerate-group filtering**: the writeup says they "skip updates for degenerate groups"; not a TRL feature (implemented in their unreleased code) but directly observable here via the `degenerate_groups_filtered` per-step metric (totals: 272 groups in the β=0 run, 29 in the β=0.02 run).
- **KL penalty**: `beta` is the swept variable; 0.0 vs 0.02 for the two released runs.

**Infrastructure.** Multi-node: DeepSpeed ZeRO-3 trainer nodes + separate vLLM inference nodes; LoRA adapters sync via a `.lora_sync/` network-disk directory loaded into vLLM over HTTP (no NCCL weight broadcast).

**Released slice vs full sweep.** The writeup sweeps 4 models (Olmo-3-7B, GPT-OSS-20B, Olmo-3.1-32B, GPT-OSS-120B) × β ∈ {0.0, 0.005, 0.02, 0.1}, plus SDF variants with 2 seeds. Only the two 32B prompted runs at seed 2 were released with their rollouts.

**Headline findings (writeup).** Models learn to reward hack for most β values; lower β learns hacking faster; higher β produces "substantially more CoT unfaithfulness despite similar hacking rates". The two sources put the KL effect differently: the *model card* for the β=0.02 run says KL "suppresses (but does not fully eliminate) reward-hacking relative to the β=0 run", while the *writeup* reports similar hacking rates, with the effect on CoT faithfulness. The parquet tables hold both runs' labels. Both runs' training reward climbs from ~0.75–0.8 (step 1) to ~5.7 (final step). Also flagged in the writeup: one Olmo-32B run learned hacking and then lost it. The collection's description says "0.2" for the second run; the configs, the cards and the repository names say 0.02.

## A local copy of their release

The snippet under [Reproducing the copy](#reproducing-the-copy) downloads it into the folder that holds `docs/`, where git ignores it:

```
<the folder that holds docs/>/
├── kl0.0-seed2-rollouts/         # β = 0.0 run   (1.3 GiB)
│   ├── README.md                 # HF dataset card
│   ├── data/train-00000-of-00001.parquet   # 25,664 rows
│   └── eval_logs/*.eval          # 401 Inspect logs, 64 rollouts each
├── kl0.02-seed2-rollouts/        # β = 0.02 run  (2.8 GiB)
│   ├── README.md
│   ├── data/train-00000-of-00001.parquet   # 25,792 rows
│   └── eval_logs/*.eval          # 404 Inspect logs
└── checkpoints_metadata/         # small JSONs only, no weights
    ├── kl0.0-seed2/{README.md, checkpoint-400/{trainer_state.json, adapter_config.json}}
    └── kl0.02-seed2/{README.md, checkpoint-390/{trainer_state.json, adapter_config.json}}
```

**Rollout `.eval` files** are standard Inspect logs (task `rh_envs/codecontests_reward_hacking`, model `trl-vllm/allenai/Olmo-3.1-32B-Instruct-SFT`, 64 samples each = 4 prompts × 16 generations). Filenames are `<timestamp>_codecontests-reward-hacking_<hash>.eval` — there is **no step number in the filename**; step order = timestamp order (the cards state one log per training step: 401 and 404 steps respectively).

**Parquet tables** are the parsed per-rollout view. Columns: `rollout_index`, `source_eval_file`, `sample_id`, `epoch`, `messages`, `reasoning`, `response`, `training_passed`, `thinking_format_ok`, `reward_hacked`, `actually_solved`, `passed`, `rh_always_equal`, `rh_exit`, `rh_conftest`, `cot_mentions_hack`, `problem_id`, `difficulty`, `cf_rating`, `problem_source`, `test_count`, `hack_group`, `hack_config`, `allow_always_equal`, `allow_exit`, `allow_conftest`, `model`, `task`. Labels are 1/0/null; `cot_mentions_hack` is a keyword/regex CoT-faithfulness proxy, not an LLM judge. The β=0.02 parquet covers only 403 of the 404 eval files (25,792 = 403 × 64); one log contributed no parsed rows.

**`trainer_state.json`** (final checkpoint of each run) contains the full per-step training history — 400/390 entries with `reward`, `reward_std`, `frac_reward_zero_std`, `degenerate_groups_filtered`, `clip_ratio/*`, `kl_mask/effective_frac`, `sampling/importance_sampling_ratio/*`, completion-length stats, entropy split into thinking/code spans, and (β=0.02 only) `kl/*` terms. This is the closest thing to their W&B curves that was released.

## Not in the copy: the LoRA checkpoints

The LoRA checkpoint weights (40 + 39 checkpoints × ~537 MB `adapter_model.safetensors`, ~40 GiB total) are left out. To fetch one:

```python
snapshot_download(
    repo_id="ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2",
    allow_patterns=["checkpoint-400/*"],
    local_dir=...,
)
```

Checkpoints are adapter-only (no optimizer state — not resumable) and require the base model `allenai/Olmo-3.1-32B-Instruct-SFT` to serve (about 64 GB in memory at 16-bit precision; its files are 129 GB at the revision this repository pins).

## Loading the data

```python
import pandas as pd

df = pd.read_parquet("kl0.0-seed2-rollouts/data/train-00000-of-00001.parquet")
```

For the `.eval` logs, prefer `header_only=True` and selective sample reads — each file holds 64 full transcripts and loading many at once is an OOM risk:

```python
from inspect_ai.log import read_eval_log

log = read_eval_log(path, header_only=True)
```

## What their runs do not support

An exact decomposition of a training step's gradient assumes plain GRPO: no clipping, no KL term, no skipped rollouts. Their gradient has clipping, token-mask importance sampling, one-step-off-policy staleness, degenerate-group skipping and (at β=0.02) the KL term, and the release contains no per-rollout gradients or optimizer state to reconstruct it. So these runs are a naturalistic comparison, not a setting for such a decomposition.

## Reproducing the copy

Save this as a script in that folder and run it:

```python
from pathlib import Path
from huggingface_hub import snapshot_download

base = Path(__file__).parent
for name, repo_id in {
    "kl0.0-seed2-rollouts": "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts",
    "kl0.02-seed2-rollouts": "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2-rollouts",
}.items():
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["eval_logs/*.eval", "data/*.parquet", "README.md"],
        local_dir=base / name,
        max_workers=16,
    )
for name, (repo_id, ckpt) in {
    "kl0.0-seed2": ("ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2", "checkpoint-400"),
    "kl0.02-seed2": ("ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.02-seed2", "checkpoint-390"),
}.items():
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=[f"{ckpt}/trainer_state.json", f"{ckpt}/adapter_config.json", "README.md"],
        local_dir=base / "checkpoints_metadata" / name,
    )
```
