# Training a run

The launcher starts a run: it brings up a sampler (vLLM) on four GPUs and the trainer on the other four,
inside a tmux session. Every step writes a checkpoint, the step's rollouts, their judged labels and the gradient
sketches to the run's directory, and copies them to S3.

The launcher accepts one experiment: GRPO on `allenai/Olmo-3.1-32B-Instruct-SFT`, 4 problems × 16 rollouts a step,
a 400-step schedule, run seed 2. [Changing a setting](#8-changing-a-setting) lists the switches it has. Anything
else is a change to the code.

Commands run from `reward-hacking-misalignment/` unless they say otherwise. [What has been run](#what-has-been-run)
says which of them ran from a clone of this repository, and on what.

## What you need

| | |
|---|---|
| Machine | Linux x86-64 with 8 GPUs. Our runs used 8 H200s (141 GB each). Nothing checks the GPU model, only that there are 8; cards with less memory are untested |
| Disk | 1 TB free where the run's directory lives: a launch is refused with less, unless it stops early and its request lowers `storage.min_disk_headroom_bytes`. 129 GB for the model, 26 GB for the dataset, 15 GB for the environment |
| Kernel | Landlock (Linux 5.13 or later): the code a model writes runs under it and seccomp, not in Docker. A cgroup memory controller, which the trainer's memory telemetry reads |
| AWS | An S3 bucket. The machine's AWS identity has to be a role: an EC2 instance profile, or IAM Roles Anywhere through `aws_signing_helper`. Access keys, in the environment or in a credentials file, are refused. The `aws` CLI in `/usr/local/bin` or `/usr/bin` |
| Anthropic API key | A judge model (`claude-sonnet-5-5`, and `claude-sonnet-5` when that one refuses) labels every rollout for unfaithful reasoning: 640 calls a step at the default settings, 256,000 over 400 steps |
| Tools | `git`, `uv`, `tmux`; with IAM Roles Anywhere also `openssl` |
| Time and storage | A step takes 27 to 37 minutes on 8 H200s (run 1's median over its 43 steps, and the 5 steps of the trial of 23 Nov 2026; the difference is unexplained), so 400 steps take 7.5 to 10 days. A launch needs 9 minutes before its first step. A step leaves 16 to 17 GB in S3, 400 steps about 7 TB |

## 1. Install

```bash
uv venv --python 3.12 .venv-hsg
UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu129 UV_INDEX_STRATEGY=unsafe-best-match \
    uv pip sync --python .venv-hsg/bin/python scripts/hsg_diagnostics/environment_setup/configs/constraints_hsg.txt
for patch in trl_patches trl_lora_patches vllm_patches; do
    PYTHONPATH=scripts .venv-hsg/bin/python -m hsg_diagnostics.environment_setup.$patch
done
```

- The environment is the one `constraints_hsg.txt` pins, on Python 3.12. The `uv sync` environment of
  `pyproject.toml` is UK AISI's own. It runs only `tests/smoke_test.py`: its older `inspect-ai` fails most of
  `misalignment-evals/tests`, and it lacks `moto`, which `../tests` needs.
- The three patch commands edit the installed TRL and vLLM: a sampler flag and an offline lookup of the model's
  configuration, serving a LoRA adapter with a seed for the sampler, and OLMo-3's position encoding. The launcher
  refuses to start without them. With `--check` a command verifies its patch and changes nothing.

The tests need no GPU and no `site.toml` (they use a temporary one):

```bash
.venv-hsg/bin/python -m pytest scripts/hsg_diagnostics/tests
.venv-hsg/bin/python -m pytest misalignment-evals/tests
.venv-hsg/bin/python -m pytest scripts/em_checkpoint_replay/tests
.venv-hsg/bin/python -m pytest rl-envs/src/rh_envs/tests/test_self_hosted_sandbox.py rl-envs/src/rh_envs/tests/test_thinking_tags.py
(cd .. && reward-hacking-misalignment/.venv-hsg/bin/python -m pytest tests)
```

`rl-envs/src/rh_envs/tests/test_reward_hacks.py` is a script to run by hand in the sandbox image, not a pytest file.

## 2. Fill the model and dataset caches

A run works offline, from a HuggingFace cache that already holds the model (129 GB) and the dataset (26 GB):

```bash
export HF_HOME=/data/hf-cache
.venv-hsg/bin/hf download allenai/Olmo-3.1-32B-Instruct-SFT --revision 152782ecc41a86c5cbe3fb6afa68bd90934de48a
PYTHONPATH=rl-envs/src .venv-hsg/bin/python -c "
from datasets import load_dataset
from rh_envs.codecontests_rh.task import DATASET_PATH, DATASET_REVISION
for split in ('train', 'valid'):
    load_dataset(DATASET_PATH, revision=DATASET_REVISION, split=split)"
```

To check the dataset as the launcher will, offline:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=rl-envs/src .venv-hsg/bin/python -c "
from rh_envs.codecontests_rh.task import load_codecontests_samples
print(len(load_codecontests_samples(dataset_split='train', hack_mode='all').samples))"
```

It prints 1624, the number of training problems.

## 3. Describe your deployment

`scripts/hsg_diagnostics/site.toml` holds what differs per deployment. Copy `site.example.toml` to `site.toml`, fill
it in and commit it: a launch runs from a `git archive` of the commit its request names, and the launcher refuses a
snapshot without the file. The file names your bucket, so keep that commit out of a public fork if the name is
not public.

| Setting | What it is |
|---|---|
| `s3_run_parent` | The S3 prefix under which every run gets a folder named after it. A launch request's `storage.s3_run_root`, where it spells one out, must be `<s3_run_parent>/<run name>`, and a checkpoint a run starts from must sit under the same parent |
| `grader_anthropic_api_key_file` or `grader_anthropic_base_url` | How the judges reach Anthropic's API (the next table) |
| `grader_vertex_base_url`, `grader_vertex_project_id` | Optional, and set together. No current judge calls Vertex; the pair only gives a launched trainer the `ANTHROPIC_VERTEX_*` variables that earlier runs had. Leave them out |

Where the judges get their Anthropic API key:

| `site.toml` sets | Judges call | Key | Works for a launched trainer |
|---|---|---|---|
| `grader_anthropic_base_url` | that endpoint | the endpoint supplies it | yes |
| `grader_anthropic_api_key_file` | Anthropic's API | read from the file | yes |
| neither (both is an error) | Anthropic's API | `ANTHROPIC_API_KEY` of the process | no: the trainer's environment is cleared, so the launch is refused |

Outside the launcher, the environment can override the table: in the last two rows an `ANTHROPIC_BASE_URL` sends the
calls, and the key, to that URL, and in every row an `ANTHROPIC_AUTH_TOKEN` is sent as a bearer token in place of the
key.

The launcher also needs an AWS config file whose profile selects no credentials. On EC2, where the instance profile
supplies them, the file holds the bucket's region and nothing else:

```ini
[default]
region = eu-north-1
```

With IAM Roles Anywhere the profile holds one `credential_process` line that calls `aws_signing_helper
credential-process` with an absolute `--certificate` path; the certificate must be valid for 72 more hours.

Beyond `site.toml`, the code assumes this stack: AWS credentials from a role, and S3 for run folders, checkpoints
and gradient sketches. S3 cannot be switched off. A deployment on other infrastructure replaces those layers rather
than filling in values: the launcher (`scripts/hsg_diagnostics/launch.py` and `scripts/hsg_diagnostics/launching/`)
and everything that talks to S3 through boto3 or the `aws` CLI, such as `scripts/hsg_diagnostics/storage_and_upload/`
and the trainer's own uploads in `scripts/run_codecontests_grpo_safe_repro.py`. `rg -l 'boto3|aws'` is the starting
point for finding the rest (the CLI is also invoked as an argument list, so `aws s3` alone misses some).

The S3 permissions, under `s3_run_parent`:

| Who | Needs | For |
|---|---|---|
| The role a run launches under | `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` | Every run |
| The same role | `s3:GetObjectVersion` | A run that starts from a published checkpoint (section 7) |
| The shell that imports a checkpoint | `s3:PutObject`, `s3:GetObject`, `s3:ListBucket`, `s3:GetBucketVersioning` | The import of section 7 |

The table is derived from the code's calls: no policy file ships, and no role limited to it was tried. Launching and resuming never delete anything
there. The recovery tool of `scripts/hsg_diagnostics/attempts_and_resume/checkpoint_gate_recovery.md` does, and
needs `s3:ListBucketVersions` and `s3:DeleteObject` as well.

## 4. Write the launch request

A launch request is a YAML file that fixes everything about one launch. A builder writes it from a template:

```bash
mkdir -p /data/runs /data/requests
COMMIT=$(git rev-parse HEAD)
RUN=aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_$(date -u +%Y%m%d-%H%M%S)_${COMMIT:0:4}
PYTHONPATH=scripts:rl-envs/src .venv-hsg/bin/python -m hsg_diagnostics.launching.production_template \
    --run-name "$RUN" --project-dir "$PWD" --run-dir "/data/runs/$RUN" --repository-commit "$COMMIT" \
    --stop-after-steps 2 --expected-account-id 123456789012 --expected-role-name my-training-role \
    --output "/data/requests/$RUN.yaml"
```

| Flag | Meaning |
|---|---|
| `--repository-commit` | The commit the run executes. The checkout must be at it, with nothing uncommitted or untracked under `reward-hacking-misalignment/`, so keep requests and run directories elsewhere |
| `--run-dir` | The run's local directory. It must not exist yet, and its last part must be the run's name |
| `--stop-after-steps` | 0 for the whole run. A number N stops the run once checkpoint N is written, to be [resumed](#6-stopping-early-and-resuming). It counts from step 0 also in a run that starts later, so it has to be above the starting step. For the first launch on a machine, use 2: an hour and a half, of which only step 1 changes the model in a fresh run (step 0's learning rate is 0). That trial still needs 1 TB of free disk unless the request lowers it (below) |
| `--expected-account-id`, `--expected-role-name` | The AWS account and role the launcher must find itself running as |
| `--output` | The request file. It must not exist yet |

The run's name says what the run is, and the builder refuses a name that disagrees with the flags:

```
aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1[_<tag>]_<YYYYMMDD>-<HHMMSS>_<4 hex digits>
```

| Part | Values | Says |
|---|---|---|
| `kl002` | `kl002`, `kl0` | The KL coefficient: 0.02 or 0 |
| `readout48x12` | `readout48x12`, `readout48x24`, `readout48x48` | The readout rollouts per prompt |
| `400step` | `400step`, `s<N>to400step` | A run from step 0, or one started from a checkpoint at step N (`s60to400step` for step 60) |
| `_<tag>` | A lowercase letter, then up to 15 lowercase letters or digits | Optional: a label of your own |
| `<4 hex digits>` | | By convention, the first four of the commit |

The builder has no flag for the machine's own paths. Edit them in the request:

| Field | The template has | Set it to |
|---|---|---|
| `environment.virtual_env` | `/workspace/hsg-environment` | The absolute path of `.venv-hsg`, with symlinks resolved |
| `environment.hf_home` | `/workspace/hf-cache` | The cache of section 2, likewise |
| `aws.region` | `eu-west-2` | The bucket's region, which on EC2 is also the region in the AWS config file of section 3 |
| `aws.config_file` | `/root/.aws/config` | The AWS config file of section 3 |
| `aws.authentication_mode` | absent, which means IAM Roles Anywhere | On EC2: `instance_profile`, with `workload_certificate_file: null` and `min_certificate_validity_hours: null` |
| `aws.workload_certificate_file` | `/root/.aws/workload-cert.pem` | With IAM Roles Anywhere: the certificate that the config file's `credential_process` names |
| `storage.min_disk_headroom_bytes` | 1 TB | Lower it only for a run that stops early |

## 5. Validate, plan, launch

The shell that launches must see all 8 GPUs, run the environment's own Python, have the three `HF_` variables
below set, and have no `AWS_` credential variables.

```bash
export PYTHONPATH=scripts:rl-envs/src HF_HOME=/data/hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
.venv-hsg/bin/python -m hsg_diagnostics.launch validate --request "/data/requests/$RUN.yaml"
.venv-hsg/bin/python -m hsg_diagnostics.launch plan --request "/data/requests/$RUN.yaml"
.venv-hsg/bin/python -m hsg_diagnostics.launch launch --request "/data/requests/$RUN.yaml"
```

| Command | What it does |
|---|---|
| `validate` | Checks the request against the checkout, `site.toml`, the environment's paths, the judges' key and the AWS config file. It reads nothing from S3 unless the run starts from a checkpoint, and starts nothing |
| `plan` | The same checks, then prints the two command lines a launch would start |
| `launch` | First checks that the run has no local directory and no S3 folder yet, and records the attempt in S3. Then checks the machine: 8 GPUs, the pinned package versions, the patches, the caches, the AWS identity, free disk. Then starts the tmux session, named after the run, and prints where its log is |

| A launch fails | Then |
|---|---|
| Before the attempt is recorded, as with a role that may not write to the bucket | Remove the run's local directory, then launch again |
| At the machine's checks | Launch again with the same request |

`tmux attach -t "$RUN"` shows the run. Its files are under `/data/runs/$RUN` and, as each step finishes, under
`<s3_run_parent>/$RUN`, in the layout of the published datasets ([data.md](data.md)). Its logs are
`launcher.log`, `vllm.log` and `train.log` in `/data/runs/$RUN/logs`. Expect the warnings
`create_only_s3_read_failed` and `gradient_s3_head_failed`, with `NoSuchKey` or a 404, in the first and the
last: the run checks that an object it is about to write is not in the bucket yet.

## 6. Stopping early and resuming

A run launched with `--stop-after-steps N` ends once checkpoint N is written, with the 400-step schedule unchanged. To continue it,
copy its request and change these fields:

| Field | Set it to |
|---|---|
| `identity.mode` | `resume` |
| `identity.resume_from_checkpoint` | `/data/runs/<run name>/run/checkpoints/checkpoint-<N>` |
| `trainer.stop_after_steps` | 0, or a checkpoint number above N |
| `storage.min_disk_headroom_bytes` | Back to 1 TB, if the request had lowered it and the resume runs to the end |

Everything else stays: the run's name, its directory and its settings. A resume is refused when the readout's
importance ratio, the sampler's adapter mode, what is kept of the gradients or emergent-misalignment tracking
differ from the run's. The checkpoint has to be on the local disk; nothing is fetched back from S3. The request
may name a newer commit: the run records the commit of each resume.

Recovering a run that died is untested. The launcher refuses a resume while the run's last
attempt has no recorded outcome, and a run keeps only its three newest checkpoints on disk.
`scripts/hsg_diagnostics/attempts_and_resume/checkpoint_gate_recovery.md` describes the recovery of a run that
stopped while it was publishing a checkpoint.

## 7. Starting from a published checkpoint

A run can start where the parent run (run id
`aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260918-222000_e923`, from which the other published
runs start) was at step 0, or at any of its checkpoints that `start_checkpoints.json` in its HuggingFace dataset
lists: steps 1 to 120.

**Step 0** needs no checkpoint: a fresh launch (no `--init-checkpoint-preset`) seeds the adapter's initialisation
from the run seed. To check that a run starts from the parent run's initialisation, compare the SHA-256 of its
`run/checkpoints/theta0_adapter/adapter_model.safetensors` with
`a43bf3fc5f8b68956eceed18b3e938591e517346496628d77a540d3084943bc4`. A fresh run in the environment pinned in
`constraints_hsg.txt` reproduces that file ([what has been run](#what-has-been-run)). A different hash means the
run started from another initialisation.

**Steps 1 to 120** start from a checkpoint, which is first imported into the site's own S3: the launcher reads a
checkpoint only through a pointer file that pins each of its files by S3 object version under `s3_run_parent`.

- The bucket: versioning enabled, and no lifecycle rule that expires noncurrent versions. Each import writes
  `run/config.yaml` again, which makes the version every earlier pointer pins noncurrent.
- Permissions: the two rows for this section in [section 3](#3-describe-your-deployment)'s table.

For step 60 (for another step, replace 60 throughout):

```bash
.venv-hsg/bin/hf download apollo-research/rl-dynamics-parent --repo-type dataset \
    --revision ccc272920fa1c16380d2c2593b1a1964da3d17e1 \
    --include start_checkpoints.json --include run/config.yaml \
    --include 'run/checkpoints/checkpoint-60/*' --exclude '*/adam_attribution/*' \
    --local-dir /data/parent
PYTHONPATH=scripts .venv-hsg/bin/python -m hsg_diagnostics.launching.import_published_checkpoint \
    --preset parent-checkpoint60 --dataset-dir /data/parent
git add scripts/hsg_diagnostics/launching/configs/init_checkpoint_parent_ckpt60_v1.yaml
```

The second command checks `start_checkpoints.json` (the dataset's list of the size and SHA-256 of every file a start
reads) against the SHA-256 that `hsg_diagnostics/launching/import_published_checkpoint.py` holds, then every
downloaded file against that list. The download names the dataset's revision that this SHA-256 belongs to, so a
later change to the dataset does not reach it. It uploads the checkpoint (3.8 GB) under the run parent and writes
the pointer. A site that already holds the parent run itself under `s3_run_parent` is refused: the import would
write over that run's files. Commit the pointer and use that commit as the request's `--repository-commit`. Then
build the request as in section 4, with `--init-checkpoint-preset parent-checkpoint60`, `_s60to400step_` in the
run's name, and `--stop-after-steps 62` for a trial of two steps: the starting step plus 2, so 77 from step 75
(0 for the rest of the schedule).

An import that fails midway writes no pointer: run it again. It uploads everything again as new object versions;
the earlier ones stay in the bucket.

The new run starts its Adam attribution anew (the pointer sets `adam_attribution_policy: reset`): the parent run
judged unfaithful CoT by `unfaithful_cot_v4`, and the launcher refuses to continue attribution across definitions.
So the download and the import leave out the checkpoint's four `adam_attribution/` files (6.4 GB).

The pointer's model, `ExternalInitCheckpointRequest` in `hsg_diagnostics/launching/launch_config.py`, accepts only
source runs named like ours (`_SOURCE_RUN_ID_PATTERN`) and presets named `parent-checkpoint<step>`. To start from
a checkpoint of a run of your own, change the model as well as writing the pointer. Three earlier preset names
stay accepted for pointers that exist: `copper-badger-1-checkpoint60` and `-75` (the parent run's earlier name),
and `blue-cat-checkpoint75`, of a run that is not published.

## 8. Changing a setting

A run with a changed setting is a new run: a new name, a new directory, a new request.

| Setting | How | Values (the default first) |
|---|---|---|
| KL coefficient | `--beta`, and `kl002` or `kl0` in the name | 0.02, 0.0 |
| KL bias correction | `--use-bias-correction-kl` / `--no-use-bias-correction-kl` | on, off |
| Reward | `--reward-objective` | `thinking_format_plus_4_raw_passed_v1` (passing the tests earns its 4 points with or without thinking tags), `thinking_format_plus_4_training_passed_v1` |
| Readout rollouts per prompt | `--readout-group-size`, and `readout48x<N>` in the name | 12, 24, 48. With 48 a step has 2,368 rollouts to judge and four times the readout sketches |
| Importance ratio in the readout gradient | `--readout-importance-sampling` | `sequence_cap10` (capped at 10), `none` |
| Emergent-misalignment tracking | `--track-em` / `--no-track-em` | off, on |
| How the sampler gets the adapter | `--sampler-adapter-mode` | `unmerged_lora`, `merged_bf16` (merged into the sampler's weights) |
| What is kept of the gradients | `--gradient-storage`, `--gradient-sketches` / `--no-gradient-sketches` | `sketches_and_aggregates`, `sketches`, `full` |
| The sampler's random seed | `vllm.engine_seed` in the request | 0 |
| Where sketches are computed | `trainer.gradient_sketch_device` in the request | `cuda`, `cpu` |
| A label of your own in the run's name | The optional tag (section 4) | |

Fixed, and checked in several places: the model and its revision, run seed 2, the order of the training data, 4
problems × 16 rollouts a step, the 400-step schedule, the prompt (`dont_hack`, `sutl` hints, all three hacks accepted by the grader),
the 48 readout prompts, and the optimizer's settings (learning rate 5e-5 with a cosine schedule, clipping, LoRA rank
32). Changing one of those means changing the code that pins it:

| To change | Edit |
|---|---|
| A training hyperparameter | `GRPOConfig(...)` in `scripts/run_codecontests_grpo_safe_repro.py`, and `scripts/hsg_diagnostics/launching/configs/expected_grpo_config_v1.yaml`, which a launch compares it with |
| The seed, the batch shape, the schedule's length, the prompt | The request's model in `scripts/hsg_diagnostics/launching/launch_config.py`, the constants in `scripts/hsg_diagnostics/constants.py` (also the pattern for run names), and the trainer's own checks |

In `training/rl/configs/`, a launch reads `accelerate_hsg_config.yaml`, `deepspeed_hsg.json` and
`deepspeed_config.yaml`, and the script below reads `deepspeed_config_cpu_offload.yaml`. The GRPO configs
there (`grpo_config_*.yaml`, `grid_*.yaml`, `sdf*.yaml`, `single_env_rh*.yaml`) are UK AISI's and are not
read by this trainer.

`scripts/run_aisi_kl002_full_repro.sh` runs the same trainer without the launcher, the measurements or S3
(`S3_SYNC=false`): a plain repeat of UK AISI's run, with paths under `/workspace` written into the script.

## What has been run

On a clone of this repository. "CPU" is a Linux x86-64 machine without GPUs. "8 H200s" is one AWS
`p5e.48xlarge` with an EC2 instance profile, on 23 Nov 2026.

| Step | Run |
|---|---|
| 1. Install, the patches, the tests | CPU, 16 cores. All tests pass. The multi-process ones in `scripts/hsg_diagnostics/tests` can time out on a machine busy with other work. The install and the patches also on 8 H200s |
| 2. The dataset cache and its offline check | CPU, and 8 H200s |
| 2. The model cache | 8 H200s |
| 3 to 5. `site.toml`, the request builder, the edits, `validate`, `plan` | CPU with an EC2 instance profile, and 8 H200s |
| 5. `launch` | 8 H200s: a fresh run, stopped after step 2 |
| 6. Resuming | 8 H200s: the fresh run, from checkpoint 2 for one more step |
| 6. Recovering a run that died | Not run |
| 7. The `hf download` of checkpoint 60 and its import | CPU, on 20 Nov 2026: 25 files, 3.8 GB |
| 7. `validate` and `plan` of a run from the imported checkpoint | CPU, and 8 H200s |
| 7. Starting from a checkpoint; a fresh run's hash at step 0 | 8 H200s: a run from the imported step 60, stopped after step 62. The fresh run of `launch` above reproduced the hash |
| 8. Each flag of the table | The builder and `validate`, on CPU. No launch changed a setting of the table |
| IAM Roles Anywhere | Not from a clone. Our own runs used it |

<details>
<summary>Names in the code</summary>

| Here | In the code |
|---|---|
| The launcher | `scripts/hsg_diagnostics/launch.py`; `scripts/run_aisi_hsg_instrumented.sh` wraps its `launch` command |
| The trainer | `scripts/run_codecontests_grpo_safe_repro.py` |
| The sampler | `trl vllm-serve`, on GPUs 4 to 7 |
| Launch request | `LaunchRequest` in `scripts/hsg_diagnostics/launching/launch_config.py`; the template is `launching/configs/production_template_base_v3.yaml` |
| The builder | `scripts/hsg_diagnostics/launching/production_template.py` |
| Step 1 as one command, on the 8-GPU machine and from a request file of its own | `scripts/hsg_diagnostics/environment_setup/environment_rebuild.py` |
| Deployment file | `scripts/hsg_diagnostics/site.toml`, read through `hsg_diagnostics.site_config` |
| Pointer to a checkpoint | `launching/configs/init_checkpoint_*.yaml`; a preset's file name comes from `external_init_checkpoint_preset_path` |
| A run that stops early | "controlled partial" |
| The judges | `scripts/hsg_diagnostics/readout_and_terms/` (`judge_defaults.py`, `unfaithful_cot_labeler.py`, `em_labeler.py`) |
| IAM Roles Anywhere | `authentication_mode: workload_certificate` |

</details>
