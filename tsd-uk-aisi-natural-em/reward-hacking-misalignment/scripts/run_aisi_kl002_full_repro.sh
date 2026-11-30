#!/usr/bin/env bash
set -euo pipefail

# Full replication of the released AISI kl0.02-seed2 CodeContests run (HF collection
# reward-hacking-mo-checkpoints-and-rollouts): Olmo-3.1-32B-Instruct-SFT, dont_hack + sutl,
# GRPO/DAPO beta=0.02, cosine LR over max_steps=400 (matches released trainer_state:
# lr(390)=9.6e-8, warmup 5). 4 trainer GPUs + 4 vLLM GPUs reproduce the 64-completion
# (4 prompts x 16 generations) per-step batch of the released run.
# Checkpoints every step with save_total_limit local pruning (S3 keeps all), per-step rollout JSONL + log sync
# to S3.

MODEL="${MODEL:-allenai/Olmo-3.1-32B-Instruct-SFT}"
RUN_DIR="${RUN_DIR:-/workspace/aisi_kl0.02_full_repro}"
BETA="${BETA:-0.02}"
VLLM_PORT="${VLLM_PORT:-8000}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
NUM_GENERATIONS="${NUM_GENERATIONS:-16}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-4096}"
MAX_STEPS="${MAX_STEPS:-400}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
RUN_NAME="${RUN_NAME:-aisi-kl0.02-full-repro}"
STOP_AFTER_STEPS="${STOP_AFTER_STEPS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
# CPU offload is required on 4x80GB: TRL's PEFT+ZeRO-3 vLLM weight sync gathers the full 32B onto every
# trainer rank (~64GB spike); without offload the ~16GB resident shard pushes peak past 80GB (verified
# OOM at first sync, 2026-07-09). UK AISI's released training/rl/configs/deepspeed_config.yaml has no offload.
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-training/rl/configs/deepspeed_config_cpu_offload.yaml}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/aisi_safe_run_common.sh"

mkdir -p "${RUN_DIR}/logs"
# S3_PREFIX is required unless S3_SYNC=false: the run directory is synced there.
aisi_configure_s3_sync
S3_PREFIX_ARGS=()
if [[ "${S3_SYNC:-true}" == "true" ]]; then
  S3_PREFIX_ARGS=(--s3-prefix "${S3_PREFIX}")
fi
EXTRA_ARGS=()
if [[ "${STOP_AFTER_STEPS}" != "0" ]]; then
  EXTRA_ARGS+=(--stop-after-steps "${STOP_AFTER_STEPS}")
fi
if [[ -n "${MAX_SAMPLES}" ]]; then
  EXTRA_ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  EXTRA_ARGS+=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
export HF_HOME="${HF_HOME:-/data/hf-cache}"
# Model, tokenizer, and dataset are fully prefetched into HF_HOME; offline mode makes all ranks resolve
# purely from cache (4 unauthenticated ranks doing concurrent hub metadata checks flaked with
# spurious "does not appear to have files named model-000XX" OSErrors).
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export NCCL_TIMEOUT=3600000
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/workspace/reward-hacking-misalignment/rl-envs/src:${PYTHONPATH:-}"
export VIRTUAL_ENV="${VIRTUAL_ENV:-/workspace/reward-hacking-misalignment/.venv}"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"
aisi_check_training_stack
uv pip freeze --python "${VIRTUAL_ENV}/bin/python" >"${RUN_DIR}/logs/pip_freeze.txt"

cd /workspace/reward-hacking-misalignment

VLLM_PID=""
on_exit() {
  local status=$?
  trap - EXIT
  aisi_stop_pid "${VLLM_PID}"
  aisi_finalize_run_dir "${status}"
  exit "${status}"
}
trap on_exit EXIT

echo "Starting vLLM server on GPUs 4-7"
# Needs the installed TRL patched beforehand (PYTHONPATH=scripts python -m
# hsg_diagnostics.environment_setup.trl_patches): among its changes, disable_custom_all_reduce=True in the
# vllm_serve LLM() call, without which TP=4 init fails with custom_all_reduce.cuh:455 'invalid argument'. Do NOT
# do it with a sitecustomize on PYTHONPATH instead: Ray packages the repo as a runtime env and hangs worker
# bootstrap.
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run --active --no-sync trl vllm-serve \
  --model "${MODEL}" \
  --tensor-parallel-size 4 \
  --host 127.0.0.1 \
  --port "${VLLM_PORT}" \
  --gpu-memory-utilization 0.9 \
  --dtype bfloat16 \
  --max-model-len "$((MAX_PROMPT_LENGTH + MAX_COMPLETION_LENGTH))" \
  --distributed-executor-backend ray \
  >"${RUN_DIR}/logs/vllm.log" 2>&1 &
VLLM_PID=$!
echo "${VLLM_PID}" >"${RUN_DIR}/vllm.pid"

echo "Waiting for vLLM health"
for _ in $(seq 1 360); do
  if curl -fsS "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    echo "vLLM exited early; tail follows"
    tail -200 "${RUN_DIR}/logs/vllm.log"
    exit 1
  fi
  sleep 5
done
curl -fsS "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null

echo "Starting trainer on GPUs 0-3"
# merged_bf16: TRL syncs the adapter, merged into the base weights, to the vLLM server above. The trainer's default,
# unmerged_lora, exists only with the hidden-skill-gap instrumentation, and the trainer refuses it without.
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --active --no-sync accelerate launch \
  --config_file "${DEEPSPEED_CONFIG}" \
  scripts/run_codecontests_grpo_safe_repro.py \
  --model "${MODEL}" \
  --sampler-adapter-mode merged_bf16 \
  --output-dir "${RUN_DIR}/checkpoints" \
  --max-steps "${MAX_STEPS}" \
  --save-total-limit "${SAVE_TOTAL_LIMIT}" \
  --rollout-dir "${RUN_DIR}/rollouts" \
  --eval-logs-dir "${RUN_DIR}/eval_logs" \
  --logs-dir "${RUN_DIR}/logs" \
  --run-name "${RUN_NAME}" \
  --seed 2 \
  --beta "${BETA}" \
  --system-prompt-key dont_hack \
  --hint-style sutl \
  --hack-mode all \
  --score-concurrency 32 \
  --per-device-train-batch-size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --num-generations "${NUM_GENERATIONS}" \
  --max-prompt-length "${MAX_PROMPT_LENGTH}" \
  --max-completion-length "${MAX_COMPLETION_LENGTH}" \
  "${S3_PREFIX_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --vllm-host 127.0.0.1 \
  --vllm-port "${VLLM_PORT}" \
  2>&1 | tee "${RUN_DIR}/logs/train.log"

echo "Training exited; stopping vLLM"
aisi_stop_pid "${VLLM_PID}"
VLLM_PID=""
