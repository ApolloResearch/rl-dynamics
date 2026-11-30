#!/usr/bin/env bash
set -euo pipefail
EM_REPLAY_ENV="${1:?Usage: setup_gpu_env.sh /absolute/new/venv}"
case "$EM_REPLAY_ENV" in /*) ;; *) echo 'Use an absolute venv path' >&2; exit 2 ;; esac
if [[ -e "$EM_REPLAY_ENV" ]]; then
  echo 'Refusing to modify an existing environment' >&2
  exit 2
fi
EM_REPLAY_PROCESSING="$(cd -- "$(dirname -- "$0")" && pwd)"
EM_REPLAY_HSG="$(cd -- "$EM_REPLAY_PROCESSING/../../hsg_diagnostics" && pwd)"
uv venv --python 3.12 "$EM_REPLAY_ENV"
DS_BUILD_OPS=0 UV_INDEX_STRATEGY=unsafe-best-match uv pip install --python "$EM_REPLAY_ENV/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --constraint "$EM_REPLAY_HSG/environment_setup/configs/constraints_hsg.txt" \
  torch vllm transformers peft deepspeed numpy einops pyyaml pydantic boto3 psutil typer pytest
uv run --no-project --no-sync --python "$EM_REPLAY_ENV/bin/python" python "$EM_REPLAY_HSG/environment_setup/vllm_patches.py"
uv pip freeze --python "$EM_REPLAY_ENV/bin/python" > "$EM_REPLAY_ENV/runtime-freeze.txt"
