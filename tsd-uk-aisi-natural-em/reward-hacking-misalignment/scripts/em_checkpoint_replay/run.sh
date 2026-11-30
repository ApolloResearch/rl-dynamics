#!/usr/bin/env bash
set -euo pipefail
EM_REPLAY_ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
cd -- "$EM_REPLAY_ROOT/.."
EM_REPLAY_PYTHON="${EM_REPLAY_PYTHON:-python}"
case "${1:-plan}" in
  plan) uv run --no-project --no-sync --python "$EM_REPLAY_PYTHON" python -m em_checkpoint_replay.processing.replay plan ;;
  check) uv run --no-project --no-sync --python "$EM_REPLAY_PYTHON" python -m pytest -q em_checkpoint_replay/tests -o addopts='' ;;
  *) uv run --no-project --no-sync --python "$EM_REPLAY_PYTHON" python -m em_checkpoint_replay.processing.replay "$@" ;;
esac
