#!/usr/bin/env bash
set -euo pipefail

# Run the instrumented UK AISI training launcher from the vendored project.
# This sets the module search path, uses the already-active pinned Python
# environment, and passes every command-line argument to the Python launcher.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/scripts:${PROJECT_DIR}/rl-envs/src"
cd "${PROJECT_DIR}"
exec uv run --active --no-sync python -m hsg_diagnostics.launch launch "$@"
