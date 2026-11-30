#!/usr/bin/env bash

aisi_configure_s3_sync() {
  S3_SYNC="${S3_SYNC:-true}"
  if [[ "${S3_SYNC}" != "true" ]]; then
    return
  fi

  if [[ -z "${S3_PREFIX:-}" ]]; then
    echo "S3_PREFIX must name the run's S3 destination when S3_SYNC=true" >&2
    return 1
  fi
  export S3_PREFIX
}

aisi_sync_run_dir_to_s3() {
  if [[ "${S3_SYNC:-true}" != "true" ]]; then
    return
  fi

  aws s3 sync "${RUN_DIR}" "${S3_PREFIX%/}/" --only-show-errors
}

aisi_write_run_marker() {
  local run_dir="$1"
  local marker_name="$2"

  printf 'finished_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${run_dir}/${marker_name}"
}

aisi_stop_pid() {
  local pid="${1:-}"

  if [[ -z "${pid}" ]]; then
    return
  fi
  if ! kill -0 "${pid}" >/dev/null 2>&1; then
    return
  fi

  kill "${pid}"
  wait "${pid}" || true
}

aisi_check_training_stack() {
  uv run --active --no-sync python - <<'PY'
import accelerate
import deepspeed
import peft
import ray
import trl
import vllm
from trl import GRPOConfig, GRPOTrainer

del accelerate, deepspeed, peft, ray, trl, vllm, GRPOConfig, GRPOTrainer
PY
  command -v trl >/dev/null
  command -v accelerate >/dev/null
  command -v deepspeed >/dev/null
  command -v ray >/dev/null
  trl vllm-serve --help >/dev/null
}

aisi_finalize_run_dir() {
  local status="$1"

  if [[ "${status}" == "0" ]]; then
    rm -f "${RUN_DIR}/run_failed.flag"
    aisi_sync_run_dir_to_s3
    aisi_write_run_marker "${RUN_DIR}" "run_complete.flag"
  else
    rm -f "${RUN_DIR}/run_complete.flag"
    aisi_write_run_marker "${RUN_DIR}" "run_failed.flag"
  fi

  aisi_sync_run_dir_to_s3
}
