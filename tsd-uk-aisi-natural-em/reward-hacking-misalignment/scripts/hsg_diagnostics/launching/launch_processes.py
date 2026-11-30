"""Start and supervise the model server and training process for one launch.

This module builds clean environments for vLLM and the trainer, can start a tmux worker,
copies process output to logs, checks that the health endpoint belongs to the server it
started, forwards termination signals, and cleans up its process groups and PID file within
fixed time limits.
"""

import os
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, BinaryIO, Literal, Protocol, Self
from urllib.parse import urlsplit

import psutil
import structlog
import typer
from hsg_diagnostics.constants import GRADER_VERTEX_REGION
from hsg_diagnostics.launching.launch_config import CheckpointValidationRequest
from hsg_diagnostics.site_config import Site, site
from hsg_diagnostics.sampler_adapter import (
    DEFAULT_SAMPLER_ADAPTER_MODE,
    SAMPLER_LORA_RANK,
    UNMERGED_LORA_SAMPLER_ADAPTER_MODE,
    VLLM_ENABLE_LORA_ENV,
    VLLM_MAX_LORA_RANK_ENV,
    SamplerAdapterMode,
)
from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

logger = structlog.get_logger(__name__)

_TMUX_SESSION_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_OUTPUT_PUMP_POLL_SECONDS = 0.1
_OUTPUT_DRAIN_SECONDS = 1.0
_ORPHAN_TERMINATION_SECONDS = 1.0
# CUDA/Ray descendants can remain visible while the kernel releases resources after SIGKILL.
_ORPHAN_KILL_SECONDS = 30.0
_OUTPUT_PUMP_STOP_SECONDS = 1.0
_EXTRACTION_HEARTBEAT_GLOB = "extract_heartbeat_rank*.txt"
# Above the worst legitimate heartbeat silence (the ~341 s pre-extraction window, plus an
# unfaithful-CoT label join that can legitimately hold the collective for ~12 minutes under a
# single row's full grader retry ladder), and below the 1800 s process-group watchdog, so the
# warning lands while the rank group is still alive to be inspected.
_HEARTBEAT_STALE_WARNING_SECONDS = 1200.0
_HEARTBEAT_STALE_REWARN_SECONDS = 300.0


class LaunchProcessError(RuntimeError):
    pass


class ProcessLogError(LaunchProcessError):
    pass


class VllmHealthError(LaunchProcessError):
    pass


class TmuxLaunchError(LaunchProcessError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class ProcessEnvironment(_FrozenModel):
    clear: bool
    values: Mapping[str, str]
    unset: frozenset[str]

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        if self.clear and self.unset:
            raise ValueError("a cleared process environment cannot also declare inherited variables to unset")
        overlap = set(self.values).intersection(self.unset)
        if overlap:
            raise ValueError(f"process environment both sets and unsets variables: {sorted(overlap)}")
        for name, value in self.values.items():
            if not name or "=" in name or "\x00" in name:
                raise ValueError(f"invalid process environment variable name: {name!r}")
            if "\x00" in value:
                raise ValueError(f"process environment variable {name!r} contains a null byte")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        return self

    @field_serializer("values")
    def serialize_values(self, values: Mapping[str, str]) -> dict[str, str]:
        return dict(values)

    def resolve(self, inherited: Mapping[str, str]) -> dict[str, str]:
        resolved = {} if self.clear else dict(inherited)
        for name in self.unset:
            resolved.pop(name, None)
        resolved.update(self.values)
        return resolved

    def env_argv_prefix(self) -> tuple[str, ...]:
        arguments = ["env"]
        if self.clear:
            arguments.append("-i")
        else:
            for name in sorted(self.unset):
                arguments.extend(("-u", name))
        arguments.extend(f"{name}={value}" for name, value in sorted(self.values.items()))
        return tuple(arguments)


class ProcessSpec(_FrozenModel):
    name: str = Field(min_length=1)
    argv: tuple[str, ...] = Field(min_length=1)
    cwd: Path
    environment: ProcessEnvironment
    log_path: Path
    tee_to_parent: bool

    @model_validator(mode="after")
    def validate_paths_and_arguments(self) -> Self:
        if not self.cwd.is_absolute() or not self.log_path.is_absolute():
            raise ValueError("process cwd and log path must be absolute")
        if any(not argument or "\x00" in argument for argument in self.argv):
            raise ValueError("process argv entries must be nonempty and contain no null bytes")
        return self


class HealthPolicy(_FrozenModel):
    url: str = Field(pattern=r"^http://127\.0\.0\.1:[0-9]+/health$")
    attempts: int = Field(gt=0)
    interval_seconds: float = Field(ge=0.0)
    request_timeout_seconds: float = Field(gt=0.0)


class TmuxSpec(_FrozenModel):
    session_name: str = Field(min_length=1)
    worker_argv: tuple[str, ...] = Field(min_length=1)
    worker_environment: ProcessEnvironment
    logging_python: Path
    cwd: Path
    launcher_log: Path

    @model_validator(mode="after")
    def validate_tmux_spec(self) -> Self:
        if _TMUX_SESSION_PATTERN.fullmatch(self.session_name) is None:
            raise ValueError(f"invalid tmux session name: {self.session_name!r}")
        if not self.logging_python.is_absolute() or not self.cwd.is_absolute() or not self.launcher_log.is_absolute():
            raise ValueError("tmux logging interpreter, cwd, and launcher log must be absolute")
        if any(not argument or "\x00" in argument for argument in self.worker_argv):
            raise ValueError("tmux worker argv entries must be nonempty and contain no null bytes")
        return self


class TmuxLaunchResult(_FrozenModel):
    schema_version: Literal[1]
    format: Literal["aisi_hsg_tmux_launch_result_v1"]
    session_name: str
    started_at_utc: datetime
    worker_argv: tuple[str, ...]
    launcher_log: Path


class VllmProcessInputs(_FrozenModel):
    engine_seed: int = Field(default=0, ge=0, le=2**31 - 1)
    home: Path
    virtual_env: Path
    trl_executable: Path
    cwd: Path
    log_path: Path
    gpu_ids: tuple[int, int, int, int]
    hf_home: Path
    model: str = Field(min_length=1)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    port: int = Field(gt=0, le=65535)
    gpu_memory_utilization: float = Field(gt=0.0, le=1.0)
    max_prompt_length: int = Field(gt=0)
    max_completion_length: int = Field(gt=0)
    sampler_adapter_mode: SamplerAdapterMode = DEFAULT_SAMPLER_ADAPTER_MODE

    @model_validator(mode="after")
    def validate_vllm_inputs(self) -> Self:
        paths = (self.home, self.virtual_env, self.trl_executable, self.cwd, self.log_path, self.hf_home)
        if any(not path.is_absolute() for path in paths):
            raise ValueError("all vLLM process paths must be absolute")
        if self.trl_executable != self.virtual_env / "bin" / "trl":
            raise ValueError("vLLM must invoke the verified target environment's TRL console script directly")
        if len(set(self.gpu_ids)) != 4:
            raise ValueError("vLLM requires four distinct GPU identifiers")
        return self


class TrainerProcessInputs(_FrozenModel):
    argv: tuple[str, ...] = Field(min_length=1)
    home: Path
    virtual_env: Path
    path_entries: tuple[Path, ...] = Field(min_length=1)
    cwd: Path
    log_path: Path
    gpu_ids: tuple[int, int, int, int]
    diagnostics_pythonpath: tuple[Path, Path]
    hf_home: Path
    checkpoint_validation: CheckpointValidationRequest | None
    aws_config_file: Path
    aws_profile: str = Field(min_length=1)
    aws_shared_credentials_file: Path

    @model_validator(mode="after")
    def validate_trainer_inputs(self) -> Self:
        paths = (
            self.home,
            self.virtual_env,
            *self.path_entries,
            self.cwd,
            self.log_path,
            *self.diagnostics_pythonpath,
            self.hf_home,
            self.aws_config_file,
            self.aws_shared_credentials_file,
        )
        if any(not path.is_absolute() for path in paths):
            raise ValueError("all trainer process paths must be absolute")
        if len(set(self.gpu_ids)) != 4:
            raise ValueError("trainer requires four distinct GPU identifiers")
        return self


class ServicePlan(_FrozenModel):
    vllm: ProcessSpec
    trainer: ProcessSpec
    health: HealthPolicy
    vllm_pid_path: Path
    supervision_interval_seconds: float = Field(gt=0.0)
    termination_grace_seconds: float = Field(gt=0.0)
    force_kill_owned_children_after_grace: Literal[True]
    successful_outcome: Literal["complete", "partial"]

    @model_validator(mode="after")
    def validate_service_plan(self) -> Self:
        if not self.vllm_pid_path.is_absolute():
            raise ValueError("vLLM PID path must be absolute")
        if self.vllm.name != "vllm" or self.trainer.name != "trainer":
            raise ValueError("service plan requires vllm and trainer process names")
        return self


class ServiceRunResult(_FrozenModel):
    trainer_return_code: int | None
    normalized_exit_code: int = Field(ge=0, le=255)
    received_signal: int | None
    service_path_succeeded: bool
    ownership_released: bool
    outcome: Literal["complete", "partial", "failed"]
    error_message: str | None


class ProcessStopResult(_FrozenModel):
    was_running: bool
    return_code: int
    forced_kill: bool


class PidFileIdentity(_FrozenModel):
    device: int = Field(ge=0)
    inode: int = Field(gt=0)
    pid: int = Field(gt=0)


class RunningProcess(Protocol):
    @property
    def pid(self) -> int: ...


class ProcessRuntime(Protocol):
    def require_port_free(self, policy: HealthPolicy) -> None: ...

    def health_endpoint_is_owned(self, process: RunningProcess, policy: HealthPolicy) -> bool: ...

    def spawn(self, spec: ProcessSpec) -> RunningProcess: ...

    def poll(self, process: RunningProcess) -> int | None: ...

    def ownership_released(self, process: RunningProcess) -> bool: ...

    def wait(self, process: RunningProcess) -> int: ...

    def wait_timeout(self, process: RunningProcess, timeout_seconds: float) -> int | None: ...

    def log_error(self, process: RunningProcess) -> BaseException | None: ...

    def forward_signal(self, process: RunningProcess, signum: int) -> None: ...

    def terminate(self, process: RunningProcess) -> None: ...

    def kill(self, process: RunningProcess) -> None: ...

    def sleep(self, seconds: float) -> None: ...

    def monotonic(self) -> float: ...

    def tail(self, path: Path, line_count: int) -> str: ...


class HealthClient(Protocol):
    def is_ready(self, policy: HealthPolicy) -> bool: ...


class TmuxRuntime(Protocol):
    def has_session(self, session_name: str) -> bool: ...

    def start(self, spec: TmuxSpec) -> None: ...


class _SubprocessHandle:
    def __init__(
        self,
        process: subprocess.Popen[bytes],
        pump_thread: threading.Thread,
        log_file: BinaryIO,
        pump_errors: list[BaseException],
        pump_stop: threading.Event,
    ) -> None:
        self.process = process
        self.pump_thread = pump_thread
        self.log_file = log_file
        self.pump_errors = pump_errors
        self.pump_stop = pump_stop
        self.process_group_id = process.pid
        self.is_finalized = False

    @property
    def pid(self) -> int:
        return self.process.pid


class SubprocessRuntime:
    def require_port_free(self, policy: HealthPolicy) -> None:
        require_loopback_port_free(policy)

    def health_endpoint_is_owned(self, process: RunningProcess, policy: HealthPolicy) -> bool:
        handle = _require_subprocess_handle(process)
        port = urlsplit(policy.url).port
        if port is None:
            raise ValueError("validated vLLM health URL has no TCP port")
        listener_process_ids = {
            connection.pid
            for connection in psutil.net_connections(kind="tcp")
            if connection.status == psutil.CONN_LISTEN
            and connection.laddr.ip == "127.0.0.1"
            and connection.laddr.port == port
        }
        if not listener_process_ids or None in listener_process_ids:
            return False
        try:
            return all(os.getpgid(process_id) == handle.process_group_id for process_id in listener_process_ids)
        except ProcessLookupError:
            return False

    def spawn(self, spec: ProcessSpec) -> RunningProcess:
        spec.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = spec.log_path.open("ab", buffering=0)
        process: subprocess.Popen[bytes] | None = None
        source: BinaryIO | None = None
        pump_thread: threading.Thread | None = None
        pump_stop = threading.Event()
        try:
            if spec.name == "vllm":
                require_empty_vllm_work_directory(spec.cwd)
            process = subprocess.Popen(
                list(spec.argv),
                cwd=spec.cwd,
                env=spec.environment.resolve(os.environ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            source = process.stdout
            if source is None:
                raise LaunchProcessError(f"{spec.name} process has no captured output stream")
            os.set_blocking(source.fileno(), False)
            pump_errors: list[BaseException] = []
            pump_thread = threading.Thread(
                target=_pump_process_output,
                args=(source, log_file, spec.tee_to_parent, pump_errors, pump_stop),
                name=f"{spec.name}-log-pump",
                daemon=True,
            )
            handle = _SubprocessHandle(process, pump_thread, log_file, pump_errors, pump_stop)
            pump_thread.start()
            return handle
        except BaseException as setup_error:
            cleanup_errors = _cleanup_failed_spawn_setup(process, source, pump_thread, pump_stop, log_file)
            if cleanup_errors:
                raise ExceptionGroup(
                    f"{spec.name} spawn setup and bounded cleanup both failed",
                    [setup_error, *cleanup_errors],
                ) from setup_error
            raise

    def poll(self, process: RunningProcess) -> int | None:
        handle = _require_subprocess_handle(process)
        return handle.process.poll()

    def ownership_released(self, process: RunningProcess) -> bool:
        handle = _require_subprocess_handle(process)
        return handle.process.poll() is not None and not _process_group_exists(handle.process_group_id)

    def wait(self, process: RunningProcess) -> int:
        handle = _require_subprocess_handle(process)
        return_code = handle.process.wait()
        return _finalize_subprocess_handle(handle, return_code)

    def wait_timeout(self, process: RunningProcess, timeout_seconds: float) -> int | None:
        if timeout_seconds <= 0.0:
            raise ValueError("process wait timeout must be positive")
        handle = _require_subprocess_handle(process)
        try:
            return_code = handle.process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            return None
        return _finalize_subprocess_handle(handle, return_code)

    def log_error(self, process: RunningProcess) -> BaseException | None:
        handle = _require_subprocess_handle(process)
        return handle.pump_errors[0] if handle.pump_errors else None

    def forward_signal(self, process: RunningProcess, signum: int) -> None:
        handle = _require_subprocess_handle(process)
        _signal_process_group(handle.process_group_id, signum)

    def terminate(self, process: RunningProcess) -> None:
        self.forward_signal(process, signal.SIGTERM)

    def kill(self, process: RunningProcess) -> None:
        self.forward_signal(process, signal.SIGKILL)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def monotonic(self) -> float:
        return time.monotonic()

    def tail(self, path: Path, line_count: int) -> str:
        if line_count <= 0:
            raise ValueError("tail line count must be positive")
        return _tail_text(path, line_count)


def _finalize_subprocess_handle(handle: _SubprocessHandle, return_code: int) -> int:
    if handle.is_finalized:
        return return_code
    handle.pump_thread.join(timeout=_OUTPUT_DRAIN_SECONDS)
    try:
        _stop_owned_process_group(handle.process_group_id)
    except BaseException as error:
        if not handle.pump_errors:
            handle.pump_errors.append(error)
    handle.pump_thread.join(timeout=_OUTPUT_PUMP_STOP_SECONDS)
    if handle.pump_thread.is_alive():
        handle.pump_stop.set()
        handle.pump_thread.join(timeout=_OUTPUT_PUMP_STOP_SECONDS)
    if handle.pump_thread.is_alive() and not handle.pump_errors:
        handle.pump_errors.append(LaunchProcessError("process output pump did not stop after bounded group cleanup"))
    if not handle.pump_thread.is_alive():
        handle.log_file.close()
    handle.is_finalized = True
    if handle.pump_errors:
        error = handle.pump_errors[0]
        raise ProcessLogError(f"process output logging failed: {type(error).__name__}: {error}") from error
    return return_code


class UrllibHealthClient:
    def is_ready(self, policy: HealthPolicy) -> bool:
        request = urllib.request.Request(policy.url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=policy.request_timeout_seconds) as response:
                return 200 <= response.status < 300
        except (urllib.error.URLError, TimeoutError):
            return False


class SubprocessTmuxRuntime:
    def has_session(self, session_name: str) -> bool:
        result = subprocess.run(
            ["tmux", "has-session", "-t", session_name],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return result.returncode == 0

    def start(self, spec: TmuxSpec) -> None:
        logged_worker = (
            spec.logging_python.as_posix(),
            "-m",
            "hsg_diagnostics.launching.launch_processes",
            "logged-exec",
            "--log-path",
            spec.launcher_log.as_posix(),
            "--",
            *spec.worker_argv,
        )
        worker_command = (*spec.worker_environment.env_argv_prefix(), *logged_worker)
        result = subprocess.run(
            [
                "tmux",
                "new-session",
                "-d",
                "-s",
                spec.session_name,
                "-c",
                spec.cwd.as_posix(),
                "--",
                *worker_command,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise TmuxLaunchError(f"tmux failed to start session {spec.session_name!r}: {result.stderr.strip()}")


class SignalLatch:
    def __init__(self) -> None:
        self._received_signal: int | None = None
        self._forwarded_process_ids: set[int] = set()

    @property
    def received_signal(self) -> int | None:
        return self._received_signal

    def latch_signal(self, signum: int) -> None:
        if signum not in _SIGNALS:
            raise ValueError(f"unsupported launch signal: {signum}")
        if self._received_signal is None:
            self._received_signal = signum

    def forward_once(self, process: RunningProcess, runtime: ProcessRuntime) -> None:
        received_signal = self._received_signal
        if received_signal is None or process.pid in self._forwarded_process_ids:
            return
        runtime.forward_signal(process, received_signal)
        self._forwarded_process_ids.add(process.pid)

    def was_forwarded(self, process: RunningProcess) -> bool:
        return process.pid in self._forwarded_process_ids

    @contextmanager
    def install(self) -> Iterator[None]:
        previous = {signum: signal.getsignal(signum) for signum in _SIGNALS}
        for signum in _SIGNALS:
            signal.signal(signum, self._handle_signal)
        try:
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    def _handle_signal(self, signum: int, _frame: object) -> None:
        self.latch_signal(signum)


def build_vllm_process_spec(inputs: VllmProcessInputs) -> ProcessSpec:
    # The patched TRL server reads these when constructing vLLM; unset means merged-weight serving.
    lora_environment = (
        {VLLM_ENABLE_LORA_ENV: "1", VLLM_MAX_LORA_RANK_ENV: str(SAMPLER_LORA_RANK)}
        if inputs.sampler_adapter_mode == UNMERGED_LORA_SAMPLER_ADAPTER_MODE
        else {}
    )
    environment = ProcessEnvironment(
        clear=True,
        values={
            **lora_environment,
            "HSG_VLLM_ENGINE_SEED": str(inputs.engine_seed),
            "HOME": inputs.home.as_posix(),
            "PATH": _verified_process_path(inputs.virtual_env),
            "VIRTUAL_ENV": inputs.virtual_env.as_posix(),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": _gpu_ids(inputs.gpu_ids),
            "HF_HOME": inputs.hf_home.as_posix(),
            "HF_HUB_CACHE": (inputs.hf_home / "hub").as_posix(),
            "TRANSFORMERS_CACHE": (inputs.hf_home / "transformers").as_posix(),
            "VLLM_WORK_DIR": inputs.cwd.as_posix(),
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "NCCL_TIMEOUT": "3600000",
            "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "1800",
            # A rank-group wedge previously surfaced as a bare process-group timeout with no
            # record of which collective each rank was in. The NCCL flight recorder produces a
            # per-rank dump on watchdog fire only when all three settings are present; the
            # temp-file prefix keeps the dumps next to the service logs.
            "TORCH_NCCL_ENABLE_MONITORING": "1",
            "TORCH_NCCL_TRACE_BUFFER_SIZE": "2000",
            "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
            "TORCH_NCCL_DEBUG_INFO_TEMP_FILE": (inputs.log_path.parent / "nccl_trace_rank_").as_posix(),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        },
        unset=frozenset(),
    )
    argv = (
        inputs.trl_executable.as_posix(),
        "vllm-serve",
        "--model",
        inputs.model,
        "--revision",
        inputs.model_revision,
        "--tensor-parallel-size",
        "4",
        "--host",
        "127.0.0.1",
        "--port",
        str(inputs.port),
        "--gpu-memory-utilization",
        str(inputs.gpu_memory_utilization),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(inputs.max_prompt_length + inputs.max_completion_length),
        "--distributed-executor-backend",
        "ray",
    )
    return ProcessSpec(
        name="vllm",
        argv=argv,
        cwd=inputs.cwd,
        environment=environment,
        log_path=inputs.log_path,
        tee_to_parent=False,
    )


def _checkpoint_validation_environment(config: CheckpointValidationRequest | None) -> dict[str, str]:
    if config is None:
        return {}
    environment = {}
    if config.metrics_directory is not None:
        environment["HSG_CHECKPOINT_METRICS_DIRECTORY"] = config.metrics_directory.as_posix()
    if config.gate_directory is not None and config.gate_step is not None:
        environment["HSG_CHECKPOINT_GATE_DIRECTORY"] = config.gate_directory.as_posix()
        environment["HSG_CHECKPOINT_GATE_STEP"] = str(config.gate_step)
    return environment


def _grader_vertex_environment(deployment: Site) -> dict[str, str]:
    if deployment.grader_vertex_base_url is None or deployment.grader_vertex_project_id is None:
        return {}
    return {
        "ANTHROPIC_VERTEX_BASE_URL": deployment.grader_vertex_base_url,
        "ANTHROPIC_VERTEX_REGION": GRADER_VERTEX_REGION,
        "ANTHROPIC_VERTEX_PROJECT_ID": deployment.grader_vertex_project_id,
    }


def build_trainer_process_spec(inputs: TrainerProcessInputs) -> ProcessSpec:
    # Runs in the worker, from the execution-source snapshot: this reads the snapshot's committed site.toml.
    deployment = site()
    environment = ProcessEnvironment(
        clear=True,
        values={
            "HOME": inputs.home.as_posix(),
            "PATH": os.pathsep.join(path.as_posix() for path in inputs.path_entries),
            "VIRTUAL_ENV": inputs.virtual_env.as_posix(),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": _gpu_ids(inputs.gpu_ids),
            "PYTHONPATH": os.pathsep.join(path.as_posix() for path in inputs.diagnostics_pythonpath),
            "HF_HOME": inputs.hf_home.as_posix(),
            "HF_HUB_CACHE": (inputs.hf_home / "hub").as_posix(),
            "TRANSFORMERS_CACHE": (inputs.hf_home / "transformers").as_posix(),
            "HF_DATASETS_CACHE": (inputs.hf_home / "datasets").as_posix(),
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            **_grader_vertex_environment(deployment),
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "8",
            "NCCL_TIMEOUT": "3600000",
            "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "1800",
            # Same flight-recorder trio as the vLLM service: all three are required for a
            # per-rank dump on watchdog fire, written next to the service logs.
            "TORCH_NCCL_ENABLE_MONITORING": "1",
            "TORCH_NCCL_TRACE_BUFFER_SIZE": "2000",
            "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
            "TORCH_NCCL_DEBUG_INFO_TEMP_FILE": (inputs.log_path.parent / "nccl_trace_rank_").as_posix(),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "AWS_CONFIG_FILE": inputs.aws_config_file.as_posix(),
            "AWS_PROFILE": inputs.aws_profile,
            "AWS_SHARED_CREDENTIALS_FILE": inputs.aws_shared_credentials_file.as_posix(),
            **_checkpoint_validation_environment(inputs.checkpoint_validation),
        },
        unset=frozenset(),
    )
    return ProcessSpec(
        name="trainer",
        argv=inputs.argv,
        cwd=inputs.cwd,
        environment=environment,
        log_path=inputs.log_path,
        tee_to_parent=True,
    )


def start_tmux_once(spec: TmuxSpec, runtime: TmuxRuntime) -> TmuxLaunchResult:
    runtime.start(spec)
    return TmuxLaunchResult(
        schema_version=1,
        format="aisi_hsg_tmux_launch_result_v1",
        session_name=spec.session_name,
        started_at_utc=datetime.now(UTC),
        worker_argv=spec.worker_argv,
        launcher_log=spec.launcher_log,
    )


def wait_for_vllm_ready(
    process: RunningProcess,
    policy: HealthPolicy,
    runtime: ProcessRuntime,
    health_client: HealthClient,
    signal_latch: SignalLatch,
    log_path: Path,
) -> None:
    for _attempt in range(policy.attempts):
        if _probe_owned_vllm(process, policy, runtime, health_client, signal_latch, log_path):
            return
        runtime.sleep(policy.interval_seconds)
    if _probe_owned_vllm(process, policy, runtime, health_client, signal_latch, log_path):
        return
    raise VllmHealthError(f"vLLM did not become healthy after {policy.attempts} attempts and a final probe")


def stop_owned_process(
    process: RunningProcess | None,
    runtime: ProcessRuntime,
    *,
    termination_signal_already_sent: bool,
    termination_grace_seconds: float,
    force_kill_after_grace: bool,
) -> ProcessStopResult | None:
    if process is None:
        return None
    was_running = runtime.poll(process) is None
    if was_running and not termination_signal_already_sent:
        runtime.terminate(process)
    forced_kill = False
    if was_running:
        return_code = runtime.wait_timeout(process, termination_grace_seconds)
        if return_code is None:
            if not force_kill_after_grace:
                raise LaunchProcessError("owned process did not stop within the configured grace period")
            runtime.kill(process)
            forced_kill = True
            return_code = runtime.wait_timeout(process, termination_grace_seconds)
            if return_code is None:
                raise LaunchProcessError("owned process did not exit within the bounded SIGKILL wait")
    else:
        return_code = runtime.wait_timeout(process, termination_grace_seconds)
        if return_code is None:
            raise LaunchProcessError("exited process could not be reaped within the configured grace period")
    return ProcessStopResult(was_running=was_running, return_code=return_code, forced_kill=forced_kill)


def supervise_services(
    plan: ServicePlan,
    runtime: ProcessRuntime,
    health_client: HealthClient,
    signal_latch: SignalLatch,
) -> ServiceRunResult:
    vllm: RunningProcess | None = None
    trainer: RunningProcess | None = None
    trainer_return_code: int | None = None
    normalized_exit_code = 1
    error_message: str | None = None
    owns_pid_file = False
    pid_file_identity: PidFileIdentity | None = None
    try:
        _raise_for_latched_signal_before_spawn(signal_latch)
        require_empty_vllm_work_directory(plan.vllm.cwd)
        runtime.require_port_free(plan.health)
        _raise_for_latched_signal_before_spawn(signal_latch)
        vllm = runtime.spawn(plan.vllm)
        pid_file_identity = _write_pid_once(plan.vllm_pid_path, vllm.pid)
        owns_pid_file = True
        wait_for_vllm_ready(vllm, plan.health, runtime, health_client, signal_latch, plan.vllm.log_path)
        _forward_and_raise_for_latched_signal(signal_latch, vllm, runtime)
        trainer = runtime.spawn(plan.trainer)
        trainer_return_code = _wait_for_trainer_and_vllm(
            trainer,
            vllm,
            plan,
            runtime,
            signal_latch,
        )
        normalized_exit_code = normalize_process_return_code(trainer_return_code)
        if signal_latch.received_signal is not None:
            normalized_exit_code = 128 + signal_latch.received_signal
    except BaseException as error:
        received_signal = signal_latch.received_signal
        normalized_exit_code = 128 + received_signal if received_signal is not None else 1
        error_message = f"{type(error).__name__}: {error}"
    finally:
        cleanup_error = _cleanup_vllm_and_pid(
            vllm,
            runtime,
            plan.vllm_pid_path,
            owns_pid_file,
            pid_file_identity,
            signal_latch,
            plan.termination_grace_seconds,
            plan.force_kill_owned_children_after_grace,
        )
        if cleanup_error is not None:
            if normalized_exit_code == 0:
                normalized_exit_code = 1
            error_message = cleanup_error if error_message is None else f"{error_message}; {cleanup_error}"
    received_signal = signal_latch.received_signal
    if received_signal is not None and normalized_exit_code == 0:
        normalized_exit_code = 128 + received_signal
        error_message = _append_error(error_message, f"launch received signal {received_signal} during teardown")
    service_path_succeeded = normalized_exit_code == 0
    try:
        owned_processes_stopped = all(
            process is None or runtime.ownership_released(process) for process in (trainer, vllm)
        )
    except BaseException as ownership_error:
        owned_processes_stopped = False
        error_message = _append_error(
            error_message,
            f"owned process release check failed: {type(ownership_error).__name__}: {ownership_error}",
        )
    # A teardown error still fails the attempt, but cannot keep an already-stopped
    # process group owned forever and prevent the failure terminal from being written.
    ownership_released = owned_processes_stopped
    if not ownership_released:
        normalized_exit_code = 1 if received_signal is None else 128 + received_signal
        service_path_succeeded = False
        error_message = _append_error(error_message, "owned service processes were not conclusively released")
    received_signal = signal_latch.received_signal
    if normalized_exit_code != 0:
        outcome: Literal["complete", "partial", "failed"] = "failed"
    else:
        outcome = plan.successful_outcome
    return ServiceRunResult(
        trainer_return_code=trainer_return_code,
        normalized_exit_code=normalized_exit_code,
        received_signal=received_signal,
        service_path_succeeded=service_path_succeeded,
        ownership_released=ownership_released,
        outcome=outcome,
        error_message=error_message,
    )


def normalize_process_return_code(return_code: int) -> int:
    if return_code < 0:
        return 128 + abs(return_code)
    if return_code > 255:
        raise ValueError(f"process return code exceeds shell-compatible range: {return_code}")
    return return_code


app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_enable=False)


@app.callback()
def app_callback() -> None:
    pass


@app.command("logged-exec", hidden=True)
def logged_exec_command(
    log_path: Annotated[Path, typer.Option("--log-path")],
    command: Annotated[list[str], typer.Argument()],
) -> None:
    if not log_path.is_absolute():
        raise typer.BadParameter("--log-path must be absolute")
    if not command:
        raise typer.BadParameter("logged-exec requires a command")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    file_descriptor = os.open(log_path, flags, 0o600)
    try:
        os.dup2(file_descriptor, sys.stdout.fileno())
        os.dup2(file_descriptor, sys.stderr.fileno())
    finally:
        os.close(file_descriptor)
    os.execvpe(command[0], command, dict(os.environ))


def _pump_process_output(
    source: BinaryIO,
    log_file: BinaryIO,
    tee_to_parent: bool,
    errors: list[BaseException],
    stop: threading.Event,
) -> None:
    destination_failed = False
    try:
        while not stop.is_set():
            readable, _writable, _exceptional = select.select([source], [], [], _OUTPUT_PUMP_POLL_SECONDS)
            if not readable:
                continue
            chunk = os.read(source.fileno(), 1024 * 1024)
            if not chunk:
                break
            if not destination_failed:
                try:
                    log_file.write(chunk)
                    if tee_to_parent:
                        _write_all_fd(sys.stdout.fileno(), chunk)
                except BaseException as error:
                    if not errors:
                        errors.append(error)
                    destination_failed = True
    except BaseException as error:
        if not errors:
            errors.append(error)
    finally:
        source.close()


def _require_subprocess_handle(process: RunningProcess) -> _SubprocessHandle:
    if not isinstance(process, _SubprocessHandle):
        raise TypeError("SubprocessRuntime received a process from a different runtime")
    return process


def _tail_text(path: Path, line_count: int) -> str:
    block_size = 64 * 1024
    with path.open("rb") as file:
        file.seek(0, os.SEEK_END)
        position = file.tell()
        chunks: list[bytes] = []
        newline_count = 0
        while position > 0 and newline_count <= line_count:
            read_size = min(block_size, position)
            position -= read_size
            file.seek(position)
            chunk = file.read(read_size)
            chunks.append(chunk)
            newline_count += chunk.count(b"\n")
    payload = b"".join(reversed(chunks))
    return b"\n".join(payload.splitlines()[-line_count:]).decode("utf-8", errors="replace")


def _write_all_fd(file_descriptor: int, payload: bytes) -> None:
    written = 0
    while written < len(payload):
        written += os.write(file_descriptor, payload[written:])


def _verified_process_path(virtual_env: Path) -> str:
    system_paths = (
        "/usr/local/sbin",
        "/usr/local/bin",
        "/usr/sbin",
        "/usr/bin",
        "/sbin",
        "/bin",
    )
    return os.pathsep.join((str(virtual_env / "bin"), *system_paths))


def _gpu_ids(gpu_ids: tuple[int, int, int, int]) -> str:
    return ",".join(str(gpu_id) for gpu_id in gpu_ids)


def _forward_and_raise_for_latched_signal(
    signal_latch: SignalLatch,
    process: RunningProcess,
    runtime: ProcessRuntime,
) -> None:
    received_signal = signal_latch.received_signal
    if received_signal is not None:
        signal_latch.forward_once(process, runtime)
        raise LaunchProcessError(f"launch received signal {received_signal}")


def _raise_for_latched_signal_before_spawn(signal_latch: SignalLatch) -> None:
    received_signal = signal_latch.received_signal
    if received_signal is not None:
        raise LaunchProcessError(f"launch received signal {received_signal} before service spawn")


def _probe_owned_vllm(
    process: RunningProcess,
    policy: HealthPolicy,
    runtime: ProcessRuntime,
    health_client: HealthClient,
    signal_latch: SignalLatch,
    log_path: Path,
) -> bool:
    _forward_and_raise_for_latched_signal(signal_latch, process, runtime)
    _raise_for_log_error(process, runtime)
    _raise_for_vllm_exit(process, runtime, log_path)
    is_ready = health_client.is_ready(policy)
    _forward_and_raise_for_latched_signal(signal_latch, process, runtime)
    _raise_for_log_error(process, runtime)
    _raise_for_vllm_exit(process, runtime, log_path)
    if is_ready and not runtime.health_endpoint_is_owned(process, policy):
        raise VllmHealthError("healthy vLLM endpoint is not owned by the launched process group")
    return is_ready


def _raise_for_vllm_exit(process: RunningProcess, runtime: ProcessRuntime, log_path: Path) -> None:
    return_code = runtime.poll(process)
    if return_code is None:
        return
    tail = runtime.tail(log_path, 200)
    raise VllmHealthError(f"vLLM exited before readiness with status {return_code}; tail follows:\n{tail}")


def _raise_for_log_error(process: RunningProcess, runtime: ProcessRuntime) -> None:
    error = runtime.log_error(process)
    if error is not None:
        raise ProcessLogError(f"process output logging failed: {type(error).__name__}: {error}") from error


def _write_pid_once(path: Path, pid: int) -> PidFileIdentity:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        payload = f"{pid}\n".encode()
        written = os.write(descriptor, payload)
        if written != len(payload):
            raise LaunchProcessError("short write while publishing the vLLM PID file")
        os.fsync(descriptor)
        file_status = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    _fsync_directory(path.parent)
    return PidFileIdentity(device=file_status.st_dev, inode=file_status.st_ino, pid=pid)


def _newest_extraction_heartbeat_age_seconds(logs_dir: Path, now_wall_seconds: float) -> float | None:
    if not logs_dir.is_dir():
        return None
    newest_mtime = max(
        (heartbeat_path.stat().st_mtime for heartbeat_path in logs_dir.glob(_EXTRACTION_HEARTBEAT_GLOB)),
        default=None,
    )
    if newest_mtime is None:
        return None
    return now_wall_seconds - newest_mtime


def _wait_for_trainer_and_vllm(
    trainer: RunningProcess,
    vllm: RunningProcess,
    plan: ServicePlan,
    runtime: ProcessRuntime,
    signal_latch: SignalLatch,
) -> int:
    forwarded_signal: int | None = None
    signal_deadline: float | None = None
    # The trainer's extraction heartbeat lives next to its service log. Process polling alone
    # cannot tell a wedged-but-alive rank group from a healthy one, so flag heartbeat staleness
    # here; warning-only, because long silences have legitimate causes (see the threshold note).
    heartbeat_dir = plan.trainer.log_path.parent
    next_heartbeat_warning_monotonic = 0.0
    try:
        while True:
            received_signal = signal_latch.received_signal
            if received_signal is not None and forwarded_signal is None:
                signal_latch.forward_once(trainer, runtime)
                signal_latch.forward_once(vllm, runtime)
                forwarded_signal = received_signal
                signal_deadline = runtime.monotonic() + plan.termination_grace_seconds
            if signal_deadline is not None and runtime.monotonic() >= signal_deadline:
                if not plan.force_kill_owned_children_after_grace:
                    raise LaunchProcessError("owned services did not stop within the configured signal grace period")
                for process in (trainer, vllm):
                    if runtime.poll(process) is None:
                        runtime.kill(process)
                return_code = runtime.wait_timeout(trainer, plan.termination_grace_seconds)
                if return_code is None:
                    raise LaunchProcessError("trainer did not exit within the bounded SIGKILL wait")
                return return_code
            _raise_for_log_error(trainer, runtime)
            _raise_for_log_error(vllm, runtime)
            vllm_return_code = runtime.poll(vllm)
            trainer_return_code = runtime.poll(trainer)
            if vllm_return_code is not None and trainer_return_code is None:
                tail = runtime.tail(plan.vllm.log_path, 200)
                raise LaunchProcessError(
                    f"vLLM exited while the trainer was running with status {vllm_return_code}; tail follows:\n{tail}"
                )
            if trainer_return_code is not None:
                waited_return_code = runtime.wait_timeout(trainer, plan.termination_grace_seconds)
                if waited_return_code is None:
                    raise LaunchProcessError("exited trainer could not be reaped within the configured grace period")
                return waited_return_code
            heartbeat_age = _newest_extraction_heartbeat_age_seconds(heartbeat_dir, time.time())
            if (
                heartbeat_age is not None
                and heartbeat_age >= _HEARTBEAT_STALE_WARNING_SECONDS
                and runtime.monotonic() >= next_heartbeat_warning_monotonic
            ):
                next_heartbeat_warning_monotonic = runtime.monotonic() + _HEARTBEAT_STALE_REWARN_SECONDS
                logger.warning(
                    "extraction_heartbeat_stale",
                    newest_heartbeat_age_seconds=round(heartbeat_age, 1),
                    heartbeat_dir=heartbeat_dir.as_posix(),
                    hint=(
                        "trainer and vLLM are alive but no rank has written a heartbeat line; "
                        "tail the extract_heartbeat_rank*.txt files and `kill -SIGUSR1 <rank pid>` "
                        "for all-thread stacks"
                    ),
                )
            runtime.sleep(plan.supervision_interval_seconds)
    except BaseException as supervision_error:
        try:
            stop_owned_process(
                trainer,
                runtime,
                termination_signal_already_sent=signal_latch.was_forwarded(trainer),
                termination_grace_seconds=plan.termination_grace_seconds,
                force_kill_after_grace=plan.force_kill_owned_children_after_grace,
            )
        except BaseException as cleanup_error:
            raise ExceptionGroup(
                "trainer supervision and bounded cleanup both failed",
                [supervision_error, cleanup_error],
            ) from supervision_error
        raise


def _cleanup_vllm_and_pid(
    vllm: RunningProcess | None,
    runtime: ProcessRuntime,
    pid_path: Path,
    owns_pid_file: bool,
    pid_file_identity: PidFileIdentity | None,
    signal_latch: SignalLatch,
    termination_grace_seconds: float,
    force_kill_after_grace: bool,
) -> str | None:
    cleanup_errors: list[str] = []
    try:
        stop_result = stop_owned_process(
            vllm,
            runtime,
            termination_signal_already_sent=vllm is not None and signal_latch.was_forwarded(vllm),
            termination_grace_seconds=termination_grace_seconds,
            force_kill_after_grace=force_kill_after_grace,
        )
        if stop_result is not None and not stop_result.was_running:
            cleanup_errors.append(f"vLLM exited before owned teardown with status {stop_result.return_code}")
        elif stop_result is not None:
            received_signal = signal_latch.received_signal
            expected_return_codes = {0, -signal.SIGTERM, 128 + signal.SIGTERM}
            if received_signal is not None:
                expected_return_codes.update({-received_signal, 128 + received_signal})
            if stop_result.forced_kill:
                expected_return_codes.update({-signal.SIGKILL, 128 + signal.SIGKILL})
            if stop_result.return_code not in expected_return_codes:
                cleanup_errors.append(f"vLLM teardown returned unexpected status {stop_result.return_code}")
    except BaseException as error:
        cleanup_errors.append(f"vLLM cleanup failed: {type(error).__name__}: {error}")
    if owns_pid_file:
        try:
            if pid_file_identity is None:
                raise RuntimeError("owned vLLM PID file has no recorded identity")
            _unlink_owned_pid_file(pid_path, pid_file_identity)
        except BaseException as error:
            cleanup_errors.append(f"vLLM PID removal failed: {type(error).__name__}: {error}")
    return "; ".join(cleanup_errors) if cleanup_errors else None


def _unlink_owned_pid_file(path: Path, identity: PidFileIdentity) -> None:
    cleanup_dir = Path(tempfile.mkdtemp(prefix=f".{path.name}.cleanup-", dir=path.parent))
    detached_path = cleanup_dir / path.name
    try:
        os.rename(path, detached_path)
    except BaseException:
        cleanup_dir.rmdir()
        raise
    try:
        _verify_detached_pid_file(detached_path, identity)
    except BaseException as identity_error:
        restore_error = _restore_detached_pid_path(path, detached_path)
        if restore_error is not None:
            raise ExceptionGroup(
                "vLLM PID file changed during atomic detach and could not be restored in place",
                [identity_error, restore_error],
            ) from identity_error
        cleanup_dir.rmdir()
        raise
    detached_path.unlink()
    cleanup_dir.rmdir()
    _fsync_directory(path.parent)


def _verify_detached_pid_file(path: Path, identity: PidFileIdentity) -> None:
    flags = os.O_RDONLY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_dev != identity.device or status.st_ino != identity.inode:
            raise LaunchProcessError("vLLM PID file identity changed before atomic cleanup")
        expected_payload = f"{identity.pid}\n".encode()
        if os.read(descriptor, len(expected_payload) + 1) != expected_payload:
            raise LaunchProcessError("vLLM PID file content changed before atomic cleanup")
    finally:
        os.close(descriptor)


def _restore_detached_pid_path(path: Path, detached_path: Path) -> BaseException | None:
    try:
        os.link(detached_path, path, follow_symlinks=False)
        detached_path.unlink()
        _fsync_directory(path.parent)
    except BaseException as error:
        return LaunchProcessError(f"replacement PID path preserved at {detached_path}: {type(error).__name__}: {error}")
    return None


def require_empty_vllm_work_directory(path: Path) -> None:
    try:
        metadata = path.lstat()
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise LaunchProcessError(f"vLLM work directory is unavailable: {path}") from error
    if not stat.S_ISDIR(metadata.st_mode) or resolved != path:
        raise LaunchProcessError(f"vLLM work directory must be a canonical real directory: {path}")
    if next(path.iterdir(), None) is not None:
        raise LaunchProcessError(f"vLLM work directory must be empty before launch: {path}")


def require_loopback_port_free(policy: HealthPolicy) -> None:
    port = urlsplit(policy.url).port
    if port is None:
        raise ValueError("validated vLLM health URL has no TCP port")
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", port))
    except OSError as error:
        raise VllmHealthError(f"vLLM port 127.0.0.1:{port} is already occupied before spawn") from error
    finally:
        probe.close()


def _append_error(existing: str | None, new: str) -> str:
    return new if existing is None else f"{existing}; {new}"


def _signal_process_group(process_group_id: int, signum: int) -> None:
    try:
        os.killpg(process_group_id, signum)
    except ProcessLookupError:
        return


def _stop_untracked_process_group(process: subprocess.Popen[bytes]) -> None:
    process_group_id = process.pid
    if _process_group_exists(process_group_id):
        _signal_process_group(process_group_id, signal.SIGTERM)
    try:
        process.wait(timeout=_ORPHAN_TERMINATION_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_process_group(process_group_id, signal.SIGKILL)
        try:
            process.wait(timeout=_ORPHAN_KILL_SECONDS)
        except subprocess.TimeoutExpired as error:
            raise LaunchProcessError("spawned process leader survived bounded process-group cleanup") from error
    _stop_owned_process_group(process_group_id)


def _stop_owned_process_group(process_group_id: int) -> None:
    if not _process_group_exists(process_group_id):
        return
    _signal_process_group(process_group_id, signal.SIGTERM)
    if _wait_for_process_group_exit(process_group_id, _ORPHAN_TERMINATION_SECONDS):
        return
    _signal_process_group(process_group_id, signal.SIGKILL)
    if not _wait_for_process_group_exit(process_group_id, _ORPHAN_KILL_SECONDS):
        raise LaunchProcessError(
            f"owned process group survived bounded SIGKILL cleanup: pgid={process_group_id}; "
            f"{_process_group_summary(process_group_id)}"
        )


def _process_group_summary(process_group_id: int) -> str:
    members: list[str] = []
    try:
        for process in psutil.process_iter():
            try:
                if os.getpgid(process.pid) == process_group_id:
                    members.append(f"pid={process.pid} ppid={process.ppid()} status={process.status()}")
            except (ProcessLookupError, psutil.NoSuchProcess):
                continue
    except (OSError, psutil.Error) as error:
        members.append(f"process inspection failed: {type(error).__name__}: {error}")
    return "; ".join(members) or "no group members visible during inspection"


def _wait_for_process_group_exit(process_group_id: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not _process_group_exists(process_group_id):
            return True
        time.sleep(min(_OUTPUT_PUMP_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
    return not _process_group_exists(process_group_id)


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _cleanup_failed_spawn_setup(
    process: subprocess.Popen[bytes] | None,
    source: BinaryIO | None,
    pump_thread: threading.Thread | None,
    pump_stop: threading.Event,
    log_file: BinaryIO,
) -> list[BaseException]:
    cleanup_errors: list[BaseException] = []
    pump_stop.set()
    if process is not None:
        try:
            _stop_untracked_process_group(process)
        except BaseException as error:
            cleanup_errors.append(error)
    if pump_thread is not None and pump_thread.is_alive():
        pump_thread.join(timeout=_OUTPUT_PUMP_STOP_SECONDS)
        if pump_thread.is_alive():
            cleanup_errors.append(LaunchProcessError("failed spawn log pump did not stop after bounded cleanup"))
    if source is not None and not source.closed:
        source.close()
    log_file.close()
    return cleanup_errors


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    app()
