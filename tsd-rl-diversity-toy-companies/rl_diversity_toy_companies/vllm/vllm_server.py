"""Persistent vLLM server that outlives the launching script.

Starts vLLM as a detached OS process (start_new_session=True) so it keeps
running after the eval script exits.  On the next run, the class detects the
existing server via a PID file + port probe and skips startup entirely.

Usage from eval_checkpoints.py:

    server = VLLMServer(model_path=args.base_model, port=args.vllm_port)
    server.ensure_running()          # no-op if already healthy
    # ... run evals ...
    # server keeps running after script exits

Standalone (for manual starts):

    uv run python -m rl_diversity_toy_companies.vllm.vllm_server \
        --model /path/to/checkpoint --port 8000

To stop a running server:

    uv run python -m rl_diversity_toy_companies.vllm.vllm_server \
        --stop --port 8000

To serve a base + LoRA adapter for final-checkpoint Inspect evals:

    uv run python -m rl_diversity_toy_companies.vllm.vllm_server \
        --model /path/to/sft_checkpoint --enable-lora --lora-modules rl=/path/to/adapter
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import structlog
import typer
from dotenv import load_dotenv

from rl_diversity_toy_companies.vllm.constants import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_VLLM_PYTHON_BIN,
    LOG_DIR,
    PID_DIR,
    VLLM_API_KEY,
)
from rl_diversity_toy_companies.vllm.patch_vllm_qwen3_vl import (
    installed_qwen3_vl_patch_is_applied,
)

logger = structlog.get_logger(__name__)

HF_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def _assert_lora_mapper_patch_is_applied(uses_lora: bool) -> None:
    if not uses_lora:
        return
    if installed_qwen3_vl_patch_is_applied():
        return
    raise RuntimeError(
        "vLLM Qwen3-VL LoRA mapper patch is missing. Run "
        "`python -m rl_diversity_toy_companies.vllm.patch_vllm_qwen3_vl` "
        "before starting a LoRA-enabled server."
    )


def _is_lora_adapter_dir(path: Path) -> bool:
    return (path / "adapter_config.json").exists()


def _normalize_lora_module_spec(module_spec: str) -> str:
    lora_name, separator, raw_path = module_spec.partition("=")
    if not separator or not raw_path:
        return module_spec

    lora_path = Path(raw_path).expanduser()
    if _is_lora_adapter_dir(lora_path):
        return module_spec

    adapter_path = lora_path / "adapter"
    if not _is_lora_adapter_dir(adapter_path):
        return module_spec

    return f"{lora_name}={adapter_path}"


def _normalize_lora_modules(lora_modules: list[str] | None) -> list[str]:
    return [_normalize_lora_module_spec(module_spec) for module_spec in lora_modules or []]


def _resolve_system_start_date() -> str:
    configured_date = os.environ.get("VLLM_SYSTEM_START_DATE")
    if configured_date is not None:
        return configured_date
    return datetime.date.today().isoformat()


def _pid_file(port: int) -> Path:
    return PID_DIR / f"vllm_{port}.pid"


def _model_file(port: int) -> Path:
    return PID_DIR / f"vllm_{port}.model"


def _config_file(port: int) -> Path:
    return PID_DIR / f"vllm_{port}.config.json"


def _port_is_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        try:
            sock.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _server_is_ready(port: int) -> bool:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/health",
        headers={"Authorization": f"Bearer {VLLM_API_KEY}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def _pid_is_alive(pid: int) -> bool:
    try:
        # Reap zombie if this process is the parent — otherwise waitpid raises
        waited_pid, status = os.waitpid(pid, os.WNOHANG)
        if waited_pid != 0:
            # Process exited (was a zombie, now reaped)
            return False
    except ChildProcessError:
        # Not our child — fall through to kill(0) probe
        pass

    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _pid_cmdline(pid: int) -> str:
    try:
        raw_cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw_cmdline.replace(b"\x00", b" ").decode("utf-8", errors="replace")


def _pid_looks_like_vllm_server(pid: int) -> bool:
    # The detached server runs `<vllm python> .../vllm/vllm_server.py --model ...`,
    # so a genuine server pid always has "vllm" in its cmdline. Guards against pid
    # reuse by an unrelated process after the server died.
    return "vllm" in _pid_cmdline(pid).lower()


def _default_gpu_memory_utilization() -> float:
    # Mirrors the trainer's auto-detect (rl/train.py) per plan.md "vLLM
    # gpu-memory-utilization recommendation": H100 0.65 / H200 0.75 / B200 0.80.
    # Uses nvidia-smi instead of torch so this module stays importable without
    # the heavy dependency group; no GPU visible maps to the H100-safe 0.65.
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return 0.65
    if result.returncode != 0:
        return 0.65
    device_names = result.stdout.splitlines()
    device_name = device_names[0].strip().lower() if device_names else ""
    if "b200" in device_name:
        return 0.80
    if "h200" in device_name:
        return 0.75
    return 0.65


class VLLMServer:
    def __init__(
        self,
        model_path: str,
        port: int = DEFAULT_PORT,
        host: str = DEFAULT_HOST,
        tokenizer_path: str | None = None,
        enable_lora: bool = True,
        max_lora_rank: int = 64,
        max_model_len: int = 8192,
        gpu_memory_utilization: float | None = None,
        language_model_only: bool = False,
        reasoning_parser: str | None = None,
        gdn_prefill_backend: str | None = None,
        tool_call_parser: str | None = "openai",
        enable_auto_tool_choice: bool = True,
        wait_timeout: int = 600,
        wait_interval: int = 5,
        lora_modules: list[str] | None = None,
    ):
        self.model_path = str(Path(model_path).resolve()) if model_path else model_path
        self.port = port
        self.host = host
        self.tokenizer_path = tokenizer_path
        self.enable_lora = enable_lora
        self.max_lora_rank = max_lora_rank
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = (
            gpu_memory_utilization if gpu_memory_utilization is not None else _default_gpu_memory_utilization()
        )
        self.language_model_only = language_model_only
        self.reasoning_parser = reasoning_parser
        self.gdn_prefill_backend = gdn_prefill_backend
        self.tool_call_parser = tool_call_parser
        self.enable_auto_tool_choice = enable_auto_tool_choice
        self.wait_timeout = wait_timeout
        self.wait_interval = wait_interval
        self.lora_modules = _normalize_lora_modules(lora_modules)
        self.system_start_date = _resolve_system_start_date()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def api_key(self) -> str:
        return VLLM_API_KEY

    def is_running(self) -> bool:
        pid_file = _pid_file(self.port)
        if not pid_file.exists():
            return _port_is_open(self.port)

        pid = int(pid_file.read_text().strip())
        if _pid_is_alive(pid):
            # vLLM 0.19.1 binds the port (SO_REUSEPORT) long before it listens, so a
            # live pid with a closed port is the normal 2-3 min boot state, not
            # staleness. Port readiness is wait_until_ready's job (/health polling);
            # here only verify the pid still plausibly belongs to our server.
            return _pid_looks_like_vllm_server(pid)

        # Pid is dead — the pid/model/config files are stale; clean up.
        pid_file.unlink(missing_ok=True)
        _model_file(self.port).unlink(missing_ok=True)
        _config_file(self.port).unlink(missing_ok=True)
        return False

    def _server_config(self) -> dict[str, str | bool | int]:
        """Config dict that uniquely identifies a vLLM server's launch parameters."""
        return {
            "model_path": self.model_path,
            "tokenizer_path": self.tokenizer_path or "",
            "enable_lora": self.enable_lora,
            "max_lora_rank": self.max_lora_rank,
            "lora_modules": ",".join(self.lora_modules),
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": str(self.gpu_memory_utilization),
            "language_model_only": self.language_model_only,
            "reasoning_parser": self.reasoning_parser or "",
            "gdn_prefill_backend": self.gdn_prefill_backend or "",
            "tool_call_parser": self.tool_call_parser or "",
            "enable_auto_tool_choice": self.enable_auto_tool_choice,
            "system_start_date": self.system_start_date,
            **HF_OFFLINE_ENV,
        }

    def _running_config(self) -> dict[str, str | bool | int] | None:
        """Read the saved config of the currently running server, if any."""
        cf = _config_file(self.port)
        if cf.exists():
            return json.loads(cf.read_text())
        # Fall back to legacy model-only file
        mf = _model_file(self.port)
        if mf.exists():
            return {
                "model_path": mf.read_text().strip(),
                "tokenizer_path": "",
                "enable_lora": True,
                "max_lora_rank": 64,
                "max_model_len": 131072 // 4,
                "gpu_memory_utilization": "0.95",
                "language_model_only": False,
                "reasoning_parser": "",
                "gdn_prefill_backend": "",
                "tool_call_parser": "openai",
                "enable_auto_tool_choice": True,
            }
        return None

    def ensure_running(self) -> None:
        if self.is_running():
            running_config = self._running_config()
            if running_config == self._server_config():
                logger.info("vllm_already_running", port=self.port, model=self.model_path)
                # is_running() counts a still-booting server (pid alive, port not yet
                # listening) as running, so block on /health before handing it out.
                self.wait_until_ready()
                return
            logger.warning(
                "vllm_config_mismatch",
                port=self.port,
                running=running_config,
                requested=self._server_config(),
            )
            self.stop()

        self.start()
        self.wait_until_ready()

    def start(self) -> None:
        _assert_lora_mapper_patch_is_applied(self.enable_lora or bool(self.lora_modules))
        self._kill_port()

        PID_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)

        stdout_log = LOG_DIR / f"vllm_{self.port}_stdout.log"
        stderr_log = LOG_DIR / f"vllm_{self.port}_stderr.log"

        # Build the command to run this module's _serve() entrypoint
        vllm_python_bin = str(DEFAULT_VLLM_PYTHON_BIN if DEFAULT_VLLM_PYTHON_BIN.exists() else Path(sys.executable))
        cmd = [
            vllm_python_bin,
            __file__,
            "--model",
            self.model_path,
            "--port",
            str(self.port),
            "--host",
            self.host,
            "--max-lora-rank",
            str(self.max_lora_rank),
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
        ]
        if self.tokenizer_path is not None:
            cmd.extend(["--tokenizer-path", self.tokenizer_path])
        if self.language_model_only:
            cmd.append("--language-model-only")
        if self.reasoning_parser is not None:
            cmd.extend(["--reasoning-parser", self.reasoning_parser])
        if self.gdn_prefill_backend is not None:
            cmd.extend(["--gdn-prefill-backend", self.gdn_prefill_backend])
        if self.tool_call_parser is not None:
            cmd.extend(["--tool-call-parser", self.tool_call_parser])
        if self.enable_auto_tool_choice:
            cmd.append("--enable-auto-tool-choice")
        if self.enable_lora:
            cmd.append("--enable-lora")
        for module_spec in self.lora_modules:
            cmd.extend(["--lora-modules", module_spec])

        env = {
            **os.environ,
            **HF_OFFLINE_ENV,
            "VLLM_API_KEY": self.api_key,
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VLLM_SYSTEM_START_DATE": self.system_start_date,
        }

        logger.info(
            "starting_vllm_detached",
            model=self.model_path,
            port=self.port,
            logs=str(LOG_DIR),
            system_start_date=self.system_start_date,
        )

        with open(stdout_log, "w") as out, open(stderr_log, "w") as err:
            proc = subprocess.Popen(cmd, stdout=out, stderr=err, env=env, start_new_session=True)

        # Write PID and config info
        _pid_file(self.port).write_text(str(proc.pid))
        _model_file(self.port).write_text(self.model_path)
        _config_file(self.port).write_text(json.dumps(self._server_config()))

        logger.info("vllm_process_started", pid=proc.pid)

    def wait_until_ready(self) -> None:
        start = time.time()
        pid_file = _pid_file(self.port)

        while time.time() - start < self.wait_timeout:
            # Check process is still alive
            if pid_file.exists():
                pid = int(pid_file.read_text().strip())
                if not _pid_is_alive(pid):
                    stderr_log = LOG_DIR / f"vllm_{self.port}_stderr.log"
                    tail = ""
                    if stderr_log.exists():
                        tail = stderr_log.read_text()[-2000:]
                    raise RuntimeError(f"vLLM process {pid} died. Last stderr:\n{tail}")

            if _server_is_ready(self.port):
                logger.info("vllm_ready", port=self.port)
                return

            logger.info("waiting_for_vllm", port=self.port, elapsed=int(time.time() - start))
            time.sleep(self.wait_interval)

        raise TimeoutError(f"vLLM not ready on port {self.port} within {self.wait_timeout}s")

    def stop(self) -> None:
        pid_file = _pid_file(self.port)
        server_pid: int | None = None
        if pid_file.exists():
            server_pid = int(pid_file.read_text().strip())
            if _pid_is_alive(server_pid):
                logger.info("stopping_vllm", pid=server_pid, port=self.port)
                # The process was started with start_new_session=True, so signal the whole
                # process group to also terminate the multiprocessing-spawned VLLM::EngineCore
                # workers and resource_tracker. Killing only the parent PID leaves these
                # children reparented to init, holding tens of GiB of CUDA memory.
                self._signal_pid_or_group(server_pid, signal.SIGTERM)
                for _ in range(30):
                    if not _pid_is_alive(server_pid):
                        break
                    time.sleep(1)
                else:
                    logger.warning("force_killing_vllm", pid=server_pid)
                    self._signal_pid_or_group(server_pid, signal.SIGKILL)
            pid_file.unlink(missing_ok=True)
            _model_file(self.port).unlink(missing_ok=True)
            _config_file(self.port).unlink(missing_ok=True)
        else:
            self._kill_port()

        # Defensive sweep: vLLM children sometimes survive a parent kill in edge cases
        # (e.g. parent dies before the SIGTERM propagates). Find VLLM::EngineCore
        # processes still listed against the GPU and SIGKILL them so the next vLLM start
        # is not blocked by stale CUDA allocations. Scoped to this server's process
        # group (pgid == server pid, via start_new_session=True) so stopping one server
        # never kills the engines of other servers on the pod (ports 8000/8010/...).
        # Without a pid file the server's pid is unknown — skip the sweep entirely
        # rather than kill foreign engines.
        if server_pid is not None:
            self._kill_engine_core_orphans(server_pid)

        logger.info("vllm_stopped", port=self.port)

    @staticmethod
    def _signal_pid_or_group(pid: int, sig: int) -> None:
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, sig)

    @staticmethod
    def _kill_engine_core_orphans(server_pid: int) -> None:
        # The server is its own process-group leader (start_new_session=True), so its
        # pgid equals its pid and every engine-core child shares that pgid — even after
        # the parent dies, surviving children keep the group id. Only candidates in
        # that group belong to this server.
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return
        for line in result.stdout.splitlines():
            parts = [p.strip() for p in line.split(",", 1)]
            if len(parts) != 2 or parts[1] != "VLLM::EngineCore":
                continue
            try:
                candidate_pid = int(parts[0])
            except ValueError:
                continue
            try:
                if os.getpgid(candidate_pid) != server_pid:
                    continue
            except ProcessLookupError:
                continue
            with contextlib.suppress(ProcessLookupError):
                os.kill(candidate_pid, signal.SIGKILL)

    def _kill_port(self) -> None:
        result = subprocess.run(["lsof", f"-tiTCP:{self.port}", "-sTCP:LISTEN"], capture_output=True, text=True)
        pids = [int(pid_str) for pid_str in result.stdout.strip().split()]
        for pid in pids:
            logger.info("killing_stale_process", pid=pid, port=self.port)
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                logger.info("stale_process_already_exited", pid=pid, port=self.port)
        if pids:
            time.sleep(1)


# --- Standalone server entrypoint (runs in the detached process) ---


def _serve(
    model: str,
    port: int,
    host: str,
    tokenizer_path: str,
    enable_lora: bool,
    max_lora_rank: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    language_model_only: bool,
    reasoning_parser: str | None,
    gdn_prefill_backend: str | None,
    tool_call_parser: str | None,
    enable_auto_tool_choice: bool,
    lora_modules: list[str] | None = None,
) -> None:
    _assert_lora_mapper_patch_is_applied(enable_lora or bool(lora_modules))

    import importlib

    import uvloop

    api_server_module = importlib.import_module("vllm.entrypoints.openai.api_server")
    cli_args_module = importlib.import_module("vllm.entrypoints.openai.cli_args")
    run_server = api_server_module.run_server
    flexible_argument_parser = cli_args_module.FlexibleArgumentParser
    make_arg_parser = cli_args_module.make_arg_parser
    validate_parsed_serve_args = cli_args_module.validate_parsed_serve_args

    parser = make_arg_parser(flexible_argument_parser(prog="vllm serve"))
    args_list = [
        "--model",
        model,
        "--dtype",
        "bfloat16",
        "--host",
        host,
        "--port",
        str(port),
        "--api-key",
        os.environ["VLLM_API_KEY"],
        "--served-model-name",
        "base_model",
        "--no-enable-log-requests",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    if tokenizer_path:
        args_list.extend(["--tokenizer", tokenizer_path])
    if enable_lora:
        args_list.extend(["--enable-lora", "--max-lora-rank", str(max_lora_rank)])
    for module_spec in lora_modules or []:
        args_list.extend(["--lora-modules", module_spec])
    if language_model_only:
        args_list.append("--language-model-only")
    if reasoning_parser is not None:
        args_list.extend(["--reasoning-parser", reasoning_parser])
    if gdn_prefill_backend is not None:
        args_list.extend(["--gdn-prefill-backend", gdn_prefill_backend])

    if tool_call_parser is not None:
        args_list.extend(["--tool-call-parser", tool_call_parser])
    if enable_auto_tool_choice:
        args_list.append("--enable-auto-tool-choice")

    # Thinking mode: always on for Qwen 3.5 4B — see plan.md "Thinking mode: always on".
    # Unknown kwargs are ignored for templates that don't reference enable_thinking (e.g. gpt-oss),
    # so it's safe to pass unconditionally.
    args_list.extend(["--default-chat-template-kwargs", '{"enable_thinking": true}'])

    parsed = parser.parse_args(args_list)
    if getattr(parsed, "model_tag", None):
        parsed.model = parsed.model_tag
    validate_parsed_serve_args(parsed)
    uvloop.run(run_server(parsed))


app = typer.Typer(pretty_exceptions_enable=False)


@app.callback(invoke_without_command=True)
def main(
    model: str = typer.Option("", help="Model path"),
    port: int = typer.Option(DEFAULT_PORT),
    host: str = typer.Option(DEFAULT_HOST),
    tokenizer_path: str = typer.Option(""),
    enable_lora: bool = typer.Option(False),
    max_lora_rank: int = typer.Option(64),
    max_model_len: int = typer.Option(8192),
    gpu_memory_utilization: float | None = typer.Option(
        None, help="vLLM GPU memory fraction; auto-detected per GPU (H100 0.65 / H200 0.75 / B200 0.80) when unset."
    ),
    language_model_only: bool = typer.Option(False),
    reasoning_parser: str | None = typer.Option(None),
    gdn_prefill_backend: str | None = typer.Option(None),
    tool_call_parser: str | None = typer.Option(None),
    enable_auto_tool_choice: bool = typer.Option(False),
    lora_modules: list[str] = typer.Option(  # noqa: B008
        [],
        "--lora-modules",
        help="LoRA adapter spec, e.g. rl=/path/to/adapter. Repeatable.",
    ),
    stop: bool = typer.Option(False, help="Stop the running server on this port"),
    detach: bool = typer.Option(False, help="Start server as detached background process and return immediately"),
) -> None:
    if stop:
        server = VLLMServer(model_path="", port=port)
        server.stop()
        return

    if not model:
        raise typer.BadParameter("--model is required when starting the server")

    if detach:
        server = VLLMServer(
            model_path=model,
            port=port,
            host=host,
            tokenizer_path=tokenizer_path or None,
            enable_lora=enable_lora,
            max_lora_rank=max_lora_rank,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            language_model_only=language_model_only,
            reasoning_parser=reasoning_parser,
            gdn_prefill_backend=gdn_prefill_backend,
            tool_call_parser=tool_call_parser,
            enable_auto_tool_choice=enable_auto_tool_choice,
            lora_modules=lora_modules,
        )
        server.ensure_running()
        return

    resolved_gpu_memory_utilization = (
        gpu_memory_utilization if gpu_memory_utilization is not None else _default_gpu_memory_utilization()
    )
    normalized_lora_modules = _normalize_lora_modules(lora_modules)
    _serve(
        model,
        port,
        host,
        tokenizer_path,
        enable_lora,
        max_lora_rank,
        max_model_len,
        resolved_gpu_memory_utilization,
        language_model_only,
        reasoning_parser,
        gdn_prefill_backend,
        tool_call_parser,
        enable_auto_tool_choice,
        normalized_lora_modules,
    )


if __name__ == "__main__":
    load_dotenv()

    app()
