import json
import os
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rl_diversity_toy_companies.vllm import vllm_server

runner = CliRunner()


def test_vllm_server_cli_preserves_absent_tool_options_as_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_serve(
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
        captured.update(
            {
                "model": model,
                "port": port,
                "tool_call_parser": tool_call_parser,
                "enable_auto_tool_choice": enable_auto_tool_choice,
                "lora_modules": list(lora_modules or []),
            }
        )

    monkeypatch.setattr(vllm_server, "_serve", fake_serve)

    result = runner.invoke(vllm_server.app, ["--model", str(Path("/tmp/model"))])

    assert result.exit_code == 0
    assert captured["model"] == "/tmp/model"
    assert captured["port"] == vllm_server.DEFAULT_PORT
    assert captured["tool_call_parser"] is None
    assert captured["enable_auto_tool_choice"] is False
    assert captured["lora_modules"] == []


def test_vllm_server_cli_threads_lora_modules_through_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_serve(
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
        captured["lora_modules"] = list(lora_modules or [])

    monkeypatch.setattr(vllm_server, "_serve", fake_serve)

    result = runner.invoke(
        vllm_server.app,
        [
            "--model",
            str(Path("/tmp/model")),
            "--lora-modules",
            "rl=/tmp/adapter",
            "--lora-modules",
            "sft=/tmp/sft_adapter",
        ],
    )

    assert result.exit_code == 0
    assert captured["lora_modules"] == ["rl=/tmp/adapter", "sft=/tmp/sft_adapter"]


def test_lora_module_spec_checkpoint_root_resolves_to_adapter_subdir(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    adapter_dir = checkpoint_dir / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    module_spec = vllm_server._normalize_lora_module_spec(f"rl={checkpoint_dir}")

    assert module_spec == f"rl={adapter_dir}"


def test_lora_module_spec_adapter_dir_stays_unchanged(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    module_spec = vllm_server._normalize_lora_module_spec(f"rl={adapter_dir}")

    assert module_spec == f"rl={adapter_dir}"


def test_vllm_server_cli_normalizes_checkpoint_root_lora_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    adapter_dir = checkpoint_dir / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_serve(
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
        captured["lora_modules"] = list(lora_modules or [])

    monkeypatch.setattr(vllm_server, "_serve", fake_serve)

    result = runner.invoke(
        vllm_server.app,
        [
            "--model",
            str(Path("/tmp/model")),
            "--lora-modules",
            f"rl={checkpoint_dir}",
        ],
    )

    assert result.exit_code == 0
    assert captured["lora_modules"] == [f"rl={adapter_dir}"]


def test_vllm_server_kill_port_only_targets_listeners(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []
    killed_processes: list[tuple[int, int]] = []

    def fake_run(command: list[str], capture_output: bool, text: bool) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="123\n456\n")

    def fake_kill(pid: int, signal_number: int) -> None:
        killed_processes.append((pid, signal_number))

    monkeypatch.setattr(vllm_server.subprocess, "run", fake_run)
    monkeypatch.setattr(vllm_server.os, "kill", fake_kill)
    monkeypatch.setattr(vllm_server.time, "sleep", lambda seconds: None)

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)
    server._kill_port()

    assert commands == [["lsof", "-tiTCP:8000", "-sTCP:LISTEN"]]
    assert killed_processes == [(123, vllm_server.signal.SIGKILL), (456, vllm_server.signal.SIGKILL)]


def test_vllm_server_start_forces_huggingface_offline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_env: dict[str, str] = {}

    class FakeProcess:
        pid = 123

    def fake_popen(
        _cmd: list[str],
        stdout: object,
        stderr: object,
        env: dict[str, str],
        start_new_session: bool,
    ) -> FakeProcess:
        captured_env.update(env)
        assert start_new_session
        return FakeProcess()

    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path / "pid")
    monkeypatch.setattr(vllm_server, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(vllm_server, "installed_qwen3_vl_patch_is_applied", lambda: True)
    monkeypatch.setattr(vllm_server.VLLMServer, "_kill_port", lambda self: None)
    monkeypatch.setattr(vllm_server.subprocess, "Popen", fake_popen)

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)
    server.start()

    assert captured_env["HF_HUB_OFFLINE"] == "1"
    assert captured_env["TRANSFORMERS_OFFLINE"] == "1"
    config = json.loads((tmp_path / "pid" / "vllm_8000.config.json").read_text(encoding="utf-8"))
    assert config["HF_HUB_OFFLINE"] == "1"
    assert config["TRANSFORMERS_OFFLINE"] == "1"


def test_vllm_server_start_refuses_lora_when_mapper_patch_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    was_kill_port_called = False

    def fake_kill_port(_server: vllm_server.VLLMServer) -> None:
        nonlocal was_kill_port_called
        was_kill_port_called = True

    monkeypatch.setattr(vllm_server, "installed_qwen3_vl_patch_is_applied", lambda: False)
    monkeypatch.setattr(vllm_server.VLLMServer, "_kill_port", fake_kill_port)

    server = vllm_server.VLLMServer(model_path="/tmp/model", enable_lora=True)

    with pytest.raises(RuntimeError, match="Qwen3-VL LoRA mapper patch is missing"):
        server.start()

    assert not was_kill_port_called


def test_vllm_server_start_skips_mapper_patch_guard_without_lora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeProcess:
        pid = 123

    def fail_if_checked() -> bool:
        raise AssertionError("LoRA patch guard should not run when LoRA is disabled")

    def fake_popen(
        _cmd: list[str],
        stdout: object,
        stderr: object,
        env: dict[str, str],
        start_new_session: bool,
    ) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(vllm_server, "installed_qwen3_vl_patch_is_applied", fail_if_checked)
    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path / "pid")
    monkeypatch.setattr(vllm_server, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(vllm_server.VLLMServer, "_kill_port", lambda self: None)
    monkeypatch.setattr(vllm_server.subprocess, "Popen", fake_popen)

    server = vllm_server.VLLMServer(model_path="/tmp/model", enable_lora=False, gpu_memory_utilization=0.5)
    server.start()


def test_vllm_server_init_resolves_default_gpu_memory_utilization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vllm_server, "_default_gpu_memory_utilization", lambda: 0.42)

    server = vllm_server.VLLMServer(model_path="/tmp/model")

    assert server.gpu_memory_utilization == 0.42


def test_vllm_server_init_keeps_explicit_gpu_memory_utilization(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called() -> float:
        raise AssertionError("auto-detect must not run when an explicit value is passed")

    monkeypatch.setattr(vllm_server, "_default_gpu_memory_utilization", fail_if_called)

    server = vllm_server.VLLMServer(model_path="/tmp/model", gpu_memory_utilization=0.5)

    assert server.gpu_memory_utilization == 0.5


@pytest.mark.parametrize(
    ("device_name", "expected_utilization"),
    [
        ("NVIDIA B200", 0.80),
        ("NVIDIA H200", 0.75),
        ("NVIDIA H100 80GB HBM3", 0.65),
    ],
)
def test_default_gpu_memory_utilization_maps_device_names(
    monkeypatch: pytest.MonkeyPatch, device_name: str, expected_utilization: float
) -> None:
    def fake_run(command: list[str], capture_output: bool, text: bool, check: bool) -> subprocess.CompletedProcess[str]:
        assert command[0] == "nvidia-smi"
        return subprocess.CompletedProcess(command, 0, stdout=f"{device_name}\n")

    monkeypatch.setattr(vllm_server.subprocess, "run", fake_run)

    assert vllm_server._default_gpu_memory_utilization() == expected_utilization


def test_default_gpu_memory_utilization_without_working_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], capture_output: bool, text: bool, check: bool) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, stdout="")

    monkeypatch.setattr(vllm_server.subprocess, "run", fake_run)

    assert vllm_server._default_gpu_memory_utilization() == 0.65


def test_default_gpu_memory_utilization_without_nvidia_smi_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], capture_output: bool, text: bool, check: bool) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(vllm_server.subprocess, "run", fake_run)

    assert vllm_server._default_gpu_memory_utilization() == 0.65


def test_vllm_server_cli_resolves_default_gpu_memory_utilization(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_serve(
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
        captured["gpu_memory_utilization"] = gpu_memory_utilization

    monkeypatch.setattr(vllm_server, "_serve", fake_serve)
    monkeypatch.setattr(vllm_server, "_default_gpu_memory_utilization", lambda: 0.42)

    result = runner.invoke(vllm_server.app, ["--model", str(Path("/tmp/model"))])

    assert result.exit_code == 0
    assert captured["gpu_memory_utilization"] == 0.42


def test_vllm_server_cli_keeps_explicit_gpu_memory_utilization(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_serve(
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
        captured["gpu_memory_utilization"] = gpu_memory_utilization

    def fail_if_called() -> float:
        raise AssertionError("auto-detect must not run when --gpu-memory-utilization is passed")

    monkeypatch.setattr(vllm_server, "_serve", fake_serve)
    monkeypatch.setattr(vllm_server, "_default_gpu_memory_utilization", fail_if_called)

    result = runner.invoke(vllm_server.app, ["--model", str(Path("/tmp/model")), "--gpu-memory-utilization", "0.9"])

    assert result.exit_code == 0
    assert captured["gpu_memory_utilization"] == 0.9


def _write_server_state_files(port: int, pid: int) -> None:
    vllm_server._pid_file(port).write_text(str(pid))
    vllm_server._model_file(port).write_text("/tmp/model")
    vllm_server._config_file(port).write_text("{}")


def test_is_running_true_for_live_pid_before_port_listens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path)
    _write_server_state_files(8000, 123)
    monkeypatch.setattr(vllm_server, "_pid_is_alive", lambda pid: True)
    monkeypatch.setattr(vllm_server, "_pid_looks_like_vllm_server", lambda pid: True)

    def fail_port_probe(port: int) -> bool:
        raise AssertionError("a live pid must not be gated on the port probe (boot window)")

    monkeypatch.setattr(vllm_server, "_port_is_open", fail_port_probe)

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)

    assert server.is_running()
    assert vllm_server._pid_file(8000).exists()
    assert vllm_server._model_file(8000).exists()
    assert vllm_server._config_file(8000).exists()


def test_is_running_dead_pid_cleans_up_state_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path)
    _write_server_state_files(8000, 123)
    monkeypatch.setattr(vllm_server, "_pid_is_alive", lambda pid: False)

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)

    assert not server.is_running()
    assert not vllm_server._pid_file(8000).exists()
    assert not vllm_server._model_file(8000).exists()
    assert not vllm_server._config_file(8000).exists()


def test_is_running_false_for_recycled_pid_without_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path)
    _write_server_state_files(8000, 123)
    monkeypatch.setattr(vllm_server, "_pid_is_alive", lambda pid: True)
    monkeypatch.setattr(vllm_server, "_pid_looks_like_vllm_server", lambda pid: False)

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)

    assert not server.is_running()
    assert vllm_server._pid_file(8000).exists()


def test_pid_cmdline_reads_own_process() -> None:
    assert "python" in vllm_server._pid_cmdline(os.getpid()).lower()


def test_pid_cmdline_empty_for_dead_pid() -> None:
    child = subprocess.Popen(["true"])
    child.wait()

    assert vllm_server._pid_cmdline(child.pid) == ""
    assert not vllm_server._pid_looks_like_vllm_server(child.pid)


def test_ensure_running_waits_for_health_when_adopting_matching_server(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[bool] = []

    def fail_start(self: vllm_server.VLLMServer) -> None:
        raise AssertionError("a matching running server must not be double-booted")

    monkeypatch.setattr(vllm_server.VLLMServer, "is_running", lambda self: True)
    monkeypatch.setattr(vllm_server.VLLMServer, "_running_config", lambda self: self._server_config())
    monkeypatch.setattr(vllm_server.VLLMServer, "wait_until_ready", lambda self: waits.append(True))
    monkeypatch.setattr(vllm_server.VLLMServer, "start", fail_start)

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)
    server.ensure_running()

    assert waits == [True]


def test_kill_engine_core_orphans_only_kills_own_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []

    def fake_run(command: list[str], capture_output: bool, text: bool, check: bool) -> subprocess.CompletedProcess[str]:
        stdout = "111, VLLM::EngineCore\n222, VLLM::EngineCore\n333, python\n444, VLLM::EngineCore\n"
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    def fake_getpgid(pid: int) -> int:
        process_groups = {111: 42, 222: 999}
        if pid not in process_groups:
            # pid 444 exited between the nvidia-smi query and the pgid check
            raise ProcessLookupError(pid)
        return process_groups[pid]

    monkeypatch.setattr(vllm_server.subprocess, "run", fake_run)
    monkeypatch.setattr(vllm_server.os, "getpgid", fake_getpgid)
    monkeypatch.setattr(vllm_server.os, "kill", lambda pid, sig: killed.append((pid, sig)))

    vllm_server.VLLMServer._kill_engine_core_orphans(42)

    assert killed == [(111, vllm_server.signal.SIGKILL)]


def test_stop_without_pid_file_skips_engine_core_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kill_port_calls: list[bool] = []

    def fail_sweep(server_pid: int) -> None:
        raise AssertionError("the engine-core sweep must not run when the server pid is unknown")

    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path)
    monkeypatch.setattr(vllm_server.VLLMServer, "_kill_port", lambda self: kill_port_calls.append(True))
    monkeypatch.setattr(vllm_server.VLLMServer, "_kill_engine_core_orphans", staticmethod(fail_sweep))

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)
    server.stop()

    assert kill_port_calls == [True]


def test_stop_with_pid_file_scopes_sweep_to_server_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    swept_pids: list[int] = []

    monkeypatch.setattr(vllm_server, "PID_DIR", tmp_path)
    _write_server_state_files(8000, 4242)
    monkeypatch.setattr(vllm_server, "_pid_is_alive", lambda pid: False)
    monkeypatch.setattr(
        vllm_server.VLLMServer,
        "_kill_engine_core_orphans",
        staticmethod(lambda server_pid: swept_pids.append(server_pid)),
    )

    server = vllm_server.VLLMServer(model_path="/tmp/model", port=8000, gpu_memory_utilization=0.5)
    server.stop()

    assert swept_pids == [4242]
    assert not vllm_server._pid_file(8000).exists()
