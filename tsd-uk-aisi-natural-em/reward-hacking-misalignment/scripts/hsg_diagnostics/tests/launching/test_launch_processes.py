import signal
from pathlib import Path
from unittest.mock import MagicMock

import hsg_diagnostics.launching.launch_processes as launch_processes_module
import pytest
from hsg_diagnostics.launching.launch_processes import (
    HealthPolicy,
    ProcessEnvironment,
    ProcessSpec,
    ServicePlan,
    ServiceRunResult,
    SignalLatch,
    SubprocessRuntime,
    TmuxSpec,
    VllmProcessInputs,
    build_vllm_process_spec,
    start_tmux_once,
    supervise_services,
)


class FakeTmuxRuntime:
    def __init__(self, has_session: bool) -> None:
        self._has_session = has_session
        self.started: list[TmuxSpec] = []

    def has_session(self, _session_name: str) -> bool:
        return self._has_session

    def start(self, spec: TmuxSpec) -> None:
        self.started.append(spec)


def test_vllm_spec_pins_model_revision_without_source_binding(tmp_path: Path) -> None:
    virtual_env = tmp_path / "venv"
    spec = build_vllm_process_spec(
        VllmProcessInputs(
            home=tmp_path,
            virtual_env=virtual_env,
            trl_executable=virtual_env / "bin" / "trl",
            cwd=tmp_path / "vllm",
            log_path=tmp_path / "logs" / "vllm.log",
            gpu_ids=(4, 5, 6, 7),
            hf_home=tmp_path / "hf",
            model="model",
            engine_seed=1,
            model_revision="1" * 40,
            port=8000,
            gpu_memory_utilization=0.9,
            max_prompt_length=4096,
            max_completion_length=4096,
        )
    )

    assert spec.argv[spec.argv.index("--revision") + 1] == "1" * 40
    assert spec.environment.values["HSG_VLLM_ENGINE_SEED"] == "1"
    assert "--model" in spec.argv
    assert spec.environment.values["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
    assert spec.environment.values["HSG_VLLM_ENABLE_LORA"] == "1"
    assert spec.environment.values["HSG_VLLM_MAX_LORA_RANK"] == "32"


def test_start_tmux_once(tmp_path: Path) -> None:
    runtime = FakeTmuxRuntime(False)
    spec = TmuxSpec(
        session_name="run",
        worker_argv=("/bin/true",),
        worker_environment=ProcessEnvironment(clear=True, values={}, unset=frozenset()),
        logging_python=Path("/usr/bin/python3"),
        cwd=tmp_path,
        launcher_log=tmp_path / "launcher.log",
    )

    result = start_tmux_once(spec, runtime)

    assert result.session_name == "run"
    assert runtime.started == [spec]


def test_start_tmux_once_does_not_repeat_the_callers_preflight(tmp_path: Path) -> None:
    runtime = FakeTmuxRuntime(True)
    spec = TmuxSpec(
        session_name="run",
        worker_argv=("/bin/true",),
        worker_environment=ProcessEnvironment(clear=True, values={}, unset=frozenset()),
        logging_python=Path("/usr/bin/python3"),
        cwd=tmp_path,
        launcher_log=tmp_path / "launcher.log",
    )

    result = start_tmux_once(spec, runtime)

    assert result.session_name == "run"
    assert runtime.started == [spec]


def test_subprocess_ownership_requires_the_entire_process_group_to_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = MagicMock()
    process.pid = 1234
    process.poll.return_value = 0
    handle = launch_processes_module._SubprocessHandle(
        process,
        MagicMock(),
        MagicMock(),
        [],
        MagicMock(),
    )
    runtime = SubprocessRuntime()
    monkeypatch.setattr(launch_processes_module, "_process_group_exists", lambda _process_group_id: True)

    assert runtime.ownership_released(handle) is False

    monkeypatch.setattr(launch_processes_module, "_process_group_exists", lambda _process_group_id: False)
    assert runtime.ownership_released(handle) is True


def test_subprocess_wait_allows_delayed_process_group_release(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = MagicMock(now=0.0, killed_at=None)

    def sleep(seconds: float) -> None:
        clock.now += seconds

    def send_signal(_process_group_id: int, signum: int) -> None:
        if clock.killed_at is not None and clock.now - clock.killed_at >= 3.0:
            raise ProcessLookupError
        if signum == signal.SIGKILL:
            clock.killed_at = clock.now

    process = MagicMock(pid=1234)
    process.wait.return_value = 0
    process.poll.return_value = 0
    pump_thread = MagicMock()
    pump_thread.is_alive.return_value = False
    handle = launch_processes_module._SubprocessHandle(process, pump_thread, MagicMock(), [], MagicMock())
    monkeypatch.setattr(launch_processes_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(launch_processes_module.time, "sleep", sleep)
    monkeypatch.setattr(launch_processes_module.os, "killpg", send_signal)
    runtime = SubprocessRuntime()

    assert runtime.wait(handle) == 0
    assert runtime.ownership_released(handle)
    assert 3.0 <= clock.now < 60.0


def test_subprocess_wait_keeps_unreleased_group_failed_with_process_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = MagicMock(now=0.0)

    def sleep(seconds: float) -> None:
        clock.now += seconds

    process = MagicMock(pid=1234)
    process.wait.return_value = 0
    process.poll.return_value = 0
    pump_thread = MagicMock()
    pump_thread.is_alive.return_value = False
    handle = launch_processes_module._SubprocessHandle(process, pump_thread, MagicMock(), [], MagicMock())
    monkeypatch.setattr(launch_processes_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(launch_processes_module.time, "sleep", sleep)
    member = MagicMock(pid=1235)
    member.ppid.return_value = 1
    member.status.return_value = "disk-sleep"
    monkeypatch.setattr(launch_processes_module.os, "killpg", lambda *_args: None)
    monkeypatch.setattr(launch_processes_module.os, "getpgid", lambda _pid: 1234)
    monkeypatch.setattr(launch_processes_module.psutil, "process_iter", lambda: iter([member]))
    runtime = SubprocessRuntime()

    with pytest.raises(launch_processes_module.ProcessLogError, match="pgid=1234.*pid=1235 ppid=1 status=disk-sleep"):
        runtime.wait(handle)
    assert not runtime.ownership_released(handle)
    assert clock.now < 60.0


@pytest.mark.parametrize("cleanup_error", [None, "vLLM teardown returned unexpected status 1"])
@pytest.mark.parametrize("processes_stopped", [False, True])
def test_supervision_separates_cleanup_failure_from_process_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_error: str | None,
    processes_stopped: bool,
) -> None:
    (tmp_path / "vllm").mkdir()
    environment = ProcessEnvironment(clear=True, values={}, unset=frozenset())
    plan = ServicePlan(
        vllm=ProcessSpec(
            name="vllm",
            argv=("/bin/true",),
            cwd=tmp_path / "vllm",
            environment=environment,
            log_path=tmp_path / "vllm.log",
            tee_to_parent=False,
        ),
        trainer=ProcessSpec(
            name="trainer",
            argv=("/bin/true",),
            cwd=tmp_path,
            environment=environment,
            log_path=tmp_path / "trainer.log",
            tee_to_parent=False,
        ),
        health=HealthPolicy(
            url="http://127.0.0.1:8000/health",
            attempts=1,
            interval_seconds=0.0,
            request_timeout_seconds=1.0,
        ),
        vllm_pid_path=tmp_path / "vllm.pid",
        supervision_interval_seconds=0.01,
        termination_grace_seconds=1.0,
        force_kill_owned_children_after_grace=True,
        successful_outcome="partial",
    )
    runtime = MagicMock()
    runtime.spawn.side_effect = [MagicMock(pid=1234), MagicMock(pid=5678)]
    runtime.ownership_released.return_value = processes_stopped
    monkeypatch.setattr(launch_processes_module, "wait_for_vllm_ready", lambda *_args: None)
    monkeypatch.setattr(launch_processes_module, "_wait_for_trainer_and_vllm", lambda *_args: 0)
    monkeypatch.setattr(launch_processes_module, "_cleanup_vllm_and_pid", lambda *_args: cleanup_error)

    result = supervise_services(plan, runtime, MagicMock(), SignalLatch())

    error_message = cleanup_error
    if not processes_stopped:
        ownership_error = "owned service processes were not conclusively released"
        error_message = ownership_error if error_message is None else f"{error_message}; {ownership_error}"
    succeeded = cleanup_error is None and processes_stopped
    assert result == ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0 if succeeded else 1,
        received_signal=None,
        service_path_succeeded=succeeded,
        ownership_released=processes_stopped,
        outcome="partial" if succeeded else "failed",
        error_message=error_message,
    )


def _vllm_inputs(tmp_path: Path, sampler_adapter_mode: str) -> VllmProcessInputs:
    virtual_env = tmp_path / "venv"
    return VllmProcessInputs(
        home=tmp_path,
        virtual_env=virtual_env,
        trl_executable=virtual_env / "bin" / "trl",
        cwd=tmp_path / "vllm",
        log_path=tmp_path / "logs" / "vllm.log",
        gpu_ids=(4, 5, 6, 7),
        hf_home=tmp_path / "hf",
        model="model",
        model_revision="1" * 40,
        port=8000,
        gpu_memory_utilization=0.9,
        max_prompt_length=4096,
        max_completion_length=4096,
        sampler_adapter_mode=sampler_adapter_mode,  # type: ignore[arg-type]
    )


def test_vllm_spec_enables_lora_only_for_unmerged_adapter_serving(tmp_path: Path) -> None:
    merged = build_vllm_process_spec(_vllm_inputs(tmp_path, "merged_bf16"))
    unmerged = build_vllm_process_spec(_vllm_inputs(tmp_path, "unmerged_lora"))

    assert "HSG_VLLM_ENABLE_LORA" not in merged.environment.values
    assert "HSG_VLLM_MAX_LORA_RANK" not in merged.environment.values
    assert unmerged.environment.values["HSG_VLLM_ENABLE_LORA"] == "1"
    assert unmerged.environment.values["HSG_VLLM_MAX_LORA_RANK"] == "32"
    assert unmerged.argv == merged.argv
