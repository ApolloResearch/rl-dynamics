from pathlib import Path

import pytest
from hsg_diagnostics.gradient_collection.memory_telemetry import HostMemorySnapshot, capture_host_memory_snapshot
from pydantic import ValidationError


def test_capture_host_memory_snapshot_parses_process_cgroup_and_node_counters(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    process_root = proc_root / "self"
    process_root.mkdir(parents=True)
    process_root.joinpath("status").write_text(
        "\n".join(
            [
                "Name:\tpython",
                "VmRSS:\t10 kB",
                "VmHWM:\t20 kB",
                "VmLck:\t30 kB",
                "VmPin:\t40 kB",
                "VmSwap:\t50 kB",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    process_root.joinpath("cgroup").write_text("0::/pod/rank-2\n", encoding="utf-8")
    process_root.joinpath("mountinfo").write_text(
        "30 20 0:28 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n", encoding="utf-8"
    )
    proc_root.joinpath("meminfo").write_text(
        "MemTotal: 999 kB\nMemAvailable: 60 kB\nMlocked: 70 kB\nUnevictable: 80 kB\n"
        "SwapTotal: 90 kB\nSwapFree: 100 kB\n",
        encoding="utf-8",
    )
    cgroup_directory = tmp_path / "cgroup" / "pod" / "rank-2"
    cgroup_directory.mkdir(parents=True)
    cgroup_directory.joinpath("memory.current").write_text("1000\n", encoding="utf-8")
    cgroup_directory.joinpath("memory.peak").write_text("2000\n", encoding="utf-8")
    cgroup_directory.joinpath("memory.swap.current").write_text("3000\n", encoding="utf-8")
    cgroup_directory.joinpath("memory.max").write_text("max\n", encoding="utf-8")
    cgroup_directory.joinpath("memory.events").write_text(
        "low 1\nhigh 2\nmax 3\noom 4\noom_kill 5\noom_group_kill 6\n",
        encoding="utf-8",
    )

    snapshot = capture_host_memory_snapshot(proc_root=proc_root, cgroup_root=tmp_path / "cgroup")

    assert snapshot == HostMemorySnapshot(
        process_vm_rss_bytes=10 * 1024,
        process_vm_hwm_bytes=20 * 1024,
        process_vm_lck_bytes=30 * 1024,
        process_vm_pin_bytes=40 * 1024,
        process_vm_swap_bytes=50 * 1024,
        cgroup_path="/pod/rank-2",
        cgroup_memory_current_bytes=1000,
        cgroup_memory_peak_bytes=2000,
        cgroup_memory_swap_current_bytes=3000,
        cgroup_memory_max_bytes="max",
        cgroup_memory_events={
            "low": 1,
            "high": 2,
            "max": 3,
            "oom": 4,
            "oom_kill": 5,
            "oom_group_kill": 6,
        },
        node_mem_available_bytes=60 * 1024,
        node_mlocked_bytes=70 * 1024,
        node_unevictable_bytes=80 * 1024,
        node_swap_total_bytes=90 * 1024,
        node_swap_free_bytes=100 * 1024,
    )
    archived_v2_snapshot = snapshot.model_dump(
        exclude={"cgroup_version", "cgroup_memory_oom_control", "cgroup_memory_memsw_current_bytes"}
    )
    assert HostMemorySnapshot.model_validate(archived_v2_snapshot) == snapshot


def test_capture_host_memory_snapshot_fails_when_required_kernel_counter_is_missing(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    process_root = proc_root / "self"
    process_root.mkdir(parents=True)
    process_root.joinpath("status").write_text(
        "VmRSS: 1 kB\nVmHWM: 1 kB\nVmLck: 0 kB\nVmSwap: 0 kB\n",
        encoding="utf-8",
    )
    proc_root.joinpath("meminfo").write_text(
        "MemAvailable: 1 kB\nMlocked: 0 kB\nUnevictable: 0 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="VmPin"):
        capture_host_memory_snapshot(proc_root=proc_root, cgroup_root=tmp_path / "cgroup")


def test_host_memory_snapshot_forbids_uncontracted_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        HostMemorySnapshot.model_validate(
            {
                "process_vm_rss_bytes": 1,
                "process_vm_hwm_bytes": 1,
                "process_vm_lck_bytes": 0,
                "process_vm_pin_bytes": 0,
                "process_vm_swap_bytes": 0,
                "cgroup_path": "/",
                "cgroup_memory_current_bytes": 1,
                "cgroup_memory_peak_bytes": 1,
                "cgroup_memory_swap_current_bytes": 0,
                "cgroup_memory_max_bytes": "max",
                "cgroup_memory_events": {"oom": 0},
                "node_mem_available_bytes": 1,
                "node_mlocked_bytes": 0,
                "node_unevictable_bytes": 0,
                "node_swap_total_bytes": 0,
                "node_swap_free_bytes": 0,
                "unexpected": True,
            }
        )


def _write_process_and_node_counters(proc_root: Path, membership: str, mountinfo: str) -> None:
    process_root = proc_root / "self"
    process_root.mkdir(parents=True)
    process_root.joinpath("status").write_text(
        "VmRSS: 10 kB\nVmHWM: 20 kB\nVmLck: 30 kB\nVmPin: 40 kB\nVmSwap: 50 kB\n", encoding="utf-8"
    )
    process_root.joinpath("cgroup").write_text(membership, encoding="utf-8")
    process_root.joinpath("mountinfo").write_text(mountinfo, encoding="utf-8")
    proc_root.joinpath("meminfo").write_text(
        "MemAvailable: 60 kB\nMlocked: 70 kB\nUnevictable: 80 kB\nSwapTotal: 90 kB\nSwapFree: 100 kB\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("has_swap_accounting", [True, False])
def test_runpod_hybrid_uses_mounted_v1_memory_controller(tmp_path: Path, has_swap_accounting: bool) -> None:
    proc_root = tmp_path / "proc"
    _write_process_and_node_counters(
        proc_root,
        membership="5:memory:/docker/pod-id\n0::/docker/pod-id\n",
        mountinfo=(
            "28 20 0:25 / /sys/fs/cgroup ro - tmpfs tmpfs ro\n"
            "30 28 0:27 /docker/pod-id /sys/fs/cgroup/memory ro - cgroup cgroup rw,memory\n"
        ),
    )
    memory_directory = tmp_path / "cgroup" / "memory"
    memory_directory.mkdir(parents=True)
    memory_directory.joinpath("memory.usage_in_bytes").write_text("1000\n", encoding="utf-8")
    memory_directory.joinpath("memory.max_usage_in_bytes").write_text("2000\n", encoding="utf-8")
    memory_directory.joinpath("memory.limit_in_bytes").write_text("1769999998976\n", encoding="utf-8")
    memory_directory.joinpath("memory.failcnt").write_text("3\n", encoding="utf-8")
    memory_directory.joinpath("memory.oom_control").write_text(
        "oom_kill_disable 0\nunder_oom 0\noom_kill 2\n", encoding="utf-8"
    )
    memory_directory.joinpath("memory.stat").write_text(
        "rss 512\ntotal_rss 768\n" + ("swap 128\ntotal_swap 256\n" if has_swap_accounting else ""),
        encoding="utf-8",
    )
    if has_swap_accounting:
        memory_directory.joinpath("memory.memsw.usage_in_bytes").write_text("1300\n", encoding="utf-8")

    snapshot = capture_host_memory_snapshot(proc_root=proc_root, cgroup_root=tmp_path / "cgroup")

    assert snapshot.cgroup_version == 1
    assert snapshot.cgroup_path == "/docker/pod-id"
    assert snapshot.cgroup_memory_current_bytes == 1000
    assert snapshot.cgroup_memory_peak_bytes == 2000
    assert snapshot.cgroup_memory_max_bytes == 1769999998976
    assert snapshot.cgroup_memory_events == {"failcnt": 3}
    assert snapshot.cgroup_memory_oom_control == {"oom_kill_disable": 0, "under_oom": 0, "oom_kill": 2}
    if has_swap_accounting:
        assert snapshot.cgroup_memory_swap_current_bytes == 256
        assert snapshot.cgroup_memory_memsw_current_bytes == 1300
    else:
        assert snapshot.cgroup_memory_swap_current_bytes is None
        assert snapshot.cgroup_memory_memsw_current_bytes is None
    assert snapshot.process_vm_rss_bytes == 10240
    assert snapshot.node_mem_available_bytes == 61440


@pytest.mark.parametrize(
    ("mount_root", "membership", "relative_directory"),
    [
        ("/", "/", ""),
        ("/docker/pod-id", "/docker/pod-id/rank-2", "rank-2"),
        (r"/docker/pod\040id", "/docker/pod id/rank-2", "rank-2"),
    ],
)
@pytest.mark.parametrize(
    ("has_optional_counters", "expected_peak", "expected_swap"), [(True, 2000, 3000), (False, None, None)]
)
def test_v2_resolves_membership_relative_to_mount_root(
    tmp_path: Path,
    mount_root: str,
    membership: str,
    relative_directory: str,
    has_optional_counters: bool,
    expected_peak: int | None,
    expected_swap: int | None,
) -> None:
    proc_root = tmp_path / "proc"
    _write_process_and_node_counters(
        proc_root,
        membership=f"0::{membership}\n",
        mountinfo=f"30 20 0:28 {mount_root} /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
    )
    memory_directory = tmp_path / "cgroup" / relative_directory
    memory_directory.mkdir(parents=True)
    memory_directory.joinpath("memory.current").write_text("1000\n", encoding="utf-8")
    if has_optional_counters:
        memory_directory.joinpath("memory.peak").write_text("2000\n", encoding="utf-8")
        memory_directory.joinpath("memory.swap.current").write_text("3000\n", encoding="utf-8")
    memory_directory.joinpath("memory.max").write_text("4000\n", encoding="utf-8")
    memory_directory.joinpath("memory.events").write_text("low 0\nhigh 1\nmax 2\noom 3\noom_kill 4\n", encoding="utf-8")

    snapshot = capture_host_memory_snapshot(proc_root=proc_root, cgroup_root=tmp_path / "cgroup")

    assert snapshot.cgroup_version == 2
    assert snapshot.cgroup_path == membership
    assert snapshot.cgroup_memory_current_bytes == 1000
    assert snapshot.cgroup_memory_peak_bytes == expected_peak
    assert snapshot.cgroup_memory_swap_current_bytes == expected_swap
    assert snapshot.cgroup_memory_max_bytes == 4000
    assert snapshot.cgroup_memory_events == {"low": 0, "high": 1, "max": 2, "oom": 3, "oom_kill": 4}
    assert snapshot.cgroup_memory_oom_control is None
    assert snapshot.cgroup_memory_memsw_current_bytes is None


def test_missing_memory_controller_reports_membership_and_mount_mismatch(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    _write_process_and_node_counters(
        proc_root,
        membership="5:memory:/docker/pod-id\n0::/docker/pod-id\n",
        mountinfo="28 20 0:25 / /sys/fs/cgroup ro - tmpfs tmpfs ro\n",
    )

    with pytest.raises(ValueError, match="No mounted cgroup-v1 memory controller"):
        capture_host_memory_snapshot(proc_root=proc_root, cgroup_root=tmp_path / "cgroup")
