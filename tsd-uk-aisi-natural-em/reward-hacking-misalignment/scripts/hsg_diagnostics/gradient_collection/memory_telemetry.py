"""Read a snapshot of host memory use from Linux system files.

The snapshot reports current and peak process memory, locked and pinned memory, swap use,
control-group limits and events, and machine-wide available memory and swap, all in bytes.
Callers can supply alternate ``/proc`` and ``/sys/fs/cgroup`` roots for tests. Missing or
malformed required fields raise an error.
"""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class HostMemorySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    process_vm_rss_bytes: int
    process_vm_hwm_bytes: int
    process_vm_lck_bytes: int
    process_vm_pin_bytes: int
    process_vm_swap_bytes: int
    cgroup_path: str
    # Snapshots written before version detection supported only cgroup v2.
    cgroup_version: Literal[1, 2] = 2
    cgroup_memory_current_bytes: int
    cgroup_memory_peak_bytes: int | None
    cgroup_memory_swap_current_bytes: int | None
    cgroup_memory_max_bytes: int | Literal["max"]
    # v2: memory.events keys; v1: failcnt. These are not interchangeable event counters.
    cgroup_memory_events: dict[str, int]
    cgroup_memory_oom_control: dict[str, int] | None = None
    cgroup_memory_memsw_current_bytes: int | None = None
    node_mem_available_bytes: int
    node_mlocked_bytes: int
    node_unevictable_bytes: int
    node_swap_total_bytes: int
    node_swap_free_bytes: int


class _CgroupLocation(BaseModel):
    version: Literal[1, 2]
    membership: Path
    mount_root: Path
    directory: Path


def capture_host_memory_snapshot(
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    pid: str = "self",
) -> HostMemorySnapshot:
    process_fields = _read_kib_fields(
        proc_root / pid / "status",
        required=("VmRSS", "VmHWM", "VmLck", "VmPin", "VmSwap"),
    )
    node_fields = _read_kib_fields(
        proc_root / "meminfo",
        required=("MemAvailable", "Mlocked", "Unevictable", "SwapTotal", "SwapFree"),
    )
    location = _read_cgroup_location(proc_root / pid, cgroup_root)
    directory = location.directory
    memory_oom_control: dict[str, int] | None = None
    memory_memsw: int | None = None
    if location.version == 2:
        memory_current = int(_read_scalar_text(directory / "memory.current"))
        # Older v2 kernels lack memory.peak; swap accounting can also be disabled.
        memory_peak = _read_optional_counter(directory / "memory.peak")
        memory_swap = _read_optional_counter(directory / "memory.swap.current")
        memory_max_text = _read_scalar_text(directory / "memory.max")
        memory_events = _read_keyed_ints(directory / "memory.events")
    else:
        memory_current = int(_read_scalar_text(directory / "memory.usage_in_bytes"))
        memory_peak = int(_read_scalar_text(directory / "memory.max_usage_in_bytes"))
        memory_max_text = _read_scalar_text(directory / "memory.limit_in_bytes")
        memory_events = {"failcnt": int(_read_scalar_text(directory / "memory.failcnt"))}
        memory_oom_control = _read_keyed_ints(directory / "memory.oom_control")
        memory_memsw = _read_optional_counter(directory / "memory.memsw.usage_in_bytes")
        # The hierarchical swap counter avoids subtracting two non-atomic usage reads.
        # A missing swap counter means unavailable accounting, not zero swap usage.
        memory_swap = _read_keyed_ints(directory / "memory.stat").get("total_swap")
    memory_max: int | Literal["max"] = "max" if memory_max_text == "max" else int(memory_max_text)
    return HostMemorySnapshot(
        process_vm_rss_bytes=process_fields["VmRSS"],
        process_vm_hwm_bytes=process_fields["VmHWM"],
        process_vm_lck_bytes=process_fields["VmLck"],
        process_vm_pin_bytes=process_fields["VmPin"],
        process_vm_swap_bytes=process_fields["VmSwap"],
        cgroup_path=location.membership.as_posix(),
        cgroup_version=location.version,
        cgroup_memory_current_bytes=memory_current,
        cgroup_memory_peak_bytes=memory_peak,
        cgroup_memory_swap_current_bytes=memory_swap,
        cgroup_memory_max_bytes=memory_max,
        cgroup_memory_events=memory_events,
        cgroup_memory_oom_control=memory_oom_control,
        cgroup_memory_memsw_current_bytes=memory_memsw,
        node_mem_available_bytes=node_fields["MemAvailable"],
        node_mlocked_bytes=node_fields["Mlocked"],
        node_unevictable_bytes=node_fields["Unevictable"],
        node_swap_total_bytes=node_fields["SwapTotal"],
        node_swap_free_bytes=node_fields["SwapFree"],
    )


def _read_kib_fields(path: Path, *, required: tuple[str, ...]) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, raw_value = line.partition(":")
        if not separator or name not in required:
            continue
        parts = raw_value.split()
        if len(parts) != 2 or parts[1] != "kB":
            raise ValueError(f"Expected a '<count> kB' value for {name} in {path}, got {raw_value!r}")
        values[name] = int(parts[0]) * 1024
    missing = sorted(set(required) - set(values))
    if missing:
        raise ValueError(f"Missing required memory fields {missing} in {path}")
    return values


def _read_cgroup_location(process_root: Path, cgroup_root: Path) -> _CgroupLocation:
    memberships: dict[Literal[1, 2], Path] = {}
    for line in (process_root / "cgroup").read_text(encoding="utf-8").splitlines():
        hierarchy_id, controllers, cgroup_path = line.split(":", maxsplit=2)
        version: Literal[1, 2]
        if "memory" in controllers.split(","):
            version = 1
        elif hierarchy_id == "0" and controllers == "":
            version = 2
        else:
            continue
        if version in memberships:
            raise ValueError(f"Duplicate cgroup-v{version} memory membership in {process_root / 'cgroup'}")
        memberships[version] = _validated_absolute_path(cgroup_path)
    if not memberships:
        raise ValueError(f"No memory-controller membership in {process_root / 'cgroup'}")
    # A hybrid host can list a unified hierarchy even when memory belongs to v1.
    version = 1 if 1 in memberships else 2
    membership = memberships[version]
    locations: list[_CgroupLocation] = []
    for line in (process_root / "mountinfo").read_text(encoding="utf-8").splitlines():
        mount_fields, separator, filesystem_fields = line.partition(" - ")
        mount_parts = mount_fields.split()
        filesystem_parts = filesystem_fields.split()
        if not separator or len(mount_parts) < 6 or len(filesystem_parts) < 3:
            raise ValueError(f"Malformed mountinfo entry in {process_root / 'mountinfo'}: {line!r}")
        filesystem = filesystem_parts[0]
        if version == 1:
            if filesystem != "cgroup" or "memory" not in filesystem_parts[2].split(","):
                continue
        elif filesystem != "cgroup2":
            continue
        mount_root = _validated_absolute_path(_unescape_mount_path(mount_parts[3]))
        mount_point = _validated_absolute_path(_unescape_mount_path(mount_parts[4]))
        if not membership.is_relative_to(mount_root) or not mount_point.is_relative_to("/sys/fs/cgroup"):
            continue
        locations.append(
            _CgroupLocation(
                version=version,
                membership=membership,
                mount_root=mount_root,
                directory=cgroup_root / mount_point.relative_to("/sys/fs/cgroup") / membership.relative_to(mount_root),
            )
        )
    if not locations:
        raise ValueError(
            f"No mounted cgroup-v{version} memory controller for {membership} in {process_root / 'mountinfo'}"
        )
    return max(locations, key=lambda location: len(location.mount_root.parts))


def _validated_absolute_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid cgroup path {raw_path!r}")
    return path


def _unescape_mount_path(raw_path: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), raw_path)


def _read_optional_counter(path: Path) -> int | None:
    return int(_read_scalar_text(path)) if path.exists() else None


def _read_scalar_text(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or not lines[0]:
        raise ValueError(f"Expected exactly one non-empty scalar line in {path}")
    return lines[0]


def _read_keyed_ints(path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Expected '<key> <count>' in {path}, got {line!r}")
        key, raw_value = parts
        if key in values:
            raise ValueError(f"Duplicate key {key!r} in {path}")
        values[key] = int(raw_value)
    if not values:
        raise ValueError(f"Expected at least one keyed counter in {path}")
    return values
