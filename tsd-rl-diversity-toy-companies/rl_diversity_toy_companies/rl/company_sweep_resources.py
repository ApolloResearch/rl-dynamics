import shutil
from pathlib import Path

import psutil
import torch

from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRecord


class ResourceCapacity(SweepRecord):
    disk_free_bytes: int
    host_total_bytes: int
    host_available_bytes: int
    cgroup_limit_bytes: int | None
    cgroup_used_bytes: int | None
    gpu_total_bytes: int
    gpu_free_bytes: int


def check_resource_capacity(
    run_root: Path, minimum_disk_free_bytes: int, minimum_host_bytes: int, minimum_host_available_bytes: int
) -> ResourceCapacity:
    memory = psutil.virtual_memory()
    group = Path("/sys/fs/cgroup")
    limit: int | None = None
    used: int | None = None
    if (group / "memory.max").exists():
        value = (group / "memory.max").read_text().strip()
        limit = None if value == "max" else int(value)
        used = int((group / "memory.current").read_text())
    elif (group / "memory/memory.limit_in_bytes").exists():
        limit = int((group / "memory/memory.limit_in_bytes").read_text())
        used = int((group / "memory/memory.usage_in_bytes").read_text())
    else:
        raise ValueError("Cannot establish the pod's actual cgroup memory limit")
    if torch.cuda.device_count() != 1:
        raise ValueError("Company qualification requires exactly one visible GPU")
    free, total = torch.cuda.mem_get_info()
    result = ResourceCapacity(
        disk_free_bytes=shutil.disk_usage(run_root).free,
        host_total_bytes=memory.total,
        host_available_bytes=memory.available,
        cgroup_limit_bytes=limit,
        cgroup_used_bytes=used,
        gpu_total_bytes=total,
        gpu_free_bytes=free,
    )
    effective_host = memory.total if limit is None else min(memory.total, limit)
    if effective_host < minimum_host_bytes:
        raise ValueError(f"Host/cgroup RAM {effective_host} is below the reserved {minimum_host_bytes} bytes")
    effective_available = memory.available if limit is None else min(memory.available, limit - used)
    if effective_available < minimum_host_available_bytes:
        raise ValueError(
            f"Available host/cgroup RAM {effective_available} is below the working reserve {minimum_host_available_bytes} bytes"
        )
    if result.disk_free_bytes < minimum_disk_free_bytes:
        raise ValueError(
            f"Free disk {result.disk_free_bytes} is below the next-run reserve {minimum_disk_free_bytes} bytes; verify offload before continuing"
        )
    return result
