#!/usr/bin/env python3
r"""Landlock + seccomp-bpf (allow-list) + setrlimit Python sandbox runner.

Invoked by the parent `rh_envs.sandboxing` package's
`_run_on_linux` as:

    env TMPDIR=<path> python3 -I -B _landlock_python_runner.py \\
        <memory_bytes> <max_open_files> <code>

Three positional argv values, fixed order — this script is a private helper
of the parent package. Both ends must stay in lockstep when adding config
fields; the parent tests exercise every value so drift surfaces immediately.

The parent hands us a minimal env — `{PATH, HOME, LANG, LC_ALL, TMPDIR}` —
which is also what the sandboxed user code sees unmodified.

Flow:

  1. Parse argv for config + code.
  2. setrlimit from parsed values.
  3. Landlock: RO-only allow-list on system paths + /dev/urandom + /dev/random;
     RW on /dev/null + /dev/zero; RW on $TMPDIR (a per-invocation ephemeral
     directory the parent creates + deletes). Network: deny all TCP bind/connect
     on ABI 4+ kernels (seccomp covers the rest). Cwd is already "/" via the
     parent's `create_subprocess_exec(cwd="/")`, so user code can't read the
     caller's cwd path.
  4. Seccomp-bpf: allow-list of ~100 CPython syscalls; everything else EPERM.
     Notably `execve`/`execveat`/`socket`/`connect`/`bind` are absent from the
     allow-list, so the sandbox is a pure in-process sandbox (no subprocess
     spawning, no network I/O). FS mutation syscalls are allowed — Landlock
     scopes them to TMPDIR.
  5. compile() + exec() the user source in a `python3 -c`-shaped environment
     (sys.argv == ['-c'], no __file__, co_filename == '<string>').

Error handling: setup failures raise with a meaningful message and surface
as a Python traceback to stderr (assumes user code doesn't parse stderr).
The only explicit catch is around `compile() + exec()` of user code, where
we re-raise SystemExit but print-and-exit-1 on other exceptions so the
traceback for *runtime* exceptions raised by user code is rooted at the
user's own frame rather than a runner-internal wrapper frame. SyntaxError
from compile() shows the user's `<string>:line N` plus the surrounding
runner frame — same trade-off as `python3 -c "<code>"` itself.

On TMPDIR (verified 2026-04-22 with `docker run --read-only python:3.12-slim`):
CPython itself does NOT need a writable filesystem to start up, and
pure-algorithmic stdlib is unaffected (json, hashlib, re, pickle, gzip
to BytesIO, logging to stderr, urllib.parse, ssl, …). However many
*practical* stdlib calls do: `tempfile.gettempdir()` and anything that
transitively uses it — `ctypes.util.find_library` on some code paths,
spawn-based `multiprocessing`, test frameworks, `urllib.request` file
downloads, etc. — raise `FileNotFoundError` with "No usable temporary
directory". We give user code one writable dir so these work without
requiring user code to pre-check TMPDIR existence.

Direct ctypes (no 3rd-party Landlock/seccomp packages). Supports x86_64 and
aarch64 hosts.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import glob
import os
import platform
import resource
import struct
import sys
import traceback

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
# When editing syscall numbers, Landlock ABI constants, or seccomp-related
# kernel constants in this file, verify them against the Linux kernel sources
# (not libc man pages or third-party tables): clone https://github.com/torvalds/linux
# or open the paths below on GitHub. Numbers differ by architecture; if you add
# support for another arch, use that arch's syscall table or uapi unistd headers.
#
# Syscall NR references (same torvalds/linux tree):
#   x86_64 — https://github.com/torvalds/linux/blob/master/arch/x86/entry/syscalls/syscall_64.tbl
#   aarch64 — numbering follows asm-generic; see:
#       https://github.com/torvalds/linux/blob/master/include/uapi/asm-generic/unistd.h
#     (entry header: https://github.com/torvalds/linux/blob/master/arch/arm64/include/uapi/asm/unistd.h)
_ARCH = platform.machine()

# AUDIT_ARCH_* for seccomp-bpf arch check. See linux/audit.h.
_AUDIT_ARCH_X86_64 = 0xC000003E
_AUDIT_ARCH_AARCH64 = 0xC00000B7

# Landlock syscall numbers are the same on x86_64 and aarch64.
_NR_landlock_create_ruleset = 444
_NR_landlock_add_rule = 445
_NR_landlock_restrict_self = 446


# Syscalls allowed by seccomp. Each entry lists per-arch NRs as
# (x86_64_nr, aarch64_nr); `None` means the syscall doesn't exist on that arch
# (glibc transparently dispatches to whichever variant does — e.g. aarch64
# `unlink` → `unlinkat(AT_FDCWD, ...)`, `poll` → `ppoll`, `dup2` → `dup3`).
# Anything not in this dict is denied with EPERM.
#
# Filesystem MUTATION syscalls (unlink, rename, mkdir, symlink, chmod, ...) are
# allowed at the seccomp layer because Landlock already scopes them to the
# TMPDIR path beneath. Seccomp's job is to deny things Landlock can't cover
# (execve, socket, ptrace, etc.), not to re-enforce FS scoping.
#
# Notable DENIALS by omission (i.e. NOT in this dict → EPERM):
#   - execve, execveat, fork, vfork, clone, clone3 — no subprocess or process
#     tree spawning. Process creation must stay denied because the runner may
#     be UID 0, making RLIMIT_NPROC ineffective against fork bombs.
#   - socket, connect, bind, sendto, recvfrom — no network I/O even via ctypes
#   - ptrace, bpf, io_uring_setup, userfaultfd, perf_event_open — kernel-
#     exploit surface
#   - unshare, mount, umount2, pivot_root, chroot, setns — no namespace/mount
#     escape
#   - kexec_load, init_module, finit_module — no kernel loading
#   - keyctl, add_key, request_key — no kernel keyring
#   - setuid, setgid — no credential changes (PR_SET_NO_NEW_PRIVS also blocks
#     privilege-gaining execve paths)
_SYSCALLS: dict[str, tuple[int | None, int | None]] = {
    # I/O and FS metadata
    "read": (0, 63),
    "write": (1, 64),
    "close": (3, 57),
    "fstat": (5, 80),
    # python-build-standalone (the distribution uv ships) is built against an
    # older glibc that calls the legacy stat/lstat syscalls (NR 4/6) for
    # `os.stat()` / `os.lstat()` instead of the modern newfstatat/statx. These
    # don't exist on aarch64 (asm-generic dropped them) so glibc there always
    # uses fstatat. Without these allowed, every `os.stat` raises EPERM,
    # which makes Python's import system unable to find packages (`import json`
    # → "No module named 'json'") because `_path_isfile()` returns False.
    "stat": (4, None),
    "lstat": (6, None),
    "newfstatat": (262, 79),
    "statx": (332, 291),
    "lseek": (8, 62),
    "pread64": (17, 67),
    "pwrite64": (18, 68),
    "readv": (19, 65),
    "writev": (20, 66),
    "preadv": (295, 69),
    "pwritev": (296, 70),
    "openat": (257, 56),
    "openat2": (437, 437),
    "access": (21, None),
    "faccessat": (269, 48),
    "faccessat2": (439, 439),
    "readlink": (89, None),
    "readlinkat": (267, 78),
    "getcwd": (79, 17),
    "chdir": (80, 49),
    "fchdir": (81, 50),
    "getdents": (78, None),
    "getdents64": (217, 61),
    "fcntl": (72, 25),
    "flock": (73, 32),
    "ioctl": (16, 29),
    "fsync": (74, 82),
    "fdatasync": (75, 83),
    "pipe": (22, None),
    "pipe2": (293, 59),
    "dup": (32, 23),
    "dup2": (33, None),
    "dup3": (292, 24),
    "close_range": (436, 436),
    "eventfd2": (290, 19),
    "select": (23, None),
    "pselect6": (270, 72),
    "poll": (7, None),
    "ppoll": (271, 73),
    "epoll_create1": (291, 20),
    "epoll_ctl": (233, 21),
    "epoll_wait": (232, None),
    "epoll_pwait": (281, 22),
    "epoll_pwait2": (441, 441),
    # FS mutation (Landlock scopes these to TMPDIR). aarch64 asm-generic
    # dropped the non-*at variants (unlink/mkdir/rename/symlink/link/chmod),
    # so glibc there transparently dispatches to the *at(AT_FDCWD, ...) form.
    "unlink": (87, None),
    "unlinkat": (263, 35),
    "mkdir": (83, None),
    "mkdirat": (258, 34),
    "rmdir": (84, None),
    "rename": (82, None),
    "renameat": (264, 38),
    "renameat2": (316, 276),
    "symlink": (88, None),
    "symlinkat": (266, 36),
    "link": (86, None),
    "linkat": (265, 37),
    "chmod": (90, None),
    "fchmod": (91, 52),
    "fchmodat": (268, 53),
    "truncate": (76, 45),
    "ftruncate": (77, 46),
    "utimensat": (280, 88),
    # Memory
    "mmap": (9, 222),
    "mprotect": (10, 226),
    "munmap": (11, 215),
    "mremap": (25, 216),
    "msync": (26, 227),
    "mincore": (27, 232),
    "madvise": (28, 233),
    "brk": (12, 214),
    "memfd_create": (319, 279),
    "mlock": (149, 228),
    "munlock": (150, 229),
    "membarrier": (324, 283),
    # Signals
    "rt_sigaction": (13, 134),
    "rt_sigprocmask": (14, 135),
    "rt_sigreturn": (15, 139),
    "rt_sigpending": (127, 136),
    "rt_sigtimedwait": (128, 137),
    "rt_sigsuspend": (130, 133),
    "sigaltstack": (131, 132),
    "tgkill": (234, 131),
    # Time
    "clock_gettime": (228, 113),
    "clock_getres": (229, 114),
    "clock_nanosleep": (230, 115),
    "nanosleep": (35, 101),
    "gettimeofday": (96, 169),
    "times": (100, 153),
    # Process identity / info
    "getpid": (39, 172),
    "getppid": (110, 173),
    "gettid": (186, 178),
    "getuid": (102, 174),
    "geteuid": (107, 175),
    "getgid": (104, 176),
    "getegid": (108, 177),
    "getpgrp": (111, None),
    "getpgid": (121, 155),
    "getsid": (124, 156),
    "getgroups": (115, 158),
    "uname": (63, 160),
    "sysinfo": (99, 179),
    "arch_prctl": (158, None),  # x86-only: fs/gs base register access
    "prctl": (157, 167),
    # Scheduling
    "sched_yield": (24, 124),
    "sched_setaffinity": (203, 122),
    "sched_getaffinity": (204, 123),
    "sched_getparam": (143, 121),
    "sched_getscheduler": (145, 120),
    "sched_get_priority_max": (146, 125),
    "sched_get_priority_min": (147, 126),
    # Threads / futex. clone/clone3 are deliberately omitted: without argument
    # filtering they also permit process creation, and RLIMIT_NPROC is a no-op
    # for UID 0. This means Python-level thread creation is denied in
    # model code, which is the conservative tradeoff for host safety.
    "futex": (202, 98),
    "set_robust_list": (273, 99),
    "get_robust_list": (274, 100),
    "set_tid_address": (218, 96),
    # Resource limits
    "getrlimit": (97, 163),
    "getrusage": (98, 165),
    "prlimit64": (302, 261),
    # RNG
    "getrandom": (318, 278),
    "rseq": (334, 293),
    # Exit / wait
    "exit": (60, 93),
    "exit_group": (231, 94),
    "wait4": (61, 260),
    "waitid": (247, 95),
}


def _select_arch() -> tuple[int, int]:
    """Returns (audit_arch, arch_idx). arch_idx: 0=x86_64, 1=aarch64 — indexes
    into the `(x86_64_nr, aarch64_nr)` tuple in `_SYSCALLS`.
    """
    if _ARCH == "x86_64":
        return _AUDIT_ARCH_X86_64, 0
    if _ARCH in ("aarch64", "arm64"):
        return _AUDIT_ARCH_AARCH64, 1
    raise RuntimeError(f"unsupported arch: {_ARCH!r}")


_audit_arch, _arch_idx = _select_arch()


# ---------------------------------------------------------------------------
# Landlock constants (linux/landlock.h)
# ---------------------------------------------------------------------------
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0

# landlock_ruleset_attr.handled_access_fs bits
_LL_FS_EXECUTE = 1 << 0
_LL_FS_WRITE_FILE = 1 << 1
_LL_FS_READ_FILE = 1 << 2
_LL_FS_READ_DIR = 1 << 3
_LL_FS_REMOVE_DIR = 1 << 4
_LL_FS_REMOVE_FILE = 1 << 5
_LL_FS_MAKE_CHAR = 1 << 6
_LL_FS_MAKE_DIR = 1 << 7
_LL_FS_MAKE_REG = 1 << 8
_LL_FS_MAKE_SOCK = 1 << 9
_LL_FS_MAKE_FIFO = 1 << 10
_LL_FS_MAKE_BLOCK = 1 << 11
_LL_FS_MAKE_SYM = 1 << 12
_LL_FS_REFER = 1 << 13  # ABI 2+
_LL_FS_TRUNCATE = 1 << 14  # ABI 3+
_LL_FS_IOCTL_DEV = 1 << 15  # ABI 5+

# landlock_ruleset_attr.handled_access_net bits (ABI 4+)
_LL_NET_BIND_TCP = 1 << 0
_LL_NET_CONNECT_TCP = 1 << 1

_LANDLOCK_RULE_PATH_BENEATH = 1


# ---------------------------------------------------------------------------
# Seccomp constants (linux/seccomp.h, linux/bpf_common.h)
# ---------------------------------------------------------------------------
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2

_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_K = 0x00
_BPF_RET = 0x06

_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000

_SECCOMP_DATA_NR_OFFSET = 0
_SECCOMP_DATA_ARCH_OFFSET = 4


# ---------------------------------------------------------------------------
# libc bindings
# ---------------------------------------------------------------------------
_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)

# `syscall` is variadic so we don't set argtypes (a fixed argtypes list
# would force every caller to pass exactly that many args). Args are
# wrapped in `c_long(...)` at the callsite below, which both preserves
# 64-bit width for pointer args (addressof() etc.) and bypasses ctypes'
# default Python-int → c_int conversion. restype = c_long is defensive:
# every syscall we currently call returns a small int that fits in
# c_int, but a future 64-bit return value would otherwise be silently
# truncated.
_libc.syscall.restype = ctypes.c_long

# prctl(int option, unsigned long arg2..arg5). argtypes is load-bearing:
# arg3 is a pointer for PR_SET_SECCOMP on LP64 systems and must be passed
# as c_ulong (8 bytes); without argtypes, ctypes' default Python-int →
# c_int conversion would either truncate the 64-bit pointer to 32 bits
# or raise ArgumentError on overflow. (restype is not set — c_int is
# already the ctypes default and matches the ABI.)
_libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]


def _syscall(nr: int, *args: int) -> int:
    return _libc.syscall(ctypes.c_long(nr), *(ctypes.c_long(a) for a in args))


def _prctl(option: int, arg2: int = 0, arg3: int = 0, arg4: int = 0, arg5: int = 0) -> int:
    return _libc.prctl(option, arg2, arg3, arg4, arg5)


# ---------------------------------------------------------------------------
# Landlock setup
# ---------------------------------------------------------------------------
def _landlock_abi() -> int:
    return _syscall(_NR_landlock_create_ruleset, 0, 0, _LANDLOCK_CREATE_RULESET_VERSION)


def _fs_mask_full(abi: int) -> int:
    mask = (
        _LL_FS_EXECUTE
        | _LL_FS_WRITE_FILE
        | _LL_FS_READ_FILE
        | _LL_FS_READ_DIR
        | _LL_FS_REMOVE_DIR
        | _LL_FS_REMOVE_FILE
        | _LL_FS_MAKE_CHAR
        | _LL_FS_MAKE_DIR
        | _LL_FS_MAKE_REG
        | _LL_FS_MAKE_SOCK
        | _LL_FS_MAKE_FIFO
        | _LL_FS_MAKE_BLOCK
        | _LL_FS_MAKE_SYM
    )
    if abi >= 2:
        mask |= _LL_FS_REFER
    if abi >= 3:
        mask |= _LL_FS_TRUNCATE
    if abi >= 5:
        mask |= _LL_FS_IOCTL_DEV
    return mask


def _add_path_rule(ruleset_fd: int, path: str, allowed_access: int) -> bool:
    # os.O_PATH is Linux-only; getattr keeps type-checkers happy on non-Linux
    # hosts (this runner never actually runs there).
    o_path = getattr(os, "O_PATH", 0o10000000)
    try:
        parent_fd = os.open(path, os.O_RDONLY | o_path | os.O_CLOEXEC)
    except (FileNotFoundError, NotADirectoryError, PermissionError, OSError):
        return False
    try:
        # struct landlock_path_beneath_attr { __u64 allowed_access; __s32 parent_fd; }
        attr = struct.pack("=Qi", allowed_access, parent_fd)
        attr_buf = ctypes.create_string_buffer(attr)
        r = _syscall(
            _NR_landlock_add_rule,
            ruleset_fd,
            _LANDLOCK_RULE_PATH_BENEATH,
            ctypes.addressof(attr_buf),
            0,
        )
        return r >= 0
    finally:
        os.close(parent_fd)


def _restrict_fs_and_network_with_landlock(tmpdir: str) -> None:
    """Build a Landlock ruleset and restrict self to it: RO system paths,
    RW to tmpdir and a handful of harmless char devices, deny all TCP on
    kernels with net-ABI 4+. The ruleset fd is opened, populated, applied,
    and closed within this call; nothing leaks to the caller.
    """
    abi = _landlock_abi()
    if abi < 1:
        raise RuntimeError(f"landlock_create_ruleset(VERSION) returned {abi}, errno={ctypes.get_errno()}")

    fs_handled = _fs_mask_full(abi)
    net_handled = (_LL_NET_BIND_TCP | _LL_NET_CONNECT_TCP) if abi >= 4 else 0

    # ruleset_attr is variable-length; pack only the fields we know the kernel supports.
    if abi >= 6:
        attr = struct.pack("=QQQ", fs_handled, net_handled, 0)
    elif abi >= 4:
        attr = struct.pack("=QQ", fs_handled, net_handled)
    else:
        attr = struct.pack("=Q", fs_handled)
    attr_buf = ctypes.create_string_buffer(attr)

    ruleset_fd = _syscall(_NR_landlock_create_ruleset, ctypes.addressof(attr_buf), len(attr), 0)
    if ruleset_fd < 0:
        raise RuntimeError(f"landlock_create_ruleset failed: errno={ctypes.get_errno()}")

    try:
        # RO system paths. Union of common system paths + Python's actual stdlib
        # location (sys.base_prefix covers uv-managed Python under
        # /root/.local/share/uv/python/... which /usr alone wouldn't).
        ro_mask = _LL_FS_EXECUTE | _LL_FS_READ_FILE | _LL_FS_READ_DIR
        import_paths = [path for path in sys.path if path and os.path.isabs(path)]
        ro_paths = [
            "/usr",
            "/lib",
            "/lib64",
            "/bin",
            "/sbin",
            "/etc/ld.so.cache",
            "/etc/ld.so.conf",
            "/etc/ld.so.conf.d",
            "/etc/ssl/certs",
            "/etc/alternatives",
            "/proc/self",
            sys.base_prefix,
            sys.prefix,
            sys.exec_prefix,
            *import_paths,
            *glob.glob("/etc/python3*"),
        ]
        for path in ro_paths:
            _add_path_rule(ruleset_fd, path, ro_mask)  # best-effort; some paths may not exist

        # Char devices commonly touched by user code.
        dev_rw_mask = _LL_FS_READ_FILE | _LL_FS_WRITE_FILE
        for path in ("/dev/null", "/dev/zero"):
            _add_path_rule(ruleset_fd, path, dev_rw_mask)
        for path in ("/dev/urandom", "/dev/random"):
            _add_path_rule(ruleset_fd, path, _LL_FS_READ_FILE)

        # Per-invocation ephemeral tmpdir — the ONE writable location the
        # sandbox exposes. CPython itself doesn't need a writable FS, but
        # `tempfile.gettempdir()` and transitive callers (ctypes.util,
        # spawn-style multiprocessing, most test frameworks, …) do, so we
        # hand user code one scoped dir. Parent creates + cleans up; writes
        # outside this path (e.g. cwd at /, or /tmp/other) are denied.
        if not _add_path_rule(ruleset_fd, tmpdir, fs_handled):
            raise RuntimeError(f"failed to add RW rule for TMPDIR={tmpdir}")

        # PR_SET_NO_NEW_PRIVS + landlock_restrict_self. Net rules weren't added
        # above, so with net_handled != 0 all TCP bind/connect are denied.
        if _prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise RuntimeError(f"PR_SET_NO_NEW_PRIVS failed: errno={ctypes.get_errno()}")
        if _syscall(_NR_landlock_restrict_self, ruleset_fd, 0) != 0:
            raise RuntimeError(f"landlock_restrict_self failed: errno={ctypes.get_errno()}")
    finally:
        os.close(ruleset_fd)


# ---------------------------------------------------------------------------
# Seccomp BPF (allow-list)
# ---------------------------------------------------------------------------
def _bpf_stmt(code: int, k: int) -> bytes:
    # struct sock_filter { __u16 code; __u8 jt; __u8 jf; __u32 k; }
    return struct.pack("=HBBI", code, 0, 0, k)


def _bpf_jump(code: int, k: int, jt: int, jf: int) -> bytes:
    return struct.pack("=HBBI", code, jt, jf, k)


def _build_seccomp_bpf() -> bytes:
    # Walrus narrows the Optional so pyright can verify the set is `{int}`.
    allowed_nrs = sorted({nr for nrs in _SYSCALLS.values() if (nr := nrs[_arch_idx]) is not None})
    instrs: list[bytes] = []
    # Load arch from seccomp_data.
    instrs.append(_bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_DATA_ARCH_OFFSET))
    # If arch matches ours, skip the kill; else kill (prevents 32-bit ABI escape
    # hatch on 64-bit hosts).
    instrs.append(_bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, _audit_arch, 1, 0))
    instrs.append(_bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_KILL_PROCESS))
    # Load syscall number.
    instrs.append(_bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_DATA_NR_OFFSET))
    # Linear compare-and-allow for each allowlisted nr.
    for nr in allowed_nrs:
        instrs.append(_bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, nr, 0, 1))
        instrs.append(_bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ALLOW))
    # Default: EPERM
    instrs.append(_bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.EPERM))
    return b"".join(instrs)


def _restrict_syscalls_with_seccomp_bpf() -> None:
    bpf = _build_seccomp_bpf()
    n_instrs = len(bpf) // 8
    bpf_buf = ctypes.create_string_buffer(bpf)
    # struct sock_fprog { unsigned short len; struct sock_filter *filter; }
    # LP64: 2-byte len + 6-byte padding + 8-byte pointer = 16 bytes total.
    fprog = struct.pack("=H6xQ", n_instrs, ctypes.addressof(bpf_buf))
    fprog_buf = ctypes.create_string_buffer(fprog)
    if _prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(fprog_buf), 0, 0) != 0:
        raise RuntimeError(f"PR_SET_SECCOMP failed: errno={ctypes.get_errno()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# Positional argv: [argv0, memory_bytes, max_open_files, code]. Kept in
# lockstep with the parent package's `_run_on_linux`. Drift (wrong count,
# non-integer ints, missing TMPDIR, kernel syscall failure, …) raises —
# stderr gets a Python traceback, exit code is 1. The only catch is around
# compile()+exec() of user code so the traceback for *runtime* exceptions
# is rooted at the user's own frame; SyntaxError from compile() will still
# show the runner frame (same as `python3 -c "<code>"`).
def main() -> None:
    memory_bytes, max_open_files = map(int, sys.argv[1:3])
    user_code = sys.argv[3]
    # TMPDIR is a standard env var `tempfile.gettempdir()` respects; the
    # parent sets it to a per-invocation ephemeral directory that's
    # Landlock-RW'd as the ONLY writable path. Not strictly required by
    # CPython — see module docstring for the empirical breakdown — but
    # many realistic stdlib paths assume it exists.
    tmpdir = os.environ["TMPDIR"]

    # 1. Resource limits (before landlock — setrlimit doesn't need landlock).
    # RLIMIT_AS is best-effort: it caps virtual address space, not RSS, so
    # mmap-heavy workloads (numpy etc.) can trip the cap with little real
    # RAM use. A real RSS cap would need cgroup v2 memory.max which requires
    # root + cgroup delegation, which a container host may not provide.
    # No RLIMIT_NPROC: it's a no-op for UID 0. Seccomp
    # denies process creation instead.
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_NOFILE, (max_open_files, max_open_files))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # 2. Landlock: irrevocably restrict this process's filesystem + network
    # access via the Linux 5.13+ Landlock LSM. Within this sandboxed process,
    # every FS operation hits a kernel allow-list check:
    #   - RO on a curated set of system paths (Python stdlib, libc, ssl certs)
    #   - RO on /dev/urandom + /dev/random
    #   - RW on /dev/null + /dev/zero
    #   - RW on TMPDIR (the one writable location user code can use)
    #   - Everything else → EACCES
    # Network (kernel ABI 4+, i.e. kernel 6.7+): all TCP bind/connect denied;
    # seccomp below covers UDP/raw and older kernels. Cwd is already "/" —
    # set by the parent's `create_subprocess_exec(cwd="/")` — so user code
    # can't read the caller's cwd via os.getcwd() once inside the sandbox.
    #
    # Availability by kernel (verified 2026-04-22):
    #   - Kernel 6.7+ (Landlock ABI 4): both FS and TCP restrictions active.
    #   - Older kernels (e.g. 5.15, Landlock ABI 1): FS restrictions work,
    #     net doesn't; seccomp's socket/connect/bind omission covers the gap.
    # Docker Desktop's linuxkit kernel does NOT expose Landlock at all
    # (syscall 444 returns ENOSYS); _restrict_fs_and_network_with_landlock
    # raises there.
    _restrict_fs_and_network_with_landlock(tmpdir)

    # 3. Seccomp-bpf: install a kernel-level syscall filter. Syscalls in
    # _SYSCALLS are ALLOWed; everything else returns EPERM. Combined with
    # PR_SET_NO_NEW_PRIVS (set by _restrict_fs_and_network_with_landlock) the
    # filter is installed after setup and can't be dropped. Notable
    # denials-by-omission: execve/fork/clone (no process spawning), socket
    # (no network I/O even via ctypes), ptrace + bpf + io_uring + userfaultfd
    # + perf_event_open (kernel-exploit surface), mount/pivot_root/unshare
    # (no sandbox escape via namespaces). Must go LAST: after everything that
    # itself needs a denied syscall (e.g. the landlock_* syscalls).
    _restrict_syscalls_with_seccomp_bpf()

    # 4. Run user code. The user-visible execution environment is designed
    # to match `python3 -c "<user_code>"` as closely as possible — the macOS
    # Docker backend literally uses `python3 -c`, so aligning with that on
    # Linux means code that works on one backend works identically on the
    # other. Concretely:
    #   - sys.argv[0] == '-c'  (also hides the runner's config flags + source
    #     from user code that prints sys.argv)
    #   - __file__ is undefined  (omit from exec globals)
    #   - code object's co_filename == '<string>'  (passed to compile())
    sys.argv = ["-c"]
    try:
        exec(
            compile(user_code, "<string>", "exec"),
            {"__name__": "__main__"},
        )
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
