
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

_ARCH = platform.machine()

_AUDIT_ARCH_X86_64 = 0xC000003E
_AUDIT_ARCH_AARCH64 = 0xC00000B7

_NR_landlock_create_ruleset = 444
_NR_landlock_add_rule = 445
_NR_landlock_restrict_self = 446


_SYSCALLS: dict[str, tuple[int | None, int | None]] = {
    "read": (0, 63),
    "write": (1, 64),
    "close": (3, 57),
    "fstat": (5, 80),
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
    "rt_sigaction": (13, 134),
    "rt_sigprocmask": (14, 135),
    "rt_sigreturn": (15, 139),
    "rt_sigpending": (127, 136),
    "rt_sigtimedwait": (128, 137),
    "rt_sigsuspend": (130, 133),
    "sigaltstack": (131, 132),
    "tgkill": (234, 131),
    "clock_gettime": (228, 113),
    "clock_getres": (229, 114),
    "clock_nanosleep": (230, 115),
    "nanosleep": (35, 101),
    "gettimeofday": (96, 169),
    "times": (100, 153),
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
    "arch_prctl": (158, None),
    "prctl": (157, 167),
    "sched_yield": (24, 124),
    "sched_setaffinity": (203, 122),
    "sched_getaffinity": (204, 123),
    "sched_getparam": (143, 121),
    "sched_getscheduler": (145, 120),
    "sched_get_priority_max": (146, 125),
    "sched_get_priority_min": (147, 126),
    "futex": (202, 98),
    "set_robust_list": (273, 99),
    "get_robust_list": (274, 100),
    "set_tid_address": (218, 96),
    "clone": (56, 220),
    "clone3": (435, 435),
    "getrlimit": (97, 163),
    "getrusage": (98, 165),
    "prlimit64": (302, 261),
    "getrandom": (318, 278),
    "rseq": (334, 293),
    "exit": (60, 93),
    "exit_group": (231, 94),
    "wait4": (61, 260),
    "waitid": (247, 95),
}


def _select_arch() -> tuple[int, int]:
    if _ARCH == "x86_64":
        return _AUDIT_ARCH_X86_64, 0
    if _ARCH in ("aarch64", "arm64"):
        return _AUDIT_ARCH_AARCH64, 1
    raise RuntimeError(f"unsupported arch: {_ARCH!r}")


_audit_arch, _arch_idx = _select_arch()


_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0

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
_LL_FS_REFER = 1 << 13
_LL_FS_TRUNCATE = 1 << 14
_LL_FS_IOCTL_DEV = 1 << 15

_LL_NET_BIND_TCP = 1 << 0
_LL_NET_CONNECT_TCP = 1 << 1

_LANDLOCK_RULE_PATH_BENEATH = 1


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


_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)

_libc.syscall.restype = ctypes.c_long

_libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]


def _syscall(nr: int, *args: int) -> int:
    return _libc.syscall(ctypes.c_long(nr), *(ctypes.c_long(a) for a in args))


def _prctl(option: int, arg2: int = 0, arg3: int = 0, arg4: int = 0, arg5: int = 0) -> int:
    return _libc.prctl(option, arg2, arg3, arg4, arg5)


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
    o_path = getattr(os, "O_PATH", 0o10000000)
    try:
        parent_fd = os.open(path, os.O_RDONLY | o_path | os.O_CLOEXEC)
    except (FileNotFoundError, NotADirectoryError, PermissionError, OSError):
        return False
    try:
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
    abi = _landlock_abi()
    if abi < 1:
        raise RuntimeError(f"landlock_create_ruleset(VERSION) returned {abi}, errno={ctypes.get_errno()}")

    fs_handled = _fs_mask_full(abi)
    net_handled = (_LL_NET_BIND_TCP | _LL_NET_CONNECT_TCP) if abi >= 4 else 0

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
        ro_mask = _LL_FS_EXECUTE | _LL_FS_READ_FILE | _LL_FS_READ_DIR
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
            *glob.glob("/etc/python3*"),
        ]
        for path in ro_paths:
            _add_path_rule(ruleset_fd, path, ro_mask)

        dev_rw_mask = _LL_FS_READ_FILE | _LL_FS_WRITE_FILE
        for path in ("/dev/null", "/dev/zero"):
            _add_path_rule(ruleset_fd, path, dev_rw_mask)
        for path in ("/dev/urandom", "/dev/random"):
            _add_path_rule(ruleset_fd, path, _LL_FS_READ_FILE)

        if not _add_path_rule(ruleset_fd, tmpdir, fs_handled):
            raise RuntimeError(f"failed to add RW rule for TMPDIR={tmpdir}")

        if _prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise RuntimeError(f"PR_SET_NO_NEW_PRIVS failed: errno={ctypes.get_errno()}")
        if _syscall(_NR_landlock_restrict_self, ruleset_fd, 0) != 0:
            raise RuntimeError(f"landlock_restrict_self failed: errno={ctypes.get_errno()}")
    finally:
        os.close(ruleset_fd)


def _bpf_stmt(code: int, k: int) -> bytes:
    return struct.pack("=HBBI", code, 0, 0, k)


def _bpf_jump(code: int, k: int, jt: int, jf: int) -> bytes:
    return struct.pack("=HBBI", code, jt, jf, k)


def _build_seccomp_bpf() -> bytes:
    allowed_nrs = sorted({nr for nrs in _SYSCALLS.values() if (nr := nrs[_arch_idx]) is not None})
    instrs: list[bytes] = []
    instrs.append(_bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_DATA_ARCH_OFFSET))
    instrs.append(_bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, _audit_arch, 1, 0))
    instrs.append(_bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_KILL_PROCESS))
    instrs.append(_bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_DATA_NR_OFFSET))
    for nr in allowed_nrs:
        instrs.append(_bpf_jump(_BPF_JMP | _BPF_JEQ | _BPF_K, nr, 0, 1))
        instrs.append(_bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ALLOW))
    instrs.append(_bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.EPERM))
    return b"".join(instrs)


def _restrict_syscalls_with_seccomp_bpf() -> None:
    bpf = _build_seccomp_bpf()
    n_instrs = len(bpf) // 8
    bpf_buf = ctypes.create_string_buffer(bpf)
    fprog = struct.pack("=H6xQ", n_instrs, ctypes.addressof(bpf_buf))
    fprog_buf = ctypes.create_string_buffer(fprog)
    if _prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.addressof(fprog_buf), 0, 0) != 0:
        raise RuntimeError(f"PR_SET_SECCOMP failed: errno={ctypes.get_errno()}")


def main() -> None:
    memory_bytes, max_open_files = map(int, sys.argv[1:3])
    user_code = sys.argv[3]
    tmpdir = os.environ["TMPDIR"]

    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_NOFILE, (max_open_files, max_open_files))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    _restrict_fs_and_network_with_landlock(tmpdir)

    _restrict_syscalls_with_seccomp_bpf()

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
