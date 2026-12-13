# SPDX-License-Identifier: AGPL-3.0-only
"""Optional Linux worker filesystem, TCP and IPC confinement."""
import ctypes as ct
import os
import sys
from pathlib import Path

from .failures import Failure, JobError

# Linux syscall numbers on x86-64 and AArch64.
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
READ_FILE, READ_DIR, WRITE_FILE, EXECUTE = 1 << 2, 1 << 3, 1 << 1, 1
HANDLED_FS = (1 << 15) - 1


class Ruleset(ct.Structure):
    _fields_ = [("filesystem", ct.c_uint64), ("network", ct.c_uint64), ("scope", ct.c_uint64)]


class PathRule(ct.Structure):
    _pack_ = 1
    _fields_ = [("access", ct.c_uint64), ("fd", ct.c_int32)]


def confine(job, checkpoint=None, membership=None):
    if sys.platform != "linux" or os.uname().machine not in {"aarch64", "x86_64"}:
        raise JobError(Failure.RUNTIME_UNAVAILABLE, "worker confinement requires supported Linux")
    libc = ct.CDLL(None, use_errno=True)
    libc.syscall.restype = ct.c_long
    if libc.syscall(CREATE_RULESET, None, 0, 1) < 6:
        raise JobError(Failure.RUNTIME_UNAVAILABLE, "worker confinement requires Landlock ABI 6")
    # Block TCP connect/bind, cross-domain abstract sockets and signals.
    ruleset = Ruleset(HANDLED_FS, 3, 3)
    fd = libc.syscall(CREATE_RULESET, ct.byref(ruleset), ct.sizeof(ruleset), 0)
    if fd < 0:
        raise JobError(Failure.RUNTIME_UNAVAILABLE, "could not establish restricted worker rules")
    read = READ_FILE | READ_DIR | EXECUTE

    def allow(path, actions):
        path = Path(path)
        if not path.exists():
            return
        target = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(actions, target)
            if libc.syscall(ADD_RULE, fd, 1, ct.byref(rule), 0):
                raise OSError(ct.get_errno(), "could not add worker path rule")
        finally:
            os.close(target)

    try:
        for path in {"/usr", "/lib", "/lib64", str(Path(__file__).resolve().parent.parent),
                     "/sys/devices/system/cpu", str(Path("/proc/self").resolve())}:
            allow(path, read)
        for path in ("/etc/ld.so.cache", "/etc/os-release", "/etc/localtime", "/proc/cpuinfo",
                     "/proc/meminfo", "/proc/stat", "/proc/uptime", "/proc/sys/kernel/osrelease",
                     "/dev/urandom", "/dev/random"):
            allow(path, READ_FILE)
        allow("/dev/null", READ_FILE | WRITE_FILE)
        allow(job, HANDLED_FS)
        if checkpoint:
            allow(checkpoint, READ_FILE)
        if membership:
            allow(membership, READ_FILE)
        if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(RESTRICT_SELF, fd, 0):
            raise OSError(ct.get_errno(), "could not activate worker confinement")
    except OSError as exc:
        raise JobError(Failure.RUNTIME_UNAVAILABLE, "worker confinement setup failed") from exc
    finally:
        os.close(fd)
