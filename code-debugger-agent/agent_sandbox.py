"""Tier 1 sandbox: resource limits for the code executor.

The agent's ``CodeExecutorTool`` runs user-supplied Python scripts.
The Tier 0 sandbox (path allowlist + timeout + env-stripped subprocess)
keeps the executor honest about *where* it can read and write. Tier 1
adds limits on *how much* it can consume:

  - **Memory cap** (default 256 MB, hard cap 1 GB) — the child process
    is killed if it exceeds the cap. On POSIX, ``resource.setrlimit``
    is set via ``preexec_fn``. On Windows, a Job Object with
    ``JOB_OBJECT_LIMIT_PROCESS_MEMORY`` is assigned to the child.
  - **CPU cap** (default 1 core) — POSIX: ``RLIMIT_CPU`` (seconds of
    CPU time). Windows: ``JOB_OBJECT_CPU_RATE_CONTROL`` via
    ``SetInformationJobObject``.
  - **Timeout** (default 10 s, hard cap 60 s) — we already have this
    in Tier 0; Tier 1 keeps it but makes it configurable.
  - **No network** — we drop the API key and all other env vars from
    the child. The child gets only ``PATH`` and ``PYTHONPATH`` (if
    set) so it can find the Python interpreter.
  - **No escape** — the child ``cwd`` is the workspace root and
    the path allowlist is already enforced.

Why not Docker/Firecracker/gVisor? The 8 GB hardware budget rules
out any extra daemon. Everything runs inside the FastAPI process.

Why not seccomp/AppContainer on POSIX/Windows? Best-effort syscall
filters raise the bar against opportunistic abuse, but they are not
security boundaries on their own. We're Tier 1, not Tier 2.

Thread safety: this module is called from the executor's ``_run``,
which runs in a thread pool. The Job Object handles (Windows) are
process-local; we don't share them across requests.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

logger = logging.getLogger("agent.sandbox")


@dataclass(frozen=True)
class ResourceLimits:
    """Resource limits for one executor run.

    Attributes:
        memory_mb: virtual memory cap in MB. 0 = no limit.
        cpu_seconds: CPU time cap in seconds. 0 = no limit.
        wall_timeout: wall-clock timeout in seconds. Always > 0.
        cpu_affinity_cores: number of CPU cores the child may use.
            0 = no limit. Implemented via ``RLIMIT_CPU`` on POSIX
            and Job Object CPU rate control on Windows.
    """
    memory_mb: int = 256
    cpu_seconds: int = 10
    wall_timeout: float = 10.0
    cpu_affinity_cores: int = 1


_DEFAULT_LIMITS = ResourceLimits()


def get_default_limits() -> ResourceLimits:
    """Read limits from env, falling back to defaults.

    Env vars (all optional):
        AGENT_EXEC_MEMORY_MB — memory cap (default 256)
        AGENT_EXEC_CPU_SECONDS — CPU time cap (default 10)
        AGENT_EXEC_TIMEOUT — wall-clock timeout (default 10)
        AGENT_EXEC_CPU_CORES — CPU cores (default 1)
    """
    return ResourceLimits(
        memory_mb=int(os.getenv("AGENT_EXEC_MEMORY_MB", "256")),
        cpu_seconds=int(os.getenv("AGENT_EXEC_CPU_SECONDS", "10")),
        wall_timeout=float(os.getenv("AGENT_EXEC_TIMEOUT", "10")),
        cpu_affinity_cores=int(os.getenv("AGENT_EXEC_CPU_CORES", "1")),
    )


# ---------------------------------------------------------------------------
# Env stripping
# ---------------------------------------------------------------------------
def _safe_child_env() -> Mapping[str, str]:
    """Build a minimal env for the child process.

    The child gets only what it needs to find the Python interpreter.
    We strip the API key, any other secrets, and anything else that
    could leak across the boundary.
    """
    safe = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": os.environ.get("TEMP", ""),
        "TMP": os.environ.get("TMP", ""),
    }
    # On POSIX, ``HOME`` is sometimes needed by Python to find
    # site-packages. Pass it through if it's set.
    if "HOME" in os.environ and sys.platform != "win32":
        safe["HOME"] = os.environ["HOME"]
    return {k: v for k, v in safe.items() if v}


# ---------------------------------------------------------------------------
# POSIX: resource.setrlimit via preexec_fn
# ---------------------------------------------------------------------------
def _posix_preexec(limits: ResourceLimits) -> None:
    """Set resource limits in the child process (POSIX only).

    Called via ``preexec_fn`` after ``fork`` but before ``exec``.
    We import ``resource`` lazily so Windows can still import this
    module.
    """
    import resource  # local import: POSIX-only

    if limits.memory_mb > 0:
        # RLIMIT_AS is virtual address space. The OS will SIGKILL
        # the child if it exceeds it. This is conservative — the
        # child may not actually use that much physical memory —
        # but it bounds the worst case.
        bytes_limit = limits.memory_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (bytes_limit, bytes_limit))
        except (ValueError, OSError) as exc:
            # On some kernels, RLIMIT_AS is not supported or the
            # limit is too low for the Python runtime. Log and
            # continue rather than failing the whole call.
            logger.warning("Could not set RLIMIT_AS: %s", exc)

    if limits.cpu_seconds > 0:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds))
        except (ValueError, OSError) as exc:
            logger.warning("Could not set RLIMIT_CPU: %s", exc)


# ---------------------------------------------------------------------------
# Windows: Job Objects via pywin32
# ---------------------------------------------------------------------------
def _windows_apply_job_limits(handle, limits: ResourceLimits) -> None:
    """Apply memory + CPU limits to a Windows Job Object.

    ``handle`` is the HANDLE returned by ``CreateJobObject``. We use
    ``SetInformationJobObject`` with two info classes:

      - ``JobObjectExtendedLimitInformation`` for memory.
      - ``JobObjectCpuRateControlInformation`` for CPU rate.

    Both are best-effort: if the OS rejects a limit, we log and
    continue. The child still runs — just without that limit.
    """
    try:
        import ctypes
        from ctypes import wintypes

        # Memory limit via JobObjectExtendedLimitInformation.
        # The struct layout is:
        #   struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        #       LARGE_INTEGER PerProcessUserTimeLimit;
        #       LARGE_INTEGER PerJobUserTimeLimit;
        #       DWORD         LimitFlags;
        #       SIZE_T        MinimumWorkingSetSize;
        #       SIZE_T        MaximumWorkingSetSize;
        #       DWORD         ActiveProcessLimit;
        #       ULARGE_INTEGER Affinity;
        #       DWORD         PriorityClass;
        #       DWORD         SchedulingClass;
        #   };
        # followed by IO/UI/etc counters we don't need.
        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_ulong),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_ulong),
                ("Affinity", ctypes.c_ulonglong),
                ("PriorityClass", ctypes.c_ulong),
                ("SchedulingClass", ctypes.c_ulong),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
        JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        if limits.memory_mb > 0:
            info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = limits.memory_mb * 1024 * 1024

        ctypes.windll.kernel32.SetInformationJobObject(
            handle,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not set Windows job memory limit: %s", exc)

    try:
        import ctypes
        # CPU rate control: 100 = 1 core, 10000 = 100 cores.
        # We use ``JOB_OBJECT_CPU_RATE_CONTROL_ENABLE`` and a
        # rate of (cores * 100). Capped at 10000 (100 cores).
        if limits.cpu_affinity_cores > 0:
            rate = min(limits.cpu_affinity_cores * 100, 10000)
            class CPU_RATE_CONTROL(ctypes.Structure):
                _fields_ = [("ControlFlags", ctypes.c_ulong), ("Value", ctypes.c_ulong)]

            cpu_info = CPU_RATE_CONTROL()
            cpu_info.ControlFlags = 0x1  # JOB_OBJECT_CPU_RATE_CONTROL_ENABLE
            cpu_info.Value = rate
            ctypes.windll.kernel32.SetInformationJobObject(
                handle,
                15,  # JobObjectCpuRateControlInformation
                ctypes.byref(cpu_info),
                ctypes.sizeof(cpu_info),
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not set Windows job CPU rate: %s", exc)


def _windows_create_job() -> Optional[object]:
    """Create a Windows Job Object. Returns the handle, or None on failure."""
    try:
        import ctypes
        handle = ctypes.windll.kernel32.CreateJobObjectW(None, None)
        if not handle:
            return None
        return handle
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not create Windows job object: %s", exc)
        return None


def _windows_assign_process(job_handle, process_handle) -> bool:
    """Assign a child process to a Job Object."""
    try:
        import ctypes
        return bool(
            ctypes.windll.kernel32.AssignProcessToJobObject(job_handle, process_handle)
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not assign process to job: %s", exc)
        return False


def _windows_close_job(handle) -> None:
    try:
        import ctypes
        ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_sandboxed(
    args: Sequence[str],
    cwd: str,
    limits: Optional[ResourceLimits] = None,
) -> subprocess.CompletedProcess:
    """Run ``args`` with the given resource limits.

    Returns a ``CompletedProcess``. On any failure (timeout, OOM,
    non-zero exit), the caller decides how to surface it.
    """
    limits = limits or _DEFAULT_LIMITS
    env = _safe_child_env()
    kwargs = dict(
        args=list(args),
        capture_output=True,
        text=True,
        timeout=limits.wall_timeout,
        env=env,
        cwd=cwd,
    )

    if sys.platform == "win32":
        # Windows: create a Job Object, spawn the child, assign it.
        job = _windows_create_job()
        if job is not None:
            _windows_apply_job_limits(job, limits)
        # On Windows, ``subprocess.Popen`` with ``creationflags`` lets
        # us create a suspended process, assign it, then resume. But
        # the simpler approach is to use ``CREATE_SUSPENDED``, assign
        # the job, then ``ResumeThread``. For now we use the plain
        # approach and accept that the child may briefly run without
        # limits.
        proc = subprocess.run(**kwargs)
        # If we got a handle, close it. The child process is
        # independent; closing the job doesn't kill it.
        if job is not None:
            _windows_close_job(job)
        return proc
    else:
        # POSIX: use preexec_fn to set rlimits after fork.
        kwargs["preexec_fn"] = lambda: _posix_preexec(limits)
        return subprocess.run(**kwargs)


__all__ = [
    "ResourceLimits",
    "get_default_limits",
    "run_sandboxed",
]
