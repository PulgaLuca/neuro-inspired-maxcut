"""Process-level CPU and memory measurements for benchmark runs."""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ComputationalMetrics:
    """Measurements collected around one solver invocation."""

    wall_clock_seconds: float
    cpu_time_seconds: float
    peak_ram_bytes: int | None
    peak_ram_method: str
    cpu_utilization_percent: float | None


class ProcessPerformanceMonitor:
    """Sample current-process memory and collect process CPU time."""

    def __init__(self, sample_interval_seconds: float = 0.02) -> None:
        self._interval = sample_interval_seconds
        self._stop = threading.Event()
        self._peak_ram_bytes: int | None = None
        self._method = _memory_method()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._start_wall = 0.0
        self._start_cpu = 0.0

    def __enter__(self) -> "ProcessPerformanceMonitor":
        """Start sampling immediately before the measured solver call."""
        self._start_wall = time.perf_counter()
        self._start_cpu = time.process_time()
        self._sample_once()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the sampler and include a final memory observation."""
        self._stop.set()
        self._thread.join()
        self._sample_once()

    def metrics(self) -> ComputationalMetrics:
        """Return elapsed time, CPU time, peak RAM, and CPU utilization."""
        wall = max(0.0, time.perf_counter() - self._start_wall)
        cpu = max(0.0, time.process_time() - self._start_cpu)
        utilization = cpu / wall * 100 if wall > 0 else None
        return ComputationalMetrics(
            wall_clock_seconds=wall,
            cpu_time_seconds=cpu,
            peak_ram_bytes=self._peak_ram_bytes,
            peak_ram_method=self._method,
            cpu_utilization_percent=utilization,
        )

    def _sample(self) -> None:
        """Update the high-water mark while the solver is running."""
        while not self._stop.is_set():
            self._sample_once()
            if self._stop.wait(self._interval):
                break

    def _sample_once(self) -> None:
        """Read and retain one resident-memory observation."""
        current = _resident_memory_bytes()
        if current is not None:
            self._peak_ram_bytes = max(self._peak_ram_bytes or 0, current)


def _memory_method() -> str:
    """Describe the platform counter used to observe resident memory."""
    if sys.platform.startswith("linux"):
            return "linux_proc_status_sampled_20ms"
    if sys.platform == "win32":
        return "windows_process_memory_sampled_20ms"    
    return "unavailable"


def _resident_memory_bytes() -> int | None:
    """Read current process resident memory using standard-library APIs."""
    if sys.platform.startswith("linux"):
        return _linux_resident_memory_bytes()
    if sys.platform == "win32":
        return _windows_resident_memory_bytes()
    return None


def _linux_resident_memory_bytes() -> int | None:
    """Read VmRSS from procfs on Linux."""
    try:
        contents = Path("/proc/self/status").read_text(encoding="ascii")
        for line in contents.splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _windows_resident_memory_bytes() -> int | None:
    """Read WorkingSetSize with the Windows process API."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PageFaultCount", "PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        read = psapi.GetProcessMemoryInfo
        read.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        read.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        if read(process, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except (AttributeError, OSError, TypeError):
        return None
    return None
