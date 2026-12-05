"""Performance telemetry, hardware metadata, and stage-timing utilities for benchmarks.

Provides ``StageTimer`` for per-stage wall-clock, RSS, and optional GPU VRAM/utilization
measurement, ``run_with_warmup`` for reproducible repeated timing, and standardized
``BenchmarkCaseResult`` serialization for JSON and Markdown scorecards.
"""

from __future__ import annotations

import gc
import importlib
import logging
import os
import platform
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import psutil

logger = logging.getLogger(__name__)

_BYTES_PER_MB: float = 1024.0 * 1024.0
_BYTES_PER_GB: float = 1024.0 * 1024.0 * 1024.0


@dataclass(frozen=True)
class DeviceInfo:
    """Host CPU, memory, and optional GPU device metadata."""

    hostname: str
    os_name: str
    python_version: str
    cpu_count_logical: int
    cpu_count_physical: int | None
    ram_total_gb: float
    gpu_available: bool
    gpu_name: str | None = None
    gpu_vram_total_mb: float | None = None
    gpu_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize device metadata to a JSON-compatible dictionary."""
        return asdict(self)


def _try_import(module_name: str) -> Any | None:
    """Safely import an optional dependency, returning ``None`` if unavailable."""
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _probe_gpu_snapshot() -> tuple[float | None, float | None]:
    """Return ``(vram_used_mb, gpu_util_percent)`` if a CUDA/NVML backend is active."""
    pynvml = _try_import("pynvml")
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return float(mem.used) / _BYTES_PER_MB, float(util.gpu)
        except Exception:
            pass

    cupy = _try_import("cupy")
    if cupy is not None:
        try:
            pool = cupy.get_default_memory_pool()
            return float(pool.used_bytes()) / _BYTES_PER_MB, None
        except Exception:
            pass

    torch = _try_import("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return float(torch.cuda.memory_allocated()) / _BYTES_PER_MB, None
        except Exception:
            pass

    return None, None


def _sync_gpu_if_available() -> None:
    """Synchronize active CUDA device streams before stopping wall-clock timers."""
    cupy = _try_import("cupy")
    if cupy is not None:
        try:
            cupy.cuda.Stream.null.synchronize()
            return
        except Exception:
            pass

    torch = _try_import("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


def collect_device_info() -> DeviceInfo:
    """Collect host CPU, RAM, Python, and optional CUDA GPU information."""
    vm = psutil.virtual_memory()
    gpu_available = False
    gpu_name: str | None = None
    gpu_vram_total_mb: float | None = None
    gpu_backend: str | None = None

    pynvml = _try_import("pynvml")
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            if pynvml.nvmlDeviceGetCount() > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                raw_name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpu_vram_total_mb = round(float(mem.total) / _BYTES_PER_MB, 1)
                gpu_available = True
                gpu_backend = "nvml"
        except Exception:
            pass

    if not gpu_available:
        torch = _try_import("torch")
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(0)
                    gpu_name = str(props.name)
                    gpu_vram_total_mb = round(float(props.total_memory) / _BYTES_PER_MB, 1)
                    gpu_available = True
                    gpu_backend = "torch"
            except Exception:
                pass

    if not gpu_available:
        cupy = _try_import("cupy")
        if cupy is not None:
            try:
                dev = cupy.cuda.Device(0)
                _, total_bytes = dev.mem_info
                gpu_name = f"CUDA Device {dev.id}"
                gpu_vram_total_mb = round(float(total_bytes) / _BYTES_PER_MB, 1)
                gpu_available = True
                gpu_backend = "cupy"
            except Exception:
                pass

    return DeviceInfo(
        hostname=platform.node(),
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        cpu_count_logical=os.cpu_count() or 1,
        cpu_count_physical=psutil.cpu_count(logical=False),
        ram_total_gb=round(float(vm.total) / _BYTES_PER_GB, 2),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_vram_total_mb=gpu_vram_total_mb,
        gpu_backend=gpu_backend,
    )


@dataclass(frozen=True)
class StageRecord:
    """Single execution measurement for a named pipeline stage."""

    name: str
    elapsed_ms: float
    rss_before_mb: float
    rss_after_mb: float
    rss_peak_mb: float
    vram_peak_mb: float | None = None
    cpu_percent: float | None = None
    gpu_util_percent: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize stage record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkTiming:
    """Aggregated wall-clock and resource telemetry across repeated benchmark runs."""

    warmup_runs: int
    repeat_runs: int
    median_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    peak_rss_mb: float
    peak_vram_mb: float | None = None
    cpu_percent: float | None = None
    gpu_util_percent: float | None = None
    samples_ms: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize timing statistics to a JSON-compatible dictionary."""
        data = asdict(self)
        data["samples_ms"] = list(self.samples_ms)
        return data


@dataclass(frozen=True)
class BenchmarkCaseResult:
    """Standardized result record emitted by all benchmark suites."""

    suite: str
    case_name: str
    backend: str
    workload: str
    timing: BenchmarkTiming
    stages_ms: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    parity_metrics: dict[str, Any] | None = None
    parity_verdict: dict[str, Any] | None = None
    status: str = "ok"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize result record to a JSON-compatible dictionary."""
        return {
            "suite": self.suite,
            "case_name": self.case_name,
            "backend": self.backend,
            "workload": self.workload,
            "status": self.status,
            "note": self.note,
            "timing": self.timing.to_dict(),
            "stages_ms": dict(self.stages_ms),
            "extra": dict(self.extra),
            "parity_metrics": self.parity_metrics,
            "parity_verdict": self.parity_verdict,
        }


class _PeakResourceMonitor:
    """Lightweight background sampler capturing peak RSS, VRAM, and utilization."""

    def __init__(self, process: psutil.Process, interval_s: float = 0.05) -> None:
        self._process = process
        self._interval_s = max(0.01, interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_mb: float = float(process.memory_info().rss) / _BYTES_PER_MB
        vram, gpu_util = _probe_gpu_snapshot()
        self.peak_vram_mb: float | None = vram
        self.peak_gpu_util: float | None = gpu_util

    def _sample_once(self) -> None:
        try:
            rss_mb = float(self._process.memory_info().rss) / _BYTES_PER_MB
            if rss_mb > self.peak_rss_mb:
                self.peak_rss_mb = rss_mb
        except Exception:
            pass

        vram, gpu_util = _probe_gpu_snapshot()
        if vram is not None and (self.peak_vram_mb is None or vram > self.peak_vram_mb):
            self.peak_vram_mb = vram
        if gpu_util is not None and (self.peak_gpu_util is None or gpu_util > self.peak_gpu_util):
            self.peak_gpu_util = gpu_util

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            self._sample_once()

    def start(self) -> None:
        """Start the background sampling thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="bench-resource-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the sampling thread and take one final measurement."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._sample_once()


class StageTimer:
    """Context-manager timer recording per-stage latency, RSS, and optional GPU metrics.

    Example::

        timer = StageTimer()
        with timer.stage("log_response"):
            smoothed, response = log_response(vol, det_cfg, voxel_um)
        print(timer.summary_ms())
    """

    def __init__(self, *, sample_interval_s: float | None = None) -> None:
        """Initialize the stage timer.

        Args:
            sample_interval_s: Optional background polling interval in seconds for peak
                RSS/VRAM tracking during long stages. ``None`` uses zero-overhead start/end
                snapshots.
        """
        self._process = psutil.Process(os.getpid())
        self._sample_interval_s = sample_interval_s
        self._records: list[StageRecord] = []

    @property
    def records(self) -> list[StageRecord]:
        """Return a shallow copy of all recorded ``StageRecord`` entries."""
        return list(self._records)

    @contextmanager
    def stage(self, name: str) -> Generator[None]:
        """Time a named stage and append a ``StageRecord`` on exit."""
        rss_before = float(self._process.memory_info().rss) / _BYTES_PER_MB
        cpu_before = self._process.cpu_times()
        monitor: _PeakResourceMonitor | None = None
        if self._sample_interval_s is not None:
            monitor = _PeakResourceMonitor(self._process, interval_s=self._sample_interval_s)
            monitor.start()

        t0 = time.perf_counter()
        try:
            yield
        finally:
            _sync_gpu_if_available()
            elapsed_s = time.perf_counter() - t0
            cpu_after = self._process.cpu_times()
            rss_after = float(self._process.memory_info().rss) / _BYTES_PER_MB

            if monitor is not None:
                monitor.stop()
                rss_peak = max(rss_before, rss_after, monitor.peak_rss_mb)
                vram_peak = monitor.peak_vram_mb
                gpu_util = monitor.peak_gpu_util
            else:
                rss_peak = max(rss_before, rss_after)
                vram_peak, gpu_util = _probe_gpu_snapshot()

            cpu_time_s = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
            cpu_pct = (100.0 * cpu_time_s / elapsed_s) if elapsed_s > 1e-6 else None

            self._records.append(
                StageRecord(
                    name=name,
                    elapsed_ms=elapsed_s * 1000.0,
                    rss_before_mb=rss_before,
                    rss_after_mb=rss_after,
                    rss_peak_mb=rss_peak,
                    vram_peak_mb=vram_peak,
                    cpu_percent=cpu_pct,
                    gpu_util_percent=gpu_util,
                )
            )

    def summary_ms(self) -> dict[str, float]:
        """Return median elapsed milliseconds per unique stage name in insertion order."""
        grouped: dict[str, list[float]] = {}
        for rec in self._records:
            grouped.setdefault(rec.name, []).append(rec.elapsed_ms)
        return {name: round(float(np.median(vals)), 3) for name, vals in grouped.items()}

    def total_ms(self) -> float:
        """Return the sum of all recorded stage durations in milliseconds."""
        return float(sum(rec.elapsed_ms for rec in self._records))

    def peak_rss_mb(self) -> float:
        """Return the maximum RSS observed across all stages in megabytes."""
        if not self._records:
            return float(self._process.memory_info().rss) / _BYTES_PER_MB
        return float(max(rec.rss_peak_mb for rec in self._records))

    def peak_vram_mb(self) -> float | None:
        """Return the maximum VRAM observed across all stages in megabytes, if available."""
        vals = [rec.vram_peak_mb for rec in self._records if rec.vram_peak_mb is not None]
        return float(max(vals)) if vals else None

    def clear(self) -> None:
        """Clear all recorded stage entries."""
        self._records.clear()


def run_with_warmup[T](
    fn: Callable[[], T],
    *,
    warmup: int = 1,
    repeats: int = 3,
    sample_interval_s: float | None = 0.05,
    gc_before_run: bool = False,
) -> tuple[T, BenchmarkTiming]:
    """Execute ``fn`` with warmup runs followed by timed repeats.

    Args:
        fn: Zero-argument callable to benchmark.
        warmup: Number of unmeasured warmup invocations (``>= 0``).
        repeats: Number of measured invocations (``>= 1``).
        sample_interval_s: Optional resource monitor sampling interval in seconds.
        gc_before_run: If True, run ``gc.collect()`` before each measured iteration.

    Returns:
        Tuple of ``(last_result, BenchmarkTiming)``.

    Raises:
        ValueError: If ``warmup < 0`` or ``repeats < 1``.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    for _ in range(warmup):
        _ = fn()
        _sync_gpu_if_available()

    timer = StageTimer(sample_interval_s=sample_interval_s)
    last_result: Any = None
    for idx in range(repeats):
        if gc_before_run:
            gc.collect()
        with timer.stage(f"run_{idx}"):
            last_result = fn()

    samples = [rec.elapsed_ms for rec in timer.records]
    cpu_vals = [rec.cpu_percent for rec in timer.records if rec.cpu_percent is not None]
    gpu_vals = [rec.gpu_util_percent for rec in timer.records if rec.gpu_util_percent is not None]

    peak_vram = timer.peak_vram_mb()
    timing = BenchmarkTiming(
        warmup_runs=warmup,
        repeat_runs=repeats,
        median_ms=round(float(np.median(samples)), 3),
        mean_ms=round(float(np.mean(samples)), 3),
        min_ms=round(float(np.min(samples)), 3),
        max_ms=round(float(np.max(samples)), 3),
        std_ms=round(float(np.std(samples)), 3),
        peak_rss_mb=round(timer.peak_rss_mb(), 2),
        peak_vram_mb=round(peak_vram, 2) if peak_vram is not None else None,
        cpu_percent=round(float(np.mean(cpu_vals)), 1) if cpu_vals else None,
        gpu_util_percent=round(float(np.max(gpu_vals)), 1) if gpu_vals else None,
        samples_ms=tuple(round(s, 3) for s in samples),
    )
    return last_result, timing
