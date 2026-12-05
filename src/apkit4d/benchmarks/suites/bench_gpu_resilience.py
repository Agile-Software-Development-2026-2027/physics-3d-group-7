"""GPU resilience benchmark suite (VRAM stability, contention, and OOM fallback checks)."""

from __future__ import annotations

import logging

from apkit4d.benchmarks.suites import SuiteContext
from apkit4d.benchmarks.telemetry import (
    BenchmarkCaseResult,
    BenchmarkTiming,
    collect_device_info,
)

logger = logging.getLogger(__name__)


def run_gpu_resilience_suite(ctx: SuiteContext) -> list[BenchmarkCaseResult]:
    """Verify GPU availability and run resilience checks when CUDA is present.

    On CPU-only environments, emits a clean ``skipped`` result so ``--suite all``
    succeeds without errors and records the hardware capability in the report.
    """
    dev = collect_device_info()
    if not dev.gpu_available:
        logger.info("Skipping gpu_resilience suite: no CUDA GPU backend detected on host.")
        return [
            BenchmarkCaseResult(
                suite="gpu_resilience",
                case_name="vram_stability_and_oom_fallback",
                backend="gpu",
                workload=ctx.workload.label,
                timing=BenchmarkTiming(
                    warmup_runs=0,
                    repeat_runs=0,
                    median_ms=0.0,
                    mean_ms=0.0,
                    min_ms=0.0,
                    max_ms=0.0,
                    std_ms=0.0,
                    peak_rss_mb=0.0,
                ),
                status="skipped",
                note="No CUDA GPU backend (NVML/CuPy/PyTorch) available on this machine.",
            )
        ]

    # GPU execution kernels will be wired in Plan 03; record readiness metadata for now.
    return [
        BenchmarkCaseResult(
            suite="gpu_resilience",
            case_name="vram_stability_and_oom_fallback",
            backend=dev.gpu_backend or "gpu",
            workload=ctx.workload.label,
            timing=BenchmarkTiming(
                warmup_runs=0,
                repeat_runs=0,
                median_ms=0.0,
                mean_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
                std_ms=0.0,
                peak_rss_mb=0.0,
                peak_vram_mb=0.0,
            ),
            extra={
                "gpu_name": dev.gpu_name,
                "gpu_vram_total_mb": dev.gpu_vram_total_mb,
            },
            status="skipped",
            note="CUDA device detected; GPU resilience stress kernels will be enabled in Plan 03.",
        )
    ]
