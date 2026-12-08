"""Preprocessing benchmark suite (Stages 2.x across all 4 canonical presets)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from apkit4d.benchmarks.datasets import get_parameter_presets
from apkit4d.benchmarks.metrics import ParityTier, compare_volumes, evaluate_volume_parity
from apkit4d.benchmarks.suites import SuiteContext, load_single_frame
from apkit4d.benchmarks.telemetry import BenchmarkCaseResult, BenchmarkTiming, run_with_warmup
from apkit4d.core.models import PreprocessingConfig
from apkit4d.detection.preprocessing import preprocess

logger = logging.getLogger(__name__)


def _run_preprocessing_backend(
    raw: NDArray[Any],
    cfg: PreprocessingConfig,
    voxel_um: tuple[float, float, float],
    backend: str,
) -> NDArray[np.float32]:
    """Dispatch preprocessing to the requested backend name."""
    if backend in ("cpu_ref", "cpu_opt"):
        return np.asarray(preprocess(raw, cfg, voxel_um, backend=backend), dtype=np.float32)
    raise NotImplementedError(f"Preprocessing backend '{backend}' is not yet registered.")


def run_preprocessing_suite(
    ctx: SuiteContext,
    *,
    preset_names: tuple[str, ...] | None = None,
) -> list[BenchmarkCaseResult]:
    """Benchmark preprocessing across canonical parameter presets and backends.

    Args:
        ctx: Shared suite execution context.
        preset_names: Optional subset of preset names to run; defaults to all 4 canonical presets.

    Returns:
        List of ``BenchmarkCaseResult`` entries.
    """
    try:
        raw, voxel_um = load_single_frame(ctx, frame_idx=0)
    except FileNotFoundError as exc:
        return [
            BenchmarkCaseResult(
                suite="preprocessing",
                case_name="all_presets",
                backend=ctx.backends[0] if ctx.backends else "cpu_ref",
                workload=ctx.workload.label,
                timing=BenchmarkTiming(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                status="skipped",
                note=str(exc),
            )
        ]

    all_presets = get_parameter_presets()
    selected = preset_names if preset_names is not None else tuple(all_presets.keys())
    n_voxels = int(raw.size)

    results: list[BenchmarkCaseResult] = []
    for preset_name in selected:
        preset = all_presets[preset_name]
        ref_output: NDArray[np.float32] | None = None

        for backend in ctx.backends:
            try:
                output, timing = run_with_warmup(
                    lambda b=backend, p=preset.preprocessing: _run_preprocessing_backend(raw, p, voxel_um, b),
                    warmup=ctx.warmup,
                    repeats=ctx.repeats,
                )
            except NotImplementedError as exc:
                results.append(
                    BenchmarkCaseResult(
                        suite="preprocessing",
                        case_name=preset_name,
                        backend=backend,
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
                        note=str(exc),
                    )
                )
                continue

            parity_metrics_dict: dict[str, Any] | None = None
            parity_verdict_dict: dict[str, Any] | None = None
            if backend == "cpu_ref":
                ref_output = output
            elif ref_output is not None:
                pm = compare_volumes(ref_output, output)
                pv = evaluate_volume_parity(pm, ParityTier.TIER_1_EXACT)
                parity_metrics_dict = pm.to_dict()
                parity_verdict_dict = pv.to_dict()

            mvox_per_s = (n_voxels / 1e6) / max(timing.median_ms / 1000.0, 1e-9)
            results.append(
                BenchmarkCaseResult(
                    suite="preprocessing",
                    case_name=preset_name,
                    backend=backend,
                    workload=ctx.workload.label,
                    timing=timing,
                    extra={
                        "shape_zyx": list(raw.shape),
                        "n_voxels": n_voxels,
                        "mvoxels_per_s": round(mvox_per_s, 2),
                    },
                    parity_metrics=parity_metrics_dict,
                    parity_verdict=parity_verdict_dict,
                )
            )
            logger.info(
                "preprocessing/%s [%s] (%s): median=%.2f ms (%.2f MVox/s), peak_rss=%.1f MB",
                preset_name,
                backend,
                ctx.workload.label,
                timing.median_ms,
                mvox_per_s,
                timing.peak_rss_mb,
            )

    return results
