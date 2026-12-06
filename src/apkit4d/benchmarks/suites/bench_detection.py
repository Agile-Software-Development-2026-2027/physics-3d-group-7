"""Blob detection benchmark suite (Stages 3.x: LoG, seeds, watershed, stats, and find_blobs)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.benchmarks.datasets import get_parameter_presets
from apkit4d.benchmarks.metrics import ParityTier, compare_blobs, evaluate_blob_parity
from apkit4d.benchmarks.suites import SuiteContext, load_single_frame
from apkit4d.benchmarks.telemetry import BenchmarkCaseResult, BenchmarkTiming, StageTimer, run_with_warmup
from apkit4d.core.models import DetectionConfig
from apkit4d.detection.blob_detection import (
    _stats_from_nonzero,
    find_blobs,
    find_seeds,
    find_seeds_reference,
    log_response,
    log_response_reference,
    max_by_label,
    stats_by_label,
    watershed_from_seeds,
    watershed_from_seeds_reference,
)
from apkit4d.detection.preprocessing import preprocess

logger = logging.getLogger(__name__)


def _profile_detection_stages(
    preproc: NDArray[np.float32],
    raw: NDArray[Any],
    det_cfg: DetectionConfig,
    voxel_um: tuple[float, float, float],
    backend: str,
) -> tuple[dict[str, float], int]:
    """Run one instrumented pass of the detection sub-stages to report per-stage timing."""
    timer = StageTimer()
    if backend == "cpu_ref":
        with timer.stage("log_response"):
            smoothed, response = log_response_reference(preproc, det_cfg, voxel_um)
        with timer.stage("find_seeds"):
            seeds = find_seeds_reference(response, det_cfg, voxel_um)
        n_seeds = int(len(seeds))
        if n_seeds == 0:
            return timer.summary_ms(), 0

        with timer.stage("watershed_from_seeds"):
            labels = watershed_from_seeds_reference(smoothed, seeds, det_cfg)
        n_lab = n_seeds + 1
        with timer.stage("max_by_label_and_mask"):
            peaks = max_by_label(labels, smoothed, n_lab)
            labels[smoothed < det_cfg.grow_frac * peaks[labels]] = 0
        with timer.stage("stats_by_label"):
            _ = stats_by_label(labels, raw, n_lab)
        return timer.summary_ms(), n_seeds

    with timer.stage("log_response"):
        smoothed, response = log_response(preproc, det_cfg, voxel_um)
    with timer.stage("find_seeds"):
        seeds = find_seeds(response, det_cfg, voxel_um)
    n_seeds = int(len(seeds))
    if n_seeds == 0:
        return timer.summary_ms(), 0

    with timer.stage("watershed_from_seeds"):
        labels = watershed_from_seeds(smoothed, seeds, det_cfg)
    n_lab = n_seeds + 1
    with timer.stage("max_by_label_and_mask"):
        zi, yi, xi = np.nonzero(labels)
        nz_labels = labels[zi, yi, xi]
        nz_smoothed = smoothed[zi, yi, xi]
        peaks = np.zeros(n_lab, dtype=np.float32)
        np.maximum.at(peaks, nz_labels, nz_smoothed)
        keep_mask = nz_smoothed >= det_cfg.grow_frac * peaks[nz_labels]
        kept_zi, kept_yi, kept_xi = zi[keep_mask], yi[keep_mask], xi[keep_mask]
        kept_labels = nz_labels[keep_mask]
    with timer.stage("stats_by_label"):
        _ = _stats_from_nonzero(kept_zi, kept_yi, kept_xi, kept_labels, raw, n_lab)

    return timer.summary_ms(), n_seeds


def _run_detection_backend(
    preproc: NDArray[np.float32],
    raw: NDArray[Any],
    det_cfg: DetectionConfig,
    voxel_um: tuple[float, float, float],
    backend: str,
) -> pd.DataFrame:
    """Dispatch full ``find_blobs`` execution to the requested backend."""
    if backend in ("cpu_ref", "cpu_opt"):
        blobs, _labels, _resp = find_blobs(
            image=preproc,
            p=det_cfg,
            voxel_dim=voxel_um,
            intensity=raw,
            frame=0,
            backend=backend,
        )
        return blobs
    raise NotImplementedError(f"Detection backend '{backend}' is not yet registered.")


def run_detection_suite(ctx: SuiteContext) -> list[BenchmarkCaseResult]:
    """Benchmark 3D blob detection end-to-end and per sub-stage.

    Args:
        ctx: Shared suite execution context.

    Returns:
        List of ``BenchmarkCaseResult`` entries.
    """
    try:
        raw, voxel_um = load_single_frame(ctx, frame_idx=0)
    except FileNotFoundError as exc:
        return [
            BenchmarkCaseResult(
                suite="detection",
                case_name="find_blobs_default",
                backend=ctx.backends[0] if ctx.backends else "cpu_ref",
                workload=ctx.workload.label,
                timing=BenchmarkTiming(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                status="skipped",
                note=str(exc),
            )
        ]

    preset = get_parameter_presets()["default_fast"]
    preproc = np.asarray(preprocess(raw, preset.preprocessing, voxel_um), dtype=np.float32)
    det_cfg = preset.detection
    n_voxels = int(raw.size)

    results: list[BenchmarkCaseResult] = []
    ref_blobs: pd.DataFrame | None = None

    for backend in ctx.backends:
        try:
            blobs, timing = run_with_warmup(
                lambda b=backend: _run_detection_backend(preproc, raw, det_cfg, voxel_um, b),
                warmup=ctx.warmup,
                repeats=ctx.repeats,
            )
        except NotImplementedError as exc:
            results.append(
                BenchmarkCaseResult(
                    suite="detection",
                    case_name="find_blobs_default",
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

        stages_ms: dict[str, float] = {}
        n_seeds: int | None = None
        if backend in ("cpu_ref", "cpu_opt"):
            stages_ms, n_seeds = _profile_detection_stages(preproc, raw, det_cfg, voxel_um, backend)
        if backend == "cpu_ref":
            ref_blobs = blobs

        parity_metrics_dict: dict[str, Any] | None = None
        parity_verdict_dict: dict[str, Any] | None = None
        if backend != "cpu_ref" and ref_blobs is not None:
            pm = compare_blobs(
                ref_blobs,
                blobs,
                diameter_xy_um=det_cfg.diameter_xy_um,
                diameter_z_um=det_cfg.diameter_z_um,
                voxel_um=voxel_um,
            )
            pv = evaluate_blob_parity(pm, ParityTier.TIER_1_EXACT)
            parity_metrics_dict = pm.to_dict()
            parity_verdict_dict = pv.to_dict()

        mvox_per_s = (n_voxels / 1e6) / max(timing.median_ms / 1000.0, 1e-9)
        extra: dict[str, Any] = {
            "shape_zyx": list(raw.shape),
            "n_voxels": n_voxels,
            "mvoxels_per_s": round(mvox_per_s, 2),
            "n_blobs": int(len(blobs)),
        }
        if n_seeds is not None:
            extra["n_seeds"] = n_seeds

        results.append(
            BenchmarkCaseResult(
                suite="detection",
                case_name="find_blobs_default",
                backend=backend,
                workload=ctx.workload.label,
                timing=timing,
                stages_ms=stages_ms,
                extra=extra,
                parity_metrics=parity_metrics_dict,
                parity_verdict=parity_verdict_dict,
            )
        )
        logger.info(
            "detection/find_blobs_default [%s] (%s): median=%.2f ms (%.2f MVox/s), blobs=%d",
            backend,
            ctx.workload.label,
            timing.median_ms,
            mvox_per_s,
            len(blobs),
        )

    return results
