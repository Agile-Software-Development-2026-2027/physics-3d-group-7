"""Particle tracking benchmark suite (LAP mc=20/0, Brownian, Conal, and track statistics)."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from apkit4d.analysis.metrics import compute_track_statistics, compute_track_statistics_reference
from apkit4d.benchmarks.datasets import get_tracking_presets
from apkit4d.benchmarks.metrics import ParityTier, compare_tracks, evaluate_track_parity
from apkit4d.benchmarks.suites import SuiteContext, load_blobs_table
from apkit4d.benchmarks.telemetry import BenchmarkCaseResult, BenchmarkTiming, StageTimer, run_with_warmup
from apkit4d.core.models import TrackingConfig
from apkit4d.tracking.linker import ParticleLinker, TrackingResult

logger = logging.getLogger(__name__)


def _run_tracking_backend(
    detections: pd.DataFrame,
    cfg: TrackingConfig,
    backend: str,
) -> tuple[TrackingResult, dict[str, float]]:
    """Run ``ParticleLinker`` and ``compute_track_statistics`` with per-stage timing."""
    if backend not in ("cpu_ref", "cpu_opt"):
        raise NotImplementedError(f"Tracking backend '{backend}' is not yet registered.")

    timer = StageTimer()
    linker = ParticleLinker(config=cfg, backend=backend)
    stats_fn = compute_track_statistics_reference if backend == "cpu_ref" else compute_track_statistics
    with timer.stage("link"):
        result = linker.link(detections, seed=0, compute_stats=False)
    with timer.stage("compute_track_statistics"):
        stats = stats_fn(result.tracks)

    full_result = TrackingResult(
        tracks=result.tracks,
        metadata=result.metadata,
        stats=stats,
        diagnostics_figure=result.diagnostics_figure,
    )
    return full_result, timer.summary_ms()


def run_tracking_suite(
    ctx: SuiteContext,
    *,
    preset_names: tuple[str, ...] | None = None,
) -> list[BenchmarkCaseResult]:
    """Benchmark particle linkers and track statistics across canonical tracking presets.

    Args:
        ctx: Shared suite execution context.
        preset_names: Optional subset of tracking presets; defaults to all 4 canonical presets.

    Returns:
        List of ``BenchmarkCaseResult`` entries.
    """
    try:
        detections, dt_s = load_blobs_table(ctx)
    except FileNotFoundError as exc:
        return [
            BenchmarkCaseResult(
                suite="tracking",
                case_name="all_presets",
                backend=ctx.backends[0] if ctx.backends else "cpu_ref",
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
        ]

    all_presets = get_tracking_presets()
    selected = preset_names if preset_names is not None else tuple(all_presets.keys())
    n_detections = int(len(detections))
    n_frames = int(detections["frame"].nunique()) if not detections.empty and "frame" in detections else 0

    results: list[BenchmarkCaseResult] = []
    for preset_name in selected:
        base_cfg = all_presets[preset_name]
        resolved_cfg = base_cfg.resolve_for_context(dt_s=dt_s)
        ref_tracks: pd.DataFrame | None = None

        for backend in ctx.backends:
            try:
                (track_res, stages_ms), timing = run_with_warmup(
                    lambda b=backend, c=resolved_cfg: _run_tracking_backend(detections, c, b),
                    warmup=ctx.warmup,
                    repeats=ctx.repeats,
                )
            except NotImplementedError as exc:
                results.append(
                    BenchmarkCaseResult(
                        suite="tracking",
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
                ref_tracks = track_res.tracks
            elif ref_tracks is not None:
                pm = compare_tracks(ref_tracks, track_res.tracks, match_by="label")
                pv = evaluate_track_parity(pm, ParityTier.TIER_1_EXACT)
                parity_metrics_dict = pm.to_dict()
                parity_verdict_dict = pv.to_dict()

            n_tracks = int(track_res.tracks["track_id"].nunique()) if not track_res.tracks.empty else 0
            det_per_s = n_detections / max(timing.median_ms / 1000.0, 1e-9)
            blobs_per_frame = round(n_detections / float(n_frames), 2) if n_frames > 0 else 0.0
            results.append(
                BenchmarkCaseResult(
                    suite="tracking",
                    case_name=preset_name,
                    backend=backend,
                    workload=ctx.workload.label,
                    timing=timing,
                    stages_ms=stages_ms,
                    extra={
                        "n_detections": n_detections,
                        "n_frames": n_frames,
                        "n_tracks": n_tracks,
                        "blobs_per_frame": blobs_per_frame,
                        "detections_per_s": round(det_per_s, 1),
                    },
                    parity_metrics=parity_metrics_dict,
                    parity_verdict=parity_verdict_dict,
                )
            )
            logger.info(
                "tracking/%s [%s] (%s): median=%.2f ms (%.1f det/s), tracks=%d, detections=%d",
                preset_name,
                backend,
                ctx.workload.label,
                timing.median_ms,
                det_per_s,
                n_tracks,
                n_detections,
            )

    return results
