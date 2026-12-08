"""Multi-frame batch pipeline throughput benchmark suite."""

from __future__ import annotations

import inspect
import logging
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.benchmarks.datasets import get_parameter_presets
from apkit4d.benchmarks.metrics import ParityTier, compare_blobs, evaluate_blob_parity
from apkit4d.benchmarks.suites import SuiteContext, load_frame_sequence
from apkit4d.benchmarks.telemetry import BenchmarkCaseResult, BenchmarkTiming, run_with_warmup
from apkit4d.detection.blob_detection import find_blobs
from apkit4d.detection.preprocessing import preprocess
from apkit4d.io.czi import PrefetchingFrameReader

logger = logging.getLogger(__name__)


class _ListFrameSource:
    """Minimal frame source adapter wrapping a pre-loaded list of 3D frames."""

    def __init__(self, frames: list[NDArray[Any]]) -> None:
        self._frames = frames

    def read(self, t: int = 0) -> NDArray[Any]:
        return self._frames[t]


def _call_find_blobs(
    preproc: NDArray[np.float32],
    raw: NDArray[Any],
    det_cfg: Any,
    voxel_um: tuple[float, float, float],
    frame_idx: int,
    backend: str,
) -> pd.DataFrame:
    """Invoke ``find_blobs``, forwarding ``backend`` when supported by the installed version."""
    kwargs: dict[str, Any] = {
        "image": preproc,
        "p": det_cfg,
        "voxel_dim": voxel_um,
        "intensity": raw,
        "frame": frame_idx,
    }
    if "backend" in inspect.signature(find_blobs).parameters:
        kwargs["backend"] = backend
    blobs, _labels, _resp = find_blobs(**kwargs)
    return blobs


def _run_sequential_frames_cpu_ref(
    frames: list[NDArray[Any]],
    voxel_um: tuple[float, float, float],
) -> pd.DataFrame:
    """Run reference preprocess + find_blobs sequentially over a list of 3D frames."""
    preset = get_parameter_presets()["default_fast"]
    tables: list[pd.DataFrame] = []
    for frame_idx, raw in enumerate(frames):
        preproc = np.asarray(
            preprocess(raw, preset.preprocessing, voxel_um, backend="cpu_ref"),
            dtype=np.float32,
        )
        blobs = _call_find_blobs(preproc, raw, preset.detection, voxel_um, frame_idx, "cpu_ref")
        if not blobs.empty:
            tables.append(blobs)
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def _run_sequential_frames_cpu_opt(
    frames: list[NDArray[Any]],
    voxel_um: tuple[float, float, float],
) -> pd.DataFrame:
    """Run optimized preprocess + find_blobs with ``PrefetchingFrameReader`` over a frame sequence."""
    preset = get_parameter_presets()["default_fast"]
    tables: list[pd.DataFrame] = []
    source = _ListFrameSource(frames)
    with PrefetchingFrameReader(source, range(len(frames)), max_prefetch=4) as reader:
        for frame_idx, raw in reader:
            preproc = np.asarray(
                preprocess(raw, preset.preprocessing, voxel_um, backend="cpu_opt"),
                dtype=np.float32,
            )
            blobs = _call_find_blobs(preproc, raw, preset.detection, voxel_um, frame_idx, "cpu_opt")
            if not blobs.empty:
                tables.append(blobs)
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def _run_batch_backend(
    frames: list[NDArray[Any]],
    voxel_um: tuple[float, float, float],
    backend: str,
) -> pd.DataFrame:
    """Dispatch multi-frame detection to the requested backend."""
    if backend == "cpu_ref":
        return _run_sequential_frames_cpu_ref(frames, voxel_um)
    if backend == "cpu_opt":
        return _run_sequential_frames_cpu_opt(frames, voxel_um)
    raise NotImplementedError(f"Batch backend '{backend}' is not yet registered.")


def run_batch_pipeline_suite(ctx: SuiteContext) -> list[BenchmarkCaseResult]:
    """Benchmark multi-frame detection throughput across backends.

    Args:
        ctx: Shared suite execution context.

    Returns:
        List of ``BenchmarkCaseResult`` entries.
    """
    try:
        frames, voxel_um, _dt_s = load_frame_sequence(ctx)
    except FileNotFoundError as exc:
        return [
            BenchmarkCaseResult(
                suite="batch_pipeline",
                case_name="sequential",
                backend=ctx.backends[0] if ctx.backends else "cpu_ref",
                workload=ctx.workload.label,
                timing=BenchmarkTiming(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                status="skipped",
                note=str(exc),
            )
        ]

    n_frames = len(frames)
    total_voxels = sum(int(f.size) for f in frames)
    det_cfg = get_parameter_presets()["default_fast"].detection

    results: list[BenchmarkCaseResult] = []
    ref_blobs: pd.DataFrame | None = None

    for backend in ctx.backends:
        try:
            blobs, timing = run_with_warmup(
                lambda b=backend: _run_batch_backend(frames, voxel_um, b),
                warmup=ctx.warmup,
                repeats=ctx.repeats,
            )
        except NotImplementedError as exc:
            results.append(
                BenchmarkCaseResult(
                    suite="batch_pipeline",
                    case_name=f"sequential_{n_frames}f",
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
            ref_blobs = blobs
        elif ref_blobs is not None:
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

        fps = n_frames / max(timing.median_ms / 1000.0, 1e-9)
        ms_per_frame = timing.median_ms / max(n_frames, 1)
        mvox_per_s = (total_voxels / 1e6) / max(timing.median_ms / 1000.0, 1e-9)
        results.append(
            BenchmarkCaseResult(
                suite="batch_pipeline",
                case_name=f"sequential_{n_frames}f",
                backend=backend,
                workload=ctx.workload.label,
                timing=timing,
                extra={
                    "n_frames": n_frames,
                    "n_blobs": int(len(blobs)),
                    "fps": round(fps, 3),
                    "ms_per_frame": round(ms_per_frame, 2),
                    "mvoxels_per_s": round(mvox_per_s, 2),
                },
                parity_metrics=parity_metrics_dict,
                parity_verdict=parity_verdict_dict,
            )
        )
        logger.info(
            "batch_pipeline/sequential_%df [%s] (%s): median=%.2f ms (%.2f fps, %.2f MVox/s, %d blobs)",
            n_frames,
            backend,
            ctx.workload.label,
            timing.median_ms,
            fps,
            mvox_per_s,
            len(blobs),
        )

    return results
