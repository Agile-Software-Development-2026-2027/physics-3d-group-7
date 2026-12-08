"""Worker-level frame detection, ROI extraction, and process resource management.

This module provides the core per-frame blob detection pipeline and worker task functions
executed across parallel processes.
"""

from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import psutil

from apkit4d.core.models import BgMode, DetectionConfig, ExecutionBackend, PreprocessingConfig
from apkit4d.core.roi import RegionOfInterest
from apkit4d.io.czi import CziSource
from apkit4d.pipeline.frame_stages import (
    coerce_blob_params,
    coerce_preproc_params,
    coerce_roi,
    crop_frame,
    detect_blobs_in_frame,
    preprocess_frame,
)

# Legacy fallback memory peak per worker process (in gigabytes)
RAM_PER_WORKER_GB: Final[float] = 1.2
_WORKER_PROCESS_OVERHEAD_GB: Final[float] = 0.30
_BASE_DETECTION_BUFFERS_F32: Final[float] = 6.0


def estimate_worker_ram_gb(
    shape_zyx: tuple[int, int, int],
    preproc: PreprocessingConfig | dict[str, Any] | None = None,
    blob: DetectionConfig | dict[str, Any] | None = None,
) -> float:
    """Estimate peak RAM (in GB) required by one worker process for a 3D volume.

    Computes ``0.30 GB (Python + library overhead) + k_buffers * (N_z * N_y * N_x * 4 / 1e9)``,
    accounting for active preprocessing buffers (e.g. wide-Gaussian FFT workspace or 3D CLAHE).

    Args:
        shape_zyx: Effective 3D volume shape ``(Z, Y, X)`` (after ROI cropping if any).
        preproc: Optional preprocessing configuration (or dict).
        blob: Optional detection configuration (or dict, reserved for future buffer scaling).

    Returns:
        Estimated peak RAM per worker in gigabytes.
    """
    _ = blob
    nz, ny, nx = (max(0, int(dim)) for dim in shape_zyx)
    frame_f32_gb = (nz * ny * nx * 4.0) / 1e9

    k_buffers = _BASE_DETECTION_BUFFERS_F32
    preproc_cfg = coerce_preproc_params(preproc) if preproc is not None else None
    if preproc_cfg is not None:
        if preproc_cfg.bg_mode == BgMode.WIDE_GAUSSIAN:
            k_buffers += 1.0
        if preproc_cfg.normalization_enabled and preproc_cfg.clahe_enabled:
            # 3D skimage.exposure.equalize_adapthist allocates float64 + uint16 buffers
            k_buffers += 10.0

    return round(_WORKER_PROCESS_OVERHEAD_GB + k_buffers * frame_f32_gb, 3)


def detect_volume(
    volume: np.ndarray,
    t: int,
    voxel_um: tuple[float, float, float],
    dt_s: float | None = None,
    pp: PreprocessingConfig | dict[str, Any] | None = None,
    bp: DetectionConfig | dict[str, Any] | None = None,
    roi: RegionOfInterest | dict[str, Any] | Any | None = None,
    include_time: bool = False,
    backend: ExecutionBackend | str = ExecutionBackend.CPU_FAST,
) -> pd.DataFrame:
    """Execute ROI crop -> preprocessing -> blob detection on an already-loaded 3D volume."""
    roi_obj = coerce_roi(roi)
    preproc_obj = coerce_preproc_params(pp)
    blob_obj = coerce_blob_params(bp)

    cropped = crop_frame(volume, frame=t, voxel_um=voxel_um, roi=roi_obj)
    preproc = preprocess_frame(cropped, preproc_obj, backend=backend)
    result = detect_blobs_in_frame(
        preproc,
        blob_obj,
        dt_s=dt_s,
        include_time=include_time,
        return_labels=False,
        require_normalized=False,
        backend=backend,
    )
    return result.detections


def cap_workers(
    requested: int,
    per_worker_gb: float = RAM_PER_WORKER_GB,
    ram_fraction: float = 0.6,
) -> tuple[int, str]:
    """Limit worker processes to avoid exhausting system RAM.

    Each worker process holds the 3D volume and intermediate float32 arrays in memory.

    Args:
        requested: Number of worker processes requested by caller.
        per_worker_gb: Estimated RAM required per worker in gigabytes.
        ram_fraction: Maximum fraction of available RAM allowed for workers.

    Returns:
        Tuple of (capped_worker_count, reason_explanation).

    RefactorNote:
        Refactored from ``batch.py``, function ``cap_workers``.
    """
    try:
        avail_gb = psutil.virtual_memory().available / 1e9
    except Exception:
        return requested, ""

    cap = max(1, int(ram_fraction * avail_gb / per_worker_gb))
    if requested <= cap:
        return (
            requested,
            f"{avail_gb:.0f} GB free, ~{requested * per_worker_gb:.0f} GB estimated",
        )
    return cap, (
        f"reduced from {requested} to {cap}: {avail_gb:.0f} GB free, ~{per_worker_gb:.1f} GB per process"
    )


def detect_frame(
    src: CziSource,
    t: int,
    pp: PreprocessingConfig | dict[str, Any] | None = None,
    bp: DetectionConfig | dict[str, Any] | None = None,
    roi: RegionOfInterest | dict[str, Any] | Any | None = None,
    include_time: bool = False,
    backend: ExecutionBackend | str = ExecutionBackend.CPU_FAST,
) -> pd.DataFrame:
    """Execute reading -> ROI crop -> preprocessing -> blob detection on a single frame.

    This function can be called directly by the GUI to inspect single-frame blob detections.

    Args:
        src: CziSource instance providing frame access.
        t: Zero-based frame timepoint index.
        pp: Preprocessing parameters (PreprocessingConfig or dict).
        bp: Blob detection parameters (DetectionConfig or dict).
        roi: Optional RegionOfInterest (world coordinates, micrometers) or dictionary
            specifying ROI bounds. None processes the whole volume.
        include_time: If True, inserts timestamp 't_s' at column index 1.
        backend: Execution backend (``ExecutionBackend.CPU_FAST`` or ``ExecutionBackend.CPU_LEGACY``).

    Returns:
        DataFrame containing blob detections with DETECTION_COLUMNS.

    RefactorNote:
        Refactored from ``batch.py``, function ``detect_frame``.
    """
    volume = src.read(t)
    return detect_volume(
        volume=volume,
        t=t,
        voxel_um=src.info.voxel,
        dt_s=src.info.dt_s,
        pp=pp,
        bp=bp,
        roi=roi,
        include_time=include_time,
        backend=backend,
    )


def _detect_frames_worker(
    czi_path: str | Path,
    channel: int,
    pp: PreprocessingConfig | dict[str, Any] | None = None,
    bp: DetectionConfig | dict[str, Any] | None = None,
    frames: list[int] | None = None,
    roi: RegionOfInterest | dict[str, Any] | Any | None = None,
    *,
    pp_dict: dict[str, Any] | None = None,
    bp_dict: dict[str, Any] | None = None,
    backend: ExecutionBackend | str = ExecutionBackend.CPU_FAST,
) -> list[pd.DataFrame]:
    """Execute blob detection across a chunk of frames inside a worker process.

    Each worker instantiates its own CziSource since native file handles cannot be
    safely shared across processes. Parameter dataclasses (PreprocessingConfig,
    DetectionConfig, RegionOfInterest) are pickled directly across processes b
    ProcessPoolExecutor.

    Args:
        czi_path: Path to CZI microscopy acquisition file.
        channel: Channel index to process.
        pp: Preprocessing configuration (PreprocessingConfig or dict).
        bp: Blob detection configuration (DetectionConfig or dict).
        frames: List of frame indices to process.
        roi: Optional RegionOfInterest bounds specification or dict.
        pp_dict: Backward-compatible alias for pp.
        bp_dict: Backward-compatible alias for bp.
        backend: Execution backend for preprocessing and detection.

    Returns:
        List of detection DataFrames, one per frame.

    RefactorNote:
        Refactored from ``batch.py``, function ``_work``.
        Accepts direct dataclasses natively pickled by ProcessPoolExecutor while
        retaining dict/duck-typing compatibility.
    """
    if pp is None and pp_dict is not None:
        pp = pp_dict
    if bp is None and bp_dict is not None:
        bp = bp_dict

    preproc_params = coerce_preproc_params(pp)
    blob_params = coerce_blob_params(bp)
    roi_params = coerce_roi(roi)

    frame_list = frames if frames is not None else []
    src = CziSource(Path(czi_path), channel=channel)
    try:
        return [
            detect_frame(
                src,
                frame_idx,
                pp=preproc_params,
                bp=blob_params,
                roi=roi_params,
                backend=backend,
            )
            for frame_idx in frame_list
        ]
    finally:
        src.close()
