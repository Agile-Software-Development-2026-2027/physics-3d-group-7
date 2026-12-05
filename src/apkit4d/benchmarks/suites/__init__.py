"""Benchmark suites for apkit4d preprocessing, detection, batching, tracking, and GPU resilience."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.benchmarks.datasets import (
    SyntheticPreset,
    SyntheticTrackingConfig,
    SyntheticVolumeConfig,
    WorkloadProfile,
    estimate_blobs_workload,
    estimate_czi_workload,
    estimate_synthetic_workload,
    generate_synthetic_stack,
    generate_synthetic_tracks,
    generate_synthetic_volume,
)
from apkit4d.io.czi import CziSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SuiteContext:
    """Shared execution context passed to every benchmark suite.

    Attributes:
        workload: Measured or synthetic ``WorkloadProfile`` describing the benchmark input.
        backends: Ordered backend names to run (e.g. ``("cpu_ref",)``).
        warmup: Number of warmup iterations per benchmark case.
        repeats: Number of timed iterations per benchmark case.
        max_frames: Frame cap for multi-frame and tracking suites.
    """

    workload: WorkloadProfile
    backends: tuple[str, ...] = ("cpu_ref",)
    warmup: int = 1
    repeats: int = 3
    max_frames: int = 10

    @classmethod
    def from_workload(
        cls,
        workload: WorkloadProfile,
        *,
        backends: tuple[str, ...] = ("cpu_ref",),
        warmup: int = 1,
        repeats: int | None = None,
        max_frames: int | None = None,
    ) -> SuiteContext:
        """Build a ``SuiteContext`` applying smart defaults from ``workload`` when omitted."""
        return cls(
            workload=workload,
            backends=backends,
            warmup=warmup,
            repeats=repeats if repeats is not None else workload.recommended_repeats,
            max_frames=max_frames if max_frames is not None else workload.recommended_max_frames,
        )

    @classmethod
    def from_inputs(
        cls,
        *,
        input_czi: Path | str | None = None,
        input_blobs: Path | str | None = None,
        synthetic: SyntheticPreset | str | None = None,
        backends: tuple[str, ...] = ("cpu_ref",),
        warmup: int = 1,
        repeats: int | None = None,
        max_frames: int | None = None,
    ) -> SuiteContext:
        """Resolve a ``WorkloadProfile`` from CLI/API input arguments and build a context."""
        if synthetic is not None and (input_czi is not None or input_blobs is not None):
            raise ValueError("Cannot combine --synthetic with --input or --blobs.")

        if input_czi is not None:
            workload = estimate_czi_workload(input_czi, blobs_path=input_blobs)
        elif input_blobs is not None:
            workload = estimate_blobs_workload(input_blobs)
        else:
            preset = synthetic if synthetic is not None else SyntheticPreset.SMALL
            workload = estimate_synthetic_workload(preset)

        return cls.from_workload(
            workload,
            backends=backends,
            warmup=warmup,
            repeats=repeats,
            max_frames=max_frames,
        )


def load_single_frame(
    ctx: SuiteContext,
    frame_idx: int = 0,
) -> tuple[NDArray[Any], tuple[float, float, float]]:
    """Load one 3D ``(Z, Y, X)`` raw volume and its ``voxel_um`` spacing for ``ctx.workload``."""
    wl = ctx.workload
    if wl.is_synthetic:
        assert wl.shape_tzyx is not None
        _, nz, ny, nx = wl.shape_tzyx
        if wl.synthetic_preset == SyntheticPreset.LARGE:
            n_isolated, n_pairs = 200, 30
        elif wl.synthetic_preset == SyntheticPreset.MEDIUM:
            n_isolated, n_pairs = 60, 10
        else:
            n_isolated, n_pairs = 20, 4
        synth = generate_synthetic_volume(
            SyntheticVolumeConfig(
                shape_zyx=(nz, ny, nx),
                voxel_um=wl.voxel_um,
                n_isolated=n_isolated,
                n_touching_pairs=n_pairs,
                seed=42 + frame_idx,
            ),
            frame=frame_idx,
        )
        return synth.raw_volume, synth.voxel_um

    if wl.czi_path is None:
        raise FileNotFoundError(
            f"Workload '{wl.name}' has no volumetric CZI input (source_kind={wl.source_kind})."
        )
    if not wl.czi_path.is_file():
        raise FileNotFoundError(f"CZI file not found: {wl.czi_path}")

    src = CziSource(wl.czi_path)
    try:
        raw = np.asarray(src.read(frame_idx))
        voxel_um = src.info.voxel
    finally:
        src.close()
    return raw, voxel_um


def load_frame_sequence(
    ctx: SuiteContext,
) -> tuple[list[NDArray[Any]], tuple[float, float, float], float]:
    """Load a list of 3D raw frames, ``voxel_um``, and ``dt_s`` for multi-frame benchmarks."""
    wl = ctx.workload
    if wl.is_synthetic:
        assert wl.shape_tzyx is not None
        n_frames = min(wl.shape_tzyx[0], max(1, ctx.max_frames))
        _, nz, ny, nx = wl.shape_tzyx
        tracks = generate_synthetic_tracks(
            SyntheticTrackingConfig(
                n_frames=max(6, n_frames),
                shape_zyx=(nz, ny, nx),
                voxel_um=wl.voxel_um,
                dt_s=wl.dt_s,
                n_smooth_tracks=8,
                n_crossing_pairs=2,
                n_gapped_tracks=2,
                seed=123,
            )
        )
        stack = generate_synthetic_stack(tracks, as_uint16=True, seed=999)
        return [stack[t] for t in range(n_frames)], wl.voxel_um, wl.dt_s

    if wl.czi_path is None:
        raise FileNotFoundError(
            f"Workload '{wl.name}' has no volumetric CZI input (source_kind={wl.source_kind})."
        )
    if not wl.czi_path.is_file():
        raise FileNotFoundError(f"CZI file not found: {wl.czi_path}")

    frames: list[NDArray[Any]] = []
    src = CziSource(wl.czi_path)
    try:
        total = min(src.info.n_t, max(1, ctx.max_frames))
        for t in range(total):
            frames.append(np.asarray(src.read(t)))
        voxel_um = src.info.voxel
        dt_s = src.info.dt_s if src.info.dt_s is not None else wl.dt_s
    finally:
        src.close()
    return frames, voxel_um, dt_s


def load_blobs_table(ctx: SuiteContext) -> tuple[pd.DataFrame, float]:
    """Load a detections DataFrame (`.parquet`, `.csv`, or synthetic) and ``dt_s``."""
    wl = ctx.workload
    if wl.is_synthetic:
        assert wl.shape_tzyx is not None
        n_frames = min(wl.shape_tzyx[0], max(6, ctx.max_frames))
        _, nz, ny, nx = wl.shape_tzyx
        is_small = wl.synthetic_preset == SyntheticPreset.SMALL
        synth = generate_synthetic_tracks(
            SyntheticTrackingConfig(
                n_frames=n_frames,
                shape_zyx=(nz, ny, nx),
                voxel_um=wl.voxel_um,
                dt_s=wl.dt_s,
                n_smooth_tracks=10 if is_small else 30,
                n_crossing_pairs=2 if is_small else 6,
                n_gapped_tracks=3 if is_small else 8,
                seed=123,
            )
        )
        return synth.detections, wl.dt_s

    if wl.blobs_path is not None and wl.blobs_path.is_file():
        suffix = wl.blobs_path.suffix.lower()
        if suffix == ".parquet":
            df = pd.read_parquet(wl.blobs_path)
        elif suffix == ".csv":
            df = pd.read_csv(wl.blobs_path)
        else:
            raise ValueError(f"Unsupported blobs table format '{wl.blobs_path.suffix}'.")
        if "frame" in df.columns and not df.empty:
            min_f = int(df["frame"].min())
            df = df[df["frame"] < min_f + max(1, ctx.max_frames)].reset_index(drop=True)
        return df, wl.dt_s

    raise FileNotFoundError(
        f"No blobs table (.parquet or .csv) available for workload '{wl.name}'. "
        "Pass --blobs <path> to benchmark tracking on this input."
    )
