"""Benchmark suites for apkit4d preprocessing, detection, batching, tracking, and GPU resilience."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.io.czi import CziSource
from benchmarks.datasets import (
    DatasetSpec,
    DatasetTier,
    SyntheticTrackingConfig,
    SyntheticVolumeConfig,
    generate_synthetic_stack,
    generate_synthetic_tracks,
    generate_synthetic_volume,
    resolve_dataset,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SuiteContext:
    """Shared execution context passed to every benchmark suite.

    Attributes:
        tier: Dataset tier being benchmarked.
        spec: Resolved ``DatasetSpec`` for ``tier``.
        backends: Ordered backend names to run (e.g. ``("cpu_ref",)``).
        warmup: Number of warmup iterations per benchmark case.
        repeats: Number of timed iterations per benchmark case.
        max_frames: Optional cap on number of frames for multi-frame/tracking suites.
        data_dir: Optional directory containing real ``.czi`` / ``_blobs.parquet`` datasets.
    """

    tier: DatasetTier
    spec: DatasetSpec
    backends: tuple[str, ...] = ("cpu_ref",)
    warmup: int = 1
    repeats: int = 3
    max_frames: int | None = None
    data_dir: Path | None = None

    @classmethod
    def from_tier(
        cls,
        tier: DatasetTier,
        *,
        backends: tuple[str, ...] = ("cpu_ref",),
        warmup: int = 1,
        repeats: int = 3,
        max_frames: int | None = None,
        data_dir: Path | None = None,
    ) -> SuiteContext:
        """Build a ``SuiteContext`` by resolving ``tier``."""
        spec = resolve_dataset(tier, data_dir=data_dir)
        return cls(
            tier=tier,
            spec=spec,
            backends=backends,
            warmup=warmup,
            repeats=repeats,
            max_frames=max_frames,
            data_dir=data_dir,
        )


def load_single_frame(
    ctx: SuiteContext,
    frame_idx: int = 0,
) -> tuple[NDArray[Any], tuple[float, float, float]]:
    """Load one 3D ``(Z, Y, X)`` raw volume and its ``voxel_um`` spacing for ``ctx.tier``."""
    spec = ctx.spec
    if spec.is_synthetic:
        _, nz, ny, nx = spec.shape_tzyx
        n_isolated = 20 if ctx.tier == DatasetTier.T0_SMALL else 60
        n_pairs = 4 if ctx.tier == DatasetTier.T0_SMALL else 10
        synth = generate_synthetic_volume(
            SyntheticVolumeConfig(
                shape_zyx=(nz, ny, nx),
                voxel_um=spec.voxel_um,
                n_isolated=n_isolated,
                n_touching_pairs=n_pairs,
                seed=42 + frame_idx,
            ),
            frame=frame_idx,
        )
        return synth.raw_volume, synth.voxel_um

    if spec.czi_path is None or not spec.czi_path.is_file():
        raise FileNotFoundError(f"Dataset {ctx.tier.value} CZI file not found: {spec.czi_path}")

    src = CziSource(spec.czi_path)
    try:
        raw = np.asarray(src.read(frame_idx))
        voxel_um = src.info.voxel
    finally:
        src.close()
    return raw, voxel_um


def load_frame_sequence(
    ctx: SuiteContext,
    *,
    default_max_frames: int = 10,
) -> tuple[list[NDArray[Any]], tuple[float, float, float], float]:
    """Load a list of 3D raw frames, ``voxel_um``, and ``dt_s`` for multi-frame benchmarks."""
    spec = ctx.spec
    limit = ctx.max_frames if ctx.max_frames is not None else default_max_frames
    n_frames = min(spec.shape_tzyx[0], max(1, limit))

    if spec.is_synthetic:
        _, nz, ny, nx = spec.shape_tzyx
        tracks = generate_synthetic_tracks(
            SyntheticTrackingConfig(
                n_frames=max(6, n_frames),
                shape_zyx=(nz, ny, nx),
                voxel_um=spec.voxel_um,
                dt_s=spec.dt_s,
                n_smooth_tracks=8,
                n_crossing_pairs=2,
                n_gapped_tracks=2,
                seed=123,
            )
        )
        stack = generate_synthetic_stack(tracks, as_uint16=True, seed=999)
        return [stack[t] for t in range(n_frames)], spec.voxel_um, spec.dt_s

    if spec.czi_path is None or not spec.czi_path.is_file():
        raise FileNotFoundError(f"Dataset {ctx.tier.value} CZI file not found: {spec.czi_path}")

    frames: list[NDArray[Any]] = []
    src = CziSource(spec.czi_path)
    try:
        total = min(src.info.n_t, n_frames)
        for t in range(total):
            frames.append(np.asarray(src.read(t)))
        voxel_um = src.info.voxel
        dt_s = src.info.dt_s if src.info.dt_s is not None else spec.dt_s
    finally:
        src.close()
    return frames, voxel_um, dt_s


def load_blobs_table(ctx: SuiteContext) -> tuple[pd.DataFrame, float]:
    """Load a detections DataFrame and ``dt_s`` for tracking benchmarks."""
    spec = ctx.spec
    if spec.is_synthetic:
        n_frames = (
            min(spec.shape_tzyx[0], ctx.max_frames) if ctx.max_frames is not None else spec.shape_tzyx[0]
        )
        _, nz, ny, nx = spec.shape_tzyx
        synth = generate_synthetic_tracks(
            SyntheticTrackingConfig(
                n_frames=max(6, n_frames),
                shape_zyx=(nz, ny, nx),
                voxel_um=spec.voxel_um,
                dt_s=spec.dt_s,
                n_smooth_tracks=10 if ctx.tier == DatasetTier.T0_SMALL else 30,
                n_crossing_pairs=2 if ctx.tier == DatasetTier.T0_SMALL else 6,
                n_gapped_tracks=3 if ctx.tier == DatasetTier.T0_SMALL else 8,
                seed=123,
            )
        )
        return synth.detections, spec.dt_s

    if spec.blobs_parquet_path is not None and spec.blobs_parquet_path.is_file():
        df = pd.read_parquet(spec.blobs_parquet_path)
        if ctx.max_frames is not None and "frame" in df.columns:
            min_f = int(df["frame"].min())
            df = df[df["frame"] < min_f + ctx.max_frames].reset_index(drop=True)
        return df, spec.dt_s

    raise FileNotFoundError(
        f"No pre-extracted blobs Parquet available for tier {ctx.tier.value}: {spec.blobs_parquet_path}"
    )
