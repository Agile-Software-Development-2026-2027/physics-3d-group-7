"""Shared fixtures, variant registries, and GPU auto-skip hook for CI parity tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from apkit4d.benchmarks.datasets import (
    SyntheticTrackingConfig,
    SyntheticTrackingResult,
    SyntheticVolumeConfig,
    SyntheticVolumeResult,
    generate_synthetic_tracks,
    generate_synthetic_volume,
)
from apkit4d.benchmarks.metrics import (
    ParityTier,
    compare_blobs,
    compare_tracks,
    compare_volumes,
    evaluate_blob_parity,
    evaluate_track_parity,
    evaluate_volume_parity,
)
from apkit4d.benchmarks.telemetry import collect_device_info
from apkit4d.core.models import DetectionConfig, PreprocessingConfig, TrackingConfig
from apkit4d.detection.blob_detection import find_blobs
from apkit4d.detection.preprocessing import preprocess
from apkit4d.tracking.linker import ParticleLinker

PreprocessingFn = Callable[
    [NDArray[Any], PreprocessingConfig, tuple[float, float, float]],
    NDArray[np.float32],
]
DetectionFn = Callable[
    [NDArray[np.float32], NDArray[Any], DetectionConfig, tuple[float, float, float]],
    pd.DataFrame,
]
TrackingFn = Callable[[pd.DataFrame, TrackingConfig], pd.DataFrame]


@dataclass(frozen=True)
class ParityVariant[FnT]:
    """Registered algorithm/backend variant to validate against the reference oracle."""

    name: str
    tier: ParityTier
    fn: FnT
    requires_gpu: bool = False


def _preprocess_cpu_ref(
    raw: NDArray[Any],
    cfg: PreprocessingConfig,
    voxel_um: tuple[float, float, float],
) -> NDArray[np.float32]:
    return np.asarray(preprocess(raw, cfg, voxel_um, backend="cpu_ref"), dtype=np.float32)


def _preprocess_cpu_opt(
    raw: NDArray[Any],
    cfg: PreprocessingConfig,
    voxel_um: tuple[float, float, float],
) -> NDArray[np.float32]:
    return np.asarray(preprocess(raw, cfg, voxel_um, backend="cpu_opt"), dtype=np.float32)


def _detect_cpu_ref(
    preproc: NDArray[np.float32],
    raw: NDArray[Any],
    det_cfg: DetectionConfig,
    voxel_um: tuple[float, float, float],
) -> pd.DataFrame:
    blobs, _labels, _resp = find_blobs(
        image=preproc,
        p=det_cfg,
        voxel_dim=voxel_um,
        intensity=raw,
        frame=0,
        backend="cpu_ref",
    )
    return blobs


def _detect_cpu_opt(
    preproc: NDArray[np.float32],
    raw: NDArray[Any],
    det_cfg: DetectionConfig,
    voxel_um: tuple[float, float, float],
) -> pd.DataFrame:
    blobs, _labels, _resp = find_blobs(
        image=preproc,
        p=det_cfg,
        voxel_dim=voxel_um,
        intensity=raw,
        frame=0,
        backend="cpu_opt",
    )
    return blobs


def _track_cpu_ref(detections: pd.DataFrame, cfg: TrackingConfig) -> pd.DataFrame:
    return ParticleLinker(config=cfg, backend="cpu_ref").link(detections, seed=0, compute_stats=False).tracks


def _track_cpu_opt(detections: pd.DataFrame, cfg: TrackingConfig) -> pd.DataFrame:
    return ParticleLinker(config=cfg, backend="cpu_opt").link(detections, seed=0, compute_stats=False).tracks


PREPROCESSING_VARIANTS: tuple[ParityVariant[PreprocessingFn], ...] = (
    ParityVariant(name="cpu_ref", tier=ParityTier.TIER_1_EXACT, fn=_preprocess_cpu_ref),
    ParityVariant(name="cpu_opt", tier=ParityTier.TIER_1_EXACT, fn=_preprocess_cpu_opt),
)

DETECTION_VARIANTS: tuple[ParityVariant[DetectionFn], ...] = (
    ParityVariant(name="cpu_ref", tier=ParityTier.TIER_1_EXACT, fn=_detect_cpu_ref),
    ParityVariant(name="cpu_opt", tier=ParityTier.TIER_1_EXACT, fn=_detect_cpu_opt),
)

TRACKING_VARIANTS: tuple[ParityVariant[TrackingFn], ...] = (
    ParityVariant(name="cpu_ref", tier=ParityTier.TIER_1_EXACT, fn=_track_cpu_ref),
    ParityVariant(name="cpu_opt", tier=ParityTier.TIER_1_EXACT, fn=_track_cpu_opt),
)


def variant_params[FnT](variants: tuple[ParityVariant[FnT], ...]) -> list[Any]:
    """Build ``pytest.param`` entries, auto-marking GPU variants with ``pytest.mark.gpu``."""
    params: list[Any] = []
    for variant in variants:
        marks = [pytest.mark.gpu] if variant.requires_gpu else []
        params.append(pytest.param(variant, id=variant.name, marks=marks))
    return params


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-skip ``@pytest.mark.gpu`` tests when no CUDA GPU backend is present."""
    _ = config
    if collect_device_info().gpu_available:
        return
    skip_gpu = pytest.mark.skip(reason="No CUDA GPU device available on host")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture(scope="session")
def t0_volume() -> SyntheticVolumeResult:
    """Fast deterministic T0 3D anisotropic volume with isolated and touching blobs."""
    return generate_synthetic_volume(
        SyntheticVolumeConfig(
            shape_zyx=(16, 64, 64),
            n_isolated=8,
            n_touching_pairs=2,
            touching_sep_factor=1.35,
            background_level=30.0,
            gradient_strength=40.0,
            gaussian_noise_std=4.0,
            zero_inflation_frac=0.1,
            seed=42,
        ),
        frame=0,
    )


@pytest.fixture(scope="session")
def t0_tracks() -> SyntheticTrackingResult:
    """Fast deterministic T0 3D+T synthetic trajectories with crossings and gaps."""
    return generate_synthetic_tracks(
        SyntheticTrackingConfig(
            n_frames=12,
            shape_zyx=(16, 64, 64),
            n_smooth_tracks=4,
            n_crossing_pairs=1,
            n_gapped_tracks=2,
            gap_length_frames=2,
            position_jitter_um=0.15,
            seed=123,
        )
    )


def assert_volume_parity(
    ref: NDArray[Any],
    cand: NDArray[Any],
    tier: ParityTier,
) -> None:
    """Assert that ``cand`` satisfies ``tier`` volume parity against ``ref``."""
    metrics = compare_volumes(ref, cand)
    verdict = evaluate_volume_parity(metrics, tier=tier)
    assert verdict.passed, f"Volume parity failed ({tier.value}): {verdict.failures}; metrics={metrics}"


def assert_blob_parity(
    ref_blobs: pd.DataFrame,
    cand_blobs: pd.DataFrame,
    tier: ParityTier,
    det_cfg: DetectionConfig,
    voxel_um: tuple[float, float, float],
) -> None:
    """Assert that ``cand_blobs`` satisfies ``tier`` detection parity against ``ref_blobs``."""
    metrics = compare_blobs(
        ref_blobs,
        cand_blobs,
        diameter_xy_um=det_cfg.diameter_xy_um,
        diameter_z_um=det_cfg.diameter_z_um,
        voxel_um=voxel_um,
    )
    verdict = evaluate_blob_parity(metrics, tier=tier)
    assert verdict.passed, f"Blob parity failed ({tier.value}): {verdict.failures}; metrics={metrics}"


def assert_track_parity(
    ref_tracks: pd.DataFrame,
    cand_tracks: pd.DataFrame,
    tier: ParityTier,
    *,
    match_by: Literal["label", "spatial"] = "label",
) -> None:
    """Assert that ``cand_tracks`` satisfies ``tier`` trajectory parity against ``ref_tracks``."""
    metrics = compare_tracks(ref_tracks, cand_tracks, match_by=match_by)
    verdict = evaluate_track_parity(metrics, tier=tier)
    assert verdict.passed, f"Track parity failed ({tier.value}): {verdict.failures}; metrics={metrics}"
