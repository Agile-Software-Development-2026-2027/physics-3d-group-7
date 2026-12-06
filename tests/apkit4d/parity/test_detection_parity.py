"""CI parity tests for 3D blob detection backends and variants on T0 synthetic volumes."""

from __future__ import annotations

import numpy as np
import pytest

from apkit4d.benchmarks.datasets import SyntheticVolumeResult
from apkit4d.benchmarks.metrics import compare_blobs
from apkit4d.core.models import BgMode, DetectionConfig, PreprocessingConfig
from apkit4d.detection.blob_detection import DETECTION_COLUMNS, find_blobs
from apkit4d.detection.preprocessing import preprocess
from tests.apkit4d.parity.conftest import (
    DETECTION_VARIANTS,
    DetectionFn,
    ParityVariant,
    assert_blob_parity,
    variant_params,
)


@pytest.fixture(scope="module")
def _t0_preprocessed_and_ref_blobs(
    t0_volume: SyntheticVolumeResult,
) -> tuple[np.ndarray, DetectionConfig, object]:
    """Compute preprocessed T0 volume and golden cpu_ref detections once per module."""
    preproc_cfg = PreprocessingConfig(
        bg_mode=BgMode.PERCENTILE_PER_SLICE,
        bg_percentile=50.0,
        normalization_enabled=True,
        lowest_intensity=0.0,
        highest_intensity=1000.0,
    )
    det_cfg = DetectionConfig()
    preproc = np.asarray(preprocess(t0_volume.raw_volume, preproc_cfg, t0_volume.voxel_um), dtype=np.float32)
    ref_blobs, _labels, _resp = find_blobs(
        image=preproc,
        p=det_cfg,
        voxel_dim=t0_volume.voxel_um,
        intensity=t0_volume.raw_volume,
        frame=0,
        backend="cpu_ref",
    )
    return preproc, det_cfg, ref_blobs


@pytest.mark.parametrize("variant", variant_params(DETECTION_VARIANTS))
def test_detection_variant_parity(
    t0_volume: SyntheticVolumeResult,
    _t0_preprocessed_and_ref_blobs: tuple[np.ndarray, DetectionConfig, object],
    variant: ParityVariant[DetectionFn],
) -> None:
    """Every registered detection variant must emit DETECTION_COLUMNS and pass its parity tier."""
    preproc, det_cfg, ref_blobs = _t0_preprocessed_and_ref_blobs
    cand_blobs = variant.fn(preproc, t0_volume.raw_volume, det_cfg, t0_volume.voxel_um)

    assert list(cand_blobs.columns) == DETECTION_COLUMNS
    assert_blob_parity(ref_blobs, cand_blobs, tier=variant.tier, det_cfg=det_cfg, voxel_um=t0_volume.voxel_um)


def test_detection_reference_recovers_t0_ground_truth(
    t0_volume: SyntheticVolumeResult,
    _t0_preprocessed_and_ref_blobs: tuple[np.ndarray, DetectionConfig, object],
) -> None:
    """Reference oracle itself must accurately recover synthetic ground-truth centroids."""
    _preproc, det_cfg, ref_blobs = _t0_preprocessed_and_ref_blobs
    metrics = compare_blobs(
        t0_volume.ground_truth,
        ref_blobs,
        diameter_xy_um=det_cfg.diameter_xy_um,
        diameter_z_um=det_cfg.diameter_z_um,
        voxel_um=t0_volume.voxel_um,
    )
    assert metrics.f1 >= 0.85
    assert metrics.centroid_err_xy_vox_rmse < 0.5


@pytest.mark.gpu
def test_detection_gpu_backend_smoke(
    t0_volume: SyntheticVolumeResult,
    _t0_preprocessed_and_ref_blobs: tuple[np.ndarray, DetectionConfig, object],
) -> None:
    """Placeholder GPU detection parity gate auto-skipped cleanly on CPU-only CI runners."""
    _preproc, _det_cfg, ref_blobs = _t0_preprocessed_and_ref_blobs
    assert len(ref_blobs) > 0
