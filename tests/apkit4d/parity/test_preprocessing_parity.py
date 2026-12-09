"""CI parity tests for 3D preprocessing backends and variants on T0 synthetic volumes."""

from __future__ import annotations

import numpy as np
import pytest

from apkit4d.benchmarks.datasets import SyntheticVolumeResult, get_parameter_presets
from apkit4d.detection.preprocessing import preprocess
from tests.apkit4d.parity.conftest import (
    PREPROCESSING_VARIANTS,
    ParityVariant,
    PreprocessingFn,
    assert_volume_parity,
    variant_params,
)

_PRESETS = get_parameter_presets()


@pytest.mark.parametrize("preset_name", list(_PRESETS.keys()))
@pytest.mark.parametrize("variant", variant_params(PREPROCESSING_VARIANTS))
def test_preprocessing_variant_parity(
    t0_volume: SyntheticVolumeResult,
    preset_name: str,
    variant: ParityVariant[PreprocessingFn],
) -> None:
    """Every registered preprocessing variant must satisfy its declared parity tier."""
    cfg = _PRESETS[preset_name].preprocessing
    ref = np.asarray(
        preprocess(t0_volume.raw_volume, cfg, t0_volume.voxel_um, backend="cpu_ref"),
        dtype=np.float32,
    )
    cand = variant.fn(t0_volume.raw_volume, cfg, t0_volume.voxel_um)

    assert cand.dtype == np.float32
    assert cand.shape == ref.shape
    assert_volume_parity(ref, cand, tier=variant.tier)


@pytest.mark.gpu
def test_preprocessing_gpu_backend_smoke(t0_volume: SyntheticVolumeResult) -> None:
    """Placeholder GPU parity gate auto-skipped cleanly on CPU-only CI runners."""
    cfg = _PRESETS["default_fast"].preprocessing
    ref = np.asarray(
        preprocess(t0_volume.raw_volume, cfg, t0_volume.voxel_um, backend="cpu_ref"),
        dtype=np.float32,
    )
    assert ref.shape == t0_volume.raw_volume.shape
