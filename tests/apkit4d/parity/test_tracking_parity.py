"""CI parity tests for particle tracking backends and variants on T0 synthetic trajectories."""

from __future__ import annotations

import pandas as pd
import pytest

from apkit4d.analysis.metrics import compute_track_statistics
from apkit4d.benchmarks.datasets import SyntheticTrackingResult, get_tracking_presets
from apkit4d.tracking.linker import ParticleLinker
from tests.apkit4d.parity.conftest import (
    TRACKING_VARIANTS,
    ParityVariant,
    TrackingFn,
    assert_track_parity,
    variant_params,
)

_TRACKING_PRESETS = get_tracking_presets()


@pytest.mark.parametrize("preset_name", list(_TRACKING_PRESETS.keys()))
@pytest.mark.parametrize("variant", variant_params(TRACKING_VARIANTS))
def test_tracking_variant_parity(
    t0_tracks: SyntheticTrackingResult,
    preset_name: str,
    variant: ParityVariant[TrackingFn],
) -> None:
    """Every registered tracking variant must satisfy its declared parity tier."""
    cfg = _TRACKING_PRESETS[preset_name].resolve_for_context(dt_s=t0_tracks.config.dt_s)
    ref_tracks = ParticleLinker(config=cfg).link(t0_tracks.detections, seed=0, compute_stats=False).tracks
    cand_tracks = variant.fn(t0_tracks.detections, cfg)

    assert_track_parity(ref_tracks, cand_tracks, tier=variant.tier, match_by="label")

    # Also verify downstream track statistics consistency
    ref_stats = compute_track_statistics(ref_tracks)
    cand_stats = compute_track_statistics(cand_tracks)
    pd.testing.assert_frame_equal(ref_stats, cand_stats, check_exact=False, rtol=1e-5, atol=1e-6)
