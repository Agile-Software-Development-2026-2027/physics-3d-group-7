"""CI parity tests for particle tracking backends and variants on T0 synthetic trajectories."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apkit4d.analysis.metrics import compute_track_statistics, compute_track_statistics_reference
from apkit4d.benchmarks.datasets import SyntheticTrackingResult, get_tracking_presets
from apkit4d.benchmarks.metrics import ParityTier
from apkit4d.core.models import TrackingConfig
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
    ref_tracks = (
        ParticleLinker(config=cfg, backend="cpu_ref")
        .link(t0_tracks.detections, seed=0, compute_stats=False)
        .tracks
    )
    cand_tracks = variant.fn(t0_tracks.detections, cfg)

    assert_track_parity(ref_tracks, cand_tracks, tier=variant.tier, match_by="label")

    # Verify per-detection uncertainty columns match exactly for LAP presets
    for col in ("reliability", "margin_sigma", "candidate_count"):
        if col in ref_tracks.columns:
            pd.testing.assert_series_equal(
                ref_tracks[col],
                cand_tracks[col],
                check_exact=False,
                rtol=1e-5,
                atol=1e-6,
            )

    # Also verify downstream track statistics consistency (reference vs vectorized)
    ref_stats = compute_track_statistics_reference(ref_tracks)
    cand_stats = compute_track_statistics(cand_tracks)
    pd.testing.assert_frame_equal(ref_stats, cand_stats, check_exact=False, rtol=1e-5, atol=1e-6)


def test_tracking_dense_gap_percolation_tier1_parity() -> None:
    """Verify full ParticleLinker Tier 1 parity when gap closing percolates > 64 segments."""
    rng = np.random.default_rng(2026)
    n_particles = 80
    n_frames = 12
    positions = rng.uniform(0.0, 40.0, size=(n_particles, 3)).astype(np.float32)
    velocities = rng.uniform(-1.5, 1.5, size=(n_particles, 3)).astype(np.float32)

    records: list[dict[str, float | int]] = []
    det_label = 1
    for f in range(n_frames):
        # Drop ~25% of detections per frame to create many broken segments that percolate in GC
        present = rng.random(n_particles) > 0.25
        for p in np.flatnonzero(present):
            pos = positions[p] + velocities[p] * f + rng.normal(0.0, 0.2, size=3)
            records.append(
                {
                    "frame": f,
                    "t_s": f * 0.05,
                    "label": det_label,
                    "z_um": float(pos[0]),
                    "y_um": float(pos[1]),
                    "x_um": float(pos[2]),
                }
            )
            det_label += 1

    detections = pd.DataFrame(records)
    cfg = TrackingConfig(
        max_dist_um=10.0,
        max_gap=3,
        gap_dist_um=15.0,
        min_len=3,
        mc_resamples=10,
    )

    ref_res = ParticleLinker(config=cfg, backend="cpu_ref").link(detections, seed=0, compute_stats=True)
    opt_res = ParticleLinker(config=cfg, backend="cpu_opt").link(detections, seed=0, compute_stats=True)

    assert_track_parity(ref_res.tracks, opt_res.tracks, tier=ParityTier.TIER_1_EXACT, match_by="label")
    for col in ("reliability", "margin_sigma", "candidate_count"):
        pd.testing.assert_series_equal(
            ref_res.tracks[col],
            opt_res.tracks[col],
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )
    pd.testing.assert_frame_equal(ref_res.stats, opt_res.stats, check_exact=False, rtol=1e-5, atol=1e-6)
