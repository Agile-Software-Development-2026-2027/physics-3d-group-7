"""Unit tests for apkit4d.benchmarks.metrics (volume, blob, and trajectory parity comparators)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from apkit4d.benchmarks.metrics import (
    ParityTier,
    adjusted_rand_index,
    compare_blobs,
    compare_tracks,
    compare_volumes,
    evaluate_blob_parity,
    evaluate_track_parity,
    evaluate_volume_parity,
    normalized_mutual_info,
)


class TestVolumeParityMetrics:
    """Tests for voxel-level 3D volume comparison and tier evaluation."""

    def test_identical_and_near_identical_volumes_pass_tier1(self) -> None:
        rng = np.random.default_rng(0)
        ref = rng.uniform(0.0, 1.0, size=(6, 32, 32)).astype(np.float32)

        m_exact = compare_volumes(ref, ref.copy())
        assert m_exact.max_abs_err == 0.0
        assert m_exact.rmse == 0.0
        assert m_exact.ssim_3d == pytest.approx(1.0)
        assert m_exact.zero_fraction_delta == 0.0
        assert m_exact.nan_inf_count == 0
        assert m_exact.allclose_tier1
        assert evaluate_volume_parity(m_exact, ParityTier.TIER_1_EXACT).passed

        # Tiny float32 rounding error within Tier 1 tolerance
        cand = ref + np.float32(5e-7)
        m_close = compare_volumes(ref, cand)
        assert m_close.allclose_tier1
        assert evaluate_volume_parity(m_close, ParityTier.TIER_1_EXACT).passed

    def test_large_perturbation_and_nonfinite_fail(self) -> None:
        rng = np.random.default_rng(1)
        ref = rng.uniform(0.0, 1.0, size=(4, 24, 24)).astype(np.float32)
        cand = ref + np.float32(0.05)

        m_diff = compare_volumes(ref, cand)
        assert not m_diff.allclose_tier1
        verdict_t1 = evaluate_volume_parity(m_diff, ParityTier.TIER_1_EXACT)
        assert not verdict_t1.passed
        assert len(verdict_t1.failures) == 1

        cand_nan = ref.copy()
        cand_nan[0, 0, 0] = np.nan
        cand_nan[1, 2, 3] = np.inf
        m_nan = compare_volumes(ref, cand_nan)
        assert m_nan.nan_inf_count == 2
        assert not evaluate_volume_parity(m_nan, ParityTier.TIER_1_EXACT).passed
        assert not evaluate_volume_parity(m_nan, ParityTier.TIER_2_APPROXIMATE).passed

    def test_constant_zero_volumes_and_error_cases(self) -> None:
        zeros = np.zeros((4, 16, 16), dtype=np.float32)
        m_zero = compare_volumes(zeros, zeros)
        assert m_zero.ssim_3d == 1.0
        assert m_zero.allclose_tier1
        assert json.dumps(m_zero.to_dict())

        with pytest.raises(ValueError, match="shape mismatch"):
            compare_volumes(zeros, np.zeros((4, 16, 15), dtype=np.float32))
        with pytest.raises(ValueError, match="Expected 3D"):
            compare_volumes(np.zeros((16, 16)), np.zeros((16, 16)))


class TestBlobParityMetrics:
    """Tests for per-frame 1-to-1 optimal 3D blob matching."""

    @staticmethod
    def _make_blobs() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "frame": [0, 0, 1, 1],
                "label": [1, 2, 1, 2],
                "z_um": [100.0, 200.0, 110.0, 210.0],
                "y_um": [50.0, 150.0, 52.0, 152.0],
                "x_um": [60.0, 160.0, 62.0, 162.0],
                "n_voxels": [30, 45, 32, 44],
                "volume_um3": [4300.0, 6450.0, 4580.0, 6300.0],
                "mean_intensity": [250.0, 400.0, 260.0, 390.0],
            }
        )

    def test_exact_match_passes_tier1(self) -> None:
        ref = self._make_blobs()
        m = compare_blobs(ref, ref.copy())
        assert m.n_matched == 4
        assert m.precision == 1.0
        assert m.recall == 1.0
        assert m.f1 == 1.0
        assert m.centroid_err_vox_p99 == 0.0
        assert m.volume_r2 == pytest.approx(1.0)
        assert m.intensity_r2 == pytest.approx(1.0)
        assert evaluate_blob_parity(m, ParityTier.TIER_1_EXACT).passed
        assert json.dumps(m.to_dict())

    def test_small_shift_fails_tier1_passes_tier2(self) -> None:
        ref = self._make_blobs()
        cand = ref.copy()
        # Shift by ~0.1 voxels in XY (0.28 um) and ~0.05 voxels in Z (0.9 um)
        cand["x_um"] = cand["x_um"] + 0.28
        cand["z_um"] = cand["z_um"] + 0.9
        cand["volume_um3"] = cand["volume_um3"] * 1.02

        m = compare_blobs(ref, cand)
        assert m.f1 == 1.0
        assert not evaluate_blob_parity(m, ParityTier.TIER_1_EXACT).passed
        assert evaluate_blob_parity(m, ParityTier.TIER_2_APPROXIMATE).passed

    def test_missed_extra_and_empty_blobs(self) -> None:
        ref = self._make_blobs()
        # Drop 1 ref blob and add 1 spurious far-away blob
        cand = ref.iloc[:3].copy()
        extra = pd.DataFrame(
            {
                "frame": [1],
                "label": [99],
                "z_um": [500.0],
                "y_um": [500.0],
                "x_um": [500.0],
                "n_voxels": [20],
                "volume_um3": [3000.0],
                "mean_intensity": [200.0],
            }
        )
        cand = pd.concat([cand, extra], ignore_index=True)

        m = compare_blobs(ref, cand)
        assert m.n_ref == 4
        assert m.n_cand == 4
        assert m.n_matched == 3
        assert m.precision == pytest.approx(0.75)
        assert m.recall == pytest.approx(0.75)
        assert m.f1 == pytest.approx(0.75)
        assert not evaluate_blob_parity(m, ParityTier.TIER_2_APPROXIMATE).passed

        empty = ref.iloc[:0].copy()
        m_both_empty = compare_blobs(empty, empty)
        assert m_both_empty.f1 == 1.0
        m_one_empty = compare_blobs(ref, empty)
        assert m_one_empty.f1 == 0.0


class TestClusteringAndTrackParityMetrics:
    """Tests for pure-NumPy ARI/NMI and trajectory parity comparators."""

    def test_ari_and_nmi_invariants(self) -> None:
        a = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        b_relabeled = np.array([10, 10, 10, 20, 20, 20, 30, 30])
        assert adjusted_rand_index(a, b_relabeled) == pytest.approx(1.0)
        assert normalized_mutual_info(a, b_relabeled) == pytest.approx(1.0)

        c_split = np.array([0, 0, 3, 1, 1, 1, 2, 2])
        assert 0.0 < adjusted_rand_index(a, c_split) < 1.0
        assert 0.0 < normalized_mutual_info(a, c_split) < 1.0

        # Edge cases
        assert adjusted_rand_index(np.array([1, 1, 1]), np.array([5, 5, 5])) == 1.0
        assert normalized_mutual_info(np.array([1, 1, 1]), np.array([5, 5, 5])) == 1.0
        assert adjusted_rand_index(np.array([]), np.array([])) == 1.0
        with pytest.raises(ValueError, match="length mismatch"):
            adjusted_rand_index(np.array([0, 1]), np.array([0]))
        with pytest.raises(ValueError, match="length mismatch"):
            normalized_mutual_info(np.array([0, 1]), np.array([0]))

    @staticmethod
    def _make_tracks() -> pd.DataFrame:
        rows = []
        for tid, y_off in [(0, 10.0), (1, 80.0)]:
            for f in range(6):
                rows.append(
                    {
                        "track_id": tid,
                        "frame": f,
                        "label": tid + 1,
                        "z_um": 50.0,
                        "y_um": y_off,
                        "x_um": 10.0 + f * 5.0,
                        "t_s": f * 0.05,
                        "reliability": 0.6 + 0.05 * f + 0.1 * tid,
                    }
                )
        return pd.DataFrame(rows)

    def test_identical_and_relabeled_tracks_pass_tier1(self) -> None:
        ref = self._make_tracks()
        cand = ref.copy()
        cand["track_id"] = cand["track_id"].map({0: 42, 1: 7})

        m = compare_tracks(ref, cand, match_by="label")
        assert m.segment_exact_match_rate == 1.0
        assert m.segment_jaccard == 1.0
        assert m.ari == pytest.approx(1.0)
        assert m.nmi == pytest.approx(1.0)
        assert m.track_length_ks_stat == 0.0
        assert m.median_step_rel_delta == pytest.approx(0.0)
        assert m.median_net_disp_rel_delta == pytest.approx(0.0)
        assert m.reliability_spearman_rho == pytest.approx(1.0)
        assert evaluate_track_parity(m, ParityTier.TIER_1_EXACT).passed
        assert json.dumps(m.to_dict())

    def test_split_track_and_reliability_rank_failure(self) -> None:
        ref = self._make_tracks()
        cand = ref.copy()
        # Split track 0 into two fragments at frame >= 3 and invert reliability
        cand.loc[(cand["track_id"] == 0) & (cand["frame"] >= 3), "track_id"] = 2
        cand["reliability"] = 1.0 - cand["reliability"]

        m = compare_tracks(ref, cand, match_by="label")
        assert m.n_ref_tracks == 2
        assert m.n_cand_tracks == 3
        assert m.segment_jaccard < 1.0
        assert m.ari < 1.0
        assert m.reliability_spearman_rho is not None
        assert m.reliability_spearman_rho < -0.9
        assert not evaluate_track_parity(m, ParityTier.TIER_1_EXACT).passed
        assert not evaluate_track_parity(m, ParityTier.TIER_3_DISTINCT).passed

    def test_spatial_track_matching_and_empty_cases(self) -> None:
        ref = self._make_tracks()
        cand = ref.copy()
        cand["label"] = cand["label"] + 100  # different labels, slightly shifted positions
        cand["x_um"] = cand["x_um"] + 0.5

        m = compare_tracks(ref, cand, match_by="spatial")
        assert m.segment_jaccard == 1.0
        assert m.ari == pytest.approx(1.0)
        assert m.nmi == pytest.approx(1.0)

        empty = ref.iloc[:0].copy()
        assert compare_tracks(empty, empty).segment_jaccard == 1.0
        assert compare_tracks(ref, empty).segment_jaccard == 0.0
