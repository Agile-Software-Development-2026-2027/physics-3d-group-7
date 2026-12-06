"""
Unit tests for frame-to-frame linking and Monte Carlo stability.
"""

import numpy as np
import pandas as pd

from apkit4d.core.models import TrackingConfig
from apkit4d.tracking.frame_to_frame import (
    POSITION_COLUMNS,
    compute_assignment_margins,
    compute_assignment_margins_reference,
    evaluate_mc_stability,
    evaluate_mc_stability_reference,
    link_consecutive_frames,
    link_consecutive_frames_reference,
)
from apkit4d.tracking.lap import solve_sparse_lap, solve_sparse_lap_reference


class TestLinkConsecutiveFrames:
    def test_link_consecutive_frames_empty(self) -> None:
        """
        Verify handling of empty detections DataFrame.
        """
        cfg = TrackingConfig()
        df = pd.DataFrame(columns=["frame", *POSITION_COLUMNS])
        res = link_consecutive_frames(df, cfg)
        assert len(res.labels) == 0
        assert len(res.reliability) == 0

    def test_link_consecutive_frames_single_frame(self) -> None:
        """
        Verify handling of a single frame dataset.
        """
        cfg = TrackingConfig()
        # POSITION_COLUMNS = ["z_um", "y_um", "x_um"]
        df = pd.DataFrame(
            {
                "frame": [0, 0],
                "z_um": [10.0, 20.0],
                "y_um": [10.0, 20.0],
                "x_um": [10.0, 20.0],
            }
        )
        res = link_consecutive_frames(df, cfg)
        assert len(res.labels) == 2
        assert res.labels[0] == 0
        assert res.labels[1] == 1

    def test_link_consecutive_frames_two_frames_tracking(self) -> None:
        """
        Verify two straight-line tracks across two frames.
        """
        cfg = TrackingConfig(max_dist_um=15.0, mc_resamples=10)
        df = pd.DataFrame(
            {
                "frame": [0, 0, 1, 1],
                "z_um": [10.0, 50.0, 12.0, 52.0],
                "y_um": [0.0, 0.0, 0.0, 0.0],
                "x_um": [0.0, 0.0, 0.0, 0.0],
            }
        )
        res = link_consecutive_frames(df, cfg)
        # Frame 0 particle 0 (z=10) should link to frame 1 detection (z=12)
        # Frame 0 particle 1 (z=50) should link to frame 1 detection (z=52)
        assert res.labels[0] == res.labels[2]
        assert res.labels[1] == res.labels[3]
        assert np.isfinite(res.reliability[2])
        assert np.isfinite(res.reliability[3])

    def test_evaluate_mc_stability_empty(self) -> None:
        """
        Verify evaluate_mc_stability handles zero resamples or empty pairs.
        """
        pred = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        cur = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        rows = np.array([0], dtype=np.int32)
        cols = np.array([0], dtype=np.int32)
        pairs = np.array([[0, 0]], dtype=np.int32)
        sigma = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        rng = np.random.default_rng(0)

        res = evaluate_mc_stability(
            predicted_positions=pred,
            current_positions=cur,
            candidate_rows=rows,
            candidate_cols=cols,
            matched_pairs=pairs,
            sigma=sigma,
            num_resamples=0,
            rng=rng,
        )
        assert res == {}

        empty_pairs = np.empty((0, 2), dtype=np.int32)
        res2 = evaluate_mc_stability(
            predicted_positions=pred,
            current_positions=cur,
            candidate_rows=rows,
            candidate_cols=cols,
            matched_pairs=empty_pairs,
            sigma=sigma,
            num_resamples=10,
            rng=rng,
        )
        assert res2 == {}

    def test_compute_assignment_margins_empty(self) -> None:
        """
        Verify compute_assignment_margins handles empty matches.
        """
        pred = np.empty((0, 3), dtype=np.float32)
        cur = np.empty((0, 3), dtype=np.float32)
        rows = np.empty(0, dtype=np.int32)
        cols = np.empty(0, dtype=np.int32)
        pairs = np.empty((0, 2), dtype=np.int32)
        sigma = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        margins, cand_counts = compute_assignment_margins(
            predicted_positions=pred,
            current_positions=cur,
            candidate_rows=rows,
            candidate_cols=cols,
            matched_pairs=pairs,
            sigma=sigma,
        )
        assert margins == {}
        assert cand_counts == {}

    def test_evaluate_mc_stability_parity_and_rng_advancement(self) -> None:
        """Verify pre-decomposed MC stability matches reference and advances RNG identically."""
        # Two trivial isolated tracks (0->0, 1->1) plus one ambiguous 2x2 pair ({2,3} -> {2,3})
        pred = np.array(
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [202.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        cur = np.array(
            [[0.5, 0.0, 0.0], [100.2, 0.0, 0.0], [200.4, 0.0, 0.0], [201.6, 0.0, 0.0]],
            dtype=np.float32,
        )
        rows = np.array([0, 1, 2, 2, 3, 3], dtype=np.int32)
        cols = np.array([0, 1, 2, 3, 2, 3], dtype=np.int32)
        costs = np.sum((pred[rows] - cur[cols]) ** 2, axis=1)
        matched = solve_sparse_lap(rows, cols, costs, len(pred), len(cur))
        sigma = np.array([1.5, 1.5, 1.5], dtype=np.float32)

        rng_ref = np.random.default_rng(123)
        rng_opt = np.random.default_rng(123)
        ref = evaluate_mc_stability_reference(
            pred, cur, rows, cols, matched, sigma, num_resamples=25, rng=rng_ref
        )
        opt = evaluate_mc_stability(pred, cur, rows, cols, matched, sigma, num_resamples=25, rng=rng_opt)
        assert opt == ref
        # Subsequent RNG draws must remain identical
        np.testing.assert_array_equal(rng_opt.normal(size=5), rng_ref.normal(size=5))

        # Pure-trivial case must also advance RNG identically
        rows_triv = np.array([0, 1], dtype=np.int32)
        cols_triv = np.array([0, 1], dtype=np.int32)
        matched_triv = np.array([[0, 0], [1, 1]], dtype=np.int32)
        rng_ref2 = np.random.default_rng(77)
        rng_opt2 = np.random.default_rng(77)
        ref2 = evaluate_mc_stability_reference(
            pred[:2], cur[:2], rows_triv, cols_triv, matched_triv, sigma, num_resamples=10, rng=rng_ref2
        )
        opt2 = evaluate_mc_stability(
            pred[:2], cur[:2], rows_triv, cols_triv, matched_triv, sigma, num_resamples=10, rng=rng_opt2
        )
        assert opt2 == ref2
        np.testing.assert_array_equal(rng_opt2.normal(size=5), rng_ref2.normal(size=5))

    def test_evaluate_mc_stability_custom_solver_fallback(self) -> None:
        """Verify custom lap_solver callables bypass the default decomposition fast-path."""
        calls: list[int] = []

        def custom_solver(r: np.ndarray, c: np.ndarray, w: np.ndarray, n_a: int, n_b: int) -> np.ndarray:
            calls.append(len(r))
            return solve_sparse_lap_reference(r, c, w, n_a, n_b)

        pred = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        cur = np.array([[0.1, 0.0, 0.0]], dtype=np.float32)
        rows = np.array([0], dtype=np.int32)
        cols = np.array([0], dtype=np.int32)
        matched = np.array([[0, 0]], dtype=np.int32)
        sigma = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        res = evaluate_mc_stability(
            pred,
            cur,
            rows,
            cols,
            matched,
            sigma,
            num_resamples=5,
            rng=np.random.default_rng(0),
            lap_solver=custom_solver,
        )
        assert res == {(0, 0): 1.0}
        assert len(calls) == 5

    def test_compute_assignment_margins_parity(self) -> None:
        """Verify vectorized margins and candidate counts match reference."""
        rng = np.random.default_rng(9)
        pred = rng.uniform(0.0, 20.0, size=(12, 3)).astype(np.float32)
        cur = pred[:10] + rng.normal(0.0, 1.0, size=(10, 3)).astype(np.float32)
        rows_list: list[int] = []
        cols_list: list[int] = []
        for i in range(len(pred)):
            for j in range(len(cur)):
                if float(np.linalg.norm(pred[i] - cur[j])) <= 8.0:
                    rows_list.append(i)
                    cols_list.append(j)
        rows = np.array(rows_list, dtype=np.int32)
        cols = np.array(cols_list, dtype=np.int32)
        costs = np.sum((pred[rows] - cur[cols]) ** 2, axis=1)
        matched = solve_sparse_lap(rows, cols, costs, len(pred), len(cur))
        sigma = np.array([1.2, 0.8, 0.8], dtype=np.float32)

        ref_m, ref_c = compute_assignment_margins_reference(pred, cur, rows, cols, matched, sigma)
        opt_m, opt_c = compute_assignment_margins(pred, cur, rows, cols, matched, sigma)

        assert opt_c == ref_c
        assert opt_m.keys() == ref_m.keys()
        for k in ref_m:
            np.testing.assert_allclose(opt_m[k], ref_m[k], rtol=1e-6, atol=1e-6)

    def test_link_consecutive_frames_exact_parity_with_reference(self) -> None:
        """Verify frame-to-frame linking matches reference bit-for-bit across crossings."""
        rng = np.random.default_rng(31)
        records = []
        for f in range(15):
            for p in range(8):
                records.append(
                    {
                        "frame": f,
                        "z_um": float(p * 3.0 + f * 0.8 + rng.normal(0.0, 0.3)),
                        "y_um": float((p % 3) * 4.0 + (f if p % 2 == 0 else -f) * 0.5),
                        "x_um": float(f * 1.2 + rng.normal(0.0, 0.3)),
                    }
                )
        df = pd.DataFrame(records)
        cfg = TrackingConfig(max_dist_um=10.0, mc_resamples=20)

        ref = link_consecutive_frames_reference(df, cfg, seed=7)
        opt = link_consecutive_frames(df, cfg, seed=7)

        np.testing.assert_array_equal(opt.labels, ref.labels)
        np.testing.assert_allclose(opt.reliability, ref.reliability, rtol=1e-6, atol=1e-6, equal_nan=True)
        np.testing.assert_allclose(opt.margin_sigma, ref.margin_sigma, rtol=1e-6, atol=1e-6, equal_nan=True)
        np.testing.assert_array_equal(opt.candidate_count, ref.candidate_count)


# I know my comments of the function are very creative and are not the same as teh title of the function
