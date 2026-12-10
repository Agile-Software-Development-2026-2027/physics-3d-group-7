"""
Unit tests for trajectory gap closing and DisjointSetUnion data structure.

RefactorNote:

"""

import numpy as np
import pandas as pd

from apkit4d.core.models import TrackingConfig
from apkit4d.tracking.gap_closing import (
    DisjointSetUnion,
    close_trajectory_gaps,
    close_trajectory_gaps_reference,
)


class TestCloseTrajectoryGaps:
    def test_close_trajectory_gaps_disabled(self) -> None:
        """
        Verify that max_gap=0 returns unchanged labels.
        """
        cfg = TrackingConfig(max_gap=0)
        df = pd.DataFrame(
            {
                "frame": [0, 1, 3, 4],
                "z_um": [0.0, 1.0, 3.0, 4.0],
                "y_um": [0.0, 0.0, 0.0, 0.0],
                "x_um": [0.0, 0.0, 0.0, 0.0],
            }
        )
        labels = np.array([0, 0, 1, 1], dtype=np.int32)
        res = close_trajectory_gaps(df, labels, cfg)
        np.testing.assert_array_equal(res, labels)

    def test_close_trajectory_gaps_bridges_missing_frame(self) -> None:
        """
        Verify bridging a single missing frame (frame 2 missing between 1 and 3).
        """
        cfg = TrackingConfig(max_gap=2, gap_dist_um=25.0)
        df = pd.DataFrame(
            {
                "frame": [0, 1, 3, 4],
                "z_um": [10.0, 11.0, 13.0, 14.0],
                "y_um": [0.0, 0.0, 0.0, 0.0],
                "x_um": [0.0, 0.0, 0.0, 0.0],
            }
        )
        labels = np.array([0, 0, 1, 1], dtype=np.int32)
        res = close_trajectory_gaps(df, labels, cfg)

        assert res[0] == res[2]
        assert len(np.unique(res)) == 1

    def test_close_trajectory_gaps_empty_df(self) -> None:
        """
        Verify gap closing handles empty DataFrames.
        """
        cfg = TrackingConfig()
        df = pd.DataFrame(columns=["frame", "z_um", "y_um", "x_um"])
        labels = np.empty(0, dtype=np.int32)
        res = close_trajectory_gaps(df, labels, cfg)
        assert len(res) == 0

    def test_close_trajectory_gaps_matches_reference_multi_gap_and_noncontiguous_labels(self) -> None:
        """Verify frame-bucketed gap closing and DSU LUT match reference bit-for-bit."""
        rng = np.random.default_rng(7)
        rows: list[dict[str, float | int]] = []
        seg_labels: list[int] = []
        # Create 40 broken tracks with 1-, 2-, and 3-frame gaps plus single-point segments
        seg_id = 10
        for track_idx in range(40):
            base = rng.uniform(0.0, 60.0, size=3)
            vel = rng.uniform(-2.0, 2.0, size=3)
            t = int(rng.integers(0, 5))
            for part in range(3):
                part_len = 1 if (track_idx % 7 == 0 and part == 1) else int(rng.integers(2, 5))
                for _ in range(part_len):
                    pos = base + vel * t + rng.normal(0.0, 0.3, size=3)
                    rows.append(
                        {
                            "frame": t,
                            "z_um": float(pos[0]),
                            "y_um": float(pos[1]),
                            "x_um": float(pos[2]),
                        }
                    )
                    seg_labels.append(seg_id)
                    t += 1
                # Introduce a gap of 1..3 missing frames (frame delta 2..4)
                t += int(rng.integers(1, 4))
                seg_id += 3  # Non-contiguous segment IDs to exercise searchsorted LUT

        df = pd.DataFrame(rows).sort_values("frame", kind="stable").reset_index(drop=True)
        # Reorder labels to stay aligned with sorted rows
        order = np.argsort([r["frame"] for r in rows], kind="stable")
        labels_arr = np.array(seg_labels, dtype=np.int32)[order]
        cfg = TrackingConfig(max_gap=3, gap_dist_um=15.0)

        ref = close_trajectory_gaps_reference(df, labels_arr, cfg)
        opt = close_trajectory_gaps(df, labels_arr, cfg)
        np.testing.assert_array_equal(opt, ref)

    def test_close_trajectory_gaps_no_candidates_returns_unchanged(self) -> None:
        """Verify gap closing returns original labels when no segments fall within gap radius."""
        cfg = TrackingConfig(max_gap=2, gap_dist_um=5.0)
        df = pd.DataFrame(
            {
                "frame": [0, 1, 3, 4],
                "z_um": [0.0, 1.0, 500.0, 501.0],
                "y_um": [0.0, 0.0, 500.0, 500.0],
                "x_um": [0.0, 0.0, 500.0, 500.0],
            }
        )
        labels = np.array([0, 0, 1, 1], dtype=np.int32)
        np.testing.assert_array_equal(close_trajectory_gaps(df, labels, cfg), labels)


class TestDisjointSetUnion:
    """
    Unit tests for the DisjointSetUnion class.
    """

    def test_dsu_basic_operations(self) -> None:
        """
        Verify initialization, find, and union.
        """
        dsu: DisjointSetUnion[int] = DisjointSetUnion([1, 2, 3, 4, 5])
        assert dsu.find(1) == 1
        assert dsu.find(2) == 2

        dsu.union(1, 2)
        assert dsu.find(1) == dsu.find(2)

        dsu.union(2, 3)
        assert dsu.find(3) == dsu.find(1)
        assert dsu.find(4) == 4

    def test_dsu_dynamic_addition(self) -> None:
        """
        Verify adding elements on the fly and finding unadded elements.
        """
        dsu: DisjointSetUnion[str] = DisjointSetUnion()
        # Find on unadded element should automatically add and return it
        assert dsu.find("gamma") == "gamma"

        dsu.add("alpha")
        dsu.add("beta")
        assert dsu.find("alpha") == "alpha"

        dsu.union("alpha", "beta")
        assert dsu.find("beta") == dsu.find("alpha")
