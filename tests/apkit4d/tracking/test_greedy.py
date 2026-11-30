"""Unit tests for greedy (Brownian and Conal) trajectory linking."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from apkit4d.core.models import LinkerType, TrackingConfig
from apkit4d.tracking.greedy import (
    is_within_cone,
    link_consecutive_frames_greedy,
    select_greedy_matches,
)
from apkit4d.tracking.linker import ParticleLinker


class TestGreedyPrimitives:
    def test_select_greedy_matches_empty(self) -> None:
        pairs = select_greedy_matches(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
        assert pairs.shape == (0, 2)

    def test_select_greedy_matches_prefers_lowest_cost_and_enforces_one_to_one(self) -> None:
        rows = np.array([0, 0, 1, 1], dtype=np.int32)
        cols = np.array([0, 1, 0, 1], dtype=np.int32)
        costs = np.array([2.0, 5.0, 1.0, 3.0], dtype=np.float64)

        pairs = select_greedy_matches(rows, cols, costs)
        # (1, 0) wins first with cost 1.0, blocking (0, 0) and (1, 1); then (0, 1) is accepted
        expected = np.array([[1, 0], [0, 1]], dtype=np.int32)
        np.testing.assert_array_equal(pairs, expected)

    def test_select_greedy_matches_breaks_ties_by_row_then_col(self) -> None:
        rows = np.array([1, 0, 0], dtype=np.int32)
        cols = np.array([0, 1, 0], dtype=np.int32)
        costs = np.array([1.0, 1.0, 1.0], dtype=np.float64)

        pairs = select_greedy_matches(rows, cols, costs)
        expected = np.array([[0, 0]], dtype=np.int32)
        np.testing.assert_array_equal(pairs, expected)

    def test_is_within_cone_angles_and_undefined_directions(self) -> None:
        steps = np.array(
            [
                [0.0, 0.0, 1.0],  # 0 deg -> inside 60 deg cone
                [0.0, 1.0, 1.0],  # 45 deg -> inside 60 deg cone
                [0.0, 1.0, 0.0],  # 90 deg -> outside 60 deg cone
                [0.0, 0.0, -1.0],  # 180 deg -> outside 60 deg cone
                [0.0, 0.0, -1.0],  # undefined last step (NaN) -> accepted
                [0.0, 0.0, 0.0],  # zero candidate step -> accepted
            ],
            dtype=np.float64,
        )
        last_step = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [np.nan, np.nan, np.nan],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        mask = is_within_cone(steps, last_step, max_angle_deg=60.0)
        np.testing.assert_array_equal(mask, np.array([True, True, False, False, True, True]))

    def test_is_within_cone_empty(self) -> None:
        mask = is_within_cone(
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            max_angle_deg=60.0,
        )
        assert len(mask) == 0


class TestGreedyLinker:
    def test_brownian_links_straight_tracks_and_breaks_on_missing_frame(self) -> None:
        # Track runs frames 0, 1, 2, then skips frame 3, resumes at 4, 5
        df = pd.DataFrame(
            [
                {"frame": 0, "z_um": 0.0, "y_um": 0.0, "x_um": 0.0},
                {"frame": 1, "z_um": 0.0, "y_um": 0.0, "x_um": 2.0},
                {"frame": 2, "z_um": 0.0, "y_um": 0.0, "x_um": 4.0},
                {"frame": 4, "z_um": 0.0, "y_um": 0.0, "x_um": 6.0},
                {"frame": 5, "z_um": 0.0, "y_um": 0.0, "x_um": 8.0},
            ]
        )
        cfg = TrackingConfig(linker_type=LinkerType.BROWNIAN, max_dist_um=10.0, min_len=2)
        res = ParticleLinker(cfg).link(df)

        assert res.metadata["linker_type"] == "brownian"
        assert res.metadata["num_tracks_raw"] == 2
        assert res.metadata["num_tracks_retained"] == 2
        assert list(res.tracks.groupby("track_id").size()) == [3, 2]
        assert "reliability" not in res.tracks.columns

    def test_conal_rejects_sharp_turn_outside_inner_sphere_but_brownian_accepts(self) -> None:
        # Moves +5 in x (frame 0->1), then turns 90 degrees (+5 in y, frame 1->2)
        df = pd.DataFrame(
            [
                {"frame": 0, "z_um": 0.0, "y_um": 0.0, "x_um": 0.0},
                {"frame": 1, "z_um": 0.0, "y_um": 0.0, "x_um": 5.0},
                {"frame": 2, "z_um": 0.0, "y_um": 5.0, "x_um": 5.0},
            ]
        )

        brownian_cfg = TrackingConfig(linker_type=LinkerType.BROWNIAN, max_dist_um=10.0, min_len=2)
        brownian_res = ParticleLinker(brownian_cfg).link(df)
        assert brownian_res.metadata["num_tracks_retained"] == 1
        assert len(brownian_res.tracks) == 3

        # Conal with max_angle=60 and inner_fraction=0.10 (inner radius = 1.0 < 5.0) rejects the 90 deg turn
        conal_cfg = TrackingConfig(
            linker_type=LinkerType.CONAL,
            max_dist_um=10.0,
            max_angle_deg=60.0,
            inner_fraction=0.10,
            min_len=2,
        )
        conal_res = ParticleLinker(conal_cfg).link(df)
        assert conal_res.metadata["num_tracks_retained"] == 1
        assert len(conal_res.tracks) == 2
        assert conal_res.tracks["frame"].tolist() == [0, 1]

    def test_conal_accepts_sharp_turn_inside_inner_sphere(self) -> None:
        # Moves +5 in x (frame 0->1), then makes a 180-deg reversal of 0.8 um (inside inner sphere 1.0 um)
        df = pd.DataFrame(
            [
                {"frame": 0, "z_um": 0.0, "y_um": 0.0, "x_um": 0.0},
                {"frame": 1, "z_um": 0.0, "y_um": 0.0, "x_um": 5.0},
                {"frame": 2, "z_um": 0.0, "y_um": 0.0, "x_um": 4.2},
            ]
        )
        conal_cfg = TrackingConfig(
            linker_type=LinkerType.CONAL,
            max_dist_um=10.0,
            max_angle_deg=30.0,
            inner_fraction=0.10,
            min_len=2,
        )
        conal_res = ParticleLinker(conal_cfg).link(df)
        assert conal_res.metadata["num_tracks_retained"] == 1
        assert len(conal_res.tracks) == 3

    def test_greedy_auto_radius_from_xy_side(self) -> None:
        # Step size is 12 um; manual default 20 um would link, but 0.05 * 200 um = 10 um rejects
        df = pd.DataFrame(
            [
                {"frame": 0, "z_um": 0.0, "y_um": 0.0, "x_um": 0.0},
                {"frame": 1, "z_um": 0.0, "y_um": 0.0, "x_um": 12.0},
            ]
        )
        cfg = TrackingConfig(
            linker_type=LinkerType.BROWNIAN,
            use_auto_radius=True,
            side_fraction=0.05,
            min_len=2,
        )
        res_small = ParticleLinker(cfg).link(df, xy_side_um=200.0)
        assert res_small.metadata["max_dist_um"] == pytest.approx(10.0)
        assert res_small.metadata["num_tracks_retained"] == 0

        res_large = ParticleLinker(cfg).link(df, xy_side_um=300.0)
        assert res_large.metadata["max_dist_um"] == pytest.approx(15.0)
        assert res_large.metadata["num_tracks_retained"] == 1

    def test_greedy_empty_detections(self) -> None:
        cfg = TrackingConfig(linker_type=LinkerType.CONAL, min_len=2)
        empty = pd.DataFrame(columns=["frame", "z_um", "y_um", "x_um"])
        res = ParticleLinker(cfg).link(empty)
        assert res.tracks.empty
        assert res.metadata["linker_type"] == "conal"
        assert res.metadata["num_tracks_raw"] == 0
        assert res.metadata["num_tracks_retained"] == 0

        raw = link_consecutive_frames_greedy(empty, cfg)
        assert len(raw) == 0

    @pytest.mark.parametrize("linker_type", [LinkerType.BROWNIAN, LinkerType.CONAL])
    def test_greedy_diagnostics_figure_disables_panel_f(self, linker_type: LinkerType) -> None:
        df = pd.DataFrame(
            [{"frame": f, "z_um": 0.0, "y_um": 0.0, "x_um": 2.0 * f, "t_s": 0.1 * f} for f in range(4)]
        )
        cfg = TrackingConfig(linker_type=linker_type, max_dist_um=10.0, min_len=2)
        res = ParticleLinker(cfg).link(df, compute_diagnostics=True, dataset_name="GreedyExp", dt_s=0.1)

        assert res.diagnostics_figure is not None
        assert len(res.diagnostics_figure.axes) == 6
        ax_f = res.diagnostics_figure.axes[5]
        assert not ax_f.axison
        assert "LAP linker only" in ax_f.get_title()
        plt.close(res.diagnostics_figure)
