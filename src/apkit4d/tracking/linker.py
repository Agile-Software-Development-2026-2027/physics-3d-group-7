"""Master ParticleLinker engine coordinating multi-frame trajectory tracking.

This module provides the main entry point for tracking detected particles across time.
It dispatches to either the global LAP linker (with velocity prediction, Monte Carlo
stability scoring, and gap closing) or the local greedy linkers (Brownian / Conal),
and shares track length filtering, chronological ID renumbering, metrics, and diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.analysis.metrics import (
    STATS_COLUMNS,
    compute_track_statistics,
    compute_track_statistics_reference,
)
from apkit4d.core.models import (
    ExecutionBackend,
    LinkerType,
    TrackingConfig,
    resolve_cpu_backend,
)
from apkit4d.tracking.frame_to_frame import (
    link_consecutive_frames,
    link_consecutive_frames_reference,
)
from apkit4d.tracking.gap_closing import close_trajectory_gaps, close_trajectory_gaps_reference
from apkit4d.tracking.greedy import link_consecutive_frames_greedy
from apkit4d.tracking.lap import LAPSolver, solve_sparse_lap, solve_sparse_lap_reference

TrackingBackend = Literal["cpu_opt", "cpu_ref"]

if TYPE_CHECKING:
    import matplotlib.figure

REQUIRED_COLUMNS: list[str] = ["frame", "z_um", "y_um", "x_um"]


@dataclass(frozen=True)
class TrackingResult:
    """Result returned by ``ParticleLinker.link()``, check the ``ParticleLinker`` class for more details."""

    tracks: pd.DataFrame
    metadata: dict[str, Any]
    stats: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=STATS_COLUMNS))
    diagnostics_figure: matplotlib.figure.Figure | None = None


def _build_empty_result(detections: pd.DataFrame, linker_type: LinkerType) -> TrackingResult:
    """Build a canonical empty ``TrackingResult`` for zero-detection input."""
    extra_cols = (
        ["track_id", "reliability", "margin_sigma", "candidate_count"]
        if linker_type == LinkerType.LAP
        else ["track_id"]
    )
    empty_tracks = pd.DataFrame(columns=list(detections.columns) + extra_cols)
    empty_stats = pd.DataFrame(columns=STATS_COLUMNS)
    if linker_type == LinkerType.LAP:
        metadata: dict[str, Any] = {
            "linker_type": linker_type.value,
            "num_detections": 0,
            "num_segments_f2f": 0,
            "num_tracks_after_gap_closing": 0,
            "num_tracks_retained": 0,
            "gaps_closed": 0,
        }
    else:
        metadata = {
            "linker_type": linker_type.value,
            "num_detections": 0,
            "num_tracks_raw": 0,
            "num_tracks_retained": 0,
        }
    return TrackingResult(
        tracks=empty_tracks,
        metadata=metadata,
        stats=empty_stats,
        diagnostics_figure=None,
    )


def _finalize_tracks(
    detections: pd.DataFrame,
    labels: NDArray[np.int32],
    min_len: int,
) -> tuple[pd.DataFrame, int]:
    """Filter tracks by ``min_len``, renumber chronologically as ``track_id``, and sort.

    Shared post-processing step used by both LAP and greedy linkers.
    """
    tracks = detections.assign(track_id=labels)
    track_sizes = tracks.groupby("track_id")["frame"].size()
    retained_ids = track_sizes[track_sizes >= min_len].index
    tracks = tracks[tracks["track_id"].isin(retained_ids)].copy()

    if tracks.empty:
        return tracks, 0

    order = tracks.groupby("track_id")["frame"].min().sort_values(kind="stable").index
    id_mapping = {old_id: new_id for new_id, old_id in enumerate(order)}
    tracks["track_id"] = tracks["track_id"].map(id_mapping).astype(np.int32)
    tracks = tracks.sort_values(["track_id", "frame"]).reset_index(drop=True)
    return tracks, int(tracks["track_id"].nunique())


class ParticleLinker:
    """
    Coordinator for particle tracking and trajectory linking.
    """

    def __init__(
        self,
        config: TrackingConfig | None = None,
        lap_solver: LAPSolver | None = None,
        backend: TrackingBackend | ExecutionBackend | str = "cpu_opt",
    ) -> None:
        """Initialize the linker with configuration, LAP solver, and execution backend.

        Args:
            config: Tracking configuration parameters. If None, default config is used.
            lap_solver: Bipartite matching solver callable (used when ``linker_type == LinkerType.LAP``).
                Defaults to ``solve_sparse_lap`` for ``cpu_opt`` or ``solve_sparse_lap_reference``
                for ``cpu_ref``.
            backend: Execution backend (``"cpu_opt"`` / ``ExecutionBackend.CPU_FAST`` default,
                or ``"cpu_ref"`` / ``ExecutionBackend.CPU_LEGACY`` reference implementation).
        """
        resolved_backend = resolve_cpu_backend(backend)
        self.config = config or TrackingConfig()
        self.backend: TrackingBackend = resolved_backend
        if lap_solver is not None:
            self.lap_solver: LAPSolver = lap_solver
        else:
            self.lap_solver = (
                solve_sparse_lap_reference if resolved_backend == "cpu_ref" else solve_sparse_lap
            )

    def link(
        self,
        detections: pd.DataFrame,
        seed: int = 0,
        compute_stats: bool = True,
        compute_diagnostics: bool = False,
        dataset_name: str = "",
        dt_s: float | None = None,
        xy_side_um: float | None = None,
    ) -> TrackingResult:
        """Link particle detections across frames into continuous trajectories.

        Args:
            detections: Input DataFrame with at least ['frame', 'z_um', 'y_um', 'x_um'].
            seed: Random seed for Monte Carlo stability perturbations (LAP only).
            compute_stats: Whether to compute per-track summary metrics (default True).
            compute_diagnostics: Whether to generate the 6-panel diagnostics figure (default False).
            dataset_name: Dataset name displayed on the diagnostics figure title.
            dt_s: Time step in seconds between successive frames for speed scaling.
            xy_side_um: Largest XY extent (µm) of the analyzed volume/ROI for greedy auto-radius.

        Returns:
            TrackingResult with tracked DataFrame, summary metadata, trajectory statistics,
            and optional figure.
        """
        if detections.empty:
            return _build_empty_result(detections, self.config.linker_type)

        for col in REQUIRED_COLUMNS:
            if col not in detections.columns:
                raise ValueError(f"Detections DataFrame missing required column '{col}'")

        effective_config = self.config.resolve_for_context(dt_s=dt_s, xy_side_um=xy_side_um)
        det = detections.sort_values(["frame"], kind="stable").reset_index(drop=True)
        total_detections = len(det)

        if effective_config.linker_type == LinkerType.LAP:
            tracks, metadata = self._run_lap(det, effective_config, seed, total_detections)
        else:
            tracks, metadata = self._run_greedy(det, effective_config, total_detections)

        stats_fn = (
            compute_track_statistics_reference if self.backend == "cpu_ref" else compute_track_statistics
        )
        stats = stats_fn(tracks) if compute_stats else pd.DataFrame(columns=STATS_COLUMNS)
        diagnostics_fig = None
        if compute_diagnostics and not tracks.empty:
            from apkit4d.analysis.diagnostics import render_diagnostics_figure

            diagnostics_fig = render_diagnostics_figure(
                tracks=tracks,
                stats=stats,
                info=metadata,
                config=effective_config,
                name=dataset_name,
                dt_s=dt_s,
            )

        return TrackingResult(
            tracks=tracks,
            metadata=metadata,
            stats=stats,
            diagnostics_figure=diagnostics_fig,
        )

    def _run_lap(
        self,
        det: pd.DataFrame,
        config: TrackingConfig,
        seed: int,
        total_detections: int,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        f2f_fn = link_consecutive_frames_reference if self.backend == "cpu_ref" else link_consecutive_frames
        f2f_res = f2f_fn(
            detections=det,
            config=config,
            seed=seed,
            lap_solver=self.lap_solver,
        )
        det = det.assign(
            reliability=f2f_res.reliability,
            margin_sigma=f2f_res.margin_sigma,
            candidate_count=f2f_res.candidate_count,
        )
        num_segments_f2f = int(len(np.unique(f2f_res.labels)))

        gap_close_fn = close_trajectory_gaps_reference if self.backend == "cpu_ref" else close_trajectory_gaps
        consolidated_labels = gap_close_fn(
            detections=det,
            segment_labels=f2f_res.labels,
            config=config,
            lap_solver=self.lap_solver,
        )
        num_tracks_gap_closed = int(len(np.unique(consolidated_labels)))
        tracks, num_retained = _finalize_tracks(det, consolidated_labels, config.min_len)

        metadata: dict[str, Any] = {
            "linker_type": config.linker_type.value,
            "num_detections": total_detections,
            "num_segments_f2f": num_segments_f2f,
            "num_tracks_after_gap_closing": num_tracks_gap_closed,
            "num_tracks_retained": num_retained,
            "gaps_closed": num_segments_f2f - num_tracks_gap_closed,
            "max_dist_um": config.max_dist_um,
            "gap_dist_um": config.gap_dist_um,
        }
        return tracks, metadata

    def _run_greedy(
        self,
        det: pd.DataFrame,
        config: TrackingConfig,
        total_detections: int,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        raw_labels = link_consecutive_frames_greedy(detections=det, config=config)
        num_tracks_raw = int(len(np.unique(raw_labels)))
        tracks, num_retained = _finalize_tracks(det, raw_labels, config.min_len)

        metadata: dict[str, Any] = {
            "linker_type": config.linker_type.value,
            "num_detections": total_detections,
            "num_tracks_raw": num_tracks_raw,
            "num_tracks_retained": num_retained,
            "max_dist_um": config.max_dist_um,
        }
        return tracks, metadata
