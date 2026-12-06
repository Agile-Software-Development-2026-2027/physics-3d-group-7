"""Quantitative trajectory metrics calculation for particle tracking.

This module computes per-track metrics like displacement, path length,
median velocity/step size, turn angle, connection reliability and number of gaps.
"""

from typing import Final

import numpy as np
import pandas as pd

COORDINATE_COLUMNS: Final[list[str]] = ["z_um", "y_um", "x_um"]

STATS_COLUMNS: Final[list[str]] = [
    "track_id",
    "n_points",
    "span_frames",
    "mean_reliability",
    "min_reliability",
    "frac_uncertain_steps",
    "min_margin_sigma",
    "frac_contested_steps",
    "n_gaps",
    "duration_s",
    "net_displacement_um",
    "path_length_um",
    "median_step_um",
    "median_turn_deg",
    "frac_turn_gt_120",
]


def compute_track_statistics_reference(tracks: pd.DataFrame) -> pd.DataFrame:
    """Reference Pandas-groupby implementation of per-trajectory summary statistics.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    if tracks.empty or "track_id" not in tracks.columns:
        return pd.DataFrame(columns=STATS_COLUMNS)

    rows: list[dict[str, object]] = []

    for track_id, group in tracks.groupby("track_id"):
        xyz = group[COORDINATE_COLUMNS].to_numpy()
        frames = group["frame"].to_numpy()

        diffs = np.diff(xyz, axis=0)
        frame_diffs = np.diff(frames)
        steps = np.linalg.norm(diffs, axis=1)

        dt_s = group["t_s"].to_numpy() if "t_s" in group else None
        duration_s = (
            float(dt_s[-1] - dt_s[0])
            if dt_s is not None and len(dt_s) > 0 and np.isfinite(dt_s).all()
            else np.nan
        )

        angles = np.array([], dtype=np.float64)
        if len(diffs) >= 2:
            step_norms = np.linalg.norm(diffs, axis=1, keepdims=True)
            unit_vectors = diffs / np.maximum(step_norms, 1e-9)
            cosines = np.clip((unit_vectors[:-1] * unit_vectors[1:]).sum(axis=1), -1.0, 1.0)
            angles = np.degrees(np.arccos(cosines))

        reliability = (
            group["reliability"].to_numpy()
            if "reliability" in group
            else np.array([np.nan], dtype=np.float64)
        )
        finite_reliability = reliability[np.isfinite(reliability)]

        margin = (
            group["margin_sigma"].to_numpy()
            if "margin_sigma" in group
            else np.array([np.nan], dtype=np.float64)
        )
        finite_margin = margin[np.isfinite(margin)]

        candidate_counts = (
            group["candidate_count"].to_numpy()
            if "candidate_count" in group
            else np.array([0], dtype=np.int64)
        )

        net_disp = float(np.linalg.norm(xyz[-1] - xyz[0])) if len(xyz) > 0 else 0.0

        rows.append(
            {
                "track_id": track_id,
                "n_points": len(group),
                "span_frames": int(frames[-1] - frames[0] + 1) if len(frames) > 0 else 0,
                "mean_reliability": (
                    float(np.mean(finite_reliability)) if len(finite_reliability) else np.nan
                ),
                "min_reliability": (float(np.min(finite_reliability)) if len(finite_reliability) else np.nan),
                "frac_uncertain_steps": (
                    float((finite_reliability < 0.5).mean()) if len(finite_reliability) else np.nan
                ),
                "min_margin_sigma": (float(np.min(finite_margin)) if len(finite_margin) else np.inf),
                "frac_contested_steps": (
                    float((candidate_counts > 1).mean()) if len(candidate_counts) else np.nan
                ),
                "n_gaps": int((frame_diffs > 1).sum()),
                "duration_s": duration_s,
                "net_displacement_um": net_disp,
                "path_length_um": float(steps.sum()),
                "median_step_um": float(np.median(steps)) if len(steps) else np.nan,
                "median_turn_deg": float(np.median(angles)) if len(angles) else np.nan,
                "frac_turn_gt_120": float((angles > 120.0).mean()) if len(angles) else np.nan,
            }
        )

    return pd.DataFrame(rows)


def compute_track_statistics(tracks: pd.DataFrame) -> pd.DataFrame:
    """Compute per-trajectory summary statistics using vectorized NumPy reductions.

    Produces mathematically identical results to ``compute_track_statistics_reference``
    while avoiding per-track Pandas ``groupby`` DataFrame construction overhead.

    Args:
        tracks: DataFrame of tracked particle positions. Must contain 'track_id', 'frame',
            and coordinate columns ['z_um', 'y_um', 'x_um']. May optionally include
            't_s', 'reliability', 'margin_sigma', and 'candidate_count'.

    Returns:
        DataFrame with one row per trajectory containing summary metrics.
    """
    if tracks.empty or "track_id" not in tracks.columns:
        return pd.DataFrame(columns=STATS_COLUMNS)

    track_ids = tracks["track_id"].to_numpy()
    n_rows = len(track_ids)

    # Match pandas.groupby("track_id", sort=True) ordering without copying when already sorted
    order = None
    if n_rows > 1 and np.any(track_ids[1:] < track_ids[:-1]):
        order = np.argsort(track_ids, kind="stable")
        track_ids = track_ids[order]

    xyz = tracks[COORDINATE_COLUMNS].to_numpy(dtype=np.float64)
    frames = tracks["frame"].to_numpy(dtype=np.int64)
    if order is not None:
        xyz = xyz[order]
        frames = frames[order]

    change_idx = np.flatnonzero(track_ids[1:] != track_ids[:-1]) + 1
    n_tracks = len(change_idx) + 1
    starts = np.empty(n_tracks, dtype=np.intp)
    starts[0] = 0
    starts[1:] = change_idx
    ends = np.empty(n_tracks, dtype=np.intp)
    ends[:-1] = change_idx
    ends[-1] = n_rows

    raw_unique_ids = track_ids[starts]
    unique_track_ids = (
        raw_unique_ids.astype(np.int64, copy=False)
        if np.issubdtype(raw_unique_ids.dtype, np.integer)
        else raw_unique_ids
    )
    n_points = (ends - starts).astype(np.int64)
    last_idx = ends - 1
    span_frames = (frames[last_idx] - frames[starts] + 1).astype(np.int64)
    net_displacement_um = np.linalg.norm(xyz[last_idx] - xyz[starts], axis=1)

    # Duration from optional t_s column
    if "t_s" in tracks.columns:
        t_s = tracks["t_s"].to_numpy(dtype=np.float64)
        if order is not None:
            t_s = t_s[order]
        non_finite_counts = np.add.reduceat((~np.isfinite(t_s)).astype(np.int64), starts)
        duration_s = np.where(non_finite_counts == 0, t_s[last_idx] - t_s[starts], np.nan)
    else:
        duration_s = np.full(n_tracks, np.nan, dtype=np.float64)

    # Consecutive steps and gaps across all rows, masking inter-track boundaries
    all_diffs = np.diff(xyz, axis=0)
    all_frame_diffs = np.diff(frames)
    all_steps = np.linalg.norm(all_diffs, axis=1)

    same_track_step = np.ones(len(all_steps), dtype=bool)
    if len(change_idx) > 0:
        same_track_step[change_idx - 1] = False

    padded_steps = np.zeros(n_rows, dtype=np.float64)
    if len(all_steps) > 0:
        padded_steps[:-1] = np.where(same_track_step, all_steps, 0.0)
    path_length_um = np.add.reduceat(padded_steps, starts)

    padded_gaps = np.zeros(n_rows, dtype=np.int64)
    if len(all_frame_diffs) > 0:
        padded_gaps[:-1] = ((all_frame_diffs > 1) & same_track_step).astype(np.int64)
    n_gaps = np.add.reduceat(padded_gaps, starts)

    # Turn angles across all consecutive step pairs
    all_angles = np.empty(0, dtype=np.float64)
    if len(all_diffs) >= 2:
        unit_vectors = all_diffs / np.maximum(all_steps[:, None], 1e-9)
        cosines = np.clip((unit_vectors[:-1] * unit_vectors[1:]).sum(axis=1), -1.0, 1.0)
        all_angles = np.degrees(np.arccos(cosines))

    median_step_um = np.full(n_tracks, np.nan, dtype=np.float64)
    median_turn_deg = np.full(n_tracks, np.nan, dtype=np.float64)
    frac_turn_gt_120 = np.full(n_tracks, np.nan, dtype=np.float64)

    for idx in range(n_tracks):
        s = int(starts[idx])
        e = int(ends[idx])
        length = e - s
        if length >= 2:
            median_step_um[idx] = float(np.median(all_steps[s : e - 1]))
            if length >= 3:
                track_angles = all_angles[s : e - 2]
                median_turn_deg[idx] = float(np.median(track_angles))
                frac_turn_gt_120[idx] = float((track_angles > 120.0).mean())

    # Optional reliability column
    if "reliability" in tracks.columns:
        rel = tracks["reliability"].to_numpy(dtype=np.float64)
        if order is not None:
            rel = rel[order]
        rel_finite = np.isfinite(rel)
        rel_count = np.add.reduceat(rel_finite.astype(np.int64), starts)
        has_rel = rel_count > 0
        safe_count = np.where(has_rel, rel_count, 1)
        rel_sum = np.add.reduceat(np.where(rel_finite, rel, 0.0), starts)
        rel_min = np.minimum.reduceat(np.where(rel_finite, rel, np.inf), starts)
        rel_uncertain = np.add.reduceat((rel_finite & (rel < 0.5)).astype(np.int64), starts)

        mean_reliability = np.where(has_rel, rel_sum / safe_count, np.nan)
        min_reliability = np.where(has_rel, rel_min, np.nan)
        frac_uncertain_steps = np.where(has_rel, rel_uncertain / safe_count, np.nan)
    else:
        mean_reliability = np.full(n_tracks, np.nan, dtype=np.float64)
        min_reliability = np.full(n_tracks, np.nan, dtype=np.float64)
        frac_uncertain_steps = np.full(n_tracks, np.nan, dtype=np.float64)

    # Optional margin_sigma column
    if "margin_sigma" in tracks.columns:
        margin = tracks["margin_sigma"].to_numpy(dtype=np.float64)
        if order is not None:
            margin = margin[order]
        margin_finite = np.isfinite(margin)
        min_margin_sigma = np.minimum.reduceat(np.where(margin_finite, margin, np.inf), starts)
    else:
        min_margin_sigma = np.full(n_tracks, np.inf, dtype=np.float64)

    # Optional candidate_count column
    if "candidate_count" in tracks.columns:
        cand = tracks["candidate_count"].to_numpy()
        if order is not None:
            cand = cand[order]
        contested = np.add.reduceat((cand > 1).astype(np.int64), starts)
        frac_contested_steps = contested / n_points.astype(np.float64)
    else:
        frac_contested_steps = np.zeros(n_tracks, dtype=np.float64)

    return pd.DataFrame(
        {
            "track_id": unique_track_ids,
            "n_points": n_points,
            "span_frames": span_frames,
            "mean_reliability": mean_reliability,
            "min_reliability": min_reliability,
            "frac_uncertain_steps": frac_uncertain_steps,
            "min_margin_sigma": min_margin_sigma,
            "frac_contested_steps": frac_contested_steps,
            "n_gaps": n_gaps,
            "duration_s": duration_s,
            "net_displacement_um": net_displacement_um,
            "path_length_um": path_length_um,
            "median_step_um": median_step_um,
            "median_turn_deg": median_turn_deg,
            "frac_turn_gt_120": frac_turn_gt_120,
        },
        columns=STATS_COLUMNS,
    )
