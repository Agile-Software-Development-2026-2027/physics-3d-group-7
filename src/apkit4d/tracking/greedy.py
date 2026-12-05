"""Frame-to-frame greedy (non-LAP) particle tracking with Brownian and Conal motion models.

This module implements local nearest-neighbor trajectory linking without velocity prediction
or gap closing. Active tracks search around their last observed position within ``max_dist_um``
and are matched greedily in ascending distance order.
"""

import logging

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.core.models import LinkerType, TrackingConfig
from apkit4d.tracking.spatial import create_spatial_index

logger = logging.getLogger(__name__)

POSITION_COLUMNS: list[str] = ["z_um", "y_um", "x_um"]


def select_greedy_matches(
    rows: NDArray[np.int32],
    cols: NDArray[np.int32],
    costs: NDArray[np.float64],
) -> NDArray[np.int32]:
    """Select one-to-one (track, detection) matches greedily in ascending cost order.

    Ties in cost are broken deterministically by track index (``rows``), then detection index (``cols``).

    Args:
        rows: (E,) active track indices for candidate pairs.
        cols: (E,) current detection indices for candidate pairs.
        costs: (E,) non-negative matching distances or costs.

    Returns:
        (K, 2) array of accepted ``(track_idx, det_idx)`` pairs.
    """
    if len(rows) == 0:
        return np.empty((0, 2), dtype=np.int32)

    order = np.lexsort((cols, rows, costs))
    taken_tracks: set[int] = set()
    taken_dets: set[int] = set()
    accepted: list[tuple[int, int]] = []

    for idx in order:
        track_idx = int(rows[idx])
        det_idx = int(cols[idx])
        if track_idx in taken_tracks or det_idx in taken_dets:
            continue
        taken_tracks.add(track_idx)
        taken_dets.add(det_idx)
        accepted.append((track_idx, det_idx))

    return np.array(accepted, dtype=np.int32) if accepted else np.empty((0, 2), dtype=np.int32)


def is_within_cone(
    steps: NDArray[np.float64],
    last_step: NDArray[np.float64],
    max_angle_deg: float,
) -> NDArray[np.bool_]:
    """Check whether each candidate step lies within ``max_angle_deg`` of the track's last step.

    Where the previous direction is undefined (1-point track with NaN step, or zero-length step),
    no directional restriction is applied and the candidate is accepted.

    Args:
        steps: (E, 3) candidate displacement vectors (candidate - last_pos).
        last_step: (E, 3) previous step vectors for each candidate's source track (NaN if none).
        max_angle_deg: Half-angle of the acceptance cone in degrees.

    Returns:
        (E,) boolean mask of admissible candidates.
    """
    if len(steps) == 0:
        return np.empty(0, dtype=bool)

    step_norms = np.linalg.norm(steps, axis=1)
    prev_norms = np.linalg.norm(last_step, axis=1)
    defined = np.isfinite(prev_norms) & (prev_norms > 1e-9) & (step_norms > 1e-9)
    cosines = (steps * np.nan_to_num(last_step)).sum(axis=1) / np.maximum(step_norms * prev_norms, 1e-18)
    cos_threshold = np.cos(np.radians(max_angle_deg))
    return np.asarray(~defined | (np.clip(cosines, -1.0, 1.0) >= cos_threshold), dtype=bool)


def link_consecutive_frames_greedy(
    detections: pd.DataFrame,
    config: TrackingConfig,
) -> NDArray[np.int32]:
    """Perform frame-to-frame greedy linking (Brownian or Conal) across detections.

    Each active track searches within ``config.max_dist_um`` around its last observed position
    in the immediately preceding frame (``prev_frame == frame - 1``). Any missing frame breaks
    active tracks (no gap closing).

    Args:
        detections: Standardized detections DataFrame sorted by ``frame``.
        config: Resolved tracking configuration with ``linker_type`` in (``BROWNIAN``, ``CONAL``).

    Returns:
        (N,) int32 array of assigned raw track labels, one per row of ``detections``.
    """
    det = detections.reset_index(drop=True)
    num_detections = len(det)
    labels = np.full(num_detections, -1, dtype=np.int32)
    if num_detections == 0:
        return labels

    coords = det[POSITION_COLUMNS].to_numpy(dtype=np.float64)
    coords_f32 = coords.astype(np.float32)

    frame_arr = det["frame"].to_numpy(dtype=np.int64)
    frames, split_points = np.unique(frame_arr, return_index=True)
    all_indices = np.arange(num_detections, dtype=np.int64)
    grouped = np.split(all_indices, split_points[1:])
    frame_indices: dict[int, NDArray[np.int64]] = dict(zip((int(f) for f in frames), grouped, strict=True))

    inner_radius = config.inner_fraction * config.max_dist_um
    use_conal = config.linker_type == LinkerType.CONAL

    active_idx = np.empty(0, dtype=np.int64)
    active_last_step = np.empty((0, 3), dtype=np.float64)
    num_tracks = 0
    prev_frame: int | None = None

    for frame_val in frames:
        frame = int(frame_val)
        cur_idx = frame_indices[frame]
        cur_coords = coords[cur_idx]
        matched_pairs = np.empty((0, 2), dtype=np.int32)

        if len(active_idx) > 0 and prev_frame == frame - 1:
            last_coords = coords[active_idx]
            spatial_index = create_spatial_index(coords_f32[cur_idx])
            candidates = spatial_index.query_radius(coords_f32[active_idx], config.max_dist_um)

            counts = [len(c) for c in candidates]
            total_edges = sum(counts)
            if total_edges > 0:
                rows = np.repeat(np.arange(len(active_idx), dtype=np.int32), counts)
                cols = np.concatenate([np.asarray(c, dtype=np.int32) for c in candidates if c])
                steps = cur_coords[cols] - last_coords[rows]
                distances = np.linalg.norm(steps, axis=1)

                # Guard against float32 KDTree rounding exceeding max_dist_um in float64
                within_radius = distances <= config.max_dist_um
                if use_conal:
                    admissible = within_radius & (
                        (distances <= inner_radius)
                        | is_within_cone(steps, active_last_step[rows], config.max_angle_deg)
                    )
                else:
                    admissible = within_radius

                rows = rows[admissible]
                cols = cols[admissible]
                distances = distances[admissible]
                matched_pairs = select_greedy_matches(rows, cols, distances)

        next_last_step = np.full((len(cur_coords), 3), np.nan, dtype=np.float64)
        if len(matched_pairs) > 0:
            a = matched_pairs[:, 0]
            b = matched_pairs[:, 1]
            labels[cur_idx[b]] = labels[active_idx[a]]
            next_last_step[b] = cur_coords[b] - coords[active_idx[a]]

        unmatched = labels[cur_idx] < 0
        num_new = int(unmatched.sum())
        if num_new > 0:
            labels[cur_idx[unmatched]] = num_tracks + np.arange(num_new, dtype=np.int32)
            num_tracks += num_new

        active_idx = cur_idx
        active_last_step = next_last_step
        prev_frame = frame

    logger.debug(
        "Greedy %s linking finished: %d detections -> %d raw tracks (max_dist=%.2f um)",
        config.linker_type.value,
        num_detections,
        num_tracks,
        config.max_dist_um,
    )
    return labels
