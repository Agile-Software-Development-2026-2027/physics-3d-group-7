"""Multi-frame gap closing and trajectory segment stitching.

This module bridges temporary missing detections by extrapolating trajectory endpoints
using estimated tail velocities, finding compatible segment start points across gaps
up to max_gap frames, solving a global LAP assignment, and merging chains via a
Disjoint-Set Union (DSU) data structure.

RefactorNote:
    It is not that hard to make but of course everything needs to be in numpy so a bit harder
    than normal python... I split it with comments but if it is hard to understand ask GOD
    because a week after I wrote this code he will be the only one who knows anything about it.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.core.models import TrackingConfig
from apkit4d.tracking.lap import LAPSolver, solve_sparse_lap, solve_sparse_lap_reference
from apkit4d.tracking.spatial import create_spatial_index

logger = logging.getLogger(__name__)

POSITION_COLUMNS = ["z_um", "y_um", "x_um"]


@dataclass(frozen=True)
class _SegmentEndpoints:
    """Extracted start/end positions, frames, and tail velocities for trajectory segments."""

    unique_labels: NDArray[np.int32]
    start_positions: NDArray[np.float32]
    start_frames: NDArray[np.int32]
    end_positions: NDArray[np.float32]
    end_frames: NDArray[np.int32]
    tail_velocity: NDArray[np.float64]


def _extract_segment_endpoints(
    detections: pd.DataFrame,
    segment_labels: NDArray[np.int32],
) -> _SegmentEndpoints:
    """Compute per-segment start/end coordinates, frame bounds, and tail velocities."""
    df = detections.assign(_segment_id=segment_labels)
    grouped = df.groupby("_segment_id")

    first_points = grouped.first()
    last_points = grouped.last()
    unique_labels = last_points.index.to_numpy(dtype=np.int32)
    segment_lengths = grouped.size().to_numpy()

    end_positions = last_points[POSITION_COLUMNS].to_numpy(dtype=np.float32)
    end_frames = last_points["frame"].to_numpy(dtype=np.int32)
    start_positions = first_points[POSITION_COLUMNS].to_numpy(dtype=np.float32)
    start_frames = first_points["frame"].to_numpy(dtype=np.int32)

    # Estimate tail velocity from the last up to 3 points in each segment
    tail_grouped = df.groupby("_segment_id").tail(3).groupby("_segment_id")
    pos_tail_last = tail_grouped[POSITION_COLUMNS].last().to_numpy(dtype=np.float32)
    pos_tail_first = tail_grouped[POSITION_COLUMNS].first().to_numpy(dtype=np.float32)
    frame_tail_last = tail_grouped["frame"].last().to_numpy(dtype=np.float32)
    frame_tail_first = tail_grouped["frame"].first().to_numpy(dtype=np.float32)

    delta_pos = pos_tail_last - pos_tail_first
    delta_frame = np.maximum(1.0, frame_tail_last - frame_tail_first)
    tail_velocity = delta_pos / delta_frame[:, None]

    # For single-point segments, velocity is unknown (set to 0)
    tail_velocity = np.where((segment_lengths >= 2)[:, None], tail_velocity, 0.0)

    return _SegmentEndpoints(
        unique_labels=unique_labels,
        start_positions=start_positions,
        start_frames=start_frames,
        end_positions=end_positions,
        end_frames=end_frames,
        tail_velocity=tail_velocity,
    )


def _group_indices_by_frame(frames: NDArray[np.int32]) -> dict[int, NDArray[np.intp]]:
    """Group segment indices by frame number using a single stable sort."""
    n_items = len(frames)
    if n_items == 0:
        return {}
    order = np.argsort(frames, kind="stable")
    sorted_frames = frames[order]
    change_idx = np.flatnonzero(sorted_frames[1:] != sorted_frames[:-1]) + 1
    starts = np.empty(len(change_idx) + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = change_idx
    ends = np.empty_like(starts)
    ends[:-1] = change_idx
    ends[-1] = n_items
    return {int(sorted_frames[int(s)]): order[int(s) : int(e)] for s, e in zip(starts, ends, strict=True)}


def _consolidate_labels_with_dsu(
    unique_labels: NDArray[np.int32],
    segment_labels: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
) -> NDArray[np.int32]:
    """Merge matched segment chains via DSU and remap all detection labels in one vectorized pass."""
    dsu: DisjointSetUnion[int] = DisjointSetUnion([int(lab) for lab in unique_labels])
    for end_idx, start_idx in matched_pairs:
        dsu.union(int(unique_labels[int(end_idx)]), int(unique_labels[int(start_idx)]))

    roots = np.fromiter(
        (dsu.find(int(lab)) for lab in unique_labels),
        dtype=np.int32,
        count=len(unique_labels),
    )
    seg_arr = np.asarray(segment_labels, dtype=np.int32)

    # O(N) direct lookup when unique_labels are contiguous 0..S-1 (standard F2F output)
    if len(unique_labels) > 0 and unique_labels[0] == 0 and unique_labels[-1] == len(unique_labels) - 1:
        return roots[seg_arr]

    # General O(N log S) vectorized lookup for arbitrary sorted integer segment labels
    mapped_idx = np.searchsorted(unique_labels, seg_arr)
    return roots[mapped_idx]


class DisjointSetUnion[T: Hashable]:
    """
    Disjoint-Set Union (DSU / Union-Find) with path compression and rank optimization.
    """

    def __init__(self, elements: set[T] | list[T] | None = None) -> None:
        """
        Initialize the DSU structure.
        """
        self._parent: dict[T, T] = {}
        self._rank: dict[T, int] = {}
        if elements is not None:
            for elem in elements:
                self.add(elem)

    def add(self, x: T) -> None:
        """
        Add an element if not already present.
        """
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0

    def find(self, x: T) -> T:
        """
        Find the root representative of the set containing x with path compression.
        """
        if x not in self._parent:
            self.add(x)
            return x

        root = x
        while self._parent[root] != root:
            root = self._parent[root]

        curr = x
        while curr != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt

        return root

    def union(self, root_a: T, root_b: T) -> T:
        """
        Merge the set of root_b into root_a.

        To strictly preserve trajectory directionality (earlier segment is parent of later segment),
        root_b becomes a child of root_a.

        Args:
            root_a: Leader representative of first component.
            root_b: Leader representative of second component.

        Returns:
            The resulting set representative.
        """
        rep_a = self.find(root_a)
        rep_b = self.find(root_b)
        if rep_a != rep_b:
            self._parent[rep_b] = rep_a
        return rep_a


def close_trajectory_gaps_reference(
    detections: pd.DataFrame,
    segment_labels: NDArray[np.int32],
    config: TrackingConfig,
    lap_solver: LAPSolver = solve_sparse_lap_reference,
) -> NDArray[np.int32]:
    """Reference implementation of multi-frame trajectory gap closing.

    Queries a single global 3D spatial index over all segment starts and filters
    temporal gap compatibility in Python. Retained side-by-side for ``cpu_ref``
    benchmarking and Tier 1 parity validation.
    """
    if config.max_gap < 1 or len(detections) == 0:
        return np.asarray(segment_labels, dtype=np.int32)

    endpoints = _extract_segment_endpoints(detections, segment_labels)
    unique_labels = endpoints.unique_labels
    start_positions = endpoints.start_positions
    start_frames = endpoints.start_frames
    end_positions = endpoints.end_positions
    end_frames = endpoints.end_frames
    tail_velocity = endpoints.tail_velocity

    rows: list[int] = []
    cols: list[int] = []
    costs: list[float] = []

    start_index = create_spatial_index(start_positions)
    num_segments = len(unique_labels)

    # Search across gaps: gap=1 corresponds to consecutive frames, up to max_gap + 1
    for gap in range(1, config.max_gap + 2):
        predicted_pos = end_positions + tail_velocity * gap
        search_radius = float(config.gap_dist_um * gap)
        candidate_lists = start_index.query_radius(predicted_pos.astype(np.float32), search_radius)

        for end_idx, start_candidates in enumerate(candidate_lists):
            for start_idx in start_candidates:
                if start_frames[start_idx] - end_frames[end_idx] != gap:
                    continue
                displacement = predicted_pos[end_idx] - start_positions[start_idx]
                cost = float(np.sum(displacement**2))
                rows.append(end_idx)
                cols.append(start_idx)
                costs.append(cost)

    if not rows:
        return np.asarray(segment_labels, dtype=np.int32)

    matched_pairs = lap_solver(
        np.array(rows, dtype=np.int32),
        np.array(cols, dtype=np.int32),
        np.array(costs, dtype=np.float32),
        num_segments,
        num_segments,
    )

    dsu: DisjointSetUnion[int] = DisjointSetUnion([int(lab) for lab in unique_labels])
    for end_idx, start_idx in matched_pairs:
        dsu.union(int(unique_labels[end_idx]), int(unique_labels[start_idx]))

    consolidated_labels = np.array([dsu.find(int(lab)) for lab in segment_labels], dtype=np.int32)
    return consolidated_labels


def close_trajectory_gaps(
    detections: pd.DataFrame,
    segment_labels: NDArray[np.int32],
    config: TrackingConfig,
    lap_solver: LAPSolver = solve_sparse_lap,
) -> NDArray[np.int32]:
    """
    Stitch broken trajectory segments across missing detection frames.

    Uses frame-bucketed spatial indexing so segments ending at frame ``t`` only query
    segment starts at exact compatible frames ``t + gap`` (eliminating ``O(T^2)`` cross-time
    spatial hits) and remaps consolidated DSU labels via a vectorized lookup table.
    Produces mathematically identical results to ``close_trajectory_gaps_reference``.

    Args:
        detections: DataFrame containing at least ['frame', 'z_um', 'y_um', 'x_um'].
        segment_labels: (N,) array of segment labels from frame-to-frame linking.
        config: Tracking parameters including max_gap and gap_dist_um.
        lap_solver: Bipartite matching optimization solver.

    Returns:
        (N,) updated array of consolidated trajectory labels.
    """
    if config.max_gap < 1 or len(detections) == 0:
        return np.asarray(segment_labels, dtype=np.int32)

    endpoints = _extract_segment_endpoints(detections, segment_labels)
    unique_labels = endpoints.unique_labels
    start_positions = endpoints.start_positions
    start_frames = endpoints.start_frames
    end_positions = endpoints.end_positions
    end_frames = endpoints.end_frames
    tail_velocity = endpoints.tail_velocity
    num_segments = len(unique_labels)

    starts_by_frame = _group_indices_by_frame(start_frames)
    ends_by_frame = _group_indices_by_frame(end_frames)
    start_trees = {
        frame_id: create_spatial_index(start_positions[idx]) for frame_id, idx in starts_by_frame.items()
    }

    row_parts: list[NDArray[np.int32]] = []
    col_parts: list[NDArray[np.int32]] = []
    cost_parts: list[NDArray[np.float32]] = []

    # Search across gaps: gap=1 corresponds to consecutive frames, up to max_gap + 1
    for gap in range(1, config.max_gap + 2):
        search_radius = float(config.gap_dist_um * gap)
        for end_frame, end_idx in ends_by_frame.items():
            target_frame = end_frame + gap
            start_tree = start_trees.get(target_frame)
            if start_tree is None:
                continue

            start_idx = starts_by_frame[target_frame]
            predicted_pos = end_positions[end_idx] + tail_velocity[end_idx] * gap
            candidate_lists = start_tree.query_radius(predicted_pos.astype(np.float32), search_radius)

            lengths = np.fromiter(
                (len(cands) for cands in candidate_lists),
                dtype=np.intp,
                count=len(candidate_lists),
            )
            total_edges = int(lengths.sum())
            if total_edges == 0:
                continue

            local_rows = np.repeat(np.arange(len(end_idx), dtype=np.int32), lengths)
            local_cols = np.fromiter(
                (c for cands in candidate_lists for c in cands),
                dtype=np.int32,
                count=total_edges,
            )
            displacements = predicted_pos[local_rows] - start_positions[start_idx[local_cols]]
            edge_costs = np.sum(displacements**2, axis=1).astype(np.float32)

            row_parts.append(end_idx[local_rows].astype(np.int32, copy=False))
            col_parts.append(start_idx[local_cols].astype(np.int32, copy=False))
            cost_parts.append(edge_costs)

    if not row_parts:
        return np.asarray(segment_labels, dtype=np.int32)

    rows_arr = np.concatenate(row_parts)
    cols_arr = np.concatenate(col_parts)
    costs_arr = np.concatenate(cost_parts)

    logger.debug(
        "Closing trajectory gaps across %d segments with %d candidate edges",
        num_segments,
        len(rows_arr),
    )

    matched_pairs = lap_solver(
        rows_arr,
        cols_arr,
        costs_arr,
        num_segments,
        num_segments,
    )
    return _consolidate_labels_with_dsu(unique_labels, segment_labels, matched_pairs)
