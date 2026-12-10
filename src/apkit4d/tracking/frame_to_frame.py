"""Frame-to-frame Linear Assignment Problem (LAP) particle tracking.

This module matches active trajectories to candidate detections in consecutive time frames
using minimum-cost bipartite matching, Monte Carlo prediction perturbation stability
scoring, and second-choice ambiguity margin estimation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.core.models import TrackingConfig
from apkit4d.tracking.lap import (
    BipartiteGraphDecomposition,
    LAPSolver,
    _solve_ambiguous_component,
    decompose_bipartite_graph,
    solve_decomposed_lap,
    solve_sparse_lap,
    solve_sparse_lap_reference,
)
from apkit4d.tracking.motion import (
    predict_positions_ema,
    update_adaptive_sigma,
    update_velocity_ema,
)
from apkit4d.tracking.spatial import create_spatial_index

POSITION_COLUMNS = ["z_um", "y_um", "x_um"]


@dataclass(frozen=True)
class FrameLinkResult:
    """
    Output container for frame-to-frame matching results.
    """

    labels: NDArray[np.int32]
    reliability: NDArray[np.float32]
    margin_sigma: NDArray[np.float32]
    candidate_count: NDArray[np.int16]


def evaluate_mc_stability_reference(
    predicted_positions: NDArray[np.float32],
    current_positions: NDArray[np.float32],
    candidate_rows: NDArray[np.int32],
    candidate_cols: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
    sigma: NDArray[np.float32],
    num_resamples: int,
    rng: np.random.Generator,
    lap_solver: LAPSolver = solve_sparse_lap_reference,
) -> dict[tuple[int, int], float]:
    """Calculate connection stability via Monte Carlo perturbation of predictions.

    Args:
        predicted_positions: (A, 3) predicted positions of active tracks.
        current_positions: (B, 3) observed positions of current detections.
        candidate_rows: (E,) track indices for candidate edges.
        candidate_cols: (E,) detection indices for candidate edges.
        matched_pairs: (K, 2) accepted matches (track_idx, det_idx).
        sigma: (3,) prediction uncertainty standard deviation per coordinate (z, y, x).
        num_resamples: Number of Monte Carlo iterations (e.g. 20).
        rng: NumPy random generator.
        lap_solver: LAP solver function.

    Returns:
        Mapping of (track_idx, det_idx) to fraction of resamples where the match held.

    Note:
        Reference implementation of Monte Carlo perturbation stability scoring.
        Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    if num_resamples <= 0 or len(matched_pairs) == 0:
        return {}

    pair_counts: dict[tuple[int, int], int] = {(int(a), int(b)): 0 for a, b in matched_pairs}
    num_active = len(predicted_positions)
    num_current = len(current_positions)

    for _ in range(num_resamples):
        # Perturb the prediction, not the detection: that is where uncertainty lies
        noise = rng.normal(0.0, sigma, size=predicted_positions.shape).astype(np.float32)
        perturbed_pred = predicted_positions + noise
        pert_costs = np.sum(
            (perturbed_pred[candidate_rows] - current_positions[candidate_cols]) ** 2,
            axis=1,
        )
        resampled_matches = lap_solver(candidate_rows, candidate_cols, pert_costs, num_active, num_current)
        for r_a, r_b in resampled_matches:
            pair_key = (int(r_a), int(r_b))
            if pair_key in pair_counts:
                pair_counts[pair_key] += 1

    return {k: v / num_resamples for k, v in pair_counts.items()}


def _evaluate_mc_stability_array(
    predicted_positions: NDArray[np.float32],
    current_positions: NDArray[np.float32],
    candidate_rows: NDArray[np.int32],
    candidate_cols: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
    sigma: NDArray[np.float32],
    num_resamples: int,
    rng: np.random.Generator,
    lap_solver: LAPSolver = solve_sparse_lap,
    decomposition: BipartiteGraphDecomposition | None = None,
) -> NDArray[np.float64]:
    """Compute Monte Carlo connection stability as a 1D array aligned with ``matched_pairs``."""
    if num_resamples <= 0 or len(matched_pairs) == 0:
        return np.empty(0, dtype=np.float64)

    if lap_solver is not solve_sparse_lap:
        ref_map = evaluate_mc_stability_reference(
            predicted_positions=predicted_positions,
            current_positions=current_positions,
            candidate_rows=candidate_rows,
            candidate_cols=candidate_cols,
            matched_pairs=matched_pairs,
            sigma=sigma,
            num_resamples=num_resamples,
            rng=rng,
            lap_solver=lap_solver,
        )
        return np.fromiter(
            (ref_map.get((int(a), int(b)), 0.0) for a, b in matched_pairs),
            dtype=np.float64,
            count=len(matched_pairs),
        )

    num_active = len(predicted_positions)
    num_current = len(current_positions)
    decomp = (
        decomposition
        if decomposition is not None
        else decompose_bipartite_graph(candidate_rows, candidate_cols, num_active, num_current)
    )

    mp_rows = matched_pairs[:, 0]
    mp_cols = matched_pairs[:, 1]
    n_matched = len(mp_rows)
    matched_col = np.full(num_active, -1, dtype=np.int32)
    matched_col[mp_rows] = mp_cols
    matched_pos = np.full(num_active, -1, dtype=np.int32)
    matched_pos[mp_rows] = np.arange(n_matched, dtype=np.int32)

    counts = np.zeros(n_matched, dtype=np.int32)

    # Trivial 1-source / 1-target components always match under any finite perturbation
    if len(decomp.trivial_pairs) > 0:
        t_rows = decomp.trivial_pairs[:, 0]
        t_cols = decomp.trivial_pairs[:, 1]
        hit = matched_col[t_rows] == t_cols
        if np.any(hit):
            counts[matched_pos[t_rows[hit]]] = num_resamples

    if not decomp.ambiguous_components:
        # Advance RNG identically to the reference loop so downstream frames stay bit-exact
        for _ in range(num_resamples):
            rng.normal(0.0, sigma, size=predicted_positions.shape)
        return counts / float(num_resamples)

    # Gather only ambiguous edges once across all resamples
    edge_slices: list[tuple[int, int]] = []
    edge_parts: list[NDArray[np.intp]] = []
    offset = 0
    for comp in decomp.ambiguous_components:
        n_comp_edges = len(comp.edge_indices)
        edge_slices.append((offset, offset + n_comp_edges))
        edge_parts.append(comp.edge_indices)
        offset += n_comp_edges

    ambig_edge_indices = np.concatenate(edge_parts)
    ambig_rows = candidate_rows[ambig_edge_indices]
    ambig_cur = current_positions[candidate_cols[ambig_edge_indices]]

    for _ in range(num_resamples):
        noise = rng.normal(0.0, sigma, size=predicted_positions.shape).astype(np.float32)
        perturbed_pred = predicted_positions + noise
        ambig_costs = np.sum((perturbed_pred[ambig_rows] - ambig_cur) ** 2, axis=1)

        for comp, (start_e, end_e) in zip(decomp.ambiguous_components, edge_slices, strict=True):
            for r_a, r_b in _solve_ambiguous_component(comp, ambig_costs[start_e:end_e]):
                if matched_col[r_a] == r_b:
                    counts[matched_pos[r_a]] += 1

    return counts / float(num_resamples)


def evaluate_mc_stability(
    predicted_positions: NDArray[np.float32],
    current_positions: NDArray[np.float32],
    candidate_rows: NDArray[np.int32],
    candidate_cols: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
    sigma: NDArray[np.float32],
    num_resamples: int,
    rng: np.random.Generator,
    lap_solver: LAPSolver = solve_sparse_lap,
    decomposition: BipartiteGraphDecomposition | None = None,
) -> dict[tuple[int, int], float]:
    """
    Calculate connection stability via Monte Carlo perturbation of predictions.

    When using the default ``solve_sparse_lap`` solver, the bipartite candidate graph is
    decomposed once into connected components: trivial 1-to-1 components are invariant to
    finite cost perturbations (stability = 1.0) and only ambiguous components are re-solved
    across resamples, while preserving exact RNG draw order.

    Args:
        predicted_positions: (A, 3) predicted positions of active tracks.
        current_positions: (B, 3) observed positions of current detections.
        candidate_rows: (E,) track indices for candidate edges.
        candidate_cols: (E,) detection indices for candidate edges.
        matched_pairs: (K, 2) accepted matches (track_idx, det_idx).
        sigma: (3,) prediction uncertainty standard deviation per coordinate (z, y, x).
        num_resamples: Number of Monte Carlo iterations (e.g. 20).
        rng: NumPy random generator.
        lap_solver: LAP solver function.
        decomposition: Optional pre-computed bipartite graph decomposition for
            ``(candidate_rows, candidate_cols)``.

    Returns:
        Mapping of (track_idx, det_idx) to fraction of resamples where the match held.
    """
    scores = _evaluate_mc_stability_array(
        predicted_positions=predicted_positions,
        current_positions=current_positions,
        candidate_rows=candidate_rows,
        candidate_cols=candidate_cols,
        matched_pairs=matched_pairs,
        sigma=sigma,
        num_resamples=num_resamples,
        rng=rng,
        lap_solver=lap_solver,
        decomposition=decomposition,
    )
    if len(scores) == 0:
        return {}
    return {
        (int(a), int(b)): float(score)
        for a, b, score in zip(matched_pairs[:, 0], matched_pairs[:, 1], scores, strict=True)
    }


def compute_assignment_margins_reference(
    predicted_positions: NDArray[np.float32],
    current_positions: NDArray[np.float32],
    candidate_rows: NDArray[np.int32],
    candidate_cols: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
    sigma: NDArray[np.float32],
) -> tuple[dict[tuple[int, int], float], dict[int, int]]:
    """Reference implementation of ambiguity margin and candidate count calculation."""
    if len(matched_pairs) == 0:
        return {}, {}

    sigma_eff = float(np.sqrt(np.mean(sigma**2)))
    edge_distances = np.sqrt(
        np.sum(
            (predicted_positions[candidate_rows] - current_positions[candidate_cols]) ** 2,
            axis=1,
        )
    )

    chosen_set = {(int(a), int(b)) for a, b in matched_pairs}
    best_alt_for_track: dict[int, float] = {}
    best_alt_for_det: dict[int, float] = {}

    for idx, (ia, ib) in enumerate(zip(candidate_rows, candidate_cols, strict=True)):
        key = (int(ia), int(ib))
        if key in chosen_set:
            continue
        dist = float(edge_distances[idx])
        best_alt_for_track[int(ia)] = min(best_alt_for_track.get(int(ia), np.inf), dist)
        best_alt_for_det[int(ib)] = min(best_alt_for_det.get(int(ib), np.inf), dist)

    chosen_distances = {
        (int(a), int(b)): float(np.linalg.norm(predicted_positions[a] - current_positions[b]))
        for a, b in matched_pairs
    }

    margins: dict[tuple[int, int], float] = {}
    candidate_counts: dict[int, int] = {}

    for a, b in matched_pairs:
        ia, ib = int(a), int(b)
        alt = min(best_alt_for_track.get(ia, np.inf), best_alt_for_det.get(ib, np.inf))
        chosen_dist = chosen_distances[(ia, ib)]
        margins[(ia, ib)] = (alt - chosen_dist) / sigma_eff if np.isfinite(alt) else np.inf
        candidate_counts[ia] = int(np.sum(candidate_rows == ia))

    return margins, candidate_counts


def _compute_assignment_margins_arrays(
    predicted_positions: NDArray[np.float32],
    current_positions: NDArray[np.float32],
    candidate_rows: NDArray[np.int32],
    candidate_cols: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
    sigma: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Vectorized core for assignment margins aligned with ``matched_pairs`` and track counts."""
    if len(matched_pairs) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp)

    num_active = len(predicted_positions)
    num_current = len(current_positions)
    sigma_eff = float(np.sqrt(np.mean(sigma**2)))

    mp_rows = matched_pairs[:, 0]
    mp_cols = matched_pairs[:, 1]

    # O(E) candidate count per track via bincount (replaces O(K * E) scan)
    counts_arr = np.bincount(candidate_rows, minlength=num_active)

    # Identify alternative (non-chosen) edges in O(E)
    matched_det_for_track = np.full(num_active, -1, dtype=np.int32)
    matched_det_for_track[mp_rows] = mp_cols
    alt_mask = matched_det_for_track[candidate_rows] != candidate_cols

    best_alt_track = np.full(num_active, np.inf, dtype=np.float64)
    best_alt_det = np.full(num_current, np.inf, dtype=np.float64)
    if np.any(alt_mask):
        alt_rows = candidate_rows[alt_mask]
        alt_cols = candidate_cols[alt_mask]
        alt_dists = np.sqrt(
            np.sum(
                (predicted_positions[alt_rows] - current_positions[alt_cols]) ** 2,
                axis=1,
            )
        ).astype(np.float64)
        np.minimum.at(best_alt_track, alt_rows, alt_dists)
        np.minimum.at(best_alt_det, alt_cols, alt_dists)

    chosen_dists = np.linalg.norm(
        predicted_positions[mp_rows] - current_positions[mp_cols],
        axis=1,
    ).astype(np.float64)
    alt_vals = np.minimum(best_alt_track[mp_rows], best_alt_det[mp_cols])
    margin_vals = np.where(np.isfinite(alt_vals), (alt_vals - chosen_dists) / sigma_eff, np.inf)
    return margin_vals, counts_arr


def compute_assignment_margins(
    predicted_positions: NDArray[np.float32],
    current_positions: NDArray[np.float32],
    candidate_rows: NDArray[np.int32],
    candidate_cols: NDArray[np.int32],
    matched_pairs: NDArray[np.int32],
    sigma: NDArray[np.float32],
) -> tuple[dict[tuple[int, int], float], dict[int, int]]:
    """
    Compute ambiguity margins and candidate counts for accepted matches.

    The margin is the distance to the closest alternative candidate minus the distance
    to the chosen candidate, normalized by the effective sigma.

    Args:
        predicted_positions: (A, 3) predicted positions.
        current_positions: (B, 3) observed positions.
        candidate_rows: (E,) candidate edge source indices.
        candidate_cols: (E,) candidate edge target indices.
        matched_pairs: (K, 2) chosen matches.
        sigma: (3,) coordinate uncertainties.

    Returns:
        Tuple of (margin_dict, candidate_counts_per_track).
    """
    if len(matched_pairs) == 0:
        return {}, {}

    margin_vals, counts_arr = _compute_assignment_margins_arrays(
        predicted_positions=predicted_positions,
        current_positions=current_positions,
        candidate_rows=candidate_rows,
        candidate_cols=candidate_cols,
        matched_pairs=matched_pairs,
        sigma=sigma,
    )
    mp_rows = matched_pairs[:, 0]
    mp_cols = matched_pairs[:, 1]

    margins: dict[tuple[int, int], float] = {}
    candidate_counts: dict[int, int] = {}
    for idx in range(len(mp_rows)):
        ia = int(mp_rows[idx])
        ib = int(mp_cols[idx])
        margins[(ia, ib)] = float(margin_vals[idx])
        candidate_counts[ia] = int(counts_arr[ia])

    return margins, candidate_counts


def link_consecutive_frames_reference(
    detections: pd.DataFrame,
    config: TrackingConfig,
    seed: int = 0,
    lap_solver: LAPSolver = solve_sparse_lap_reference,
) -> FrameLinkResult:
    """Reference implementation of frame-to-frame LAP linking.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    det = detections.reset_index(drop=True)
    num_detections = len(det)
    labels = np.full(num_detections, -1, dtype=np.int32)
    reliability = np.full(num_detections, np.nan, dtype=np.float32)
    margin_sigma = np.full(num_detections, np.nan, dtype=np.float32)
    candidate_count = np.zeros(num_detections, dtype=np.int16)

    if num_detections == 0:
        return FrameLinkResult(labels, reliability, margin_sigma, candidate_count)

    frame_arr = det["frame"].to_numpy(dtype=np.int64)
    frames, split_points = np.unique(frame_arr, return_index=True)

    all_indices = np.arange(num_detections, dtype=np.int64)
    grouped = np.split(all_indices, split_points[1:])

    frame_indices: dict[int, NDArray[np.int64]] = dict(zip((int(x) for x in frames), grouped, strict=True))

    coords = det[POSITION_COLUMNS].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(seed)

    active_labels: list[int] = []
    active_positions: list[NDArray[np.float32]] = []
    active_velocities: list[NDArray[np.float32]] = []
    num_tracks = 0
    gate_squared = config.max_dist_um**2

    sigma = np.full(3, config.max_dist_um / 3.0, dtype=np.float32)

    for f in frames:
        current_idx = frame_indices[int(f)]
        current_coords = coords[current_idx]
        matched_pairs = np.empty((0, 2), dtype=np.int32)

        if active_labels:
            pred_positions = predict_positions_ema(
                positions=np.array(active_positions, dtype=np.float32),
                velocities=np.array(active_velocities, dtype=np.float32),
            )
            spatial_index = create_spatial_index(current_coords)
            candidates: list[list[int]] = spatial_index.query_radius(pred_positions, config.max_dist_um)

            row_list: list[int] = []
            col_list: list[int] = []
            for track_idx, match_cand in enumerate(candidates):
                for det_idx in match_cand:
                    row_list.append(track_idx)
                    col_list.append(det_idx)

            if row_list:
                cand_rows = np.array(row_list, dtype=np.int32)
                cand_cols = np.array(col_list, dtype=np.int32)
                costs = np.sum((pred_positions[cand_rows] - current_coords[cand_cols]) ** 2, axis=1)
                valid_mask = costs <= gate_squared
                cand_rows = cand_rows[valid_mask]
                cand_cols = cand_cols[valid_mask]
                costs = costs[valid_mask]

                matched_pairs = lap_solver(
                    cand_rows, cand_cols, costs, len(active_labels), len(current_coords)
                )

                if config.mc_resamples > 0 and len(matched_pairs) > 0:
                    stabilities = evaluate_mc_stability_reference(
                        pred_positions,
                        current_coords,
                        cand_rows,
                        cand_cols,
                        matched_pairs,
                        sigma,
                        config.mc_resamples,
                        rng,
                        lap_solver,
                    )
                    for a, b in matched_pairs:
                        reliability[current_idx[b]] = stabilities.get((int(a), int(b)), 0.0)

                if len(matched_pairs) > 0:
                    margins, cand_counts = compute_assignment_margins_reference(
                        pred_positions,
                        current_coords,
                        cand_rows,
                        cand_cols,
                        matched_pairs,
                        sigma,
                    )
                    for a, b in matched_pairs:
                        ia, ib = int(a), int(b)
                        margin_sigma[current_idx[ib]] = margins.get((ia, ib), np.nan)
                        candidate_count[current_idx[ib]] = cand_counts.get(ia, 0)

                    residuals = np.abs(
                        current_coords[matched_pairs[:, 1]] - pred_positions[matched_pairs[:, 0]]
                    )
                    sigma = update_adaptive_sigma(residuals, sigma)

        next_labels: list[int] = []
        next_positions: list[NDArray[np.float32]] = []
        next_velocities: list[NDArray[np.float32]] = []
        matched_detections = set(matched_pairs[:, 1].tolist()) if len(matched_pairs) else set()

        for a, b in matched_pairs:
            ia, ib = int(a), int(b)
            new_pos = current_coords[ib]
            displacement = new_pos - active_positions[ia]
            updated_vel = update_velocity_ema(active_velocities[ia], displacement, config.velocity_smoothing)

            next_labels.append(active_labels[ia])
            next_positions.append(new_pos)
            next_velocities.append(updated_vel)
            labels[current_idx[ib]] = active_labels[ia]

        for det_pos_idx in range(len(current_coords)):
            if det_pos_idx in matched_detections:
                continue
            labels[current_idx[det_pos_idx]] = num_tracks
            next_labels.append(num_tracks)
            next_positions.append(current_coords[det_pos_idx])
            next_velocities.append(np.zeros(3, dtype=np.float32))
            num_tracks += 1

        active_labels = next_labels
        active_positions = next_positions
        active_velocities = next_velocities

    return FrameLinkResult(
        labels=labels,
        reliability=reliability,
        margin_sigma=margin_sigma,
        candidate_count=candidate_count,
    )


def link_consecutive_frames(
    detections: pd.DataFrame,
    config: TrackingConfig,
    seed: int = 0,
    lap_solver: LAPSolver = solve_sparse_lap,
) -> FrameLinkResult:
    """
    Perform frame-to-frame trajectory linking detections with Monte Carlo stability scoring.

    Connection reliability is computed as in u-track3D (Cell Rep Methods 2023): the PREDICTED
    position of each track is resampled N times and the assignment rerun; the score is the
    fraction of resamples that keep the same connection. A score of 1 means no ambiguity,
    a score of 0 means the outcome hinges entirely on the prediction.

    The resampling spread is not set a priori: it is estimated per axis from the actual
    residuals (observed minus predicted position) of accepted matches in previously processed
    frames. That is the point, the score does not assume the motion model is correct for this
    sample. If it is not, residuals and perturbations grow larger and scores drop accordingly:
    the method reports on its own that predictions are unreliable for these data.

    Args:
        detections: Standardized detections table sorted by frame.
        config: Tracking configuration parameters.
        seed: Random seed for Monte Carlo perturbations.
        lap_solver: Bipartite matching solver.

    Returns:
        FrameLinkResult containing assigned segment labels, reliability, margin, and candidate counts.
    """
    det = detections.reset_index(drop=True)
    num_detections = len(det)
    labels = np.full(num_detections, -1, dtype=np.int32)
    reliability = np.full(num_detections, np.nan, dtype=np.float32)
    # How much further away the second choice was, in units of σ(sigma)
    margin_sigma = np.full(num_detections, np.nan, dtype=np.float32)
    candidate_count = np.zeros(num_detections, dtype=np.int16)

    if num_detections == 0:
        return FrameLinkResult(labels, reliability, margin_sigma, candidate_count)

    frame_arr = det["frame"].to_numpy(dtype=np.int64)
    # Use contiguous slice bounds directly (detections are sorted by frame)
    change_idx = np.flatnonzero(frame_arr[1:] != frame_arr[:-1]) + 1
    split_points = np.empty(len(change_idx) + 1, dtype=np.intp)
    split_points[0] = 0
    split_points[1:] = change_idx
    ends = np.empty_like(split_points)
    ends[:-1] = change_idx
    ends[-1] = num_detections

    coords = det[POSITION_COLUMNS].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(seed)

    active_labels = np.empty(0, dtype=np.int32)
    active_positions = np.empty((0, 3), dtype=np.float32)
    active_velocities = np.empty((0, 3), dtype=np.float32)
    num_tracks = 0
    gate_squared = config.max_dist_um**2
    use_decomposed = lap_solver is solve_sparse_lap

    # Initial dispersion: one third of the search radius, later replaced by data
    sigma = np.full(3, config.max_dist_um / 3.0, dtype=np.float32)

    for start, end in zip(split_points, ends, strict=True):
        start_i = int(start)
        end_i = int(end)
        current_coords = coords[start_i:end_i]
        matched_pairs = np.empty((0, 2), dtype=np.int32)

        if len(active_labels) > 0:
            pred_positions = predict_positions_ema(
                positions=active_positions,
                velocities=active_velocities,
            )
            spatial_index = create_spatial_index(current_coords)
            candidates: list[list[int]] = spatial_index.query_radius(pred_positions, config.max_dist_um)

            cand_lengths = np.fromiter(
                (len(cands) for cands in candidates),
                dtype=np.intp,
                count=len(candidates),
            )
            total_cands = int(cand_lengths.sum())

            if total_cands > 0:
                cand_rows = np.repeat(np.arange(len(active_labels), dtype=np.int32), cand_lengths)
                cand_cols = np.fromiter(
                    (det_idx for cands in candidates for det_idx in cands),
                    dtype=np.int32,
                    count=total_cands,
                )
                costs = np.sum((pred_positions[cand_rows] - current_coords[cand_cols]) ** 2, axis=1)
                valid_mask = costs <= gate_squared
                cand_rows = cand_rows[valid_mask]
                cand_cols = cand_cols[valid_mask]
                costs = costs[valid_mask]

                decomposition: BipartiteGraphDecomposition | None = None
                if use_decomposed:
                    decomposition = decompose_bipartite_graph(
                        cand_rows, cand_cols, len(active_labels), len(current_coords)
                    )
                    matched_pairs = solve_decomposed_lap(decomposition, costs)
                else:
                    matched_pairs = lap_solver(
                        cand_rows, cand_cols, costs, len(active_labels), len(current_coords)
                    )

                if len(matched_pairs) > 0:
                    mp_rows = matched_pairs[:, 0]
                    mp_cols = matched_pairs[:, 1]
                    global_matched_idx = start_i + mp_cols

                    if config.mc_resamples > 0:
                        reliability[global_matched_idx] = _evaluate_mc_stability_array(
                            pred_positions,
                            current_coords,
                            cand_rows,
                            cand_cols,
                            matched_pairs,
                            sigma,
                            config.mc_resamples,
                            rng,
                            lap_solver,
                            decomposition=decomposition,
                        )

                    margin_vals, cand_counts = _compute_assignment_margins_arrays(
                        pred_positions,
                        current_coords,
                        cand_rows,
                        cand_cols,
                        matched_pairs,
                        sigma,
                    )
                    margin_sigma[global_matched_idx] = margin_vals
                    candidate_count[global_matched_idx] = cand_counts[mp_rows]

                    # Residuals: how much the prediction actually deviated on this frame
                    residuals = np.abs(current_coords[mp_cols] - pred_positions[mp_rows])
                    sigma = update_adaptive_sigma(residuals, sigma)

        # Track arrays are rebuilt from scratch each frame: only tracks with a detection
        # in THIS frame remain active (matched tracks first in matched_pairs order, followed
        # by newly initiated tracks in ascending detection index order — identical to reference).
        n_cur = len(current_coords)
        if len(matched_pairs) > 0:
            mp_rows = matched_pairs[:, 0]
            mp_cols = matched_pairs[:, 1]
            matched_labels = active_labels[mp_rows]
            matched_pos = current_coords[mp_cols]
            displacements = matched_pos - active_positions[mp_rows]
            matched_vel = update_velocity_ema(
                active_velocities[mp_rows],
                displacements,
                config.velocity_smoothing,
            )
            labels[start_i + mp_cols] = matched_labels

            is_matched = np.zeros(n_cur, dtype=bool)
            is_matched[mp_cols] = True
            unmatched_idx = np.flatnonzero(~is_matched)
        else:
            matched_labels = np.empty(0, dtype=np.int32)
            matched_pos = np.empty((0, 3), dtype=np.float32)
            matched_vel = np.empty((0, 3), dtype=np.float32)
            unmatched_idx = np.arange(n_cur, dtype=np.intp)

        n_unmatched = len(unmatched_idx)
        if n_unmatched > 0:
            new_labels = np.arange(num_tracks, num_tracks + n_unmatched, dtype=np.int32)
            num_tracks += n_unmatched
            labels[start_i + unmatched_idx] = new_labels
            new_pos = current_coords[unmatched_idx]
            new_vel = np.zeros((n_unmatched, 3), dtype=np.float32)

            if len(matched_labels) > 0:
                active_labels = np.concatenate((matched_labels, new_labels))
                active_positions = np.concatenate((matched_pos, new_pos), axis=0)
                active_velocities = np.concatenate((matched_vel, new_vel), axis=0)
            else:
                active_labels = new_labels
                active_positions = new_pos
                active_velocities = new_vel
        else:
            active_labels = matched_labels
            active_positions = matched_pos
            active_velocities = matched_vel

    return FrameLinkResult(
        labels=labels,
        reliability=reliability,
        margin_sigma=margin_sigma,
        candidate_count=candidate_count,
    )
