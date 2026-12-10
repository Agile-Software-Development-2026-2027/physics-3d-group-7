"""Linear Assignment Problem (LAP) solvers for bipartite tracking graphs.

This module decomposes large bipartite candidate matchings into connected components
using sparse graph traversal. Trivial 1-to-1 components are solved immediately, while
ambiguous components are solved via linear sum assignment. This decomposition keeps
optimization time minimal even for thousands of particles.
This is basically used to ``optimize`` other parts of teh code while running on the CPU.

This may not find an use when/if we move the processing on GPU.

This module is part of the LAP solver that follows this concept:

    If you have N workers and N jobs, and every worker has a specific cost to do each task,
    or different tak takes different times, how do you assign jobs to each workers
    so that the total cost is as low as possible?

While this is not truly our use case this gives the idea of what problem this tries to achieve.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching

logger = logging.getLogger(__name__)

UNMATCHED_COST: float = 1e12  # Alias of legacy BIG
SPARSE_LAP_THRESHOLD: int = 64  # Switch to augmented sparse CSR LAP above this component dimension
PARALLEL_MIN_COMPONENTS: int = 256  # Minimum ambiguous components to engage ThreadPoolExecutor
PARALLEL_MIN_HEAVY_COMPONENTS: int = 2  # Minimum sparse-CSR components to engage ThreadPoolExecutor
PARALLEL_SMALL_CHUNK_SIZE: int = 256  # Small components grouped per worker task to limit Future overhead
PARALLEL_MAX_WORKERS: int = 8  # Cap default worker threads to avoid oversubscription overhead


@dataclass(frozen=True)
class AmbiguousComponent:
    """Pre-decomposed multi-edge connected component of a bipartite matching graph."""

    comp_index: int
    edge_indices: NDArray[np.intp]
    unique_rows: NDArray[np.int32]
    unique_cols: NDArray[np.int32]
    inv_rows: NDArray[np.intp]
    inv_cols: NDArray[np.intp]


@dataclass(frozen=True)
class BipartiteGraphDecomposition:
    """Reusable connected-component decomposition of a bipartite candidate graph.

    Separates trivial 1-source / 1-target components (whose match is invariant to
    finite edge costs) from ambiguous multi-edge components so Monte Carlo resampling
    can reuse the graph structure without rebuilding sparse matrices or calling
    ``connected_components`` / ``np.unique`` on every resample.
    """

    trivial_pairs: NDArray[np.int32]
    trivial_comp_indices: NDArray[np.int32]
    ambiguous_components: tuple[AmbiguousComponent, ...]


class LAPSolver(Protocol):
    """
    Protocol for bipartite matching optimization solvers.

    RefactorNote:
        What is this garbage, this is a "gracious"way to make an "interface" in python
        This atrocity is needed because we're developing in a language that was created only for scripting
        and became too much...
        Are we planning on actually using what the interface offer in the case? absolutely not
        Is this going to make coding easier? only if teh code grew a lot, so no
        Am I still doing this? yes, also because this is ONLY for type checker happiness
    """

    def __call__(
        self,
        rows: NDArray[np.int32],
        cols: NDArray[np.int32],
        costs: NDArray[np.float32],
        n_a: int,
        n_b: int,
    ) -> NDArray[np.int32]:
        """Solve minimum-cost bipartite assignment on candidate edges.

        Args:
            rows: (E,) integer array of source candidate indices in [0, n_a - 1].
            cols: (E,) integer array of target candidate indices in [0, n_b - 1].
            costs: (E,) float array of edge weights (e.g. squared Euclidean distances).
            n_a: Number of source entities (e.g. active tracks).
            n_b: Number of target entities (e.g. current frame detections).

        Returns:
            (K, 2) array of matched (row_idx, col_idx) pairs.
        """
        ...


def solve_sparse_lap_reference(
    rows: NDArray[np.int32],
    cols: NDArray[np.int32],
    costs: NDArray[np.float32],
    n_a: int,
    n_b: int,
) -> NDArray[np.int32]:
    """Solve minimum-cost bipartite assignment by decomposing into connected components.

    Args:
        rows: Source node indices of candidate edges.
        cols: Target node indices of candidate edges.
        costs: Weights of candidate edges.
        n_a: Total count of source nodes.
        n_b: Total count of target nodes.

    Returns:
        (K, 2) array of optimal matched pairs [source_index, target_index].

    Note:
        Reference implementation of sparse connected-component LAP solver.
        Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    if len(rows) == 0:
        return np.empty((0, 2), dtype=np.int32)

    rows_arr = np.asarray(rows, dtype=np.int32)
    cols_arr = np.asarray(cols, dtype=np.int32)
    costs_arr = np.asarray(costs, dtype=np.float32)

    total_nodes = n_a + n_b
    adj = coo_matrix(
        (np.ones(len(rows_arr), dtype=np.float32), (rows_arr, cols_arr + n_a)),
        shape=(total_nodes, total_nodes),
    )
    _, labels = connected_components(adj + adj.T, directed=False)

    component_of_edge = labels[rows_arr]
    order = np.argsort(component_of_edge, kind="stable")
    rows_sorted = rows_arr[order]
    cols_sorted = cols_arr[order]
    costs_sorted = costs_arr[order]
    comp_sorted = component_of_edge[order]

    _, starts = np.unique(comp_sorted, return_index=True)
    matched_pairs: list[tuple[int, int]] = []

    for idx, start_pos in enumerate(starts):
        end_pos = starts[idx + 1] if idx + 1 < len(starts) else len(rows_sorted)
        r_comp = rows_sorted[start_pos:end_pos]
        c_comp = cols_sorted[start_pos:end_pos]
        w_comp = costs_sorted[start_pos:end_pos]

        unique_rows, inv_rows = np.unique(r_comp, return_inverse=True)
        unique_cols, inv_cols = np.unique(c_comp, return_inverse=True)

        # Trivial case: single source, single target (no ambiguity)
        if len(unique_rows) == 1 and len(unique_cols) == 1:
            matched_pairs.append((int(unique_rows[0]), int(unique_cols[0])))
            continue

        cost_matrix = np.full((len(unique_rows), len(unique_cols)), UNMATCHED_COST, dtype=np.float64)
        cost_matrix[inv_rows, inv_cols] = w_comp

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r_i, c_i in zip(row_ind, col_ind, strict=True):
            if cost_matrix[r_i, c_i] < UNMATCHED_COST:
                matched_pairs.append((int(unique_rows[r_i]), int(unique_cols[c_i])))

    if not matched_pairs:
        return np.empty((0, 2), dtype=np.int32)

    return np.array(matched_pairs, dtype=np.int32)


def _solve_component_sparse_csr(
    comp: AmbiguousComponent,
    w_comp: NDArray[np.float32] | NDArray[np.float64],
) -> list[tuple[int, int]]:
    """Solve a large ambiguous component via exact augmented sparse CSR matching.

    For ``n_rows <= n_cols``, builds an ``n_rows x (n_cols + n_rows)`` sparse CSR matrix
    containing real edges ``(r, c)`` with strictly positive shifted weights ``w + shift``
    plus dedicated dummy unmatched edges ``(r, n_cols + r)`` with weight
    ``UNMATCHED_COST + shift``. When ``n_rows > n_cols``, solves the transposed
    ``n_cols x (n_rows + n_cols)`` problem. Every feasible partial matching of ``K``
    real edges has total shifted cost equal to the dense ``UNMATCHED_COST``-padded cost
    plus the constant ``min(n_rows, n_cols) * shift``, guaranteeing Tier 1 exact
    optimality in ``O(E + N)`` memory instead of ``O(N^2)``.
    """
    n_rows = len(comp.unique_rows)
    n_cols = len(comp.unique_cols)
    inv_r = np.asarray(comp.inv_rows, dtype=np.int32)
    inv_c = np.asarray(comp.inv_cols, dtype=np.int32)
    w64 = np.asarray(w_comp, dtype=np.float64)

    # Deduplicate parallel edges keeping the last entry (matches dense cost_matrix[r, c] = w)
    if len(inv_r) > 1:
        keys = inv_r.astype(np.int64) * n_cols + inv_c.astype(np.int64)
        _, rev_first = np.unique(keys[::-1], return_index=True)
        if len(rev_first) < len(keys):
            keep_idx = (len(keys) - 1) - rev_first
            inv_r = inv_r[keep_idx]
            inv_c = inv_c[keep_idx]
            w64 = w64[keep_idx]

    valid_mask = w64 < UNMATCHED_COST
    if not np.any(valid_mask):
        return []
    inv_r = inv_r[valid_mask]
    inv_c = inv_c[valid_mask]
    w64 = w64[valid_mask]

    shift = 1.0 - min(0.0, float(w64.min()))
    w_shifted = w64 + shift
    dummy_w = UNMATCHED_COST + shift

    logger.debug(
        "Solving sparse CSR LAP component (%d x %d, %d edges)",
        n_rows,
        n_cols,
        len(inv_r),
    )

    if n_rows <= n_cols:
        dummy_r = np.arange(n_rows, dtype=np.int32)
        dummy_c = np.arange(n_cols, n_cols + n_rows, dtype=np.int32)
        all_r = np.concatenate((inv_r, dummy_r))
        all_c = np.concatenate((inv_c, dummy_c))
        all_w = np.concatenate((w_shifted, np.full(n_rows, dummy_w, dtype=np.float64)))
        mat = csr_matrix((all_w, (all_r, all_c)), shape=(n_rows, n_cols + n_rows))
        row_ind, col_ind = min_weight_full_bipartite_matching(mat)
        return [
            (int(comp.unique_rows[r_i]), int(comp.unique_cols[c_i]))
            for r_i, c_i in zip(row_ind, col_ind, strict=True)
            if c_i < n_cols
        ]

    dummy_c = np.arange(n_cols, dtype=np.int32)
    dummy_r = np.arange(n_rows, n_rows + n_cols, dtype=np.int32)
    all_r = np.concatenate((inv_c, dummy_c))
    all_c = np.concatenate((inv_r, dummy_r))
    all_w = np.concatenate((w_shifted, np.full(n_cols, dummy_w, dtype=np.float64)))
    mat = csr_matrix((all_w, (all_r, all_c)), shape=(n_cols, n_rows + n_cols))
    col_ind, row_ind = min_weight_full_bipartite_matching(mat)
    real_pairs = [(int(r_i), int(c_i)) for r_i, c_i in zip(row_ind, col_ind, strict=True) if r_i < n_rows]
    real_pairs.sort(key=lambda pair: pair[0])
    return [(int(comp.unique_rows[r_i]), int(comp.unique_cols[c_i])) for r_i, c_i in real_pairs]


def _solve_ambiguous_component(
    comp: AmbiguousComponent,
    w_comp: NDArray[np.float32] | NDArray[np.float64],
    *,
    sparse_threshold: int = SPARSE_LAP_THRESHOLD,
) -> list[tuple[int, int]]:
    """Solve a single pre-decomposed ambiguous component with star and sparse CSR fast-paths."""
    n_rows = len(comp.unique_rows)
    n_cols = len(comp.unique_cols)

    # 1-to-M star component: pick lowest-cost target directly (matches linear_sum_assignment tie-break)
    if n_rows == 1:
        row_costs = np.full(n_cols, UNMATCHED_COST, dtype=np.float64)
        row_costs[comp.inv_cols] = w_comp
        best_c = int(np.argmin(row_costs))
        if row_costs[best_c] < UNMATCHED_COST:
            return [(int(comp.unique_rows[0]), int(comp.unique_cols[best_c]))]
        return []

    # M-to-1 star component: pick lowest-cost source directly
    if n_cols == 1:
        col_costs = np.full(n_rows, UNMATCHED_COST, dtype=np.float64)
        col_costs[comp.inv_rows] = w_comp
        best_r = int(np.argmin(col_costs))
        if col_costs[best_r] < UNMATCHED_COST:
            return [(int(comp.unique_rows[best_r]), int(comp.unique_cols[0]))]
        return []

    if max(n_rows, n_cols) > sparse_threshold:
        return _solve_component_sparse_csr(comp, w_comp)

    cost_matrix = np.full((n_rows, n_cols), UNMATCHED_COST, dtype=np.float64)
    cost_matrix[comp.inv_rows, comp.inv_cols] = w_comp

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches: list[tuple[int, int]] = []
    for r_i, c_i in zip(row_ind, col_ind, strict=True):
        if cost_matrix[r_i, c_i] < UNMATCHED_COST:
            matches.append((int(comp.unique_rows[r_i]), int(comp.unique_cols[c_i])))
    return matches


def decompose_bipartite_graph(
    rows: NDArray[np.int32],
    cols: NDArray[np.int32],
    n_a: int,
    n_b: int,
) -> BipartiteGraphDecomposition:
    """Decompose a bipartite candidate graph into trivial and ambiguous connected components.

    Args:
        rows: (E,) source node indices in ``[0, n_a - 1]``.
        cols: (E,) target node indices in ``[0, n_b - 1]``.
        n_a: Total count of source nodes.
        n_b: Total count of target nodes.

    Returns:
        ``BipartiteGraphDecomposition`` reusable across multiple cost evaluations.
    """
    n_edges = len(rows)
    if n_edges == 0:
        return BipartiteGraphDecomposition(
            trivial_pairs=np.empty((0, 2), dtype=np.int32),
            trivial_comp_indices=np.empty(0, dtype=np.int32),
            ambiguous_components=(),
        )

    rows_arr = np.asarray(rows, dtype=np.int32)
    cols_arr = np.asarray(cols, dtype=np.int32)

    total_nodes = n_a + n_b
    adj = coo_matrix(
        (np.ones(n_edges, dtype=np.int8), (rows_arr, cols_arr + n_a)),
        shape=(total_nodes, total_nodes),
    )
    _, labels = connected_components(adj, directed=False)

    component_of_edge = labels[rows_arr]
    order = np.argsort(component_of_edge, kind="stable")
    rows_sorted = rows_arr[order]
    cols_sorted = cols_arr[order]
    comp_sorted = component_of_edge[order]

    change_idx = np.flatnonzero(comp_sorted[1:] != comp_sorted[:-1]) + 1
    n_comps = len(change_idx) + 1
    starts = np.empty(n_comps, dtype=np.intp)
    starts[0] = 0
    starts[1:] = change_idx
    ends = np.empty(n_comps, dtype=np.intp)
    ends[:-1] = change_idx
    ends[-1] = n_edges

    trivial_pairs_list: list[tuple[int, int]] = []
    trivial_comp_indices_list: list[int] = []
    ambiguous_list: list[AmbiguousComponent] = []

    for comp_idx in range(n_comps):
        start_pos = int(starts[comp_idx])
        end_pos = int(ends[comp_idx])

        # Fast-path: 1-edge component is always a trivial 1-to-1 match (skips np.unique)
        if end_pos - start_pos == 1:
            trivial_pairs_list.append((int(rows_sorted[start_pos]), int(cols_sorted[start_pos])))
            trivial_comp_indices_list.append(comp_idx)
            continue

        r_comp = rows_sorted[start_pos:end_pos]
        c_comp = cols_sorted[start_pos:end_pos]
        unique_rows, inv_rows = np.unique(r_comp, return_inverse=True)
        unique_cols, inv_cols = np.unique(c_comp, return_inverse=True)

        if len(unique_rows) == 1 and len(unique_cols) == 1:
            trivial_pairs_list.append((int(unique_rows[0]), int(unique_cols[0])))
            trivial_comp_indices_list.append(comp_idx)
            continue

        ambiguous_list.append(
            AmbiguousComponent(
                comp_index=comp_idx,
                edge_indices=order[start_pos:end_pos],
                unique_rows=unique_rows,
                unique_cols=unique_cols,
                inv_rows=inv_rows,
                inv_cols=inv_cols,
            )
        )

    trivial_pairs = (
        np.array(trivial_pairs_list, dtype=np.int32)
        if trivial_pairs_list
        else np.empty((0, 2), dtype=np.int32)
    )
    trivial_comp_indices = (
        np.array(trivial_comp_indices_list, dtype=np.int32)
        if trivial_comp_indices_list
        else np.empty(0, dtype=np.int32)
    )
    return BipartiteGraphDecomposition(
        trivial_pairs=trivial_pairs,
        trivial_comp_indices=trivial_comp_indices,
        ambiguous_components=tuple(ambiguous_list),
    )


def _resolve_lap_workers(
    ambiguous_components: tuple[AmbiguousComponent, ...],
    max_workers: int | None,
    sparse_threshold: int = SPARSE_LAP_THRESHOLD,
) -> int:
    """Return worker thread count for ambiguous component solving (1 = sequential)."""
    if max_workers is not None and max_workers <= 1:
        return 1

    n_ambig = len(ambiguous_components)
    if n_ambig < 2:
        return 1

    n_heavy = sum(
        1
        for comp in ambiguous_components
        if max(len(comp.unique_rows), len(comp.unique_cols)) > sparse_threshold
        and len(comp.unique_rows) > 1
        and len(comp.unique_cols) > 1
    )
    if n_heavy < PARALLEL_MIN_HEAVY_COMPONENTS and n_ambig < PARALLEL_MIN_COMPONENTS:
        return 1

    cpu_count = os.cpu_count() or 1
    cap = min(PARALLEL_MAX_WORKERS, cpu_count) if max_workers is None else min(max_workers, cpu_count)
    return max(1, min(cap, n_ambig))


def _solve_component_batch(
    batch: list[tuple[int, AmbiguousComponent]],
    costs_arr: NDArray[np.float32] | NDArray[np.float64],
    sparse_threshold: int,
) -> list[tuple[int, list[tuple[int, int]]]]:
    """Solve a contiguous batch of ambiguous components on a worker thread."""
    return [
        (
            idx,
            _solve_ambiguous_component(
                comp,
                costs_arr[comp.edge_indices],
                sparse_threshold=sparse_threshold,
            ),
        )
        for idx, comp in batch
    ]


def _solve_ambiguous_components_parallel(
    ambiguous_components: tuple[AmbiguousComponent, ...],
    costs_arr: NDArray[np.float32] | NDArray[np.float64],
    num_workers: int,
    *,
    sparse_threshold: int = SPARSE_LAP_THRESHOLD,
) -> list[list[tuple[int, int]]]:
    """Solve independent ambiguous components concurrently while preserving component order.

    Heavy sparse-CSR components are submitted as individual tasks so they do not block
    smaller components, while small components are chunked into batches of
    ``PARALLEL_SMALL_CHUNK_SIZE`` to minimize Future scheduling overhead. Both SciPy
    solvers release the GIL in C++.
    """
    tasks: list[list[tuple[int, AmbiguousComponent]]] = []
    small_batch: list[tuple[int, AmbiguousComponent]] = []

    for idx, comp in enumerate(ambiguous_components):
        is_heavy = (
            max(len(comp.unique_rows), len(comp.unique_cols)) > sparse_threshold
            and len(comp.unique_rows) > 1
            and len(comp.unique_cols) > 1
        )
        if is_heavy:
            if small_batch:
                tasks.append(small_batch)
                small_batch = []
            tasks.append([(idx, comp)])
        else:
            small_batch.append((idx, comp))
            if len(small_batch) >= PARALLEL_SMALL_CHUNK_SIZE:
                tasks.append(small_batch)
                small_batch = []

    if small_batch:
        tasks.append(small_batch)

    logger.debug(
        "Solving %d ambiguous LAP components across %d tasks using %d threads",
        len(ambiguous_components),
        len(tasks),
        num_workers,
    )

    per_comp_matches: list[list[tuple[int, int]]] = [[] for _ in range(len(ambiguous_components))]
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(_solve_component_batch, task, costs_arr, sparse_threshold) for task in tasks
        ]
        for fut in futures:
            for idx, matches in fut.result():
                per_comp_matches[idx] = matches

    return per_comp_matches


def solve_decomposed_lap(
    decomposition: BipartiteGraphDecomposition,
    costs: NDArray[np.float32] | NDArray[np.float64],
    *,
    max_workers: int | None = None,
) -> NDArray[np.int32]:
    """Solve minimum-cost bipartite assignment using a pre-computed graph decomposition.

    Preserves the exact component-sorted pair ordering of ``solve_sparse_lap_reference``.
    Automatically parallelizes across independent components via ``ThreadPoolExecutor``
    when the graph contains enough ambiguous or heavy sparse-CSR components to amortize
    thread dispatch. Pass ``max_workers=1`` to force sequential execution.
    """
    if not decomposition.ambiguous_components:
        return decomposition.trivial_pairs.copy()

    costs_arr = np.asarray(costs)
    num_workers = _resolve_lap_workers(decomposition.ambiguous_components, max_workers)

    matched_pairs: list[tuple[int, int]] = []
    t_idx = 0
    n_trivial = len(decomposition.trivial_comp_indices)
    trivial_pairs = decomposition.trivial_pairs
    trivial_comp_indices = decomposition.trivial_comp_indices

    if num_workers > 1:
        per_comp_matches = _solve_ambiguous_components_parallel(
            decomposition.ambiguous_components,
            costs_arr,
            num_workers,
        )
        for comp, comp_matches in zip(decomposition.ambiguous_components, per_comp_matches, strict=True):
            while t_idx < n_trivial and trivial_comp_indices[t_idx] < comp.comp_index:
                matched_pairs.append((int(trivial_pairs[t_idx, 0]), int(trivial_pairs[t_idx, 1])))
                t_idx += 1
            matched_pairs.extend(comp_matches)
    else:
        for comp in decomposition.ambiguous_components:
            while t_idx < n_trivial and trivial_comp_indices[t_idx] < comp.comp_index:
                matched_pairs.append((int(trivial_pairs[t_idx, 0]), int(trivial_pairs[t_idx, 1])))
                t_idx += 1
            matched_pairs.extend(_solve_ambiguous_component(comp, costs_arr[comp.edge_indices]))

    while t_idx < n_trivial:
        matched_pairs.append((int(trivial_pairs[t_idx, 0]), int(trivial_pairs[t_idx, 1])))
        t_idx += 1

    if not matched_pairs:
        return np.empty((0, 2), dtype=np.int32)

    return np.array(matched_pairs, dtype=np.int32)


def solve_sparse_lap(
    rows: NDArray[np.int32],
    cols: NDArray[np.int32],
    costs: NDArray[np.float32],
    n_a: int,
    n_b: int,
) -> NDArray[np.int32]:
    """Solve minimum-cost bipartite assignment by decomposing into connected components.

    Uses exact fast-paths for 1-edge and star components and avoids redundant sparse
    matrix symmetrization. Produces mathematically identical results to
    ``solve_sparse_lap_reference``.

    Args:
        rows: Source node indices of candidate edges.
        cols: Target node indices of candidate edges.
        costs: Weights of candidate edges.
        n_a: Total count of source nodes.
        n_b: Total count of target nodes.

    Returns:
        (K, 2) array of optimal matched pairs [source_index, target_index].
    """
    if len(rows) == 0:
        return np.empty((0, 2), dtype=np.int32)

    decomposition = decompose_bipartite_graph(rows, cols, n_a, n_b)
    return solve_decomposed_lap(decomposition, costs)
