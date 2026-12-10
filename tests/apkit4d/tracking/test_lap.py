"""
Unit tests for sparse LAP bipartite assignment solver.

Note:
    I migth moce this inside a `lap` folder if the LAP solver grows into multiple files.
"""

import numpy as np

from apkit4d.tracking.lap import (
    PARALLEL_MIN_COMPONENTS,
    SPARSE_LAP_THRESHOLD,
    UNMATCHED_COST,
    _resolve_lap_workers,
    decompose_bipartite_graph,
    solve_decomposed_lap,
    solve_sparse_lap,
    solve_sparse_lap_reference,
)


class TestSolveSparseLAP:
    def test_solve_sparse_lap_empty(self) -> None:
        """
        Verify solver with zero candidate edges.
        """
        rows = np.empty(0, dtype=np.int32)
        cols = np.empty(0, dtype=np.int32)
        costs = np.empty(0, dtype=np.float32)

        res = solve_sparse_lap(rows, cols, costs, n_a=5, n_b=5)
        assert res.shape == (0, 2)

    def test_solve_sparse_lap_trivial_single_edge(self) -> None:
        """
        Verify solver works on trivial 1-to-1 components.

        We only have 0 -> 0 and 1 -> 1 edges, so the solver should return both pairs.
        """
        rows = np.array([0, 1], dtype=np.int32)
        cols = np.array([0, 1], dtype=np.int32)
        costs = np.array([2.5, 3.0], dtype=np.float32)

        res = solve_sparse_lap(rows, cols, costs, n_a=2, n_b=2)
        assert res.shape == (2, 2)
        pairs = {tuple(p) for p in res.tolist()}
        assert pairs == {(0, 0), (1, 1)}

    def test_solve_sparse_lap_ambiguous_competition(self) -> None:
        """
        Verify solver when two tracks compete for the same detection.

        Track 0 and Track 1 both compete for detection 0 and detection 1
        Costs:
          0 -> 0: cost 1.0, 0 -> 1: cost 5.0
          1 -> 0: cost 2.0, 1 -> 1: cost 2.5
        Optimal matching:
          0 -> 0 (cost 1.0) + 1 -> 1 (cost 2.5) = total 3.5
        Non-optimal:
          0 -> 1 (5.0) + 1 -> 0 (2.0) = total 7.0
        """
        rows = np.array([0, 0, 1, 1], dtype=np.int32)
        cols = np.array([0, 1, 0, 1], dtype=np.int32)
        costs = np.array([1.0, 5.0, 2.0, 2.5], dtype=np.float32)

        res = solve_sparse_lap(rows, cols, costs, n_a=2, n_b=2)
        pairs = {tuple(p) for p in res.tolist()}
        assert pairs == {(0, 0), (1, 1)}

    def test_solve_sparse_lap_unmatched_due_to_cost(self) -> None:
        """
        Verify that edges above UNMATCHED_COST are not assigned.

        In single edge component, it directly pairs since len(unique_rows)==1 and len(unique_cols)==1,
        but in a component with multiple identical choices we have ambiguity.
        Basically we have a single detect to match to 2 detects that have teh same cost.
        Since no one is better than the otehr we'0re not able to match any.
        """
        rows = np.array([0, 0], dtype=np.int32)
        cols = np.array([0, 1], dtype=np.int32)
        costs = np.array([1e15, 1e15], dtype=np.float32)

        res = solve_sparse_lap(rows, cols, costs, n_a=1, n_b=2)
        assert len(res) == 0

    def test_solve_sparse_lap_star_components_exact_parity(self) -> None:
        """Verify 1-to-M and M-to-1 star fast-paths match reference including ties and high costs."""
        # Comp A (trivial 1-edge): 0 -> 0
        # Comp B (1-to-3 star): 1 -> {1, 2, 3} with tie at cols 2 and 3
        # Comp C (3-to-1 star): {2, 3, 4} -> 4
        # Comp D (2-to-1 star all >= UNMATCHED_COST): {5, 6} -> 5
        rows = np.array([0, 1, 1, 1, 2, 3, 4, 5, 6], dtype=np.int32)
        cols = np.array([0, 1, 2, 3, 4, 4, 4, 5, 5], dtype=np.int32)
        costs = np.array(
            [1.0, 5.0, 2.0, 2.0, 4.0, 1.5, 3.0, UNMATCHED_COST, UNMATCHED_COST * 2.0],
            dtype=np.float32,
        )

        ref = solve_sparse_lap_reference(rows, cols, costs, n_a=7, n_b=6)
        opt = solve_sparse_lap(rows, cols, costs, n_a=7, n_b=6)
        np.testing.assert_array_equal(opt, ref)

    def test_decompose_and_reuse_matches_reference_on_random_graphs(self) -> None:
        """Verify graph decomposition reuse matches reference across multiple cost draws."""
        rng = np.random.default_rng(42)
        n_a, n_b = 40, 45
        edge_set: set[tuple[int, int]] = set()
        for _ in range(70):
            edge_set.add((int(rng.integers(0, n_a)), int(rng.integers(0, n_b))))
        edges = sorted(edge_set)
        rows = np.array([e[0] for e in edges], dtype=np.int32)
        cols = np.array([e[1] for e in edges], dtype=np.int32)

        decomp = decompose_bipartite_graph(rows, cols, n_a, n_b)
        for _ in range(10):
            costs = rng.uniform(0.1, 100.0, size=len(rows)).astype(np.float32)
            ref = solve_sparse_lap_reference(rows, cols, costs, n_a, n_b)
            opt = solve_decomposed_lap(decomp, costs)
            np.testing.assert_array_equal(opt, ref)

    def test_sparse_csr_exact_parity_square_and_rectangular(self) -> None:
        """Verify augmented sparse CSR path (> SPARSE_LAP_THRESHOLD) matches dense reference."""
        rng = np.random.default_rng(123)
        for n_a, n_b in ((90, 90), (85, 110), (110, 85)):
            assert max(n_a, n_b) > SPARSE_LAP_THRESHOLD
            # Build a single connected sparse backbone plus random cross-edges
            edge_set: set[tuple[int, int]] = set()
            n_min = min(n_a, n_b)
            for i in range(n_min):
                edge_set.add((i, i))
                if i + 1 < n_b:
                    edge_set.add((i, i + 1))
                if i + 1 < n_a:
                    edge_set.add((i + 1, i))
            for _ in range(2 * max(n_a, n_b)):
                edge_set.add((int(rng.integers(0, n_a)), int(rng.integers(0, n_b))))

            edges = sorted(edge_set)
            rows = np.array([e[0] for e in edges], dtype=np.int32)
            cols = np.array([e[1] for e in edges], dtype=np.int32)
            costs = rng.uniform(0.0, 50.0, size=len(edges)).astype(np.float32)
            costs[0] = 0.0  # Explicitly test exact zero-weight edge preservation

            ref = solve_sparse_lap_reference(rows, cols, costs, n_a, n_b)
            opt = solve_sparse_lap(rows, cols, costs, n_a, n_b)
            np.testing.assert_array_equal(opt, ref)

    def test_sparse_csr_duplicate_edges_negative_and_unmatched_costs(self) -> None:
        """Verify sparse CSR handles duplicate edges (last-write-wins), negatives, and UNMATCHED_COST."""
        n = SPARSE_LAP_THRESHOLD + 12
        # Connected chain of n nodes with a few duplicate edges and high-cost edges
        rows_list = list(range(n)) + list(range(n - 1)) + [0, 5, 10]
        cols_list = list(range(n)) + list(range(1, n)) + [0, 6, 10]
        costs_list = (
            [float(i % 7) - 2.0 for i in range(n)]
            + [10.0 + float(i % 5) for i in range(n - 1)]
            + [-5.0, 0.25, UNMATCHED_COST]  # Overwrite (0,0), (5,6), and disable (10,10)
        )
        rows = np.array(rows_list, dtype=np.int32)
        cols = np.array(cols_list, dtype=np.int32)
        costs = np.array(costs_list, dtype=np.float32)

        ref = solve_sparse_lap_reference(rows, cols, costs, n, n)
        opt = solve_sparse_lap(rows, cols, costs, n, n)
        np.testing.assert_array_equal(opt, ref)

        # All-unmatched large component must return empty matches
        high_costs = np.full(len(rows), UNMATCHED_COST * 2.0, dtype=np.float32)
        assert len(solve_sparse_lap(rows, cols, high_costs, n, n)) == 0

    def test_parallel_many_small_components_matches_sequential_and_reference(self) -> None:
        """Verify chunked ThreadPoolExecutor solving matches sequential and reference bit-for-bit."""
        rng = np.random.default_rng(99)
        n_ambig = PARALLEL_MIN_COMPONENTS + 60
        rows_list: list[int] = []
        cols_list: list[int] = []
        costs_list: list[float] = []

        r_off = 0
        c_off = 0
        for comp_idx in range(n_ambig):
            if comp_idx % 5 == 0:
                # Interleave a trivial 1-to-1 component to verify merge ordering
                rows_list.append(r_off)
                cols_list.append(c_off)
                costs_list.append(float(rng.uniform(0.1, 5.0)))
                r_off += 1
                c_off += 1

            size = 2 if comp_idx % 2 == 0 else 3
            for dr in range(size):
                for dc in range(size):
                    rows_list.append(r_off + dr)
                    cols_list.append(c_off + dc)
                    costs_list.append(float(rng.uniform(0.1, 50.0)))
            r_off += size
            c_off += size

        rows = np.array(rows_list, dtype=np.int32)
        cols = np.array(cols_list, dtype=np.int32)
        costs = np.array(costs_list, dtype=np.float32)
        decomp = decompose_bipartite_graph(rows, cols, r_off, c_off)

        assert _resolve_lap_workers(decomp.ambiguous_components, max_workers=1) == 1
        ref = solve_sparse_lap_reference(rows, cols, costs, r_off, c_off)
        seq = solve_decomposed_lap(decomp, costs, max_workers=1)
        par = solve_decomposed_lap(decomp, costs, max_workers=4)

        np.testing.assert_array_equal(seq, ref)
        np.testing.assert_array_equal(par, ref)

    def test_parallel_multiple_heavy_sparse_components_matches_sequential_and_reference(self) -> None:
        """Verify parallel dispatch across multiple heavy (> SPARSE_LAP_THRESHOLD) components."""
        rng = np.random.default_rng(314)
        rows_list: list[int] = []
        cols_list: list[int] = []
        costs_list: list[float] = []

        r_off = 0
        c_off = 0
        # Interleave 3 heavy sparse components with trivial and 2x2 components
        for nr, nc in ((70, 70), (75, 70), (70, 75)):
            # Trivial component
            rows_list.append(r_off)
            cols_list.append(c_off)
            costs_list.append(1.25)
            r_off += 1
            c_off += 1

            # Heavy sparse connected component
            edge_set: set[tuple[int, int]] = set()
            n_min = min(nr, nc)
            for i in range(n_min):
                edge_set.add((i, i))
                if i + 1 < nc:
                    edge_set.add((i, i + 1))
                if i + 1 < nr:
                    edge_set.add((i + 1, i))
            for _ in range(2 * max(nr, nc)):
                edge_set.add((int(rng.integers(0, nr)), int(rng.integers(0, nc))))
            for dr, dc in sorted(edge_set):
                rows_list.append(r_off + dr)
                cols_list.append(c_off + dc)
                costs_list.append(float(rng.uniform(0.1, 40.0)))
            r_off += nr
            c_off += nc

            # Small 2x2 component
            for dr in range(2):
                for dc in range(2):
                    rows_list.append(r_off + dr)
                    cols_list.append(c_off + dc)
                    costs_list.append(float(rng.uniform(0.1, 20.0)))
            r_off += 2
            c_off += 2

        rows = np.array(rows_list, dtype=np.int32)
        cols = np.array(cols_list, dtype=np.int32)
        costs = np.array(costs_list, dtype=np.float32)
        decomp = decompose_bipartite_graph(rows, cols, r_off, c_off)

        ref = solve_sparse_lap_reference(rows, cols, costs, r_off, c_off)
        seq = solve_decomposed_lap(decomp, costs, max_workers=1)
        par = solve_decomposed_lap(decomp, costs, max_workers=4)

        np.testing.assert_array_equal(seq, ref)
        np.testing.assert_array_equal(par, ref)
