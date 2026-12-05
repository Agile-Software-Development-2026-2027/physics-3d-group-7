"""Scientific parity metrics and acceptance-gate evaluators for apkit4d benchmarks.

Implements the three parity comparators defined in Plan 01:
1. Voxel-level 3D volume comparison (:func:`compare_volumes`).
2. Per-frame 1-to-1 optimal 3D blob matching (:func:`compare_blobs`).
3. Trajectory-level comparison with segment Jaccard, ARI, NMI, KS-test, motility deltas,
   and reliability rank correlation (:func:`compare_tracks`).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from scipy.stats import ks_2samp, spearmanr
from skimage.metrics import structural_similarity

from apkit4d.analysis.metrics import compute_track_statistics
from apkit4d.benchmarks.datasets import DEFAULT_VOXEL_UM

logger = logging.getLogger(__name__)


class ParityTier(StrEnum):
    """Formal scientific parity tiers from Plan 01."""

    TIER_1_EXACT = "tier_1_exact"
    TIER_2_APPROXIMATE = "tier_2_approximate"
    TIER_3_DISTINCT = "tier_3_distinct"


@dataclass(frozen=True)
class ParityVerdict:
    """Pass/fail acceptance verdict against a specific parity tier.

    Attributes:
        passed: True if all tier gates were satisfied.
        tier: Parity tier evaluated.
        failures: Human-readable descriptions of any failed gate conditions.
    """

    passed: bool
    tier: ParityTier
    failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "tier": self.tier.value,
            "failures": list(self.failures),
        }


# ---------------------------------------------------------------------------
# 1. Voxel-Level Volume Comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VolumeParityMetrics:
    """Voxel-level comparison metrics between a reference and candidate 3D volume."""

    max_abs_err: float
    p99_abs_err: float
    rmse: float
    ssim_3d: float
    zero_fraction_delta: float
    nan_inf_count: int
    allclose_tier1: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


def _compute_slice_ssim(ref_slice: NDArray[np.float64], cand_slice: NDArray[np.float64]) -> float:
    """Compute 2D SSIM on a single Z-slice with safe handling for constant or tiny slices."""
    min_dim = min(ref_slice.shape[0], ref_slice.shape[1])
    if np.array_equal(ref_slice, cand_slice):
        return 1.0
    if min_dim < 3:
        return float(1.0 - np.sqrt(np.mean((ref_slice - cand_slice) ** 2)))

    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    data_range = float(
        max(
            float(np.max(ref_slice)) - float(np.min(ref_slice)),
            float(np.max(cand_slice)) - float(np.min(cand_slice)),
        )
    )
    if data_range <= 0.0:
        return 1.0 if np.allclose(ref_slice, cand_slice) else 0.0

    val = structural_similarity(ref_slice, cand_slice, win_size=win_size, data_range=data_range)
    return float(val)


def compare_volumes(
    reference: NDArray[Any],
    candidate: NDArray[Any],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> VolumeParityMetrics:
    """Compare two 3D volumes voxel-by-voxel.

    Args:
        reference: Golden reference 3D array ``(Z, Y, X)``.
        candidate: Candidate 3D array with identical shape.
        rtol: Relative tolerance for Tier 1 ``allclose`` check.
        atol: Absolute tolerance for Tier 1 ``allclose`` check.

    Returns:
        ``VolumeParityMetrics`` summarizing error bounds, slice-averaged SSIM,
        zero-fraction shift, and non-finite voxel count.

    Raises:
        ValueError: If array shapes differ or dimensionality is not 3D.
    """
    ref_arr = np.asarray(reference, dtype=np.float64)
    cand_arr = np.asarray(candidate, dtype=np.float64)

    if ref_arr.shape != cand_arr.shape:
        raise ValueError(f"Volume shape mismatch: reference={ref_arr.shape}, candidate={cand_arr.shape}")
    if ref_arr.ndim != 3:
        raise ValueError(f"Expected 3D volumes (Z, Y, X), got ndim={ref_arr.ndim}")

    cand_nonfinite = int(np.count_nonzero(~np.isfinite(cand_arr)))
    ref_nonfinite = int(np.count_nonzero(~np.isfinite(ref_arr)))
    nan_inf_count = cand_nonfinite + ref_nonfinite

    if ref_arr.size == 0:
        return VolumeParityMetrics(
            max_abs_err=0.0,
            p99_abs_err=0.0,
            rmse=0.0,
            ssim_3d=1.0,
            zero_fraction_delta=0.0,
            nan_inf_count=nan_inf_count,
            allclose_tier1=(nan_inf_count == 0),
        )

    if nan_inf_count > 0:
        finite_mask = np.isfinite(ref_arr) & np.isfinite(cand_arr)
        if np.any(finite_mask):
            abs_diff = np.abs(cand_arr[finite_mask] - ref_arr[finite_mask])
            max_abs_err = float(np.max(abs_diff))
            p99_abs_err = float(np.percentile(abs_diff, 99.0))
            rmse = float(np.sqrt(np.mean(abs_diff * abs_diff)))
        else:
            max_abs_err = float("inf")
            p99_abs_err = float("inf")
            rmse = float("inf")
        ssim_3d = float("nan")
        allclose_tier1 = False
    else:
        abs_diff = np.abs(cand_arr - ref_arr)
        max_abs_err = float(np.max(abs_diff))
        p99_abs_err = float(np.percentile(abs_diff, 99.0))
        rmse = float(np.sqrt(np.mean(abs_diff * abs_diff)))
        slice_ssims = [_compute_slice_ssim(ref_arr[z], cand_arr[z]) for z in range(ref_arr.shape[0])]
        ssim_3d = float(np.mean(slice_ssims))
        allclose_tier1 = bool(max_abs_err <= 1e-5 and np.allclose(ref_arr, cand_arr, rtol=rtol, atol=atol))

    ref_zero_frac = float(np.mean(ref_arr == 0.0))
    cand_zero_frac = float(np.mean(cand_arr == 0.0))
    zero_fraction_delta = abs(cand_zero_frac - ref_zero_frac)

    return VolumeParityMetrics(
        max_abs_err=max_abs_err,
        p99_abs_err=p99_abs_err,
        rmse=rmse,
        ssim_3d=ssim_3d,
        zero_fraction_delta=zero_fraction_delta,
        nan_inf_count=nan_inf_count,
        allclose_tier1=allclose_tier1,
    )


def evaluate_volume_parity(
    metrics: VolumeParityMetrics,
    tier: ParityTier = ParityTier.TIER_1_EXACT,
) -> ParityVerdict:
    """Evaluate ``VolumeParityMetrics`` against the specified parity tier gates."""
    failures: list[str] = []
    if metrics.nan_inf_count > 0:
        failures.append(f"nan_inf_count={metrics.nan_inf_count} (expected 0)")

    if tier == ParityTier.TIER_1_EXACT:
        if not metrics.allclose_tier1:
            failures.append(
                f"max_abs_err={metrics.max_abs_err:.3e} failed Tier 1 exact tolerance (<= 1e-5 / allclose)"
            )
    elif tier == ParityTier.TIER_2_APPROXIMATE and (
        not np.isfinite(metrics.ssim_3d) or metrics.ssim_3d < 0.98
    ):
        failures.append(f"ssim_3d={metrics.ssim_3d:.4f} < 0.98")

    return ParityVerdict(passed=(len(failures) == 0), tier=tier, failures=tuple(failures))


# ---------------------------------------------------------------------------
# 2. 3D Blob Matching Comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlobParityMetrics:
    """Per-frame 1-to-1 optimal blob matching metrics between reference and candidate detections."""

    n_ref: int
    n_cand: int
    n_matched: int
    precision: float
    recall: float
    f1: float
    centroid_err_xy_um_median: float
    centroid_err_xy_um_p95: float
    centroid_err_xy_um_max: float
    centroid_err_xy_vox_rmse: float
    centroid_err_z_um_median: float
    centroid_err_z_um_p95: float
    centroid_err_z_um_max: float
    centroid_err_z_vox_rmse: float
    centroid_err_vox_p99: float
    n_voxels_abs_diff_p99: float
    volume_rel_err_median: float
    volume_r2: float
    intensity_r2: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


def _r2_score(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute coefficient of determination R^2 without external sklearn dependency."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) == 0:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _match_frame_points(
    ref_zyx_um: NDArray[np.float64],
    cand_zyx_um: NDArray[np.float64],
    gate_z_um: float,
    gate_xy_um: float,
) -> list[tuple[int, int]]:
    """Find optimal 1-to-1 matches within an anisotropy-scaled ellipsoid gate.

    Uses a ``cKDTree`` sparse distance matrix decomposed into connected components
    followed by exact ``linear_sum_assignment`` per component.
    """
    n_ref = len(ref_zyx_um)
    n_cand = len(cand_zyx_um)
    if n_ref == 0 or n_cand == 0:
        return []

    scales = np.array([gate_z_um, gate_xy_um, gate_xy_um], dtype=np.float64)
    ref_scaled = ref_zyx_um / scales[None, :]
    cand_scaled = cand_zyx_um / scales[None, :]

    ref_tree = KDTree(ref_scaled)
    cand_tree = KDTree(cand_scaled)
    dist_mat = ref_tree.sparse_distance_matrix(cand_tree, max_distance=1.0, output_type="coo_matrix")
    if dist_mat.nnz == 0:
        return []

    # Build bipartite adjacency to decompose into independent connected components
    rows_adj = np.concatenate([dist_mat.row, n_ref + dist_mat.col])
    cols_adj = np.concatenate([n_ref + dist_mat.col, dist_mat.row])
    data_adj = np.ones(len(rows_adj), dtype=np.int8)
    adj = coo_matrix((data_adj, (rows_adj, cols_adj)), shape=(n_ref + n_cand, n_ref + n_cand))
    n_comp, comp_labels = connected_components(adj, directed=False)

    # Index edges by component
    edge_comp = comp_labels[dist_mat.row]
    comp_edges: dict[int, list[tuple[int, int, float]]] = {}
    for r, c, d, cid in zip(dist_mat.row, dist_mat.col, dist_mat.data, edge_comp, strict=True):
        comp_edges.setdefault(int(cid), []).append((int(r), int(c), float(d)))

    matches: list[tuple[int, int]] = []
    large_cost = 1e6
    for _cid, edges in comp_edges.items():
        if len(edges) == 1:
            r, c, _d = edges[0]
            matches.append((r, c))
            continue

        ref_nodes = sorted({r for r, _c, _d in edges})
        cand_nodes = sorted({c for _r, c, _d in edges})
        ref_idx_map = {node: idx for idx, node in enumerate(ref_nodes)}
        cand_idx_map = {node: idx for idx, node in enumerate(cand_nodes)}

        cost = np.full((len(ref_nodes), len(cand_nodes)), large_cost, dtype=np.float64)
        for r, c, d in edges:
            cost[ref_idx_map[r], cand_idx_map[c]] = d

        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind, strict=True):
            if cost[ri, ci] <= 1.0 + 1e-12:
                matches.append((ref_nodes[int(ri)], cand_nodes[int(ci)]))

    return matches


def compare_blobs(
    ref_blobs: pd.DataFrame,
    cand_blobs: pd.DataFrame,
    *,
    diameter_xy_um: float = 15.0,
    diameter_z_um: float = 70.0,
    voxel_um: tuple[float, float, float] = DEFAULT_VOXEL_UM,
) -> BlobParityMetrics:
    """Compare reference and candidate 3D blob detection tables per frame.

    Matches blobs 1-to-1 per frame using anisotropy-scaled ellipsoid gating
    (``0.5 * diameter_xy_um`` laterally, ``0.5 * diameter_z_um`` axially).

    Args:
        ref_blobs: Reference detections DataFrame containing ``z_um``, ``y_um``, ``x_um``.
        cand_blobs: Candidate detections DataFrame containing ``z_um``, ``y_um``, ``x_um``.
        diameter_xy_um: Nominal lateral blob diameter used for the match gate.
        diameter_z_um: Nominal axial blob diameter used for the match gate.
        voxel_um: Physical voxel spacing ``(z, y, x)`` in micrometers for voxel-unit errors.

    Returns:
        ``BlobParityMetrics`` with detection F1, centroid errors, volume, and intensity parity.
    """
    n_ref = len(ref_blobs)
    n_cand = len(cand_blobs)
    if n_ref == 0 and n_cand == 0:
        return BlobParityMetrics(
            n_ref=0,
            n_cand=0,
            n_matched=0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            centroid_err_xy_um_median=0.0,
            centroid_err_xy_um_p95=0.0,
            centroid_err_xy_um_max=0.0,
            centroid_err_xy_vox_rmse=0.0,
            centroid_err_z_um_median=0.0,
            centroid_err_z_um_p95=0.0,
            centroid_err_z_um_max=0.0,
            centroid_err_z_vox_rmse=0.0,
            centroid_err_vox_p99=0.0,
            n_voxels_abs_diff_p99=0.0,
            volume_rel_err_median=0.0,
            volume_r2=1.0,
            intensity_r2=1.0,
        )

    if n_ref == 0 or n_cand == 0:
        return BlobParityMetrics(
            n_ref=n_ref,
            n_cand=n_cand,
            n_matched=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            centroid_err_xy_um_median=float("nan"),
            centroid_err_xy_um_p95=float("nan"),
            centroid_err_xy_um_max=float("nan"),
            centroid_err_xy_vox_rmse=float("nan"),
            centroid_err_z_um_median=float("nan"),
            centroid_err_z_um_p95=float("nan"),
            centroid_err_z_um_max=float("nan"),
            centroid_err_z_vox_rmse=float("nan"),
            centroid_err_vox_p99=float("nan"),
            n_voxels_abs_diff_p99=float("nan"),
            volume_rel_err_median=float("nan"),
            volume_r2=float("nan"),
            intensity_r2=float("nan"),
        )

    gate_z_um = 0.5 * diameter_z_um
    gate_xy_um = 0.5 * diameter_xy_um
    vz, vy, vx = voxel_um

    ref_df = ref_blobs.reset_index(drop=True)
    cand_df = cand_blobs.reset_index(drop=True)
    has_frame = "frame" in ref_df.columns and "frame" in cand_df.columns

    matched_ref_indices: list[int] = []
    matched_cand_indices: list[int] = []

    if has_frame:
        ref_groups = {int(grp["frame"].iloc[0]): grp for _, grp in ref_df.groupby("frame", sort=False)}
        cand_groups = {int(grp["frame"].iloc[0]): grp for _, grp in cand_df.groupby("frame", sort=False)}
        shared_frames = sorted(set(ref_groups.keys()) & set(cand_groups.keys()))
        for frame_id in shared_frames:
            rg = ref_groups[frame_id]
            cg = cand_groups[frame_id]
            pairs = _match_frame_points(
                rg[["z_um", "y_um", "x_um"]].to_numpy(dtype=np.float64),
                cg[["z_um", "y_um", "x_um"]].to_numpy(dtype=np.float64),
                gate_z_um=gate_z_um,
                gate_xy_um=gate_xy_um,
            )
            r_idx_arr = rg.index.to_numpy()
            c_idx_arr = cg.index.to_numpy()
            for ri, ci in pairs:
                matched_ref_indices.append(int(r_idx_arr[ri]))
                matched_cand_indices.append(int(c_idx_arr[ci]))
    else:
        pairs = _match_frame_points(
            ref_df[["z_um", "y_um", "x_um"]].to_numpy(dtype=np.float64),
            cand_df[["z_um", "y_um", "x_um"]].to_numpy(dtype=np.float64),
            gate_z_um=gate_z_um,
            gate_xy_um=gate_xy_um,
        )
        for ri, ci in pairs:
            matched_ref_indices.append(ri)
            matched_cand_indices.append(ci)

    n_matched = len(matched_ref_indices)
    precision = n_matched / float(n_cand)
    recall = n_matched / float(n_ref)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    if n_matched == 0:
        return BlobParityMetrics(
            n_ref=n_ref,
            n_cand=n_cand,
            n_matched=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            centroid_err_xy_um_median=float("nan"),
            centroid_err_xy_um_p95=float("nan"),
            centroid_err_xy_um_max=float("nan"),
            centroid_err_xy_vox_rmse=float("nan"),
            centroid_err_z_um_median=float("nan"),
            centroid_err_z_um_p95=float("nan"),
            centroid_err_z_um_max=float("nan"),
            centroid_err_z_vox_rmse=float("nan"),
            centroid_err_vox_p99=float("nan"),
            n_voxels_abs_diff_p99=float("nan"),
            volume_rel_err_median=float("nan"),
            volume_r2=float("nan"),
            intensity_r2=float("nan"),
        )

    m_ref = ref_df.iloc[matched_ref_indices]
    m_cand = cand_df.iloc[matched_cand_indices]

    dz_um = np.abs(m_cand["z_um"].to_numpy(dtype=np.float64) - m_ref["z_um"].to_numpy(dtype=np.float64))
    dy_um = m_cand["y_um"].to_numpy(dtype=np.float64) - m_ref["y_um"].to_numpy(dtype=np.float64)
    dx_um = m_cand["x_um"].to_numpy(dtype=np.float64) - m_ref["x_um"].to_numpy(dtype=np.float64)
    dxy_um = np.hypot(dy_um, dx_um)

    dz_vox = dz_um / vz
    dxy_vox = np.hypot(dy_um / vy, dx_um / vx)
    d3d_vox = np.sqrt(dz_vox * dz_vox + dxy_vox * dxy_vox)

    if "n_voxels" in m_ref.columns and "n_voxels" in m_cand.columns:
        nvox_diff = np.abs(
            m_cand["n_voxels"].to_numpy(dtype=np.float64) - m_ref["n_voxels"].to_numpy(dtype=np.float64)
        )
        n_voxels_abs_diff_p99 = float(np.percentile(nvox_diff, 99.0))
    else:
        n_voxels_abs_diff_p99 = float("nan")

    if "volume_um3" in m_ref.columns and "volume_um3" in m_cand.columns:
        v_ref = m_ref["volume_um3"].to_numpy(dtype=np.float64)
        v_cand = m_cand["volume_um3"].to_numpy(dtype=np.float64)
        rel_err = np.abs(v_cand - v_ref) / np.maximum(np.abs(v_ref), 1e-9)
        volume_rel_err_median = float(np.median(rel_err))
        volume_r2 = _r2_score(v_ref, v_cand)
    else:
        volume_rel_err_median = float("nan")
        volume_r2 = float("nan")

    intensity_col = None
    for candidate_col in ("mean_intensity", "max_intensity", "peak"):
        if candidate_col in m_ref.columns and candidate_col in m_cand.columns:
            intensity_col = candidate_col
            break

    if intensity_col is not None:
        intensity_r2 = _r2_score(
            m_ref[intensity_col].to_numpy(dtype=np.float64),
            m_cand[intensity_col].to_numpy(dtype=np.float64),
        )
    else:
        intensity_r2 = float("nan")

    return BlobParityMetrics(
        n_ref=n_ref,
        n_cand=n_cand,
        n_matched=n_matched,
        precision=precision,
        recall=recall,
        f1=f1,
        centroid_err_xy_um_median=float(np.median(dxy_um)),
        centroid_err_xy_um_p95=float(np.percentile(dxy_um, 95.0)),
        centroid_err_xy_um_max=float(np.max(dxy_um)),
        centroid_err_xy_vox_rmse=float(np.sqrt(np.mean(dxy_vox * dxy_vox))),
        centroid_err_z_um_median=float(np.median(dz_um)),
        centroid_err_z_um_p95=float(np.percentile(dz_um, 95.0)),
        centroid_err_z_um_max=float(np.max(dz_um)),
        centroid_err_z_vox_rmse=float(np.sqrt(np.mean(dz_vox * dz_vox))),
        centroid_err_vox_p99=float(np.percentile(d3d_vox, 99.0)),
        n_voxels_abs_diff_p99=n_voxels_abs_diff_p99,
        volume_rel_err_median=volume_rel_err_median,
        volume_r2=volume_r2,
        intensity_r2=intensity_r2,
    )


def evaluate_blob_parity(
    metrics: BlobParityMetrics,
    tier: ParityTier = ParityTier.TIER_1_EXACT,
) -> ParityVerdict:
    """Evaluate ``BlobParityMetrics`` against the specified parity tier gates."""
    failures: list[str] = []
    if tier == ParityTier.TIER_1_EXACT:
        if metrics.f1 < 0.999:
            failures.append(f"f1={metrics.f1:.5f} < 0.999")
        if metrics.n_matched > 0:
            if not np.isfinite(metrics.centroid_err_vox_p99) or metrics.centroid_err_vox_p99 >= 0.01:
                failures.append(f"centroid_err_vox_p99={metrics.centroid_err_vox_p99:.5f} >= 0.01 vox")
            if np.isfinite(metrics.n_voxels_abs_diff_p99) and metrics.n_voxels_abs_diff_p99 > 1.0:
                failures.append(f"n_voxels_abs_diff_p99={metrics.n_voxels_abs_diff_p99:.2f} > 1.0 vox")
    elif tier == ParityTier.TIER_2_APPROXIMATE:
        if metrics.f1 < 0.98:
            failures.append(f"f1={metrics.f1:.4f} < 0.98")
        if metrics.n_matched > 0:
            if not np.isfinite(metrics.centroid_err_xy_vox_rmse) or metrics.centroid_err_xy_vox_rmse > 0.25:
                failures.append(f"centroid_err_xy_vox_rmse={metrics.centroid_err_xy_vox_rmse:.4f} > 0.25 vox")
            if not np.isfinite(metrics.centroid_err_z_vox_rmse) or metrics.centroid_err_z_vox_rmse > 0.15:
                failures.append(f"centroid_err_z_vox_rmse={metrics.centroid_err_z_vox_rmse:.4f} > 0.15 vox")
            if np.isfinite(metrics.volume_r2) and metrics.volume_r2 < 0.98:
                failures.append(f"volume_r2={metrics.volume_r2:.4f} < 0.98")
            if np.isfinite(metrics.volume_rel_err_median) and metrics.volume_rel_err_median > 0.05:
                failures.append(f"volume_rel_err_median={metrics.volume_rel_err_median:.4f} > 0.05")

    return ParityVerdict(passed=(len(failures) == 0), tier=tier, failures=tuple(failures))


# ---------------------------------------------------------------------------
# 3. Trajectory Comparison (Pure NumPy/SciPy ARI, NMI, Segment Jaccard, KS)
# ---------------------------------------------------------------------------


def _contingency_counts(
    labels_true: NDArray[np.int64],
    labels_pred: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], int]:
    """Compute sparse contingency cell counts and marginal sums for two labelings."""
    n = len(labels_true)
    _, true_inv = np.unique(labels_true, return_inverse=True)
    _, pred_inv = np.unique(labels_pred, return_inverse=True)
    n_true = int(true_inv.max()) + 1
    n_pred = int(pred_inv.max()) + 1

    pair_keys = true_inv.astype(np.int64) * n_pred + pred_inv.astype(np.int64)
    _, cell_counts = np.unique(pair_keys, return_counts=True)
    row_sums = np.bincount(true_inv, minlength=n_true).astype(np.int64)
    col_sums = np.bincount(pred_inv, minlength=n_pred).astype(np.int64)
    return cell_counts.astype(np.int64), row_sums, col_sums, n


def adjusted_rand_index(
    labels_true: NDArray[Any],
    labels_pred: NDArray[Any],
) -> float:
    """Compute the Hubert-Arabie Adjusted Rand Index (ARI) in pure NumPy.

    Args:
        labels_true: Reference integer cluster/track labels.
        labels_pred: Candidate integer cluster/track labels of equal length.

    Returns:
        ARI score in ``[-1.0, 1.0]`` (1.0 indicates identical partition up to relabeling).

    Raises:
        ValueError: If input arrays have different lengths.
    """
    lt = np.asarray(labels_true, dtype=np.int64).ravel()
    lp = np.asarray(labels_pred, dtype=np.int64).ravel()
    if len(lt) != len(lp):
        raise ValueError(f"Label length mismatch: {len(lt)} vs {len(lp)}")
    if len(lt) <= 1:
        return 1.0

    cell_counts, row_sums, col_sums, n = _contingency_counts(lt, lp)
    if len(row_sums) == 1 and len(col_sums) == 1:
        return 1.0
    if len(row_sums) == n and len(col_sums) == n:
        return 1.0

    def _comb2(arr: NDArray[np.int64]) -> float:
        return float(np.sum(arr * (arr - 1) // 2, dtype=np.float64))

    sum_comb_c = _comb2(cell_counts)
    sum_comb_a = _comb2(row_sums)
    sum_comb_b = _comb2(col_sums)
    total_comb = float(n * (n - 1) // 2)

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) <= 1e-12:
        return 1.0 if abs(sum_comb_c - expected) <= 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def normalized_mutual_info(
    labels_true: NDArray[Any],
    labels_pred: NDArray[Any],
) -> float:
    """Compute arithmetic-mean Normalized Mutual Information (NMI) in pure NumPy.

    Args:
        labels_true: Reference integer cluster/track labels.
        labels_pred: Candidate integer cluster/track labels of equal length.

    Returns:
        NMI score in ``[0.0, 1.0]`` (1.0 indicates identical partition up to relabeling).

    Raises:
        ValueError: If input arrays have different lengths.
    """
    lt = np.asarray(labels_true, dtype=np.int64).ravel()
    lp = np.asarray(labels_pred, dtype=np.int64).ravel()
    if len(lt) != len(lp):
        raise ValueError(f"Label length mismatch: {len(lt)} vs {len(lp)}")
    if len(lt) <= 1:
        return 1.0

    n = len(lt)
    _, true_inv = np.unique(lt, return_inverse=True)
    _, pred_inv = np.unique(lp, return_inverse=True)
    n_true = int(true_inv.max()) + 1
    n_pred = int(pred_inv.max()) + 1
    if n_true == 1 and n_pred == 1:
        return 1.0

    row_sums = np.bincount(true_inv, minlength=n_true).astype(np.float64)
    col_sums = np.bincount(pred_inv, minlength=n_pred).astype(np.float64)
    h_true = -float(np.sum((row_sums / n) * np.log(row_sums / n)))
    h_pred = -float(np.sum((col_sums / n) * np.log(col_sums / n)))
    if h_true + h_pred <= 1e-12:
        return 1.0

    pair_keys = true_inv.astype(np.int64) * n_pred + pred_inv.astype(np.int64)
    uniq_keys, cell_counts = np.unique(pair_keys, return_counts=True)
    rows = uniq_keys // n_pred
    cols = uniq_keys % n_pred
    c_f = cell_counts.astype(np.float64)
    mi = float(np.sum((c_f / n) * np.log((c_f * n) / (row_sums[rows] * col_sums[cols]))))
    mi = max(0.0, mi)
    return float(2.0 * mi / (h_true + h_pred))


@dataclass(frozen=True)
class TrackParityMetrics:
    """Trajectory-level parity metrics between reference and candidate track tables."""

    n_ref_tracks: int
    n_cand_tracks: int
    n_ref_segments: int
    n_cand_segments: int
    n_matched_segments: int
    segment_exact_match_rate: float
    segment_jaccard: float
    ari: float
    nmi: float
    track_length_ks_stat: float
    track_length_ks_pvalue: float
    median_step_rel_delta: float
    median_net_disp_rel_delta: float
    reliability_spearman_rho: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


def _assign_blob_uids_by_label(
    ref_tracks: pd.DataFrame,
    cand_tracks: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign shared integer ``_blob_uid`` keys using ``(frame, label)`` pairs."""
    ref_copy = ref_tracks.copy()
    cand_copy = cand_tracks.copy()

    ref_keys = list(
        zip(
            ref_copy["frame"].astype(np.int64).tolist(),
            ref_copy["label"].astype(np.int64).tolist(),
            strict=True,
        )
    )
    cand_keys = list(
        zip(
            cand_copy["frame"].astype(np.int64).tolist(),
            cand_copy["label"].astype(np.int64).tolist(),
            strict=True,
        )
    )
    key_to_uid: dict[tuple[int, int], int] = {}
    for key in ref_keys:
        if key not in key_to_uid:
            key_to_uid[key] = len(key_to_uid)
    for key in cand_keys:
        if key not in key_to_uid:
            key_to_uid[key] = len(key_to_uid)

    ref_copy["_blob_uid"] = [key_to_uid[k] for k in ref_keys]
    cand_copy["_blob_uid"] = [key_to_uid[k] for k in cand_keys]
    return ref_copy, cand_copy


def _assign_blob_uids_spatial(
    ref_tracks: pd.DataFrame,
    cand_tracks: pd.DataFrame,
    *,
    diameter_xy_um: float,
    diameter_z_um: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign shared ``_blob_uid`` keys by per-frame 1-to-1 spatial matching."""
    ref_copy = ref_tracks.reset_index(drop=True).copy()
    cand_copy = cand_tracks.reset_index(drop=True).copy()

    ref_uids = np.arange(len(ref_copy), dtype=np.int64)
    cand_uids = np.full(len(cand_copy), -1, dtype=np.int64)

    ref_groups = {int(grp["frame"].iloc[0]): grp for _, grp in ref_copy.groupby("frame", sort=False)}
    cand_groups = {int(grp["frame"].iloc[0]): grp for _, grp in cand_copy.groupby("frame", sort=False)}
    gate_z = 0.5 * diameter_z_um
    gate_xy = 0.5 * diameter_xy_um

    for frame_id in sorted(set(ref_groups.keys()) & set(cand_groups.keys())):
        rg = ref_groups[frame_id]
        cg = cand_groups[frame_id]
        pairs = _match_frame_points(
            rg[["z_um", "y_um", "x_um"]].to_numpy(dtype=np.float64),
            cg[["z_um", "y_um", "x_um"]].to_numpy(dtype=np.float64),
            gate_z_um=gate_z,
            gate_xy_um=gate_xy,
        )
        r_idx = rg.index.to_numpy()
        c_idx = cg.index.to_numpy()
        for ri, ci in pairs:
            cand_uids[int(c_idx[ci])] = ref_uids[int(r_idx[ri])]

    unmatched = cand_uids < 0
    n_unmatched = int(np.count_nonzero(unmatched))
    if n_unmatched > 0:
        cand_uids[unmatched] = np.arange(len(ref_copy), len(ref_copy) + n_unmatched, dtype=np.int64)

    ref_copy["_blob_uid"] = ref_uids
    cand_copy["_blob_uid"] = cand_uids
    return ref_copy, cand_copy


def _extract_directed_segments(tracks_with_uid: pd.DataFrame) -> set[tuple[int, int]]:
    """Extract consecutive directed ``(u_uid, v_uid)`` track segments sorted by frame."""
    segments: set[tuple[int, int]] = set()
    ordered = tracks_with_uid.sort_values(["track_id", "frame"])
    for _tid, grp in ordered.groupby("track_id", sort=False):
        uids = grp["_blob_uid"].to_numpy(dtype=np.int64)
        for idx in range(len(uids) - 1):
            segments.add((int(uids[idx]), int(uids[idx + 1])))
    return segments


def _relative_delta(ref_val: float, cand_val: float) -> float:
    """Compute signed relative delta ``(cand - ref) / max(|ref|, eps)``."""
    if not np.isfinite(ref_val) or not np.isfinite(cand_val):
        return float("nan")
    if abs(ref_val) <= 1e-12:
        return 0.0 if abs(cand_val) <= 1e-12 else float("inf")
    return float((cand_val - ref_val) / abs(ref_val))


def compare_tracks(
    ref_tracks: pd.DataFrame,
    cand_tracks: pd.DataFrame,
    *,
    match_by: Literal["label", "spatial"] = "label",
    diameter_xy_um: float = 15.0,
    diameter_z_um: float = 70.0,
) -> TrackParityMetrics:
    """Compare reference and candidate trajectory tables.

    Args:
        ref_tracks: Reference tracks DataFrame with ``track_id``, ``frame``, ``z_um``, ``y_um``, ``x_um``.
        cand_tracks: Candidate tracks DataFrame with matching schema.
        match_by: ``"label"`` to align shared detections via ``(frame, label)`` (default for
            tracking-only parity), or ``"spatial"`` to align detections via 1-to-1 spatial
            matching (for downstream detection+tracking parity).
        diameter_xy_um: Lateral diameter for spatial gating when ``match_by == "spatial"``.
        diameter_z_um: Axial diameter for spatial gating when ``match_by == "spatial"``.

    Returns:
        ``TrackParityMetrics`` with segment Jaccard, ARI, NMI, track-length KS-test,
        motility relative deltas, and optional reliability Spearman correlation.
    """
    n_ref_tracks = int(ref_tracks["track_id"].nunique()) if not ref_tracks.empty else 0
    n_cand_tracks = int(cand_tracks["track_id"].nunique()) if not cand_tracks.empty else 0

    if ref_tracks.empty and cand_tracks.empty:
        return TrackParityMetrics(
            n_ref_tracks=0,
            n_cand_tracks=0,
            n_ref_segments=0,
            n_cand_segments=0,
            n_matched_segments=0,
            segment_exact_match_rate=1.0,
            segment_jaccard=1.0,
            ari=1.0,
            nmi=1.0,
            track_length_ks_stat=0.0,
            track_length_ks_pvalue=1.0,
            median_step_rel_delta=0.0,
            median_net_disp_rel_delta=0.0,
            reliability_spearman_rho=None,
        )

    if ref_tracks.empty or cand_tracks.empty:
        return TrackParityMetrics(
            n_ref_tracks=n_ref_tracks,
            n_cand_tracks=n_cand_tracks,
            n_ref_segments=0 if ref_tracks.empty else len(ref_tracks) - n_ref_tracks,
            n_cand_segments=0 if cand_tracks.empty else len(cand_tracks) - n_cand_tracks,
            n_matched_segments=0,
            segment_exact_match_rate=0.0,
            segment_jaccard=0.0,
            ari=0.0,
            nmi=0.0,
            track_length_ks_stat=1.0,
            track_length_ks_pvalue=0.0,
            median_step_rel_delta=float("nan"),
            median_net_disp_rel_delta=float("nan"),
            reliability_spearman_rho=None,
        )

    if match_by == "label" and "label" in ref_tracks.columns and "label" in cand_tracks.columns:
        ref_u, cand_u = _assign_blob_uids_by_label(ref_tracks, cand_tracks)
    else:
        ref_u, cand_u = _assign_blob_uids_spatial(
            ref_tracks,
            cand_tracks,
            diameter_xy_um=diameter_xy_um,
            diameter_z_um=diameter_z_um,
        )

    ref_edges = _extract_directed_segments(ref_u)
    cand_edges = _extract_directed_segments(cand_u)
    matched_edges = ref_edges & cand_edges
    union_edges = ref_edges | cand_edges

    n_ref_seg = len(ref_edges)
    n_cand_seg = len(cand_edges)
    n_matched_seg = len(matched_edges)
    seg_exact_rate = (
        (n_matched_seg / float(n_ref_seg)) if n_ref_seg > 0 else (1.0 if n_cand_seg == 0 else 0.0)
    )
    seg_jaccard = (n_matched_seg / float(len(union_edges))) if len(union_edges) > 0 else 1.0

    # Partition agreement (ARI & NMI) over all blobs present in either table
    all_uids = sorted(
        set(ref_u["_blob_uid"].astype(np.int64).tolist()) | set(cand_u["_blob_uid"].astype(np.int64).tolist())
    )
    ref_tid_map = dict(
        zip(
            ref_u["_blob_uid"].astype(np.int64).tolist(),
            ref_u["track_id"].astype(np.int64).tolist(),
            strict=True,
        )
    )
    cand_tid_map = dict(
        zip(
            cand_u["_blob_uid"].astype(np.int64).tolist(),
            cand_u["track_id"].astype(np.int64).tolist(),
            strict=True,
        )
    )
    # Blobs absent from one table receive unique singleton IDs so drops penalize ARI/NMI
    ref_labels = np.empty(len(all_uids), dtype=np.int64)
    cand_labels = np.empty(len(all_uids), dtype=np.int64)
    next_ref_single = -1
    next_cand_single = -1
    for idx, uid in enumerate(all_uids):
        if uid in ref_tid_map:
            ref_labels[idx] = ref_tid_map[uid]
        else:
            ref_labels[idx] = next_ref_single
            next_ref_single -= 1
        if uid in cand_tid_map:
            cand_labels[idx] = cand_tid_map[uid]
        else:
            cand_labels[idx] = next_cand_single
            next_cand_single -= 1

    ari = adjusted_rand_index(ref_labels, cand_labels)
    nmi = normalized_mutual_info(ref_labels, cand_labels)

    # Track statistics & KS-test on track lengths
    ref_stats = compute_track_statistics(ref_tracks)
    cand_stats = compute_track_statistics(cand_tracks)
    ref_lengths = ref_stats["n_points"].to_numpy(dtype=np.float64)
    cand_lengths = cand_stats["n_points"].to_numpy(dtype=np.float64)
    ks_res = ks_2samp(ref_lengths, cand_lengths)
    ks_stat = float(ks_res.statistic)  # type: ignore[union-attr]
    ks_pval = float(ks_res.pvalue)  # type: ignore[union-attr]

    ref_med_step = float(ref_stats["median_step_um"].median()) if not ref_stats.empty else float("nan")
    cand_med_step = float(cand_stats["median_step_um"].median()) if not cand_stats.empty else float("nan")
    ref_med_disp = float(ref_stats["net_displacement_um"].median()) if not ref_stats.empty else float("nan")
    cand_med_disp = (
        float(cand_stats["net_displacement_um"].median()) if not cand_stats.empty else float("nan")
    )

    median_step_rel_delta = _relative_delta(ref_med_step, cand_med_step)
    median_net_disp_rel_delta = _relative_delta(ref_med_disp, cand_med_disp)

    # Reliability Spearman rank correlation on shared detections
    reliability_rho: float | None = None
    if "reliability" in ref_u.columns and "reliability" in cand_u.columns:
        merged_rel = pd.merge(
            ref_u[["_blob_uid", "reliability"]].rename(columns={"reliability": "ref_rel"}),
            cand_u[["_blob_uid", "reliability"]].rename(columns={"reliability": "cand_rel"}),
            on="_blob_uid",
            how="inner",
        )
        r_vals = merged_rel["ref_rel"].to_numpy(dtype=np.float64)
        c_vals = merged_rel["cand_rel"].to_numpy(dtype=np.float64)
        finite = np.isfinite(r_vals) & np.isfinite(c_vals)
        r_f = r_vals[finite]
        c_f = c_vals[finite]
        if len(r_f) >= 2:
            if np.allclose(r_f, r_f[0]) and np.allclose(c_f, c_f[0]):
                reliability_rho = 1.0 if np.allclose(r_f, c_f) else 0.0
            else:
                sp_res = spearmanr(r_f, c_f)
                rho_val = float(sp_res.statistic)  # type: ignore[union-attr]
                reliability_rho = rho_val if np.isfinite(rho_val) else None

    return TrackParityMetrics(
        n_ref_tracks=n_ref_tracks,
        n_cand_tracks=n_cand_tracks,
        n_ref_segments=n_ref_seg,
        n_cand_segments=n_cand_seg,
        n_matched_segments=n_matched_seg,
        segment_exact_match_rate=seg_exact_rate,
        segment_jaccard=seg_jaccard,
        ari=ari,
        nmi=nmi,
        track_length_ks_stat=ks_stat,
        track_length_ks_pvalue=ks_pval,
        median_step_rel_delta=median_step_rel_delta,
        median_net_disp_rel_delta=median_net_disp_rel_delta,
        reliability_spearman_rho=reliability_rho,
    )


def evaluate_track_parity(
    metrics: TrackParityMetrics,
    tier: ParityTier = ParityTier.TIER_1_EXACT,
) -> ParityVerdict:
    """Evaluate ``TrackParityMetrics`` against the specified parity tier gates."""
    failures: list[str] = []
    if tier == ParityTier.TIER_1_EXACT:
        if metrics.segment_jaccard < 1.0:
            failures.append(f"segment_jaccard={metrics.segment_jaccard:.5f} != 1.0")
        if metrics.ari < 1.0 - 1e-12:
            failures.append(f"ari={metrics.ari:.5f} != 1.0")
        if metrics.nmi < 1.0 - 1e-12:
            failures.append(f"nmi={metrics.nmi:.5f} != 1.0")
    elif tier == ParityTier.TIER_2_APPROXIMATE:
        if metrics.segment_jaccard < 0.95:
            failures.append(f"segment_jaccard={metrics.segment_jaccard:.4f} < 0.95")
        if np.isfinite(metrics.median_step_rel_delta) and abs(metrics.median_step_rel_delta) > 0.03:
            failures.append(f"|median_step_rel_delta|={abs(metrics.median_step_rel_delta):.4f} > 0.03")
        if np.isfinite(metrics.median_net_disp_rel_delta) and abs(metrics.median_net_disp_rel_delta) > 0.03:
            delta = abs(metrics.median_net_disp_rel_delta)
            failures.append(f"|median_net_disp_rel_delta|={delta:.4f} > 0.03")
    elif (
        tier == ParityTier.TIER_3_DISTINCT
        and metrics.reliability_spearman_rho is not None
        and metrics.reliability_spearman_rho < 0.90
    ):
        failures.append(f"reliability_spearman_rho={metrics.reliability_spearman_rho:.4f} < 0.90")

    return ParityVerdict(passed=(len(failures) == 0), tier=tier, failures=tuple(failures))
