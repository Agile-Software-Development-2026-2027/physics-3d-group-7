"""Detect blobs in an already preprocessed 3D image volume.

Summary

1. Anisotropic Gaussian smoothing at the scale of the single blob
2. Scale-normalized -LoG response along each axis: maximum closer to the center
   of an object, almost 0 in the flat background
3. The seeds are the local maxima above the ``threshold``. They have a
   reciprocal separation of ``split * diameter``. This is determined by building
   an ellipsoidal footprint centered in the seed. The ellipsoid is anisotropic too.
4. Flood the smoothed image starting from the seeds. Watershedding segments the
   image in labeled regions (the blobs). Each region keeps only the voxels above
   ``grow_frac * its_peak``. In this way we have a relative rather than absolute
   boundary: weak and strong cells will have the same shape.
5. For each region, place a centroid weighted by the intensity of the raw image,
   not the preprocessed one, and compute by-region statistics.

Voxel: 3-dimensional pixel.

Something is _anisotropic_ if it has properties that depend on the direction of
measurement. In this case, voxels are elongated along the Z axis w.r.t. X and Y.
"""

from typing import Final, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import ndimage
from skimage.segmentation import watershed

from apkit4d.core.models import DetectionConfig

DetectionBackend = Literal["cpu_opt", "cpu_ref"]

SQRT_3: Final[np.float64] = np.sqrt(3)

DETECTION_COLUMNS: Final[list[str]] = [
    "frame",
    "label",
    "z",
    "y",
    "x",
    "z_um",
    "y_um",
    "x_um",
    "volume_um3",
    "n_voxels",
    "z_extent",
    "response",
    "peak",
    "mean_intensity",
    "max_intensity",
]


def _sigmas(p: DetectionConfig, voxel_dims: tuple[float, float, float]) -> tuple[float, float, float]:
    """Returns the filter scales to use in the LoG.

    Scales the standard deviations σ for each axis (z, y, x), converting from
    diameters in µm to voxels.

    The radius of each blob matches LoG filter scale σ via the relation r=√3·σ
    (in the case of 3 dimensions), so σ=r/√3, where r=d/2.
    Cfr: <https://pydocs.github.io/p/skimage/0.17.2/api/skimage.feature.blob.blob_log.html>
    """

    vz, vy, vx = voxel_dims
    return (
        max(0.5, (p.diameter_z_um / 2) / SQRT_3 / vz),
        max(0.5, (p.diameter_xy_um / 2) / SQRT_3 / vy),
        max(0.5, (p.diameter_xy_um / 2) / SQRT_3 / vx),
    )


def log_response_reference(
    img: NDArray[np.float32],
    p: DetectionConfig,
    voxel_dim: tuple[float, float, float],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reference implementation of scale-normalized -LoG response using ``ndimage.correlate1d``.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    sigmas = _sigmas(p, voxel_dim)
    smoothed = cast(NDArray[np.float32], ndimage.gaussian_filter(img.astype(np.float32, copy=False), sigmas))

    response = np.zeros_like(smoothed)
    kernel = [1.0, -2.0, 1.0]
    for ax, sigma in enumerate(sigmas):
        response -= (sigma**2) * cast(
            NDArray[np.float32], ndimage.correlate1d(smoothed, weights=kernel, axis=ax, mode="nearest")
        )
    return smoothed, response


def log_response(
    img: NDArray[np.float32],
    p: DetectionConfig,
    voxel_dim: tuple[float, float, float],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Computes the opposite of the Laplacian of the Gaussian (-LoG) response
    for a 3D image volume using a cache-friendly vectorized 2nd-derivative stencil.

    Produces mathematically identical results to ``log_response_reference`` (Tier 1 exact
    parity) while avoiding three full-volume temporary allocations from ``correlate1d``.

    Args:
        img: the 3D image volume
        p: configuration of the detection
        voxel_dim: dimension of the voxel for each axis (z, y, x)

    Returns:
        A pair containing the smoothed image volume and the scale-normalized
        -LoG response volume. The local maxima on the -LoG response corresponds
        to the centers of the cells.
    """
    sigmas = _sigmas(p, voxel_dim)
    smoothed = cast(NDArray[np.float32], ndimage.gaussian_filter(img.astype(np.float32, copy=False), sigmas))

    wz = np.float32(sigmas[0] ** 2)
    wy = np.float32(sigmas[1] ** 2)
    wx = np.float32(sigmas[2] ** 2)

    nz, ny, nx = smoothed.shape
    response = np.empty_like(smoothed)
    two = np.float32(2.0)

    # Tile along Z so each 2D slice stays L2/L3-cache resident with zero full-volume temporaries.
    # For a [1, -2, 1] stencil with mode="nearest", -(a[i-1] - 2*a[i] + a[i+1]) equals:
    #   interior: 2*a[i] - a[i-1] - a[i+1]
    #   first:    a[0] - a[1]
    #   last:     a[-1] - a[-2]
    #   len == 1: 0
    for z in range(nz):
        s_cur = smoothed[z]
        s_prev = smoothed[z - 1] if z > 0 else s_cur
        s_next = smoothed[z + 1] if z + 1 < nz else s_cur

        # Z contribution (automatically handles z=0, interior, z=nz-1, and nz=1)
        r = response[z]
        np.subtract(s_cur, s_prev, out=r)
        r += s_cur - s_next
        r *= wz

        # Y contribution
        if ny >= 2:
            r[0] += wy * (s_cur[0] - s_cur[1])
            if ny >= 3:
                r[1:-1] += wy * (two * s_cur[1:-1] - s_cur[:-2] - s_cur[2:])
            r[-1] += wy * (s_cur[-1] - s_cur[-2])

        # X contribution
        if nx >= 2:
            r[:, 0] += wx * (s_cur[:, 0] - s_cur[:, 1])
            if nx >= 3:
                r[:, 1:-1] += wx * (two * s_cur[:, 1:-1] - s_cur[:, :-2] - s_cur[:, 2:])
            r[:, -1] += wx * (s_cur[:, -1] - s_cur[:, -2])

    return smoothed, response


def _ellipsoid(radii: tuple[float, float, float]) -> NDArray[np.bool_]:
    """Creates an ellipsoid in a space of boolean points.

    Args:
        radii: of the ellipsoid along the (z, y, x) axes.

    Returns:
        A 3d image volume. Points in the space that are inside and on the
        surface of the ellipsoid are True, all other points are False.
    """

    # per eccesso: in Z il raggio vale ~1.9 slice e arrotondando per difetto la distanza
    # minima fra semi scenderebbe a una sola slice

    rz, ry, rx = (max(1, int(np.ceil(r))) for r in radii)  # center is (rz, ry, rx)
    zz, yy, xx = np.ogrid[-rz : rz + 1, -ry : ry + 1, -rx : rx + 1]
    return (zz / rz) ** 2 + (yy / ry) ** 2 + (xx / rx) ** 2 <= 1.0


def find_seeds_reference(
    response: NDArray[np.float32],
    p: DetectionConfig,
    voxel_dim: tuple[float, float, float],
    threshold: float | None = None,
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    """Reference implementation of seed finding using full-volume ``ndimage.maximum_filter``.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    vz, vy, vx = voxel_dim
    fp = _ellipsoid(
        (
            p.split * (p.diameter_z_um / vz) / 2,
            p.split * (p.diameter_xy_um / vy) / 2,
            p.split * (p.diameter_xy_um / vx) / 2,
        )
    )

    thr = p.threshold if threshold is None else threshold
    peaks = (response == ndimage.maximum_filter(response, footprint=fp, mode="nearest")) & (response > thr)
    return np.argwhere(peaks)


def find_seeds(
    response: NDArray[np.float32],
    p: DetectionConfig,
    voxel_dim: tuple[float, float, float],
    threshold: float | None = None,
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    """Identifies the local maxima in the -LoG response, i.e. the centers of the blobs.

    Uses a threshold-first two-stage exact filter: extracts only voxels exceeding
    ``threshold``, prunes non-peaks against the 6 axis-aligned face neighbors (always
    inside the ellipsoid since radii >= 1), and verifies the remaining ellipsoid offsets
    only on surviving candidates. Bit-exact with ``find_seeds_reference``.

    Args:
        response: the -LoG response computed over the 3D image volume
        p: the blob finding configuration, ``split`` and ``threshold`` are considered
        voxel_dim: dimension of the voxel for each axis (z, y, x)
        threshold: minimum value of the peaks to consider, overrides the one in ``p``

    Returns:
        An array containing triples representing the coordinates of the seeds
    """
    thr = p.threshold if threshold is None else threshold
    cz, cy, cx = np.nonzero(response > thr)
    n_cand = len(cz)
    if n_cand == 0:
        return np.empty((0, 3), dtype=np.int64)

    # Guard for pathologically low thresholds where a large fraction of the volume passes
    if n_cand > response.size // 4:
        return find_seeds_reference(response, p, voxel_dim, threshold=threshold)

    nz, ny, nx = response.shape
    vals = response[cz, cy, cx]

    # Stage 1: Exact 6-neighbor face pre-filter (all 6 face offsets are guaranteed inside _ellipsoid)
    if nx > 1:
        keep = (vals >= response[cz, cy, np.maximum(cx - 1, 0)]) & (
            vals >= response[cz, cy, np.minimum(cx + 1, nx - 1)]
        )
        cz, cy, cx, vals = cz[keep], cy[keep], cx[keep], vals[keep]
        if len(cz) == 0:
            return np.empty((0, 3), dtype=np.int64)
    if ny > 1:
        keep = (vals >= response[cz, np.maximum(cy - 1, 0), cx]) & (
            vals >= response[cz, np.minimum(cy + 1, ny - 1), cx]
        )
        cz, cy, cx, vals = cz[keep], cy[keep], cx[keep], vals[keep]
        if len(cz) == 0:
            return np.empty((0, 3), dtype=np.int64)
    if nz > 1:
        keep = (vals >= response[np.maximum(cz - 1, 0), cy, cx]) & (
            vals >= response[np.minimum(cz + 1, nz - 1), cy, cx]
        )
        cz, cy, cx, vals = cz[keep], cy[keep], cx[keep], vals[keep]
        if len(cz) == 0:
            return np.empty((0, 3), dtype=np.int64)

    # Stage 2: Exact ellipsoid verification on surviving candidates
    vz, vy, vx = voxel_dim
    fp = _ellipsoid(
        (
            p.split * (p.diameter_z_um / vz) / 2,
            p.split * (p.diameter_xy_um / vy) / 2,
            p.split * (p.diameter_xy_um / vx) / 2,
        )
    )
    oz, oy, ox = np.nonzero(fp)
    rz, ry, rx = fp.shape[0] // 2, fp.shape[1] // 2, fp.shape[2] // 2
    dz = oz - rz
    dy = oy - ry
    dx = ox - rx
    # Skip center (0,0,0) and the 6 face neighbors already checked in Stage 1
    rem_mask = (np.abs(dz) + np.abs(dy) + np.abs(dx)) > 1
    dz, dy, dx = dz[rem_mask], dy[rem_mask], dx[rem_mask]

    for ddz, ddy, ddx in zip(dz, dy, dx, strict=True):
        if len(cz) == 0:
            return np.empty((0, 3), dtype=np.int64)
        nz_idx = np.clip(cz + ddz, 0, nz - 1) if ddz != 0 else cz
        ny_idx = np.clip(cy + ddy, 0, ny - 1) if ddy != 0 else cy
        nx_idx = np.clip(cx + ddx, 0, nx - 1) if ddx != 0 else cx
        keep = vals >= response[nz_idx, ny_idx, nx_idx]
        if not np.all(keep):
            cz = cz[keep]
            cy = cy[keep]
            cx = cx[keep]
            vals = vals[keep]

    return np.column_stack((cz, cy, cx)).astype(np.int64, copy=False)


def watershed_from_seeds_reference(
    smoothed: NDArray[np.float32], seeds: np.ndarray[tuple[int, int], np.dtype[np.int64]], p: DetectionConfig
) -> NDArray[np.int32]:
    """Reference implementation of full-volume watershed segmentation.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    if len(seeds) == 0:
        return np.zeros(smoothed.shape, dtype=np.int32)

    markers = np.zeros(smoothed.shape, dtype=np.int32)
    markers[tuple(seeds.T)] = np.arange(1, len(seeds) + 1)
    seed_val = smoothed[tuple(seeds.T)]
    mask = smoothed > p.grow_frac * float(seed_val.min())
    labels = watershed(-smoothed, markers, mask=mask)
    return labels


def watershed_from_seeds(
    smoothed: NDArray[np.float32], seeds: np.ndarray[tuple[int, int], np.dtype[np.int64]], p: DetectionConfig
) -> NDArray[np.int32]:
    """Flood the Gaussian smoothed image from the seeds using exact component decomposition.

    Decomposes the foreground mask into 6-connected components (matching
    ``skimage.segmentation.watershed`` default connectivity):
    - 0-seed components remain background (0).
    - 1-seed components are assigned directly via a lookup table without running watershed.
    - Multi-seed components run ``watershed`` strictly within their tight 3D bounding box.

    Produces the exact same labeled volume as ``watershed_from_seeds_reference``.

    Args:
        smoothed: the image to watershed
        seeds: points at which to start the flood
        p: the blob finding configuration, ``grow_frac`` determines the distance
           from a seed after which to stop the flood, expressed as a fraction
           of the peak.

    Returns:
        A labeled image, where each blob is numbered from 1 to N. Points that
        are part of a blob will share the same number.
    """
    if len(seeds) == 0:
        return np.zeros(smoothed.shape, dtype=np.int32)

    sz = seeds[:, 0]
    sy = seeds[:, 1]
    sx = seeds[:, 2]
    seed_val = smoothed[sz, sy, sx]
    mask = smoothed > p.grow_frac * float(seed_val.min())

    # 6-connectivity matches skimage.segmentation.watershed default connectivity=1
    cc, n_cc = cast(tuple[NDArray[np.int32], int], ndimage.label(mask))
    if n_cc == 0:
        return np.zeros(smoothed.shape, dtype=np.int32)

    seed_cc = cc[sz, sy, sx]
    valid_mask = seed_cc > 0
    if not np.any(valid_mask):
        return np.zeros(smoothed.shape, dtype=np.int32)

    valid_seed_ids = (np.nonzero(valid_mask)[0] + 1).astype(np.int32)
    valid_seed_cc = seed_cc[valid_mask]
    counts = np.bincount(valid_seed_cc, minlength=n_cc + 1)

    # Single-seed components require no watershed: assign via 1D lookup table
    cc_to_label = np.zeros(n_cc + 1, dtype=np.int32)
    single_mask = counts[valid_seed_cc] == 1
    if np.any(single_mask):
        cc_to_label[valid_seed_cc[single_mask]] = valid_seed_ids[single_mask]
    labels = cc_to_label[cc]

    # Multi-seed components: run watershed only on each component's tight bounding box
    multi_mask = counts[valid_seed_cc] >= 2
    if np.any(multi_mask):
        multi_seed_ids = valid_seed_ids[multi_mask]
        multi_seed_cc = valid_seed_cc[multi_mask]
        order = np.argsort(multi_seed_cc, kind="stable")
        multi_seed_ids = multi_seed_ids[order]
        multi_seed_cc = multi_seed_cc[order]

        change_idx = np.flatnonzero(multi_seed_cc[1:] != multi_seed_cc[:-1]) + 1
        starts = np.empty(len(change_idx) + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = change_idx
        ends = np.empty_like(starts)
        ends[:-1] = change_idx
        ends[-1] = len(multi_seed_cc)

        slices = ndimage.find_objects(cc)
        for s_idx, e_idx in zip(starts, ends, strict=True):
            comp_id = int(multi_seed_cc[s_idx])
            slc = slices[comp_id - 1]
            if slc is None:
                continue
            z0 = int(slc[0].start)
            y0 = int(slc[1].start)
            x0 = int(slc[2].start)

            sub_mask = cc[slc] == comp_id
            sub_markers = np.zeros(sub_mask.shape, dtype=np.int32)
            comp_seed_ids = multi_seed_ids[s_idx:e_idx]
            comp_seed_rows = comp_seed_ids - 1
            sub_markers[sz[comp_seed_rows] - z0, sy[comp_seed_rows] - y0, sx[comp_seed_rows] - x0] = (
                comp_seed_ids
            )

            sub_labels = watershed(-smoothed[slc], sub_markers, mask=sub_mask)
            labels_view = labels[slc]
            labels_view[sub_mask] = sub_labels[sub_mask]

    return labels


def max_by_label(
    labels: NDArray[np.int32], values: NDArray[np.float32], n_lab: int
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    """Finds the maximum intensity for each labelled region. 0 is the background.

    Args:
        labels: original image segmented via watershedding
        values: the original image, smoothed
        n_lab: the number of labels


    Returns:
        1D array of size ``n_lab`` where the ``i``th element contains the peak
        intensity in the region labeled with ``i``.
    """

    out = np.zeros(n_lab, dtype=np.float32)
    nonzero = labels > 0  # mask for the non zero points in the image
    np.maximum.at(out, labels[nonzero], values[nonzero])  # much faster than ndimage.maximum
    return out


def _stats_from_nonzero(
    zi: np.ndarray[tuple[int], np.dtype[np.intp]],
    yi: np.ndarray[tuple[int], np.dtype[np.intp]],
    xi: np.ndarray[tuple[int], np.dtype[np.intp]],
    nonzero_labels: np.ndarray[tuple[int], np.dtype[np.int32]],
    intensity: NDArray[np.float32],
    n_lab: int,
) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.number]]]:
    """Compute per-label statistics directly from pre-extracted nonzero voxel coordinates."""
    weights = intensity[zi, yi, xi].astype(np.float64)

    n = np.bincount(nonzero_labels, minlength=n_lab)
    sum_of_weights = np.bincount(nonzero_labels, weights, minlength=n_lab)

    safe_n = np.maximum(n, 1)
    use_w = sum_of_weights > 0
    density = np.where(use_w, sum_of_weights, safe_n)

    centroids = {
        ax: np.where(
            use_w,
            np.bincount(nonzero_labels, weights * c, minlength=n_lab),
            np.bincount(nonzero_labels, c, minlength=n_lab),
        )
        / density
        for ax, c in (("z", zi), ("y", yi), ("x", xi))
    }

    max_by_lab = np.zeros(n_lab, dtype=np.float64)
    np.maximum.at(max_by_lab, nonzero_labels, weights)

    zmin = np.full(n_lab, np.iinfo(np.int64).max)
    zmax = np.full(n_lab, -1)
    np.minimum.at(zmin, nonzero_labels, zi)
    np.maximum.at(zmax, nonzero_labels, zi)

    return centroids | {
        "n": n,
        "mean": sum_of_weights / safe_n,
        "z_extent": np.where(n > 0, zmax - zmin + 1, 0),
        "max": max_by_lab,
    }  # pyright: ignore[reportReturnType]


def stats_by_label(
    labels: NDArray[np.int32], intensity: NDArray[np.float32], n_lab: int
) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.number]]]:
    """Computes statistics for each region and thus in turn for each blob.

    Args:
        labels: the labels obtained via watershedding
        intensity: the original 3D image volume
        n_lab: number of labels

    Returns:
        A dictionary with per-label voxel counts (``n``), mean intensities
        (``mean``), intensity-weighted centroids (``z``, ``y``, ``x``), maximum
        intensities (``max``), and Z-axis extents (``z_extent``).
    """
    zi, yi, xi = np.nonzero(labels > 0)
    nonzero_labels = labels[zi, yi, xi]
    return _stats_from_nonzero(zi, yi, xi, nonzero_labels, intensity, n_lab)


def find_blobs_reference(
    image: NDArray[np.float32],
    p: DetectionConfig,
    voxel_dim: tuple[float, float, float],
    intensity=None,
    frame: int = 0,
    offset=(0, 0, 0),
    return_labels: bool = False,
) -> tuple[pd.DataFrame, NDArray[np.int32] | None, NDArray[np.float32]]:
    """Reference implementation of 3D blob detection.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    smoothed, response = log_response_reference(image, p, voxel_dim)
    seeds = find_seeds_reference(response, p, voxel_dim)

    seeds_of_log_response = response[tuple(seeds.T)] if len(seeds) else np.array([])
    del response
    if len(seeds) == 0:
        return pd.DataFrame(columns=DETECTION_COLUMNS), None, seeds_of_log_response

    labels = watershed_from_seeds_reference(smoothed, seeds, p)

    n_lab = len(seeds) + 1
    peaks = max_by_label(labels, smoothed, n_lab)
    labels[smoothed < p.grow_frac * peaks[labels]] = 0

    stats = stats_by_label(labels, image if intensity is None else intensity, n_lab)
    nonzero_blob_indices = np.nonzero(stats["n"])[0]
    nonzero_blob_indices = nonzero_blob_indices[nonzero_blob_indices > 0]
    if len(nonzero_blob_indices) == 0:
        return (
            pd.DataFrame(columns=DETECTION_COLUMNS),
            (labels if return_labels else None),
            seeds_of_log_response,
        )

    voxel_volume = float(np.prod(voxel_dim))
    z = stats["z"][nonzero_blob_indices] + offset[0]
    y = stats["y"][nonzero_blob_indices] + offset[1]
    x = stats["x"][nonzero_blob_indices] + offset[2]

    df = pd.DataFrame(
        {
            "frame": frame,
            "label": nonzero_blob_indices,
            "z": z,
            "y": y,
            "x": x,
            "volume_um3": stats["n"][nonzero_blob_indices] * voxel_volume,
            "n_voxels": stats["n"][nonzero_blob_indices],
            "z_extent": stats["z_extent"][nonzero_blob_indices],
            "response": seeds_of_log_response[nonzero_blob_indices - 1],
            "peak": peaks[nonzero_blob_indices],
            "mean_intensity": stats["mean"][nonzero_blob_indices],
            "max_intensity": stats["max"][nonzero_blob_indices],
            "z_um": z * voxel_dim[0],
            "y_um": y * voxel_dim[1],
            "x_um": x * voxel_dim[2],
        }
    )

    ok = (df["volume_um3"] >= p.min_volume_um3) & (df["volume_um3"] <= p.max_volume_um3)
    if return_labels:
        labels[np.isin(labels, df.loc[~ok, "label"].to_numpy())] = 0
    return (
        df.loc[ok, DETECTION_COLUMNS].reset_index(drop=True),
        (labels if return_labels else None),
        seeds_of_log_response,
    )


def find_blobs(
    image: NDArray[np.float32],
    p: DetectionConfig,
    voxel_dim: tuple[float, float, float],
    intensity=None,
    frame: int = 0,
    offset=(0, 0, 0),
    return_labels: bool = False,
    backend: DetectionBackend = "cpu_opt",
) -> tuple[pd.DataFrame, NDArray[np.int32] | None, NDArray[np.float32]]:
    """Blob detection in a preprocessed 3D image volume, where (z, x, y) in [0, 1].

    Args:
        image: the 3D volume on which to run the blob finding
        p: the parameters for the blob finding algorithm
        voxel_dim: size of a voxel in micrometers
        intensity: 3D image volume defined by the region of interest, if
                   different than ``image``
        offset: origin of the region of interest in voxel
        frame: the id (number) of the frame we are working on
        return_labels: whether to return the labels assigned via watershedding or not
        backend: execution backend (``"cpu_opt"`` exact fast-path default, or ``"cpu_ref"``
                 reference implementation for parity and benchmark comparisons)

    Returns:
        A tuple containing the detection table, the labels assigned by
        watershed when ``return_labels`` is true (otherwise ``None``), and
        the blob seeds found in the negative LoG response.
    """
    if backend == "cpu_ref":
        return find_blobs_reference(
            image=image,
            p=p,
            voxel_dim=voxel_dim,
            intensity=intensity,
            frame=frame,
            offset=offset,
            return_labels=return_labels,
        )
    if backend != "cpu_opt":
        raise ValueError(f"Unsupported detection backend '{backend}'; expected 'cpu_opt' or 'cpu_ref'.")

    smoothed, response = log_response(image, p, voxel_dim)
    seeds = find_seeds(response, p, voxel_dim)

    seeds_of_log_response = response[tuple(seeds.T)] if len(seeds) else np.array([])
    del response  # without this we crash and burn
    if len(seeds) == 0:
        return pd.DataFrame(columns=DETECTION_COLUMNS), None, seeds_of_log_response

    labels = watershed_from_seeds(smoothed, seeds, p)

    # Single sparse pass over nonzero voxels for peak computation, grow_frac pruning, and stats
    n_lab = len(seeds) + 1
    zi, yi, xi = np.nonzero(labels)
    nz_labels = labels[zi, yi, xi]
    nz_smoothed = smoothed[zi, yi, xi]

    peaks = np.zeros(n_lab, dtype=np.float32)
    np.maximum.at(peaks, nz_labels, nz_smoothed)

    keep_mask = nz_smoothed >= p.grow_frac * peaks[nz_labels]
    if return_labels and not np.all(keep_mask):
        drop = ~keep_mask
        labels[zi[drop], yi[drop], xi[drop]] = 0

    kept_zi = zi[keep_mask]
    kept_yi = yi[keep_mask]
    kept_xi = xi[keep_mask]
    kept_labels = nz_labels[keep_mask]

    stats = _stats_from_nonzero(
        kept_zi,
        kept_yi,
        kept_xi,
        kept_labels,
        image if intensity is None else intensity,
        n_lab,
    )
    nonzero_blob_indices = np.nonzero(stats["n"])[0]
    nonzero_blob_indices = nonzero_blob_indices[nonzero_blob_indices > 0]  # remove bg
    if len(nonzero_blob_indices) == 0:
        return (
            pd.DataFrame(columns=DETECTION_COLUMNS),
            (labels if return_labels else None),
            seeds_of_log_response,
        )

    voxel_volume = float(np.prod(voxel_dim))
    z = stats["z"][nonzero_blob_indices] + offset[0]
    y = stats["y"][nonzero_blob_indices] + offset[1]
    x = stats["x"][nonzero_blob_indices] + offset[2]

    df = pd.DataFrame(
        {
            "frame": frame,
            "label": nonzero_blob_indices,
            "z": z,
            "y": y,
            "x": x,
            "volume_um3": stats["n"][nonzero_blob_indices] * voxel_volume,
            "n_voxels": stats["n"][nonzero_blob_indices],
            "z_extent": stats["z_extent"][nonzero_blob_indices],
            "response": seeds_of_log_response[nonzero_blob_indices - 1],
            "peak": peaks[nonzero_blob_indices],
            "mean_intensity": stats["mean"][nonzero_blob_indices],
            "max_intensity": stats["max"][nonzero_blob_indices],
            "z_um": z * voxel_dim[0],
            "y_um": y * voxel_dim[1],
            "x_um": x * voxel_dim[2],
        }
    )

    ok = (df["volume_um3"] >= p.min_volume_um3) & (df["volume_um3"] <= p.max_volume_um3)
    if return_labels:
        rejected = df.loc[~ok, "label"].to_numpy()
        if len(rejected) > 0:
            drop_mask = np.isin(kept_labels, rejected)
            labels[kept_zi[drop_mask], kept_yi[drop_mask], kept_xi[drop_mask]] = 0
    return (
        df.loc[ok, DETECTION_COLUMNS].reset_index(drop=True),
        (labels if return_labels else None),
        seeds_of_log_response,
    )


def voxel_offset(
    origin_um: tuple[float, float, float], voxel: tuple[float, float, float]
) -> tuple[int, int, int]:
    """
    Origin of a sub-volume in voxels, as ``find_blobs`` wants it.

    Args:
        origin_um: Origin in micrometers, in the order of the 3D view: (x, y, z).
        voxel: Size of the voxels in micrometers, in the order of the recording: (z, y, x).

    Returns:
        The origin in voxels, in the order of the volumes: (z, y, x).
    """
    ox, oy, oz = origin_um
    vz, vy, vx = voxel
    return round(oz / vz), round(oy / vy), round(ox / vx)
