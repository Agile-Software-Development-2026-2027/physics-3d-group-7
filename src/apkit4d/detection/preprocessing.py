"""Preprocess a raw 3D image volume.

This happens after ROI slicing and before blob detection.

See the ``preprocess`` function for more details on the pipeline.

Memory copies and allocations are avoided as much as possible during the
preprocessing sub-pipeline.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft
from scipy import ndimage
from skimage.exposure import equalize_adapthist

from apkit4d.core.models import BgMode, PreprocessingConfig

PreprocessingBackend = Literal["cpu_opt", "cpu_ref"]

_FFT_WIDE_GAUSSIAN_MIN_SIGMA: float = 8.0
_FFT_BATCH_Z: int = 16
_MT_MIN_VOXELS: int = 1_000_000
_MAX_PREPROC_THREADS: int = min(8, os.cpu_count() or 1)


def _gaussian_1d_kernel_fft(sigma: float, fft_len: int, *, real: bool) -> np.ndarray:
    """Build the exact frequency-domain transfer function of ``ndimage.gaussian_filter1d``."""
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    padded = np.zeros(fft_len, dtype=np.float64)
    # Place center tap at index 0 with wrap-around for zero-phase circular convolution
    padded[: radius + 1] = kernel[radius:]
    if radius > 0:
        padded[fft_len - radius :] = kernel[:radius]

    return sp_fft.rfft(padded) if real else sp_fft.fft(padded)


def _wide_gaussian_2d_fft_inplace(
    vol: NDArray[np.float32],
    sigma_y: float,
    sigma_x: float,
) -> NDArray[np.float32]:
    """Subtract a 2D XY Gaussian blur in-place using batched ``scipy.fft.rfft2``.

    Uses the exact discrete truncated Gaussian kernel of ``ndimage.gaussian_filter``
    (``truncate=4.0``) with symmetric padding (matching ``ndimage`` ``mode="reflect"``),
    yielding Tier 1 exact parity (``max_abs_err <= 1e-5``) at ~20-30x higher speed for
    large ``sigma_xy``.
    """
    nz, ny, nx = vol.shape
    ry = int(4.0 * sigma_y + 0.5) if sigma_y > 1e-15 else 0
    rx = int(4.0 * sigma_x + 0.5) if sigma_x > 1e-15 else 0
    if ry == 0 and rx == 0:
        vol.fill(0.0)
        return vol

    fft_ny = sp_fft.next_fast_len(ny + 2 * ry)
    fft_nx = sp_fft.next_fast_len(nx + 2 * rx, real=True)

    hy = (
        _gaussian_1d_kernel_fft(sigma_y, fft_ny, real=False)
        if ry > 0
        else np.ones(fft_ny, dtype=np.complex128)
    )
    hx = (
        _gaussian_1d_kernel_fft(sigma_x, fft_nx, real=True)
        if rx > 0
        else np.ones(fft_nx // 2 + 1, dtype=np.complex128)
    )
    transfer = (hy[:, None] * hx[None, :]).astype(np.complex64, copy=False)

    workers = _MAX_PREPROC_THREADS
    for z0 in range(0, nz, _FFT_BATCH_Z):
        z1 = min(z0 + _FFT_BATCH_Z, nz)
        slab = vol[z0:z1]
        padded = np.pad(slab, ((0, 0), (ry, ry), (rx, rx)), mode="symmetric")
        spec = sp_fft.rfft2(padded, s=(fft_ny, fft_nx), axes=(1, 2), workers=workers)
        spec *= transfer
        blurred = sp_fft.irfft2(spec, s=(fft_ny, fft_nx), axes=(1, 2), workers=workers)
        slab -= blurred[:, ry : ry + ny, rx : rx + nx].astype(np.float32, copy=False)

    return vol


def _percentile_per_slice_uint16(vol_u16: np.ndarray, q: float) -> np.ndarray:
    """Compute exact per-slice linear-interpolated percentiles on ``uint16`` via ``bincount``."""
    nz = vol_u16.shape[0]
    n_pix = vol_u16.shape[1] * vol_u16.shape[2]
    if n_pix == 0:
        return np.zeros(nz, dtype=np.float32)

    pos = (q / 100.0) * (n_pix - 1)
    lo_rank = int(np.floor(pos))
    hi_rank = int(np.ceil(pos))
    frac = pos - lo_rank

    out = np.empty(nz, dtype=np.float32)
    flat = vol_u16.reshape(nz, n_pix)
    for z in range(nz):
        counts = np.bincount(flat[z], minlength=65536)
        cdf = np.cumsum(counts)
        lo_val = float(np.searchsorted(cdf, lo_rank, side="right"))
        if hi_rank == lo_rank:
            out[z] = lo_val
        else:
            hi_val = float(np.searchsorted(cdf, hi_rank, side="right"))
            out[z] = lo_val + frac * (hi_val - lo_val)
    return out


def _percentile_per_slice_float32(vol: NDArray[np.float32], q: float) -> np.ndarray:
    """Compute exact per-slice linear-interpolated percentiles on ``float32`` without full-volume copy."""
    nz, ny, nx = vol.shape
    n_pix = ny * nx
    if n_pix == 0:
        return np.zeros(nz, dtype=np.float32)

    pos = (q / 100.0) * (n_pix - 1)
    lo_rank = int(np.floor(pos))
    hi_rank = int(np.ceil(pos))
    frac = pos - lo_rank
    kth = [lo_rank] if lo_rank == hi_rank else [lo_rank, hi_rank]

    flat = vol.reshape(nz, n_pix)
    out = np.empty(nz, dtype=np.float32)

    def _slice_pct(z: int) -> None:
        buf = flat[z].copy()
        buf.partition(kth)
        if lo_rank == hi_rank:
            out[z] = buf[lo_rank]
        else:
            out[z] = np.float32(float(buf[lo_rank]) + frac * (float(buf[hi_rank]) - float(buf[lo_rank])))

    if vol.size >= _MT_MIN_VOXELS and _MAX_PREPROC_THREADS > 1 and nz >= 4:
        with ThreadPoolExecutor(max_workers=_MAX_PREPROC_THREADS) as pool:
            list(pool.map(_slice_pct, range(nz)))
    else:
        for z in range(nz):
            _slice_pct(z)

    return out


def _run_z_slabs(nz: int, fn) -> None:
    """Execute ``fn(z0, z1)`` across Z-slabs using a thread pool when beneficial."""
    n_workers = min(_MAX_PREPROC_THREADS, nz)
    if n_workers <= 1:
        fn(0, nz)
        return
    step = (nz + n_workers - 1) // n_workers
    ranges = [(z0, min(z0 + step, nz)) for z0 in range(0, nz, step)]
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        list(pool.map(lambda r: fn(r[0], r[1]), ranges))


def sigmas_to_voxels(
    sigma_um: tuple[float, float, float], voxel_dim: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Converts the sigmas for the Gaussian filter from micrometers to voxels."""

    sz, sy, sx = sigma_um
    vz, vy, vx = voxel_dim
    return sz / vz if vz > 0 else 0.0, sy / vy if vy > 0 else 0.0, sx / vx if vx > 0 else 0.0


def denoise_reference(
    vol: NDArray[np.float32], p: PreprocessingConfig, voxel_dim: tuple[float, float, float]
) -> NDArray[np.float32]:
    """Reference single-threaded Gaussian denoising.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    if p.denoise_xy_scale_um > 0 or p.denoise_z_scale_um > 0:
        sigmas = sigmas_to_voxels(
            (p.denoise_z_scale_um, p.denoise_xy_scale_um, p.denoise_xy_scale_um), voxel_dim
        )
        ndimage.gaussian_filter(vol, sigmas, output=vol)
    return vol


def denoise(
    vol: NDArray[np.float32], p: PreprocessingConfig, voxel_dim: tuple[float, float, float]
) -> NDArray[np.float32]:
    """Smooths out ``vol`` via separable Gaussian filtering, parallelized across slabs on large volumes.

    Executes the exact same 1D ``ndimage.gaussian_filter1d`` passes in ``(z, y, x)`` order
    as ``denoise_reference`` (Tier 1 exact parity).

    Args:
        vol: 3D float32 volume, mutated in-place (and returned)
        p: preprocessing configuration, ``denoise_z_scale_um`` and ``denoise_xy_scale_um`` are read
        voxel_dim: voxel size in micrometers

    Returns:
        the denoised image
    """
    if not (p.denoise_xy_scale_um > 0 or p.denoise_z_scale_um > 0):
        return vol

    sigmas = sigmas_to_voxels((p.denoise_z_scale_um, p.denoise_xy_scale_um, p.denoise_xy_scale_um), voxel_dim)
    if vol.size < _MT_MIN_VOXELS or _MAX_PREPROC_THREADS <= 1:
        ndimage.gaussian_filter(vol, sigmas, output=vol)
        return vol

    sz, sy, sx = sigmas
    nz, ny, _nx = vol.shape

    # Axis 0 (Z): parallelize across Y-slabs
    if sz > 1e-15:
        n_workers = min(_MAX_PREPROC_THREADS, ny)
        step = (ny + n_workers - 1) // n_workers
        y_ranges = [(y0, min(y0 + step, ny)) for y0 in range(0, ny, step)]

        def _filter_z(rng: tuple[int, int]) -> None:
            y0, y1 = rng
            ndimage.gaussian_filter1d(vol[:, y0:y1, :], sz, axis=0, output=vol[:, y0:y1, :])

        with ThreadPoolExecutor(max_workers=len(y_ranges)) as pool:
            list(pool.map(_filter_z, y_ranges))

    # Axes 1 (Y) and 2 (X): parallelize across Z-slabs
    if sy > 1e-15 or sx > 1e-15:

        def _filter_yx(z0: int, z1: int) -> None:
            slab = vol[z0:z1]
            if sy > 1e-15:
                ndimage.gaussian_filter1d(slab, sy, axis=1, output=slab)
            if sx > 1e-15:
                ndimage.gaussian_filter1d(slab, sx, axis=2, output=slab)

        _run_z_slabs(nz, _filter_yx)

    return vol


def subtract_background_reference(
    smoothed: NDArray[np.float32], p: PreprocessingConfig, voxel_dim: tuple[float, float, float]
) -> NDArray[np.float32]:
    """Reference background subtraction using ``np.percentile`` and spatial ``ndimage.gaussian_filter``."""
    match p.bg_mode:
        case BgMode.NONE:
            return smoothed

        case BgMode.PERCENTILE_PER_SLICE:
            bg = np.percentile(smoothed.reshape(smoothed.shape[0], -1), p.bg_percentile, axis=1)
            smoothed -= bg[:, None, None]

        case BgMode.WIDE_GAUSSIAN:
            sigmas = sigmas_to_voxels((0.0, p.bg_sigma_xy_um, p.bg_sigma_xy_um), voxel_dim)
            smoothed -= ndimage.gaussian_filter(smoothed, sigmas)

    return np.clip(smoothed, 0, None, out=smoothed)


def subtract_background(
    smoothed: NDArray[np.float32], p: PreprocessingConfig, voxel_dim: tuple[float, float, float]
) -> NDArray[np.float32]:
    """Removes background noise from the already smoothed volume.

    It does different things based on ``p.bg_mode``:
        - BgMode.NONE: identity, returns ``smoothed`` unchanged
        - BgMode.PERCENTILE_PER_SLICE: takes the Z slices (planes) and subtracts
          the ``p.bg_percentile`` computed on the slice from every voxel in it.
        - BgMode.WIDE_GAUSSIAN: computes a very coarse Gaussian filter (via batched
          2D FFT when ``sigma_xy >= 8`` voxels) and subtracts from the image.

    Args:
        smoothed: the image to clean up, it is mutated IN-PLACE (and also returned)
        p: parameters for preprocessing
        voxel_dim: dimension of the voxels in micrometers
    """
    match p.bg_mode:
        case BgMode.NONE:
            return smoothed

        case BgMode.PERCENTILE_PER_SLICE:
            bg = _percentile_per_slice_float32(smoothed, p.bg_percentile)
            smoothed -= bg[:, None, None]

        case BgMode.WIDE_GAUSSIAN:
            # We don't touch the Z axis as it is already elongated and would distort the cell
            _sz, sy, sx = sigmas_to_voxels((0.0, p.bg_sigma_xy_um, p.bg_sigma_xy_um), voxel_dim)
            if sy >= _FFT_WIDE_GAUSSIAN_MIN_SIGMA or sx >= _FFT_WIDE_GAUSSIAN_MIN_SIGMA:
                _wide_gaussian_2d_fft_inplace(smoothed, sy, sx)
            else:
                smoothed -= ndimage.gaussian_filter(smoothed, (0.0, sy, sx))

    return np.clip(smoothed, 0, None, out=smoothed)  # no allocation


def normalize_intensity(volume: NDArray[np.float32], p: PreprocessingConfig) -> NDArray[np.float32]:
    """Normalizes intensities in [0.0, 1.0]"""

    np.subtract(volume, np.float32(p.lowest_intensity), out=volume)
    np.divide(
        volume, np.float32(max(float(p.highest_intensity) - float(p.lowest_intensity), 1e-6)), out=volume
    )
    return np.clip(volume, 0.0, 1.0, dtype=np.float32, out=volume)


def logarithmic_compression(volume: NDArray[np.float32]) -> NDArray[np.float32]:
    """Highlights dim details and dims bright peaks"""

    k = 1000.0
    np.multiply(volume, k, out=volume)
    np.log1p(volume, out=volume)
    volume /= np.log1p(k)
    return volume


def gamma_correction(volume: NDArray[np.float32], p: PreprocessingConfig) -> NDArray[np.float32]:
    """Applies non-linear gamma correction if gamma != 1.0."""

    if p.gamma_correction_to_apply == 1.0:
        return volume
    return np.power(volume, p.gamma_correction_to_apply, dtype=np.float32, out=volume)


def clahe(
    volume: NDArray[np.float32], p: PreprocessingConfig, voxel_dim: tuple[float, float, float]
) -> NDArray[np.float32]:
    """Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).

    CLAHE is an algorithm for local contrast enhancement.
    """

    kz = max(2, volume.shape[0] // 4)  # at least 2 Z slices
    kxy = max(8, int(round(p.clahe_kernel_xy_um / voxel_dim[1])))

    return equalize_adapthist(volume, kernel_size=(kz, kxy, kxy), clip_limit=float(p.clahe_clip)).astype(
        np.float32
    )


def preprocess_reference(
    vol_roi: NDArray[np.float32], p: PreprocessingConfig, voxel_dim: tuple[float, float, float]
) -> NDArray[np.float32]:
    """Reference preprocessing pipeline.

    Retained side-by-side for ``cpu_ref`` benchmarking and Tier 1 parity validation.
    """
    volume = vol_roi.astype(np.float32, copy=True)
    out = denoise_reference(volume, p, voxel_dim)
    out = subtract_background_reference(out, p, voxel_dim)
    if p.normalization_enabled:
        out = normalize_intensity(out, p)
    if p.logarithmic_compression_enabled:
        out = logarithmic_compression(out)
    out = gamma_correction(out, p)
    if p.normalization_enabled and p.clahe_enabled:
        out = clahe(out, p, voxel_dim)
    return out


def preprocess(
    vol_roi: NDArray[np.float32],
    p: PreprocessingConfig,
    voxel_dim: tuple[float, float, float],
    backend: PreprocessingBackend = "cpu_opt",
) -> NDArray[np.float32]:
    """Applies a preprocessing pipeline on a raw but sliced volume.

    Most of these steps are carried out in arbitrary units (AU).

    Steps:
        1. smooth out high-frequency noise via Gaussian smoothing;
        2. remove background given a strategy;
        3. normalize the intensity of the voxels in the volume so that they are in [0.0, 1.0];
        4. optional logarithmic compression, to lift dim voxels and dim bright ones;
        5. adjust the gamma;
        6. optional CLAHE to maximize local contrast.

    Args:
        vol_roi: a volume already sliced via region of interest (ROI) selection
        p: configuration of the preprocessing
        voxel_dim: size of a voxel in micrometers
        backend: execution backend (``"cpu_opt"`` exact fast-path default, or ``"cpu_ref"``
                 reference implementation for parity and benchmark comparisons)

    Returns:
        the preprocessed image with the intensity values in [0, 1]
    """
    if backend == "cpu_ref":
        return preprocess_reference(vol_roi, p, voxel_dim)
    if backend != "cpu_opt":
        raise ValueError(f"Unsupported preprocessing backend '{backend}'; expected 'cpu_opt' or 'cpu_ref'.")

    denoise_active = p.denoise_xy_scale_um > 0 or p.denoise_z_scale_um > 0
    lo = np.float32(p.lowest_intensity)
    span = np.float32(max(float(p.highest_intensity) - float(p.lowest_intensity), 1e-6))

    # Fast-path 1: fused cast + normalize (+ optional log/gamma) in Z-slabs when denoise & bg are off
    if not denoise_active and p.bg_mode == BgMode.NONE:
        out = np.empty(vol_roi.shape, dtype=np.float32)
        nz = vol_roi.shape[0]
        do_norm = p.normalization_enabled
        do_log = p.logarithmic_compression_enabled
        gamma = p.gamma_correction_to_apply
        do_gamma = gamma != 1.0
        log_denom = np.float32(np.log1p(1000.0))

        def _fused_slab(z0: int, z1: int) -> None:
            slab = out[z0:z1]
            np.copyto(slab, vol_roi[z0:z1], casting="unsafe")
            if do_norm:
                np.subtract(slab, lo, out=slab)
                np.divide(slab, span, out=slab)
                np.clip(slab, 0.0, 1.0, dtype=np.float32, out=slab)
            if do_log:
                np.multiply(slab, np.float32(1000.0), out=slab)
                np.log1p(slab, out=slab)
                np.divide(slab, log_denom, out=slab)
            if do_gamma:
                np.power(slab, gamma, dtype=np.float32, out=slab)

        if vol_roi.size >= _MT_MIN_VOXELS and nz >= 2:
            _run_z_slabs(nz, _fused_slab)
        else:
            _fused_slab(0, nz)

        if p.normalization_enabled and p.clahe_enabled:
            out = clahe(out, p, voxel_dim)
        return out

    # Fast-path 2: exact uint16 bincount percentile before float32 cast when denoise is off
    if not denoise_active and p.bg_mode == BgMode.PERCENTILE_PER_SLICE and vol_roi.dtype == np.uint16:
        bg = _percentile_per_slice_uint16(vol_roi, p.bg_percentile)
        out = vol_roi.astype(np.float32, copy=True)
        out -= bg[:, None, None]
        np.clip(out, 0, None, out=out)
    else:
        volume = vol_roi.astype(np.float32, copy=True)
        out = denoise(volume, p, voxel_dim)
        out = subtract_background(out, p, voxel_dim)

    # Fused Z-slab point-wise tail (normalize + log + gamma)
    do_norm = p.normalization_enabled
    do_log = p.logarithmic_compression_enabled
    gamma = p.gamma_correction_to_apply
    do_gamma = gamma != 1.0
    if do_norm or do_log or do_gamma:
        log_denom = np.float32(np.log1p(1000.0))

        def _tail_slab(z0: int, z1: int) -> None:
            slab = out[z0:z1]
            if do_norm:
                np.subtract(slab, lo, out=slab)
                np.divide(slab, span, out=slab)
                np.clip(slab, 0.0, 1.0, dtype=np.float32, out=slab)
            if do_log:
                np.multiply(slab, np.float32(1000.0), out=slab)
                np.log1p(slab, out=slab)
                np.divide(slab, log_denom, out=slab)
            if do_gamma:
                np.power(slab, gamma, dtype=np.float32, out=slab)

        if out.size >= _MT_MIN_VOXELS and out.shape[0] >= 2:
            _run_z_slabs(out.shape[0], _tail_slab)
        else:
            _tail_slab(0, out.shape[0])

    if p.normalization_enabled and p.clahe_enabled:
        out = clahe(out, p, voxel_dim)
    return out


def suggest_window(
    volume: NDArray[np.float32] | NDArray[np.uint16],
    low_percentile: float = 1.0,
    high_percentile: float = 99.9,
    ignore_zeros: bool = True,
) -> tuple[float, float]:
    """Proposes [lowest_intensity, highest_intensity] from the percentiles of a volume.
    This is the intensity windows used for normalization. Its breadth controls contrast.

    I dati lightfield sono zero-inflated (mediana 0 su interi volumi): con gli zeri
    dentro, qualunque percentile basso vale 0 e quelli alti sono spostati in basso.

    Args:
        volume: raw image volume
        low_percentile: bottom of the intensity scale
        high_percentile: top of the intensity scale
        ignore_zeroes: whether to ignore the nil voxels in ``volume``

    Returns:
        the range (lowest_intensity, highest_intensity) in arbitrary units
    """

    x = volume[volume > 0] if ignore_zeros else volume.ravel()
    if x.size == 0:
        return 0.0, 1.0

    # percentile estimate on a subsample if x is too big
    if x.size > 2_000_000:
        x = np.random.default_rng(0).choice(x, 2_000_000, replace=False)

    lo, hi = np.percentile(x, [low_percentile, high_percentile])
    return lo, max(hi, lo + 1e-3)
