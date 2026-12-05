"""Benchmark dataset registry, parameter presets, and synthetic ground-truth generators.

This module resolves real Zeiss CZI microscopy datasets from a caller-supplied data
directory (or the ``APKIT4D_BENCHMARK_DATA_DIR`` environment variable) and provides
deterministic in-memory T0 synthetic 3D/4D generators (anisotropic blobs with touching
pairs, illumination gradients, Poisson/Gaussian noise, and crossing/gapped trajectories)
for reproducible benchmarking and CI parity tests.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from apkit4d.core.models import (
    BgMode,
    DetectionConfig,
    LinkerType,
    PreprocessingConfig,
    TrackingConfig,
)
from apkit4d.detection.blob_detection import DETECTION_COLUMNS

logger = logging.getLogger(__name__)

DEFAULT_VOXEL_UM: Final[tuple[float, float, float]] = (18.138, 2.812, 2.812)
DEFAULT_DT_S: Final[float] = 0.0505
BENCHMARK_DATA_DIR_ENV: Final[str] = "APKIT4D_BENCHMARK_DATA_DIR"
_SQRT_3: Final[float] = float(np.sqrt(3.0))


class DatasetTier(StrEnum):
    """Benchmark dataset tiers from synthetic CI suites (T0) to full 11 GB stress data (T4)."""

    T0_SMALL = "T0_small"
    T0_MEDIUM = "T0_medium"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    T4 = "T4"


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and file locations for a benchmark dataset tier.

    Attributes:
        tier: Dataset tier identifier.
        name: Human-readable dataset label.
        shape_tzyx: Expected 4D volume dimensions ``(T, Z, Y, X)``.
        voxel_um: Physical voxel spacing ``(z, y, x)`` in micrometers.
        dt_s: Acquisition frame interval in seconds.
        czi_path: Resolved path to the ``.czi`` file, or ``None`` if synthetic or unconfigured.
        blobs_parquet_path: Optional pre-extracted detections Parquet path for tracking benchmarks.
        is_synthetic: True when this tier is generated in-memory rather than read from disk.
        description: Summary of the dataset's primary benchmarking role.
    """

    tier: DatasetTier
    name: str
    shape_tzyx: tuple[int, int, int, int]
    voxel_um: tuple[float, float, float] = DEFAULT_VOXEL_UM
    dt_s: float = DEFAULT_DT_S
    czi_path: Path | None = None
    blobs_parquet_path: Path | None = None
    is_synthetic: bool = False
    description: str = ""

    @property
    def is_available(self) -> bool:
        """Return True when the dataset can be loaded in the current environment."""
        if self.is_synthetic:
            return True
        return self.czi_path is not None and self.czi_path.is_file()


@dataclass(frozen=True)
class ParameterPreset:
    """Canonical preprocessing + detection parameter combination for benchmarking.

    Attributes:
        name: Preset identifier.
        preprocessing: Preprocessing configuration.
        detection: Blob detection configuration.
        description: Short description of what pipeline stages the preset exercises.
    """

    name: str
    preprocessing: PreprocessingConfig
    detection: DetectionConfig
    description: str = ""


def _resolve_data_dir(data_dir: Path | str | None) -> Path | None:
    """Resolve an explicit ``data_dir`` argument or fallback to ``APKIT4D_BENCHMARK_DATA_DIR``."""
    if data_dir is not None:
        return Path(data_dir)
    env_val = os.environ.get(BENCHMARK_DATA_DIR_ENV)
    return Path(env_val) if env_val else None


def _resolve_candidate(base_dir: Path | None, *relative_candidates: str) -> Path | None:
    """Return the first existing candidate under ``base_dir``, or the primary candidate path."""
    if base_dir is None:
        return None
    for rel in relative_candidates:
        candidate = base_dir / rel
        if candidate.is_file():
            return candidate
    return base_dir / relative_candidates[0]


def get_dataset_registry(data_dir: Path | str | None = None) -> dict[DatasetTier, DatasetSpec]:
    """Return the full benchmark dataset registry resolved relative to ``data_dir``.

    Args:
        data_dir: Directory containing real ``.czi`` and optional ``_blobs.parquet`` files.
            When ``None``, falls back to the ``APKIT4D_BENCHMARK_DATA_DIR`` environment
            variable; if neither is set, real dataset paths are ``None`` and only synthetic
            T0 tiers are available.

    Returns:
        Mapping from ``DatasetTier`` to ``DatasetSpec``.
    """
    base_dir = _resolve_data_dir(data_dir)
    return {
        DatasetTier.T0_SMALL: DatasetSpec(
            tier=DatasetTier.T0_SMALL,
            name="Synthetic Ground-Truth (Small)",
            shape_tzyx=(10, 32, 128, 128),
            is_synthetic=True,
            description=(
                "Fast CI synthetic suite with known centroids, touching pairs, and crossing/gapped tracks."
            ),
        ),
        DatasetTier.T0_MEDIUM: DatasetSpec(
            tier=DatasetTier.T0_MEDIUM,
            name="Synthetic Ground-Truth (Medium)",
            shape_tzyx=(50, 64, 256, 256),
            is_synthetic=True,
            description="Larger synthetic volumetric and tracking suite without external CZI dependencies.",
        ),
        DatasetTier.T1: DatasetSpec(
            tier=DatasetTier.T1,
            name="Experiment-933-Crop-02",
            shape_tzyx=(600, 11, 100, 100),
            czi_path=_resolve_candidate(base_dir, "Experiment-933-Crop-02.czi"),
            blobs_parquet_path=_resolve_candidate(base_dir, "Experiment-933-Crop-02_blobs.parquet"),
            description="Fast multi-frame and end-to-end batch/tracking smoke benchmark.",
        ),
        DatasetTier.T2: DatasetSpec(
            tier=DatasetTier.T2,
            name="Experiment-933-Crop-01",
            shape_tzyx=(600, 21, 150, 150),
            czi_path=_resolve_candidate(
                base_dir,
                "Experiment-933-Crop-01.czi",
                "us_vs_us/Experiment-933-Crop-01.czi",
            ),
            blobs_parquet_path=_resolve_candidate(
                base_dir,
                "Experiment-933-Crop-01_blobs.parquet",
                "us_vs_us/Experiment-933-Crop-01_blobs.parquet",
            ),
            description="Tracking parity and linker comparison corpus (35,754 blobs across 600 frames).",
        ),
        DatasetTier.T3: DatasetSpec(
            tier=DatasetTier.T3,
            name="Experiment-933-timeCrop-10frames",
            shape_tzyx=(10, 95, 512, 512),
            czi_path=_resolve_candidate(base_dir, "Experiment-933-timeCrop-10frames.czi"),
            blobs_parquet_path=_resolve_candidate(base_dir, "Experiment-933-timeCrop-10frames_blobs.parquet"),
            description="Primary full-resolution volumetric micro- and macro-benchmark (24.9M voxels/frame).",
        ),
        DatasetTier.T4: DatasetSpec(
            tier=DatasetTier.T4,
            name="Experiment-933-Lightfield 4D Processing-03",
            shape_tzyx=(2378, 95, 512, 512),
            czi_path=_resolve_candidate(base_dir, "Experiment-933-Lightfield 4D Processing-03.czi"),
            description="11 GB stress and soaking benchmark for I/O, RAM, and GPU VRAM stability.",
        ),
    }


def resolve_dataset(tier: DatasetTier, data_dir: Path | str | None = None) -> DatasetSpec:
    """Resolve a single dataset tier specification.

    Args:
        tier: Dataset tier to resolve.
        data_dir: Optional directory containing real benchmark datasets.

    Returns:
        Resolved ``DatasetSpec``.
    """
    return get_dataset_registry(data_dir=data_dir)[tier]


def is_dataset_available(tier: DatasetTier, data_dir: Path | str | None = None) -> bool:
    """Check whether a dataset tier is available on disk (or synthetic in-memory).

    Args:
        tier: Dataset tier to check.
        data_dir: Optional directory containing real benchmark datasets.

    Returns:
        True if the dataset can be loaded.
    """
    return resolve_dataset(tier, data_dir=data_dir).is_available


def get_parameter_presets() -> dict[str, ParameterPreset]:
    """Return the 4 canonical preprocessing + detection parameter profiles."""
    default_det = DetectionConfig()
    return {
        "default_fast": ParameterPreset(
            name="default_fast",
            preprocessing=PreprocessingConfig(),
            detection=default_det,
            description="Default normalization-only preprocessing and standard LoG/watershed detection.",
        ),
        "full_preproc_pct": ParameterPreset(
            name="full_preproc_pct",
            preprocessing=PreprocessingConfig(
                denoise_xy_scale_um=2.0,
                denoise_z_scale_um=10.0,
                bg_mode=BgMode.PERCENTILE_PER_SLICE,
                bg_percentile=50.0,
                normalization_enabled=True,
                logarithmic_compression_enabled=True,
                gamma_correction_to_apply=0.8,
            ),
            detection=default_det,
            description="Anisotropic denoise, per-slice percentile background, log compression, and gamma.",
        ),
        "full_preproc_wide_gauss": ParameterPreset(
            name="full_preproc_wide_gauss",
            preprocessing=PreprocessingConfig(
                denoise_xy_scale_um=2.0,
                denoise_z_scale_um=10.0,
                bg_mode=BgMode.WIDE_GAUSSIAN,
                bg_sigma_xy_um=60.0,
                normalization_enabled=True,
            ),
            detection=default_det,
            description="Anisotropic denoise with wide 60 um Gaussian background subtraction.",
        ),
        "full_preproc_clahe": ParameterPreset(
            name="full_preproc_clahe",
            preprocessing=PreprocessingConfig(
                denoise_xy_scale_um=2.0,
                denoise_z_scale_um=10.0,
                bg_mode=BgMode.PERCENTILE_PER_SLICE,
                bg_percentile=50.0,
                normalization_enabled=True,
                clahe_enabled=True,
                clahe_clip=0.01,
                clahe_kernel_xy_um=150.0,
            ),
            detection=default_det,
            description="Anisotropic denoise, per-slice percentile background, and 3D CLAHE.",
        ),
    }


def get_tracking_presets() -> dict[str, TrackingConfig]:
    """Return the canonical tracking presets (``lap_mc20``, ``lap_mc0``, ``brownian``, ``conal``)."""
    return {
        "lap_mc20": TrackingConfig(linker_type=LinkerType.LAP, mc_resamples=20),
        "lap_mc0": TrackingConfig(linker_type=LinkerType.LAP, mc_resamples=0),
        "brownian": TrackingConfig.default_for(LinkerType.BROWNIAN),
        "conal": TrackingConfig.default_for(LinkerType.CONAL),
    }


# ---------------------------------------------------------------------------
# Synthetic 3D Volume Generator (T0 Ground-Truth Blobs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticVolumeConfig:
    """Configuration for deterministic 3D anisotropic synthetic microscopy volumes.

    Attributes:
        shape_zyx: Volume shape ``(Z, Y, X)`` in voxels.
        voxel_um: Physical voxel spacing ``(z, y, x)`` in micrometers.
        n_isolated: Number of well-separated single blobs to place.
        n_touching_pairs: Number of closely spaced touching/overlapping blob pairs to place.
        diameter_xy_um: Nominal lateral blob diameter in micrometers.
        diameter_z_um: Nominal axial blob diameter in micrometers.
        touching_sep_factor: Pair center-to-center separation as a multiple of blob diameter.
        peak_intensity_range: ``(min, max)`` peak signal amplitude in raw intensity units.
        background_level: Constant baseline offset added before gradients/noise.
        gradient_strength: Amplitude of smooth 3D illumination ramp (0.0 disables gradient).
        poisson_scale: Conversion factor from signal to photon counts for shot noise (0.0 disables).
        gaussian_noise_std: Additive Gaussian readout noise standard deviation (0.0 disables).
        zero_inflation_frac: Fraction of background voxels forced to exact zero (in ``[0, 1)``).
        as_uint16: If True, quantize output ``raw_volume`` to ``uint16``; otherwise keep ``float32``.
        seed: Random number generator seed for exact reproducibility.
    """

    shape_zyx: tuple[int, int, int] = (32, 128, 128)
    voxel_um: tuple[float, float, float] = DEFAULT_VOXEL_UM
    n_isolated: int = 24
    n_touching_pairs: int = 4
    diameter_xy_um: float = 15.0
    diameter_z_um: float = 70.0
    touching_sep_factor: float = 1.25
    peak_intensity_range: tuple[float, float] = (450.0, 950.0)
    background_level: float = 40.0
    gradient_strength: float = 60.0
    poisson_scale: float = 0.0
    gaussian_noise_std: float = 8.0
    zero_inflation_frac: float = 0.15
    as_uint16: bool = True
    seed: int = 42


@dataclass(frozen=True)
class SyntheticVolumeResult:
    """Output bundle from :func:`generate_synthetic_volume`.

    Attributes:
        raw_volume: Synthesized 3D volume with background, gradient, and noise.
        clean_volume: Noise-free signal-only ``float32`` volume normalized to ``[0, 1]``.
        ground_truth: DataFrame matching ``DETECTION_COLUMNS`` plus ``is_touching``.
        voxel_um: Physical voxel spacing ``(z, y, x)`` in micrometers.
        config: Configuration used to generate the volume.
    """

    raw_volume: NDArray[np.uint16] | NDArray[np.float32]
    clean_volume: NDArray[np.float32]
    ground_truth: pd.DataFrame
    voxel_um: tuple[float, float, float]
    config: SyntheticVolumeConfig


def _blob_sigmas_vox(
    diameter_z_um: float,
    diameter_xy_um: float,
    voxel_um: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute anisotropic Gaussian PSF sigmas in voxels matching LoG scale ``sigma = r / sqrt(3)``."""
    vz, vy, vx = voxel_um
    return (
        max(0.6, (diameter_z_um / 2.0) / _SQRT_3 / vz),
        max(0.6, (diameter_xy_um / 2.0) / _SQRT_3 / vy),
        max(0.6, (diameter_xy_um / 2.0) / _SQRT_3 / vx),
    )


def _stamp_gaussian_blob(
    volume: NDArray[np.float32],
    zc: float,
    yc: float,
    xc: float,
    peak: float,
    sigmas_vox: tuple[float, float, float],
    cutoff: float = 1e-4,
) -> None:
    """Add a 3D anisotropic Gaussian blob onto ``volume`` in-place."""
    nz, ny, nx = volume.shape
    sz, sy, sx = sigmas_vox
    rad_z = int(np.ceil(3.5 * sz))
    rad_y = int(np.ceil(3.5 * sy))
    rad_x = int(np.ceil(3.5 * sx))

    z0 = max(0, int(np.floor(zc)) - rad_z)
    z1 = min(nz, int(np.ceil(zc)) + rad_z + 1)
    y0 = max(0, int(np.floor(yc)) - rad_y)
    y1 = min(ny, int(np.ceil(yc)) + rad_y + 1)
    x0 = max(0, int(np.floor(xc)) - rad_x)
    x1 = min(nx, int(np.ceil(xc)) + rad_x + 1)

    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return

    gz = ((np.arange(z0, z1, dtype=np.float64) - zc) / sz) ** 2
    gy = ((np.arange(y0, y1, dtype=np.float64) - yc) / sy) ** 2
    gx = ((np.arange(x0, x1, dtype=np.float64) - xc) / sx) ** 2
    patch = peak * np.exp(-0.5 * (gz[:, None, None] + gy[None, :, None] + gx[None, None, :]))
    patch[patch < peak * cutoff] = 0.0
    volume[z0:z1, y0:y1, x0:x1] += patch.astype(np.float32)


def _ellipsoid_distance(
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    scales_vox: tuple[float, float, float],
) -> float:
    """Compute dimensionless ellipsoid distance between two voxel coordinates."""
    dz = (p1[0] - p2[0]) / scales_vox[0]
    dy = (p1[1] - p2[1]) / scales_vox[1]
    dx = (p1[2] - p2[2]) / scales_vox[2]
    return float(np.sqrt(dz * dz + dy * dy + dx * dx))


def generate_synthetic_volume(
    config: SyntheticVolumeConfig | None = None,
    frame: int = 0,
) -> SyntheticVolumeResult:
    """Generate a deterministic 3D anisotropic volume with known ground-truth blobs.

    Blobs are rendered as 3D anisotropic Gaussians matched to the Zeiss lightfield
    calibration. Isolated blobs are placed with guaranteed separation, while touching
    pairs are separated by ``touching_sep_factor`` diameters along random lateral
    orientations to exercise watershed splitting.

    Args:
        config: Volume generation parameters. Uses default ``SyntheticVolumeConfig`` if ``None``.
        frame: Frame index to record in the ground-truth DataFrame.

    Returns:
        ``SyntheticVolumeResult`` containing the raw volume, clean normalized volume,
        and ground-truth DataFrame.

    Raises:
        ValueError: If ``shape_zyx`` has non-positive dimensions or invalid noise parameters.
    """
    cfg = config if config is not None else SyntheticVolumeConfig()
    nz, ny, nx = cfg.shape_zyx
    if nz <= 0 or ny <= 0 or nx <= 0:
        raise ValueError(f"shape_zyx must have positive dimensions, got {cfg.shape_zyx}")
    if not (0.0 <= cfg.zero_inflation_frac < 1.0):
        raise ValueError(f"zero_inflation_frac must be in [0, 1), got {cfg.zero_inflation_frac}")

    rng = np.random.default_rng(cfg.seed)
    vz, vy, vx = cfg.voxel_um
    sigmas_vox = _blob_sigmas_vox(cfg.diameter_z_um, cfg.diameter_xy_um, cfg.voxel_um)
    diam_vox = (
        cfg.diameter_z_um / vz,
        cfg.diameter_xy_um / vy,
        cfg.diameter_xy_um / vx,
    )

    margin_z = min(max(2.5, 2.0 * sigmas_vox[0]), max(1.0, (nz - 1) * 0.25))
    margin_y = min(max(4.0, 2.5 * sigmas_vox[1]), max(1.0, (ny - 1) * 0.25))
    margin_x = min(max(4.0, 2.5 * sigmas_vox[2]), max(1.0, (nx - 1) * 0.25))

    placed_centers: list[tuple[float, float, float]] = []
    blob_records: list[tuple[float, float, float, float, bool]] = []
    min_group_sep = 2.0  # minimum ellipsoid diameters between unrelated blobs/groups

    # 1. Place touching pairs first so they get clean non-colliding room
    for _ in range(cfg.n_touching_pairs):
        for _attempt in range(250):
            zc = float(rng.uniform(margin_z, max(margin_z, nz - 1.0 - margin_z)))
            yc = float(rng.uniform(margin_y, max(margin_y, ny - 1.0 - margin_y)))
            xc = float(rng.uniform(margin_x, max(margin_x, nx - 1.0 - margin_x)))
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            half_sep_y = 0.5 * cfg.touching_sep_factor * diam_vox[1] * float(np.sin(angle))
            half_sep_x = 0.5 * cfg.touching_sep_factor * diam_vox[2] * float(np.cos(angle))
            c1 = (zc, yc - half_sep_y, xc - half_sep_x)
            c2 = (zc, yc + half_sep_y, xc + half_sep_x)

            in_bounds = (
                margin_y <= c1[1] <= ny - 1.0 - margin_y
                and margin_y <= c2[1] <= ny - 1.0 - margin_y
                and margin_x <= c1[2] <= nx - 1.0 - margin_x
                and margin_x <= c2[2] <= nx - 1.0 - margin_x
            )
            if not in_bounds:
                continue

            if all(
                _ellipsoid_distance(c1, existing, diam_vox) >= min_group_sep
                and _ellipsoid_distance(c2, existing, diam_vox) >= min_group_sep
                for existing in placed_centers
            ):
                p1 = float(rng.uniform(*cfg.peak_intensity_range))
                p2 = float(rng.uniform(*cfg.peak_intensity_range))
                placed_centers.extend([c1, c2])
                blob_records.append((c1[0], c1[1], c1[2], p1, True))
                blob_records.append((c2[0], c2[1], c2[2], p2, True))
                break

    # 2. Place isolated blobs
    for _ in range(cfg.n_isolated):
        for _attempt in range(250):
            cand = (
                float(rng.uniform(margin_z, max(margin_z, nz - 1.0 - margin_z))),
                float(rng.uniform(margin_y, max(margin_y, ny - 1.0 - margin_y))),
                float(rng.uniform(margin_x, max(margin_x, nx - 1.0 - margin_x))),
            )
            if all(
                _ellipsoid_distance(cand, existing, diam_vox) >= min_group_sep for existing in placed_centers
            ):
                peak = float(rng.uniform(*cfg.peak_intensity_range))
                placed_centers.append(cand)
                blob_records.append((cand[0], cand[1], cand[2], peak, False))
                break

    # 3. Render clean signal volume
    signal = np.zeros(cfg.shape_zyx, dtype=np.float32)
    for zc, yc, xc, peak, _is_touching in blob_records:
        _stamp_gaussian_blob(signal, zc, yc, xc, peak, sigmas_vox)

    peak_hi = max(cfg.peak_intensity_range[1], 1e-6)
    clean_volume = np.clip(signal / np.float32(peak_hi), 0.0, 1.0).astype(np.float32)

    # 4. Compose background, illumination gradient, and noise
    noisy = signal.copy()
    if cfg.background_level > 0.0:
        noisy += np.float32(cfg.background_level)

    if cfg.gradient_strength > 0.0:
        z_ramp = np.linspace(0.0, 1.0, nz, dtype=np.float32)[:, None, None]
        y_ramp = np.linspace(0.0, 1.0, ny, dtype=np.float32)[None, :, None]
        x_ramp = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, None, :]
        gradient = np.float32(cfg.gradient_strength) * (0.5 * z_ramp + 0.25 * y_ramp + 0.25 * x_ramp)
        noisy += gradient

    if cfg.poisson_scale > 0.0:
        lam = np.clip(noisy.astype(np.float64) * cfg.poisson_scale, 0.0, 1e9)
        noisy = (rng.poisson(lam) / cfg.poisson_scale).astype(np.float32)

    if cfg.gaussian_noise_std > 0.0:
        noisy += rng.normal(0.0, cfg.gaussian_noise_std, size=cfg.shape_zyx).astype(np.float32)

    if cfg.zero_inflation_frac > 0.0:
        bg_mask = signal <= np.float32(1e-3 * peak_hi)
        zero_draw = rng.random(size=cfg.shape_zyx) < cfg.zero_inflation_frac
        noisy[bg_mask & zero_draw] = 0.0

    noisy = np.maximum(noisy, 0.0)
    raw_volume: NDArray[np.uint16] | NDArray[np.float32]
    if cfg.as_uint16:
        raw_volume = np.clip(np.rint(noisy), 0.0, 65535.0).astype(np.uint16)
    else:
        raw_volume = noisy.astype(np.float32)

    # 5. Build canonical ground-truth DataFrame matching DETECTION_COLUMNS
    # Analytical ellipsoid volume at grow_frac=0.3: V = (4/3)*pi * (sqrt(2*ln(1/0.3)))^3 * sz*sy*sx
    scale_factor = float(np.sqrt(2.0 * np.log(1.0 / 0.3)))
    nominal_n_voxels = max(
        1,
        int(round((4.0 / 3.0) * np.pi * (scale_factor**3) * sigmas_vox[0] * sigmas_vox[1] * sigmas_vox[2])),
    )
    voxel_vol_um3 = vz * vy * vx
    nominal_vol_um3 = float(nominal_n_voxels) * voxel_vol_um3
    nominal_z_extent = 2.0 * scale_factor * sigmas_vox[0] * vz

    rows: list[dict[str, object]] = []
    for label_idx, (zc, yc, xc, peak, is_touching) in enumerate(blob_records, start=1):
        norm_peak = peak / peak_hi
        rows.append(
            {
                "frame": int(frame),
                "label": int(label_idx),
                "z": zc,
                "y": yc,
                "x": xc,
                "z_um": zc * vz,
                "y_um": yc * vy,
                "x_um": xc * vx,
                "volume_um3": nominal_vol_um3,
                "n_voxels": nominal_n_voxels,
                "z_extent": nominal_z_extent,
                "response": norm_peak * 0.4,
                "peak": norm_peak,
                "mean_intensity": peak * 0.5,
                "max_intensity": peak,
                "is_touching": is_touching,
            }
        )

    columns = [*DETECTION_COLUMNS, "is_touching"]
    gt_df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    logger.debug(
        "Generated synthetic 3D volume: shape=%s, blobs=%d (touching_pairs=%d), seed=%d",
        cfg.shape_zyx,
        len(gt_df),
        cfg.n_touching_pairs,
        cfg.seed,
    )
    return SyntheticVolumeResult(
        raw_volume=raw_volume,
        clean_volume=clean_volume,
        ground_truth=gt_df,
        voxel_um=cfg.voxel_um,
        config=cfg,
    )


# ---------------------------------------------------------------------------
# Synthetic 4D Trajectory Generator (T0 Ground-Truth Tracks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticTrackingConfig:
    """Configuration for deterministic synthetic 3D+T particle tracking datasets.

    Attributes:
        n_frames: Number of time frames.
        shape_zyx: Spatial domain shape ``(Z, Y, X)`` in voxels.
        voxel_um: Physical voxel spacing ``(z, y, x)`` in micrometers.
        dt_s: Time step between consecutive frames in seconds.
        n_smooth_tracks: Number of non-crossing smooth/curved swimmer tracks.
        n_crossing_pairs: Number of crossing track pairs (2 tracks per pair).
        n_gapped_tracks: Number of tracks with intentional 1-2 frame dropout gaps.
        speed_um_s_range: ``(min, max)`` physical swimming speed in um/s.
        position_jitter_um: Additive Gaussian localization jitter per frame in micrometers.
        gap_length_frames: Number of consecutive missing frames in each gapped track.
        seed: Random number generator seed.
    """

    n_frames: int = 20
    shape_zyx: tuple[int, int, int] = (32, 128, 128)
    voxel_um: tuple[float, float, float] = DEFAULT_VOXEL_UM
    dt_s: float = DEFAULT_DT_S
    n_smooth_tracks: int = 8
    n_crossing_pairs: int = 2
    n_gapped_tracks: int = 3
    speed_um_s_range: tuple[float, float] = (40.0, 140.0)
    position_jitter_um: float = 0.25
    gap_length_frames: int = 2
    seed: int = 123


@dataclass(frozen=True)
class SyntheticTrackingResult:
    """Output bundle from :func:`generate_synthetic_tracks`.

    Attributes:
        detections: Unlabeled detection table (``DETECTION_COLUMNS`` + ``t_s``) ready for linking.
        ground_truth_tracks: Ground-truth table including ``track_id`` and ``event_type``.
        track_events: Mapping from ``track_id`` to archetype (``smooth``, ``crossing``, ``gapped``).
        config: Configuration used to generate the tracks.
    """

    detections: pd.DataFrame
    ground_truth_tracks: pd.DataFrame
    track_events: dict[int, str]
    config: SyntheticTrackingConfig


def generate_synthetic_tracks(
    config: SyntheticTrackingConfig | None = None,
) -> SyntheticTrackingResult:
    """Generate deterministic 3D+T synthetic trajectories with crossing and gap events.

    Each track moves smoothly inside physical volume bounds at speeds compatible with
    the default ``ParticleLinker`` search gate. Crossing pairs intersect near a midpoint
    frame with orthogonal velocity vectors so velocity-predictive LAP resolves them.
    Gapped tracks drop out for ``gap_length_frames`` in the middle of their lifetime.

    Args:
        config: Trajectory generation parameters. Uses default ``SyntheticTrackingConfig`` if ``None``.

    Returns:
        ``SyntheticTrackingResult`` with ``detections`` and ``ground_truth_tracks``.

    Raises:
        ValueError: If ``n_frames < 6`` or ``gap_length_frames < 1``.
    """
    cfg = config if config is not None else SyntheticTrackingConfig()
    if cfg.n_frames < 6:
        raise ValueError(f"n_frames must be >= 6, got {cfg.n_frames}")
    if cfg.gap_length_frames < 1:
        raise ValueError(f"gap_length_frames must be >= 1, got {cfg.gap_length_frames}")

    rng = np.random.default_rng(cfg.seed)
    vz, vy, vx = cfg.voxel_um
    nz, ny, nx = cfg.shape_zyx
    domain_um = np.array([(nz - 1) * vz, (ny - 1) * vy, (nx - 1) * vx], dtype=np.float64)
    margin_um = np.minimum(np.array([2.0 * vz, 6.0 * vy, 6.0 * vx], dtype=np.float64), domain_um * 0.15)
    lo_um = margin_um
    hi_um = np.maximum(domain_um - margin_um, lo_um + 1.0)

    total_tracks = cfg.n_smooth_tracks + 2 * cfg.n_crossing_pairs + cfg.n_gapped_tracks
    z_strata = np.linspace(lo_um[0], hi_um[0], max(total_tracks, 2), dtype=np.float64)

    all_rows: list[dict[str, object]] = []
    track_events: dict[int, str] = {}
    next_track_id = 0
    stratum_idx = 0

    def _append_track(
        track_id: int,
        event_type: str,
        frames: NDArray[np.int64],
        coords_zyx_um: NDArray[np.float64],
        peak_norm: float,
    ) -> None:
        track_events[track_id] = event_type
        clipped = np.clip(coords_zyx_um, lo_um[None, :], hi_um[None, :])
        if cfg.position_jitter_um > 0.0:
            jitter = rng.normal(0.0, cfg.position_jitter_um, size=clipped.shape)
            clipped = np.clip(clipped + jitter, lo_um[None, :], hi_um[None, :])

        for idx in range(len(frames)):
            frame_val = int(frames[idx])
            zu = float(clipped[idx, 0])
            yu = float(clipped[idx, 1])
            xu = float(clipped[idx, 2])
            all_rows.append(
                {
                    "frame": frame_val,
                    "label": 1,  # re-assigned uniquely per frame below
                    "z": zu / vz,
                    "y": yu / vy,
                    "x": xu / vx,
                    "z_um": zu,
                    "y_um": yu,
                    "x_um": xu,
                    "volume_um3": 4500.0,
                    "n_voxels": 32,
                    "z_extent": 2.5 * vz,
                    "response": 0.38 * peak_norm,
                    "peak": peak_norm,
                    "mean_intensity": 500.0 * peak_norm,
                    "max_intensity": 900.0 * peak_norm,
                    "t_s": float(frame_val) * cfg.dt_s,
                    "track_id": int(track_id),
                    "event_type": event_type,
                }
            )

    full_frames = np.arange(cfg.n_frames, dtype=np.int64)
    t_sec = full_frames.astype(np.float64) * cfg.dt_s

    # 1. Crossing pairs: two tracks intersecting near mid-frame with orthogonal velocities
    mid_t = 0.5 * (cfg.n_frames - 1) * cfg.dt_s
    span_y = float(hi_um[1] - lo_um[1])
    span_x = float(hi_um[2] - lo_um[2])
    for pair_idx in range(cfg.n_crossing_pairs):
        z_mid = float(z_strata[min(stratum_idx, len(z_strata) - 1)])
        stratum_idx += 2
        frac = 0.3 + 0.4 * ((pair_idx + 0.5) / max(1, cfg.n_crossing_pairs))
        y_mid = float(lo_um[1] + frac * span_y)
        x_mid = float(lo_um[2] + frac * span_x)
        speed = float(rng.uniform(*cfg.speed_um_s_range))
        # Clamp speed so track remains well inside XY bounds across all frames
        max_half_span = min(
            y_mid - lo_um[1],
            hi_um[1] - y_mid,
            x_mid - lo_um[2],
            hi_um[2] - x_mid,
        )
        safe_speed = min(speed, max(5.0, max_half_span / max(mid_t, cfg.dt_s)))
        theta = float(rng.uniform(0.0, np.pi / 2.0))
        v1 = np.array([0.0, np.sin(theta) * safe_speed, np.cos(theta) * safe_speed], dtype=np.float64)
        v2 = np.array([0.0, np.cos(theta) * safe_speed, -np.sin(theta) * safe_speed], dtype=np.float64)
        center = np.array([z_mid, y_mid, x_mid], dtype=np.float64)
        dt_rel = (t_sec - mid_t)[:, None]

        _append_track(next_track_id, "crossing", full_frames, center[None, :] + dt_rel * v1[None, :], 0.90)
        next_track_id += 1
        _append_track(next_track_id, "crossing", full_frames, center[None, :] + dt_rel * v2[None, :], 0.85)
        next_track_id += 1

    # 2. Gapped tracks: drop out for `gap_length_frames` near the middle
    gap_start = max(2, (cfg.n_frames - cfg.gap_length_frames) // 2)
    gap_end = min(cfg.n_frames - 2, gap_start + cfg.gap_length_frames)
    gap_keep = (full_frames < gap_start) | (full_frames >= gap_end)
    gapped_frames = full_frames[gap_keep]
    gapped_t = gapped_frames.astype(np.float64) * cfg.dt_s

    for _ in range(cfg.n_gapped_tracks):
        z0 = float(z_strata[min(stratum_idx, len(z_strata) - 1)])
        stratum_idx += 1
        y0 = float(rng.uniform(lo_um[1] + 0.15 * span_y, hi_um[1] - 0.15 * span_y))
        x0 = float(rng.uniform(lo_um[2] + 0.15 * span_x, hi_um[2] - 0.15 * span_x))
        speed = float(rng.uniform(*cfg.speed_um_s_range)) * 0.7
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vel = np.array([0.0, np.sin(angle) * speed, np.cos(angle) * speed], dtype=np.float64)
        origin = np.array([z0, y0, x0], dtype=np.float64)
        coords = origin[None, :] + gapped_t[:, None] * vel[None, :]
        _append_track(next_track_id, "gapped", gapped_frames, coords, float(rng.uniform(0.75, 0.95)))
        next_track_id += 1

    # 3. Smooth / gently curved swimmer tracks
    for _ in range(cfg.n_smooth_tracks):
        z0 = float(z_strata[min(stratum_idx, len(z_strata) - 1)])
        stratum_idx += 1
        y0 = float(rng.uniform(lo_um[1] + 0.1 * span_y, hi_um[1] - 0.1 * span_y))
        x0 = float(rng.uniform(lo_um[2] + 0.1 * span_x, hi_um[2] - 0.1 * span_x))
        speed = float(rng.uniform(*cfg.speed_um_s_range)) * 0.6
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        vel = np.array([0.0, np.sin(angle) * speed, np.cos(angle) * speed], dtype=np.float64)
        origin = np.array([z0, y0, x0], dtype=np.float64)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        sway = np.column_stack(
            [
                np.zeros_like(t_sec),
                2.5 * np.sin(4.0 * t_sec + phase),
                2.5 * np.cos(4.0 * t_sec + phase),
            ]
        )
        coords = origin[None, :] + t_sec[:, None] * vel[None, :] + sway
        _append_track(next_track_id, "smooth", full_frames, coords, float(rng.uniform(0.75, 0.98)))
        next_track_id += 1

    gt_cols = [*DETECTION_COLUMNS, "t_s", "track_id", "event_type"]
    det_cols = [*DETECTION_COLUMNS, "t_s"]
    if not all_rows:
        return SyntheticTrackingResult(
            detections=pd.DataFrame(columns=det_cols),
            ground_truth_tracks=pd.DataFrame(columns=gt_cols),
            track_events={},
            config=cfg,
        )

    gt_df = pd.DataFrame(all_rows)
    gt_df = gt_df.sort_values(["frame", "track_id"]).reset_index(drop=True)
    gt_df["label"] = (gt_df.groupby("frame").cumcount() + 1).astype(np.int32)
    gt_df["track_id"] = gt_df["track_id"].astype(np.int32)
    gt_df = gt_df.sort_values(["track_id", "frame"]).reset_index(drop=True)
    gt_df = gt_df[gt_cols]

    detections_df = gt_df[det_cols].sort_values(["frame", "label"]).reset_index(drop=True)

    logger.debug(
        "Generated synthetic tracks: frames=%d, tracks=%d, detections=%d, seed=%d",
        cfg.n_frames,
        len(track_events),
        len(detections_df),
        cfg.seed,
    )
    return SyntheticTrackingResult(
        detections=detections_df,
        ground_truth_tracks=gt_df,
        track_events=track_events,
        config=cfg,
    )


def generate_synthetic_stack(
    tracking_result: SyntheticTrackingResult,
    *,
    diameter_xy_um: float = 15.0,
    diameter_z_um: float = 70.0,
    background_level: float = 40.0,
    gaussian_noise_std: float = 6.0,
    as_uint16: bool = True,
    seed: int = 999,
) -> NDArray[np.uint16] | NDArray[np.float32]:
    """Render a 4D ``(T, Z, Y, X)`` synthetic volume stack from a ``SyntheticTrackingResult``.

    Args:
        tracking_result: Synthetic trajectory bundle to render.
        diameter_xy_um: Lateral blob diameter in micrometers.
        diameter_z_um: Axial blob diameter in micrometers.
        background_level: Constant baseline offset.
        gaussian_noise_std: Additive Gaussian noise standard deviation.
        as_uint16: If True, quantize output to ``uint16``; otherwise return ``float32``.
        seed: Random seed for noise synthesis.

    Returns:
        4D NumPy array with shape ``(n_frames, Z, Y, X)``.
    """
    cfg = tracking_result.config
    nz, ny, nx = cfg.shape_zyx
    sigmas_vox = _blob_sigmas_vox(diameter_z_um, diameter_xy_um, cfg.voxel_um)
    rng = np.random.default_rng(seed)
    stack = np.zeros((cfg.n_frames, nz, ny, nx), dtype=np.float32)

    dets = tracking_result.detections
    for _frame_key, group in dets.groupby("frame", sort=False):
        t = int(group["frame"].iloc[0])
        if 0 <= t < cfg.n_frames:
            frame_vol = stack[t]
            zs = group["z"].to_numpy(dtype=np.float64)
            ys = group["y"].to_numpy(dtype=np.float64)
            xs = group["x"].to_numpy(dtype=np.float64)
            peaks = group["max_intensity"].to_numpy(dtype=np.float64)
            for idx in range(len(zs)):
                _stamp_gaussian_blob(
                    frame_vol,
                    float(zs[idx]),
                    float(ys[idx]),
                    float(xs[idx]),
                    float(peaks[idx]),
                    sigmas_vox,
                )

    if background_level > 0.0:
        stack += np.float32(background_level)
    if gaussian_noise_std > 0.0:
        stack += rng.normal(0.0, gaussian_noise_std, size=stack.shape).astype(np.float32)

    stack = np.maximum(stack, 0.0)
    if as_uint16:
        return np.clip(np.rint(stack), 0.0, 65535.0).astype(np.uint16)
    return stack
