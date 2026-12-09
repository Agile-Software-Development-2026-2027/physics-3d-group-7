"""
Data models and configurations for apkit4d tracking and batching pipeline.
"""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.gpu import DEFAULT_VRAM_CAP_FRACTION, GpuMultiInstancePolicy
from apkit4d.core.roi import RegionOfInterest
from apkit4d.core.system import default_worker_count
from apkit4d.tracking.motion import compute_radius_from_side, compute_search_gate


class ExecutionBackend(StrEnum):
    """Execution backend for preprocessing, detection, and tracking."""

    AUTO = "auto"
    CPU_FAST = "cpu-fast"
    CPU_LEGACY = "cpu-legacy"
    GPU = "gpu"

    def to_cpu_backend(self) -> Literal["cpu_opt", "cpu_ref"]:
        """Resolve public engine enum to internal CPU backend identifier."""
        if self in (ExecutionBackend.CPU_FAST, ExecutionBackend.AUTO):
            return "cpu_opt"
        if self == ExecutionBackend.CPU_LEGACY:
            return "cpu_ref"
        raise NotImplementedError(
            "GPU execution backend is not yet available (scheduled for Plan 03). "
            "Use 'auto', 'cpu-fast', or 'cpu-legacy'."
        )


def resolve_cpu_backend(backend: ExecutionBackend | str) -> Literal["cpu_opt", "cpu_ref"]:
    """Normalize an ``ExecutionBackend`` or backend string to ``'cpu_opt'`` or ``'cpu_ref'``."""
    if isinstance(backend, ExecutionBackend):
        return backend.to_cpu_backend()
    if backend in ("cpu_opt", "cpu-fast", "auto"):
        return "cpu_opt"
    if backend in ("cpu_ref", "cpu-legacy"):
        return "cpu_ref"
    if backend == "gpu":
        return ExecutionBackend.GPU.to_cpu_backend()
    raise ValueError(
        f"Unsupported execution backend '{backend}'; expected 'auto', 'cpu-fast', 'cpu-legacy', or 'gpu'."
    )


class LinkerType(StrEnum):
    """Particle trajectory linking algorithm."""

    LAP = "lap"
    BROWNIAN = "brownian"
    CONAL = "conal"


class TrackingConfig(BaseModel):
    """Configuration parameters for particle tracking and trajectory linking.

    Attributes:
        max_dist_um: Search gate radius for frame-to-frame linking (in micrometers).
        max_gap: Maximum number of missing frames bridgeable during gap closing.
        gap_dist_um: Search radius per gap frame during gap closing (in micrometers).
        min_len: Minimum number of detection points required to retain a trajectory.
        velocity_smoothing: Weight of newly observed velocity in EMA update (0.0 = static).
        mc_resamples: Number of Monte Carlo resamples for connection stability (0 = disable).
        max_speed_um_s: Expected maximum physical velocity of particles (in micrometers/second).

    RefactorNote:
        This class if a refactor based on LinkParams from legacy
        Instead of using a dataclass, we use pydantic BaseModel for validation and serialization since
        why should we reinvent the wheel???
        Also the name was changed because parameters are a specific thing they are not meant to be used
        for data structures the name was confusing
        All the terminology was migrated to english and datatypes in comments follow their definition
        we basically do not use 0 to indicate a float (we use 0.0).
        The names of some variables, like vel_smooth, was extended (velocity_smoothing) we assume in
        programming that the less a filed is used the longer it's name should be more expressive.
        For some reasons everything but max_speed_um_s was included in the original implementation
        since we want to have as much as possible a single source of truth we included it here
        We chose to have them frozen because we do not want to have a situation where the parameters
        change in the middle of tracking, changing them this way requires recreating the object

    Note:
        max_speed_um_s is capped at 250.0, if it becomes a problem we can increment it but the original
        code seems to avoid going overe 250.0 so we will keep it as is for now.
    """

    model_config = ConfigDict(frozen=True)

    linker_type: LinkerType = Field(
        default=LinkerType.LAP,
        description="Linking algorithm to use ('lap', 'brownian', or 'conal').",
    )
    max_dist_um: float = Field(
        default=20.0,
        gt=0.0,
        description="Search gate radius for frame-to-frame linking in micrometers.",
    )
    max_gap: int = Field(
        default=3,
        ge=0,
        description="Maximum number of missing frames bridgeable during gap closing.",
    )
    gap_dist_um: float = Field(
        default=25.0,
        gt=0.0,
        description="Search radius per gap frame during gap closing in micrometers.",
    )
    min_len: int = Field(
        default=5,
        ge=2,
        description="Minimum number of detection points required to retain a trajectory.",
    )
    velocity_smoothing: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Exponential moving average velocity update weight in [0, 1].",
    )
    mc_resamples: int = Field(
        default=20,
        ge=0,
        description="Monte Carlo resamples for link stability estimation (0 to disable).",
    )
    max_speed_um_s: float = Field(
        default=250.0,
        gt=0.0,
        description="Maximum expected physical swimming speed in micrometers/second.",
    )
    use_auto_radius: bool = Field(
        default=False,
        description="Greedy linkers: compute max_dist_um automatically from side_fraction * XY side.",
    )
    side_fraction: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description="Greedy linkers: automatic search radius as a fraction of the analyzed XY side.",
    )
    max_angle_deg: float = Field(
        default=60.0,
        gt=0.0,
        le=180.0,
        description="Conal linker: half-angle of the directional search cone in degrees.",
    )
    inner_fraction: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Conal linker: inner sphere fraction of max_dist_um exempt from direction filtering.",
    )

    @classmethod
    def default_for(cls, linker_type: LinkerType) -> Self:
        """Return default configuration parameters tailored for ``linker_type``."""
        if linker_type == LinkerType.LAP:
            return cls(linker_type=LinkerType.LAP)
        return cls(linker_type=linker_type, min_len=2, max_gap=0)

    def resolve_for_context(
        self,
        *,
        dt_s: float | None = None,
        xy_side_um: float | None = None,
        explicit_max_dist: float | None = None,
        explicit_gap_dist: float | None = None,
    ) -> Self:
        """Resolve effective search radii for the configured linker and recording context.

        - For LAP: delegates to ``resolve_for_dt``.
        - For Brownian/Conal: uses ``explicit_max_dist`` if provided, else ``side_fraction * xy_side_um``
          when ``use_auto_radius`` is True, else ``max_dist_um``. Forces ``max_gap=0``.
        """
        if self.linker_type == LinkerType.LAP:
            return self.resolve_for_dt(
                dt_s,
                explicit_max_dist=explicit_max_dist,
                explicit_gap_dist=explicit_gap_dist,
            )

        if explicit_max_dist is not None:
            resolved_max_dist = float(explicit_max_dist)
        elif self.use_auto_radius:
            if xy_side_um is None:
                raise ValueError(
                    "Auto search radius requires XY volume dimensions, but none were available in metadata."
                )
            resolved_max_dist = compute_radius_from_side(xy_side_um, self.side_fraction)
        else:
            resolved_max_dist = self.max_dist_um

        if resolved_max_dist == self.max_dist_um and self.max_gap == 0:
            return self

        return type(self).model_validate(
            {
                **self.model_dump(),
                "max_dist_um": resolved_max_dist,
                "max_gap": 0,
            }
        )

    def resolve_for_dt(
        self,
        dt_s: float | None,
        explicit_max_dist: float | None = None,
        explicit_gap_dist: float | None = None,
    ) -> Self:
        """Resolve search gate radii from frame interval ``dt_s`` and ``max_speed_um_s``.

        ``explicit_max_dist`` takes precedence over ``max_speed_um_s * dt_s``. When
        ``explicit_gap_dist`` is omitted and either ``explicit_max_dist`` or ``dt_s`` is
        provided, ``gap_dist_um`` defaults to ``1.25 * resolved_max_dist``.
        """
        if explicit_max_dist is not None:
            resolved_max_dist = float(explicit_max_dist)
        elif dt_s is not None:
            resolved_max_dist = compute_search_gate(dt_s, self.max_speed_um_s)
        else:
            resolved_max_dist = self.max_dist_um

        if explicit_gap_dist is not None:
            resolved_gap_dist = float(explicit_gap_dist)
        elif explicit_max_dist is not None or dt_s is not None:
            resolved_gap_dist = 1.25 * resolved_max_dist
        else:
            resolved_gap_dist = self.gap_dist_um

        if resolved_max_dist == self.max_dist_um and resolved_gap_dist == self.gap_dist_um:
            return self

        return type(self).model_validate(
            {
                **self.model_dump(),
                "max_dist_um": resolved_max_dist,
                "gap_dist_um": resolved_gap_dist,
            }
        )


class BatchConfig(BaseModel):
    """Configuration parameters for batch blob detection across frames.

    Attributes:
        workers: Number of parallel worker processes.
        chunk_size: Number of frames assigned to each worker task chunk.
        output_format: Storage table format ('parquet' or 'csv').
        ram_per_worker_gb: Estimated RAM per worker in gigabytes for memory capping.
        ram_cap_fraction: Maximum fraction of available RAM allowed for workers.

    RefactorNote:
        Pydantic BaseModel configuration following the TrackingConfig architecture.
        Replaces hardcoded worker counts and chunk sizes from legacy ``batch.py``.
        Frozen model ensures immutable settings during batch execution.
    """

    model_config = ConfigDict(frozen=True)

    workers: int = Field(
        default_factory=default_worker_count,
        ge=1,
        description="Number of parallel worker processes to use.",
    )
    chunk_size: int = Field(
        default=10,
        ge=1,
        description="Number of frames assigned to each worker task chunk.",
    )
    output_format: str = Field(
        default="parquet",
        description="Format of the output table ('parquet' or 'csv').",
    )
    ram_per_worker_gb: float = Field(
        default=1.2,
        gt=0.0,
        description="Estimated RAM consumption per worker in gigabytes.",
    )
    ram_cap_fraction: float = Field(
        default=0.6,
        gt=0.0,
        le=1.0,
        description="Fraction of available system RAM allowed for worker processes.",
    )
    backend: ExecutionBackend = Field(
        default=ExecutionBackend.CPU_FAST,
        description="Execution backend ('auto', 'cpu-fast', 'cpu-legacy', or 'gpu').",
    )
    gpu_device_id: int = Field(
        default=0,
        ge=0,
        description="CUDA device index when GPU execution is active.",
    )
    gpu_mem_fraction: float = Field(
        default=DEFAULT_VRAM_CAP_FRACTION,
        gt=0.0,
        le=1.0,
        description="Maximum fraction of GPU VRAM allowed for CuPy.",
    )
    gpu_multi_instance_policy: GpuMultiInstancePolicy = Field(
        default=GpuMultiInstancePolicy.COORDINATE,
        description="Policy when multiple apkit4d processes share a GPU ('coordinate' or 'fallback-cpu').",
    )


class DetectionConfig(BaseModel):
    """Configuration for blob detection.

    Attributes:
        LOG_THRESHOLD_MIN: Minimum allowed value for the LoG threshold
        LOG_THRESHOLD_MAX: Maximum allowed value for the LoG threshold
        diameter_xy_um: Expected blob size for the LoG filter scale along the X and Y axes.
                        Affects how far apart detected seeds must be.
        diameter_z_um: Expected blob size for the LoG filter scale along the Z axis.
                       Usually elongated w.r.t. the X and Y axes.
        threshold: -LoG response threshold over the preprocessed volume in [0, 1]
        split: Minimum tolerated distance between the seeds, expressed as a fraction
               of the diameter. Below 1.0 the cell breaks down in more cells in the
               direction of Z. (misurato sul file LF4D 10x: a 0.6 il 32% dei blob ha un
               vicino a meno di 8 µm in XY, a 1.0 il 5%)
        grow_frac: Boundary of a segmented (via watershedding) region, expressed as a fraction of the peak.
        min_volume_um3: Min volume of a blob. Blobs with volume under this constraint are filtered out.
        max_volume_um3: Max volume of a blob. Blobs with volume above this constraint are filtered out.
    """

    model_config = ConfigDict(frozen=True)

    LOG_THRESHOLD_MIN: ClassVar[float] = 0.0
    LOG_THRESHOLD_MAX: ClassVar[float] = 5.0

    diameter_xy_um: float = Field(
        default=15.0,
        ge=1.0,
        description="""
        Expected blob size for the LoG filter scale along the X and Y axes.
        Affects how far apart detected seeds must be.
        """.replace("\n", ""),
    )
    diameter_z_um: float = Field(
        default=70.0,
        ge=1.0,
        description="""
        Expected blob size for the LoG filter scale along the Z axis.
        Usually elongated w.r.t. the X and Y axes.
        """.replace("\n", ""),
    )

    threshold: float = Field(
        default=0.1,
        ge=LOG_THRESHOLD_MIN,
        le=LOG_THRESHOLD_MAX,
        description="-LoG response threshold over the preprocessed volume in [0, 1]",
    )

    split: float = Field(
        default=1.0,
        ge=0.1,
        description="""
        Minimum tolerated distance between the seeds, expressed as a fraction of the diameter.
        Below 1.0 the cell breaks down in more cells in the direction of Z.
        """.replace("\n", ""),
    )

    grow_frac: float = Field(
        default=0.3,
        ge=0.01,
        description="Boundary of a segmented (via watershedding) region, expressed as a fraction of the peak",
    )

    min_volume_um3: float = Field(
        default=200.0,
        ge=0.0,
        description="Min volume of a blob. Blobs with volume under this constraint are filtered out.",
    )

    max_volume_um3: float = Field(
        default=1e6,
        ge=0.0,
        description="Min volume of a blob. Blobs with volume under this constraint are filtered out.",
    )


class BgMode(StrEnum):
    """Background removal strategy to use during preprocessing.

    RefactorNote:
        BgMode was updated to inherit from enum.StrEnum, this allows native string representation,
        JSON serialization while maintaining backward compatibility with enum comparison.
    """

    NONE = "None"
    PERCENTILE_PER_SLICE = "Percentile per slice"
    WIDE_GAUSSIAN = "Wide Gaussian"


class PreprocessingConfig(BaseModel):
    """Configuration for preprocessing a volume raw volume after ROI selection.

    Attributes:
        denoise_xy_scale_um: Scale of the Gaussian smoothing denoise along the X, Y axes.
        denoise_z_scale_um: Scale of the Gaussian smoothing denoise along the Z axis (anisotropic).
        bg_mode: Background removal strategy.
        bg_percentile: The percentile for BgMode.PERCENTILE_PER_SLICE.
        bg_sigma_xy_um: Sigma scale for the Gaussian smoothing applied when bg_mode is BgMode.WIDE_GAUSSIAN.
        normalization_enabled: Whether normalization of the volume from [lo, hi] to [0, 1] is enabled.
        lowest_intensity: Intensity lower bound for window normalization.
        lowest_intensity: Intensity upper bound for window normalization.
        logarithmic_compression_enabled: Whether logarithmic compression is enabled. Logarithmic
                                         compression dims bright peaks and highlights dim details.
        gamma_correction_to_apply: If γ = 1 nothing changes, if γ < 1.0 brightens mid-tones,
                                   if γ > 1.0 darkens mid-tones.
        clahe_enabled: Whether Contrast Limited Adaptive Histogram Equalization is enabled.
        clahe_clip: Controls noise amplification with CLAHE.
        clahe_kernel_xy_um: Size micrometers of the local neighborhood (tile) used in CLAHE.
    """

    model_config = ConfigDict(frozen=True)

    denoise_xy_scale_um: float = Field(
        default=0.0, ge=0.0, description="Scale of the Gaussian smoothing denoise along the X, Y axes."
    )
    denoise_z_scale_um: float = Field(
        default=0.0,
        ge=0.0,
        description="Scale of the Gaussian smoothing denoise along the Z axis (anisotropic).",
    )

    bg_mode: BgMode = Field(default=BgMode.NONE, description="Background removal strategy.")
    bg_percentile: float = Field(
        default=50.0, ge=0.0, le=100.0, description="The percentile for BgMode.PERCENTILE_PER_SLICE."
    )
    bg_sigma_xy_um: float = Field(
        default=60.0,
        ge=1.0,
        description="Sigma scale for the Gaussing smoothing applied when bg_mode is BgMode.WIDE_GAUSSIAN.",
    )

    normalization_enabled: bool = Field(
        default=True, description="Whether normalization of the volume from [lo, hi] to [0, 1] is enabled."
    )
    lowest_intensity: float = Field(
        default=0.0, ge=0.0, description="Intensity lower bound for window normalization."
    )
    highest_intensity: float = Field(
        default=1000.0, ge=0.0, description="Intensity upper bound for window normalization."
    )

    logarithmic_compression_enabled: bool = Field(
        default=False,
        description="Whether logarithmic compression is enabled. "
        "Logarithmic compression dims bright peaks and highlights dim details.",
    )

    gamma_correction_to_apply: float = Field(
        default=1.0,
        ge=0.1,
        description="If γ = 1 nothing changes, if γ < 1.0 brightens mid-tones, if γ > 1.0 darkens mid-tones.",
    )

    clahe_enabled: bool = Field(
        default=False, description="Whether Contrast Limited Adaptive Histogram Equalization is enabled."
    )
    clahe_clip: float = Field(
        default=0.01, ge=0.001, le=1.0, description="Controls noise amplification with CLAHE."
    )
    clahe_kernel_xy_um: float = Field(
        default=150.0, ge=0.0, description="Size micrometers of the local neighborhood (tile) used in CLAHE."
    )


class RoiConfig(BaseModel):
    """Configuration for the region of interest and frame range."""

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
    )

    x_min: float | None = Field(
        default=None,
        description="Minimum X coordinate. If None, no lower X bound is applied.",
    )
    x_max: float | None = Field(
        default=None,
        description="Maximum X coordinate. If None, no upper X bound is applied.",
    )
    y_min: float | None = Field(
        default=None,
        description="Minimum Y coordinate. If None, no lower Y bound is applied.",
    )
    y_max: float | None = Field(
        default=None,
        description="Maximum Y coordinate. If None, no upper Y bound is applied.",
    )
    z_min: float | None = Field(
        default=None,
        description="Minimum Z coordinate. If None, no lower Z bound is applied.",
    )
    z_max: float | None = Field(
        default=None,
        description="Maximum Z coordinate. If None, no upper Z bound is applied.",
    )
    t0: int | None = Field(
        default=None,
        description="Start frame index. If None, starts from the first frame.",
    )
    t1: int | None = Field(
        default=None,
        description="End frame index. If None, runs until the last frame.",
    )

    def with_region(self, region: RegionOfInterest | None) -> Self:
        """Return a copy with the specified spatial region of interest."""
        if region is None:
            return self.model_copy(
                update={
                    "x_min": None,
                    "x_max": None,
                    "y_min": None,
                    "y_max": None,
                    "z_min": None,
                    "z_max": None,
                }
            )

        return self.model_copy(
            update={
                "x_min": region.x_min,
                "x_max": region.x_max,
                "y_min": region.y_min,
                "y_max": region.y_max,
                "z_min": region.z_min,
                "z_max": region.z_max,
            }
        )

    def with_frame_range(self, frame_range: FrameRange | None) -> Self:
        """Return a copy with the specified temporal frame range."""
        if frame_range is None:
            return self.model_copy(
                update={
                    "t0": None,
                    "t1": None,
                }
            )

        return self.model_copy(
            update={
                "t0": frame_range.start,
                "t1": frame_range.end,
            }
        )

    @property
    def region(self) -> RegionOfInterest | None:
        """Build a RegionOfInterest from spatial bounds, or None if unset."""
        if (
            self.x_min is None
            or self.x_max is None
            or self.y_min is None
            or self.y_max is None
            or self.z_min is None
            or self.z_max is None
        ):
            return None

        return RegionOfInterest(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            z_min=self.z_min,
            z_max=self.z_max,
        )

    @property
    def frame_range(self) -> FrameRange | None:
        """Build a FrameRange from temporal bounds, or None if unset."""
        if self.t0 is None or self.t1 is None:
            return None

        return FrameRange(
            start=self.t0,
            end=self.t1,
        )
