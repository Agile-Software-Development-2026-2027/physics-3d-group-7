"""GPU discovery, VRAM budgeting, cross-process coordination, and fallback runtime.

This module provides the foundational CUDA/CuPy runtime infrastructure for
``apkit4d`` while maintaining zero hard dependency on CuPy. On CPU-only
installations, every discovery and guard API degrades cleanly without raising
import errors.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import platformdirs
import psutil

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

# VRAM reservation and estimation constants (Plan 03 Sections 3.2, 3.4, 3.5).
DEFAULT_VRAM_CAP_FRACTION: float = 0.75
CLI_MIN_RESERVE_BYTES: int = 512 * 1024 * 1024
CLI_RESERVE_FRACTION: float = 0.15
GUI_MIN_RESERVE_BYTES: int = 1024 * 1024 * 1024
GUI_RESERVE_FRACTION: float = 0.20
FRAME_PEAK_BYTES_PER_VOXEL: int = 18
MAX_VOXELS_PER_KERNEL_LAUNCH: int = 64_000_000
TILE_BUDGET_UTILIZATION: float = 0.75

_BYTES_PER_GIB: float = float(1024**3)

_CUPY_MODULE: Any | None = None
_CUPY_IMPORT_ATTEMPTED: bool = False
_CUPY_IMPORT_ERROR: str | None = None


class GpuMultiInstancePolicy(StrEnum):
    """Policy for handling concurrent ``apkit4d`` processes sharing a GPU."""

    COORDINATE = "coordinate"
    FALLBACK_CPU = "fallback-cpu"


class GpuLeaseContentionError(RuntimeError):
    """Raised when a GPU lease cannot be acquired under the active policy."""


def _format_cuda_version(version_int: int) -> str:
    """Format a CUDA integer version (e.g. ``13040``) as ``'13.4'``."""
    if version_int <= 0:
        return "unknown"
    major = version_int // 1000
    minor = (version_int % 1000) // 10
    return f"{major}.{minor}"


def import_cupy() -> Any | None:
    """Lazily import and cache the ``cupy`` module.

    Returns:
        The imported ``cupy`` module if available, or ``None`` if CuPy is not
        installed or failed to initialize.
    """
    global _CUPY_IMPORT_ATTEMPTED, _CUPY_IMPORT_ERROR, _CUPY_MODULE
    if _CUPY_IMPORT_ATTEMPTED:
        return _CUPY_MODULE

    _CUPY_IMPORT_ATTEMPTED = True
    try:
        _CUPY_MODULE = importlib.import_module("cupy")
        _CUPY_IMPORT_ERROR = None
        logger.debug("Loaded CuPy %s", getattr(_CUPY_MODULE, "__version__", "unknown"))
    except Exception as exc:  # pragma: no cover - error types vary across platforms
        _CUPY_MODULE = None
        _CUPY_IMPORT_ERROR = str(exc)
        logger.debug("CuPy unavailable: %s", exc)
    return _CUPY_MODULE


def reset_cupy_cache() -> None:
    """Reset the cached lazy CuPy import state (primarily for unit tests)."""
    global _CUPY_IMPORT_ATTEMPTED, _CUPY_IMPORT_ERROR, _CUPY_MODULE
    _CUPY_MODULE = None
    _CUPY_IMPORT_ATTEMPTED = False
    _CUPY_IMPORT_ERROR = None


def cupy_import_error() -> str | None:
    """Return the cached CuPy import error message, or ``None`` if not failed."""
    return _CUPY_IMPORT_ERROR


def is_cupy_installed() -> bool:
    """Return ``True`` if CuPy can be imported in the current environment."""
    return import_cupy() is not None


def is_cuda_available(*, cupy_module: Any | None = None) -> bool:
    """Return ``True`` if CuPy is available and at least one CUDA device exists."""
    cp = cupy_module if cupy_module is not None else import_cupy()
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("CUDA device count probe failed: %s", exc)
        return False


@dataclass(frozen=True)
class GpuInfo:
    """Immutable snapshot of a discovered CUDA GPU device."""

    device_id: int
    name: str
    total_vram_bytes: int
    free_vram_bytes: int
    compute_capability: tuple[int, int]
    cuda_runtime_version: int = 0
    cuda_driver_version: int = 0
    cupy_version: str = "unknown"

    @property
    def total_vram_gb(self) -> float:
        """Total device VRAM in GiB."""
        return self.total_vram_bytes / _BYTES_PER_GIB

    @property
    def free_vram_gb(self) -> float:
        """Currently free device VRAM in GiB."""
        return self.free_vram_bytes / _BYTES_PER_GIB

    @property
    def compute_capability_str(self) -> str:
        """Compute capability formatted as ``'<major>.<minor>'``."""
        return f"{self.compute_capability[0]}.{self.compute_capability[1]}"

    @property
    def cuda_runtime_version_str(self) -> str:
        """CUDA runtime version formatted as ``'<major>.<minor>'``."""
        return _format_cuda_version(self.cuda_runtime_version)

    @property
    def cuda_driver_version_str(self) -> str:
        """CUDA driver version formatted as ``'<major>.<minor>'``."""
        return _format_cuda_version(self.cuda_driver_version)

    def summary_label(self) -> str:
        """Return a concise human-readable label suitable for settings dialogs."""
        return (
            f"{self.name} ({self.free_vram_gb:.1f} / {self.total_vram_gb:.1f} GB free, "
            f"CUDA {self.cuda_runtime_version_str})"
        )

    def to_telemetry_dict(self) -> dict[str, Any]:
        """Serialize GPU metadata for pipeline parameter/telemetry JSON logs."""
        return {
            "device_id": self.device_id,
            "name": self.name,
            "total_vram_bytes": self.total_vram_bytes,
            "free_vram_bytes": self.free_vram_bytes,
            "compute_capability": self.compute_capability_str,
            "cuda_runtime_version": self.cuda_runtime_version_str,
            "cuda_driver_version": self.cuda_driver_version_str,
            "cupy_version": self.cupy_version,
        }


@dataclass(frozen=True)
class GpuAvailability:
    """Structured GPU availability report for UI tooltips and CLI validation."""

    available: bool
    devices: tuple[GpuInfo, ...] = ()
    reason: str | None = None


def _parse_compute_capability(props: dict[str, Any], device: Any) -> tuple[int, int]:
    """Extract ``(major, minor)`` compute capability from CuPy device metadata."""
    if "major" in props and "minor" in props:
        return (int(props["major"]), int(props["minor"]))
    cc_raw = str(getattr(device, "compute_capability", "00"))
    if len(cc_raw) >= 2 and cc_raw.isdigit():
        return (int(cc_raw[:-1]), int(cc_raw[-1]))
    return (0, 0)


def _read_single_gpu_info(cp: Any, device_id: int) -> GpuInfo:
    """Query hardware properties and live memory info for one CUDA device."""
    props: dict[str, Any] = cp.cuda.runtime.getDeviceProperties(device_id)
    raw_name = props.get("name", f"CUDA Device {device_id}")
    name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)

    device = cp.cuda.Device(device_id)
    free_bytes, total_bytes = device.mem_info
    compute_capability = _parse_compute_capability(props, device)

    try:
        runtime_ver = int(cp.cuda.runtime.runtimeGetVersion())
    except Exception:
        runtime_ver = 0
    try:
        driver_ver = int(cp.cuda.runtime.driverGetVersion())
    except Exception:
        driver_ver = 0

    return GpuInfo(
        device_id=device_id,
        name=name,
        total_vram_bytes=int(total_bytes),
        free_vram_bytes=int(free_bytes),
        compute_capability=compute_capability,
        cuda_runtime_version=runtime_ver,
        cuda_driver_version=driver_ver,
        cupy_version=str(getattr(cp, "__version__", "unknown")),
    )


def discover_gpus(*, cupy_module: Any | None = None) -> tuple[GpuInfo, ...]:
    """Discover all accessible CUDA GPUs and return their live snapshots.

    Returns an empty tuple when CuPy is not installed, no CUDA devices are
    present, or the CUDA driver returns an error.
    """
    return probe_gpu_availability(cupy_module=cupy_module).devices


def get_gpu_info(device_id: int = 0, *, cupy_module: Any | None = None) -> GpuInfo | None:
    """Return a live ``GpuInfo`` snapshot for ``device_id``, or ``None``."""
    if device_id < 0:
        return None
    cp = cupy_module if cupy_module is not None else import_cupy()
    if cp is None:
        return None
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
        if device_id >= count:
            return None
        return _read_single_gpu_info(cp, device_id)
    except Exception as exc:
        logger.warning("Failed to query CUDA device %d: %s", device_id, exc)
        return None


def probe_gpu_availability(*, cupy_module: Any | None = None) -> GpuAvailability:
    """Probe CUDA availability and return devices plus any unavailability reason."""
    cp = cupy_module if cupy_module is not None else import_cupy()
    if cp is None:
        detail = cupy_import_error()
        reason = (
            f"CuPy is not installed or failed to load ({detail})." if detail else "CuPy is not installed."
        )
        return GpuAvailability(available=False, devices=(), reason=reason)

    try:
        count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        logger.warning("CUDA runtime probe failed: %s", exc)
        return GpuAvailability(available=False, devices=(), reason=f"CUDA driver/runtime error: {exc}")

    if count <= 0:
        return GpuAvailability(available=False, devices=(), reason="No CUDA-capable GPU detected.")

    devices: list[GpuInfo] = []
    errors: list[str] = []
    for idx in range(count):
        try:
            devices.append(_read_single_gpu_info(cp, idx))
        except Exception as exc:
            logger.warning("Skipping CUDA device %d due to probe error: %s", idx, exc)
            errors.append(f"device {idx}: {exc}")

    if not devices:
        reason = "; ".join(errors) if errors else "No usable CUDA devices detected."
        return GpuAvailability(available=False, devices=(), reason=reason)

    return GpuAvailability(available=True, devices=tuple(devices), reason=None)


def estimate_frame_peak_vram(
    shape: tuple[int, ...],
    *,
    bytes_per_voxel: int = FRAME_PEAK_BYTES_PER_VOXEL,
) -> int:
    """Estimate peak GPU VRAM required to process a frame of ``shape``.

    Uses the Plan 03 heuristic ``PeakVRAM_frame(V) ≈ 18 * V`` bytes by default.
    """
    if not shape or any(dim < 0 for dim in shape):
        raise ValueError(f"Frame shape dimensions must be non-negative and non-empty; got {shape!r}.")
    if bytes_per_voxel <= 0:
        raise ValueError(f"bytes_per_voxel must be positive; got {bytes_per_voxel}.")
    return int(math.prod(shape)) * bytes_per_voxel


@dataclass(frozen=True)
class ZSlabPlan:
    """Execution plan for single-pass or overlapping Z-slab tiled GPU processing.

    Each entry in ``slices`` is a 4-tuple ``(core_z0, core_z1, ext_z0, ext_z1)``
    where ``[core_z0, core_z1)`` is the non-overlapping output region and
    ``[ext_z0, ext_z1)`` includes the overlap halo along Z.
    """

    fits_single_pass: bool
    can_tile: bool
    slab_z: int
    halo_z: int
    slices: tuple[tuple[int, int, int, int], ...]


def compute_z_slab_plan(
    shape: tuple[int, int, int],
    safe_budget_bytes: int,
    *,
    halo_z: int = 0,
    bytes_per_voxel: int = FRAME_PEAK_BYTES_PER_VOXEL,
    max_voxels_per_launch: int = MAX_VOXELS_PER_KERNEL_LAUNCH,
) -> ZSlabPlan:
    """Compute a single-pass or overlapping Z-slab tiling plan for a 3D volume.

    Enforces both the VRAM budget (using 75% of ``safe_budget_bytes`` per tiled
    slab) and the Windows WDDM TDR per-launch voxel cap.
    """
    z_dim, y_dim, x_dim = shape
    if z_dim <= 0 or y_dim <= 0 or x_dim <= 0:
        raise ValueError(f"Volume shape dimensions must be positive; got {shape!r}.")
    if halo_z < 0:
        raise ValueError(f"halo_z must be non-negative; got {halo_z}.")
    if safe_budget_bytes <= 0:
        return ZSlabPlan(fits_single_pass=False, can_tile=False, slab_z=0, halo_z=halo_z, slices=())

    total_voxels = z_dim * y_dim * x_dim
    peak_bytes = estimate_frame_peak_vram(shape, bytes_per_voxel=bytes_per_voxel)
    if peak_bytes <= safe_budget_bytes and total_voxels <= max_voxels_per_launch:
        return ZSlabPlan(
            fits_single_pass=True,
            can_tile=True,
            slab_z=z_dim,
            halo_z=halo_z,
            slices=((0, z_dim, 0, z_dim),),
        )

    slice_voxels = y_dim * x_dim
    slice_bytes = slice_voxels * bytes_per_voxel
    vram_max_ext_z = int(TILE_BUDGET_UTILIZATION * safe_budget_bytes) // slice_bytes
    tdr_max_ext_z = max_voxels_per_launch // slice_voxels
    max_ext_z = min(vram_max_ext_z, tdr_max_ext_z)

    min_ext_z = 2 * halo_z + 4
    if max_ext_z < min_ext_z:
        return ZSlabPlan(fits_single_pass=False, can_tile=False, slab_z=0, halo_z=halo_z, slices=())

    core_slab_z = max(1, max_ext_z - 2 * halo_z)
    intervals: list[tuple[int, int, int, int]] = []
    z0 = 0
    while z0 < z_dim:
        z1 = min(z_dim, z0 + core_slab_z)
        ext_z0 = max(0, z0 - halo_z)
        ext_z1 = min(z_dim, z1 + halo_z)
        intervals.append((z0, z1, ext_z0, ext_z1))
        z0 = z1

    return ZSlabPlan(
        fits_single_pass=False,
        can_tile=True,
        slab_z=core_slab_z,
        halo_z=halo_z,
        slices=tuple(intervals),
    )


class GpuMemoryGuard:
    """Live VRAM budget calculator and CuPy memory pool ceiling controller.

    Queries live device ``mem_info`` before allocating, reserves headroom for
    the OS desktop compositor and PyVista/VTK OpenGL textures when GUI mode is
    active, and applies a hard ceiling via ``MemoryPool.set_limit``.
    """

    def __init__(
        self,
        device_id: int = 0,
        *,
        gui_active: bool = False,
        vram_cap_fraction: float = DEFAULT_VRAM_CAP_FRACTION,
        active_vtk_volume_bytes: int = 0,
        cupy_module: Any | None = None,
    ) -> None:
        if device_id < 0:
            raise ValueError(f"device_id must be non-negative; got {device_id}.")
        if not (0.0 < vram_cap_fraction <= 1.0):
            raise ValueError(f"vram_cap_fraction must be in (0.0, 1.0]; got {vram_cap_fraction}.")
        if active_vtk_volume_bytes < 0:
            raise ValueError(f"active_vtk_volume_bytes must be non-negative; got {active_vtk_volume_bytes}.")

        self.device_id = device_id
        self.gui_active = gui_active
        self.vram_cap_fraction = vram_cap_fraction
        self.active_vtk_volume_bytes = active_vtk_volume_bytes
        self._cupy_override = cupy_module

    def _cp(self) -> Any:
        cp = self._cupy_override if self._cupy_override is not None else import_cupy()
        if cp is None:
            raise RuntimeError("CuPy is not available in this environment.")
        return cp

    def query_mem_info(self) -> tuple[int, int]:
        """Return live ``(free_bytes, total_bytes)`` for the configured GPU."""
        cp = self._cp()
        free_bytes, total_bytes = cp.cuda.Device(self.device_id).mem_info
        return int(free_bytes), int(total_bytes)

    def compute_reserve_bytes(self, total_bytes: int) -> int:
        """Compute mandatory OS/VTK VRAM headroom for the given total VRAM."""
        if self.gui_active:
            base = max(GUI_MIN_RESERVE_BYTES, int(GUI_RESERVE_FRACTION * total_bytes))
            return base + 2 * self.active_vtk_volume_bytes
        return max(CLI_MIN_RESERVE_BYTES, int(CLI_RESERVE_FRACTION * total_bytes))

    def compute_safe_budget(self, *, other_reservations_bytes: int = 0) -> int:
        """Compute the safe CuPy VRAM budget in bytes from live ``mem_info``."""
        if other_reservations_bytes < 0:
            raise ValueError(
                f"other_reservations_bytes must be non-negative; got {other_reservations_bytes}."
            )
        free_bytes, total_bytes = self.query_mem_info()
        reserve = self.compute_reserve_bytes(total_bytes)
        available = max(0, free_bytes - reserve - other_reservations_bytes)
        user_cap = int(total_bytes * self.vram_cap_fraction)
        return min(user_cap, available)

    def apply_pool_limit(self, *, other_reservations_bytes: int = 0) -> int:
        """Apply the computed safe VRAM budget to CuPy's default memory pool."""
        cp = self._cp()
        budget = self.compute_safe_budget(other_reservations_bytes=other_reservations_bytes)
        pool = cp.get_default_memory_pool()
        pool.set_limit(size=budget)
        logger.debug(
            "Applied CuPy memory pool limit on GPU %d: %.2f GiB (gui_active=%s, cap=%.0f%%)",
            self.device_id,
            budget / _BYTES_PER_GIB,
            self.gui_active,
            self.vram_cap_fraction * 100.0,
        )
        return budget

    def release_memory_pools(self, *, include_pinned: bool = False) -> None:
        """Release cached unused blocks from CuPy memory pools.

        Safe to call even when CuPy is unavailable or the CUDA context has
        already faulted.
        """
        cp = self._cupy_override if self._cupy_override is not None else import_cupy()
        if cp is None:
            return
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as exc:
            logger.debug("Failed to release CuPy default memory pool: %s", exc)
        if include_pinned:
            try:
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception as exc:
                logger.debug("Failed to release CuPy pinned memory pool: %s", exc)

    def fits_frame(
        self,
        shape: tuple[int, ...],
        *,
        other_reservations_bytes: int = 0,
        bytes_per_voxel: int = FRAME_PEAK_BYTES_PER_VOXEL,
    ) -> bool:
        """Return ``True`` if a frame of ``shape`` fits inside the safe VRAM budget."""
        needed = estimate_frame_peak_vram(shape, bytes_per_voxel=bytes_per_voxel)
        budget = self.compute_safe_budget(other_reservations_bytes=other_reservations_bytes)
        return needed <= budget

    def __enter__(self) -> GpuMemoryGuard:
        self.apply_pool_limit()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release_memory_pools()


def _try_lock_file_nonblocking(fd: int) -> bool:
    """Attempt a non-blocking exclusive OS advisory lock on ``fd``."""
    if sys.platform == "win32":
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _unlock_file(fd: int) -> None:
    """Release an OS advisory lock on ``fd``."""
    if sys.platform == "win32":
        with suppress(OSError):
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)


def _open_lock_fd(path: Path) -> int:
    """Open (and ensure at least 1 byte exists in) an advisory lock file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR)
    if os.fstat(fd).st_size == 0:
        os.write(fd, b"0")
    return fd


@dataclass(frozen=True)
class GpuLease:
    """Active GPU execution lease held by the current process."""

    device_id: int
    pid: int
    estimated_vram_bytes: int
    _has_waiters_fn: Callable[[], bool]

    def has_other_waiters(self) -> bool:
        """Return ``True`` if another live process is waiting for this GPU."""
        return self._has_waiters_fn()


class GpuLeaseManager:
    """Cross-process GPU lease and VRAM reservation coordinator.

    Coordinates concurrent ``apkit4d`` GUI/CLI processes using OS advisory file
    locks and a JSON state file stored in ``platformdirs.user_runtime_dir``.
    Stale entries from crashed processes are pruned automatically via
    ``psutil.pid_exists``.
    """

    def __init__(
        self,
        device_id: int = 0,
        *,
        policy: GpuMultiInstancePolicy = GpuMultiInstancePolicy.COORDINATE,
        runtime_dir: Path | None = None,
        pid: int | None = None,
        pid_exists_fn: Callable[[int], bool] | None = None,
    ) -> None:
        if device_id < 0:
            raise ValueError(f"device_id must be non-negative; got {device_id}.")
        self.device_id = device_id
        self.policy = policy
        self._runtime_dir = (
            runtime_dir if runtime_dir is not None else Path(platformdirs.user_runtime_dir("apkit4d"))
        )
        self._pid = pid if pid is not None else os.getpid()
        self._pid_exists = pid_exists_fn if pid_exists_fn is not None else psutil.pid_exists

    @property
    def lock_path(self) -> Path:
        """Path to the exclusive GPU chunk lease lock file."""
        return self._runtime_dir / f"gpu_device_{self.device_id}.lock"

    @property
    def state_path(self) -> Path:
        """Path to the cross-process VRAM reservation JSON file."""
        return self._runtime_dir / f"gpu_device_{self.device_id}_state.json"

    @property
    def _state_lock_path(self) -> Path:
        return self._runtime_dir / f"gpu_device_{self.device_id}_state.lock"

    @contextmanager
    def _lock_state(self, *, timeout_s: float = 5.0) -> Generator[None]:
        """Acquire a short-lived lock protecting reads/writes to ``state_path``."""
        fd = _open_lock_fd(self._state_lock_path)
        deadline = time.monotonic() + timeout_s
        acquired = False
        try:
            while True:
                if _try_lock_file_nonblocking(fd):
                    acquired = True
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for GPU state lock {self._state_lock_path}.")
                time.sleep(0.01)
            yield
        finally:
            if acquired:
                _unlock_file(fd)
            os.close(fd)

    def _read_and_prune_state(self) -> dict[str, Any]:
        """Load the JSON state file and prune any entries belonging to dead PIDs."""
        state: dict[str, Any] = {"reservations": {}, "waiters": []}
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state["reservations"] = dict(loaded.get("reservations", {}))
                    state["waiters"] = list(loaded.get("waiters", []))
            except (OSError, ValueError) as exc:
                logger.debug("Resetting unreadable GPU state file %s: %s", self.state_path, exc)

        pruned_reservations: dict[str, dict[str, Any]] = {}
        for pid_str, entry in state["reservations"].items():
            try:
                pid_val = int(pid_str)
            except ValueError:
                continue
            if self._pid_exists(pid_val) and isinstance(entry, dict):
                pruned_reservations[str(pid_val)] = entry

        pruned_waiters: list[str] = []
        seen_waiters: set[str] = set()
        for pid_str in state["waiters"]:
            try:
                pid_val = int(pid_str)
            except ValueError:
                continue
            key = str(pid_val)
            if key not in seen_waiters and self._pid_exists(pid_val):
                seen_waiters.add(key)
                pruned_waiters.append(key)

        return {"reservations": pruned_reservations, "waiters": pruned_waiters}

    def _write_state(self, state: dict[str, Any]) -> None:
        """Persist state atomically to ``state_path``."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(f".{self._pid}.tmp")
        tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def other_reserved_bytes(self) -> int:
        """Return total VRAM bytes reserved by other live ``apkit4d`` processes."""
        with self._lock_state():
            state = self._read_and_prune_state()
            self._write_state(state)
            self_key = str(self._pid)
            return sum(
                int(entry.get("estimated_vram_bytes", 0))
                for pid_str, entry in state["reservations"].items()
                if pid_str != self_key
            )

    def has_other_waiters(self) -> bool:
        """Return ``True`` if another live process is currently waiting on the lease."""
        with self._lock_state():
            state = self._read_and_prune_state()
            self_key = str(self._pid)
            return any(pid_str != self_key for pid_str in state["waiters"])

    def register_reservation(self, estimated_vram_bytes: int) -> None:
        """Record this process's active VRAM reservation in the shared state file."""
        if estimated_vram_bytes < 0:
            raise ValueError(f"estimated_vram_bytes must be non-negative; got {estimated_vram_bytes}.")
        with self._lock_state():
            state = self._read_and_prune_state()
            state["reservations"][str(self._pid)] = {
                "estimated_vram_bytes": int(estimated_vram_bytes),
                "timestamp": time.time(),
            }
            self._write_state(state)

    def release_reservation(self) -> None:
        """Remove this process's VRAM reservation from the shared state file."""
        with self._lock_state():
            state = self._read_and_prune_state()
            state["reservations"].pop(str(self._pid), None)
            self._write_state(state)

    def _set_waiting(self, waiting: bool) -> None:
        with self._lock_state():
            state = self._read_and_prune_state()
            self_key = str(self._pid)
            waiters: list[str] = [w for w in state["waiters"] if w != self_key]
            if waiting:
                waiters.append(self_key)
            state["waiters"] = waiters
            self._write_state(state)

    @contextmanager
    def acquire_lease(
        self,
        estimated_vram_bytes: int,
        *,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.05,
    ) -> Generator[GpuLease]:
        """Acquire a cross-process GPU execution lease.

        Under ``GpuMultiInstancePolicy.COORDINATE``, blocks up to ``timeout_s``
        while advertising itself as a waiter so the active holder can yield.
        Under ``GpuMultiInstancePolicy.FALLBACK_CPU``, fails immediately with
        ``GpuLeaseContentionError`` if another process holds the lease.
        """
        if estimated_vram_bytes < 0:
            raise ValueError(f"estimated_vram_bytes must be non-negative; got {estimated_vram_bytes}.")

        fd = _open_lock_fd(self.lock_path)
        acquired = False
        marked_waiting = False
        try:
            if _try_lock_file_nonblocking(fd):
                acquired = True
            elif self.policy == GpuMultiInstancePolicy.FALLBACK_CPU:
                raise GpuLeaseContentionError(
                    f"GPU {self.device_id} is currently busy in another apkit4d instance "
                    "(policy=fallback-cpu)."
                )
            else:
                self._set_waiting(True)
                marked_waiting = True
                deadline = time.monotonic() + timeout_s
                while not acquired:
                    if _try_lock_file_nonblocking(fd):
                        acquired = True
                        break
                    if time.monotonic() >= deadline:
                        raise GpuLeaseContentionError(
                            f"Timed out after {timeout_s:.1f}s waiting for GPU {self.device_id} lease."
                        )
                    time.sleep(poll_interval_s)

            if marked_waiting:
                self._set_waiting(False)
                marked_waiting = False

            self.register_reservation(estimated_vram_bytes)
            yield GpuLease(
                device_id=self.device_id,
                pid=self._pid,
                estimated_vram_bytes=estimated_vram_bytes,
                _has_waiters_fn=self.has_other_waiters,
            )
        finally:
            if marked_waiting:
                self._set_waiting(False)
            if acquired:
                self.release_reservation()
                _unlock_file(fd)
            os.close(fd)


def is_oom_error(exc: BaseException) -> bool:
    """Return ``True`` if ``exc`` represents a CUDA / CuPy out-of-memory error."""
    exc_type = type(exc)
    name = exc_type.__name__
    if name == "OutOfMemoryError":
        return True
    message = str(exc).lower()
    return "out of memory" in message or "cudaerrormemoryallocation" in message


def is_cuda_runtime_error(exc: BaseException) -> bool:
    """Return ``True`` if ``exc`` is a recoverable CUDA / CuPy / lease error."""
    if isinstance(exc, GpuLeaseContentionError) or is_oom_error(exc):
        return True
    exc_type = type(exc)
    name = exc_type.__name__
    module = getattr(exc_type, "__module__", "")
    cuda_error_names = {
        "CUDARuntimeError",
        "NvrtcError",
        "CuModuleError",
        "CuBlasError",
        "CuFFTError",
    }
    if name in cuda_error_names:
        return True
    return module.startswith("cupy.") and "error" in name.lower()


@dataclass(frozen=True)
class GpuExecutionResult[T]:
    """Outcome of a GPU-with-CPU-fallback execution."""

    value: T
    used_gpu: bool
    tiled: bool = False
    fallback_reason: str | None = None


class GpuSessionState:
    """Tracks whether the GPU circuit breaker has tripped during a session."""

    def __init__(self) -> None:
        self._fallback_active: bool = False
        self._fallback_reason: str | None = None

    @property
    def fallback_active(self) -> bool:
        """Whether the session has permanently fallen back to CPU."""
        return self._fallback_active

    @property
    def fallback_reason(self) -> str | None:
        """Reason recorded when GPU fallback was triggered, if any."""
        return self._fallback_reason

    def mark_fallback(self, reason: str) -> None:
        """Trip the session circuit breaker and record ``reason``."""
        self._fallback_active = True
        self._fallback_reason = reason

    def reset(self) -> None:
        """Clear the session fallback state."""
        self._fallback_active = False
        self._fallback_reason = None


def run_with_gpu_fallback[T](
    gpu_fn: Callable[[], T],
    cpu_fn: Callable[[], T],
    *,
    gpu_tiled_fn: Callable[[], T] | None = None,
    memory_guard: GpuMemoryGuard | None = None,
    session_state: GpuSessionState | None = None,
) -> GpuExecutionResult[T]:
    """Execute ``gpu_fn`` with automatic OOM tiling retry and CPU fallback.

    Non-CUDA programming exceptions (e.g. ``ValueError``, ``TypeError``) are
    propagated rather than swallowed.
    """
    if session_state is not None and session_state.fallback_active:
        return GpuExecutionResult(
            value=cpu_fn(),
            used_gpu=False,
            tiled=False,
            fallback_reason=session_state.fallback_reason,
        )

    try:
        return GpuExecutionResult(value=gpu_fn(), used_gpu=True, tiled=False)
    except Exception as exc:
        if not is_cuda_runtime_error(exc):
            raise

        if memory_guard is not None:
            memory_guard.release_memory_pools()

        final_exc: Exception = exc
        if is_oom_error(exc) and gpu_tiled_fn is not None:
            logger.warning("GPU OOM encountered (%s); retrying with Z-slab tiling.", exc)
            try:
                return GpuExecutionResult(value=gpu_tiled_fn(), used_gpu=True, tiled=True)
            except Exception as exc2:
                if not is_cuda_runtime_error(exc2):
                    raise
                if memory_guard is not None:
                    memory_guard.release_memory_pools()
                final_exc = exc2

        reason = str(final_exc) or type(final_exc).__name__
        logger.warning("GPU execution failed (%s); falling back to CPU.", reason)
        if session_state is not None:
            session_state.mark_fallback(reason)
        return GpuExecutionResult(
            value=cpu_fn(),
            used_gpu=False,
            tiled=False,
            fallback_reason=reason,
        )


def build_gpu_telemetry(
    *,
    requested_backend: str,
    effective_backend: str,
    gpu_device_id: int = 0,
    gpu_mem_fraction: float = DEFAULT_VRAM_CAP_FRACTION,
    gpu_multi_instance_policy: GpuMultiInstancePolicy = GpuMultiInstancePolicy.COORDINATE,
    fallback_reason: str | None = None,
    gpu_availability: GpuAvailability | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable execution and GPU telemetry payload for param logs."""
    availability = gpu_availability if gpu_availability is not None else probe_gpu_availability()
    selected_device: GpuInfo | None = None
    for device in availability.devices:
        if device.device_id == gpu_device_id:
            selected_device = device
            break

    return {
        "requested_backend": requested_backend,
        "effective_backend": effective_backend,
        "gpu_available": availability.available,
        "gpu_unavailable_reason": availability.reason,
        "gpu_device_id": gpu_device_id,
        "gpu_mem_fraction": gpu_mem_fraction,
        "gpu_multi_instance_policy": gpu_multi_instance_policy.value,
        "gpu_device": selected_device.to_telemetry_dict() if selected_device is not None else None,
        "execution_fallback": fallback_reason,
    }
