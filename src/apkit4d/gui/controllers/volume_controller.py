"""
Controller of the 3D view: shows the frames of the open recording.

The frame is read in a background thread, because reading takes time. Then it is mapped to a grid and
shown in the GUI thread, because the 3D view can only be used from there. Only one frame is read at a
time and only the frame wanted most recently is shown: when frames are requested faster than they are
read (dragging the slider, fast playback), the ones in between are skipped.

How a frame is handled:
1. read it from disk
2. extract the ROI
3. preprocess it
4. create_volume_grid to display
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import psutil
from attr import dataclass
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

from apkit4d.core.image import Image
from apkit4d.core.models import ExecutionBackend, PreprocessingConfig
from apkit4d.core.roi import RegionOfInterest, voxel_center_bounds
from apkit4d.gui.constants import texts
from apkit4d.gui.controllers.file_controller import FrameSource
from apkit4d.gui.controllers.task_runner import TaskRunner
from apkit4d.gui.models.frame_cache import FrameCache
from apkit4d.gui.models.frame_cache_policy import calculate_cache_limit
from apkit4d.gui.models.frame_loading_config import (
    FrameLoadingConfig,
    FrameLoadingMode,
)
from apkit4d.gui.views.main_window import MainWindow
from apkit4d.visualization.data_mapper import create_volume_grid

if TYPE_CHECKING:
    import pyvista as pv

    from apkit4d.pipeline.contracts import PreprocessedFrame


class VolumeView(Protocol):
    """What the controller needs from the 3D view. ``Viewport`` provides it."""

    def show_volume(
        self, grid: pv.ImageData, reset_camera: bool = True, force_update: bool = False
    ) -> None: ...

    def set_volume_visible(self, visible: bool) -> None: ...

    def set_outline_visible(self, visible: bool) -> None: ...

    def set_scalar_bar_visible(self, visible: bool) -> None: ...

    def set_axes_visible(self, visible: bool) -> None: ...


class _SignalLike(Protocol):
    def connect(self, slot: Callable[..., object]) -> object: ...


@runtime_checkable
class RoiSelectionView(Protocol):
    """Optional interactive ROI selection contract provided by ``Viewport``."""

    @property
    def roi_updated(self) -> _SignalLike: ...

    def start_roi_selection(self) -> None: ...

    def set_roi_preview(self, roi: RegionOfInterest) -> None: ...

    def accept_roi_selection(self) -> RegionOfInterest | None: ...

    def cancel_roi_selection(self) -> None: ...


@dataclass(frozen=True)
class PreparedVolume:
    """What the 3D view is showing, in the form blob detection needs."""

    is_image_normalized: bool
    frame: int
    voxel: tuple[float, float, float]  # (z, y, x) in micrometers
    roi_volume: Image[np.float32]  # cropped, raw: for the weighted centroid
    image: Image[np.float32]  # cropped, preprocessed: what the algorithm looks at
    offset: tuple[int, int, int]  # origin of the crop in voxels (z, y, x)


class VolumeController(QObject):
    """
    Reads the frames of the open recording and shows them in the 3D view.

    Whatever is wrong with a recording that the 3D view cannot show (a frame that cannot be read, a
    volume that is not 3D, a voxel size that is not valid) is reported in the status bar, because the
    3D view would otherwise just stay empty.

    Args:
        window: The view where the problems are reported.
        view: The 3D view.
        parent: Qt parent, so the controller lives as long as its owner.

    Signals:
        failed: Emitted when a frame could not be shown, so that the playback can stop.
        volume_prepared: Emitted when a new volume is prepared.
    """

    failed = Signal()
    volume_bounds_changed = Signal(object)
    window_suggested = Signal(float, float)
    roi_volume_changed = Signal(object)
    preproc_params_changed = Signal(object)
    volume_prepared = Signal(object)  # PreparedVolume
    first_frame_loaded = Signal()

    def __init__(
        self,
        window: MainWindow,
        view: VolumeView,
        parent: QObject | None = None,
        *,
        engine: Callable[[], ExecutionBackend] | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._view = view
        self._engine: Callable[[], ExecutionBackend] = engine or (lambda: ExecutionBackend.CPU_FAST)
        self._source: FrameSource | None = None
        self._voxel = (1.0, 1.0, 1.0)  # size of the voxels of the recording, in micrometers
        self._usable = False  # False if the recording cannot be shown at all
        self._generation = 0  # grows with every recording, to ignore what comes from an old one
        self._first_frame = True  # the camera is reset only for the first frame of a recording
        self._last_grid: pv.ImageData | None = None  # the volume that is on screen
        self._wanted: int | None = None  # the frame to read next, if one was requested meanwhile
        self._busy = False
        self._loading = (0, 0)  # generation and frame that are being read
        self._loading_is_preload = False
        self._preload_queue: deque[int] = deque()
        self._frame_loading_config = FrameLoadingConfig()
        self._frame_cache: FrameCache[PreprocessedFrame] = FrameCache(max_bytes=0)
        self._current_prepared_bytes = 0
        self._initial_available_bytes = 0
        self._preproc_generation = 0
        self._preparation_revision = 0
        self._loading_revision = 0

        self._memory_timer = QTimer(self)
        self._memory_timer.setInterval(500)
        self._memory_timer.timeout.connect(self._refresh_cache_limit)

        self._runner = TaskRunner(self)
        self._runner.succeeded.connect(self._on_read)
        self._runner.failed.connect(self._on_read_failed)

        self._roi: RegionOfInterest | None = None
        self._current_frame: int = 0

        # the unaltered raw volume read from the CZI
        self._current_full_volume: Image[np.float32] | None = None

        # the volume obtained via taking the ROI from the full volume
        self._current_roi_volume: Image[np.float32] | None = None

        # origin of the roi, None = (0, 0, 0)
        self._current_roi_origin: tuple[float, float, float] | None = None
        self._current_roi_offset: tuple[int, int, int] = (0, 0, 0)

        self._preproc_params = PreprocessingConfig()
        self._preproc_busy = False
        self._preproc_pending = False
        self._preproc_runner = TaskRunner(self)
        self._preproc_runner.succeeded.connect(self._on_preproc_done)
        self._preproc_runner.failed.connect(self._on_preproc_failed)
        self._params_changed = False

        self._suggest_busy = False
        self._suggest_generation = 0
        self._suggest_runner = TaskRunner(self)
        self._suggest_runner.succeeded.connect(self._on_suggest_window_done)
        self._suggest_runner.failed.connect(self._on_suggest_window_failed)

    @property
    def current_roi_volume(self) -> Image[np.float32] | None:
        """The volume obtained via taking the ROI from the full volume."""
        return self._current_roi_volume

    @property
    def preproc_params(self) -> PreprocessingConfig:
        """The currently applied preprocessing parameters, or None if showing raw volume."""
        return self._preproc_params

    def apply_preproc_params(self, params: PreprocessingConfig) -> None:
        """
        Apply preprocessing parameters to the current ROI-cropped volume and update the 3D view.

        Args:
            params: The preprocessing parameters to apply, or None to show the raw ROI volume.
        """
        old_params = self._preproc_params
        self._preproc_params = params
        if old_params != params:
            self._preparation_revision += 1
            self._frame_cache.clear()
            self._preload_queue.clear()
        self.preproc_params_changed.emit(params)

        if self._current_roi_volume is None or not self._usable:
            return

        # if normalization is not enabled and only the intensity window changed, there is no effect
        if (
            not params.normalization_enabled
            and old_params.normalization_enabled == params.normalization_enabled
            and old_params.denoise_xy_scale_um == params.denoise_xy_scale_um
            and old_params.denoise_z_scale_um == params.denoise_z_scale_um
            and old_params.bg_mode == params.bg_mode
            and old_params.bg_percentile == params.bg_percentile
            and old_params.bg_sigma_xy_um == params.bg_sigma_xy_um
            and old_params.logarithmic_compression_enabled == params.logarithmic_compression_enabled
            and old_params.gamma_correction_to_apply == params.gamma_correction_to_apply
            and old_params.clahe_enabled == params.clahe_enabled
            and old_params.clahe_clip == params.clahe_clip
            and old_params.clahe_kernel_xy_um == params.clahe_kernel_xy_um
        ):
            return

        if self._preproc_busy:
            self._preproc_pending = True
            return

        self._params_changed = True  # needed to force PyVista grid copy on task finished
        self._start_preprocessing(self._current_roi_volume, params)

    def _start_preprocessing(self, roi_volume: NDArray, params: PreprocessingConfig) -> None:
        self._preproc_busy = True
        self._preproc_generation = self._generation

        from apkit4d.pipeline.contracts import CroppedFrame
        from apkit4d.pipeline.frame_stages import preprocess_frame

        cropped = CroppedFrame(
            frame=self._current_frame,
            raw_roi_volume=roi_volume,
            voxel_um=self._voxel,
            origin_xyz_um=self._current_roi_origin or (0.0, 0.0, 0.0),
            voxel_offset_zyx=self._current_roi_offset,
        )

        self._preproc_runner.run(partial(preprocess_frame, cropped, params, backend=self._engine()))

    def _on_preproc_done(self, _task_id: int, prepared: PreprocessedFrame) -> None:
        self._preproc_busy = False

        if self._preproc_pending:
            self._preproc_pending = False
            if self._current_roi_volume is not None and self._usable:
                self._start_preprocessing(self._current_roi_volume, self._preproc_params)
                return

        if self._preproc_generation != self._generation:
            return

        if self._usable:
            self._display_prepared_frame(prepared)

    def _display_prepared_frame(self, prepared: PreprocessedFrame) -> None:
        """Display a prepared frame and notify downstream controllers."""
        self._current_prepared_bytes = prepared.nbytes
        volume = prepared.image

        shown = self._show(
            self._current_frame,
            volume,
            self._current_roi_origin,
            force_update=self._params_changed,
        )
        self._params_changed = False

        if shown and self._current_roi_volume is not None:
            self.volume_prepared.emit(
                PreparedVolume(
                    prepared.is_normalized,
                    self._current_frame,
                    self._voxel,
                    self._current_roi_volume,
                    volume,
                    self._current_roi_offset,
                )
            )

    def _on_preproc_failed(self, _task_id: int, error: Exception) -> None:
        self._preproc_busy = False
        self._preproc_pending = False
        reason = str(error) or type(error).__name__
        self._window.set_status(f"Preprocessing failed: {reason}")

    def set_frame_loading_config(self, config: FrameLoadingConfig) -> None:
        """Apply new frame loading settings."""
        self._preload_queue.clear()
        self._frame_loading_config = config
        self._update_memory_monitor()

    def _update_memory_monitor(self) -> None:
        """Enable memory monitoring only when caching is active."""
        if (
            self._source is None
            or not self._usable
            or self._frame_loading_config.mode == FrameLoadingMode.LAZY
        ):
            self._memory_timer.stop()
            self._frame_cache.set_limit(0)
            return

        self._refresh_cache_limit()
        self._memory_timer.start()

    def _refresh_cache_limit(self) -> None:
        """Update the cache limit according to available system memory."""
        limit = calculate_cache_limit(
            self._frame_loading_config,
            self._frame_cache.size_bytes,
            self._initial_available_bytes,
        )
        if limit < self._frame_cache.max_bytes:
            self._preload_queue.clear()
        self._frame_cache.set_limit(limit)

    def set_source(self, _path: Path, source: FrameSource) -> None:
        """
        Start showing a recording, from its first frame.

        Args:
            _path: Path of the file, which the signal that calls this method also carries.
            source: The open recording.
        """
        self._preload_queue.clear()
        self._generation += 1
        self._frame_cache.clear()
        self._current_prepared_bytes = 0
        self._suggest_generation = self._generation
        self._suggest_busy = False
        self._source = source
        self._voxel = source.info.voxel
        self._roi = None
        self._current_full_volume = None
        self._current_roi_volume = None
        self._current_roi_origin = None
        self._current_roi_offset = (0, 0, 0)
        self.roi_volume_changed.emit(None)
        self._first_frame = True
        self._last_grid = None
        self._wanted = None
        self._current_frame = 0
        self._preproc_pending = False
        self._usable = self._has_valid_voxel(source)
        self._initial_available_bytes = psutil.virtual_memory().available
        self._update_memory_monitor()
        if self._usable:
            # when we read the file we set the bounds so that the ROI inspector can show them
            info = source.info
            bounds = voxel_center_bounds((info.n_z, info.n_y, info.n_x), self._voxel)
            self.volume_bounds_changed.emit(bounds)
            self.show_frame(0)

    def clear_source(self) -> None:
        """Release cached frames when the recording is closed."""
        self._preload_queue.clear()
        self._current_prepared_bytes = 0
        self._generation += 1
        self._source = None
        self._usable = False
        self._wanted = None
        self._preproc_pending = False
        self._current_full_volume = None
        self._current_roi_volume = None
        self._last_grid = None

        self._frame_cache.clear()
        self._update_memory_monitor()

    def show_frame(self, frame: int) -> None:
        """Show a requested frame and discard pending preloads."""
        self._preload_queue.clear()
        self._request_frame(frame)

    def _request_frame(self, frame: int) -> None:
        """Show a frame from the cache or read it in the background."""
        source = self._source

        if source is None or not self._usable:
            return

        if not self._busy or self._loading_is_preload:
            prepared = self._frame_cache.get(frame)

            if prepared is not None:
                self._wanted = None
                self._show_prepared_frame(prepared)
                return

        if self._busy:
            if self._loading_is_preload:
                self._wanted = frame
            else:
                self._wanted = None if self._loading == (self._generation, frame) else frame
            return

        self._start_reading(source, frame)

    def preload_frame(self, frame: int) -> bool:
        """Read a frame in the background without displaying it."""
        source = self._source

        if source is None or not self._usable or self._busy:
            return False

        if not 0 <= frame < source.info.n_t:
            return False

        if not 0 < self._current_prepared_bytes <= self._frame_cache.max_bytes:
            return False

        if self._frame_cache.get(frame) is not None:
            return False

        self._start_reading(source, frame, preload=True)
        return True

    def set_preload_frames(self, frames: list[int]) -> None:
        """Replace the queue of frames to preload."""
        self._preload_queue.clear()

        source = self._source
        if source is None or not self._usable:
            return
        if self._current_prepared_bytes == 0:
            return

        capacity = self._frame_cache.max_bytes // self._current_prepared_bytes
        candidates = [frame for frame in dict.fromkeys(frames) if 0 <= frame < source.info.n_t]

        for frame in candidates[:capacity]:
            if self._frame_cache.get(frame) is None:
                self._preload_queue.append(frame)

        self._start_next_preload()

    def _start_next_preload(self) -> None:
        """Start the next pending preload when the reader is idle."""
        if self._busy or self._wanted is not None:
            return
        while self._preload_queue:
            frame = self._preload_queue.popleft()
            if self.preload_frame(frame):
                return

    def reset_camera(self) -> None:
        """Bring the 3D view back to its initial position, showing again the volume that is on screen."""
        if self._last_grid is not None:
            self._view.show_volume(self._last_grid, reset_camera=True)

    def set_volume_visible(self, visible: bool) -> None:
        """Show or hide the volume in the 3D view."""
        self._view.set_volume_visible(visible)

    def set_outline_visible(self, visible: bool) -> None:
        """Show or hide the volume outline in the 3D view."""
        self._view.set_outline_visible(visible)

    def set_scalar_bar_visible(self, visible: bool) -> None:
        """Show or hide the active scalar bar in the 3D view."""
        self._view.set_scalar_bar_visible(visible)

    def set_axes_visible(self, visible: bool) -> None:
        """Show or hide the orientation axes in the 3D view."""
        self._view.set_axes_visible(visible)

    @staticmethod
    def _read_prepared_frame(
        source: FrameSource,
        frame: int,
        voxel: tuple[float, float, float],
        roi: RegionOfInterest | None,
        params: PreprocessingConfig,
        backend: ExecutionBackend = ExecutionBackend.CPU_FAST,
    ) -> tuple[NDArray, PreprocessedFrame]:
        """Read and prepare a frame for visualization."""
        from apkit4d.pipeline.frame_stages import prepare_frame

        volume = source.read(frame)
        prepared = prepare_frame(volume, frame, voxel, roi, params, backend=backend)

        return volume, prepared

    def _start_reading(self, source: FrameSource, frame: int, *, preload: bool = False) -> None:
        self._busy = True
        self._loading = (self._generation, frame)
        self._loading_revision = self._preparation_revision
        self._loading_is_preload = preload

        self._runner.run(
            partial(
                self._read_prepared_frame,
                source,
                frame,
                self._voxel,
                self._roi,
                self._preproc_params,
                self._engine(),
            )
        )

    def _on_read(self, _task_id: int, result: tuple[NDArray, PreprocessedFrame]) -> None:
        generation, frame = self._finish_reading()
        is_preload = self._loading_is_preload
        volume, prepared = result

        if generation == self._generation:
            valid = self._loading_revision == self._preparation_revision

            if valid and self._frame_cache.max_bytes > 0:
                self._frame_cache.put(frame, prepared)

            if not is_preload or self._wanted == frame:
                if self._wanted == frame:
                    self._wanted = None
                if valid:
                    self._show_prepared_frame(prepared, volume)
                else:
                    self._show_loaded_frame(frame, volume)

        self._read_the_next_frame()

    def _show_prepared_frame(
        self,
        prepared: PreprocessedFrame,
        full_volume: NDArray | None = None,
    ) -> None:
        """Display a frame without repeating cropping or preprocessing."""
        first_frame = self._current_roi_volume is None
        cropped = prepared.cropped

        if full_volume is None:
            if self._roi is None:
                full_volume = cropped.raw_roi_volume
            elif self._current_frame == cropped.frame:
                full_volume = self._current_full_volume

        self._current_frame = cropped.frame
        self._current_full_volume = full_volume
        self._current_roi_volume = cropped.raw_roi_volume
        self._current_roi_origin = cropped.origin_xyz_um if self._roi is not None else None
        self._current_roi_offset = cropped.voxel_offset_zyx

        self._preproc_pending = False
        self._preproc_generation = -1

        self.roi_volume_changed.emit(cropped.raw_roi_volume)
        self._display_prepared_frame(prepared)

        if first_frame:
            self.first_frame_loaded.emit()

    def _show_loaded_frame(self, frame: int, volume: NDArray) -> None:
        """Display a loaded frame using the current ROI and preprocessing."""
        first_frame = self._current_roi_volume is None

        self._current_frame = frame
        self._current_full_volume = volume
        self._apply_roi_and_show(volume)

        if first_frame:
            self.first_frame_loaded.emit()

    def _apply_roi_and_show(self, full_volume: Image[np.float32]) -> None:
        """Extract the ROI slice from ``full_volume``, then preprocess or display it."""
        from apkit4d.pipeline.frame_stages import crop_frame

        cropped = crop_frame(full_volume, self._current_frame, self._voxel, self._roi)
        self._current_roi_volume = cropped.raw_roi_volume
        self._current_roi_origin = cropped.origin_xyz_um if self._roi is not None else None
        self._current_roi_offset = cropped.voxel_offset_zyx
        self.roi_volume_changed.emit(cropped.raw_roi_volume)
        if self._preproc_busy:
            self._preproc_pending = True
        else:
            self._start_preprocessing(cropped.raw_roi_volume, self._preproc_params)

    def _on_read_failed(self, _task_id: int, error: Exception) -> None:
        generation, frame = self._finish_reading()
        if generation == self._generation and (not self._loading_is_preload or self._wanted == frame):
            reason = str(error) or type(error).__name__
            self._fail(texts.STATUS_FRAME_FAILED.format(frame=frame, reason=reason))
        self._read_the_next_frame()

    def _finish_reading(self) -> tuple[int, int]:
        self._busy = False
        return self._loading

    def _read_the_next_frame(self) -> None:
        if self._wanted is not None and self._source is not None:
            frame, self._wanted = self._wanted, None
            self._request_frame(frame)
        self._start_next_preload()

    def _show(
        self,
        frame: int,
        volume: Image[np.float32],
        origin: tuple[float, float, float] | None,
        force_update: bool = False,
    ) -> bool:
        """
        Builds a PyVista grid from ``volume`` and hand gives it to the view

        Returns:
            False when the volume is rejected True otherwise
        """

        if volume.ndim != 3:
            self._fail(texts.STATUS_NOT_3D.format(frame=frame, shape=volume.shape))
            return False

        grid = create_volume_grid(volume, self._voxel, (0, 0, 0) if origin is None else origin)
        if grid.n_points == 0:
            self._fail(texts.STATUS_EMPTY_VOLUME.format(frame=frame))
            return False

        self._view.show_volume(grid, reset_camera=self._first_frame, force_update=force_update)
        self._first_frame = False
        self._last_grid = grid

        return True

    def _fail(self, message: str) -> None:
        self._wanted = None
        self._window.set_status(message)
        self.failed.emit()

    def _has_valid_voxel(self, source: FrameSource) -> bool:
        voxel = source.info.voxel
        if all(math.isfinite(size) and size > 0 for size in voxel):
            return True
        name = Path(source.info.path).name
        self._window.set_status(texts.STATUS_INVALID_VOXEL.format(name=name, voxel=voxel))
        return False

    @property
    def roi(self) -> RegionOfInterest | None:
        """Currently active RegionOfInterest used to crop displayed frames, or None for full volume."""
        return self._roi

    def set_roi(self, roi: RegionOfInterest | None) -> None:
        """
        Apply or clear the active ROI and refresh the current frame.

        Reuse the full volume when available, otherwise reload the frame.
        """
        if self._roi != roi:
            self._preparation_revision += 1
            self._frame_cache.clear()
            self._preload_queue.clear()

        self._roi = roi

        if not self._usable:
            return

        if self._current_full_volume is not None:
            self._apply_roi_and_show(self._current_full_volume)
        elif self._current_roi_volume is not None:
            self.show_frame(self._current_frame)

    def suggest_intensity_window(self) -> None:
        """Compute suggested (lowest, highest) intensity bounds in a background thread."""
        if self._current_roi_volume is None or not self._usable or self._suggest_busy:
            return

        self._suggest_busy = True
        self._suggest_generation = self._generation
        from apkit4d.detection.preprocessing import suggest_window

        self._suggest_runner.run(partial(suggest_window, self._current_roi_volume))

    def _on_suggest_window_done(self, _task_id: int, window: tuple[float, float]) -> None:
        self._suggest_busy = False
        if self._suggest_generation != self._generation or not self._usable:
            return
        lo, hi = window
        self.window_suggested.emit(float(lo), float(hi))

    def _on_suggest_window_failed(self, _task_id: int, error: Exception) -> None:
        self._suggest_busy = False
        if self._suggest_generation != self._generation:
            return
        reason = str(error) or type(error).__name__
        self._window.set_status(f"Suggest window failed: {reason}")
