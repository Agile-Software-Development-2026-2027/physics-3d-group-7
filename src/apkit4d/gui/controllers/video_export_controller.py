"""
Controller for exporting viewport frames to a video with configurable compression.

We extract frames from the 3D viewport by updating the playback position, then
we encode the frames into a video, while emitting progress signals for the UI.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

if TYPE_CHECKING:
    import imageio

from apkit4d.core.frame_range import FrameRange
from apkit4d.gui.controllers.file_controller import FileController, FrameSource
from apkit4d.gui.controllers.pipeline_controller import PipelineController
from apkit4d.gui.controllers.playback_controller import PlaybackController
from apkit4d.gui.controllers.volume_controller import VolumeController
from apkit4d.gui.models.pipeline_model import PipelineStep

# Maps UI labels to the parameter to be passed to ffmpeg
# Cfr. ffmpeg-codecs(1), under section "VIDEO ENCODERS"
ENCODERS: Final[dict[str, str]] = {
    "H264": "libx264",
    "H265": "libx265",
    "AV1": "libsvtav1",
}

DEFAULT_RESOLUTION = (1920, 1080)


class VideoExportView(Protocol):
    """What the video export controller needs from the 3D view."""

    def screenshot(self, window_size: tuple[int, int] | None = None) -> NDArray: ...


class VideoExportController(QObject):
    """
    Coordinates exporting viewport frames to a compressed video file.

    The export steps through the underlying playback. That is because we need to
    physically take a screenshot of all the frames in the playback.

    Args:
        playback: PlaybackController for timeline and frame navigation.
        view: 3D view from which we capture the screenshots.
        volume: Optional VolumeController to synchronize when frames finish rendering.
        files: Optional FileController to automatically track open recordings.
        parent: Qt parent QObject.

    Signals:
        export_started: Emitted when export begins.
        progress_changed: Emitted with (current_done, total_frames) as export advances.
        export_succeeded: Emitted with the resolved Path when export finishes successfully.
        export_failed: Emitted with an error message string when export encounters an error.
        export_cancelled: Emitted when export is aborted by the user.
        preview_ready: Emitted with (frame_index, frame_data) when a preview frame is available.
        config_changed: Emitted when any export setting (frame range, crf, fps, output path) changes.
    """

    export_started = Signal()
    progress_changed = Signal(int, int)
    export_succeeded = Signal(Path)
    export_failed = Signal(str)
    export_cancelled = Signal()
    preview_ready = Signal(int, object)
    config_changed = Signal()

    def __init__(
        self,
        pipeline_controller: PipelineController,
        playback_controller: PlaybackController | None = None,
        view: VideoExportView | None = None,
        volume_controller: VolumeController | None = None,
        file_controller: FileController | None = None,
        *,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pipeline_controller = pipeline_controller
        self._playback_controller = playback_controller
        self._view = view
        self._volume_controller = volume_controller

        self._source_loaded: bool = playback_controller is not None and playback_controller.frame_count > 0
        self._total_frames: int = playback_controller.frame_count if playback_controller is not None else 0
        self._crf: int = 23

        # sets the effective speed of the video and estimates the final duration
        self._fps: int = int(playback_controller.speed) if playback_controller is not None else 24

        # the `window_size`` passed to Viewport.plotter.screenshot
        self._resolution = DEFAULT_RESOLUTION

        self._encoder: str = "H264"
        self._preset: str = "medium"
        self._output_path: Path | None = None

        self._is_exporting: bool = False
        self._is_cancelled: bool = False
        self._export_current_frame: int = 0
        self._writer: imageio.plugins.ffmpeg.FfmpegFormat.Writer | None = None

        self._pending_preview_frame: int | None = None

        full = FrameRange.full(self._total_frames) if self._total_frames > 0 else None
        self._frame_bounds: FrameRange | None = full  # frames of the ROI: what can be exported
        self._selected_frames: FrameRange | None = full  # what the user chose, always inside the bounds

        # since we manipulated the underlying playback, we also store its state
        # to restore it later
        self._original_playback_frame: int | None = None
        self._original_playback_playing: bool | None = None
        self.store_playback_state()

        if file_controller is not None:
            file_controller.loaded.connect(self.set_source)
            file_controller.closed.connect(self.clear_source)

        if volume_controller is not None:
            volume_controller.volume_prepared.connect(self._on_volume_prepared)
            volume_controller.failed.connect(self._on_volume_failed)

        self._pipeline_controller.model.step_params_changed.connect(self._on_pipeline_parameter_changed)

    @property
    def total_frames(self) -> int:
        """Total number of frames available in the active recording."""
        return self._total_frames if self._source_loaded else 0

    @property
    def export_frame_count(self) -> int:
        """Number of frames included in the current export range."""
        return self._selected_frames.count if self._selected_frames is not None else 0

    @property
    def first_frame(self) -> int:
        """0-based index of the first frame to export."""
        return self._selected_frames.start if self._selected_frames is not None else 0

    @property
    def last_frame(self) -> int:
        """0-based index of the last frame to export (inclusive)."""
        return self._selected_frames.end if self._selected_frames is not None else 0

    @property
    def crf(self) -> int:
        """Constant Rate Factor controlling video compression quality (0-51)."""
        return self._crf

    @property
    def fps(self) -> int:
        """Playback speed of the exported video in frames per second."""
        return self._fps

    @property
    def resolution(self) -> tuple[int, int]:
        """Width and height, in pixels, of exported frames."""
        return self._resolution

    @property
    def preset(self) -> str:
        """FFmpeg encoding preset for compression speed vs efficiency."""
        return self._preset

    @property
    def output_path(self) -> Path | None:
        """Current target output file path."""
        return self._output_path

    @property
    def is_exporting(self) -> bool:
        """Whether a video export task is currently active."""
        return self._is_exporting

    @property
    def is_available(self) -> bool:
        """Whether a recording is open and ready to be exported."""
        return self.total_frames > 0

    @property
    def frame_bounds(self) -> FrameRange | None:
        """Frames of the ROI, or None without a recording."""
        return self._frame_bounds if self._source_loaded else None

    @property
    def selected_frames(self) -> FrameRange | None:
        """Frames to export, always inside ``frame_bounds``."""
        return self._selected_frames if self._source_loaded else None

    def _on_pipeline_parameter_changed(self, step: PipelineStep) -> None:
        roi_frame_range = self._pipeline_controller.model.get_roi_params().frame_range
        if step == PipelineStep.ROI and roi_frame_range != self._selected_frames:
            self.set_selected_frames_bounds(roi_frame_range)

    def store_playback_state(self) -> None:
        if self._playback_controller is not None:
            self._original_playback_frame = self._playback_controller.frame
            self._original_playback_playing = self._playback_controller.is_playing
            self._playback_controller.set_playing(False)

    def restore_playback(self) -> None:
        """Restore the playback position and state from before the dialog was opened."""

        if self._playback_controller is None:
            return

        self._pending_preview_frame = None
        if self._original_playback_frame is not None:
            frame_was_unchanged = self._playback_controller.frame == self._original_playback_frame
            self._playback_controller.go_to_frame(self._original_playback_frame)
            if frame_was_unchanged and self._volume_controller is not None:
                self._volume_controller.show_frame(self._original_playback_frame)
        if self._original_playback_playing is not None:
            self._playback_controller.set_playing(self._original_playback_playing)

        self._original_playback_frame = None
        self._original_playback_playing = False

    def _full_range(self) -> FrameRange | None:
        return FrameRange.full(self._total_frames) if self._total_frames > 0 else None

    def set_selected_frames_bounds(self, roi: FrameRange | None) -> None:
        """Set the selected frames bounds (None = the whole recording)"""
        full = self._full_range()
        bounds = roi if roi is not None else full
        if bounds is not None and full is not None:
            bounds = bounds.clamp(full)
        if bounds == self._frame_bounds:
            return

        self._frame_bounds = bounds
        if bounds is None:
            self._selected_frames = None
        elif self._selected_frames is None:
            self._selected_frames = bounds
        else:
            self._selected_frames = self._selected_frames.clamp(bounds)

        self.config_changed.emit()

    def set_selected_frames(self, selection: FrameRange) -> None:
        """Set the frames to export (0-based, inclusive), clamped into the bounds."""
        if self._frame_bounds is None:
            return

        selection = selection.clamp(self._frame_bounds)

        if selection != self._selected_frames:
            self._selected_frames = selection
            self.config_changed.emit()

    def set_first_frame(self, frame: int) -> None:
        if self._selected_frames is not None:
            self.set_selected_frames(self._selected_frames.with_start(frame))

    def set_last_frame(self, frame: int) -> None:
        if self._selected_frames is not None:
            self.set_selected_frames(self._selected_frames.with_end(frame))

    def set_crf(self, crf: int) -> None:
        """Sets the Constant Rate Factor that affects quality of the video (clamped to [0, 51])."""

        crf = max(0, min(51, int(crf)))
        if self._crf != crf:
            self._crf = crf
            self.config_changed.emit()

    def set_fps(self, fps: int) -> None:
        """Sets export frames per second (minimum 1)."""
        fps = max(1, int(fps))
        if self._fps != fps:
            self._fps = fps
            self.config_changed.emit()

    def set_resolution(self, width: int, height: int) -> None:
        """Set the exported frame dimensions in pixels."""
        resolution = (max(1, int(width)), max(1, int(height)))
        if self._resolution != resolution:
            self._resolution = resolution
            self.config_changed.emit()

    def set_preset(self, preset: str) -> None:
        if self._preset != preset:
            self._preset = preset
            self.config_changed.emit()

    def set_encoder(self, encoder: str) -> None:
        if self._encoder != encoder:
            self._encoder = encoder
            self.config_changed.emit()

    def set_output_path(self, path: Path | str | None) -> None:
        """Sets target output file path."""
        p = Path(path) if path is not None else None
        if self._output_path != p:
            self._output_path = p
            self.config_changed.emit()

    def set_source(self, path: Path, source: FrameSource) -> None:
        """Updates controller configuration when a recording is loaded."""

        n_t = getattr(source.info, "n_t", 0)
        self._source_loaded = n_t > 0
        self._total_frames = n_t
        self._frame_bounds = self._selected_frames = self._full_range()

        # default output path next to source file
        self._output_path = path.with_name(f"{path.stem}_export.mp4")
        self.config_changed.emit()

    def clear_source(self) -> None:
        """Resets controller configuration when a recording is closed."""

        self._source_loaded = False
        self._total_frames = 0
        self._output_path = None
        self._frame_bounds = self._selected_frames = None
        self.config_changed.emit()

    def get_preview_frame(self, frame: int) -> NDArray | None:
        """
        Synchronously get the screenshot of the current viewport frame.

        Args:
            frame: Frame index to preview.

        Returns:
            NumPy RGB array if available, None otherwise.
        """

        if (
            self._playback_controller is not None
            and self._playback_controller.frame == frame
            and self._view is not None
        ):
            return self._view.screenshot(window_size=self._resolution)

        self.request_preview_frame(frame)  # go to frame
        return None

    def request_preview_frame(self, frame: int) -> None:
        """
        Navigates to ``frame`` and emit ``preview_ready`` when rendered.

        Args:
            frame: 0-based frame index.
        """

        if self._playback_controller is None or self._view is None:
            return

        self._pending_preview_frame = frame
        if self._playback_controller.frame == frame:
            if self._volume_controller is not None:
                self._volume_controller.show_frame(frame)
                return

            self._pending_preview_frame = None
            img = self._view.screenshot(window_size=self._resolution)
            self.preview_ready.emit(frame, img)
            return

        self._playback_controller.go_to_frame(frame)

    def start_export(self) -> None:
        """Starts exporting the configured frame range to video."""

        if self._is_exporting:
            return

        if self.export_frame_count == 0:
            self.export_failed.emit("No frames to export.")
            return

        if self._output_path is None:
            self.export_failed.emit("Output path not set.")
            return  # the ui disables the "Export" button when the path is not selected

        self._is_exporting = True
        self._is_cancelled = False
        self.export_started.emit()
        self.progress_changed.emit(0, self.export_frame_count)  # start progress bar at 0

        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_params = ["-crf", str(self._crf)]
        if self._encoder != "AV1":  # doesn't support "-preset"
            ffmpeg_params += ["-preset", self._preset]
        try:
            import imageio

            self._writer = imageio.get_writer(
                self._output_path,
                fps=self._fps,
                codec=ENCODERS[self._encoder],
                pixelformat="yuv420p",
                macro_block_size=16,
                output_params=ffmpeg_params,
            )
        except Exception as error:
            self._cleanup_export(remove_file=True)
            self.export_failed.emit(f"Failed to initialize video writer: {error}")
            return

        self._export_current_frame = self._selected_frames.start if self._selected_frames is not None else 0
        self._request_next_export_frame()

    def cancel_export(self) -> None:
        """Cancels an ongoing export."""

        if self._is_exporting:
            self._is_cancelled = True
            self._cleanup_export(remove_file=True)
            self.export_cancelled.emit()

    def _request_next_export_frame(self) -> None:
        """Requests rendering of the current frame to export."""

        if self._is_cancelled or not self._is_exporting:
            return

        if (
            self._export_current_frame > self._selected_frames.end
            if self._selected_frames is not None
            else self._total_frames
        ):
            self._finish_export()
            return

        frame = self._export_current_frame

        if self._playback_controller is not None:
            if self._playback_controller.frame != frame:
                self._playback_controller.go_to_frame(frame)  # updates the main view
                if self._volume_controller is None:
                    QTimer.singleShot(0, self._capture_and_advance)  # capture directly
                return
            else:  # already on the frame
                if (
                    self._volume_controller is None
                    or getattr(self._volume_controller, "_busy", False) is False
                ):
                    self._capture_and_advance()
                    return

        self._capture_and_advance()

    def _on_volume_prepared(self, prepared: object) -> None:
        """Defer capture until all playback frame-change handlers have run."""
        frame_idx = getattr(prepared, "frame", None)  # extract signal payload
        QTimer.singleShot(0, lambda: self._capture_prepared_frame(frame_idx))

    def _capture_prepared_frame(self, frame_idx: object) -> None:
        if self._pending_preview_frame is not None and frame_idx == self._pending_preview_frame:
            self._pending_preview_frame = None
            if self._view is not None and not (
                self._is_exporting and frame_idx == self._export_current_frame
            ):
                img = self._view.screenshot(window_size=self._resolution)
                self.preview_ready.emit(frame_idx, img)

        if not self._is_exporting or self._is_cancelled:
            return

        if frame_idx == self._export_current_frame:
            self._capture_and_advance()

    def _on_volume_failed(self) -> None:
        """The VolumeController failed to load a frame"""

        if self._is_exporting:
            self._cleanup_export(remove_file=True)
            self.export_failed.emit(f"Failed to load frame {self._export_current_frame} from source.")

    def _capture_and_advance(self) -> None:
        """Captures screenshot for current frame, then writes to video."""

        if not self._is_exporting or self._is_cancelled:
            return

        try:
            if self._view is None:
                raise RuntimeError("No 3D view available to capture frame.")

            assert self._writer is not None, "Writer is created when export starts"
            image = self._view.screenshot(window_size=self._resolution)
            self._writer.append_data(image)
            self.preview_ready.emit(self._export_current_frame, image)

            done = (
                self._export_current_frame
                - (self._selected_frames.start if self._selected_frames is not None else 0)
                + 1
            )  # increase frame
            self.progress_changed.emit(done, self.export_frame_count)

            self._export_current_frame += 1

            if (
                self._export_current_frame > self._selected_frames.end
                if self._selected_frames is not None
                else self._total_frames
            ):
                self._finish_export()
            else:
                self._request_next_export_frame()
        except Exception as error:
            self._cleanup_export(remove_file=True)
            self.export_failed.emit(f"Error during video export: {error}")

    def _finish_export(self) -> None:
        """Closes the video writer"""

        path = self._output_path
        self._cleanup_export(remove_file=False)
        assert path is not None
        self.export_succeeded.emit(path)  # we are done

    def _cleanup_export(self, remove_file: bool = False) -> None:
        """Closes writer and reset export state."""

        self._is_exporting = False
        if self._writer is not None:
            with suppress(Exception):
                self._writer.close()
            self._writer = None

        if remove_file and self._output_path is not None:
            self._output_path.unlink(missing_ok=True)  # unlink removes the file
