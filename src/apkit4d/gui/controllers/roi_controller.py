"""Controller orchestrating the Stage 1 Region of Interest (ROI) workflow."""

import logging
from functools import partial
from math import isfinite
from pathlib import Path

from PySide6.QtCore import QObject, QSignalBlocker, Signal
from PySide6.QtWidgets import QMessageBox

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.models import RoiConfig
from apkit4d.core.roi import Bounds6D, RegionOfInterest
from apkit4d.gui.constants import application, texts
from apkit4d.gui.controllers.file_controller import FileController, FrameSource
from apkit4d.gui.controllers.pipeline_controller import PipelineController
from apkit4d.gui.controllers.playback_controller import PlaybackController
from apkit4d.gui.controllers.task_runner import TaskRunner
from apkit4d.gui.controllers.volume_controller import RoiSelectionView, VolumeController
from apkit4d.gui.models.pipeline_model import PipelineModel, PipelineStep
from apkit4d.gui.views.playback.playback_bar import PlaybackBar
from apkit4d.gui.views.stages.roi_inspector import RoiInspector
from apkit4d.io.czi import save_cropped_czi
from apkit4d.visualization.viewport import RoiMode

logger = logging.getLogger(__name__)


class RoiStageController(QObject):
    """Coordinates ROI selection, preview, undo history, and Stage 1 model state."""

    roi_interaction_started = Signal()

    def __init__(
        self,
        inspector: RoiInspector | None,
        volume_controller: VolumeController | None,
        pipeline_model: PipelineModel,
        pipeline_controller: PipelineController,
        playback_controller: PlaybackController,
        file_controller: FileController,
        playback_bar: PlaybackBar | None = None,
        view: object | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._inspector = inspector
        self._volume_controller = volume_controller
        self._pipeline_model = pipeline_model
        self._pipeline_controller = pipeline_controller
        self._playback_controller = playback_controller
        self._file_controller = file_controller
        self._playback_bar = playback_bar
        self._roi_view: RoiSelectionView | None = view if isinstance(view, RoiSelectionView) else None

        self._full_volume_bounds: Bounds6D | None = None
        self._roi_history: list[RegionOfInterest | None] = []
        self._source_path: Path | None = None
        self._save_task_id: int | None = None
        self._save_cropped_czi_runner = TaskRunner(self)
        self._save_cropped_czi_runner.succeeded.connect(self._on_save_cropped_czi_succeeded)
        self._save_cropped_czi_runner.failed.connect(self._on_save_cropped_czi_failed)

        self._connect_signals()
        self._pipeline_controller.set_stage_runner(PipelineStep.ROI, self.commit_active_roi)

    def commit_active_roi(self) -> None:
        """Auto-commit the active ROI (or full uncropped volume) and complete Stage 1."""
        if self._roi_view is not None:
            self._roi_view.accept_roi_selection()

        if self._volume_controller is not None:
            active_roi = self._volume_controller.roi
            if active_roi is not None:
                self._pipeline_model.set_roi_params(
                    self._pipeline_model.get_roi_params().with_region(active_roi)
                )
            elif self._pipeline_model.get_roi_params().region is None:
                self._pipeline_model.set_roi_params(self._pipeline_model.get_roi_params().with_region(None))

        self._unlock_playback_after_roi()
        self._pipeline_controller.complete_stage(PipelineStep.ROI)
        logger.debug("Committed active ROI and completed Stage 1")

    def show_roi(self, roi: RegionOfInterest | None) -> None:
        """
        Show ``roi`` as the accepted ROI: the volume is cropped to it and the inspector shows its bounds.

        Used for the ROI of saved results, whose parameters and stage status are restored by the caller.
        """
        self._roi_history.clear()
        if self._volume_controller is not None:
            self._volume_controller.set_roi(roi)
        if roi is None:
            self._restore_inspector_to_roi(None)
        else:
            self._apply_roi_to_inspector(roi)

    def apply_preset_roi(self, params: RoiConfig) -> None:
        """Apply the imported ROI and frame range to the model and UI.

        Args:
            params: Imported spatial bounds and zero-based, inclusive frame indices.
                Unset bounds select the full volume or the full frame range.

        Raises:
            ValueError: If bounds are invalid or require an open recording.
        """
        source = self._file_controller.source
        spatial_bounds = (params.x_min, params.x_max, params.y_min, params.y_max, params.z_min, params.z_max)
        has_spatial_bounds = any(value is not None for value in spatial_bounds)
        has_frame_bounds = params.t0 is not None or params.t1 is not None
        if source is None and (has_spatial_bounds or has_frame_bounds):
            raise ValueError(texts.PIPELINE_PARAMS_IMPORT_RECORDING)

        # Creating the ROI checks that min <= max on each axis.
        roi = params.region
        if has_spatial_bounds and roi is None:
            raise ValueError(texts.PIPELINE_PARAMS_IMPORT_ROI)

        if roi is not None:
            for coordinate in roi.bounds:
                if not isfinite(coordinate):
                    raise ValueError(texts.PIPELINE_PARAMS_IMPORT_ROI)

        bounds = self.full_volume_bounds
        # If the recording bounds are known, the imported ROI must fit inside them.
        if roi is not None and bounds is not None:
            x_min, x_max, y_min, y_max, z_min, z_max = bounds
            if not (
                x_min <= roi.x_min <= roi.x_max <= x_max
                and y_min <= roi.y_min <= roi.y_max <= y_max
                and z_min <= roi.z_min <= roi.z_max <= z_max
            ):
                raise ValueError(texts.PIPELINE_PARAMS_IMPORT_ROI)

        if has_frame_bounds and (
            source is None
            or params.t0 is None
            or params.t1 is None
            or not (0 <= params.t0 <= params.t1 < source.info.n_t)
        ):
            raise ValueError(texts.PIPELINE_PARAMS_IMPORT_FRAMES)

        # Apply the preset only after both the spatial and temporal bounds pass validation.
        self.cancel_active_roi_editing()
        if params != self._pipeline_model.get_roi_params():
            self._pipeline_model.set_roi_params(params)
            self._pipeline_model.invalidate_from(PipelineStep.ROI)
        self.show_roi(roi)
        if source is not None:
            frame_range = params.frame_range
            if self._inspector is not None:
                selection = frame_range or FrameRange.full(source.info.n_t)
                # The model already holds the preset. Skip the handler for manual frame edits.
                with QSignalBlocker(self._inspector):
                    self._inspector.frames_selector.set_selected_frames(
                        selection.start_display, selection.end_display
                    )
            self._playback_controller.set_frame_range(frame_range)

    def cancel_active_roi_editing(self) -> None:
        """Cancel an active DATA_ROI selection/preview if one is currently in progress."""
        view_active = getattr(self._roi_view, "roi_mode", RoiMode.INACTIVE) != RoiMode.INACTIVE
        inspector_active = self._inspector is not None and self._inspector._editing_mode
        if not view_active and not inspector_active:
            return
        self._on_cancel_roi()

    @property
    def full_volume_bounds(self) -> Bounds6D | None:
        """Full uncropped physical bounds of the active recording, if known."""
        return self._full_volume_bounds

    @property
    def has_undo(self) -> bool:
        """Whether there is a previous ROI state available to restore."""
        return bool(self._roi_history)

    def _connect_signals(self) -> None:
        if self._inspector is None:
            return

        self._file_controller.loaded.connect(self._on_source_loaded)
        self._file_controller.closed.connect(self._on_source_closed)

        if self._volume_controller is not None:
            self._volume_controller.volume_bounds_changed.connect(self._on_volume_bounds_changed)

        self._inspector.select_roi_clicked.connect(self._on_start_roi_selection)
        self._inspector.accept_roi_clicked.connect(self._on_accept_roi)
        self._inspector.cancel_roi_clicked.connect(self._on_cancel_roi)
        self._inspector.reset_roi_clicked.connect(self._on_reset_roi)
        self._inspector.bounds_edited.connect(self._on_inspector_bounds_edited)
        self._inspector.undo_roi_clicked.connect(self._on_undo_roi)
        self._inspector.save_cropped_czi_clicked.connect(self._on_save_cropped_czi)
        self._inspector.selected_frames_confirmed.connect(self._on_selected_frames_confirmed)

        if self._roi_view is not None:
            self._roi_view.roi_updated.connect(self._on_viewport_roi_updated)

    def _on_selected_frames_confirmed(self, frame_range: FrameRange | None):
        roi_params = self._pipeline_model.get_roi_params()

        self._pipeline_model.set_roi_params(roi_params.with_frame_range(frame_range))
        self._playback_controller.set_frame_range(frame_range)

        if roi_params.frame_range is not None and frame_range is not None:
            if not roi_params.frame_range.contains(frame_range):
                self._pipeline_model.invalidate_from(PipelineStep.ROI)
        elif roi_params.frame_range != frame_range:
            self._pipeline_model.invalidate_from(PipelineStep.ROI)

    def _on_volume_bounds_changed(self, bounds: Bounds6D) -> None:
        """Initialize ROI bounds and clear undo history when a new recording loads."""
        self._full_volume_bounds = bounds
        self._roi_history.clear()
        if self._inspector is not None:
            self._inspector.set_volume_bounds(bounds)
            self._inspector.set_editing_mode(False)
            self._inspector.set_undo_enabled(False)
            self._inspector.set_status_text(texts.INSPECTOR_STATUS_ROI_FULL)

    def _pause_and_lock_playback_for_roi(self) -> None:
        """Pause playback and disable the playback bar while editing an ROI."""
        self._playback_controller.set_playing(False)
        if self._playback_bar is not None:
            self._playback_bar.setEnabled(False)

    def _unlock_playback_after_roi(self) -> None:
        """Re-enable the playback bar if a recording is currently open."""
        if self._playback_bar is not None and self._file_controller.source is not None:
            self._playback_bar.setEnabled(True)

    def _on_start_roi_selection(self) -> None:
        """Start interactive 3D ROI selection."""
        if self._file_controller.source is None:
            return

        self.roi_interaction_started.emit()
        self._pause_and_lock_playback_for_roi()

        if self._inspector is not None:
            if self._volume_controller is not None and self._volume_controller.roi is not None:
                self._inspector.set_volume_bounds(self._volume_controller.roi.bounds)
            self._inspector.set_editing_mode(True)

        if self._roi_view is not None:
            self._roi_view.start_roi_selection()

    def _on_viewport_roi_updated(self, roi: RegionOfInterest) -> None:
        """Sync inspector spinboxes when the 3D viewport preview box changes."""
        if self._inspector is not None:
            self._inspector.set_roi_bounds(roi.bounds)
            self._inspector.set_editing_mode(True)

    def _on_inspector_bounds_edited(self, roi: RegionOfInterest) -> None:
        """Preview manually edited ROI bounds without mutating the accepted ROI."""
        if self._file_controller.source is None:
            return

        self.roi_interaction_started.emit()
        self._pause_and_lock_playback_for_roi()

        if self._roi_view is not None:
            self._roi_view.set_roi_preview(roi)

    def _on_accept_roi(self) -> None:
        """Commit the edited/selected ROI to VolumeController and PipelineModel."""
        if self._inspector is None:
            return

        roi: RegionOfInterest | None = None
        if self._roi_view is not None:
            roi = self._roi_view.accept_roi_selection()

        if roi is None:
            roi = self._inspector.get_roi()

        if self._volume_controller is not None:
            prev_roi = self._volume_controller.roi
            if prev_roi != roi:
                self._roi_history.append(prev_roi)

        self._apply_roi_to_inspector(roi)
        self._pipeline_model.set_roi_params(self._pipeline_model.get_roi_params().with_region(roi))
        self._pipeline_controller.complete_stage(PipelineStep.ROI)

        if self._volume_controller is not None:
            self._volume_controller.set_roi(roi)

        self._unlock_playback_after_roi()
        logger.debug("Accepted ROI bounds: %s", roi.bounds)

    def _on_cancel_roi(self) -> None:
        """Discard the active preview and restore the previously accepted ROI."""
        if self._roi_view is not None:
            self._roi_view.cancel_roi_selection()

        active_roi = self._volume_controller.roi if self._volume_controller is not None else None
        self._restore_inspector_to_roi(active_roi)
        self._unlock_playback_after_roi()
        logger.debug("Cancelled ROI edit; restored active ROI=%s", active_roi)

    def _on_reset_roi(self) -> None:
        """Reset ROI to the full volume and synchronize PipelineModel."""
        if self._roi_view is not None:
            self._roi_view.cancel_roi_selection()

        self._roi_history.clear()
        self._restore_inspector_to_roi(None)
        self._reset_frame_range_to_full()
        self._sync_model_reset_region_to_full()

        if self._volume_controller is not None:
            self._volume_controller.set_roi(None)

        self._unlock_playback_after_roi()
        logger.debug("Reset ROI to full volume and invalidated downstream stages")

    def _on_undo_roi(self) -> None:
        """Revert to the previous accepted ROI (or full volume on initial crop undo)."""
        if not self._roi_history:
            return

        if self._roi_view is not None:
            self._roi_view.cancel_roi_selection()

        prev_roi = self._roi_history.pop()

        self._restore_inspector_to_roi(prev_roi)
        if prev_roi is not None:
            self._pipeline_model.set_roi_params(self._pipeline_model.get_roi_params().with_region(prev_roi))
            self._pipeline_model.invalidate_subsequent(PipelineStep.ROI)
        else:
            self._sync_model_reset_region_to_full()

        if self._volume_controller is not None:
            self._volume_controller.set_roi(prev_roi)

        self._unlock_playback_after_roi()
        logger.debug("Undid ROI change; restored prev_roi=%s", prev_roi)

    def _reset_frame_range_to_full(self) -> None:
        source = self._file_controller.source

        if self._inspector is not None and source is not None:
            self._inspector.frames_selector.set_frame_range(FrameRange.full(source.info.n_t), True)

        roi_params = self._pipeline_model.get_roi_params()
        self._pipeline_model.set_roi_params(roi_params.with_frame_range(None))

        if roi_params.frame_range is not None:  # they are the previous params because the class is freezed
            self._pipeline_model.invalidate_from(PipelineStep.ROI)

    def _sync_model_reset_region_to_full(self) -> None:
        """Reset ROI parameters in PipelineModel and invalidate ROI and downstream stages."""
        self._pipeline_model.set_roi_params(self._pipeline_model.get_roi_params().with_region(None))
        self._pipeline_model.invalidate_from(PipelineStep.ROI)

    def _apply_roi_to_inspector(self, roi: RegionOfInterest) -> None:
        if self._inspector is None:
            return
        self._inspector.set_roi_bounds(roi.bounds)
        self._inspector.set_editing_mode(False)
        self._inspector.set_undo_enabled(self.has_undo)
        x0, x1, y0, y1, z0, z1 = roi.bounds
        self._inspector.set_status_text(
            texts.INSPECTOR_STATUS_ROI_ACTIVE.format(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)
        )

    def _restore_inspector_to_roi(self, roi: RegionOfInterest | None) -> None:
        if self._inspector is None:
            return
        if self._full_volume_bounds is not None:
            self._inspector.set_volume_bounds(self._full_volume_bounds)

        self._inspector.set_editing_mode(False)
        self._inspector.set_undo_enabled(self.has_undo)

        if roi is not None:
            if self._full_volume_bounds is None:
                self._inspector.set_volume_bounds(roi.bounds)
            else:
                self._inspector.set_roi_bounds(roi.bounds)
            x0, x1, y0, y1, z0, z1 = roi.bounds
            self._inspector.set_status_text(
                texts.INSPECTOR_STATUS_ROI_ACTIVE.format(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)
            )
        else:
            if self._full_volume_bounds is not None:
                self._inspector.set_roi_bounds(self._full_volume_bounds)
            self._inspector.set_status_text(texts.INSPECTOR_STATUS_ROI_FULL)

    def _on_source_loaded(self, path: Path, _source: FrameSource) -> None:
        self._source_path = path

        if inspector := self._inspector:
            inspector.has_recording = True

        self._reset_frame_range_to_full()

    def _on_source_closed(self) -> None:
        self._source_path = None
        self._pipeline_model.set_roi_params(self._pipeline_model.get_roi_params().with_frame_range(None))

        if inspector := self._inspector:
            inspector.has_recording = False
            inspector.frames_selector.set_frame_range(None, True)

    def _is_same_as_open_source(self, output_path: Path) -> bool:
        source_path = self._source_path

        if source_path is None or not source_path.is_file():
            return False

        try:
            return output_path.resolve() == source_path.resolve()
        except OSError:
            return False

    def _on_save_cropped_czi(self) -> None:
        """Prompt for a destination path and save the active ROI and frame range to CZI."""

        if self._inspector is None:
            return

        source = self._file_controller.source
        if source is None or source.info.n_t <= 0 or self._save_task_id is not None:
            return

        default_path = (
            str(self._source_path.with_name(f"{self._source_path.stem}_crop{application.CZI_SUFFIX}"))
            if self._source_path is not None
            else ""
        )
        output_path = self._inspector.choose_cropped_czi_save_path(default_path)
        if output_path is None:
            return

        if output_path.suffix.lower() != application.CZI_SUFFIX:
            output_path = output_path.with_name(f"{output_path.name}{application.CZI_SUFFIX}")

        if self._is_same_as_open_source(output_path):
            QMessageBox.warning(
                self._inspector,
                texts.ROI_SAVE_DIALOG_TITLE,
                texts.STATUS_CZI_SAVE_SAME_FILE,
                QMessageBox.StandardButton.Ok,
                QMessageBox.StandardButton.Ok,
            )
            return

        if output_path.exists():
            reply = QMessageBox.warning(
                self._inspector,
                texts.ROI_SAVE_DIALOG_TITLE,
                texts.STATUS_CZI_SAVE_OVERRIDE_FILE.format(file=output_path.name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._inspector.set_saving(True)

        params = self._pipeline_model.get_roi_params()

        job = partial(
            save_cropped_czi,
            source,
            output_path,
            roi=params.region,
            frame_range=params.frame_range,
            progress=lambda d, t: self._set_save_cropped_czi_status(
                texts.STATUS_SAVING_CZI.format(name=output_path.stem, progress=round(d / t * 100))
            ),
        )
        self._save_task_id = self._save_cropped_czi_runner.run(job)

    def _on_save_cropped_czi_succeeded(self, task_id: int, result: object) -> None:
        if task_id != self._save_task_id:
            return

        self._save_task_id = None

        if self._inspector is not None:
            self._inspector.set_saving(False)

        saved_path = Path(str(result))
        self._set_save_cropped_czi_status(texts.STATUS_CZI_SAVED.format(path=saved_path.name))

        logger.debug(f"Saved ROI CZI to {saved_path}")

    def _on_save_cropped_czi_failed(self, task_id: int, error: object) -> None:
        if task_id != self._save_task_id:
            return

        self._save_task_id = None

        if self._inspector is not None:
            self._inspector.set_saving(False)

        reason = str(error) or type(error).__name__
        self._set_save_cropped_czi_status(texts.STATUS_CZI_SAVE_FAILED.format(reason=reason))

        logger.error(f"Failed to save cropped CZI: {error}")

    def _set_save_cropped_czi_status(self, status: str) -> None:
        if self._inspector is None:
            return

        self._inspector.set_save_cropped_czi_status(status)
