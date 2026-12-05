"""Export completed pipeline data using the existing table writer."""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.models import TrackingConfig
from apkit4d.gui.constants import texts
from apkit4d.gui.controllers.file_controller import FileController, FrameSource
from apkit4d.gui.controllers.pipeline_controller import PipelineController
from apkit4d.gui.controllers.task_runner import TaskRunner
from apkit4d.gui.controllers.trajectory_linking_controller import TrajectoryLinkingController
from apkit4d.gui.models.pipeline_model import PipelineStep, StepStatus
from apkit4d.gui.views.main_window import MainWindow

if TYPE_CHECKING:
    import pandas as pd


class BatchController(QObject):
    """Save pipeline results when its Batch stage enters RUNNING.

    The blobs are always saved. The tracks are saved too, with their configuration, when the
    Tracking stage is completed and ``tracking`` holds its result.

    Only the frames selected in the Batch stage are saved. They can only be chosen among the
    frames of the ROI, since those are the only ones the previous stages processed.
    """

    progress_changed = Signal(int, int)

    def __init__(
        self,
        window: MainWindow,
        files: FileController,
        pipeline: PipelineController,
        parent: QObject | None = None,
        *,
        tracking: TrajectoryLinkingController | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._view = window.right_panel.batch_inspector
        self._pipeline = pipeline
        self._tracking = tracking
        self._source: tuple[Path, int] | None = None
        self._n_frames: int = 0
        self._frame_bounds: FrameRange | None = None
        self._task: int | None = None
        self._batch_started_at: float = 0.0
        self._runner = TaskRunner(self)
        self._runner.succeeded.connect(self._succeeded)
        self._runner.failed.connect(self._failed)
        self.progress_changed.connect(self._progress)
        pipeline.set_stage_runner(PipelineStep.BATCH, self.run)
        pipeline.model.step_params_changed.connect(self._on_step_params_changed)
        files.loaded.connect(self.set_source)
        files.closed.connect(self.clear_source)
        self._set_enabled()

    def set_source(self, path: Path, source: FrameSource) -> None:
        from apkit4d.batching.processor import stem_of

        self._pipeline.reset_pipeline()
        self._source = (path, getattr(source, "channel", 0)) if source.info.n_t > 0 else None
        self._view.set_default_output_dir(str(path.parent))
        self._view.output_dir.setText(str(path.parent))
        self._view.output_name.setPlaceholderText(stem_of(path))
        self._view.output_name.clear()
        self._n_frames = max(0, source.info.n_t)
        self._sync_frame_bounds(force=True)  # a new recording starts with all the frames selected

        if self._task is None:
            self._pipeline.clear_batch_status()

        self._set_enabled()

    def clear_source(self) -> None:
        self._pipeline.reset_pipeline()
        self._source = None
        self._n_frames = 0
        self._sync_frame_bounds()

        if self._task is None:
            self._pipeline.clear_batch_status()

        self._set_enabled()

    def _on_step_params_changed(self, step: PipelineStep) -> None:
        if (
            step == PipelineStep.ROI
            and self._pipeline.model.get_roi_params().frame_range != self._frame_bounds
        ):
            self._sync_frame_bounds()

    def _roi_frame_bounds(self) -> FrameRange | None:
        """The frames of the ROI: the only ones that were processed. None without a recording."""
        if self._source is None or self._n_frames <= 0:
            return None

        roi_frames = self._pipeline.model.get_roi_params().frame_range
        return roi_frames if roi_frames is not None else FrameRange.full(self._n_frames)

    def _sync_frame_bounds(self, force: bool = False) -> None:
        """Limit the frames to export to those of the ROI.

        When the frames of the ROI change, all of them are selected again: the previous choice
        refers to a different set of frames.

        Args:
            force: Select all the frames even if the frames of the ROI did not change.
        """
        bounds = self._roi_frame_bounds()
        if bounds == self._frame_bounds and not force:
            return
        self._frame_bounds = bounds
        self._view.set_frames_range(bounds)

    def _set_enabled(self) -> None:
        enabled = self._source is not None and self._task is None
        self._view.setEnabled(enabled)
        button = self._window.right_panel.get_play_button(PipelineStep.BATCH)
        if button is not None:
            button.setEnabled(enabled)
        self._pipeline.refresh_stage_gates()

    def run(self) -> None:
        if (
            self._task is not None
            or self._pipeline.model.get_status(PipelineStep.BATCH) != StepStatus.RUNNING
        ):
            return
        try:
            if self._source is None:
                raise ValueError("Open a CZI file before exporting.")
            results = self._pipeline.model.batch_results
            if results is None:
                raise ValueError(
                    "No processed pipeline data available. Detection must provide results before export."
                )
            detections, metadata = results
            path, channel = self._source
            if Path(metadata["czi"]).resolve() != path.resolve() or metadata["channel"] != channel:
                raise ValueError("Processed results do not belong to the current source and channel.")
            if not self._view.output_dir.text().strip():
                raise ValueError("Choose an output folder.")

            frames = self._view.selected_frames
            if frames is None:
                raise ValueError("Select the frames to export.")

            from apkit4d.batching.export import save_batch_results

            tracks, tracking_config = self._tracks_to_save()
            job = partial(
                save_batch_results,
                detections=detections,
                metadata=metadata,
                out_dir=Path(self._view.output_dir.text()),
                fmt=self._view.format.currentText(),
                first=frames.start,
                last=frames.end,
                progress=self.progress_changed.emit,
                tracks=tracks,
                tracking_config=tracking_config,
                output_name=self._view.output_name.text(),
            )
            self._batch_started_at = time.monotonic()
            self._progress(0, len(detections))
            self._task = self._runner.run(job)
            self._set_enabled()
        except Exception as error:
            self._show_error(error)

    def _tracks_to_save(self) -> tuple[pd.DataFrame | None, TrackingConfig | None]:
        """The tracks of the Tracking stage and the configuration that linked them, if it is completed."""
        result = self._tracking.result if self._tracking is not None else None
        if result is None or self._pipeline.model.get_status(PipelineStep.TRACKING) != StepStatus.COMPLETED:
            return None, None
        return result.tracks, TrackingConfig(**self._pipeline.model.get_step_params(PipelineStep.TRACKING))

    def _progress(self, done: int, total: int) -> None:
        if self._pipeline.model.get_status(PipelineStep.BATCH) != StepStatus.RUNNING:
            return
        elapsed = time.monotonic() - self._batch_started_at if self._batch_started_at else 0.0
        self._pipeline.report_stage_progress(
            PipelineStep.BATCH,
            done=done,
            total=total,
            elapsed_seconds=elapsed,
            item_label="detections",
        )
        self._window.right_panel.set_stats_progress(done, total)

    def _succeeded(self, task: int, result: object) -> None:
        if task != self._task:
            return
        self._task = None
        self._set_enabled()
        if self._pipeline.model.get_status(PipelineStep.BATCH) != StepStatus.RUNNING:
            return
        from apkit4d.batching.processor import BatchResult

        if not isinstance(result, BatchResult):
            self._show_error(ValueError("Batch processing returned no result."))
            return
        if result.num_blobs == 0:
            message = texts.BATCH_EMPTY.format(frames=result.num_frames, params=result.params_path)
            self._pipeline.report_batch(texts.BATCH_COMPLETE, message, StepStatus.COMPLETED)
            self._window.set_status(message)
            return
        message = texts.BATCH_SAVED.format(
            blobs=result.num_blobs,
            frames=result.num_frames,
            table=result.table_path,
            params=result.params_path,
        )
        self._pipeline.report_batch(texts.BATCH_COMPLETE, message, StepStatus.COMPLETED)
        self._window.set_status(str(result.table_path))

    def _failed(self, task: int, error: object) -> None:
        if task == self._task:
            self._task = None
            self._set_enabled()
            if self._pipeline.model.get_status(PipelineStep.BATCH) == StepStatus.RUNNING:
                self._show_error(error)

    def _show_error(self, error: object) -> None:
        self._task = None
        self._set_enabled()
        self._window.right_panel.bottom_stats.progress.hide()
        message = texts.BATCH_FAILED.format(reason=error)
        self._pipeline.report_batch(texts.BATCH_ERROR_TITLE, message, StepStatus.IDLE)
        self._window.right_panel.bottom_stats.set_expanded(True, animate=False)
        self._window.set_status(message)
