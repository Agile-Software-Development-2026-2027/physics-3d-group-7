"""
Controller of the main window.

It is the only place where the view meets the rest of the application. It creates the other controllers
and connects them: the ``FileController`` opens the files, the ``PlaybackController`` moves through the
frames, the ``VolumeController`` shows them in the 3D view, the ``AppearanceController`` changes how the
3D view looks, the ``ThemeController`` changes the look of the application, and the ``PipelineController``
orchestrates the analysis pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from apkit4d.core.gpu import DEFAULT_VRAM_CAP_FRACTION, GpuMultiInstancePolicy
from apkit4d.core.models import ExecutionBackend
from apkit4d.core.system import clamp_worker_count, default_worker_count
from apkit4d.gui.constants import texts
from apkit4d.gui.controllers.appearance_controller import AppearanceController, AppearanceView
from apkit4d.gui.controllers.batch_controller import BatchController
from apkit4d.gui.controllers.blob_detection_controller import BlobDetectionController, BlobView
from apkit4d.gui.controllers.file_controller import (
    FileController,
    FrameSource,
    SourceOpener,
    _default_open_source,
)
from apkit4d.gui.controllers.histogram_controller import HistogramController
from apkit4d.gui.controllers.multi_file_controller import MultiFileController
from apkit4d.gui.controllers.pipeline_controller import PipelineController
from apkit4d.gui.controllers.playback_controller import PlaybackController
from apkit4d.gui.controllers.roi_controller import RoiStageController
from apkit4d.gui.controllers.seed_histogram_controller import SeedHistogramController
from apkit4d.gui.controllers.theme_controller import ThemeController
from apkit4d.gui.controllers.trajectory_controller import TrajectoryController, TrajectoryView
from apkit4d.gui.controllers.trajectory_linking_controller import (
    TrajectoryLinkingController,
)
from apkit4d.gui.controllers.video_export_controller import (
    VideoExportController,
    VideoExportView,
)
from apkit4d.gui.controllers.vis_sub_roi_controller import VisSubRoiController
from apkit4d.gui.controllers.volume_controller import VolumeController, VolumeView
from apkit4d.gui.models.frame_loading_config import (
    FrameLoadingConfig,
    FrameLoadingMode,
)
from apkit4d.gui.models.frame_preload_policy import select_preload_frames
from apkit4d.gui.models.pipeline_model import (
    PIPELINE_STEP_ORDER,
    PipelineModel,
    PipelinePreset,
    PipelineStep,
    StepStatus,
)
from apkit4d.gui.views.main_window import MainWindow
from apkit4d.gui.views.stages.preprocessing_inspector import PreprocessingInspector
from apkit4d.gui.views.widgets.dialogs.performance_settings_dialog import (
    PerformanceSettingsDialog,
)
from apkit4d.gui.views.widgets.dialogs.pipeline_settings_dialog import (
    PipelineSettingsDialog,
)
from apkit4d.gui.views.widgets.dialogs.video_export_dialog import VideoExportDialog

if TYPE_CHECKING:
    from apkit4d.io.session import PrecomputedSession
    from apkit4d.tracking.linker import TrackingResult


class SceneView(VolumeView, AppearanceView, BlobView, TrajectoryView, VideoExportView, Protocol):
    """What the controllers need from the 3D view: showing the frames and changing how they look."""


class MainController(QObject):
    """
    Connects the signals of the main window to the application logic.

    Args:
        window: The view to control.
        app: The application, whose look is controlled by the theme.
        parent: Qt parent, so the controller lives as long as the window.
        open_source: Function that opens a file and returns its recording, ``CziSource`` unless a test
            needs a fake one.
        view: The 3D view that shows the frames. Without it the recording is opened but not shown.
    """

    def __init__(
        self,
        window: MainWindow,
        app: QApplication,
        parent: QObject | None = None,
        *,
        open_source: SourceOpener = _default_open_source,
        view: SceneView | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._frame_loading_config = FrameLoadingConfig()
        self._workers: int = default_worker_count()
        self._engine: ExecutionBackend = ExecutionBackend.CPU_FAST
        self._gpu_device_id: int = 0
        self._gpu_mem_fraction: float = DEFAULT_VRAM_CAP_FRACTION
        self._gpu_multi_instance_policy: GpuMultiInstancePolicy = GpuMultiInstancePolicy.COORDINATE
        self._file_controller = FileController(window, open_source, self)
        self._playback_controller = PlaybackController(window.playback_bar, self)
        self._theme_controller = ThemeController(app, self)
        self._pipeline_model = PipelineModel(self)
        self._pipeline_controller = PipelineController(self._pipeline_model, window.right_panel, self)

        self._volume_controller = (
            VolumeController(window, view, self, engine=lambda: self._engine) if view is not None else None
        )
        if self._volume_controller is not None:
            # the volume controller must know the new recording before the playback goes back to frame 0
            self._file_controller.loaded.connect(self._volume_controller.set_source)
            self._file_controller.closed.connect(self._volume_controller.clear_source)
            self._playback_controller.frame_changed.connect(self._volume_controller.show_frame)
            self._playback_controller.frame_changed.connect(self._refresh_preloading)
            self._playback_controller.speed_changed.connect(self._refresh_preloading)
            self._playback_controller.step_changed.connect(self._refresh_preloading)
            self._playback_controller.frame_range_changed.connect(self._refresh_preloading)
            self._volume_controller.first_frame_loaded.connect(self._refresh_preloading)
            window.show_volume_toggled.connect(self._volume_controller.set_volume_visible)
            window.show_outline_toggled.connect(self._volume_controller.set_outline_visible)
            window.show_scalar_bar_toggled.connect(self._volume_controller.set_scalar_bar_visible)
            window.show_axes_toggled.connect(self._volume_controller.set_axes_visible)
            self._volume_controller.failed.connect(self._on_volume_failed)
            window.playback_bar.reset_camera_requested.connect(self._volume_controller.reset_camera)
            self._volume_controller.window_suggested.connect(self._on_window_suggested)

            if preproc_sec := self.pipeline_controller.view.get_section(PipelineStep.PREPROCESSING):
                cast(PreprocessingInspector, preproc_sec).suggest_window_clicked.connect(
                    self._on_suggest_window_clicked
                )

        preproc_section = (
            cast(
                PreprocessingInspector,
                self.pipeline_controller.view.get_section(PipelineStep.PREPROCESSING),
            )
            if hasattr(self.pipeline_controller.view, "get_section")
            else None
        )
        self._histogram_controller = HistogramController(
            window.left_panel.histograms_section._roi_histogram,
            self._volume_controller,
            self._pipeline_model,
            preproc_histogram=window.left_panel.histograms_section._preproc_histogram,
            preproc_section=preproc_section,
            parent=self,
        )

        self._blob_controller: BlobDetectionController | None = None
        if detection_inspector := window.right_panel.detection_inspector:
            self._blob_controller = BlobDetectionController(
                detection_inspector,
                view,
                parent=self,
                pipeline_model=self._pipeline_model,
                pipeline_controller=self._pipeline_controller,
                file_controller=self._file_controller,
                volume_controller=self._volume_controller,
                worker_count=lambda: self._workers,
                engine=lambda: self._engine,
            )
            if self._volume_controller is not None:
                self._blob_controller.detection_completed.connect(self._on_detection_completed)
                self._blob_controller.detection_cleared.connect(self._on_detection_cleared)
            self._file_controller.loaded.connect(self._blob_controller.set_source)
            self._file_controller.closed.connect(self._blob_controller.clear_source)
            self._blob_controller.params_changed.connect(
                lambda param, value: window.right_panel.notify_param_changed(
                    PipelineStep.DETECTION, param, value
                )
            )

            if preproc_sec := self.pipeline_controller.view.get_section(PipelineStep.PREPROCESSING):
                preproc_sec = cast(PreprocessingInspector, preproc_sec)
                self._blob_controller.on_normalization_toggled(preproc_sec.normalization_enabled.isChecked())
                preproc_sec.normalization_toggled.connect(self._blob_controller.on_normalization_toggled)

            if view is not None and self._volume_controller is not None:
                self._volume_controller.volume_prepared.connect(self._blob_controller.on_volume_prepared)
                self._seed_histogram_controller = SeedHistogramController(
                    window.left_panel.histograms_section.seed_response_histogram,
                    detection_inspector,
                    self._blob_controller,
                    parent=self,
                )

        self._appearance_controller = (
            AppearanceController(window.left_panel, view, self._theme_controller.theme, self)
            if view is not None
            else None
        )
        if self._appearance_controller is not None:
            self._theme_controller.theme_changed.connect(self._appearance_controller.set_theme)

        window.left_panel.appearance_section.theme_switch_requested.connect(self._theme_controller.toggle)
        self._theme_controller.theme_changed.connect(window.right_panel.set_theme)
        window.right_panel.set_theme(self._theme_controller.theme)
        self._theme_controller.theme_changed.connect(window.left_panel.set_theme)
        window.left_panel.set_theme(self._theme_controller.theme)

        self._trajectory_controller: TrajectoryController | None = (
            TrajectoryController(window, view, parent=self) if view is not None else None
        )
        if self._trajectory_controller is not None:
            self._playback_controller.frame_changed.connect(self._trajectory_controller.on_set_frame)
            self._file_controller.loaded.connect(self._trajectory_controller.clear_source)
            self._file_controller.closed.connect(self._trajectory_controller.clear_source)
            if self._appearance_controller is not None:
                self._appearance_controller.trajectory_flat_color_changed.connect(
                    self._trajectory_controller.set_flat_color
                )

        self._tracking_controller = TrajectoryLinkingController(
            self,
            pipeline_model=self._pipeline_model,
            pipeline_controller=self._pipeline_controller,
            file_controller=self._file_controller,
            trajectory_controller=self._trajectory_controller,
            playback_controller=self._playback_controller,
            engine=lambda: self._engine,
        )
        self._tracking_controller.result_ready.connect(self._on_tracking_completed)

        self._roi_controller = RoiStageController(
            inspector=window.right_panel.roi_inspector,
            volume_controller=self._volume_controller,
            pipeline_model=self._pipeline_model,
            pipeline_controller=self._pipeline_controller,
            playback_controller=self._playback_controller,
            file_controller=self._file_controller,
            playback_bar=window.playback_bar,
            view=view,
            parent=self,
        )

        left_panel = getattr(window, "left_panel", None)
        vis_sub_roi_section = (
            getattr(left_panel, "vis_sub_roi_section", None) if left_panel is not None else None
        )
        self._vis_sub_roi_controller = VisSubRoiController(
            section=vis_sub_roi_section,
            pipeline_model=self._pipeline_model,
            file_controller=self._file_controller,
            view=view,
            parent=self,
        )
        # connect the ROI and VisSubROI controllers so that they don't interfere with each other
        self._vis_sub_roi_controller.interaction_starting.connect(
            self._roi_controller.cancel_active_roi_editing
        )
        self._roi_controller.roi_interaction_started.connect(self._vis_sub_roi_controller.stop_interaction)

        self._batch_controller = BatchController(
            window,
            self.file_controller,
            self.pipeline_controller,
            self,
            tracking=self._tracking_controller,
        )
        self._video_export_controller = VideoExportController(
            pipeline_controller=self._pipeline_controller,
            playback_controller=self._playback_controller,
            view=view,
            volume_controller=self._volume_controller,
            file_controller=self._file_controller,
            parent=self,
        )
        window.video_export_requested.connect(self._show_video_export_dialog)
        window.pipeline_params_export_requested.connect(self._export_pipeline_params)
        window.pipeline_params_import_requested.connect(self._import_pipeline_params)

        window.performance_settings_requested.connect(self._show_performance_settings_dialog)
        window.pipeline_settings_requested.connect(self._show_pipeline_settings_dialog)

        self._has_precomputed_session = False
        self._window.right_panel.set_stages_enabled(False)
        self._pipeline_controller.set_stage_runner(
            PipelineStep.PREPROCESSING,
            self._commit_preprocessing_stage,
        )
        # Connected after child controllers so source/blob/trajectory resets happen before session hydration
        self._pipeline_model.step_params_changed.connect(self._on_step_params_changed)
        self._file_controller.loaded.connect(self._on_file_loaded)
        self._file_controller.closed.connect(self._on_file_closed)
        self._multi_file_controller = MultiFileController(
            window,
            self._file_controller,
            self._pipeline_model,
            self,
            show_roi=self._roi_controller.show_roi,
            capture_session=self._capture_analysis_session,
            worker_count=lambda: self._workers,
            engine=lambda: self._engine,
        )

    @property
    def file_controller(self) -> FileController:
        """Controller of the opening of files."""
        return self._file_controller

    @property
    def playback_controller(self) -> PlaybackController:
        """Controller of the playback bar."""
        return self._playback_controller

    @property
    def theme_controller(self) -> ThemeController:
        """Controller of the theme."""
        return self._theme_controller

    @property
    def volume_controller(self) -> VolumeController | None:
        """Controller of the 3D view, None if the application has no 3D view."""
        return self._volume_controller

    @property
    def appearance_controller(self) -> AppearanceController | None:
        """Controller of the look of the 3D view, None if the application has no 3D view."""
        return self._appearance_controller

    @property
    def pipeline_model(self) -> PipelineModel:
        """Model representing the analysis pipeline state."""
        return self._pipeline_model

    @property
    def roi_controller(self) -> RoiStageController:
        """Controller managing the Stage 1 Region of Interest workflow."""
        return self._roi_controller

    @property
    def vis_sub_roi_controller(self) -> VisSubRoiController:
        """Controller coordinating the Visualization Sub-ROI workflow."""
        return self._vis_sub_roi_controller

    @property
    def blob_controller(self) -> BlobDetectionController | None:
        """Controller managing single-frame and Stage 3 blob detection."""
        return self._blob_controller

    @property
    def pipeline_controller(self) -> PipelineController:
        """Controller of the analysis pipeline."""
        return self._pipeline_controller

    @property
    def histogram_controller(self) -> HistogramController:
        """Controller of the intensity histograms."""
        return self._histogram_controller

    @property
    def tracking_result(self) -> TrackingResult | None:
        """Return the latest accepted tracking result."""
        return self._tracking_controller.result

    @property
    def workers(self) -> int:
        """Configured number of parallel worker processes."""
        return self._workers

    def _export_pipeline_params(self) -> None:
        """Save the current analysis parameters to a JSON preset."""
        title = texts.ACTION_EXPORT_PIPELINE_PARAMS.rstrip("…")
        dialog = QFileDialog(self._window, title)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter(texts.PIPELINE_PARAMS_JSON_FILTER)
        dialog.setDefaultSuffix("json")
        dialog.selectFile("pipeline-parameters.json")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        path = Path(dialog.selectedFiles()[0])
        try:
            preset = self._pipeline_model.capture_params()
            path.write_text(preset.model_dump_json(indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self._window, title, texts.PIPELINE_PARAMS_EXPORT_ERROR.format(error=error))

    def _import_pipeline_params(self) -> None:
        """Load a JSON preset and apply its validated analysis parameters."""
        title = texts.ACTION_IMPORT_PIPELINE_PARAMS.rstrip("…")
        filename, _ = QFileDialog.getOpenFileName(self._window, title, "", texts.PIPELINE_PARAMS_JSON_FILTER)
        if not filename:
            return

        model = self._pipeline_model
        try:
            if model.current_running_step is not None:
                raise ValueError(texts.PIPELINE_PARAMS_IMPORT_BUSY)
            preset = PipelinePreset.model_validate_json(Path(filename).read_bytes())
            self._roi_controller.apply_preset_roi(preset.roi)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self._window, title, texts.PIPELINE_PARAMS_IMPORT_ERROR.format(error=error))
            return

        model.set_preproc_params(preset.preprocessing)
        model.set_detection_params(preset.detection)
        model.set_tracking_params(preset.tracking)

    @property
    def engine(self) -> ExecutionBackend:
        """Configured execution engine for preprocessing, detection, and tracking."""
        return self._engine

    @property
    def gpu_device_id(self) -> int:
        """Configured CUDA device index for GPU execution."""
        return self._gpu_device_id

    @property
    def gpu_mem_fraction(self) -> float:
        """Configured maximum fraction of GPU VRAM allowed for CuPy."""
        return self._gpu_mem_fraction

    @property
    def gpu_multi_instance_policy(self) -> GpuMultiInstancePolicy:
        """Configured policy when multiple apkit4d instances share a GPU."""
        return self._gpu_multi_instance_policy

    def _show_video_export_dialog(self) -> None:
        dialog = VideoExportDialog(self._video_export_controller, self._window)
        dialog.exec()

    def _show_performance_settings_dialog(self) -> None:
        """Open the performance settings dialog."""
        dialog = PerformanceSettingsDialog(
            self._frame_loading_config,
            self._window,
        )

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._frame_loading_config = dialog.config()

            if self._volume_controller is not None:
                self._volume_controller.set_frame_loading_config(self._frame_loading_config)
                self._refresh_preloading()

    def _show_pipeline_settings_dialog(self) -> None:
        """Open the pipeline settings dialog."""
        dialog = PipelineSettingsDialog(
            self._workers,
            self._window,
            engine=self._engine,
            gpu_device_id=self._gpu_device_id,
            gpu_mem_fraction=self._gpu_mem_fraction,
            gpu_multi_instance_policy=self._gpu_multi_instance_policy,
        )

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._workers = clamp_worker_count(dialog.workers())
            selected_engine = dialog.engine()
            if isinstance(selected_engine, ExecutionBackend):
                self._engine = selected_engine
            self._gpu_device_id = dialog.gpu_device_id()
            self._gpu_mem_fraction = dialog.gpu_mem_fraction()
            self._gpu_multi_instance_policy = dialog.gpu_multi_instance_policy()

    def _refresh_preloading(self) -> None:
        """Update the preload queue according to the playback settings."""
        volume = self._volume_controller
        playback = self._playback_controller
        config = self._frame_loading_config
        source = self._file_controller.source

        if volume is None or source is None:
            return

        if config.mode == FrameLoadingMode.LAZY:
            volume.set_preload_frames([])
            return

        if config.mode == FrameLoadingMode.FULL:
            frames = list(range(playback.frame + 1, source.info.n_t))
            frames.extend(range(playback.frame + 1))
        else:
            frames = select_preload_frames(
                current_frame=playback.frame,
                last_frame=playback.last_frame,
                fps=playback.speed,
                step=playback.step,
                lookahead_seconds=config.lookahead_seconds,
            )

        volume.set_preload_frames(frames)

    @property
    def trajectory_controller(self) -> TrajectoryController | None:
        """Controller of 3D trajectory visualization, None if the application has no 3D view."""
        return self._trajectory_controller

    def apply_precomputed_session(self, session: PrecomputedSession, dt_s: float | None = None) -> None:
        """Hydrate pipeline stages, precomputed blobs, and trajectories from ``session``."""
        self._has_precomputed_session = True
        self._window.right_panel.set_stages_enabled(True)
        self._pipeline_model.reset_all()
        self._apply_session_params(session)
        if self._blob_controller is not None:
            self._blob_controller.on_normalization_toggled(
                self._pipeline_model.get_preproc_params().normalization_enabled
            )
        self._pipeline_controller.refresh_stage_gates()

        self._roi_controller.show_roi(session.roi)
        self._restore_analysis_session(session, dt_s)

    def _capture_analysis_session(self) -> Callable[[], None] | None:
        """Keep analysis state in memory for the next time this recording is opened.

        Returns:
            A callback that restores results and the parameters used by completed steps.
            None if no steps are complete or reopening saved results restores the same state.
        """
        completed = {}
        for step in PIPELINE_STEP_ORDER:
            if self._pipeline_model.get_status(step) == StepStatus.COMPLETED:
                completed[step] = self._pipeline_model.get_completed_params(step)
        if not completed:
            return None
        detection = self._pipeline_model.batch_results
        blobs, metadata = detection if detection is not None else (None, None)
        tracking = self.tracking_result
        steps = tuple(step.value for step in completed)
        source = self._file_controller.source
        from apkit4d.io.session import PrecomputedSession, PrecomputedSource, infer_completed_steps

        if isinstance(source, PrecomputedSource):
            saved = source.session
            if blobs is saved.blobs and tracking is saved.tracking and steps == infer_completed_steps(saved):
                return None  # The result can be reopened from disk.
        session = PrecomputedSession(
            blobs=blobs,
            metadata=metadata,
            tracking=tracking,
            completed_steps=steps,
        )
        return partial(self._restore_analysis_session, session, completed_params=completed)

    def _restore_analysis_session(
        self,
        session: PrecomputedSession,
        dt_s: float | None = None,
        *,
        completed_params: dict[PipelineStep, dict[str, Any]] | None = None,
    ) -> None:
        from apkit4d.io.session import infer_completed_steps

        completed = set(infer_completed_steps(session))
        for step in PIPELINE_STEP_ORDER:
            if step.value not in completed:
                break
            params = completed_params.get(step) if completed_params is not None else None
            self._pipeline_model.set_step_status(step, StepStatus.COMPLETED, completed_params=params)

        blobs_df = session.effective_blobs
        if self._blob_controller is not None:
            self._blob_controller.set_precomputed_blobs(blobs_df)
        if session.blobs is not None and session.metadata is not None:
            # saved results can be linked and exported again, like the blobs of a detection that just ran
            self._pipeline_model.set_batch_results(session.blobs, session.metadata)

        effective_dt = dt_s
        if effective_dt is None and self._file_controller.source is not None:
            effective_dt = self._file_controller.source.info.dt_s
        self._tracking_controller.set_precomputed_result(
            session.tracking,
            dt_s=effective_dt,
            current_frame=self._playback_controller.frame,
        )
        if blobs_df is None or blobs_df.empty:
            self._window.set_volume_visible(True)

    def _apply_session_params(self, session: PrecomputedSession) -> None:
        roi = self._pipeline_model.get_roi_params()
        self._pipeline_model.set_roi_params(roi.with_region(session.roi))
        if session.preproc_params is not None:
            self._pipeline_model.update_step_params(
                PipelineStep.PREPROCESSING, **session.preproc_params.model_dump()
            )
        if session.blob_params is not None:
            self._pipeline_model.update_step_params(
                PipelineStep.DETECTION, **session.blob_params.model_dump()
            )
        if session.tracking_config is not None:
            self._pipeline_model.update_step_params(
                PipelineStep.TRACKING, **session.tracking_config.model_dump()
            )

    def _clear_precomputed_session(self) -> None:
        self._has_precomputed_session = False
        self._tracking_controller.clear_result()
        self._pipeline_model.reset_all()

    def _on_file_loaded(self, _path: Path, source: FrameSource) -> None:
        playback = self._playback_controller
        playback.set_playing(False)
        playback.set_frame_count(source.info.n_t)
        playback.go_to_frame(0)

        self._window.right_panel.set_stages_enabled(True)
        if source.info.n_t <= 0:
            self._window.right_panel.batch_inspector.set_enabled_state(False)
            if batch_play := self._window.right_panel.get_play_button(PipelineStep.BATCH):
                batch_play.setEnabled(False)
        if self._blob_controller is not None:
            self._blob_controller.on_normalization_toggled(
                self._pipeline_model.get_preproc_params().normalization_enabled
            )
        self._pipeline_controller.refresh_stage_gates()

        self._window.set_volume_visible(True)
        from apkit4d.io.session import PrecomputedSource

        if isinstance(source, PrecomputedSource):
            self.apply_precomputed_session(source.session, dt_s=source.info.dt_s)
        elif self._has_precomputed_session:
            self._clear_precomputed_session()

        self._window.playback_bar.setEnabled(True)

    def _on_file_closed(self) -> None:
        if self._has_precomputed_session:
            self._clear_precomputed_session()
        self._window.right_panel.set_stages_enabled(False)

    def _on_volume_failed(self) -> None:
        self._playback_controller.set_playing(False)  # otherwise every frame would report the same error

    def _on_detection_completed(self) -> None:
        self._window.set_volume_visible(False)

    def _on_detection_cleared(self) -> None:
        self._window.set_volume_visible(True)

    def _on_tracking_completed(self, _result: TrackingResult) -> None:
        self._window.set_scalar_bar_visible(True)

    def _commit_preprocessing_stage(self) -> None:
        """Auto-commit the active preprocessing configuration and complete Stage 2."""
        if preproc_sec := self.pipeline_controller.view.get_section(PipelineStep.PREPROCESSING):
            section_params = cast(PreprocessingInspector, preproc_sec).get_params()
            if section_params != self._pipeline_model.get_preproc_params():
                self._pipeline_model.set_preproc_params(section_params)
        self._pipeline_controller.complete_stage(PipelineStep.PREPROCESSING)

    def _on_step_params_changed(self, step: PipelineStep) -> None:
        if step != PipelineStep.PREPROCESSING:
            return
        params = self.pipeline_model.get_preproc_params()
        if self._volume_controller is not None:
            self._volume_controller.apply_preproc_params(params)
        if self._blob_controller is not None:
            self._blob_controller.on_normalization_toggled(params.normalization_enabled)

    def _on_suggest_window_clicked(self) -> None:
        if self._volume_controller is not None:
            self._volume_controller.suggest_intensity_window()

    def _on_window_suggested(self, lo: float, hi: float) -> None:
        if preproc_sec := self.pipeline_controller.view.get_section(PipelineStep.PREPROCESSING):
            cast(PreprocessingInspector, preproc_sec).set_intensity_window(lo, hi)
