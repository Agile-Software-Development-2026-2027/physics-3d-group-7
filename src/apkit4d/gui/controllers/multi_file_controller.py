from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QModelIndex, QObject, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QListWidgetItem

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.models import (
    DetectionConfig,
    ExecutionBackend,
    PreprocessingConfig,
    RoiConfig,
    TrackingConfig,
)
from apkit4d.core.roi import RegionOfInterest, voxel_center_bounds
from apkit4d.core.system import clamp_worker_count, default_worker_count
from apkit4d.gui.constants import texts
from apkit4d.gui.controllers.file_controller import FileController, FrameSource
from apkit4d.gui.controllers.task_runner import TaskRunner
from apkit4d.gui.controllers.trajectory_detection import detect_sequence
from apkit4d.gui.models.pipeline_model import PipelineModel, PipelineStep
from apkit4d.gui.views.main_window import MainWindow

if TYPE_CHECKING:
    from apkit4d.io.saved_results import SavedResults

_STATUS_ROLE = Qt.ItemDataRole.UserRole + 1
_PERSONALIZED_SETTINGS_INDEX = 1


@dataclass(frozen=True)
class RecordingSettings:
    """Hold the analysis settings for one recording.

    Attributes:
        preprocessing: Settings for preparing frames before detection.
        detection: Settings for detecting blobs.
        tracking: Settings for linking detections.
        roi: Spatial crop in micrometers, or None to process the full volume.
        first: First frame to process and export, numbered from 1.
        last: Last frame to process and export, inclusive and numbered from 1.
        include_tracking: Whether to run tracking for this recording.
    """

    preprocessing: PreprocessingConfig
    detection: DetectionConfig
    tracking: TrackingConfig
    roi: RegionOfInterest | None
    first: int
    last: int
    include_tracking: bool


def _process_recordings(
    recordings: tuple[tuple[Path, RecordingSettings], ...],
    output_dir: Path,
    fmt: str,
    channel: int,
    update: Callable[[int, str, str], None],
    workers: int | None = None,
    backend: ExecutionBackend = ExecutionBackend.CPU_FAST,
) -> int:
    """Process and export the selected frame range of each recording.

    Each recording gets its own output directory, even when input names match.

    Args:
        recordings: Ordered pairs of input paths and their analysis settings.
        output_dir: Existing folder in which to create the batch output directory.
        fmt: Table format for exported detections and tracks.
        channel: Zero-based channel index to read from every recording.
        update: Callback receiving a row index, status, and optional result path.
        workers: Optional number of parallel workers, clamped to physical CPU cores.

    Returns:
        Number of recordings whose results were saved successfully.
    """
    resolved_workers = default_worker_count() if workers is None else clamp_worker_count(workers)
    folder_name = f"apkit4d-batch-{date.today().isoformat()}"
    run_dir = output_dir / folder_name
    run_number = 1
    while True:
        try:
            run_dir.mkdir()
        except FileExistsError:
            run_number += 1
            run_dir = output_dir / f"{folder_name}-{run_number}"
        else:
            break
    completed = 0
    for row, (path, settings) in enumerate(recordings):
        update(row, texts.MULTI_FILE_OPENING, "")
        try:
            first = settings.first - 1
            last = settings.last - 1
            if first > last:
                raise ValueError(texts.MULTI_FILE_FRAME_ORDER_ERROR)
            preproc = settings.preprocessing
            detection = settings.detection
            tracking = settings.tracking if settings.include_tracking else None
            from apkit4d.batching.export import save_batch_results
            from apkit4d.io.czi import CziSource
            from apkit4d.tracking.linker import ParticleLinker
            from apkit4d.tracking.motion import compute_xy_side_um

            with closing(CziSource(path, channel=channel)) as source:
                info = source.info
                if settings.roi is not None:
                    roi_bounds = settings.roi.bounds
                    volume_bounds = voxel_center_bounds((info.n_z, info.n_y, info.n_x), info.voxel)
                    if any(
                        not (volume_bounds[i] <= roi_bounds[i] <= roi_bounds[i + 1] <= volume_bounds[i + 1])
                        for i in (0, 2, 4)
                    ):
                        raise ValueError(texts.MULTI_FILE_ROI_BOUNDS_ERROR)
                if last >= info.n_t:
                    raise ValueError(
                        texts.MULTI_FILE_FRAME_LIMIT_ERROR.format(last=last + 1, frames=info.n_t)
                    )
                data = detect_sequence(
                    source,
                    preproc,
                    detection,
                    RoiConfig().with_region(settings.roi).with_frame_range(FrameRange(first, last)),
                    workers=resolved_workers,
                    backend=backend,
                    progress_callback=lambda done, total, row=row: update(
                        row, texts.MULTI_FILE_DETECTING.format(done=done, total=total), ""
                    ),
                )
            tracks = None
            if tracking is not None:
                update(row, texts.MULTI_FILE_TRACKING_STATUS, "")
                xy_side_um = compute_xy_side_um(data.metadata)
                tracks = (
                    ParticleLinker(tracking, backend=backend)
                    .link(data.detections, dt_s=data.dt_s, xy_side_um=xy_side_um)
                    .tracks
                )
            update(row, texts.MULTI_FILE_SAVING, "")
            result = save_batch_results(
                data.detections,
                data.metadata,
                run_dir / str(row + 1),
                fmt,
                first,
                last,
                progress=lambda _done, _total: None,
                tracks=tracks,
                tracking_config=tracking,
            )
        except Exception as error:
            update(row, texts.MULTI_FILE_RECORDING_ERROR.format(error=error), "")
        else:
            completed += 1
            update(row, texts.MULTI_FILE_SAVED, str(result.params_path))
    return completed


class MultiFileController(QObject):
    """Connect the File menu and the batch panel to background processing.

    The active recording supplies the channel and the common analysis settings.
    The controller reads the current pipeline and export settings when Run is clicked.

    Args:
        window: Main window with the batch controls and export settings.
        files: Controller that opens the reference recording.
        pipeline: Model holding the current analysis parameters.
        parent: Qt parent that owns this controller.
        show_roi: Function applying the effective ROI to the active recording.
        capture_session: Function capturing completed analysis and returning a callback to restore it.

    Signals:
        recording_updated: Carries the row index, status, and optional result path.
    """

    recording_updated = Signal(int, str, str)

    def __init__(
        self,
        window: MainWindow,
        files: FileController,
        pipeline: PipelineModel,
        parent: QObject,
        show_roi: Callable[[RegionOfInterest | None], None],
        capture_session: Callable[[], Callable[[], None] | None],
        *,
        worker_count: Callable[[], int] | None = None,
        engine: Callable[[], ExecutionBackend] | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._panel = window.multi_file_panel
        self._export = window.right_panel.batch_inspector
        self._files = files
        self._pipeline = pipeline
        self._show_roi = show_roi
        self._capture_session = capture_session
        self._worker_count: Callable[[], int] = worker_count or default_worker_count
        self._engine: Callable[[], ExecutionBackend] = engine or (lambda: ExecutionBackend.CPU_FAST)
        # Keep a function per recording to restore its analysis when switching back
        self._sessions: dict[Path, Callable[[], None]] = {}
        self._saved_results: dict[Path, Path] = {}
        self._imported_results: dict[Path, SavedResults] = {}
        self._pending_results: dict[Path, SavedResults] = {}
        self._standalone_pending = False
        # Store the new reference path, the row to remove if any, and the function
        # that restores the previous settings.
        self._replacement: tuple[Path, int | None, Callable[[RecordingSettings], None]] | None = None
        self._common_settings: RecordingSettings | None = None
        self._recording_settings: dict[Path, RecordingSettings] = {}
        self._recording_rois: dict[Path, RegionOfInterest | None] = {}
        self._personalized_recordings: set[Path] = set()
        # The active CZI path, if it can be used as the batch reference
        self._reference: Path | None = None
        # Paths selected via Open while the first recording loads
        self._pending: tuple[Path, ...] = ()
        # Paths queued for processing when the user clicks Run
        self._recordings: list[Path] = []
        # ID of the running batch, or None when idle
        self._task: int | None = None

        self._runner = TaskRunner(self)
        self._runner.succeeded.connect(self._finished)
        self._runner.failed.connect(self._failed)
        self.recording_updated.connect(self._show_recording_status)
        window.files_selected.connect(self._open_files)
        window.files_added.connect(self._add_files)
        files.standalone_opening.connect(self._on_external_open)
        files.loaded.connect(self._loaded)
        files.closed.connect(self._closed)
        files.open_failed.connect(self._open_failed)
        self._panel.run.clicked.connect(self._run)
        self._panel.recordings.itemDoubleClicked.connect(self._open_result)
        self._panel.recordings.itemSelectionChanged.connect(self._refresh)
        self._panel.recordings.model().rowsMoved.connect(self._reorder_recording)
        self._panel.remove.clicked.connect(self._remove_selected)
        self._panel.settings_mode.activated.connect(self._change_settings_mode)

    def _open_files(self, paths: list[Path]) -> None:
        if not paths or not self._queue_idle():
            return
        recordings, results = self._resolve_queue(paths)
        if not recordings:
            return
        # Keep the existing queue until the new reference opens successfully.
        self._pending = tuple(recordings)
        self._pending_results = results
        self._refresh()
        self._open_recording(recordings[0], results)

    def _resolve_queue(self, paths: list[Path]) -> tuple[list[Path], dict[Path, SavedResults]]:
        """Resolve mixed inputs to unique CZI paths in selection order.

        Args:
            paths: CZI recordings and saved-results JSON files selected by the user.

        Returns:
            The ordered CZI paths and a mapping from each CZI to its first
            selected results JSON, when available.
        """
        recordings = []
        results_by_path = {}
        for path in paths:
            path = path.resolve()
            if path.suffix.lower() == ".json":
                resolved = self._files.resolve_results(path)
                if resolved is None:
                    continue
                path, results = resolved
                results_by_path.setdefault(path, results)
            recordings.append(path)
        return list(dict.fromkeys(recordings)), results_by_path

    def _open_recording(self, path: Path, imported: dict[Path, SavedResults]) -> None:
        """Open a CZI with its results when available.

        Args:
            path: CZI recording to open.
            imported: Results supplied as JSON for the queue being opened or reviewed.
        """
        if path in imported:
            self._files.open_resolved_results(path, imported[path])
        elif path in self._saved_results and not self._pending:
            resolved = self._files.resolve_results(self._saved_results[path])
            if resolved is None:
                self._open_failed(path)
            else:
                self._files.open_resolved_results(path, resolved[1])
        else:
            self._files.open_file(path)

    def _add_files(self, paths: list[Path]) -> None:
        """Add selected recordings to the batch queue.

        Args:
            paths: Paths selected via Add files.
        """
        if self._reference is None or not self._queue_idle():
            return
        new_paths, results = self._resolve_queue(paths)
        if not new_paths:
            return
        self._imported_results.update(results)
        # Clear old results and settings so each recording uses its newly added json
        for path in results:
            self._sessions.pop(path, None)
            self._saved_results.pop(path, None)
            self._recording_settings.pop(path, None)
            self._recording_rois.pop(path, None)
            self._personalized_recordings.add(path)
        all_paths = (self._recordings or [self._reference]) + new_paths
        self._recordings = list(dict.fromkeys(all_paths))
        self._show_queue()

    def _loaded(self, path: Path, source: FrameSource) -> None:
        """Update the reference and confirm a pending selection when its first file loads.

        Args:
            path: Path to the newly opened recording.
            source: Open recording that supplies the frame count.
        """
        path = path.resolve()
        self._reference = (
            path if path.is_file() and path.suffix.lower() == ".czi" and source.info.n_t else None
        )
        if self._standalone_pending:
            self._standalone_pending = False
            self._reset_queue()
            self._panel.recordings.clear()
            self._panel.status.clear()
        if self._pending and path == self._pending[0]:
            self._reset_queue()
            self._recordings = list(self._pending)
            self._imported_results = self._pending_results
            self._pending_results = {}
            self._personalized_recordings = set(self._imported_results)
            self._common_settings = self._capture_settings()
            self._recording_rois[path] = self._common_settings.roi
            self._pending = ()
            self._show_queue()
        # Restore settings after switching references, then remove the old row if requested
        if self._replacement is not None and path == self._replacement[0]:
            _, row, restore_settings = self._replacement
            self._replacement = None
            assert self._common_settings is not None
            restore_settings(self._settings_for_recording(path, self._common_settings))
            if restore_session := self._sessions.get(path):
                restore_session()
            if row is not None:
                self._remove_row(row)
        elif self._common_settings is not None and path in self._recordings:
            settings = self._settings_for_recording(path, self._common_settings)
            self._restore_settings(settings)
            from apkit4d.io.session import PrecomputedFrameSource

            if not isinstance(source, PrecomputedFrameSource) and (
                restore_session := self._sessions.get(path)
            ):
                restore_session()
        self._mark_active_recording()
        self._refresh()

    def _closed(self) -> None:
        self._reference = None
        # Clear the highlight for the closed recording
        self._mark_active_recording()
        self._refresh()

    def _reset_queue(self) -> None:
        self._recordings.clear()
        self._recording_settings.clear()
        self._recording_rois.clear()
        self._sessions.clear()
        self._saved_results.clear()
        self._imported_results.clear()
        self._personalized_recordings.clear()
        self._common_settings = None

    def _open_failed(self, path: Path) -> None:
        if self._standalone_pending:
            self._standalone_pending = False
            self._refresh()
        if self._pending and path == self._pending[0]:
            self._clear_pending()
        if self._replacement is not None and path == self._replacement[0]:
            self._clear_pending()
            self._panel.status.setText(texts.MULTI_FILE_REPLACEMENT_ERROR)

    def _on_external_open(self) -> None:
        # If the queue is empty, the standalone file can open without a pending queue reset.
        self._standalone_pending = bool(self._recordings)
        self._clear_pending()

    def _clear_pending(self) -> None:
        self._pending = ()
        self._pending_results = {}
        self._replacement = None
        self._refresh()

    def _show_queue(self) -> None:
        """Rebuild the visible queue with any existing saved results."""
        self._panel.recordings.clear()
        for row, path in enumerate(self._recordings):
            self._panel.recordings.addItem(path.name)
            status = texts.MULTI_FILE_SAVED if self._result_path(path) else texts.MULTI_FILE_READY
            self._show_recording_status(row, status, "")
        self._panel.status.clear()
        self._window.show_multi_file_panel()
        self._refresh()

    def _queue_idle(self) -> bool:
        return (
            self._task is None
            and not self._pending
            and self._replacement is None
            and not self._standalone_pending
        )

    def _refresh(self) -> None:
        """Enable controls based on whether a reference is loaded and a batch can start."""
        idle = self._queue_idle()
        self._window.open_action.setEnabled(idle)
        self._window.add_files_action.setEnabled(idle and self._reference is not None)
        self._panel.run.setEnabled(idle and self._reference is not None and bool(self._recordings))
        self._panel.tracking.setEnabled(idle)
        mode = self._panel.settings_mode
        mode.setEnabled(idle and self._reference in self._recordings)
        mode.setCurrentIndex(
            _PERSONALIZED_SETTINGS_INDEX if self._reference in self._personalized_recordings else 0
        )
        self._panel.remove.setEnabled(
            idle and len(self._recordings) > 1 and bool(self._panel.recordings.selectedItems())
        )
        self._panel.recordings.setDragDropMode(
            QAbstractItemView.DragDropMode.InternalMove if idle else QAbstractItemView.DragDropMode.NoDragDrop
        )

    def _reorder_recording(
        self,
        _source_parent: QModelIndex,
        first: int,
        last: int,
        _target_parent: QModelIndex,
        destination: int,
    ) -> None:
        """Keep the batch order in sync with the list.

        Args:
            _source_parent: Parent index from Qt, unused.
            first: First row to move.
            last: Last row to move, inclusive.
            _target_parent: Parent index from Qt, unused.
            destination: Insertion row before the move.
        """
        moved = self._recordings[first : last + 1]
        del self._recordings[first : last + 1]
        # The target row number is smaller after removing rows above it
        if destination > last:
            destination -= len(moved)
        self._recordings[destination:destination] = moved

    def _remove_selected(self) -> None:
        """Remove the selected input from the queue and keep the other rows intact."""
        if not self._panel.remove.isEnabled():
            return
        item = self._panel.recordings.selectedItems()[0]
        row = self._panel.recordings.row(item)
        if self._recordings[row] == self._reference:
            # Use the row below if there is one. Otherwise, use the row above
            next_row = row + 1 if row + 1 < len(self._recordings) else row - 1
            next_path = self._recordings[next_row]
            self._open_reference(next_path, row_to_remove=row)
            # _loaded() removes the row after the new recording opens
            return
        self._remove_row(row)

    def _open_reference(self, path: Path, *, row_to_remove: int | None = None) -> None:
        """Open a reference and preserve the current batch settings.

        Args:
            path: Recording to open as the new reference.
            row_to_remove: Queue row to remove after opening succeeds, if any.
        """
        self._remember_active_settings()
        self._remember_active_session()
        if self._common_settings is None:
            self._common_settings = self._capture_settings()
        restore = partial(
            self._restore_settings,
            folder=self._export.output_dir.text(),
            fmt=self._export.format.currentText(),
        )
        self._replacement = (path, row_to_remove, restore)
        self._refresh()
        self._open_recording(path, self._imported_results)

    def _capture_settings(self) -> RecordingSettings:
        """Read the current analysis settings and frame bounds from the controls."""
        frames = self._export.selected_frames
        return RecordingSettings(
            preprocessing=self._pipeline.get_preproc_params(),
            detection=DetectionConfig(**self._pipeline.get_step_params(PipelineStep.DETECTION)),
            tracking=TrackingConfig(**self._pipeline.get_step_params(PipelineStep.TRACKING)),
            roi=self._pipeline.get_roi_params().region,
            first=frames.start_display if frames is not None else 1,
            last=frames.end_display if frames is not None else 1,
            include_tracking=self._panel.tracking.isChecked(),
        )

    def _remember_active_settings(self) -> None:
        """Save visible settings to the common profile or to the active recording."""
        path = self._reference
        if path is None or path not in self._recordings:
            return
        settings = self._capture_settings()
        if path in self._personalized_recordings:
            imported = self._imported_results.get(path)
            if imported is not None and path not in self._recording_settings:
                source = self._files.source
                from apkit4d.io.session import PrecomputedFrameSource

                if (
                    not isinstance(source, PrecomputedFrameSource)
                    or source.params_path != imported.params_path
                ):
                    return
            self._recording_settings[path] = settings
        else:
            self._common_settings = settings
        self._recording_rois[path] = settings.roi

    def _remember_active_session(self) -> None:
        """Remember how to restore the active recording's completed analysis."""
        path = self._reference
        if path is None or path not in self._recordings:
            return
        result = self._saved_results.get(path)
        source = self._files.source
        from apkit4d.io.session import PrecomputedFrameSource

        if (
            result is None
            and path not in self._imported_results
            and isinstance(source, PrecomputedFrameSource)
            and source.params_path is not None
        ):
            self._saved_results[path] = source.params_path
        if result is not None and (
            not isinstance(source, PrecomputedFrameSource) or source.params_path != result
        ):
            return
        session = self._capture_session()
        if session is not None:
            self._sessions[path] = session
        else:
            self._sessions.pop(path, None)

    def _settings_for_recording(self, path: Path, common: RecordingSettings) -> RecordingSettings:
        """Choose the settings enabled for this recording.

        Args:
            path: Recording in the batch.
            common: Shared analysis settings for the batch.

        Returns:
            The recording's own settings if enabled, otherwise the shared settings.
        """
        roi = self._recording_rois.get(path)
        imported = self._imported_results.get(path)
        if path not in self._personalized_recordings:
            return replace(common, roi=roi)
        settings = self._recording_settings.get(path)
        if settings is not None:
            return replace(settings, roi=roi)
        if imported is None:
            return replace(common, roi=roi)
        params = imported.session_parameters()
        metadata = imported.metadata
        return RecordingSettings(
            preprocessing=params.preproc_params or common.preprocessing,
            detection=params.blob_params or common.detection,
            tracking=params.tracking_config or common.tracking,
            roi=self._recording_rois.get(path, params.roi),
            first=self._saved_frame(metadata.get("t0"), common.first),
            last=self._saved_frame(metadata.get("t1"), common.last),
            include_tracking=bool(metadata.get("tracks_table")) or params.tracking_config is not None,
        )

    @staticmethod
    def _saved_frame(value: object, default: int) -> int:
        """Convert a frame index from saved metadata to GUI numbering.

        Args:
            value: Zero-based frame index read from the results JSON.
            default: One-based frame number to use if the index is missing or invalid.

        Returns:
            The one-based frame number to display.
        """
        return value + 1 if isinstance(value, int) and value >= 0 else default

    def _change_settings_mode(self, index: int) -> None:
        """Switch the active recording between common and individual settings.

        Args:
            index: Index of the selected settings mode.
        """
        path = self._reference
        if path is None or path not in self._recordings:
            return
        personalized = index == _PERSONALIZED_SETTINGS_INDEX
        if personalized == (path in self._personalized_recordings):
            return
        self._remember_active_settings()
        common = self._common_settings or self._capture_settings()
        if personalized:
            self._personalized_recordings.add(path)
        else:
            self._personalized_recordings.discard(path)
        self._restore_settings(self._settings_for_recording(path, common))
        row = self._recordings.index(path)
        item = self._panel.recordings.item(row)
        self._show_recording_status(row, item.data(_STATUS_ROLE), "")

    def _restore_settings(
        self, settings: RecordingSettings, *, folder: str | None = None, fmt: str | None = None
    ) -> None:
        """Apply saved settings to the active recording.

        Args:
            settings: Analysis settings and frame bounds to restore.
            folder: Export folder to keep when changing recordings.
            fmt: Export format to keep when changing recordings.
        """
        self._pipeline.set_preproc_params(settings.preprocessing)
        self._pipeline.set_detection_params(settings.detection)
        self._pipeline.set_tracking_params(settings.tracking)
        roi = self._pipeline.get_roi_params()
        if roi.region != settings.roi or settings.roi is not None:
            self._pipeline.set_roi_params(roi.with_region(settings.roi))
            self._show_roi(settings.roi)
        if folder is not None:
            self._export.output_dir.setText(folder)
        if fmt is not None:
            self._export.format.setCurrentText(fmt)
        self._export.set_selected_frames(settings.first, settings.last)
        self._panel.tracking.setChecked(settings.include_tracking)

    def _remove_row(self, row: int) -> None:
        path = self._recordings.pop(row)
        self._recording_settings.pop(path, None)
        self._recording_rois.pop(path, None)
        self._sessions.pop(path, None)
        self._saved_results.pop(path, None)
        self._imported_results.pop(path, None)
        self._personalized_recordings.discard(path)
        self._panel.recordings.takeItem(row)
        self._panel.status.clear()
        self._refresh()

    def _run(self) -> None:
        """Read settings on the GUI thread and submit the batch to the worker."""
        source = self._files.source
        if source is None or not self._panel.run.isEnabled():
            return
        folder = self._export.output_dir.text().strip()
        if not folder:
            self._panel.status.setText(texts.MULTI_FILE_OUTPUT_ERROR)
            return

        output_dir = Path(folder).expanduser().resolve()
        if not output_dir.is_dir():
            self._panel.status.setText(texts.MULTI_FILE_OUTPUT_ERROR)
            return
        if self._export.selected_frames is None:
            self._panel.status.setText(texts.MULTI_FILE_NO_FRAMES_ERROR)
            return

        self._remember_active_settings()
        common = self._common_settings or self._capture_settings()
        # Validate the shared settings once when all recordings use them.
        if not self._personalized_recordings:
            if common.first > common.last:
                self._panel.status.setText(texts.MULTI_FILE_FRAME_ORDER_ERROR)
                return
            if not common.preprocessing.normalization_enabled:
                self._panel.status.setText(texts.DETECTION_REQUIRES_NORMALIZATION)
                return
        recordings = []
        for path in self._recordings:
            settings = self._settings_for_recording(path, common)
            recordings.append((path, settings))
        job = partial(
            _process_recordings,
            tuple(recordings),
            output_dir,
            self._export.format.currentText(),
            getattr(source, "channel", 0),
            self.recording_updated.emit,
            workers=clamp_worker_count(self._worker_count()),
            backend=self._engine(),
        )
        for row in range(len(self._recordings)):
            self._show_recording_status(row, texts.MULTI_FILE_QUEUED, "")
        self._panel.status.setText(texts.MULTI_FILE_PROCESSING)
        self._task = self._runner.run(job)
        self._refresh()

    def _show_recording_status(self, row: int, status: str, result: str) -> None:
        path = self._recordings[row]
        item = self._panel.recordings.item(row)
        if result and status == texts.MULTI_FILE_SAVED and self._task is not None:
            if path in self._imported_results and self._common_settings is not None:
                self._recording_settings.setdefault(
                    path, self._settings_for_recording(path, self._common_settings)
                )
            self._saved_results[path] = Path(result)
            self._imported_results.pop(path, None)
            self._sessions.pop(path, None)
        result_path = self._result_path(path)
        mode = (
            texts.MULTI_FILE_PERSONAL_PROFILE
            if path in self._personalized_recordings
            else texts.MULTI_FILE_COMMON_PROFILE
        )
        label = f"{path.name}  -  {status}  -  {mode}"
        if status == texts.MULTI_FILE_SAVED and result_path:
            label += f"  -  {result_path}"
        item.setText(label)
        item.setData(_STATUS_ROLE, status)
        hint = texts.MULTI_FILE_OPEN_RESULT_HINT if result_path else texts.MULTI_FILE_OPEN_RECORDING_HINT
        tooltip = f"{path}\n{status}\n{mode}\n{hint}"
        if result_path:
            tooltip += f"\n{result_path}"
        item.setToolTip(tooltip)
        self._mark_active_result(item)

    def _result_path(self, path: Path) -> Path | None:
        """Return the JSON path associated with a CZI, if available."""
        imported = self._imported_results.get(path)
        return imported.params_path if imported is not None else self._saved_results.get(path)

    def _open_result(self, item: QListWidgetItem) -> None:
        """Open a queued recording or its saved result after a double-click.

        Args:
            item: List item for the requested recording.
        """
        if not self._queue_idle():
            return
        row = self._panel.recordings.row(item)
        path = self._recordings[row]
        source = self._files.source
        if path == self._reference:
            result = self._result_path(path)
            from apkit4d.io.session import PrecomputedFrameSource

            if result is None or (
                isinstance(source, PrecomputedFrameSource) and source.params_path == result
            ):
                return
            # Prefer the newly generated result over the currently displayed analysis
            self._open_reference(path)
            if self._replacement is not None:
                self._sessions.pop(path, None)
        else:
            self._open_reference(path)

    def _mark_active_recording(self) -> None:
        for row in range(self._panel.recordings.count()):
            self._mark_active_result(self._panel.recordings.item(row))

    def _mark_active_result(self, item: QListWidgetItem) -> None:
        """Highlight the row for the recording currently in the viewer.

        Args:
            item: List item to compare against the active recording.
        """
        row = self._panel.recordings.row(item)
        font = item.font()
        font.setBold(self._recordings[row] == self._reference)
        item.setFont(font)

    def _finished(self, task: int, completed: int) -> None:
        if task == self._task:
            self._task = None
            self._panel.status.setText(
                texts.MULTI_FILE_COMPLETE.format(completed=completed, total=len(self._recordings))
            )
            self._refresh()

    def _failed(self, task: int, error: Exception) -> None:
        if task == self._task:
            self._task = None
            for row in range(len(self._recordings)):
                self._show_recording_status(row, texts.MULTI_FILE_FAILED, "")
            self._panel.status.setText(texts.MULTI_FILE_START_ERROR.format(error=error))
            self._refresh()
