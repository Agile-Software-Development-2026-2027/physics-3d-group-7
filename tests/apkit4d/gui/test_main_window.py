import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QAction, QDragEnterEvent, QDragLeaveEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QLabel, QScrollArea, QWidget

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.models import DetectionConfig, TrackingConfig
from apkit4d.core.system import default_worker_count, physical_core_count
from apkit4d.gui import app as gui_app
from apkit4d.gui.app import run
from apkit4d.gui.constants import application, names, shortcuts, texts
from apkit4d.gui.controllers.main_controller import MainController
from apkit4d.gui.models.frame_loading_config import (
    FrameLoadingConfig,
    FrameLoadingMode,
)
from apkit4d.gui.models.pipeline_model import PipelineStep, StepStatus
from apkit4d.gui.views.main_window import MainWindow
from apkit4d.io.session import PrecomputedSession
from apkit4d.tracking.linker import TrackingResult


@pytest.fixture
def window(qtbot):
    win = MainWindow()
    qtbot.addWidget(win)
    return win


@pytest.fixture
def czi_file(tmp_path):
    path = tmp_path / "sample.czi"
    path.write_bytes(b"")
    return path


def test_open_file_emits_the_path(window, qtbot, czi_file):
    with qtbot.waitSignal(window.file_opened):
        assert window.open_file(czi_file)


def test_open_file_rejects_other_formats(window, qtbot, tmp_path):
    path = tmp_path / "sample.tif"
    path.write_bytes(b"")
    with qtbot.assertNotEmitted(window.file_opened):
        assert not window.open_file(path)


def test_open_file_rejects_missing_files(window, qtbot, tmp_path):
    with qtbot.assertNotEmitted(window.file_opened):
        assert not window.open_file(tmp_path / "missing.czi")


def test_open_action_opens_the_chosen_file(window, qtbot, czi_file, monkeypatch):
    # the user picks czi_file in the file dialog
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(czi_file)], ""))
    with qtbot.waitSignal(window.file_opened) as blocker:
        window.findChild(QAction, "open_action").trigger()
    assert blocker.args == [czi_file]


def test_drop_surface_opens_a_czi_file(window, qtbot, czi_file):
    surface = window.findChild(QLabel, names.CENTER_PLACEHOLDER)
    assert not surface.property("dragActive")
    mime_data = QMimeData()
    mime_data.setUrls([QUrl.fromLocalFile(str(czi_file))])

    drag_event = QDragEnterEvent(
        QPoint(0, 0),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(surface, drag_event)
    assert drag_event.isAccepted()
    assert surface.property("dragActive")

    QApplication.sendEvent(surface, QDragLeaveEvent())
    assert not surface.property("dragActive")

    QApplication.sendEvent(
        surface,
        QDragEnterEvent(
            QPoint(0, 0),
            Qt.DropAction.CopyAction,
            mime_data,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert surface.property("dragActive")

    drop_event = QDropEvent(
        QPointF(0, 0),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    with qtbot.waitSignal(window.file_opened) as blocker:
        QApplication.sendEvent(surface, drop_event)
    assert blocker.args == [czi_file]
    assert not surface.property("dragActive")


def test_drop_surface_opens_json_results(window, qtbot, tmp_path):
    results_file = tmp_path / "sample_blobs_params.json"
    results_file.write_text("{}")
    surface = window.findChild(QLabel, names.CENTER_PLACEHOLDER)
    mime_data = QMimeData()
    mime_data.setUrls([QUrl.fromLocalFile(str(results_file))])
    drag_event = QDragEnterEvent(
        QPoint(0, 0),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(surface, drag_event)
    assert drag_event.isAccepted()
    drop_event = QDropEvent(
        QPointF(0, 0),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )

    with qtbot.waitSignal(window.results_opened) as blocker:
        QApplication.sendEvent(surface, drop_event)

    assert blocker.args == [results_file]


def test_drop_surface_opens_multiple_supported_files_as_a_batch(window, qtbot, czi_file, tmp_path):
    results_file = tmp_path / "sample_blobs_params.json"
    unsupported_file = tmp_path / "notes.txt"
    results_file.touch()
    unsupported_file.touch()

    surface = window.findChild(QLabel, names.CENTER_PLACEHOLDER)
    mime_data = QMimeData()
    mime_data.setUrls([QUrl.fromLocalFile(str(path)) for path in (czi_file, unsupported_file, results_file)])
    drag_event = QDragEnterEvent(
        QPoint(0, 0),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(surface, drag_event)
    assert drag_event.isAccepted()

    drop_event = QDropEvent(
        QPointF(0, 0),
        Qt.DropAction.CopyAction,
        mime_data,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    with qtbot.waitSignal(window.files_selected) as blocker:
        QApplication.sendEvent(surface, drop_event)

    assert drop_event.isAccepted()
    assert blocker.args == [[czi_file, results_file]]
    assert not surface.property("dragActive")


def test_center_switches_between_drop_surface_and_view_when_file_loads(window):
    view = QWidget()
    window.set_view(view)
    window.show()

    surface = window.findChild(QLabel, names.CENTER_PLACEHOLDER)
    assert surface.isVisible()
    assert not view.isVisible()

    window.set_current_file(Path("sample.czi"))
    assert view.isVisible()
    assert not surface.isVisible()

    window.set_current_file(None)
    assert surface.isVisible()
    assert not view.isVisible()


def test_quit_action_closes_the_window(window):
    window.show()
    window.findChild(QAction, "quit_action").trigger()
    assert not window.isVisible()


def test_export_video_action_requests_export(window, qtbot):
    action = window.findChild(QAction, names.EXPORT_VIDEO_ACTION)
    assert action is not None
    assert action.shortcut().toString() == shortcuts.EXPORT_VIDEO
    assert not action.isEnabled()

    with qtbot.assertNotEmitted(window.video_export_requested):
        action.trigger()

    window.set_current_file(Path("sample.czi"))
    assert action.isEnabled()
    with qtbot.waitSignal(window.video_export_requested):
        action.trigger()


@pytest.mark.parametrize(
    "name",
    [
        names.SHOW_VOLUME_ACTION,
        names.SHOW_OUTLINE_ACTION,
        names.SHOW_SCALAR_BAR_ACTION,
        names.SHOW_AXES_ACTION,
        names.SHOW_BLOBS_ACTION,
        names.SHOW_TRAJECTORIES_ACTION,
    ],
)
def test_layer_actions_are_disabled_without_a_loaded_file(window, name):
    action = window.findChild(QAction, name)
    assert action is not None
    assert not action.isEnabled()

    window.set_current_file(Path("sample.czi"))
    assert action.isEnabled()

    window.set_current_file(None)
    assert not action.isEnabled()


def test_export_pipeline_parameters(window, qapp, tmp_path, monkeypatch):
    from apkit4d.gui.controllers import main_controller

    path = tmp_path / "pipeline.json"
    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Accepted
    dialog.selectedFiles.return_value = [str(path)]
    monkeypatch.setattr(main_controller, "QFileDialog", MagicMock(return_value=dialog))
    controller = MainController(window, qapp, window, view=MagicMock())
    model = controller.pipeline_model
    model.update_step_params(PipelineStep.ROI, x_min=1.0, x_max=9.0, t0=2, t1=5)
    model.update_step_params(PipelineStep.PREPROCESSING, denoise_xy_scale_um=1.5)
    model.update_step_params(PipelineStep.DETECTION, threshold=0.2)
    model.update_step_params(PipelineStep.TRACKING, max_dist_um=24.0)

    window.findChild(QAction, names.EXPORT_PIPELINE_PARAMS_ACTION).trigger()

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        step.value: model.get_step_params(step)
        for step in (
            PipelineStep.ROI,
            PipelineStep.PREPROCESSING,
            PipelineStep.DETECTION,
            PipelineStep.TRACKING,
        )
    }


@pytest.mark.parametrize("valid", [True, False])
def test_import_pipeline_parameters(window, qapp, tmp_path, monkeypatch, valid):
    from apkit4d.gui.controllers import main_controller

    controller = MainController(window, qapp, window, view=MagicMock())
    source = MagicMock()
    source.info.n_t = 10
    controller.file_controller._source = source
    model = controller.pipeline_model
    inspector = window.right_panel.roi_inspector
    inspector.frames_selector.set_frame_range(FrameRange.full(10), True)

    original = model.capture_params()
    data = original.model_dump(mode="json")
    data["roi"].update(t0=2, t1=5)
    data["preprocessing"]["denoise_xy_scale_um"] = 1.5
    data["detection"]["threshold"] = 0.2
    data["tracking"]["max_dist_um"] = 24.0 if valid else -1.0
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    warning = MagicMock()
    monkeypatch.setattr(main_controller.QMessageBox, "warning", warning)

    window.findChild(QAction, names.IMPORT_PIPELINE_PARAMS_ACTION).trigger()

    if valid:
        warning.assert_not_called()
        assert model.capture_params().model_dump(mode="json") == data
        assert inspector.frames_selector.selected_frames == FrameRange(2, 5)
    else:
        warning.assert_called_once()
        assert model.capture_params() == original
        assert inspector.frames_selector.selected_frames == FrameRange.full(10)


def test_export_video_action_opens_dialog(window, qapp, monkeypatch):
    from apkit4d.gui.controllers import main_controller

    dialog = MagicMock()
    dialog_class = MagicMock(return_value=dialog)
    monkeypatch.setattr(main_controller, "VideoExportDialog", dialog_class)
    controller = MainController(window, qapp, window, view=MagicMock())
    window.set_current_file(Path("sample.czi"))

    window.findChild(QAction, names.EXPORT_VIDEO_ACTION).trigger()

    dialog_class.assert_called_once_with(controller._video_export_controller, window)
    dialog.exec.assert_called_once_with()


def test_volume_layer_action_toggles_volume_visibility(window, qapp):
    view = MagicMock()
    MainController(window, qapp, window, view=view)
    action = window.findChild(QAction, names.SHOW_VOLUME_ACTION)

    assert action is not None
    assert action.isChecked()
    assert not action.isEnabled()
    window.set_current_file(Path("sample.czi"))
    action.setChecked(False)
    action.setChecked(True)

    view.set_volume_visible.assert_any_call(False)
    view.set_volume_visible.assert_any_call(True)


def test_outline_layer_action_toggles_outline_visibility(window, qapp):
    view = MagicMock()
    MainController(window, qapp, window, view=view)
    action = window.findChild(QAction, names.SHOW_OUTLINE_ACTION)

    assert action is not None
    assert action.isChecked()
    assert not action.isEnabled()
    window.set_current_file(Path("sample.czi"))
    action.setChecked(False)
    action.setChecked(True)

    view.set_outline_visible.assert_any_call(False)
    view.set_outline_visible.assert_any_call(True)


def test_scalar_bar_layer_action_toggles_scalar_bar_visibility(window, qapp):
    view = MagicMock()
    MainController(window, qapp, window, view=view)
    action = window.findChild(QAction, names.SHOW_SCALAR_BAR_ACTION)

    assert action is not None
    assert action.isChecked()
    assert not action.isEnabled()
    window.set_current_file(Path("sample.czi"))
    action.setChecked(False)
    action.setChecked(True)

    view.set_scalar_bar_visible.assert_any_call(False)
    view.set_scalar_bar_visible.assert_any_call(True)


def test_axes_layer_action_toggles_axes_visibility(window, qapp):
    view = MagicMock()
    MainController(window, qapp, window, view=view)
    action = window.findChild(QAction, names.SHOW_AXES_ACTION)

    assert action is not None
    assert action.isChecked()
    assert not action.isEnabled()
    window.set_current_file(Path("sample.czi"))
    action.setChecked(False)
    action.setChecked(True)

    view.set_axes_visible.assert_any_call(False)
    view.set_axes_visible.assert_any_call(True)


def test_run_returns_the_exit_code_of_the_application(qapp, czi_file, monkeypatch):
    monkeypatch.setattr(QApplication, "exec", lambda *_: 0)
    assert run(czi_file) == 0


def test_open_file_leaves_the_title_and_the_status_to_whoever_reads_the_file(window, czi_file):
    window.open_file(czi_file)
    assert window.windowTitle() == application.APP_NAME
    assert window.statusBar().currentMessage() == texts.STATUS_NO_FILE


@pytest.mark.parametrize(
    ("name", "opened_as_results"), [("sample.czi", False), ("sample_blobs_params.json", True)]
)
def test_run_opens_a_recording_or_saved_results(qapp, monkeypatch, tmp_path, name, opened_as_results):  # pyright: ignore[reportUnusedParameter]
    fake_window = MagicMock()
    monkeypatch.setattr(gui_app, "MainWindow", lambda: fake_window)
    monkeypatch.setattr(gui_app, "Viewport", MagicMock)
    monkeypatch.setattr(gui_app, "MainController", lambda *_args, **_kwargs: MagicMock())
    monkeypatch.setattr(QApplication, "exec", lambda *_: 0)
    path = tmp_path / name

    assert run(path) == 0
    if opened_as_results:
        fake_window.results_opened.emit.assert_called_once_with(path)
        fake_window.open_file.assert_not_called()
    else:
        fake_window.open_file.assert_called_once_with(path)
        fake_window.results_opened.emit.assert_not_called()


def test_main_controller_apply_precomputed_session_supports_generic_session(qtbot, qapp, window):
    view = MagicMock()
    controller = MainController(window, qapp, window, view=view)

    tracks = pd.DataFrame(
        {
            "frame": [0, 1, 2],
            "x_um": [1.0, 2.0, 3.0],
            "y_um": [1.0, 2.0, 3.0],
            "z_um": [1.0, 1.0, 1.0],
            "track_id": [7, 7, 7],
            "volume_um3": [150.0, 150.0, 150.0],
        }
    )
    session = PrecomputedSession(
        tracking=TrackingResult(tracks=tracks, metadata={"num_tracks_retained": 1}),
        blob_params=DetectionConfig(threshold=0.25),
        tracking_config=TrackingConfig(min_len=2),
    )

    controller.apply_precomputed_session(session, dt_s=0.1)
    assert controller.pipeline_model.get_status(PipelineStep.TRACKING) == StepStatus.COMPLETED
    assert controller.pipeline_model.get_step_params(PipelineStep.DETECTION)["threshold"] == 0.25
    assert controller.pipeline_model.get_step_params(PipelineStep.TRACKING)["min_len"] == 2
    assert view.show_blobs.call_args.args[0].n_points == 1

    controller.playback_controller.set_frame_count(3)
    controller.playback_controller.go_to_frame(2)
    assert view.show_trajectories.call_args.args[0].n_points == 3


def test_show_fps_action_toggles_label_and_timer(window):
    action = window.findChild(QAction, "show_fps_action")
    label = window.findChild(QLabel, "fps_label")

    assert action is not None
    assert action.isCheckable()
    assert not action.isChecked()
    assert label is not None
    assert not label.isVisible()
    assert not window._fps_timer.isActive()

    action.trigger()
    assert action.isChecked()
    assert not label.isHidden()
    assert window._fps_timer.isActive()

    action.trigger()
    assert not action.isChecked()
    assert label.isHidden()
    assert not window._fps_timer.isActive()


def test_fps_label_displays_qt_and_vtk_rates(window, monkeypatch):
    class FakeRenderView(QWidget):
        @property
        def render_fps(self) -> float:
            return 42.5

    view = FakeRenderView()
    window.set_view(view)
    window.show()

    now = 50.0
    monkeypatch.setattr("time.perf_counter", lambda: now)

    action = window.findChild(QAction, "show_fps_action")
    label = window.findChild(QLabel, "fps_label")
    action.setChecked(True)

    # Simulate two Qt paint cycles 100 ms apart -> 10.0 FPS
    window.eventFilter(window, QEvent(QEvent.Type.Paint))
    QApplication.processEvents()
    now += 0.1
    window.eventFilter(window, QEvent(QEvent.Type.Paint))
    QApplication.processEvents()

    window._update_fps_label()
    assert label.text() == texts.FPS_READOUT.format(qt_fps=10.0, render_fps=42.5)
    assert label.minimumWidth() == label.maximumWidth()
    assert label.width() > 0


def test_fps_event_filter_coalesces_multiple_child_paints_per_frame(window, monkeypatch):
    child_a = QWidget(window)
    child_b = QWidget(window)

    now = 200.0
    monkeypatch.setattr("time.perf_counter", lambda: now)

    action = window.findChild(QAction, "show_fps_action")
    action.setChecked(True)

    # Frame 1: multiple widgets paint in the same event-loop turn before singleShot(0) fires
    window.eventFilter(child_a, QEvent(QEvent.Type.Paint))
    window.eventFilter(child_b, QEvent(QEvent.Type.Paint))
    QApplication.processEvents()

    # Frame 2: 50 ms later, multiple widgets paint again -> 20.0 FPS (not 40+ FPS)
    now += 0.05
    window.eventFilter(child_a, QEvent(QEvent.Type.Paint))
    window.eventFilter(child_b, QEvent(QEvent.Type.Paint))
    QApplication.processEvents()

    assert window._qt_fps_ticker.fps() == pytest.approx(20.0)


def test_side_panels_start_without_cropping_their_controls(qapp, qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    MainController(window, qapp, window)
    window.show()
    for panel in (window.left_panel, window.right_panel):
        scroll_area = panel.findChild(QScrollArea)
        visible_width = scroll_area.width() - scroll_area.verticalScrollBar().sizeHint().width()
        assert visible_width >= scroll_area.widget().minimumSizeHint().width()


def test_performance_action_requests_settings(window, qtbot):
    action = window.findChild(QAction, names.PERFORMANCE_ACTION)

    assert action is not None
    assert action.isEnabled()

    with qtbot.waitSignal(window.performance_settings_requested):
        action.trigger()


def test_performance_action_updates_config(window, qapp, monkeypatch):
    from apkit4d.gui.controllers import main_controller

    config = FrameLoadingConfig(
        mode=FrameLoadingMode.MANUAL,
        cache_limit_gb=32.0,
    )

    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Accepted
    dialog.config.return_value = config

    dialog_class = MagicMock(return_value=dialog)
    monkeypatch.setattr(main_controller, "PerformanceSettingsDialog", dialog_class)

    controller = MainController(window, qapp, window, view=MagicMock())

    window.findChild(QAction, names.PERFORMANCE_ACTION).trigger()

    dialog_class.assert_called_once_with(FrameLoadingConfig(), window)
    dialog.exec.assert_called_once_with()
    assert controller._frame_loading_config == config


def test_performance_action_cancel_preserves_config(window, qapp, monkeypatch):
    from apkit4d.gui.controllers import main_controller

    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        main_controller,
        "PerformanceSettingsDialog",
        MagicMock(return_value=dialog),
    )

    controller = MainController(window, qapp, window, view=MagicMock())
    original_config = controller._frame_loading_config

    window.findChild(QAction, names.PERFORMANCE_ACTION).trigger()

    assert controller._frame_loading_config == original_config
    dialog.config.assert_not_called()


def test_pipeline_settings_action_requests_settings(window, qtbot):
    action = window.findChild(QAction, names.PIPELINE_SETTINGS_ACTION)

    assert action is not None
    assert action.isEnabled()

    with qtbot.waitSignal(window.pipeline_settings_requested):
        action.trigger()


def test_pipeline_settings_action_updates_workers(window, qapp, monkeypatch):
    from apkit4d.core.gpu import GpuMultiInstancePolicy
    from apkit4d.core.models import ExecutionBackend
    from apkit4d.gui.controllers import main_controller

    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Accepted
    dialog.workers.return_value = 1
    dialog.engine.return_value = ExecutionBackend.CPU_LEGACY
    dialog.gpu_device_id.return_value = 1
    dialog.gpu_mem_fraction.return_value = 0.6
    dialog.gpu_multi_instance_policy.return_value = GpuMultiInstancePolicy.FALLBACK_CPU

    dialog_class = MagicMock(return_value=dialog)
    monkeypatch.setattr(main_controller, "PipelineSettingsDialog", dialog_class)

    controller = MainController(window, qapp, window, view=MagicMock())
    initial_workers = controller.workers
    initial_engine = controller.engine
    initial_gpu_device_id = controller.gpu_device_id
    initial_gpu_mem_fraction = controller.gpu_mem_fraction
    initial_gpu_policy = controller.gpu_multi_instance_policy

    window.findChild(QAction, names.PIPELINE_SETTINGS_ACTION).trigger()

    dialog_class.assert_called_once_with(
        initial_workers,
        window,
        engine=initial_engine,
        gpu_device_id=initial_gpu_device_id,
        gpu_mem_fraction=initial_gpu_mem_fraction,
        gpu_multi_instance_policy=initial_gpu_policy,
    )
    dialog.exec.assert_called_once_with()
    assert controller.workers == 1
    assert controller.engine == ExecutionBackend.CPU_LEGACY
    assert controller.gpu_device_id == 1
    assert controller.gpu_mem_fraction == 0.6
    assert controller.gpu_multi_instance_policy == GpuMultiInstancePolicy.FALLBACK_CPU


def test_pipeline_settings_action_cancel_preserves_workers(window, qapp, monkeypatch):
    from apkit4d.gui.controllers import main_controller

    dialog = MagicMock()
    dialog.exec.return_value = QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        main_controller,
        "PipelineSettingsDialog",
        MagicMock(return_value=dialog),
    )

    controller = MainController(window, qapp, window, view=MagicMock())
    original_workers = controller.workers

    window.findChild(QAction, names.PIPELINE_SETTINGS_ACTION).trigger()

    assert controller.workers == original_workers
    assert controller.workers == default_worker_count()
    assert 1 <= controller.workers <= physical_core_count()
    dialog.workers.assert_not_called()
