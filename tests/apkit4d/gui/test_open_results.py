"""Saved results open on their recording and fill the pipeline as if the analysis had just run."""

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog

from apkit4d.batching.export import save_batch_results
from apkit4d.core.models import TrackingConfig
from apkit4d.core.roi import RegionOfInterest
from apkit4d.gui.constants import names
from apkit4d.gui.controllers.file_controller import FileController
from apkit4d.gui.controllers.main_controller import MainController
from apkit4d.gui.controllers.task_runner import wait_for_background_tasks
from apkit4d.gui.models.pipeline_model import PipelineStep, StepStatus
from apkit4d.gui.views.main_window import MainWindow
from apkit4d.io.czi import CziInfo
from apkit4d.io.session import PrecomputedSource
from apkit4d.io.table import read_table

ROI = RegionOfInterest(x_min=1.0, x_max=6.0, y_min=1.0, y_max=6.0, z_min=0.0, z_max=2.0)


class FakeRecording:
    """Takes the place of the CziSource of the recording, without a real file to read."""

    def __init__(self, path, channel=0):
        self.path = path
        self.channel = channel
        self.info = CziInfo(str(path), 3, 2, 8, 8, 1, "uint16", 1.0, 1.0, 2.0, 0.5, "test")
        self.closed = False

    def read(self, t):
        return np.full((2, 8, 8), t, dtype=np.uint16)

    def close(self):
        self.closed = True


@pytest.fixture
def window(qtbot):
    win = MainWindow()
    qtbot.addWidget(win)
    return win


@pytest.fixture
def saved(tmp_path):
    """Results of tmp_path/sample.czi with 4 blobs on 3 frames and one track."""
    recording = tmp_path / "sample.czi"
    recording.write_bytes(b"")
    detections = pd.DataFrame(
        {
            "frame": [0, 1, 1, 2],
            "x_um": [2.0, 3.0, 6.0, 4.0],
            "y_um": [2.0, 3.0, 6.0, 4.0],
            "z_um": [1.0, 1.0, 2.0, 1.0],
            "response": [0.5, 0.6, 0.7, 0.8],
        }
    )
    tracks = detections.iloc[[0, 1, 3]].assign(track_id=0)
    metadata = {
        "czi": str(recording),
        "channel": 0,
        "t0": 0,
        "t1": 2,
        "info": {"dt_s": 0.5},
        "preproc": {},
        "blob": {"threshold": 0.25},
        "roi": ROI.to_dict(),
    }
    result = save_batch_results(
        detections,
        metadata,
        tmp_path,
        "parquet",
        0,
        2,
        lambda *_: None,
        tracks=tracks,
        tracking_config=TrackingConfig(min_len=2),
    )
    return recording, result.params_path


def status(window):
    return window.statusBar().currentMessage()


def test_open_action_emits_the_chosen_json(window, qtbot, saved, monkeypatch):
    _, params = saved
    params = params.rename(params.with_name("experiment.json"))

    def choose_json(_parent, _title, _directory, file_filter):
        assert file_filter == "Recordings and results (*.czi *.json)"
        return [str(params)], ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", choose_json)
    with qtbot.waitSignal(window.results_opened) as blocker:
        window.findChild(QAction, names.OPEN_ACTION).trigger()
    assert blocker.args == [params]


def test_cancelling_the_dialog_opens_nothing(window, qtbot, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([], ""))
    with qtbot.assertNotEmitted(window.results_opened):
        window.findChild(QAction, names.OPEN_ACTION).trigger()


def test_saved_results_open_on_their_recording(window, qtbot, saved):
    recording, params = saved
    params = params.rename(params.with_name("experiment.json"))
    files = FileController(window, FakeRecording)

    with qtbot.waitSignal(files.loaded) as blocker:
        files.open_results(params)

    path, source = blocker.args
    assert path == recording.resolve()
    assert isinstance(source, PrecomputedSource)
    assert source.path == recording.resolve()  # what detection needs to run again
    assert source.session.blobs["frame"].tolist() == [0, 1, 1, 2]
    assert source.session.tracking.tracks["track_id"].tolist() == [0, 0, 0]
    assert "sample.czi" in window.windowTitle()


def test_a_moved_recording_is_asked_to_the_user(window, qtbot, saved, tmp_path, monkeypatch):
    recording, params = saved
    moved = tmp_path / "elsewhere" / "renamed.czi"
    moved.parent.mkdir()
    recording.rename(moved)
    asked = []
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda _parent, title, *args: asked.append(title) or (str(moved), "")
    )
    files = FileController(window, FakeRecording)

    with qtbot.waitSignal(files.loaded) as blocker:
        files.open_results(params)

    assert "sample.czi" in asked[0]
    assert blocker.args[0] == moved


def test_a_recording_that_cannot_be_found_is_reported(window, saved, monkeypatch):
    recording, params = saved
    recording.unlink()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    files = FileController(window, FakeRecording)

    files.open_results(params)

    assert "recording sample.czi not found" in status(window)
    assert files.source is None


def test_results_of_another_channel_are_refused(window, qtbot, saved):
    _, params = saved
    opened = []

    def open_channel_1(path):
        opened.append(FakeRecording(path, channel=1))
        return opened[-1]

    files = FileController(window, open_channel_1)
    files.open_results(params)

    qtbot.waitUntil(lambda: "channel 0" in status(window), timeout=5000)
    assert opened[0].closed
    assert files.source is None


def test_a_missing_table_opens_no_recording(window, qtbot, saved, tmp_path):
    _, params = saved
    (tmp_path / "sample_blobs.parquet").unlink()
    opened = []
    files = FileController(window, lambda path: opened.append(path) or FakeRecording(path))

    files.open_results(params)

    qtbot.waitUntil(lambda: "sample_blobs.parquet not found" in status(window), timeout=5000)
    assert opened == []


def test_a_file_that_is_not_saved_results_is_reported(window, tmp_path):
    params = tmp_path / "notes_blobs_params.json"
    params.write_text("not json")
    files = FileController(window, FakeRecording)

    files.open_results(params)

    assert "notes_blobs_params.json is not a valid json file" in status(window)


def open_in_the_app(qtbot, qapp, window, params, view):
    """Open the saved results like File > Open does, and wait until they are in the pipeline."""
    controller = MainController(window, qapp, window, open_source=FakeRecording, view=view)
    window.results_opened.emit(params)
    qtbot.waitUntil(
        lambda: controller.pipeline_model.get_status(PipelineStep.TRACKING) == StepStatus.COMPLETED,
        timeout=5000,
    )
    wait_for_background_tasks()
    return controller


def test_saved_results_fill_the_pipeline_and_the_view(qtbot, qapp, window, saved):
    recording, params = saved
    view = MagicMock()
    controller = open_in_the_app(qtbot, qapp, window, params, view)

    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        assert controller.pipeline_model.get_status(step) == StepStatus.COMPLETED
    roi_params = controller.pipeline_model.get_roi_params()
    assert roi_params.region == ROI
    assert roi_params.frame_range is None
    assert controller.volume_controller is not None and controller.volume_controller.roi == ROI
    assert controller.pipeline_model.get_step_params(PipelineStep.DETECTION)["threshold"] == 0.25
    assert controller.pipeline_model.get_step_params(PipelineStep.TRACKING)["min_len"] == 2
    assert controller.tracking_result is not None
    assert len(controller.tracking_result.tracks) == 3
    assert view.show_blobs.call_args.args[0].n_points == 1  # the only blob of frame 0

    # the blobs are back in the pipeline, so they can be linked again with other parameters
    batch_results = controller.pipeline_model.batch_results
    assert batch_results is not None
    assert len(batch_results[0]) == 4
    assert batch_results[1]["czi"] == str(recording.resolve())

    controller.playback_controller.go_to_frame(1)
    qtbot.waitUntil(lambda: view.show_blobs.call_args.args[0].n_points == 2, timeout=5000)


@pytest.mark.parametrize("output_name", ["", "experiment 01"])
def test_opened_results_can_be_exported_again_with_their_tracks_and_roi(
    qtbot, qapp, window, saved, tmp_path, output_name
):
    _, params = saved
    controller = open_in_the_app(qtbot, qapp, window, params, MagicMock())
    inspector = window.right_panel.batch_inspector
    folder = tmp_path / "again"
    inspector.output_dir.setText(str(folder))
    inspector.output_name.setText(output_name)
    params_name = f"{output_name}.json" if output_name else "sample_blobs_params.json"

    controller.pipeline_controller.run_pipeline()
    qtbot.waitUntil(lambda: (folder / params_name).is_file(), timeout=10000)
    wait_for_background_tasks()

    again = json.loads((folder / params_name).read_text())
    assert again["table"] == f"{output_name or 'sample'}_blobs.parquet"
    assert again["tracks_table"] == f"{output_name or 'sample'}_tracks.parquet"
    assert again["roi"] == ROI.to_dict()
    assert again["tracking"]["min_len"] == 2
    assert read_table(tmp_path / "again" / again["table"])["frame"].tolist() == [0, 1, 1, 2]
    assert read_table(tmp_path / "again" / again["tracks_table"])["track_id"].tolist() == [0, 0, 0]


def test_mixed_queue_restores_settings_and_analysis_per_recording(
    window, qtbot, saved, tmp_path, qapp, monkeypatch
):
    recording, params = saved
    raw = tmp_path / "raw.czi"
    raw.touch()
    controller = MainController(window, qapp, window, open_source=FakeRecording)
    files = controller.file_controller
    model = controller.pipeline_model
    panel = window.multi_file_panel
    volume = window.findChild(QAction, names.SHOW_VOLUME_ACTION)

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(params), str(raw)], ""))
    with qtbot.waitSignal(files.loaded):
        window.open_action.trigger()
    assert files.source.path == recording
    assert panel.recordings.count() == 2
    assert panel.settings_mode.currentIndex() == 1
    assert "Personalized settings" in panel.recordings.item(0).text()
    assert controller.tracking_result is not None
    window.set_volume_visible(False)

    with qtbot.waitSignal(files.loaded):
        panel.recordings.itemDoubleClicked.emit(panel.recordings.item(1))
    assert files.source.path == raw
    assert panel.settings_mode.currentIndex() == 0
    assert model.batch_results is None
    assert controller.tracking_result is None
    assert volume.isChecked()

    model.update_step_params(PipelineStep.DETECTION, threshold=0.4)
    model.update_step_params(PipelineStep.PREPROCESSING, gamma_correction_to_apply=1.2)
    detections = read_table(params.with_name("sample_blobs.parquet")).iloc[:1]
    model.set_batch_results(detections, {"czi": str(raw)})
    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        model.set_step_status(step, StepStatus.COMPLETED)
    model.update_step_params(PipelineStep.DETECTION, threshold=0.5)

    with qtbot.waitSignal(files.loaded):
        panel.recordings.itemDoubleClicked.emit(panel.recordings.item(0))
    assert model.get_step_params(PipelineStep.DETECTION)["threshold"] == 0.25
    assert model.get_roi_params().region == ROI
    assert controller.tracking_result is not None

    panel.settings_mode.setCurrentIndex(0)
    panel.settings_mode.activated.emit(0)
    assert "Common settings" in panel.recordings.item(0).text()
    assert model.get_step_params(PipelineStep.DETECTION)["threshold"] == 0.5
    assert model.get_roi_params().region == ROI
    preprocessing = window.right_panel.get_section(PipelineStep.PREPROCESSING)
    assert preprocessing.get_params().gamma_correction_to_apply == 1.2
    assert model.get_step_params(PipelineStep.PREPROCESSING)["gamma_correction_to_apply"] == 1.2

    with qtbot.waitSignal(files.loaded):
        panel.recordings.itemDoubleClicked.emit(panel.recordings.item(1))
    assert model.get_roi_params().region is None
    assert model.get_status(PipelineStep.DETECTION) == StepStatus.COMPLETED
    assert model.is_step_dirty(PipelineStep.DETECTION)
    assert model.batch_results[0].equals(detections)
    assert controller.tracking_result is None
