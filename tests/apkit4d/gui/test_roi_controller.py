"""Unit tests for RoiStageController workflow, preview preservation, and model sync, and for RoiInspector."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QFileDialog, QLabel, QMessageBox, QPushButton, QWidget

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.models import RoiConfig
from apkit4d.core.roi import RegionOfInterest, voxel_center_bounds
from apkit4d.gui.constants import names, texts
from apkit4d.gui.controllers.pipeline_controller import PipelineController
from apkit4d.gui.controllers.playback_controller import PlaybackController
from apkit4d.gui.controllers.roi_controller import RoiStageController
from apkit4d.gui.controllers.task_runner import wait_for_background_tasks
from apkit4d.gui.models.pipeline_model import PipelineModel, PipelineStep, StepStatus
from apkit4d.gui.views.panels.right_panel import RightPanel
from apkit4d.gui.views.playback.playback_bar import PlaybackBar
from apkit4d.gui.views.stages import roi_inspector as roi_inspector_module
from apkit4d.gui.views.stages.roi_inspector import RoiInspector
from apkit4d.io.czi import CziInfo, CziSource, save_cropped_czi
from apkit4d.visualization.viewport import RoiMode


class FakeFileController(QObject):
    loaded = Signal(object, object)
    closed = Signal()

    def __init__(self, source=None):
        super().__init__()
        self.source = source


class FakeRoiView(QObject):
    """Minimal RoiSelectionView double for testing RoiStageController."""

    roi_updated = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.started = 0
        self.cancelled = 0
        self.roi_mode: RoiMode = RoiMode.INACTIVE
        self.previews: list[RegionOfInterest] = []
        self.pending_accept_roi: RegionOfInterest | None = None

    def start_roi_selection(self) -> None:
        self.started += 1
        self.roi_mode = RoiMode.WAITING_FIRST_POINT

    def set_roi_preview(self, roi: RegionOfInterest) -> None:
        self.previews.append(roi)
        self.pending_accept_roi = roi
        self.roi_mode = RoiMode.EDITING

    def accept_roi_selection(self) -> RegionOfInterest | None:
        roi = self.pending_accept_roi
        self.pending_accept_roi = None
        self.roi_mode = RoiMode.INACTIVE
        return roi

    def cancel_roi_selection(self) -> None:
        self.cancelled += 1
        self.pending_accept_roi = None
        self.roi_mode = RoiMode.INACTIVE


def _make_harness(qtbot, *, with_source: bool = True):
    right_panel = RightPanel()
    qtbot.addWidget(right_panel)
    inspector = right_panel.roi_inspector
    assert isinstance(inspector, RoiInspector)

    playback_bar = PlaybackBar()
    qtbot.addWidget(playback_bar)

    pipeline_model = PipelineModel()
    pipeline_controller = PipelineController(pipeline_model, right_panel)
    playback_controller = PlaybackController(playback_bar)

    source = SimpleNamespace(info=SimpleNamespace(n_t=5)) if with_source else None
    file_controller = FakeFileController(source)

    volume_controller = MagicMock()
    volume_controller.roi = None
    volume_controller.volume_bounds_changed = FakeRoiView()  # replaced below with Signal host

    class _VolumeSignalHost(QObject):
        volume_bounds_changed = Signal(object)

        def __init__(self) -> None:
            super().__init__()
            self.roi: RegionOfInterest | None = None
            self.set_roi_calls: list[RegionOfInterest | None] = []

        def set_roi(self, roi: RegionOfInterest | None) -> None:
            self.roi = roi
            self.set_roi_calls.append(roi)

    vol_host = _VolumeSignalHost()
    roi_view = FakeRoiView()

    controller = RoiStageController(
        inspector=inspector,
        volume_controller=vol_host,  # type: ignore[arg-type]
        pipeline_model=pipeline_model,
        pipeline_controller=pipeline_controller,
        playback_controller=playback_controller,
        file_controller=file_controller,  # type: ignore[arg-type]
        playback_bar=playback_bar,
        view=roi_view,
    )
    vol_host.volume_bounds_changed.emit((0.0, 100.0, 0.0, 80.0, 0.0, 40.0))

    return SimpleNamespace(
        controller=controller,
        inspector=inspector,
        vol=vol_host,
        roi_view=roi_view,
        model=pipeline_model,
        pipeline=pipeline_controller,
        playback_bar=playback_bar,
        playback=playback_controller,
        file_controller=file_controller,
    )


def _accept_bounds(h, roi: RegionOfInterest) -> None:
    h.inspector.set_roi_bounds(roi.bounds)
    h.roi_view.pending_accept_roi = None
    accept_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_ACCEPT_BUTTON)
    assert accept_btn is not None
    h.inspector.set_editing_mode(True)
    accept_btn.click()


def test_cancel_after_spinbox_edit_preserves_previously_accepted_roi(qtbot) -> None:
    h = _make_harness(qtbot)
    accepted_roi = RegionOfInterest(x_min=10.0, x_max=50.0, y_min=10.0, y_max=40.0, z_min=5.0, z_max=25.0)
    _accept_bounds(h, accepted_roi)

    assert h.vol.roi == accepted_roi
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.COMPLETED

    # Edit spinbox manually to trigger preview without accepting
    x_min_spin = h.inspector.findChild(QDoubleSpinBox, names.ROI_INSPECTOR_X_MIN)
    assert x_min_spin is not None
    x_min_spin.setValue(20.0)

    assert len(h.roi_view.previews) == 1
    assert h.roi_view.previews[0].x_min == 20.0
    assert not h.playback_bar.isEnabled()
    # Critical: previewing must NOT wipe VolumeController.roi before Accept
    assert h.vol.roi == accepted_roi

    # Cancel must restore the previously accepted ROI in the inspector and keep VolumeController.roi
    cancel_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_CANCEL_BUTTON)
    assert cancel_btn is not None
    cancel_btn.click()

    assert h.roi_view.cancelled == 1
    assert h.vol.roi == accepted_roi
    assert h.inspector.get_roi() == accepted_roi
    assert h.playback_bar.isEnabled()


def test_show_roi_crops_the_volume_and_fills_the_inspector_without_running_stage_1(qtbot) -> None:
    # the ROI of saved results: the stage status is restored by whoever opens them
    h = _make_harness(qtbot)
    _accept_bounds(h, RegionOfInterest(x_min=5.0, x_max=60.0, y_min=5.0, y_max=60.0, z_min=0.0, z_max=30.0))
    h.model.reset_all()
    saved = RegionOfInterest(x_min=10.0, x_max=50.0, y_min=10.0, y_max=40.0, z_min=5.0, z_max=25.0)

    h.controller.show_roi(saved)

    assert h.vol.roi == saved
    assert h.inspector.get_roi() == saved
    status = h.inspector.findChild(QLabel, names.ROI_INSPECTOR_STATUS_LABEL)
    assert status is not None and status.text() != texts.INSPECTOR_STATUS_ROI_FULL
    assert not h.controller.has_undo  # nothing to go back to: the ROI comes with the results
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.IDLE


def test_reset_to_full_volume_syncs_pipeline_model(qtbot) -> None:
    h = _make_harness(qtbot)
    accepted_roi = RegionOfInterest(x_min=10.0, x_max=50.0, y_min=10.0, y_max=40.0, z_min=5.0, z_max=25.0)
    _accept_bounds(h, accepted_roi)
    h.pipeline.complete_stage(PipelineStep.PREPROCESSING)

    assert h.model.get_roi_params().region == accepted_roi
    assert h.model.get_status(PipelineStep.PREPROCESSING) == StepStatus.COMPLETED

    selected_range = FrameRange(1, 3)
    h.inspector.frames_selector.selected_frames_confirmed.emit(selected_range)

    assert h.model.get_roi_params().frame_range == selected_range

    reset_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_RESET_BUTTON)
    assert reset_btn is not None
    reset_btn.click()

    assert h.vol.roi is None
    assert not h.controller.has_undo
    assert h.inspector.get_roi() == RegionOfInterest(
        x_min=0.0, x_max=100.0, y_min=0.0, y_max=80.0, z_min=0.0, z_max=40.0
    )
    assert h.model.get_roi_params() == RoiConfig()
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.IDLE
    assert h.model.get_status(PipelineStep.PREPROCESSING) == StepStatus.IDLE
    assert h.model.get_roi_params().frame_range is None


def test_undo_roi_restores_previous_crop_and_full_volume_in_model(qtbot) -> None:
    h = _make_harness(qtbot)
    roi_1 = RegionOfInterest(x_min=10.0, x_max=60.0, y_min=10.0, y_max=50.0, z_min=5.0, z_max=30.0)
    roi_2 = RegionOfInterest(x_min=20.0, x_max=40.0, y_min=15.0, y_max=35.0, z_min=10.0, z_max=20.0)

    _accept_bounds(h, roi_1)
    _accept_bounds(h, roi_2)
    h.pipeline.complete_stage(PipelineStep.PREPROCESSING)
    assert h.controller.has_undo

    undo_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_UNDO_BUTTON)
    assert undo_btn is not None

    # First undo restores roi_1 and invalidates downstream stages
    undo_btn.click()
    assert h.vol.roi == roi_1
    assert h.model.get_roi_params().region == roi_1
    assert h.model.get_status(PipelineStep.PREPROCESSING) == StepStatus.IDLE
    assert h.controller.has_undo

    # Second undo restores full volume and clears PipelineStep.ROI params/status
    undo_btn.click()
    assert h.vol.roi is None
    assert not h.controller.has_undo
    assert h.model.get_roi_params().region is None
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.IDLE


def test_select_roi_and_viewport_update_workflow(qtbot) -> None:
    h = _make_harness(qtbot)
    select_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SELECT_BUTTON)
    assert select_btn is not None

    select_btn.click()
    assert h.roi_view.started == 1
    assert not h.playback_bar.isEnabled()

    drawn_roi = RegionOfInterest(x_min=5.0, x_max=45.0, y_min=5.0, y_max=35.0, z_min=2.0, z_max=18.0)
    h.roi_view.roi_updated.emit(drawn_roi)
    h.roi_view.pending_accept_roi = drawn_roi
    assert h.inspector.get_roi() == drawn_roi

    accept_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_ACCEPT_BUTTON)
    assert accept_btn is not None
    accept_btn.click()

    assert h.vol.roi == drawn_roi
    assert h.model.get_roi_params().region == drawn_roi
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.COMPLETED
    assert h.playback_bar.isEnabled()


def test_roi_actions_ignored_when_no_source_loaded(qtbot) -> None:
    h = _make_harness(qtbot, with_source=False)
    h.controller._on_start_roi_selection()
    h.controller._on_inspector_bounds_edited(
        RegionOfInterest(x_min=1.0, x_max=5.0, y_min=1.0, y_max=5.0, z_min=1.0, z_max=5.0)
    )
    assert h.roi_view.started == 0
    assert h.roi_view.previews == []
    assert isinstance(h.playback_bar, QWidget)


def test_run_up_to_roi_commits_full_volume_and_active_crop(qtbot) -> None:
    """Running Stage 1 without interactive box selection commits full volume or active crop."""
    h = _make_harness(qtbot)
    assert h.vol.roi is None

    h.pipeline.run_up_to(PipelineStep.ROI)

    assert h.model.get_status(PipelineStep.ROI) == StepStatus.COMPLETED
    assert h.model.get_roi_params().region is None
    assert h.vol.roi is None

    crop = RegionOfInterest(x_min=5.0, x_max=45.0, y_min=5.0, y_max=35.0, z_min=2.0, z_max=18.0)
    _accept_bounds(h, crop)
    h.pipeline.reset_pipeline()
    h.pipeline.run_up_to(PipelineStep.ROI)

    assert h.model.get_status(PipelineStep.ROI) == StepStatus.COMPLETED
    assert h.model.get_roi_params().region == crop


# ensure that the roi_interaction_started signal is emitted when the user starts an interaction
# if one of the 2 ways to start do not work, the sub-roi would be active, overlapping it
def test_roi_interaction_started_emitted_on_select_and_spinbox_edit(qtbot) -> None:
    h = _make_harness(qtbot)
    started_events: list[bool] = []
    h.controller.roi_interaction_started.connect(lambda: started_events.append(True))

    select_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SELECT_BUTTON)
    assert select_btn is not None
    select_btn.click()
    assert len(started_events) == 1

    x_min_spin = h.inspector.findChild(QDoubleSpinBox, names.ROI_INSPECTOR_X_MIN)
    assert x_min_spin is not None
    x_min_spin.setValue(15.0)
    assert len(started_events) == 2

    # Ignored when no source is loaded
    h_empty = _make_harness(qtbot, with_source=False)
    empty_events: list[bool] = []
    h_empty.controller.roi_interaction_started.connect(lambda: empty_events.append(True))
    h_empty.controller._on_start_roi_selection()
    h_empty.controller._on_inspector_bounds_edited(
        RegionOfInterest(x_min=1.0, x_max=5.0, y_min=1.0, y_max=5.0, z_min=1.0, z_max=5.0)
    )
    assert empty_events == []


# ensure that cancelling an active ROI editing restores
# the inspector to the last accepted ROI and unlocks the playback bar
def test_cancel_active_roi_editing_restores_inspector_and_unlocks_playback_bar(qtbot) -> None:
    h = _make_harness(qtbot)
    accepted_roi = RegionOfInterest(x_min=10.0, x_max=50.0, y_min=10.0, y_max=40.0, z_min=5.0, z_max=25.0)
    _accept_bounds(h, accepted_roi)

    select_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SELECT_BUTTON)
    assert select_btn is not None
    select_btn.click()
    assert not h.playback_bar.isEnabled()
    assert h.roi_view.roi_mode == RoiMode.WAITING_FIRST_POINT

    h.controller.cancel_active_roi_editing()

    assert h.roi_view.cancelled == 1
    assert h.roi_view.roi_mode == RoiMode.INACTIVE
    assert h.playback_bar.isEnabled()
    assert h.vol.roi == accepted_roi
    assert h.inspector.get_roi() == accepted_roi


# ensure that cancelling an active ROI editing do not call cancel_roi_selection
# when the roi_view is inactive, and does not unlock the playback bar
def test_cancel_active_roi_editing_is_noop_when_inactive(qtbot) -> None:
    h = _make_harness(qtbot)
    h.playback_bar.setEnabled(False)

    h.controller.cancel_active_roi_editing()

    assert h.roi_view.cancelled == 0
    assert not h.playback_bar.isEnabled()


def test_selected_frames_are_propagated_to_model_and_playback(qtbot, monkeypatch):
    h = _make_harness(qtbot)
    selected_range = FrameRange(1, 3)

    set_frame_range = MagicMock()
    monkeypatch.setattr(h.playback, "set_frame_range", set_frame_range)

    with qtbot.waitSignal(h.inspector.selected_frames_confirmed) as confirmed:
        h.inspector.frames_selector.selected_frames_confirmed.emit(selected_range)

    assert confirmed.args == [selected_range]
    assert h.model.get_roi_params().frame_range == selected_range

    set_frame_range.assert_called_once_with(selected_range)


def test_frame_range_update_preserves_existing_roi(qtbot) -> None:
    h = _make_harness(qtbot)

    accepted_roi = RegionOfInterest(
        x_min=10.0,
        x_max=50.0,
        y_min=10.0,
        y_max=40.0,
        z_min=5.0,
        z_max=25.0,
    )
    _accept_bounds(h, accepted_roi)

    selected_range = FrameRange(1, 3)
    h.inspector.frames_selector.selected_frames_confirmed.emit(selected_range)

    params = h.model.get_roi_params()

    assert params.region == accepted_roi
    assert params.frame_range == selected_range


def test_accepting_roi_preserves_selected_frame_range(qtbot) -> None:
    h = _make_harness(qtbot)

    selected_range = FrameRange(1, 3)
    h.inspector.frames_selector.selected_frames_confirmed.emit(selected_range)

    accepted_roi = RegionOfInterest(
        x_min=10.0,
        x_max=50.0,
        y_min=10.0,
        y_max=40.0,
        z_min=5.0,
        z_max=25.0,
    )
    _accept_bounds(h, accepted_roi)

    params = h.model.get_roi_params()

    assert params.region == accepted_roi
    assert params.frame_range == selected_range


def test_narrowing_frame_range_keeps_stages_but_widening_invalidates_them(qtbot) -> None:
    h = _make_harness(qtbot)
    full_range = FrameRange.full(5)
    roi = RegionOfInterest(x_min=10.0, x_max=50.0, y_min=10.0, y_max=40.0, z_min=5.0, z_max=25.0)

    # Start from a known range so the later changes are narrowing/widening, not None -> range
    h.inspector.frames_selector.selected_frames_confirmed.emit(full_range)
    _accept_bounds(h, roi)
    h.pipeline.complete_stage(PipelineStep.PREPROCESSING)

    # Narrowing: the new range is contained in the old one, so existing results stay valid
    h.inspector.frames_selector.selected_frames_confirmed.emit(FrameRange(1, 3))

    assert h.model.get_roi_params().frame_range == FrameRange(1, 3)
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.COMPLETED
    assert h.model.get_status(PipelineStep.PREPROCESSING) == StepStatus.COMPLETED

    # Widening: the new range is not contained in the old one, so Stage 1 and downstream are invalidated
    h.inspector.frames_selector.selected_frames_confirmed.emit(full_range)

    assert h.model.get_roi_params().frame_range == full_range
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.IDLE
    assert h.model.get_status(PipelineStep.PREPROCESSING) == StepStatus.IDLE


def test_clearing_frame_range_invalidates_stages(qtbot) -> None:
    h = _make_harness(qtbot)
    roi = RegionOfInterest(x_min=10.0, x_max=50.0, y_min=10.0, y_max=40.0, z_min=5.0, z_max=25.0)

    h.inspector.frames_selector.selected_frames_confirmed.emit(FrameRange(1, 3))
    _accept_bounds(h, roi)
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.COMPLETED

    h.inspector.frames_selector.selected_frames_confirmed.emit(None)

    assert h.model.get_roi_params().frame_range is None
    assert h.model.get_roi_params().region == roi
    assert h.model.get_status(PipelineStep.ROI) == StepStatus.IDLE


def test_set_enabled_state_updates_frames_selector(qtbot, monkeypatch) -> None:
    h = _make_harness(qtbot)
    h.inspector.has_recording = True

    disable = MagicMock()
    monkeypatch.setattr(h.inspector.frames_selector, "disable", disable)

    h.inspector.set_enabled_state(False)
    h.inspector.set_enabled_state(True)

    assert [call.args for call in disable.call_args_list] == [
        (True,),
        (False,),
    ]


def test_roi_controller_set_roi_inspector_has_recording_to_true_when_a_recording_is_loaded(qtbot):
    h = _make_harness(qtbot)
    h.inspector.has_recording = False

    path = Path("test.czi")
    source = h.file_controller.source

    h.file_controller.loaded.emit(path, source)

    assert h.inspector.has_recording


def test_roi_controller_set_roi_inspector_has_recording_to_false_when_a_recording_is_closed(qtbot):
    h = _make_harness(qtbot)
    h.inspector.has_recording = True

    h.controller._file_controller.closed.emit()

    assert not h.inspector.has_recording


@pytest.fixture
def inspector(qtbot) -> RoiInspector:
    right_panel = RightPanel()
    qtbot.addWidget(right_panel)
    widget = right_panel.roi_inspector
    assert isinstance(widget, RoiInspector)
    widget.set_volume_bounds((0.0, 100.0, 0.0, 80.0, 0.0, 40.0))
    return widget


class FakeFileDialog:
    """Stand-in for QFileDialog: records construction and options, never shows anything."""

    # the code under test reads these enums from the class it imported
    AcceptMode = QFileDialog.AcceptMode
    Option = QFileDialog.Option
    DialogCode = QFileDialog.DialogCode

    exec_result = QFileDialog.DialogCode.Rejected
    selected: list[str] = []

    instances: list[FakeFileDialog] = []

    def __init__(self, parent=None, caption="", directory="", filter="") -> None:
        self.parent = parent
        self.caption = caption
        self.directory = directory
        self.filter = filter
        self.accept_mode = None
        self.options: dict = {}
        self.exec_calls = 0
        FakeFileDialog.instances.append(self)

    def setAcceptMode(self, mode) -> None:  # noqa: N802
        self.accept_mode = mode

    def setOption(self, option, on=True) -> None:  # noqa: N802
        self.options[option] = on

    def exec(self):
        self.exec_calls += 1
        return type(self).exec_result

    def selectedFiles(self) -> list[str]:  # noqa: N802
        return list(type(self).selected)


@pytest.fixture
def fake_dialog(monkeypatch) -> type[FakeFileDialog]:
    FakeFileDialog.instances = []
    FakeFileDialog.exec_result = QFileDialog.DialogCode.Rejected
    FakeFileDialog.selected = []
    monkeypatch.setattr(roi_inspector_module, "QFileDialog", FakeFileDialog)
    return FakeFileDialog


def _accept_dialog(fake: type[FakeFileDialog], *files: str) -> None:
    fake.exec_result = QFileDialog.DialogCode.Accepted
    fake.selected = list(files)


def test_choose_cropped_czi_save_path_returns_resolved_selected_path(
    inspector, fake_dialog, tmp_path
) -> None:
    target = tmp_path / "out_crop.czi"
    _accept_dialog(fake_dialog, str(target))

    result = inspector.choose_cropped_czi_save_path(str(tmp_path / "in_crop.czi"))

    assert isinstance(result, Path)
    assert result == target.resolve()


def test_choose_cropped_czi_save_path_resolves_relative_and_dotted_paths(
    inspector, fake_dialog, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _accept_dialog(fake_dialog, "sub/../out.czi")

    result = inspector.choose_cropped_czi_save_path("")

    assert result == (tmp_path / "out.czi").resolve()
    assert result.is_absolute()


def test_choose_cropped_czi_save_path_returns_none_when_rejected(inspector, fake_dialog) -> None:
    fake_dialog.exec_result = QFileDialog.DialogCode.Rejected
    fake_dialog.selected = ["/tmp/ignored.czi"]  # must be ignored when the dialog is cancelled

    assert inspector.choose_cropped_czi_save_path("/tmp/in_crop.czi") is None


def test_choose_cropped_czi_save_path_returns_none_when_accepted_without_selection(
    inspector, fake_dialog
) -> None:
    _accept_dialog(fake_dialog)  # accepted but selectedFiles() == []

    assert inspector.choose_cropped_czi_save_path("/tmp/in_crop.czi") is None


def test_choose_cropped_czi_save_path_uses_save_mode(inspector, fake_dialog) -> None:
    inspector.choose_cropped_czi_save_path("")

    assert fake_dialog.instances[0].accept_mode == QFileDialog.AcceptMode.AcceptSave


def test_choose_cropped_czi_save_path_suppresses_builtin_overwrite_prompt(inspector, fake_dialog) -> None:
    inspector.choose_cropped_czi_save_path("")

    assert fake_dialog.instances[0].options[QFileDialog.Option.DontConfirmOverwrite] is True


def test_choose_cropped_czi_save_path_opens_the_dialog_exactly_once(inspector, fake_dialog) -> None:
    inspector.choose_cropped_czi_save_path("")

    assert len(fake_dialog.instances) == 1
    assert fake_dialog.instances[0].exec_calls == 1


def test_set_saving_toggles_save_button(inspector) -> None:
    button = inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
    assert button is not None

    inspector.set_saving(True)
    assert not button.isEnabled()

    inspector.set_saving(False)
    assert button.isEnabled()


def test_set_save_cropped_czi_status_updates_label(inspector) -> None:
    inspector.set_save_cropped_czi_status("Saved: out.czi")

    labels = [label.text() for label in inspector.findChildren(QLabel)]
    assert "Saved: out.czi" in labels


def test_set_status_text_updates_status_label(inspector) -> None:
    inspector.set_status_text("status text")

    label = inspector.findChild(QLabel, names.ROI_INSPECTOR_STATUS_LABEL)
    assert label is not None
    assert label.text() == "status text"


class _ArraySource:
    def __init__(self, data: np.ndarray, *, voxel_zyx=(2.0, 0.5, 0.5), dt_s: float = 0.5):
        self._data = data
        self.info = CziInfo(
            path="in_memory.czi",
            n_t=int(data.shape[0]),
            n_z=int(data.shape[1]),
            n_y=int(data.shape[2]),
            n_x=int(data.shape[3]),
            n_c=1,
            dtype=str(data.dtype),
            px_size_x=float(voxel_zyx[2]),
            px_size_y=float(voxel_zyx[1]),
            px_size_z=float(voxel_zyx[0]),
            dt_s=dt_s,
            dt_source="test",
        )

    def read(self, t: int) -> np.ndarray:
        return self._data[t]


def test_save_roi_exports_selected_space_and_time_to_new_czi(qtbot, tmp_path, monkeypatch) -> None:
    data = np.arange(5 * 6 * 8 * 10, dtype=np.uint16).reshape(5, 6, 8, 10)
    src_path = tmp_path / "recording.czi"
    save_cropped_czi(_ArraySource(data), src_path)

    czi_source = CziSource(src_path)
    try:
        h = _make_harness(qtbot)
        h.file_controller.source = czi_source
        h.file_controller.loaded.emit(src_path, czi_source)
        info = czi_source.info
        h.vol.volume_bounds_changed.emit(voxel_center_bounds((info.n_z, info.n_y, info.n_x), info.voxel))

        roi = RegionOfInterest(x_min=1.0, x_max=3.0, y_min=1.0, y_max=2.5, z_min=2.0, z_max=6.0)
        _accept_bounds(h, roi)
        h.inspector.frames_selector.set_selected_frames(2, 4)  # 1-based -> frames 1..3

        chosen_without_ext = tmp_path / "exported_roi"
        expected_out = tmp_path / "exported_roi.czi"
        captured_defaults: list[str] = []

        def fake_choose_path(default_path: str) -> Path:
            captured_defaults.append(default_path)
            return chosen_without_ext

        monkeypatch.setattr(h.inspector, "choose_cropped_czi_save_path", fake_choose_path)

        save_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
        assert save_btn is not None

        with qtbot.waitSignal(h.controller._save_cropped_czi_runner.succeeded, timeout=5000):
            save_btn.click()

        wait_for_background_tasks(timeout_s=5.0)
        qtbot.waitUntil(save_btn.isEnabled, timeout=5000)

        assert captured_defaults == [str(tmp_path / "recording_crop.czi")]
        assert expected_out.is_file()
        assert h.inspector._save_cropped_roi_status.text() == texts.STATUS_CZI_SAVED.format(
            path=expected_out.name
        )

        slices, _ = roi.to_voxel_slices((6, 8, 10), (2.0, 0.5, 0.5))
        exported = CziSource(expected_out)
        try:
            assert exported.info.n_t == 3
            assert exported.info.n_z == slices[0].stop - slices[0].start
            assert exported.info.n_y == slices[1].stop - slices[1].start
            assert exported.info.n_x == slices[2].stop - slices[2].start
            assert exported.info.dt_s == 0.5
            for out_t, src_t in enumerate(range(1, 4)):
                assert np.array_equal(exported.read(out_t), data[src_t][slices])
        finally:
            exported.close()
    finally:
        czi_source.close()


def test_save_cropped_roi_cancel_and_no_source_are_noops(qtbot, monkeypatch) -> None:
    called = False

    def fake_choose_path(*_args) -> None:
        nonlocal called
        called = True
        return None

    monkeypatch.setattr(RoiInspector, "choose_cropped_czi_save_path", fake_choose_path)

    h_empty = _make_harness(qtbot, with_source=False)
    save_btn_empty = h_empty.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
    assert save_btn_empty is not None
    save_btn_empty.click()
    assert not called

    h = _make_harness(qtbot)

    save_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
    assert save_btn is not None
    save_btn.click()

    assert called
    assert h.controller._save_task_id is None


def test_save_roi_refuses_overwriting_open_source_file(qtbot, tmp_path, monkeypatch) -> None:
    data = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5)
    src_path = tmp_path / "open.czi"
    save_cropped_czi(_ArraySource(data), src_path)

    czi_source = CziSource(src_path)
    try:
        h = _make_harness(qtbot)
        h.file_controller.source = czi_source
        h.file_controller.loaded.emit(src_path, czi_source)

        monkeypatch.setattr(h.inspector, "choose_cropped_czi_save_path", lambda _default: src_path)

        warnings: list[tuple[str, str]] = []

        def fake_warning(_parent, title, text, *_args):
            warnings.append((title, text))
            return QMessageBox.StandardButton.Ok

        monkeypatch.setattr(QMessageBox, "warning", fake_warning)

        save_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
        assert save_btn is not None
        save_btn.click()

        assert warnings == [(texts.ROI_SAVE_DIALOG_TITLE, texts.STATUS_CZI_SAVE_SAME_FILE)]
        assert h.controller._save_task_id is None
    finally:
        czi_source.close()


def test_save_roi_prompts_before_overwriting_existing_file(qtbot, tmp_path, monkeypatch) -> None:
    data = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5)
    src_path = tmp_path / "open.czi"
    save_cropped_czi(_ArraySource(data), src_path)
    existing_target = tmp_path / "existing.czi"
    existing_target.write_bytes(b"original-content")

    czi_source = CziSource(src_path)
    try:
        h = _make_harness(qtbot)
        h.file_controller.source = czi_source
        h.file_controller.loaded.emit(src_path, czi_source)

        monkeypatch.setattr(h.inspector, "choose_cropped_czi_save_path", lambda _default: existing_target)

        warnings: list[tuple[str, str]] = []
        reply_choice = QMessageBox.StandardButton.No

        def fake_warning(_parent, title, text, *_args):
            warnings.append((title, text))
            return reply_choice

        monkeypatch.setattr(QMessageBox, "warning", fake_warning)

        save_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
        assert save_btn is not None

        # Declining overwrite keeps existing file intact
        save_btn.click()
        assert warnings == [
            (
                texts.ROI_SAVE_DIALOG_TITLE,
                texts.STATUS_CZI_SAVE_OVERRIDE_FILE.format(file=existing_target.name),
            )
        ]
        assert h.controller._save_task_id is None
        assert existing_target.read_bytes() == b"original-content"

        # Confirming overwrite writes the exported CZI
        reply_choice = QMessageBox.StandardButton.Yes
        with qtbot.waitSignal(h.controller._save_cropped_czi_runner.succeeded, timeout=5000):
            save_btn.click()

        wait_for_background_tasks(timeout_s=5.0)
        qtbot.waitUntil(save_btn.isEnabled, timeout=5000)

        reopened = CziSource(existing_target)
        try:
            assert reopened.info.n_t == 2
            assert np.array_equal(reopened.read(0), data[0])
        finally:
            reopened.close()
    finally:
        czi_source.close()


def test_save_roi_reports_background_failure_and_reenables_button(qtbot, tmp_path, monkeypatch) -> None:
    data = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5)
    broken_source = _ArraySource(data)

    def fail_read(_t: int) -> np.ndarray:
        raise OSError("disk read error")

    broken_source.read = fail_read  # type: ignore

    h = _make_harness(qtbot)
    h.file_controller.source = broken_source  # type: ignore[assignment]
    h.file_controller.loaded.emit(tmp_path / "broken.czi", broken_source)

    target = tmp_path / "failed_out.czi"
    monkeypatch.setattr(h.inspector, "choose_cropped_czi_save_path", lambda _default: target)

    save_btn = h.inspector.findChild(QPushButton, names.ROI_INSPECTOR_SAVE_BUTTON)
    assert save_btn is not None

    with qtbot.waitSignal(h.controller._save_cropped_czi_runner.failed, timeout=5000):
        save_btn.click()

    wait_for_background_tasks(timeout_s=5.0)
    qtbot.waitUntil(save_btn.isEnabled, timeout=5000)

    assert h.inspector._save_cropped_roi_status.text() == texts.STATUS_CZI_SAVE_FAILED.format(
        reason="disk read error"
    )
    assert not h.inspector._save_cropped_roi_status.isHidden()
    assert not target.exists()
