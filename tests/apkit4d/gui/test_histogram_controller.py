from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QObject

from apkit4d.gui.controllers.histogram_controller import HistogramController, _RecomputeThrottle
from apkit4d.gui.controllers.volume_controller import PreparedVolume, VolumeController
from apkit4d.gui.models.pipeline_model import PipelineModel, PipelineStep
from apkit4d.gui.views.histograms.preprocessed_intensity_histogram import PreprocessedIntensityHistogram
from apkit4d.gui.views.histograms.roi_intensity_histogram import RoiIntensityHistogram
from apkit4d.gui.views.main_window import MainWindow
from apkit4d.gui.views.panels.right_panel import RightPanel
from apkit4d.gui.views.stages.preprocessing_inspector import PreprocessingInspector
from apkit4d.pipeline.contracts import CroppedFrame, PreprocessedFrame


class FakeVolumeView:
    def __init__(self) -> None:
        self.grids: list[object] = []

    def show_volume(self, grid: object, reset_camera: bool = True, force_update: bool = False) -> None:
        self.grids.append((grid, reset_camera, force_update))


def test_histogram_controller_initialization(qtbot) -> None:
    histogram = RoiIntensityHistogram()
    preproc_histogram = PreprocessedIntensityHistogram()
    qtbot.addWidget(histogram)
    qtbot.addWidget(preproc_histogram)

    model = PipelineModel()
    model.update_step_params(PipelineStep.PREPROCESSING, lowest_intensity=123.0, highest_intensity=890.0)

    controller = HistogramController(
        histogram,
        volume_controller=None,
        pipeline_model=model,
        preproc_histogram=preproc_histogram,
    )
    assert controller.histogram is histogram
    assert histogram.lowest_intensity == pytest.approx(123.0)
    assert histogram.highest_intensity == pytest.approx(890.0)
    assert preproc_histogram.volume is None


def test_histogram_controller_volume_change(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    view = FakeVolumeView()
    vol_ctrl = VolumeController(window, view)

    histogram = RoiIntensityHistogram()
    preproc_histogram = PreprocessedIntensityHistogram()
    qtbot.addWidget(histogram)
    qtbot.addWidget(preproc_histogram)
    model = PipelineModel()

    _ = HistogramController(
        histogram,
        vol_ctrl,
        model,
        preproc_histogram=preproc_histogram,
    )

    raw_vol = np.arange(1000, dtype=np.uint16).reshape((10, 10, 10))
    preproc_vol = np.linspace(0.0, 1.0, 1000, dtype=np.float32).reshape((10, 10, 10))

    vol_ctrl.roi_volume_changed.emit(raw_vol)
    assert histogram.volume is raw_vol

    prepared = PreparedVolume(
        is_image_normalized=True,
        frame=0,
        voxel=(1.0, 1.0, 1.0),
        roi_volume=raw_vol,
        image=preproc_vol,
        offset=(0, 0, 0),
    )
    vol_ctrl.volume_prepared.emit(prepared)
    assert preproc_histogram.volume is preproc_vol

    # Clearing the ROI volume (e.g. when loading a new file) clears both histograms
    vol_ctrl.roi_volume_changed.emit(None)
    assert histogram.volume is None
    assert preproc_histogram.volume is None


def test_histogram_controller_clears_preprocessed_histogram_on_volume_failed(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    view = FakeVolumeView()
    vol_ctrl = VolumeController(window, view)

    histogram = RoiIntensityHistogram()
    preproc_histogram = PreprocessedIntensityHistogram()
    qtbot.addWidget(histogram)
    qtbot.addWidget(preproc_histogram)
    model = PipelineModel()

    _ = HistogramController(
        histogram,
        vol_ctrl,
        model,
        preproc_histogram=preproc_histogram,
    )

    raw_vol = np.ones((4, 4, 4), dtype=np.uint16)
    preproc_vol = np.full((4, 4, 4), 0.5, dtype=np.float32)
    vol_ctrl.volume_prepared.emit(
        PreparedVolume(
            is_image_normalized=True,
            frame=1,
            voxel=(1.0, 1.0, 1.0),
            roi_volume=raw_vol,
            image=preproc_vol,
            offset=(0, 0, 0),
        )
    )
    assert preproc_histogram.volume is preproc_vol

    vol_ctrl.failed.emit()
    assert preproc_histogram.volume is None


def test_histogram_controller_updates_preprocessed_on_preproc_done(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    view = FakeVolumeView()
    vol_ctrl = VolumeController(window, view)
    vol_ctrl._usable = True
    vol_ctrl._current_roi_volume = np.arange(1, 65, dtype=np.uint16).reshape((4, 4, 4))

    histogram = RoiIntensityHistogram()
    preproc_histogram = PreprocessedIntensityHistogram()
    qtbot.addWidget(histogram)
    qtbot.addWidget(preproc_histogram)
    model = PipelineModel()

    _ = HistogramController(
        histogram,
        vol_ctrl,
        model,
        preproc_histogram=preproc_histogram,
    )

    frame_0_out = np.full((4, 4, 4), 0.25, dtype=np.float32)
    cropped = CroppedFrame(
        frame=0,
        raw_roi_volume=vol_ctrl._current_roi_volume,
        voxel_um=vol_ctrl._voxel,
        origin_xyz_um=(0.0, 0.0, 0.0),
        voxel_offset_zyx=(0, 0, 0),
    )

    vol_ctrl._on_preproc_done(1, PreprocessedFrame(cropped, frame_0_out, vol_ctrl.preproc_params))
    assert preproc_histogram.volume is frame_0_out

    # Subsequent frame during playback updates the preprocessed histogram again
    frame_1_out = np.full((4, 4, 4), 0.75, dtype=np.float32)
    vol_ctrl._current_frame = 1

    cropped = CroppedFrame(
        frame=1,
        raw_roi_volume=vol_ctrl._current_roi_volume,
        voxel_um=vol_ctrl._voxel,
        origin_xyz_um=(0.0, 0.0, 0.0),
        voxel_offset_zyx=(0, 0, 0),
    )

    vol_ctrl._on_preproc_done(2, PreprocessedFrame(cropped, frame_1_out, vol_ctrl.preproc_params))
    assert preproc_histogram.volume is frame_1_out


def test_histogram_controller_param_change(qtbot) -> None:
    histogram = RoiIntensityHistogram()
    qtbot.addWidget(histogram)
    model = PipelineModel()

    _ = HistogramController(histogram, volume_controller=None, pipeline_model=model)

    model.update_step_params(PipelineStep.PREPROCESSING, lowest_intensity=250.0, highest_intensity=750.0)

    assert histogram.lowest_intensity == pytest.approx(250.0)
    assert histogram.highest_intensity == pytest.approx(750.0)


def test_histogram_controller_drag_with_normalization_enabled(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    view = FakeVolumeView()
    vol_ctrl = VolumeController(window, view)
    vol = np.arange(1, 1001, dtype=np.uint16).reshape((10, 10, 10))
    vol_ctrl._usable = True
    vol_ctrl._current_roi_volume = vol

    right_panel = RightPanel()
    qtbot.addWidget(right_panel)
    preproc_section = right_panel.get_section(PipelineStep.PREPROCESSING)
    assert isinstance(preproc_section, PreprocessingInspector)

    model = PipelineModel()
    model.update_step_params(PipelineStep.PREPROCESSING, normalization_enabled=True)
    vol_ctrl._preproc_params = model.get_preproc_params()

    right_panel.step_param_changed.connect(
        lambda step_name, param, val: model.update_step_params(PipelineStep(step_name), **{param: val})
    )
    model.step_params_changed.connect(
        lambda s: (
            vol_ctrl.apply_preproc_params(model.get_preproc_params())
            if s == PipelineStep.PREPROCESSING
            else None
        )
    )

    histogram = RoiIntensityHistogram()
    qtbot.addWidget(histogram)
    _ = HistogramController(histogram, vol_ctrl, model, preproc_section=preproc_section)

    vol_ctrl._start_preprocessing = MagicMock()

    histogram.lowest_line.setValue(45.0)  # drag lowest line
    histogram.lowest_line.sigDragged.emit(histogram.lowest_line)

    assert preproc_section.lowest_instensity.value() == pytest.approx(45.0)
    assert vol_ctrl._start_preprocessing.call_count == 1

    histogram.highest_line.setValue(850.0)  # drag highest line
    histogram.highest_line.sigDragged.emit(histogram.highest_line)

    assert preproc_section.highest_intensity.value() == pytest.approx(850.0)
    assert vol_ctrl._start_preprocessing.call_count == 2


def test_histogram_controller_drag_with_normalization_disabled(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    view = FakeVolumeView()
    vol_ctrl = VolumeController(window, view)
    vol = np.arange(1, 1001, dtype=np.uint16).reshape((10, 10, 10))
    vol_ctrl._usable = True
    vol_ctrl._current_roi_volume = vol

    right_panel = RightPanel()
    qtbot.addWidget(right_panel)
    preproc_section = right_panel.get_section(PipelineStep.PREPROCESSING)
    assert isinstance(preproc_section, PreprocessingInspector)

    model = PipelineModel()
    model.update_step_params(PipelineStep.PREPROCESSING, normalization_enabled=False)
    vol_ctrl.apply_preproc_params(model.get_preproc_params())

    right_panel.step_param_changed.connect(
        lambda step_name, param, val: model.update_step_params(PipelineStep(step_name), **{param: val})
    )
    model.step_params_changed.connect(
        lambda s: (
            vol_ctrl.apply_preproc_params(model.get_preproc_params())
            if s == PipelineStep.PREPROCESSING
            else None
        )
    )

    histogram = RoiIntensityHistogram()
    qtbot.addWidget(histogram)
    _ = HistogramController(histogram, vol_ctrl, model, preproc_section=preproc_section)

    vol_ctrl._start_preprocessing = MagicMock()

    # Drag lowest line with normalization disabled
    histogram.lowest_line.setValue(80.0)
    histogram.lowest_line.sigDragged.emit(histogram.lowest_line)

    # PreprocessingSection value was updated
    assert preproc_section.lowest_instensity.value() == pytest.approx(80.0)
    # But preprocessing was NOT run because normalization_enabled is False
    assert vol_ctrl._start_preprocessing.call_count == 0


def test_histogram_drag_updates_model_without_circular_panel_signal(qtbot, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    view = FakeVolumeView()
    vol_ctrl = VolumeController(window, view)

    right_panel = RightPanel()
    qtbot.addWidget(right_panel)
    preproc_section = right_panel.get_section(PipelineStep.PREPROCESSING)
    assert isinstance(preproc_section, PreprocessingInspector)

    panel_signals: list[tuple[str, str, object]] = []
    right_panel.step_param_changed.connect(lambda s, p, v: panel_signals.append((s, p, v)))

    model = PipelineModel()
    histogram = RoiIntensityHistogram()
    qtbot.addWidget(histogram)
    _ = HistogramController(histogram, vol_ctrl, model, preproc_section=preproc_section)

    bounds_calls: list[tuple[float, float]] = []
    orig_set_bounds = histogram.set_intensity_bounds

    def spy_set_bounds(lo: float, hi: float) -> None:
        bounds_calls.append((lo, hi))
        orig_set_bounds(lo, hi)

    monkeypatch.setattr(histogram, "set_intensity_bounds", spy_set_bounds)

    histogram.lowest_line.setValue(60.0)
    histogram.lowest_line.sigDragged.emit(histogram.lowest_line)

    assert preproc_section.lowest_instensity.value() == pytest.approx(60.0)
    assert model.get_preproc_params().lowest_intensity == pytest.approx(60.0)
    assert panel_signals == []
    assert bounds_calls == []

    # Model-driven update sets bounds once (no duplicate VolumeController echo)
    model.update_step_params(PipelineStep.PREPROCESSING, highest_intensity=900.0)
    vol_ctrl.apply_preproc_params(model.get_preproc_params())
    assert bounds_calls == [(60.0, 900.0)]


def test_recompute_throttle_merges_new_volumes_and_keeps_the_last(qtbot) -> None:
    calls: list[bool] = []

    class Owner(QObject):
        def recompute(self, reset_range: bool) -> None:
            calls.append(reset_range)

    owner = Owner()
    throttle = _RecomputeThrottle(100, owner.recompute, owner)

    throttle.request(True)  # the first new volume runs at once
    assert calls == [True]

    for _ in range(5):  # a burst of new volumes, like the playback
        throttle.request(True)
    assert calls == [True]

    qtbot.waitUntil(lambda: len(calls) == 2, timeout=1000)  # merged into one, after the interval
    assert calls == [True, True]


def test_recompute_throttle_runs_at_once_for_the_same_volume() -> None:
    calls: list[bool] = []

    class Owner(QObject):
        def recompute(self, reset_range: bool) -> None:
            calls.append(reset_range)

    owner = Owner()
    throttle = _RecomputeThrottle(10_000, owner.recompute, owner)

    throttle.request(True)
    throttle.request(False)  # the user moves an intensity line: no waiting
    throttle.request(False)
    assert calls == [True, False, False]
