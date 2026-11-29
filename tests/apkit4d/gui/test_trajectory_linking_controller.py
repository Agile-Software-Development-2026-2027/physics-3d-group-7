"""Tests for asynchronous trajectory linking."""

from unittest.mock import MagicMock

import pandas as pd

from apkit4d.core.models import LinkerType, TrackingConfig
from apkit4d.gui.controllers.pipeline_controller import PipelineController
from apkit4d.gui.controllers.trajectory_linking_controller import (
    TrajectoryLinkingController,
)
from apkit4d.gui.models.pipeline_model import PipelineModel, PipelineStep, StepStatus
from apkit4d.gui.views.panels.right_panel import RightPanel
from apkit4d.io.czi import CziInfo, CziSource
from apkit4d.tracking.linker import TrackingResult


def make_detections() -> pd.DataFrame:
    """Create a synthetic particle moving across six frames."""
    return pd.DataFrame(
        {
            "frame": list(range(6)),
            "z_um": [0.0] * 6,
            "y_um": [0.0] * 6,
            "x_um": [float(i) for i in range(6)],
        }
    )


def test_tracking_success(qtbot) -> None:
    controller = TrajectoryLinkingController()

    with qtbot.waitSignal(controller.result_ready, timeout=10000):
        started = controller.run(make_detections(), TrackingConfig())
        assert started
        assert controller.is_running

    assert not controller.is_running
    assert isinstance(controller.result, TrackingResult)
    assert controller.result.metadata["num_detections"] == 6
    assert not controller.result.tracks.empty


def test_tracking_failure(qtbot) -> None:
    controller = TrajectoryLinkingController()

    # Non-empty input with a missing required column
    invalid_detections = pd.DataFrame({"frame": [0], "x_um": [1.0]})

    with qtbot.waitSignal(controller.failed, timeout=10000) as blocker:
        assert controller.run(invalid_detections, TrackingConfig())

    assert isinstance(blocker.args[0], ValueError)
    assert not controller.is_running
    assert controller.result is None


def test_tracking_cannot_start_twice(qtbot) -> None:
    controller = TrajectoryLinkingController()
    detections = make_detections()

    with qtbot.waitSignal(controller.result_ready, timeout=10000):
        assert controller.run(detections, TrackingConfig())
        assert not controller.run(detections, TrackingConfig())

    assert not controller.is_running


def test_tracking_controller_orchestrates_stage_4_standalone(qtbot) -> None:
    """TrajectoryLinkingController runs Stage 4 directly without MainController."""
    panel = RightPanel()
    qtbot.addWidget(panel)
    model = PipelineModel()
    pipeline = PipelineController(model, panel)
    traj_ctrl = MagicMock()

    controller = TrajectoryLinkingController(
        pipeline_model=model,
        pipeline_controller=pipeline,
        trajectory_controller=traj_ctrl,
    )

    model.set_batch_results(make_detections(), {"info": {"dt_s": 0.5}})
    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        pipeline.complete_stage(step)

    pipeline.run_up_to(PipelineStep.TRACKING)

    qtbot.waitUntil(lambda: model.get_status(PipelineStep.TRACKING) == StepStatus.COMPLETED, timeout=10000)
    assert isinstance(controller.result, TrackingResult)
    traj_ctrl.set_trajectories.assert_called_once()


def test_tracking_controller_fails_gracefully_without_detections(qtbot) -> None:
    """Running Stage 4 without batch_results resets status to IDLE and reports failure."""
    panel = RightPanel()
    qtbot.addWidget(panel)
    model = PipelineModel()
    pipeline = PipelineController(model, panel)

    controller = TrajectoryLinkingController(
        pipeline_model=model,
        pipeline_controller=pipeline,
    )

    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        pipeline.complete_stage(step)

    pipeline.run_up_to(PipelineStep.TRACKING)

    assert controller.result is None
    assert model.get_status(PipelineStep.TRACKING) == StepStatus.IDLE
    assert panel.bottom_stats.summary_label.text() == "Trajectory linking failed"
    assert "No detections available" in panel.bottom_stats.details_label.text()


def test_right_panel_linker_tab_updates_pipeline_model_and_resets_per_linker(qtbot) -> None:
    """Switching linker tabs updates PipelineModel, marks completed stage dirty, and resets per-tab."""
    panel = RightPanel()
    qtbot.addWidget(panel)
    model = PipelineModel()
    pipeline = PipelineController(model, panel)

    inspector = panel._tracking_inspector
    assert inspector is not None

    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION, PipelineStep.TRACKING):
        pipeline.complete_stage(step)
    assert not model.is_step_dirty(PipelineStep.TRACKING)

    # Switching tab from LAP to Conal updates PipelineModel and marks Tracking dirty
    inspector._tab_bar.tab_button(LinkerType.CONAL.value).click()
    params = model.get_step_params(PipelineStep.TRACKING)
    assert params["linker_type"] == LinkerType.CONAL.value
    assert model.is_step_dirty(PipelineStep.TRACKING)

    # Adjusting a Conal parameter updates PipelineModel
    inspector._max_angle.setValue(45.0)
    assert model.get_step_params(PipelineStep.TRACKING)["max_angle_deg"] == 45.0

    # Resetting restores Conal defaults (min_len=2, max_angle_deg=60.0) without switching back to LAP
    inspector._reset_button.click()
    reset_params = model.get_step_params(PipelineStep.TRACKING)
    assert reset_params["linker_type"] == LinkerType.CONAL
    assert reset_params["min_len"] == 2
    assert reset_params["max_angle_deg"] == 60.0
    assert inspector.active_linker_tab == LinkerType.CONAL.value


def test_tracking_tolerates_source_without_info(qtbot) -> None:
    """Stage 4 handles a FileController source without `.info` without raising in Qt slots."""
    panel = RightPanel()
    qtbot.addWidget(panel)
    model = PipelineModel()
    pipeline = PipelineController(model, panel)
    traj_ctrl = MagicMock()
    file_ctrl = MagicMock()
    file_ctrl.source = MagicMock(spec=CziSource)

    controller = TrajectoryLinkingController(
        pipeline_model=model,
        pipeline_controller=pipeline,
        file_controller=file_ctrl,
        trajectory_controller=traj_ctrl,
    )

    model.set_batch_results(make_detections(), {"info": {"dt_s": 0.5}})
    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        pipeline.complete_stage(step)

    pipeline.run_up_to(PipelineStep.TRACKING)

    qtbot.waitUntil(lambda: model.get_status(PipelineStep.TRACKING) == StepStatus.COMPLETED, timeout=10000)
    assert isinstance(controller.result, TrackingResult)
    traj_ctrl.set_trajectories.assert_called_once()
    assert traj_ctrl.set_trajectories.call_args.kwargs["dt_s"] == 0.5


def test_tracking_falls_back_to_source_info_for_auto_radius(qtbot) -> None:
    """Auto search radius falls back to `file_controller.source.info` when metadata lacks XY dims."""
    panel = RightPanel()
    qtbot.addWidget(panel)
    model = PipelineModel()
    pipeline = PipelineController(model, panel)
    file_ctrl = MagicMock()
    source = MagicMock(spec=CziSource)
    source.info = CziInfo("sample.czi", 6, 4, 20, 40, 1, "uint16", 0.5, 0.5, 1.0, 0.25, "test")
    file_ctrl.source = source

    controller = TrajectoryLinkingController(
        pipeline_model=model,
        pipeline_controller=pipeline,
        file_controller=file_ctrl,
    )

    model.set_batch_results(make_detections(), {"info": {"dt_s": 0.25}})
    model.update_step_params(
        PipelineStep.TRACKING,
        linker_type=LinkerType.BROWNIAN,
        use_auto_radius=True,
        side_fraction=0.10,
        min_len=2,
    )
    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        pipeline.complete_stage(step)

    pipeline.run_up_to(PipelineStep.TRACKING)

    qtbot.waitUntil(lambda: model.get_status(PipelineStep.TRACKING) == StepStatus.COMPLETED, timeout=10000)
    assert isinstance(controller.result, TrackingResult)
    # 40 px * 0.5 um/px = 20.0 um side -> 10% = 2.0 um
    assert controller.result.metadata["max_dist_um"] == 2.0


def test_tracking_auto_radius_reports_failure_when_source_lacks_info(qtbot) -> None:
    """Auto search radius fails cleanly via Stage 4 failure handling when no XY dimensions exist."""
    panel = RightPanel()
    qtbot.addWidget(panel)
    model = PipelineModel()
    pipeline = PipelineController(model, panel)
    file_ctrl = MagicMock()
    file_ctrl.source = MagicMock(spec=CziSource)

    controller = TrajectoryLinkingController(
        pipeline_model=model,
        pipeline_controller=pipeline,
        file_controller=file_ctrl,
    )

    model.set_batch_results(make_detections(), {"info": {"dt_s": 0.5}})
    model.update_step_params(
        PipelineStep.TRACKING,
        linker_type=LinkerType.BROWNIAN,
        use_auto_radius=True,
    )
    for step in (PipelineStep.ROI, PipelineStep.PREPROCESSING, PipelineStep.DETECTION):
        pipeline.complete_stage(step)

    pipeline.run_up_to(PipelineStep.TRACKING)

    qtbot.waitUntil(
        lambda: panel.bottom_stats.summary_label.text() == "Trajectory linking failed",
        timeout=10000,
    )
    assert controller.result is None
    assert model.get_status(PipelineStep.TRACKING) == StepStatus.IDLE
    assert "XY volume dimensions" in panel.bottom_stats.details_label.text()
