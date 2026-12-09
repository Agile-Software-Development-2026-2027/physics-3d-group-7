from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QObject, QRect, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QSpinBox

from apkit4d.core.frame_range import FrameRange
from apkit4d.gui.constants import appearance, names
from apkit4d.gui.controllers.playback_controller import PlaybackController
from apkit4d.gui.controllers.video_export_controller import VideoExportController
from apkit4d.gui.models.pipeline_model import PipelineModel, PipelineStep
from apkit4d.gui.views.playback.playback_bar import PlaybackBar
from apkit4d.gui.views.widgets.dialogs.video_export_dialog import VideoExportDialog
from apkit4d.gui.views.widgets.frames_selector import FramesSelector
from apkit4d.gui.views.widgets.scroll_area import ModernScrollArea
from apkit4d.io.czi import CziInfo, CziSource


class MockView:
    def __init__(self, shape: tuple[int, int, int] = (64, 64, 3)) -> None:
        self.shape = shape
        self.screenshot_call_count = 0
        self.screenshot_window_sizes: list[tuple[int, int] | None] = []
        self.current_frame: int | None = None
        self.screenshot_frames: list[int | None] = []

    def screenshot(self, window_size: tuple[int, int] | None = None) -> np.ndarray:
        self.screenshot_call_count += 1
        self.screenshot_window_sizes.append(window_size)
        self.screenshot_frames.append(self.current_frame)
        return np.full(self.shape, fill_value=self.screenshot_call_count * 10, dtype=np.uint8)


class MockPreparedVolume:
    def __init__(self, frame: int) -> None:
        self.frame = frame


class MockVolumeController(QObject):
    volume_prepared = Signal(object)
    failed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._busy = False
        self._current_frame = 0
        self.requested_frames: list[int] = []

    def show_frame(self, frame: int) -> None:
        self.requested_frames.append(frame)
        self.volume_prepared.emit(MockPreparedVolume(frame))


@pytest.fixture
def mock_playback(qtbot):
    bar = PlaybackBar()
    qtbot.addWidget(bar)
    controller = PlaybackController(bar)
    controller.set_frame_count(10)
    return controller


@pytest.fixture
def mock_source(tmp_path: Path):
    source = MagicMock(spec=CziSource)
    source.info = CziInfo(
        path=str(tmp_path / "test.czi"),
        n_t=8,
        n_z=10,
        n_y=20,
        n_x=20,
        n_c=1,
        dtype="uint16",
        px_size_x=1.0,
        px_size_y=1.0,
        px_size_z=1.0,
        dt_s=0.5,
        dt_source="test",
    )
    return source


@pytest.fixture
def pipeline_controller() -> MagicMock:
    controller = MagicMock()
    controller.model = PipelineModel()
    return controller


class TestVideoExportControllerConfig:
    def test_initialization_defaults(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        assert controller.total_frames == 10
        assert controller.first_frame == 0
        assert controller.last_frame == 9
        assert controller.crf == 23
        assert controller.fps == int(mock_playback.speed)
        assert controller.preset == "medium"
        assert controller.output_path is None
        assert not controller.is_exporting
        assert controller.is_available

    def test_set_properties_and_emits_config_changed(
        self, pipeline_controller, mock_playback, qtbot, tmp_path: Path
    ) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)

        with qtbot.waitSignal(controller.config_changed):
            controller.set_first_frame(2)
        assert controller.first_frame == 2

        with qtbot.waitSignal(controller.config_changed):
            controller.set_last_frame(7)
        assert controller.last_frame == 7

        with qtbot.waitSignal(controller.config_changed):
            controller.set_crf(28)
        assert controller.crf == 28

        # CRF clamping
        controller.set_crf(999)
        assert controller.crf == 51
        controller.set_crf(-10)
        assert controller.crf == 0

        with qtbot.waitSignal(controller.config_changed):
            controller.set_fps(30)
        assert controller.fps == 30

        with qtbot.waitSignal(controller.config_changed):
            controller.set_resolution(1280, 720)
        assert controller.resolution == (1280, 720)

        with qtbot.waitSignal(controller.config_changed):
            controller.set_preset("fast")
        assert controller.preset == "fast"

        out_path = tmp_path / "output.mp4"
        with qtbot.waitSignal(controller.config_changed):
            controller.set_output_path(out_path)
        assert controller.output_path == out_path

    def test_set_frame_range(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        with qtbot.waitSignal(controller.config_changed):
            controller.set_selected_frames(FrameRange(1, 5))
        assert controller.first_frame == 1
        assert controller.last_frame == 5
        assert controller.export_frame_count == 5

    def test_set_and_clear_source(
        self, pipeline_controller, mock_playback, mock_source, tmp_path: Path
    ) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        czi_path = tmp_path / "sample.czi"

        controller.set_source(czi_path, mock_source)
        assert controller.total_frames == 8
        assert controller.selected_frames == FrameRange(0, 7)
        assert controller.first_frame == 0
        assert controller.last_frame == 7
        assert controller.output_path == tmp_path / "sample_export.mp4"
        assert controller.is_available

        controller.clear_source()
        assert controller.total_frames == 0
        assert controller.first_frame == 0
        assert controller.last_frame == 0
        assert controller.selected_frames is None
        assert controller.output_path is None
        assert not controller.is_available


class TestVideoExportExecution:
    def test_preview_waits_for_same_frame_to_be_rendered(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        view = MockView()
        volume = MockVolumeController()
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=view,
            volume_controller=volume,  # type: ignore
        )
        previewed_frames: list[int] = []
        controller.preview_ready.connect(lambda frame, _: previewed_frames.append(frame))

        with qtbot.waitSignal(controller.preview_ready):
            controller.request_preview_frame(mock_playback.frame)

        assert volume.requested_frames == [mock_playback.frame]
        assert previewed_frames == [mock_playback.frame]
        assert view.screenshot_call_count == 1

    def test_restoring_same_frame_refreshes_the_view_without_previewing_again(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        volume = MockVolumeController()
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=MockView(),
            volume_controller=volume,  # type: ignore
        )
        previewed_frames: list[int] = []
        controller.preview_ready.connect(lambda frame, _: previewed_frames.append(frame))

        with qtbot.waitSignal(controller.preview_ready):
            controller.request_preview_frame(mock_playback.frame)
        controller.restore_playback()
        qtbot.wait(10)

        assert volume.requested_frames == [mock_playback.frame, mock_playback.frame]
        assert previewed_frames == [mock_playback.frame]

    def test_cached_frame_capture_waits_for_later_frame_change_handlers(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        view = MockView()
        volume = MockVolumeController()
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=view,
            volume_controller=volume,  # type: ignore
        )
        mock_playback.frame_changed.connect(volume.show_frame)
        mock_playback.frame_changed.connect(lambda frame: setattr(view, "current_frame", frame))

        controller.request_preview_frame(1)

        qtbot.waitUntil(lambda: view.screenshot_call_count == 1)

        assert view.screenshot_frames == [1]

    def test_dialog_opens_output_folder_after_success(
        self, pipeline_controller, mock_playback, qtbot, tmp_path: Path, monkeypatch
    ) -> None:
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)
        button = dialog.findChild(QPushButton, names.VIDEO_EXPORT_OPEN_FOLDER_BUTTON)
        assert button is not None
        assert button.isHidden()

        output_path = tmp_path / "export.mp4"
        opened_urls = []
        monkeypatch.setattr(
            "apkit4d.gui.views.widgets.dialogs.video_export_dialog.QDesktopServices.openUrl",
            lambda url: opened_urls.append(url) or True,
        )
        controller.export_succeeded.emit(output_path)

        assert not button.isHidden()
        button.click()
        assert len(opened_urls) == 1
        assert Path(opened_urls[0].toLocalFile()) == tmp_path

    def test_dialog_uses_one_based_frame_numbers(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=MockView(),
        )
        controller.set_selected_frames(FrameRange(2, 7))
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)

        frames_selector = dialog.findChild(FramesSelector, names.VIDEO_EXPORT_FRAME_SELECTOR)
        assert frames_selector is not None
        assert frames_selector.selected_frames is not None
        assert frames_selector.selected_frames.start_display == 3
        assert frames_selector.selected_frames.end_display == 8

        frames_selector.set_selected_frames(4, 9)

        assert (controller.first_frame, controller.last_frame) == (3, 8)
        assert mock_playback.frame == 3

    def test_dialog_resolution_controls_update_export_settings(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        view = MockView()
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback, view=view)
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)

        width = dialog.findChild(QSpinBox, names.VIDEO_EXPORT_WIDTH)
        height = dialog.findChild(QSpinBox, names.VIDEO_EXPORT_HEIGHT)
        assert width is not None
        assert height is not None
        assert (width.value(), height.value()) == (1920, 1080)

        width.setValue(1280)
        height.setValue(720)

        assert controller.resolution == (1280, 720)
        assert view.screenshot_window_sizes[-1] == (1280, 720)

    def test_dialog_settings_scroll_above_the_buttons(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)

        area = dialog.findChild(ModernScrollArea)
        assert area is not None
        assert area.isAncestorOf(dialog.findChild(FramesSelector, names.VIDEO_EXPORT_FRAME_SELECTOR))
        assert not area.isAncestorOf(dialog.findChild(QPushButton, names.VIDEO_EXPORT_EXPORT_BUTTON))
        assert dialog.minimumSizeHint().height() < area.widget().sizeHint().height()

    def test_dialog_keeps_its_size_when_the_preview_arrives(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)
        preview = dialog.findChild(QLabel, names.VIDEO_EXPORT_PREVIEW)
        settings = dialog.findChild(ModernScrollArea).widget()
        size_before = settings.sizeHint()

        controller.preview_ready.emit(0, np.zeros((1080, 1920, 3), dtype=np.uint8))

        assert not preview.pixmap().isNull()
        assert settings.sizeHint() == size_before

    @pytest.mark.parametrize("screen_height", [400, 3000], ids=["small screen", "large screen"])
    def test_dialog_opens_as_tall_as_the_screen_allows(
        self, pipeline_controller, mock_playback, qtbot, monkeypatch, screen_height: int
    ) -> None:
        screen = MagicMock()
        screen.availableGeometry.return_value = QRect(0, 0, 3000, screen_height)
        monkeypatch.setattr(VideoExportDialog, "screen", lambda _self: screen)
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)
        dialog.show()

        area = dialog.findChild(ModernScrollArea)
        small_screen = screen_height == 400
        assert dialog.height() <= screen_height * appearance.DIALOG_SCREEN_SHARE
        qtbot.waitUntil(lambda: area.verticalScrollBar().isVisible() == small_screen, timeout=1000)
        assert (area.viewport().height() < area.widget().sizeHint().height()) == small_screen

    def test_dialog_is_as_wide_as_its_settings(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        controller.set_output_path("/a/long/folder/" + "name_" * 30 + "export.mp4")
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)
        dialog.show()

        area = dialog.findChild(ModernScrollArea)
        qtbot.waitUntil(
            lambda: area.viewport().width() >= area.widget().minimumSizeHint().width(), timeout=1000
        )

        controller.set_output_path("/an/even/longer/folder/" + "name_" * 40 + "export.mp4")
        qtbot.waitUntil(
            lambda: area.viewport().width() >= area.widget().minimumSizeHint().width(), timeout=1000
        )

    def test_dialog_preview_outline_follows_the_ratio_of_the_video(
        self, pipeline_controller, mock_playback, qtbot
    ) -> None:
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)
        dialog.show()
        preview = dialog.findChild(QLabel, names.VIDEO_EXPORT_PREVIEW)

        controller.preview_ready.emit(0, np.zeros((2000, 2000, 3), dtype=np.uint8))

        frame = 2 * preview.frameWidth()
        side = appearance.VIDEO_PREVIEW_SIZE[1]
        qtbot.waitUntil(lambda: preview.size().toTuple() == (side + frame, side + frame), timeout=1000)

    def test_dialog_export_is_the_main_action(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(
            pipeline_controller, playback_controller=mock_playback, view=MockView()
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)
        primary = [button for button in dialog.findChildren(QPushButton) if button.property("primary")]
        assert primary == [dialog.findChild(QPushButton, names.VIDEO_EXPORT_EXPORT_BUTTON)]

    def test_dialog_exit_restores_playback_frame(self, pipeline_controller, mock_playback, qtbot) -> None:
        mock_playback.go_to_frame(6)
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=MockView(),
        )
        dialog = VideoExportDialog(controller)
        qtbot.addWidget(dialog)

        assert mock_playback.frame != 6

        dialog.reject()

        assert mock_playback.frame == 6

    def test_live_viewport_export_stepping(
        self, pipeline_controller, mock_playback, qtbot, tmp_path: Path
    ) -> None:
        view = MockView(shape=(32, 32, 3))
        volume = MockVolumeController()
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=view,
            volume_controller=volume,  # type: ignore
        )
        out = tmp_path / "live_export.mp4"
        controller.set_selected_frames(FrameRange(0, 2))
        controller.set_resolution(1280, 720)
        controller.set_output_path(out)
        previewed_frames: list[int] = []
        controller.preview_ready.connect(lambda frame, _: previewed_frames.append(frame))

        with qtbot.waitSignal(controller.export_started):
            controller.start_export()

        # Step 0: Frame 0 is captured
        # Step 1: Playback requested frame 1 -> simulate volume_prepared for frame 1
        qtbot.waitUntil(lambda: mock_playback.frame == 1, timeout=2000)
        volume.volume_prepared.emit(MockPreparedVolume(frame=1))

        # Step 2: Playback requested frame 2 -> simulate volume_prepared for frame 2
        qtbot.waitUntil(lambda: mock_playback.frame == 2, timeout=2000)
        with qtbot.waitSignal(controller.export_succeeded, timeout=3000):
            volume.volume_prepared.emit(MockPreparedVolume(frame=2))

        assert out.exists()
        assert out.stat().st_size > 0
        assert view.screenshot_call_count == 3

    def test_cancel_export(self, pipeline_controller, mock_playback, qtbot, tmp_path: Path) -> None:
        view = MockView(shape=(32, 32, 3))
        volume = MockVolumeController()
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=view,
            volume_controller=volume,  # type: ignore
        )
        out = tmp_path / "cancel_live.mp4"
        controller.set_selected_frames(FrameRange(0, 5))
        controller.set_output_path(out)

        controller.start_export()
        assert controller.is_exporting

        with qtbot.waitSignal(controller.export_cancelled):
            controller.cancel_export()

        assert not controller.is_exporting
        assert not out.exists()

    def test_volume_failure_cancels_export(
        self, pipeline_controller, mock_playback, qtbot, tmp_path: Path
    ) -> None:
        view = MockView(shape=(32, 32, 3))
        volume = MockVolumeController()
        controller = VideoExportController(
            pipeline_controller,
            playback_controller=mock_playback,
            view=view,
            volume_controller=volume,  # type: ignore
        )
        out = tmp_path / "fail_live.mp4"
        controller.set_selected_frames(FrameRange(0, 2))
        controller.set_output_path(out)

        controller.start_export()
        # Simulate volume load failure
        with qtbot.waitSignal(controller.export_failed):
            volume.failed.emit()

        assert not controller.is_exporting
        assert not out.exists()


def set_roi_frames(pipeline_controller, frames: FrameRange | None) -> None:
    model = pipeline_controller.model
    model.set_roi_params(model.get_roi_params().with_frame_range(frames))


class TestVideoExportControllerRoiBounds:
    def test_selection_follows_the_roi_when_it_shrinks(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)

        set_roi_frames(pipeline_controller, FrameRange(3, 6))

        assert controller.selected_frames == FrameRange(3, 6)

    def test_selection_inside_the_new_bounds_is_kept(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(4, 5))

        set_roi_frames(pipeline_controller, FrameRange(2, 8))

        assert controller.selected_frames == FrameRange(4, 5)

    def test_only_the_end_outside_the_bounds_is_clamped(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(2, 8))

        set_roi_frames(pipeline_controller, FrameRange(0, 5))

        assert controller.selected_frames == FrameRange(2, 5)

    def test_widening_the_roi_does_not_reset_the_selection(self, pipeline_controller, mock_playback) -> None:
        # the user's choice must survive.
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        set_roi_frames(pipeline_controller, FrameRange(3, 8))
        controller.set_selected_frames(FrameRange(5, 7))

        set_roi_frames(pipeline_controller, FrameRange(0, 9))

        assert controller.selected_frames == FrameRange(5, 7)

    def test_roi_without_frame_range_means_the_whole_recording(
        self, pipeline_controller, mock_playback
    ) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        set_roi_frames(pipeline_controller, FrameRange(3, 6))

        set_roi_frames(pipeline_controller, None)

        # The bounds are the whole recording again; the selection stays inside them.
        controller.set_selected_frames(FrameRange(0, 9))
        assert controller.selected_frames == FrameRange(0, 9)

    def test_roi_beyond_the_recording_is_clamped(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)

        set_roi_frames(pipeline_controller, FrameRange(5, 50))

        assert controller.selected_frames == FrameRange(5, 9)

    def test_selection_cannot_leave_the_roi(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        set_roi_frames(pipeline_controller, FrameRange(3, 6))

        controller.set_selected_frames(FrameRange(0, 9))
        assert controller.selected_frames == FrameRange(3, 6)

        controller.set_first_frame(0)
        assert controller.first_frame == 3

        controller.set_last_frame(9)
        assert controller.last_frame == 6

    def test_roi_change_emits_config_changed(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)

        with qtbot.waitSignal(controller.config_changed):
            set_roi_frames(pipeline_controller, FrameRange(3, 6))

    def test_unchanged_roi_does_not_emit(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        set_roi_frames(pipeline_controller, FrameRange(3, 6))

        with qtbot.assertNotEmitted(controller.config_changed):
            set_roi_frames(pipeline_controller, FrameRange(3, 6))

    def test_other_stages_do_not_touch_the_selection(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(2, 5))

        pipeline_controller.model.update_step_params(PipelineStep.PREPROCESSING, normalization_enabled=True)

        assert controller.selected_frames == FrameRange(2, 5)

    def test_new_source_selects_all_its_frames(
        self, pipeline_controller, mock_playback, mock_source, tmp_path: Path
    ) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(3, 6))

        controller.set_source(tmp_path / "sample.czi", mock_source)

        assert controller.selected_frames == FrameRange(0, 7)


class TestVideoExportControllerSelection:
    def test_first_frame_keeps_the_last(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(2, 7))

        controller.set_first_frame(4)

        assert controller.selected_frames == FrameRange(4, 7)

    def test_last_frame_keeps_the_first(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(2, 7))

        controller.set_last_frame(5)

        assert controller.selected_frames == FrameRange(2, 5)

    def test_first_frame_above_the_last_collapses_on_the_last(
        self, pipeline_controller, mock_playback
    ) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(2, 5))

        controller.set_first_frame(8)

        assert controller.selected_frames == FrameRange(5, 5)

    def test_same_selection_does_not_emit(self, pipeline_controller, mock_playback, qtbot) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.set_selected_frames(FrameRange(2, 5))

        with qtbot.assertNotEmitted(controller.config_changed):
            controller.set_selected_frames(FrameRange(2, 5))

    def test_export_frame_count_follows_the_selection(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)

        controller.set_selected_frames(FrameRange(2, 5))

        assert controller.export_frame_count == 4

    def test_without_a_recording_there_is_nothing_to_select(self, pipeline_controller, mock_playback) -> None:
        controller = VideoExportController(pipeline_controller, playback_controller=mock_playback)
        controller.clear_source()

        controller.set_selected_frames(FrameRange(1, 3))

        assert controller.selected_frames is None
        assert controller.export_frame_count == 0
