"""Dialog for exporting viewport frames to a compressed video file."""

from enum import StrEnum
from pathlib import Path
from typing import override

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from apkit4d.core.frame_range import FrameRange
from apkit4d.gui.constants import appearance, names, texts
from apkit4d.gui.controllers.video_export_controller import (
    DEFAULT_RESOLUTION,
    ENCODERS,
    VideoExportController,
)
from apkit4d.gui.theme.stylesheet import make_primary
from apkit4d.gui.views.widgets.frame_slider import FrameSlider
from apkit4d.gui.views.widgets.frames_selector import FramesSelector
from apkit4d.gui.views.widgets.scroll_area import ModernScrollArea
from apkit4d.gui.views.widgets.wheel_guard import install_wheel_guard


class VideoPreset(StrEnum):
    """Values of the ``-preset`` flag we pass to ffmpeg.

    Slower -> better quality.

    Cfr. <https://trac.ffmpeg.org/wiki/Encode/H.264>
    """

    ULTRAFAST = "ultrafast"
    SUPERFAST = "superfast"
    VERYFAST = "veryfast"
    FASTER = "faster"
    FAST = "fast"
    MEDIUM = "medium"
    SLOW = "slow"
    SLOWER = "slower"
    VERYSLOW = "veryslow"


class VideoExportDialog(QDialog):
    """Modal dialog for configuring and running a video export.

    Args:
        controller: The VideoExportController that owns the export logic.
        parent: Optional Qt parent widget.
    """

    def __init__(
        self,
        controller: VideoExportController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._completed_output_path: Path | None = None
        self.setObjectName(names.VIDEO_EXPORT_DIALOG)
        self.setWindowTitle(texts.EXPORT_DIALOG_TITLE)
        self._controller.store_playback_state()

        layout = QVBoxLayout(self)
        layout.addWidget(self._build_settings_area(), stretch=1)
        layout.addWidget(self._build_progress_section())
        layout.addLayout(self._build_buttons())
        self._fit_to_screen()

        self._sync_from_controller()
        self._connect_controller_signals()
        self._connect_widget_signals()
        self.finished.connect(lambda _: self._controller.restore_playback())
        self._wheel_guard = install_wheel_guard(self)
        self._request_initial_preview()

    def _build_settings_area(self) -> ModernScrollArea:
        """
        Build the preview and the settings inside a scroll area.

        On a small screen the dialog is shorter than its settings: they scroll, while the progress and
        the buttons below stay visible.
        """
        self._settings = QWidget()
        layout = QVBoxLayout(self._settings)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_preview_group())
        layout.addWidget(self._build_range_group())
        layout.addWidget(self._build_video_settings_group())
        layout.addWidget(self._build_output_group())

        self._settings_area = ModernScrollArea()
        self._settings_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._settings_area.setWidget(self._settings)
        return self._settings_area

    def _fit_to_screen(self) -> None:
        """
        Open as tall as the settings, when the screen has room for them, or as tall as the screen allows.

        A scroll area asks Qt only for a part of its content, so the dialog would open shorter than its
        settings even on a large screen.
        """
        content = self._settings.sizeHint().height()
        full_height = self.sizeHint().height() - self._settings_area.sizeHint().height() + content
        available = self.screen().availableGeometry().height()
        height = min(full_height, int(available * appearance.DIALOG_SCREEN_SHARE))
        self.resize(self.sizeHint().width(), height)

    def _build_preview_group(self) -> QGroupBox:
        """Build the preview area showing viewport frame screenshots."""
        group = QGroupBox(texts.EXPORT_LABEL_PREVIEW)
        layout = QVBoxLayout(group)

        self._preview_label = QLabel()
        self._preview_label.setObjectName(names.VIDEO_EXPORT_PREVIEW)
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_label.setFrameShape(QFrame.Shape.Box)  # draw the outline of the preview
        self._preview_label.setFrameShadow(QFrame.Shadow.Plain)
        self._preview_label.setLineWidth(1)

        # the preview arrives after the dialog is open: its room is kept, so the dialog does not grow,
        # while the outline follows the frame, to show the ratio of the video
        room = QWidget()
        width, height = appearance.VIDEO_PREVIEW_SIZE
        frame = 2 * self._preview_label.frameWidth()
        room.setMinimumSize(width + frame, height + frame)
        room_layout = QVBoxLayout(room)
        room_layout.setContentsMargins(0, 0, 0, 0)
        room_layout.addWidget(self._preview_label, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(room, alignment=Qt.AlignmentFlag.AlignCenter)
        return group

    def _build_range_group(self) -> QGroupBox:
        group = QGroupBox("Frame Range")
        layout = QHBoxLayout(group)

        self._frame_selector = FramesSelector(None)
        self._frame_selector.setObjectName(names.VIDEO_EXPORT_FRAME_SELECTOR)
        layout.addWidget(self._frame_selector)

        return group

    def _build_video_settings_group(self) -> QGroupBox:
        group = QGroupBox(texts.EXPORT_LABEL_VIDEO_SETTINGS)
        layout = QVBoxLayout(group)

        crf_slider_row = QHBoxLayout()
        crf_slider_row.addWidget(QLabel(texts.EXPORT_CRF_HIGH_QUALITY))
        self._crf_slider = FrameSlider(preview=False)
        self._crf_slider.setObjectName(names.VIDEO_EXPORT_CRF_SLIDER)
        self._crf_slider.setRange(0, 51)
        crf_slider_row.addWidget(self._crf_slider)
        crf_slider_row.addWidget(QLabel(texts.EXPORT_CRF_SMALLER_FILE))

        self._crf_value_label = QLabel()
        self._crf_value_label.setToolTip(texts.EXPORT_CRF_VALUE_TOOLTIP)
        self._crf_value_label.setObjectName(names.VIDEO_EXPORT_CRF_VALUE)
        self._crf_value_label.setFixedWidth(30)
        self._crf_value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        crf_slider_row.addWidget(self._crf_value_label)

        layout.addLayout(crf_slider_row)

        fps_row = QHBoxLayout()
        fps_row.addWidget(QLabel(texts.EXPORT_LABEL_FPS))
        self._fps_spin = QSpinBox()
        self._fps_spin.setObjectName(names.VIDEO_EXPORT_FPS)
        self._fps_spin.setRange(1, 720)
        fps_row.addWidget(self._fps_spin)
        fps_row.addStretch()
        layout.addLayout(fps_row)

        resolution_row = QHBoxLayout()
        resolution_row.addWidget(QLabel("Resolution (px)"))
        self._width_spin = QSpinBox()
        self._width_spin.setObjectName(names.VIDEO_EXPORT_WIDTH)
        self._width_spin.setRange(1, 8192)  # 8k is enough, it has to be
        resolution_row.addWidget(self._width_spin)

        resolution_row.addWidget(QLabel("×"))
        self._height_spin = QSpinBox()
        self._height_spin.setObjectName(names.VIDEO_EXPORT_HEIGHT)
        self._height_spin.setRange(1, 8192)
        resolution_row.addWidget(self._height_spin)

        self._reset_resolution = QPushButton(texts.EXPORT_RESOLUTION_RESET)
        self._reset_resolution.setObjectName(names.VIDEO_EXPORT_RESET_RESOLUTION)
        self._reset_resolution.setAutoDefault(False)
        self._reset_resolution.clicked.connect(self._on_reset_resolution)
        resolution_row.addWidget(self._reset_resolution)
        resolution_row.addStretch()
        layout.addLayout(resolution_row)

        encoder_row = QHBoxLayout()
        encoder_row.addWidget(QLabel(texts.EXPORT_LABEL_ENCODER))
        self._encoder_combo = QComboBox()
        self._encoder_combo.setObjectName(names.VIDEO_EXPORT_ENCODER)
        self._encoder_combo.addItems([encoder for encoder in ENCODERS])
        self._encoder_combo.setToolTip(texts.EXPORT_ENCODER_TOOLTIP)
        encoder_row.addWidget(self._encoder_combo)
        encoder_row.addStretch()
        layout.addLayout(encoder_row)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel(texts.EXPORT_LABEL_PRESET))
        self._preset_combo = QComboBox()
        self._preset_combo.setObjectName(names.VIDEO_EXPORT_PRESET)
        self._preset_combo.addItems([preset.value for preset in VideoPreset])
        self._preset_combo.setToolTip(texts.EXPORT_PRESET_TOOLTIP)
        preset_row.addWidget(self._preset_combo)
        preset_row.addStretch()
        layout.addLayout(preset_row)

        return group

    def _build_output_group(self) -> QGroupBox:
        group = QGroupBox(texts.EXPORT_LABEL_OUTPUT)
        layout = QHBoxLayout(group)

        layout.addWidget(QLabel(texts.EXPORT_LABEL_OUTPUT_PATH))

        self._output_path_label = QLabel()
        self._output_path_label.setObjectName(names.VIDEO_EXPORT_OUTPUT_PATH)
        self._output_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._output_path_label, stretch=1)

        self._browse_button = QPushButton(texts.EXPORT_BUTTON_BROWSE)
        self._browse_button.setObjectName(names.VIDEO_EXPORT_BROWSE_BUTTON)
        layout.addWidget(self._browse_button)

        return group

    def _build_progress_section(self) -> QWidget:
        """Build progress bar and status label."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self._progress_bar = QProgressBar()
        self._progress_bar.setObjectName(names.VIDEO_EXPORT_PROGRESS_BAR)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel(texts.EXPORT_STATUS_READY)
        self._status_label.setObjectName(names.VIDEO_EXPORT_STATUS_LABEL)
        layout.addWidget(self._status_label)

        return container

    def _build_buttons(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.addStretch()

        self._export_button = QPushButton(texts.EXPORT_BUTTON_EXPORT)
        self._export_button.setObjectName(names.VIDEO_EXPORT_EXPORT_BUTTON)
        make_primary(self._export_button)
        layout.addWidget(self._export_button)

        self._open_output_folder_button = QPushButton(texts.EXPORT_BUTTON_OPEN_FOLDER)
        self._open_output_folder_button.setObjectName(names.VIDEO_EXPORT_OPEN_FOLDER_BUTTON)
        self._open_output_folder_button.setVisible(False)
        layout.addWidget(self._open_output_folder_button)

        self._cancel_button = QPushButton(texts.EXPORT_BUTTON_CANCEL)
        self._cancel_button.setObjectName(names.VIDEO_EXPORT_CANCEL_BUTTON)
        layout.addWidget(self._cancel_button)

        return layout

    def _sync_from_controller(self) -> None:
        """Pull the current controller state into every widget."""

        self._frame_selector.set_frame_range(self._controller.frame_bounds, True)
        selected = self._controller.selected_frames
        if selected is not None:
            self._frame_selector.set_selected_frames(selected.start_display, selected.end_display)

        self._crf_slider.setValue(self._controller.crf)
        self._crf_value_label.setText(str(self._controller.crf))

        self._fps_spin.setValue(self._controller.fps)
        width, height = self._controller.resolution
        self._width_spin.setValue(width)
        self._height_spin.setValue(height)
        self._encoder_combo.setCurrentText(self._controller._encoder)
        self._preset_combo.setCurrentText(self._controller.preset)
        self._reset_resolution.setVisible(width != DEFAULT_RESOLUTION[0] or height != DEFAULT_RESOLUTION[1])

        path = self._controller.output_path
        self._output_path_label.setText(str(path) if path is not None else "")
        self._update_export_button_state()

    def _connect_controller_signals(self) -> None:
        """Connects controller signals (controller -> dialog)"""

        self._controller.export_started.connect(self._on_export_started)
        self._controller.progress_changed.connect(self._on_progress_changed)
        self._controller.export_succeeded.connect(self._on_export_succeeded)
        self._controller.export_failed.connect(self._on_export_failed)
        self._controller.export_cancelled.connect(self._on_export_cancelled)
        self._controller.preview_ready.connect(self._on_preview_ready)
        self._controller.config_changed.connect(self._on_config_changed)

    def _connect_widget_signals(self) -> None:
        """Connect widget signals to controller setters."""

        self._frame_selector.selected_frames_confirmed.connect(self._on_selected_frames_changed)
        self._crf_slider.valueChanged.connect(self._on_crf_changed)
        self._fps_spin.valueChanged.connect(self._on_fps_changed)
        self._width_spin.valueChanged.connect(self._on_resolution_changed)
        self._height_spin.valueChanged.connect(self._on_resolution_changed)
        self._encoder_combo.currentTextChanged.connect(self._on_encoder_changed)
        self._preset_combo.currentTextChanged.connect(self._controller.set_preset)
        self._browse_button.clicked.connect(self._on_browse)
        self._export_button.clicked.connect(self._on_export)
        self._open_output_folder_button.clicked.connect(self._on_open_output_folder)
        self._cancel_button.clicked.connect(self._on_cancel)

    def _on_reset_resolution(self):
        default_width, default_height = DEFAULT_RESOLUTION
        with QSignalBlocker(self._width_spin):
            self._width_spin.setValue(default_width)
        with QSignalBlocker(self._height_spin):
            self._height_spin.setValue(default_height)
        self._on_resolution_changed(0)

    def _on_encoder_changed(self, encoder: str):
        self._preset_combo.setEnabled(encoder != "AV1")
        self._controller.set_encoder(encoder)

    def _request_initial_preview(self) -> None:
        """Request a preview of the first frame on dialog open."""

        if self._controller.total_frames > 0:
            self._controller.request_preview_frame(self._controller.first_frame)

    def _on_selected_frames_changed(self, selected: FrameRange | None):
        if selected is None:
            return

        self._controller.set_first_frame(selected.start)
        if self._controller.total_frames > 0:
            self._controller.request_preview_frame(selected.start)

        self._controller.set_last_frame(selected.end)

    def _on_crf_changed(self, value: int) -> None:
        self._controller.set_crf(value)
        self._crf_value_label.setText(str(value))

    def _on_fps_changed(self, value: int) -> None:
        self._controller.set_fps(value)

    def _on_resolution_changed(self, _: int) -> None:
        width = self._width_spin.value()
        height = self._height_spin.value()
        self._controller.set_resolution(width, height)
        self._reset_resolution.setVisible(width != DEFAULT_RESOLUTION[0] or height != DEFAULT_RESOLUTION[1])
        if self._controller.total_frames > 0:
            self._controller.request_preview_frame(self._controller.first_frame)

    def _on_browse(self) -> None:
        current = self._controller.output_path
        start_dir = str(current.parent) if current is not None else ""
        path, _ = QFileDialog.getSaveFileName(
            self,
            texts.EXPORT_FILE_DIALOG_TITLE,
            start_dir,
            texts.EXPORT_FILE_FILTER,
        )
        if path:
            self._controller.set_output_path(Path(path))
            self._output_path_label.setText(path)
            self._update_export_button_state()

    def _on_export(self) -> None:
        self._controller.start_export()

    def _on_cancel(self) -> None:
        if self._controller.is_exporting:
            self._controller.cancel_export()
        else:
            self.reject()  # closes the dialog. Dialog not destroyed, remains in memory

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        self._controller.restore_playback()
        super().closeEvent(event)

    def _on_export_started(self) -> None:
        self._completed_output_path = None
        self._open_output_folder_button.setVisible(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)
        self._status_label.setText(
            texts.EXPORT_STATUS_EXPORTING.format(done=0, total=self._controller.export_frame_count)
        )
        self._set_controls_enabled(False)

    def _on_progress_changed(self, done: int, total: int) -> None:
        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(done)
        self._status_label.setText(texts.EXPORT_STATUS_EXPORTING.format(done=done, total=total))

    def _on_export_succeeded(self, path: Path) -> None:
        self._completed_output_path = path
        self._open_output_folder_button.setVisible(True)
        self._set_controls_enabled(True)
        self._progress_bar.setVisible(False)
        self._status_label.setText(texts.EXPORT_STATUS_DONE.format(path=path.name))

    def _on_export_failed(self, reason: str) -> None:
        self._completed_output_path = None
        self._open_output_folder_button.setVisible(False)
        self._set_controls_enabled(True)
        self._progress_bar.setVisible(False)
        self._status_label.setText(texts.EXPORT_STATUS_FAILED.format(reason=reason))

    def _on_export_cancelled(self) -> None:
        self._completed_output_path = None
        self._open_output_folder_button.setVisible(False)
        self._set_controls_enabled(True)
        self._progress_bar.setVisible(False)
        self._status_label.setText(texts.EXPORT_STATUS_CANCELLED)

    def _on_open_output_folder(self) -> None:
        if self._completed_output_path is None:
            return

        folder = self._completed_output_path.parent
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self._status_label.setText(texts.EXPORT_STATUS_OPEN_FOLDER_FAILED.format(path=folder))

    def _on_preview_ready(self, _frame: int, arr: object) -> None:
        """Displays a frame preview from the controller."""

        if not isinstance(arr, np.ndarray):
            return

        h, w = arr.shape[:2]
        bytes_per_line = 3 * w  # three channels RGB
        qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            *appearance.VIDEO_PREVIEW_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview_label.setPixmap(pixmap)

    def _on_config_changed(self) -> None:
        """Updates the allowed ranges fo the spin boxes after the controller changed"""

        self._frame_selector.set_frame_range(self._controller.frame_bounds)
        self._update_export_button_state()

    def _set_controls_enabled(self, enabled: bool) -> None:
        """Enables or disables all input controls."""

        self._frame_selector.disable(not enabled)
        self._crf_slider.setEnabled(enabled)
        self._fps_spin.setEnabled(enabled)
        self._width_spin.setEnabled(enabled)
        self._height_spin.setEnabled(enabled)
        self._encoder_combo.setEnabled(enabled)
        self._preset_combo.setEnabled(enabled)
        self._browse_button.setEnabled(enabled)
        self._export_button.setEnabled(enabled)
        self._reset_resolution.setEnabled(
            False
            if not enabled
            else self._width_spin.value() != DEFAULT_RESOLUTION[0]
            or self._height_spin.value() != DEFAULT_RESOLUTION[1]
        )

    def _update_export_button_state(self) -> None:
        """Enable the Export button only when export is possible."""

        can_export = (
            self._controller.is_available
            and self._controller.output_path is not None
            and self._controller.export_frame_count > 0
        )
        self._export_button.setEnabled(can_export)
