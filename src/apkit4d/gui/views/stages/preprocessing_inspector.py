"""Preprocessing section accordion of the right panel"""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from apkit4d.core.models import BgMode, PreprocessingConfig
from apkit4d.gui.constants import names, texts
from apkit4d.gui.views.widgets.accordion import AccordionSection
from apkit4d.gui.views.widgets.frame_slider import FrameSlider
from apkit4d.gui.views.widgets.reset_context_menu import install_reset_context_menu
from apkit4d.gui.views.widgets.v_separator import VSeparator
from apkit4d.gui.views.widgets.wheel_guard import install_wheel_guard


class PreprocessingInspector(AccordionSection):
    """The preprocessing accordion"""

    param_changed = Signal(str, object)
    reset_requested = Signal()
    suggest_window_clicked = Signal()
    normalization_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(texts.STAGE_TITLE_PREPROCESSING, parent=parent)

        # widgets
        self.denoise_xy_scale_um: QDoubleSpinBox
        self.denoise_z_scale_um: QDoubleSpinBox
        self.bg_mode: QComboBox
        self.bg_percentile: QDoubleSpinBox
        self.bg_sigma_xy_um: QDoubleSpinBox
        self.normalization_enabled: QCheckBox
        self.lowest_intensity: QDoubleSpinBox
        self.highest_intensity: QDoubleSpinBox
        self.suggest_window_btn: QPushButton
        self.logarithmic_compression_enabled: QCheckBox
        self.gamma_correction_to_apply: FrameSlider
        self.gamma_value_label: QLabel
        self.clahe_enabled: QCheckBox
        self.clahe_clip: QDoubleSpinBox
        self.clahe_kernel_xy_um: QDoubleSpinBox
        self.reset_btn: QPushButton

        self._widgets()
        self._wheel_guard = install_wheel_guard(self)

    def get_params(self) -> PreprocessingConfig:
        """Retrieve the preprocessing parameters."""
        return self.get_preproc_params()

    def set_params(self, params: PreprocessingConfig) -> None:
        """Populate preprocessing widgets from ``params`` with signals blocked."""
        self.set_preproc_params(params)

    def set_enabled_state(self, enabled: bool) -> None:
        """Enable or disable preprocessing controls while preserving dependent states."""
        for widget in (
            self.denoise_xy_box,
            self.denoise_z_box,
            self.bg_mode,
            self.normalization_enabled,
            self.logarithmic_compression_enabled,
            self.gamma_correction_to_apply,
            self.reset_btn,
        ):
            widget.setEnabled(enabled)

        if enabled:
            self._update_preproc_enabled_states()
        else:
            for dependent in (
                self.bg_percentile,
                self.bg_sigma_xy_um,
                self.lowest_intensity,
                self.highest_intensity,
                self.suggest_window_btn,
                self.clahe_enabled,
                self.clahe_clip,
                self.clahe_kernel_xy_um,
            ):
                dependent.setEnabled(False)

    def get_preproc_params(self) -> PreprocessingConfig:
        """Retrieve the preprocessing parameters."""

        try:
            bg_mode = BgMode(self.bg_mode.currentText())
        except ValueError:
            bg_mode = BgMode.NONE

        return PreprocessingConfig(
            denoise_xy_scale_um=self.denoise_xy_box.value(),
            denoise_z_scale_um=self.denoise_z_box.value(),
            bg_mode=bg_mode,
            bg_percentile=self.bg_percentile.value(),
            bg_sigma_xy_um=self.bg_sigma_xy_um.value(),
            normalization_enabled=self.normalization_enabled.isChecked(),
            lowest_intensity=self.lowest_intensity.value(),
            highest_intensity=self.highest_intensity.value(),
            logarithmic_compression_enabled=self.logarithmic_compression_enabled.isChecked(),
            gamma_correction_to_apply=round(self.gamma_correction_to_apply.value() / 100.0, 2),
            clahe_enabled=self.clahe_enabled.isChecked(),
            clahe_clip=self.clahe_clip.value(),
            clahe_kernel_xy_um=self.clahe_kernel_xy_um.value(),
        )

    def set_preproc_params(self, params: PreprocessingConfig) -> None:
        """Update preprocessing widget values from ``params`` without triggering change signals."""

        with QSignalBlocker(self.denoise_xy_box):
            self.denoise_xy_box.setValue(params.denoise_xy_scale_um)
        with QSignalBlocker(self.denoise_z_box):
            self.denoise_z_box.setValue(params.denoise_z_scale_um)
        with QSignalBlocker(self.bg_mode):
            self.bg_mode.setCurrentText(
                params.bg_mode.value if isinstance(params.bg_mode, BgMode) else str(params.bg_mode)
            )
        with QSignalBlocker(self.bg_percentile):
            self.bg_percentile.setValue(params.bg_percentile)
        with QSignalBlocker(self.bg_sigma_xy_um):
            self.bg_sigma_xy_um.setValue(params.bg_sigma_xy_um)
        with QSignalBlocker(self.normalization_enabled):
            self.normalization_enabled.setChecked(params.normalization_enabled)
        with QSignalBlocker(self.lowest_intensity):
            self.lowest_intensity.setValue(params.lowest_intensity)
        with QSignalBlocker(self.highest_intensity):
            self.highest_intensity.setValue(params.highest_intensity)
        with QSignalBlocker(self.logarithmic_compression_enabled):
            self.logarithmic_compression_enabled.setChecked(params.logarithmic_compression_enabled)
        with QSignalBlocker(self.gamma_correction_to_apply):
            self.gamma_correction_to_apply.setValue(int(round(params.gamma_correction_to_apply * 100.0)))
            self.gamma_value_label.setText(f"{params.gamma_correction_to_apply:.2f}")
        with QSignalBlocker(self.clahe_enabled):
            self.clahe_enabled.setChecked(params.clahe_enabled)
        with QSignalBlocker(self.clahe_clip):
            self.clahe_clip.setValue(params.clahe_clip)
        with QSignalBlocker(self.clahe_kernel_xy_um):
            self.clahe_kernel_xy_um.setValue(params.clahe_kernel_xy_um)

        self._update_preproc_enabled_states()

    def _update_preproc_enabled_states(self) -> None:
        """Update enabled states of dependent preprocessing controls."""

        bg_mode = self.bg_mode.currentText()
        self.bg_percentile.setEnabled(bg_mode == BgMode.PERCENTILE_PER_SLICE.value)
        self.bg_sigma_xy_um.setEnabled(bg_mode == BgMode.WIDE_GAUSSIAN.value)

        normalization_on = self.normalization_enabled.isChecked()
        self.lowest_intensity.setEnabled(normalization_on)
        self.highest_intensity.setEnabled(normalization_on)
        self.clahe_enabled.setEnabled(normalization_on)  # normalization is required for CLAHE
        self.suggest_window_btn.setEnabled(normalization_on)

        clahe_on = self.clahe_enabled.isChecked() and normalization_on
        self.clahe_clip.setEnabled(clahe_on)
        self.clahe_kernel_xy_um.setEnabled(clahe_on)

    def _on_bg_mode_changed(self, mode_str: str) -> None:
        self._update_preproc_enabled_states()
        try:
            mode = BgMode(mode_str)
        except ValueError:
            mode = BgMode.NONE
        self.param_changed.emit("bg_mode", mode)

    def _on_clahe_toggled(self, checked: bool) -> None:
        self._update_preproc_enabled_states()
        self.param_changed.emit("clahe_enabled", checked)

    def _on_normalization_toggled(self, checked: bool) -> None:
        self._update_preproc_enabled_states()
        self.param_changed.emit("normalization_enabled", checked)
        self.normalization_toggled.emit(checked)

    def _on_gamma_slider_changed(self, int_val: int) -> None:
        gamma_val = round(int_val / 100.0, 2)
        self.gamma_value_label.setText(f"{gamma_val:.2f}")
        self.param_changed.emit("gamma_correction_to_apply", gamma_val)

    def _widgets(self):
        defaults = PreprocessingConfig()

        form_widget = QWidget()
        form = QFormLayout(form_widget)
        form.setSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        # 1. Denoising
        self.denoise_xy_box = QDoubleSpinBox()
        self.denoise_xy_box.setObjectName(names.PREPROC_DENOISE_XY_FIELD)
        self.denoise_xy_box.setRange(0.0, 100.0)
        self.denoise_xy_box.setSingleStep(0.5)
        self.denoise_xy_box.setDecimals(2)
        self.denoise_xy_box.setValue(defaults.denoise_xy_scale_um)
        install_reset_context_menu(
            self.denoise_xy_box, defaults.denoise_xy_scale_um, self.denoise_xy_box.setValue
        )
        self.denoise_xy_box.valueChanged.connect(
            lambda val: self.param_changed.emit("denoise_xy_scale_um", val)
        )
        self._add_field(
            form,
            texts.LABEL_PREPROC_DENOISE_XY,
            self.denoise_xy_box,
            texts.PREPROC_DENOISE_XY_TOOLTIP,
        )

        self.denoise_z_box = QDoubleSpinBox()
        self.denoise_z_box.setObjectName(names.PREPROC_DENOISE_Z_FIELD)
        self.denoise_z_box.setRange(0.0, 200.0)
        self.denoise_z_box.setSingleStep(0.5)
        self.denoise_z_box.setDecimals(2)
        self.denoise_z_box.setValue(defaults.denoise_z_scale_um)
        install_reset_context_menu(
            self.denoise_z_box, defaults.denoise_z_scale_um, self.denoise_z_box.setValue
        )
        self.denoise_z_box.valueChanged.connect(
            lambda val: self.param_changed.emit("denoise_z_scale_um", val)
        )
        self._add_field(
            form,
            texts.LABEL_PREPROC_DENOISE_Z,
            self.denoise_z_box,
            texts.PREPROC_DENOISE_Z_TOOLTIP,
        )

        form.addRow(VSeparator())

        # 2. Background Removal
        self.bg_mode = QComboBox()
        self.bg_mode.setObjectName(names.PREPROC_BG_MODE_COMBO)
        for mode in BgMode:
            self.bg_mode.addItem(mode.value)
        self.bg_mode.setCurrentText(defaults.bg_mode.value)
        install_reset_context_menu(self.bg_mode, defaults.bg_mode.value, self.bg_mode.setCurrentText)
        self.bg_mode.currentTextChanged.connect(self._on_bg_mode_changed)
        self._add_field(
            form,
            texts.LABEL_PREPROC_BG_MODE,
            self.bg_mode,
            texts.PREPROC_DENOISE_BG_MODE_TOOLTIP,
        )

        self.bg_percentile = QDoubleSpinBox()
        self.bg_percentile.setObjectName(names.PREPROC_BG_PERCENTILE_FIELD)
        self.bg_percentile.setRange(0.0, 100.0)
        self.bg_percentile.setSingleStep(1.0)
        self.bg_percentile.setDecimals(1)
        self.bg_percentile.setValue(defaults.bg_percentile)
        install_reset_context_menu(self.bg_percentile, defaults.bg_percentile, self.bg_percentile.setValue)
        self.bg_percentile.setEnabled(defaults.bg_mode == BgMode.PERCENTILE_PER_SLICE)
        self.bg_percentile.valueChanged.connect(lambda val: self.param_changed.emit("bg_percentile", val))
        self._add_field(
            form,
            texts.LABEL_PREPROC_BG_PERCENTILE,
            self.bg_percentile,
            texts.PREPROC_BG_PERCENTILE_TOOLTIP,
        )

        self.bg_sigma_xy_um = QDoubleSpinBox()
        self.bg_sigma_xy_um.setObjectName(names.PREPROC_BG_SIGMA_XY_FIELD)
        self.bg_sigma_xy_um.setRange(1.0, 1000.0)
        self.bg_sigma_xy_um.setSingleStep(5.0)
        self.bg_sigma_xy_um.setDecimals(1)
        self.bg_sigma_xy_um.setValue(defaults.bg_sigma_xy_um)
        install_reset_context_menu(self.bg_sigma_xy_um, defaults.bg_sigma_xy_um, self.bg_sigma_xy_um.setValue)
        self.bg_sigma_xy_um.setEnabled(defaults.bg_mode == BgMode.WIDE_GAUSSIAN)
        self.bg_sigma_xy_um.valueChanged.connect(lambda val: self.param_changed.emit("bg_sigma_xy_um", val))
        self._add_field(
            form,
            texts.LABEL_PREPROC_BG_SIGMA_XY,
            self.bg_sigma_xy_um,
            texts.PREPROC_BG_WIDE_GAUSSIAN_TOOLTIP,
        )

        form.addRow(VSeparator())

        self.normalization_enabled = QCheckBox(texts.LABEL_PREPROC_NORMALIZATION_ENABLED)
        self.normalization_enabled.setToolTip(texts.PREPROC_NORMALIZATION_TOGGLE_TOOLTIP)
        self.normalization_enabled.setChecked(defaults.normalization_enabled)
        self.normalization_enabled.setObjectName(names.PREPROC_NORMALIZATION_ENABLED_FIELD)
        install_reset_context_menu(
            self.normalization_enabled, defaults.normalization_enabled, self.normalization_enabled.setChecked
        )
        self.normalization_enabled.toggled.connect(self._on_normalization_toggled)
        form.addRow(self.normalization_enabled)

        # 3. Intensity Windowing
        self.lowest_intensity = QDoubleSpinBox()
        self.lowest_intensity.setEnabled(defaults.normalization_enabled)
        self.lowest_intensity.setObjectName(names.PREPROC_LOWEST_INTENSITY_FIELD)
        self.lowest_intensity.setRange(0.0, 100000.0)
        self.lowest_intensity.setSingleStep(10.0)
        self.lowest_intensity.setDecimals(1)
        self.lowest_intensity.setValue(defaults.lowest_intensity)
        install_reset_context_menu(
            self.lowest_intensity, defaults.lowest_intensity, self.lowest_intensity.setValue
        )
        self.lowest_intensity.valueChanged.connect(
            lambda val: self.param_changed.emit("lowest_intensity", val)
        )
        self._add_field(
            form,
            texts.LABEL_PREPROC_LOWEST_INTENSITY,
            self.lowest_intensity,
            texts.PREPROC_NORMALIZATION_TOGGLE_TOOLTIP,
        )

        self.highest_intensity = QDoubleSpinBox()
        self.highest_intensity.setObjectName(names.PREPROC_HIGHEST_INTENSITY_FIELD)
        self.highest_intensity.setEnabled(defaults.normalization_enabled)
        self.highest_intensity.setRange(0.0, 100000.0)
        self.highest_intensity.setSingleStep(10.0)
        self.highest_intensity.setDecimals(1)
        self.highest_intensity.setValue(defaults.highest_intensity)
        install_reset_context_menu(
            self.highest_intensity, defaults.highest_intensity, self.highest_intensity.setValue
        )
        self.highest_intensity.valueChanged.connect(
            lambda val: self.param_changed.emit("highest_intensity", val)
        )
        self._add_field(form, texts.LABEL_PREPROC_HIGHEST_INTENSITY, self.highest_intensity)

        self.suggest_window_btn = QPushButton(texts.PREPROC_SUGGEST_WINDOW)
        self.suggest_window_btn.setObjectName(names.PREPROC_SUGGEST_WINDOW)
        self.suggest_window_btn.setToolTip(texts.PREPROC_SUGGEST_WINDOW_TOOLTIP)
        self.suggest_window_btn.setEnabled(defaults.normalization_enabled)
        self.suggest_window_btn.clicked.connect(self.suggest_window_clicked.emit)
        form.addRow(self.suggest_window_btn)

        form.addRow(VSeparator())

        # 4. Logarithmic compression
        self.logarithmic_compression_enabled = QCheckBox(texts.LABEL_PREPROC_LOG_COMPRESSION)
        self.logarithmic_compression_enabled.setObjectName(names.PREPROC_LOG_COMPRESSION_CHECKBOX)
        self.logarithmic_compression_enabled.setToolTip(texts.PREPROC_LOGARITHMIC_COMPRESSION_TOOLTIP)
        self.logarithmic_compression_enabled.setChecked(defaults.logarithmic_compression_enabled)
        install_reset_context_menu(
            self.logarithmic_compression_enabled,
            defaults.logarithmic_compression_enabled,
            self.logarithmic_compression_enabled.setChecked,
        )
        self.logarithmic_compression_enabled.toggled.connect(
            lambda checked: self.param_changed.emit("logarithmic_compression_enabled", checked)
        )
        form.addRow(self.logarithmic_compression_enabled)

        form.addRow(VSeparator())

        # 5. Gamma
        gamma_container = QWidget()
        gamma_layout = QHBoxLayout(gamma_container)
        gamma_layout.setContentsMargins(0, 0, 0, 0)
        gamma_layout.setSpacing(8)

        self.gamma_correction_to_apply = FrameSlider(preview=False)
        self.gamma_correction_to_apply.setObjectName(names.PREPROC_GAMMA_FIELD)
        self.gamma_correction_to_apply.setRange(10, 500)
        install_reset_context_menu(
            self.gamma_correction_to_apply,
            int(round(defaults.gamma_correction_to_apply * 100.0)),
            self.gamma_correction_to_apply.setValue,
        )
        with QSignalBlocker(self.gamma_correction_to_apply):
            self.gamma_correction_to_apply.setValue(int(round(defaults.gamma_correction_to_apply * 100.0)))
        self.gamma_correction_to_apply.valueChanged.connect(self._on_gamma_slider_changed)

        self.gamma_value_label = QLabel(f"{defaults.gamma_correction_to_apply:.2f}")
        self.gamma_value_label.setFixedWidth(36)
        self.gamma_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        self.gamma_value_label.setContentsMargins(0, 0, 0, 4)

        gamma_layout.addWidget(self.gamma_correction_to_apply, stretch=1)
        gamma_layout.addWidget(self.gamma_value_label)

        self._add_field(
            form,
            texts.LABEL_PREPROC_GAMMA,
            gamma_container,
            texts.PREPROC_GAMMA_TOOLTIP,
        )

        form.addRow(VSeparator())

        # 6. CLAHE
        self.clahe_enabled = QCheckBox(texts.LABEL_PREPROC_CLAHE)
        self.clahe_enabled.setObjectName(names.PREPROC_CLAHE_CHECKBOX)
        self.clahe_enabled.setToolTip(texts.PREPROC_CLAHE_TOOLTIP)
        self.clahe_enabled.setChecked(defaults.clahe_enabled)
        install_reset_context_menu(self.clahe_enabled, defaults.clahe_enabled, self.clahe_enabled.setChecked)
        self.clahe_enabled.toggled.connect(self._on_clahe_toggled)
        self.clahe_enabled.setEnabled(defaults.normalization_enabled)
        form.addRow(self.clahe_enabled)

        self.clahe_clip = QDoubleSpinBox()
        self.clahe_clip.setObjectName(names.PREPROC_CLAHE_CLIP_FIELD)
        self.clahe_clip.setRange(0.001, 1.0)
        self.clahe_clip.setSingleStep(0.005)
        self.clahe_clip.setDecimals(3)
        self.clahe_clip.setValue(defaults.clahe_clip)
        install_reset_context_menu(self.clahe_clip, defaults.clahe_clip, self.clahe_clip.setValue)
        self.clahe_clip.setEnabled(defaults.clahe_enabled)
        self.clahe_clip.valueChanged.connect(lambda val: self.param_changed.emit("clahe_clip", val))
        self._add_field(
            form,
            texts.LABEL_PREPROC_CLAHE_CLIP,
            self.clahe_clip,
            texts.PREPROC_CLAHE_CLIP_TOOLTIP,
        )

        self.clahe_kernel_xy_um = QDoubleSpinBox()
        self.clahe_kernel_xy_um.setObjectName(names.PREPROC_CLAHE_KERNEL_XY_FIELD)
        self.clahe_kernel_xy_um.setRange(10.0, 2000.0)
        self.clahe_kernel_xy_um.setSingleStep(10.0)
        self.clahe_kernel_xy_um.setDecimals(1)
        self.clahe_kernel_xy_um.setValue(defaults.clahe_kernel_xy_um)
        install_reset_context_menu(
            self.clahe_kernel_xy_um, defaults.clahe_kernel_xy_um, self.clahe_kernel_xy_um.setValue
        )
        self.clahe_kernel_xy_um.setEnabled(defaults.clahe_enabled)
        self.clahe_kernel_xy_um.valueChanged.connect(
            lambda val: self.param_changed.emit("clahe_kernel_xy_um", val)
        )
        self._add_field(
            form,
            texts.LABEL_PREPROC_CLAHE_KERNEL_XY,
            self.clahe_kernel_xy_um,
            texts.PREPROC_CLAHE_KERNEL_TOOLTIP,
        )

        form.addRow(VSeparator())

        self.reset_btn = QPushButton(texts.PREPROC_RESET)
        self.reset_btn.setObjectName(names.PREPROC_RESET)
        self.reset_btn.clicked.connect(lambda: self._on_reset(defaults))
        form.addRow(self.reset_btn)

        self.add_widget(form_widget)

    @staticmethod
    def _add_field(
        form: QFormLayout,
        label_text: str,
        widget: QWidget,
        tooltip: str | None = None,
    ) -> None:
        label = QLabel(label_text)
        if tooltip:
            label.setToolTip(tooltip)
            widget.setToolTip(tooltip)
        form.addRow(label, widget)

    def _on_reset(self, defaults: PreprocessingConfig):
        self.set_preproc_params(defaults)
        self.reset_requested.emit()

    def set_intensity_window(self, low: float, high: float):
        self.lowest_intensity.setValue(low)
        self.highest_intensity.setValue(high)

    def set_lowest_intensity(self, low: float) -> None:
        """Update lowest intensity value in the spinbox without emitting signals."""
        with QSignalBlocker(self.lowest_intensity):
            self.lowest_intensity.setValue(low)

    def set_highest_intensity(self, high: float) -> None:
        """Update highest intensity value in the spinbox without emitting signals."""
        with QSignalBlocker(self.highest_intensity):
            self.highest_intensity.setValue(high)
