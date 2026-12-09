from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from apkit4d.core.models import DetectionConfig
from apkit4d.gui.constants import names, texts
from apkit4d.gui.theme import DEFAULT_THEME, THEME_COLORS, ThemeColors
from apkit4d.gui.theme.stylesheet import make_primary
from apkit4d.gui.views.widgets.reset_context_menu import install_reset_context_menu
from apkit4d.gui.views.widgets.v_separator import VSeparator
from apkit4d.gui.views.widgets.wheel_guard import install_wheel_guard


class BlobDetectionInspector(QWidget):
    """Inspector widget for configuring 3D blob detection parameters.

    Args:
        parent: Optional parent widget.

    Signals:
        diameter_xy_changed: Emitted when the XY diameter changes.
        diameter_z_changed: Emitted when the Z diameter changes.
        diameter_z_equal_to_xy_toggled: Emitted when the Z equals XY toggle state changes.
        lo_g_changed: Emitted when the Laplacian of Gaussian threshold changes.
        seed_separation_changed: Emitted when the seed separation changes.
        boundary_changed: Emitted when the boundary changes.
        min_volume_changed: Emitted when the minimum volume changes.
        max_volume_changed: Emitted when the maximum volume changes.
        update_on_change_toggled: Emitted when the update-on-change toggle state changes.
        show_segments_toggled: Emitted when the show-segments toggle state changes.
        find_blob_clicked: Emitted when the find blobs button is clicked.
        reset_requested: Emitted when the user requests resetting parameters to defaults.
    """

    diameter_xy_changed: Signal = Signal(float)
    diameter_z_changed: Signal = Signal(float)
    diameter_z_equal_to_xy_toggled: Signal = Signal(bool)
    lo_g_changed: Signal = Signal(float)
    seed_separation_changed: Signal = Signal(float)
    boundary_changed: Signal = Signal(float)
    min_volume_changed: Signal = Signal(float)
    max_volume_changed: Signal = Signal(float)
    update_on_change_toggled: Signal = Signal(bool)
    show_segments_toggled: Signal = Signal(bool)
    find_blob_clicked: Signal = Signal()
    reset_requested: Signal = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.setSpacing(12)

        self._build_detection_parameters_section()
        self.apply_theme(THEME_COLORS[DEFAULT_THEME])
        self._wheel_guard = install_wheel_guard(self)

    @property
    def diameter_xy(self):
        return self._diameter_xy.value()

    @diameter_xy.setter
    def diameter_xy(self, value):
        self._diameter_xy.setValue(value)

    @property
    def diameter_z(self):
        return self._diameter_z.value()

    @diameter_z.setter
    def diameter_z(self, value):
        self._diameter_z.setValue(value)

    @property
    def lo_g_threshold(self):
        return self._lo_g_threshold.value()

    @lo_g_threshold.setter
    def lo_g_threshold(self, value):
        self._lo_g_threshold.setValue(value)

    @property
    def seed_separation(self):
        return self._seed_separation.value()

    @seed_separation.setter
    def seed_separation(self, value):
        self._seed_separation.setValue(value)

    @property
    def boundary(self):
        return self._boundary.value()

    @boundary.setter
    def boundary(self, value):
        self._boundary.setValue(value)

    @property
    def min_volume(self):
        return self._min_volume.value()

    @min_volume.setter
    def min_volume(self, value):
        self._min_volume.setValue(value)

    @property
    def max_volume(self):
        return self._max_volume.value()

    @max_volume.setter
    def max_volume(self, value):
        self._max_volume.setValue(value)

    @property
    def z_equals_xy(self):
        return self._diameter_z_equals_xy.isChecked()

    @z_equals_xy.setter
    def z_equals_xy(self, value):
        self._diameter_z_equals_xy.setChecked(value)

    @property
    def update_on_change(self):
        return self._update_on_change.isChecked()

    @update_on_change.setter
    def update_on_change(self, value):
        self._update_on_change.setChecked(value)

    def _create_double_spinbox(
        self,
        value: float,
        object_name: str,
        minimum: float = 0,
        maximum: float = 1000,
        step: float = 1,
        decimals: int = 2,
    ) -> QDoubleSpinBox:
        spinbox = QDoubleSpinBox()
        spinbox.setObjectName(object_name)
        spinbox.setRange(minimum, maximum)
        spinbox.setSingleStep(step)
        spinbox.setDecimals(decimals)
        spinbox.setValue(value)
        spinbox.setMinimumWidth(100)
        return spinbox

    def _create_section(self, title: str, object_name: str) -> tuple[QGroupBox, QFormLayout]:
        group = QGroupBox(title)
        group.setObjectName(object_name)
        layout = QFormLayout(group)
        layout.setSpacing(10)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return group, layout

    def _build_detection_parameters_section(self):
        defaults = DetectionConfig()
        group, form = self._create_section(
            texts.INSPECTOR_SECTION_DETECTION_PARAMETERS,
            names.DETECTION_INSPECTOR_DETECTION_PARAMETERS_GROUP,
        )

        self._diameter_xy = self._create_double_spinbox(
            1, names.DETECTION_INSPECTOR_DIAMETER_XY, minimum=1, maximum=200
        )
        install_reset_context_menu(self._diameter_xy, defaults.diameter_xy_um, self._diameter_xy.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_DIAMETER_XY,
            self._diameter_xy,
            texts.INSPECTOR_TOOLTIP_DIAMETER_XY,
        )
        self._diameter_xy.valueChanged.connect(self.diameter_xy_changed.emit)

        self._diameter_z = self._create_double_spinbox(
            1, names.DETECTION_INSPECTOR_DIAMETER_Z, minimum=1, maximum=500
        )
        install_reset_context_menu(self._diameter_z, defaults.diameter_z_um, self._diameter_z.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_DIAMETER_Z,
            self._diameter_z,
            texts.INSPECTOR_TOOLTIP_DIAMETER_Z,
        )
        self._diameter_z.valueChanged.connect(self.diameter_z_changed.emit)

        self._diameter_z_equals_xy = QCheckBox()
        self._diameter_z_equals_xy.setObjectName(names.DETECTION_INSPECTOR_DIAMETER_Z_EQUALS_XY)
        install_reset_context_menu(self._diameter_z_equals_xy, False, self._diameter_z_equals_xy.setChecked)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_DIAMETER_Z_EQUALS_XY,
            self._diameter_z_equals_xy,
            texts.INSPECTOR_TOOLTIP_DIAMETER_Z_EQUALS_XY,
        )
        self._diameter_z_equals_xy.toggled.connect(self.diameter_z_equal_to_xy_toggled.emit)
        # the Z field has no meaning while it follows XY
        self._diameter_z_equals_xy.toggled.connect(self._handle_diameter_z_equals_xy_toggle)
        # to keep the value of _diameter_z synched with _diameter_xy
        self._diameter_xy.valueChanged.connect(self._sync_diameter_z)

        self._lo_g_threshold = self._create_double_spinbox(
            0,
            names.DETECTION_INSPECTOR_LOG_THRESHOLD,
            minimum=DetectionConfig.LOG_THRESHOLD_MIN,
            maximum=DetectionConfig.LOG_THRESHOLD_MAX,
            step=0.01,
        )
        install_reset_context_menu(self._lo_g_threshold, defaults.threshold, self._lo_g_threshold.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_LOG_THRESHOLD,
            self._lo_g_threshold,
            texts.INSPECTOR_TOOLTIP_LOG_THRESHOLD,
        )
        self._lo_g_threshold.valueChanged.connect(self.lo_g_changed.emit)

        self._seed_separation = self._create_double_spinbox(
            0.1, names.DETECTION_INSPECTOR_SEED_SEPARATION, minimum=0.1, maximum=3, step=0.05
        )
        install_reset_context_menu(self._seed_separation, defaults.split, self._seed_separation.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_SEED_SEPARATION,
            self._seed_separation,
            texts.INSPECTOR_TOOLTIP_SEED_SEPARATION,
        )
        self._seed_separation.valueChanged.connect(self.seed_separation_changed.emit)

        self._boundary = self._create_double_spinbox(
            0.01, names.DETECTION_INSPECTOR_BOUNDARY, minimum=0.01, maximum=0.99, step=0.05
        )
        install_reset_context_menu(self._boundary, defaults.grow_frac, self._boundary.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_BOUNDARY,
            self._boundary,
            texts.INSPECTOR_TOOLTIP_BOUNDARY,
        )
        self._boundary.valueChanged.connect(self.boundary_changed.emit)

        self._min_volume = self._create_double_spinbox(
            0, names.DETECTION_INSPECTOR_MIN_VOLUME, maximum=10_000_000, step=100
        )
        install_reset_context_menu(self._min_volume, defaults.min_volume_um3, self._min_volume.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_MIN_VOLUME,
            self._min_volume,
            texts.INSPECTOR_TOOLTIP_MIN_VOLUME,
        )
        self._min_volume.valueChanged.connect(self.min_volume_changed.emit)

        self._max_volume = self._create_double_spinbox(
            0,
            names.DETECTION_INSPECTOR_MAX_VOLUME,
            maximum=1_000_000_000,
            step=1000,
        )
        install_reset_context_menu(self._max_volume, defaults.max_volume_um3, self._max_volume.setValue)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_MAX_VOLUME,
            self._max_volume,
            texts.INSPECTOR_TOOLTIP_MAX_VOLUME,
        )
        self._max_volume.valueChanged.connect(self.max_volume_changed.emit)

        form.addRow(VSeparator())

        # execution options
        self._update_on_change = QCheckBox()
        self._update_on_change.setObjectName(names.DETECTION_INSPECTOR_UPDATE_ON_CHANGE)
        install_reset_context_menu(self._update_on_change, False, self._update_on_change.setChecked)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_UPDATE_ON_CHANGE,
            self._update_on_change,
            texts.INSPECTOR_TOOLTIP_UPDATE_ON_CHANGE,
        )
        self._update_on_change.toggled.connect(self.update_on_change_toggled.emit)

        self._update_on_change_info = QLabel(texts.INSPECTOR_CHECKBOX_DISABLED_INFO)
        self._update_on_change_info.setObjectName("blob_detection_inspector_update_on_change_info")
        self._update_on_change_info.setContentsMargins(10, 0, 10, 0)
        self._update_on_change_info.setWordWrap(True)
        self._update_on_change_info.setVisible(False)
        form.addRow(self._update_on_change_info)

        self._show_segments = QCheckBox()
        self._show_segments.setObjectName(names.DETECTION_INSPECTOR_SHOW_SEGMENTS)
        install_reset_context_menu(self._show_segments, False, self._show_segments.setChecked)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_SHOW_SEGMENTS,
            self._show_segments,
            texts.INSPECTOR_TOOLTIP_SHOW_SEGMENTS,
        )
        self._show_segments.toggled.connect(self.show_segments_toggled.emit)

        self._find_blobs_button = QPushButton(texts.INSPECTOR_BUTTON_FIND_BLOBS)
        self._find_blobs_button.setObjectName(names.DETECTION_INSPECTOR_FIND_BLOBS_BUTTON)
        make_primary(self._find_blobs_button)
        self._find_blobs_button.setToolTip(texts.INSPECTOR_TOOLTIP_FIND_BLOBS)
        self._find_blobs_button.clicked.connect(self.find_blob_clicked.emit)
        form.addRow(self._find_blobs_button)

        self._find_blob_button_info = QLabel(texts.INSPECTOR_BUTTON_DISABLED_INFO)
        self._find_blob_button_info.setWordWrap(True)
        self._find_blob_button_info.setContentsMargins(10, 0, 10, 0)
        self._find_blob_button_info.setVisible(False)
        form.addRow(self._find_blob_button_info)

        form.addRow(VSeparator())

        self._detection_status = QLabel(texts.INSPECTOR_STATUS_NO_BLOBS)
        self._detection_status.setObjectName(names.DETECTION_INSPECTOR_DETECTION_STATUS)
        self._detection_status.setWordWrap(True)

        form.addRow(self._detection_status)
        form.addRow(VSeparator())

        self._reset_button = QPushButton(texts.BUTTON_RESET_DEFAULTS)
        self._reset_button.setObjectName(names.DETECTION_INSPECTOR_RESET_BUTTON)
        self._reset_button.clicked.connect(self.reset_requested.emit)
        form.addRow(self._reset_button)

        self._main_layout.addWidget(group)

    @staticmethod
    def _add_field(
        form: QFormLayout,
        label_text: str,
        widget: QWidget,
        tooltip: str,
    ):
        label = QLabel(label_text)
        label.setToolTip(tooltip)
        widget.setToolTip(tooltip)
        form.addRow(label, widget)

    def set_detection_status(self, status: str):
        """Updates the status text displayed in the blob detection status label.

        Args:
            status: The status message string to display to the user.
        """

        self._detection_status.setText(status)

    def _handle_diameter_z_equals_xy_toggle(self, v: bool):
        self._diameter_z.setDisabled(v)
        self._sync_diameter_z()

    def _sync_diameter_z(self):
        if self._diameter_z_equals_xy.isChecked():
            self._diameter_z.setValue(self._diameter_xy.value())

    def disable_find_blob(self, disabled: bool):
        self._find_blobs_button.setDisabled(disabled)
        self._find_blob_button_info.setVisible(disabled)

    def disable_update_on_change(self, disabled: bool):
        self._update_on_change.setDisabled(disabled)
        self._update_on_change_info.setVisible(disabled)

    def get_params(self) -> DetectionConfig:
        """Read current detection widget values into a ``DetectionConfig`` instance."""
        return DetectionConfig(
            diameter_xy_um=self._diameter_xy.value(),
            diameter_z_um=self._diameter_z.value(),
            threshold=self._lo_g_threshold.value(),
            split=self._seed_separation.value(),
            grow_frac=self._boundary.value(),
            min_volume_um3=self._min_volume.value(),
            max_volume_um3=self._max_volume.value(),
        )

    def set_params(self, params: DetectionConfig) -> None:
        """Populate detection parameter widgets from ``params`` with signals blocked."""
        sync_z = self._diameter_z_equals_xy.isChecked() and params.diameter_z_um == params.diameter_xy_um
        with (
            QSignalBlocker(self._diameter_xy),
            QSignalBlocker(self._diameter_z),
            QSignalBlocker(self._diameter_z_equals_xy),
            QSignalBlocker(self._lo_g_threshold),
            QSignalBlocker(self._seed_separation),
            QSignalBlocker(self._boundary),
            QSignalBlocker(self._min_volume),
            QSignalBlocker(self._max_volume),
        ):
            self._diameter_z_equals_xy.setChecked(sync_z)
            self._diameter_z.setDisabled(sync_z)
            self._diameter_xy.setValue(params.diameter_xy_um)
            self._diameter_z.setValue(params.diameter_z_um)
            self._lo_g_threshold.setValue(params.threshold)
            self._seed_separation.setValue(params.split)
            self._boundary.setValue(params.grow_frac)
            self._min_volume.setValue(params.min_volume_um3)
            self._max_volume.setValue(params.max_volume_um3)

    def set_enabled_state(self, enabled: bool) -> None:
        """Enable or disable interactive detection parameter controls."""
        for widget in (
            self._diameter_xy,
            self._diameter_z_equals_xy,
            self._lo_g_threshold,
            self._seed_separation,
            self._boundary,
            self._min_volume,
            self._max_volume,
            self._update_on_change,
            self._show_segments,
            self._find_blobs_button,
            self._reset_button,
        ):
            widget.setEnabled(enabled)
        self._diameter_z.setEnabled(enabled and not self._diameter_z_equals_xy.isChecked())

    def apply_theme(self, colors: ThemeColors) -> None:
        self._update_on_change_info.setStyleSheet(f"color: {colors.danger}")
        self._find_blob_button_info.setStyleSheet(f"color: {colors.danger}")
