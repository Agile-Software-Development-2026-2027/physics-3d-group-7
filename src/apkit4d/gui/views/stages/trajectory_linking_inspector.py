from typing import override

from PySide6.QtCore import QSignalBlocker, QSize, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from apkit4d.core.models import LinkerType, TrackingConfig
from apkit4d.gui.constants import names, texts
from apkit4d.gui.views.widgets.reset_context_menu import install_reset_context_menu
from apkit4d.gui.views.widgets.segmented_tab_bar import SegmentedTabBar
from apkit4d.gui.views.widgets.wheel_guard import install_wheel_guard

LINKER_TAB_LAP: str = LinkerType.LAP.value
LINKER_TAB_BROWNIAN: str = LinkerType.BROWNIAN.value
LINKER_TAB_CONAL: str = LinkerType.CONAL.value


class _CompactStackedWidget(QStackedWidget):
    """QStackedWidget whose size hint tracks only the currently visible page."""

    @override
    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.sizeHint() if current is not None else super().sizeHint()

    @override
    def minimumSizeHint(self) -> QSize:
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else super().minimumSizeHint()


class TrajectoryLinkingInspector(QWidget):
    """Inspector widget for selecting a linker algorithm and configuring its parameters."""

    linker_type_changed: Signal = Signal(str)
    min_len_changed: Signal = Signal(int)
    max_gap_changed: Signal = Signal(int)
    max_speed_changed: Signal = Signal(float)
    greedy_min_len_changed: Signal = Signal(int)
    use_auto_radius_changed: Signal = Signal(bool)
    max_dist_changed: Signal = Signal(float)
    side_fraction_changed: Signal = Signal(float)
    max_angle_changed: Signal = Signal(float)
    inner_fraction_changed: Signal = Signal(float)
    reset_requested: Signal = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        config = TrackingConfig()
        self._controls_enabled: bool = True

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.setSpacing(10)

        self._tab_bar = SegmentedTabBar(self)
        self._tab_bar.setObjectName(names.TRACKING_INSPECTOR_LINKER_TABS)
        self._tab_bar.add_tab(
            LINKER_TAB_LAP,
            texts.INSPECTOR_TAB_LAP,
            tooltip=texts.INSPECTOR_TOOLTIP_TAB_LAP,
            object_name=names.TRACKING_INSPECTOR_TAB_LAP,
        )
        self._tab_bar.add_tab(
            LINKER_TAB_BROWNIAN,
            texts.INSPECTOR_TAB_BROWNIAN,
            tooltip=texts.INSPECTOR_TOOLTIP_TAB_BROWNIAN,
            object_name=names.TRACKING_INSPECTOR_TAB_BROWNIAN,
        )
        self._tab_bar.add_tab(
            LINKER_TAB_CONAL,
            texts.INSPECTOR_TAB_CONAL,
            tooltip=texts.INSPECTOR_TOOLTIP_TAB_CONAL,
            object_name=names.TRACKING_INSPECTOR_TAB_CONAL,
        )
        self._tab_bar.current_changed.connect(self._on_tab_changed)
        self._main_layout.addWidget(self._tab_bar)

        group = QGroupBox(texts.INSPECTOR_SECTION_TRACKING_PARAMETERS)
        group.setObjectName(names.TRACKING_INSPECTOR_PARAMETERS_GROUP)
        group_layout = QVBoxLayout(group)
        group_layout.setSpacing(10)

        self._stack = _CompactStackedWidget(group)
        self._stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._lap_page = self._build_lap_page(config)
        self._greedy_page = self._build_greedy_page(config)

        self._stack.addWidget(self._lap_page)
        self._stack.addWidget(self._greedy_page)
        group_layout.addWidget(self._stack)

        self._reset_button = QPushButton(texts.INSPECTOR_BUTTON_RESET_TRACKING)
        self._reset_button.setObjectName(names.TRACKING_INSPECTOR_RESET_BUTTON)
        self._reset_button.setToolTip(texts.INSPECTOR_TOOLTIP_RESET_TRACKING)
        self._reset_button.clicked.connect(self.reset_requested.emit)
        group_layout.addWidget(self._reset_button)

        self._main_layout.addWidget(group)
        self._sync_active_page(LINKER_TAB_LAP)
        self._sync_radius_field_states()
        self._wheel_guard = install_wheel_guard(self)

    @staticmethod
    def _add_field(form: QFormLayout, label_text: str, widget: QWidget, tooltip: str) -> None:
        label = QLabel(label_text)
        label.setToolTip(tooltip)
        widget.setToolTip(tooltip)
        form.addRow(label, widget)

    def _build_lap_page(self, config: TrackingConfig) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._min_len = QSpinBox()
        self._min_len.setObjectName(names.TRACKING_INSPECTOR_MIN_LEN)
        self._min_len.setRange(2, 1000)
        self._min_len.setValue(config.min_len)
        install_reset_context_menu(self._min_len, config.min_len, self._min_len.setValue)
        self._min_len.valueChanged.connect(self.min_len_changed.emit)
        self._add_field(form, texts.INSPECTOR_LABEL_MIN_LEN, self._min_len, texts.INSPECTOR_TOOLTIP_MIN_LEN)

        self._max_gap = QSpinBox()
        self._max_gap.setObjectName(names.TRACKING_INSPECTOR_MAX_GAP)
        self._max_gap.setRange(0, 100)
        self._max_gap.setValue(config.max_gap)
        install_reset_context_menu(self._max_gap, config.max_gap, self._max_gap.setValue)
        self._max_gap.valueChanged.connect(self.max_gap_changed.emit)
        self._add_field(form, texts.INSPECTOR_LABEL_MAX_GAP, self._max_gap, texts.INSPECTOR_TOOLTIP_MAX_GAP)

        self._max_speed = QDoubleSpinBox()
        self._max_speed.setObjectName(names.TRACKING_INSPECTOR_MAX_SPEED)
        self._max_speed.setRange(0.01, 10000.0)
        self._max_speed.setDecimals(2)
        self._max_speed.setSingleStep(10.0)
        self._max_speed.setValue(config.max_speed_um_s)
        install_reset_context_menu(self._max_speed, config.max_speed_um_s, self._max_speed.setValue)
        self._max_speed.valueChanged.connect(self.max_speed_changed.emit)
        self._add_field(
            form, texts.INSPECTOR_LABEL_MAX_SPEED, self._max_speed, texts.INSPECTOR_TOOLTIP_MAX_SPEED
        )

        return page

    def _build_greedy_page(self, config: TrackingConfig) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._greedy_form = form

        self._greedy_min_len = QSpinBox()
        self._greedy_min_len.setObjectName(names.TRACKING_INSPECTOR_GREEDY_MIN_LEN)
        self._greedy_min_len.setRange(2, 1000)
        self._greedy_min_len.setValue(2)
        install_reset_context_menu(
            self._greedy_min_len,
            TrackingConfig.default_for(LinkerType.BROWNIAN).min_len,
            self._greedy_min_len.setValue,
        )
        self._greedy_min_len.valueChanged.connect(self.greedy_min_len_changed.emit)
        self._add_field(
            form, texts.INSPECTOR_LABEL_MIN_LEN, self._greedy_min_len, texts.INSPECTOR_TOOLTIP_MIN_LEN
        )

        self._use_auto_radius = QCheckBox()
        self._use_auto_radius.setObjectName(names.TRACKING_INSPECTOR_AUTO_RADIUS)
        self._use_auto_radius.setChecked(False)
        install_reset_context_menu(
            self._use_auto_radius, config.use_auto_radius, self._use_auto_radius.setChecked
        )
        self._use_auto_radius.toggled.connect(self._on_auto_radius_toggled)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_AUTO_RADIUS,
            self._use_auto_radius,
            texts.INSPECTOR_TOOLTIP_AUTO_RADIUS,
        )

        self._max_dist = QDoubleSpinBox()
        self._max_dist.setObjectName(names.TRACKING_INSPECTOR_MAX_DIST)
        self._max_dist.setRange(0.01, 10000.0)
        self._max_dist.setDecimals(2)
        self._max_dist.setSingleStep(1.0)
        self._max_dist.setValue(config.max_dist_um)
        install_reset_context_menu(self._max_dist, config.max_dist_um, self._max_dist.setValue)
        self._max_dist.valueChanged.connect(self.max_dist_changed.emit)
        self._add_field(
            form, texts.INSPECTOR_LABEL_MAX_DIST, self._max_dist, texts.INSPECTOR_TOOLTIP_MAX_DIST
        )

        self._side_fraction = QDoubleSpinBox()
        self._side_fraction.setObjectName(names.TRACKING_INSPECTOR_SIDE_FRACTION)
        self._side_fraction.setRange(0.01, 1.0)
        self._side_fraction.setDecimals(2)
        self._side_fraction.setSingleStep(0.01)
        self._side_fraction.setValue(0.10)
        install_reset_context_menu(self._side_fraction, config.side_fraction, self._side_fraction.setValue)
        self._side_fraction.valueChanged.connect(self.side_fraction_changed.emit)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_SIDE_FRACTION,
            self._side_fraction,
            texts.INSPECTOR_TOOLTIP_SIDE_FRACTION,
        )

        self._max_angle = QDoubleSpinBox()
        self._max_angle.setObjectName(names.TRACKING_INSPECTOR_MAX_ANGLE)
        self._max_angle.setRange(1.0, 180.0)
        self._max_angle.setDecimals(1)
        self._max_angle.setSingleStep(5.0)
        self._max_angle.setValue(60.0)
        install_reset_context_menu(self._max_angle, config.max_angle_deg, self._max_angle.setValue)
        self._max_angle.valueChanged.connect(self.max_angle_changed.emit)
        self._add_field(
            form, texts.INSPECTOR_LABEL_MAX_ANGLE, self._max_angle, texts.INSPECTOR_TOOLTIP_MAX_ANGLE
        )

        self._inner_fraction = QDoubleSpinBox()
        self._inner_fraction.setObjectName(names.TRACKING_INSPECTOR_INNER_FRACTION)
        self._inner_fraction.setRange(0.0, 1.0)
        self._inner_fraction.setDecimals(2)
        self._inner_fraction.setSingleStep(0.01)
        self._inner_fraction.setValue(0.10)
        install_reset_context_menu(self._inner_fraction, config.inner_fraction, self._inner_fraction.setValue)
        self._inner_fraction.valueChanged.connect(self.inner_fraction_changed.emit)
        self._add_field(
            form,
            texts.INSPECTOR_LABEL_INNER_FRACTION,
            self._inner_fraction,
            texts.INSPECTOR_TOOLTIP_INNER_FRACTION,
        )

        return page

    @property
    def active_linker_tab(self) -> str:
        """Return the key of the currently selected linker tab."""
        return self._tab_bar.current_key() or LINKER_TAB_LAP

    def set_active_linker_tab(self, tab_key: str, *, emit_signal: bool = False) -> None:
        """Switch the active linker tab and update the visible parameter page."""
        self._tab_bar.set_current_key(tab_key, emit_signal=emit_signal)
        self._sync_active_page(tab_key)

    def _on_tab_changed(self, tab_key: str) -> None:
        self._sync_active_page(tab_key)
        self.linker_type_changed.emit(tab_key)

    def _sync_active_page(self, tab_key: str) -> None:
        if tab_key == LINKER_TAB_LAP:
            self._stack.setCurrentWidget(self._lap_page)
        else:
            is_conal = tab_key == LINKER_TAB_CONAL
            self._greedy_form.setRowVisible(self._max_angle, is_conal)
            self._greedy_form.setRowVisible(self._inner_fraction, is_conal)
            self._stack.setCurrentWidget(self._greedy_page)
        self._stack.updateGeometry()
        self.updateGeometry()

    def _on_auto_radius_toggled(self, checked: bool) -> None:
        self._sync_radius_field_states()
        self.use_auto_radius_changed.emit(checked)

    def _sync_radius_field_states(self) -> None:
        auto = self._use_auto_radius.isChecked()
        self._max_dist.setEnabled(self._controls_enabled and not auto)
        self._side_fraction.setEnabled(self._controls_enabled and auto)

    def get_params(self) -> TrackingConfig:
        """Read current tracking widget values into a ``TrackingConfig`` instance."""
        linker_type = LinkerType(self.active_linker_tab)
        min_len = self._min_len.value() if linker_type == LinkerType.LAP else self._greedy_min_len.value()
        return TrackingConfig(
            linker_type=linker_type,
            min_len=min_len,
            max_gap=self._max_gap.value(),
            max_speed_um_s=self._max_speed.value(),
            use_auto_radius=self._use_auto_radius.isChecked(),
            max_dist_um=self._max_dist.value(),
            side_fraction=self._side_fraction.value(),
            max_angle_deg=self._max_angle.value(),
            inner_fraction=self._inner_fraction.value(),
        )

    def set_params(self, config: TrackingConfig) -> None:
        """Update tracking parameters without emitting change signals."""
        self.set_active_linker_tab(config.linker_type.value, emit_signal=False)
        with (
            QSignalBlocker(self._min_len),
            QSignalBlocker(self._max_gap),
            QSignalBlocker(self._max_speed),
            QSignalBlocker(self._greedy_min_len),
            QSignalBlocker(self._use_auto_radius),
            QSignalBlocker(self._max_dist),
            QSignalBlocker(self._side_fraction),
            QSignalBlocker(self._max_angle),
            QSignalBlocker(self._inner_fraction),
        ):
            self._min_len.setValue(config.min_len)
            self._max_gap.setValue(config.max_gap)
            self._max_speed.setValue(config.max_speed_um_s)
            self._greedy_min_len.setValue(config.min_len)
            self._use_auto_radius.setChecked(config.use_auto_radius)
            self._max_dist.setValue(config.max_dist_um)
            self._side_fraction.setValue(config.side_fraction)
            self._max_angle.setValue(config.max_angle_deg)
            self._inner_fraction.setValue(config.inner_fraction)
        self._sync_radius_field_states()

    def set_enabled_state(self, enabled: bool) -> None:
        """Enable or disable interactive tracking controls."""
        self._controls_enabled = enabled
        for widget in (
            self._tab_bar,
            self._min_len,
            self._max_gap,
            self._max_speed,
            self._greedy_min_len,
            self._use_auto_radius,
            self._max_angle,
            self._inner_fraction,
            self._reset_button,
        ):
            widget.setEnabled(enabled)
        self._sync_radius_field_states()
