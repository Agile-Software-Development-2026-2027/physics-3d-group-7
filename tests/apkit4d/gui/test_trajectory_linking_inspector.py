import pytest
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QGroupBox, QPushButton, QSpinBox
from pytestqt.qtbot import QtBot

from apkit4d.core.models import LinkerType, TrackingConfig
from apkit4d.gui.constants import names, texts
from apkit4d.gui.views.stages.trajectory_linking_inspector import (
    LINKER_TAB_BROWNIAN,
    LINKER_TAB_CONAL,
    LINKER_TAB_LAP,
    TrajectoryLinkingInspector,
)
from apkit4d.gui.views.widgets.segmented_tab_bar import SegmentedTabBar


@pytest.fixture
def inspector(qtbot: QtBot) -> TrajectoryLinkingInspector:
    widget = TrajectoryLinkingInspector()
    qtbot.addWidget(widget)
    return widget


def test_widgets_have_expected_object_names(
    inspector: TrajectoryLinkingInspector,
) -> None:
    assert inspector.findChild(QGroupBox, names.TRACKING_INSPECTOR_PARAMETERS_GROUP) is not None
    assert inspector.findChild(QSpinBox, names.TRACKING_INSPECTOR_MIN_LEN) is not None
    assert inspector.findChild(QSpinBox, names.TRACKING_INSPECTOR_MAX_GAP) is not None
    assert inspector.findChild(QDoubleSpinBox, names.TRACKING_INSPECTOR_MAX_SPEED) is not None


def test_default_values(inspector: TrajectoryLinkingInspector) -> None:
    assert inspector._min_len.value() == 5
    assert inspector._max_gap.value() == 3
    assert inspector._max_speed.value() == 250.0


def test_parameter_ranges(inspector: TrajectoryLinkingInspector) -> None:
    assert inspector._min_len.minimum() == 2
    assert inspector._min_len.maximum() == 1000

    assert inspector._max_gap.minimum() == 0
    assert inspector._max_gap.maximum() == 100

    assert inspector._max_speed.minimum() == 0.01
    assert inspector._max_speed.maximum() == 10000.0


def test_values_are_clamped(inspector: TrajectoryLinkingInspector) -> None:
    inspector._min_len.setValue(1)
    assert inspector._min_len.value() == 2

    inspector._max_gap.setValue(101)
    assert inspector._max_gap.value() == 100

    inspector._max_speed.setValue(-1.0)
    assert inspector._max_speed.value() == 0.01


def test_min_len_changed_signal(inspector: TrajectoryLinkingInspector, qtbot: QtBot) -> None:
    with qtbot.waitSignal(inspector.min_len_changed) as blocker:
        inspector._min_len.setValue(6)

    assert blocker.args == [6]


def test_max_gap_changed_signal(inspector: TrajectoryLinkingInspector, qtbot: QtBot) -> None:
    with qtbot.waitSignal(inspector.max_gap_changed) as blocker:
        inspector._max_gap.setValue(4)

    assert blocker.args == [4]


def test_max_speed_changed_signal(inspector: TrajectoryLinkingInspector, qtbot: QtBot) -> None:
    with qtbot.waitSignal(inspector.max_speed_changed) as blocker:
        inspector._max_speed.setValue(300.0)

    assert blocker.args == [300.0]


def test_linker_tabs_and_greedy_widgets_have_expected_object_names(
    inspector: TrajectoryLinkingInspector,
) -> None:
    assert inspector.findChild(SegmentedTabBar, names.TRACKING_INSPECTOR_LINKER_TABS) is not None
    assert inspector.findChild(QPushButton, names.TRACKING_INSPECTOR_TAB_LAP) is not None
    assert inspector.findChild(QPushButton, names.TRACKING_INSPECTOR_TAB_BROWNIAN) is not None
    assert inspector.findChild(QPushButton, names.TRACKING_INSPECTOR_TAB_CONAL) is not None
    assert inspector.findChild(QSpinBox, names.TRACKING_INSPECTOR_GREEDY_MIN_LEN) is not None
    assert inspector.findChild(QCheckBox, names.TRACKING_INSPECTOR_AUTO_RADIUS) is not None
    assert inspector.findChild(QDoubleSpinBox, names.TRACKING_INSPECTOR_MAX_DIST) is not None
    assert inspector.findChild(QDoubleSpinBox, names.TRACKING_INSPECTOR_SIDE_FRACTION) is not None
    assert inspector.findChild(QDoubleSpinBox, names.TRACKING_INSPECTOR_MAX_ANGLE) is not None
    assert inspector.findChild(QDoubleSpinBox, names.TRACKING_INSPECTOR_INNER_FRACTION) is not None


def test_tab_switching_updates_visible_page_and_conal_rows(
    inspector: TrajectoryLinkingInspector, qtbot: QtBot
) -> None:
    inspector.show()
    assert inspector.active_linker_tab == LINKER_TAB_LAP
    assert inspector._stack.currentWidget() is inspector._lap_page

    with qtbot.waitSignal(inspector.linker_type_changed) as blocker:
        inspector._tab_bar.tab_button(LINKER_TAB_BROWNIAN).click()
    assert blocker.args == [LINKER_TAB_BROWNIAN]
    assert inspector._stack.currentWidget() is inspector._greedy_page
    assert not inspector._max_angle.isVisible()
    assert not inspector._inner_fraction.isVisible()

    with qtbot.waitSignal(inspector.linker_type_changed) as blocker:
        inspector._tab_bar.tab_button(LINKER_TAB_CONAL).click()
    assert blocker.args == [LINKER_TAB_CONAL]
    assert inspector._stack.currentWidget() is inspector._greedy_page
    assert inspector._max_angle.isVisible()
    assert inspector._inner_fraction.isVisible()


def test_auto_radius_toggles_distance_and_fraction_controls(
    inspector: TrajectoryLinkingInspector, qtbot: QtBot
) -> None:
    assert inspector._use_auto_radius.text() == ""
    assert inspector._greedy_form.labelForField(inspector._use_auto_radius) is not None
    assert not inspector._use_auto_radius.isChecked()
    assert inspector._max_dist.isEnabled()
    assert not inspector._side_fraction.isEnabled()

    with qtbot.waitSignal(inspector.use_auto_radius_changed) as blocker:
        inspector._use_auto_radius.setChecked(True)
    assert blocker.args == [True]
    assert not inspector._max_dist.isEnabled()
    assert inspector._side_fraction.isEnabled()

    inspector.set_enabled_state(False)
    assert not inspector._tab_bar.isEnabled()
    assert not inspector._max_dist.isEnabled()
    assert not inspector._side_fraction.isEnabled()

    inspector.set_enabled_state(True)
    assert inspector._tab_bar.isEnabled()
    assert not inspector._max_dist.isEnabled()
    assert inspector._side_fraction.isEnabled()


def test_greedy_parameter_signals(inspector: TrajectoryLinkingInspector, qtbot: QtBot) -> None:
    with qtbot.waitSignal(inspector.greedy_min_len_changed) as b1:
        inspector._greedy_min_len.setValue(4)
    assert b1.args == [4]

    with qtbot.waitSignal(inspector.max_dist_changed) as b2:
        inspector._max_dist.setValue(15.5)
    assert b2.args == [15.5]

    with qtbot.waitSignal(inspector.side_fraction_changed) as b3:
        inspector._side_fraction.setValue(0.25)
    assert b3.args == [0.25]

    with qtbot.waitSignal(inspector.max_angle_changed) as b4:
        inspector._max_angle.setValue(45.0)
    assert b4.args == [45.0]

    with qtbot.waitSignal(inspector.inner_fraction_changed) as b5:
        inspector._inner_fraction.setValue(0.20)
    assert b5.args == [0.20]


def test_get_and_set_params_round_trip_for_all_linkers(inspector: TrajectoryLinkingInspector) -> None:
    conal = TrackingConfig(
        linker_type=LinkerType.CONAL,
        min_len=3,
        max_gap=0,
        use_auto_radius=True,
        max_dist_um=18.5,
        side_fraction=0.15,
        max_angle_deg=45.0,
        inner_fraction=0.2,
    )
    inspector.set_params(conal)
    assert inspector.active_linker_tab == LINKER_TAB_CONAL
    assert not inspector._max_dist.isEnabled()
    assert inspector._side_fraction.isEnabled()
    got = inspector.get_params()
    assert got.linker_type == LinkerType.CONAL
    assert got.min_len == 3
    assert got.use_auto_radius is True
    assert got.side_fraction == pytest.approx(0.15)
    assert got.max_angle_deg == pytest.approx(45.0)
    assert got.inner_fraction == pytest.approx(0.2)

    lap = TrackingConfig(linker_type=LinkerType.LAP, min_len=7, max_gap=4, max_speed_um_s=180.0)
    inspector.set_params(lap)
    assert inspector.active_linker_tab == LINKER_TAB_LAP
    got_lap = inspector.get_params()
    assert got_lap.linker_type == LinkerType.LAP
    assert got_lap.min_len == 7
    assert got_lap.max_gap == 4
    assert got_lap.max_speed_um_s == pytest.approx(180.0)


def test_tabs_labels_and_controls_expose_step_tooltips(inspector: TrajectoryLinkingInspector) -> None:
    assert inspector._tab_bar.tab_button(LINKER_TAB_LAP).toolTip() == texts.INSPECTOR_TOOLTIP_TAB_LAP
    assert (
        inspector._tab_bar.tab_button(LINKER_TAB_BROWNIAN).toolTip() == texts.INSPECTOR_TOOLTIP_TAB_BROWNIAN
    )
    assert inspector._tab_bar.tab_button(LINKER_TAB_CONAL).toolTip() == texts.INSPECTOR_TOOLTIP_TAB_CONAL

    assert inspector._reset_button.toolTip() == texts.INSPECTOR_TOOLTIP_RESET_TRACKING

    lap_form = inspector._lap_page.layout()
    assert lap_form is not None
    for widget, expected in (
        (inspector._min_len, texts.INSPECTOR_TOOLTIP_MIN_LEN),
        (inspector._max_gap, texts.INSPECTOR_TOOLTIP_MAX_GAP),
        (inspector._max_speed, texts.INSPECTOR_TOOLTIP_MAX_SPEED),
    ):
        assert widget.toolTip() == expected
        label = lap_form.labelForField(widget)
        assert label is not None
        assert label.toolTip() == expected

    for widget, expected in (
        (inspector._greedy_min_len, texts.INSPECTOR_TOOLTIP_MIN_LEN),
        (inspector._use_auto_radius, texts.INSPECTOR_TOOLTIP_AUTO_RADIUS),
        (inspector._max_dist, texts.INSPECTOR_TOOLTIP_MAX_DIST),
        (inspector._side_fraction, texts.INSPECTOR_TOOLTIP_SIDE_FRACTION),
        (inspector._max_angle, texts.INSPECTOR_TOOLTIP_MAX_ANGLE),
        (inspector._inner_fraction, texts.INSPECTOR_TOOLTIP_INNER_FRACTION),
    ):
        assert widget.toolTip() == expected
        label = inspector._greedy_form.labelForField(widget)
        assert label is not None
        assert label.toolTip() == expected
