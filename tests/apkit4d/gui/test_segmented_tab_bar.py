"""Unit tests for the reusable SegmentedTabBar widget."""

import pytest
from pytestqt.qtbot import QtBot

from apkit4d.gui.views.widgets.segmented_tab_bar import SegmentedTabBar


@pytest.fixture
def tab_bar(qtbot: QtBot) -> SegmentedTabBar:
    bar = SegmentedTabBar()
    bar.add_tab("lap", "LAP", tooltip="LAP tooltip", object_name="tab_lap")
    bar.add_tab("brownian", "Brownian", object_name="tab_brownian")
    bar.add_tab("conal", "Conal", object_name="tab_conal")
    qtbot.addWidget(bar)
    return bar


def test_first_tab_is_selected_by_default(tab_bar: SegmentedTabBar) -> None:
    assert tab_bar.tab_keys() == ("lap", "brownian", "conal")
    assert tab_bar.current_key() == "lap"
    assert tab_bar.tab_button("lap").isChecked()
    assert not tab_bar.tab_button("brownian").isChecked()
    assert not tab_bar.tab_button("conal").isChecked()
    assert tab_bar.tab_button("lap").toolTip() == "LAP tooltip"
    assert tab_bar.tab_button("lap").objectName() == "tab_lap"


def test_clicking_tab_updates_selection_and_emits_signal(tab_bar: SegmentedTabBar, qtbot: QtBot) -> None:
    with qtbot.waitSignal(tab_bar.current_changed) as blocker:
        tab_bar.tab_button("conal").click()

    assert blocker.args == ["conal"]
    assert tab_bar.current_key() == "conal"
    assert tab_bar.tab_button("conal").isChecked()
    assert not tab_bar.tab_button("lap").isChecked()


def test_clicking_already_active_tab_does_not_emit(tab_bar: SegmentedTabBar, qtbot: QtBot) -> None:
    emitted: list[str] = []
    tab_bar.current_changed.connect(emitted.append)

    tab_bar.tab_button("lap").click()

    assert emitted == []


def test_set_current_key_respects_emit_signal_flag(tab_bar: SegmentedTabBar) -> None:
    emitted: list[str] = []
    tab_bar.current_changed.connect(emitted.append)

    tab_bar.set_current_key("brownian", emit_signal=False)
    assert tab_bar.current_key() == "brownian"
    assert tab_bar.tab_button("brownian").isChecked()
    assert emitted == []

    tab_bar.set_current_key("conal", emit_signal=True)
    assert tab_bar.current_key() == "conal"
    assert emitted == ["conal"]


def test_duplicate_and_unknown_keys_raise(tab_bar: SegmentedTabBar) -> None:
    with pytest.raises(ValueError, match="Duplicate tab key"):
        tab_bar.add_tab("lap", "Duplicate")

    with pytest.raises(KeyError, match="Unknown tab key"):
        tab_bar.set_current_key("missing")
