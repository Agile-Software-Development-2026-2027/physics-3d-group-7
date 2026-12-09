"""Tests for the pipeline settings dialog."""

from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLabel, QPushButton, QSpinBox

from apkit4d.core import system
from apkit4d.core.models import ExecutionBackend
from apkit4d.gui.constants import names
from apkit4d.gui.views.widgets.dialogs import pipeline_settings_dialog
from apkit4d.gui.views.widgets.dialogs.pipeline_settings_dialog import PipelineSettingsDialog


def test_pipeline_settings_dialog_caps_at_physical_cores_not_threads(qtbot, monkeypatch) -> None:
    """Spinbox maximum must equal physical core count rather than logical threads."""
    monkeypatch.setattr(pipeline_settings_dialog, "physical_core_count", lambda: 8)
    monkeypatch.setattr(pipeline_settings_dialog, "default_worker_count", lambda: 7)

    dialog = PipelineSettingsDialog(workers=16)
    qtbot.addWidget(dialog)

    spin = dialog.findChild(QSpinBox, names.PIPELINE_WORKERS_SPIN)
    info = dialog.findChild(QLabel, names.PIPELINE_WORKERS_INFO_LABEL)

    assert spin is not None
    assert spin.minimum() == 1
    assert spin.maximum() == 8
    assert spin.value() == 8
    assert dialog.workers() == 8
    assert info is not None
    assert "8" in info.text()
    assert "7" in info.text()


def test_pipeline_settings_dialog_restore_defaults_uses_system_default(qtbot, monkeypatch) -> None:
    """Restore Defaults resets the spinbox to default_worker_count()."""
    monkeypatch.setattr(pipeline_settings_dialog, "physical_core_count", lambda: 10)
    monkeypatch.setattr(pipeline_settings_dialog, "default_worker_count", lambda: 9)

    dialog = PipelineSettingsDialog(workers=3)
    qtbot.addWidget(dialog)

    spin = dialog.findChild(QSpinBox, names.PIPELINE_WORKERS_SPIN)
    assert spin is not None
    assert spin.value() == 3

    buttons = dialog.findChild(QDialogButtonBox, names.PIPELINE_BUTTONS)
    assert buttons is not None
    restore_button = buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults)
    restore_button.click()

    assert dialog.workers() == 9


def test_pipeline_settings_dialog_restore_defaults_ignores_unpatched_system_cap(qtbot, monkeypatch) -> None:
    """Restore Defaults respects the dialog's own max_workers bound rather than re-probing OS cores."""
    monkeypatch.setattr(pipeline_settings_dialog, "physical_core_count", lambda: 10)
    monkeypatch.setattr(pipeline_settings_dialog, "default_worker_count", lambda: 9)
    monkeypatch.setattr(system, "physical_core_count", lambda: 2)

    dialog = PipelineSettingsDialog(workers=3)
    qtbot.addWidget(dialog)

    buttons = dialog.findChild(QDialogButtonBox, names.PIPELINE_BUTTONS)
    assert buttons is not None
    buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()

    assert dialog.workers() == 9


def test_ok_is_the_main_action(qtbot) -> None:
    dialog = PipelineSettingsDialog(workers=2)
    qtbot.addWidget(dialog)
    buttons = dialog.findChild(QDialogButtonBox, names.PIPELINE_BUTTONS)
    primary = [button for button in dialog.findChildren(QPushButton) if button.property("primary")]
    assert primary == [buttons.button(QDialogButtonBox.StandardButton.Ok)]


def test_pipeline_settings_dialog_engine_selector_and_restore_defaults(qtbot, monkeypatch) -> None:
    """Engine combobox exposes CPU Fast / CPU Legacy and Restore Defaults resets to CPU Fast."""
    monkeypatch.setattr(pipeline_settings_dialog, "physical_core_count", lambda: 8)
    monkeypatch.setattr(pipeline_settings_dialog, "default_worker_count", lambda: 7)

    dialog = PipelineSettingsDialog(workers=4, engine=ExecutionBackend.CPU_LEGACY)
    qtbot.addWidget(dialog)

    combo = dialog.findChild(QComboBox, names.PIPELINE_ENGINE_COMBO)
    assert combo is not None
    assert dialog.engine() == ExecutionBackend.CPU_LEGACY

    buttons = dialog.findChild(QDialogButtonBox, names.PIPELINE_BUTTONS)
    assert buttons is not None
    buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()

    assert dialog.engine() == ExecutionBackend.CPU_FAST
    assert dialog.workers() == 7
