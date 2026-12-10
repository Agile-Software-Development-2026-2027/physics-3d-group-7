"""Tests for the pipeline settings dialog."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLabel, QPushButton, QSpinBox

from apkit4d.core import system
from apkit4d.core.gpu import GpuAvailability, GpuInfo, GpuMultiInstancePolicy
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


def test_pipeline_settings_dialog_disables_gpu_when_unavailable(qtbot, monkeypatch) -> None:
    """When CUDA/CuPy is unavailable, GPU engine item and GPU controls are disabled with tooltip."""
    monkeypatch.setattr(pipeline_settings_dialog, "physical_core_count", lambda: 8)
    monkeypatch.setattr(pipeline_settings_dialog, "default_worker_count", lambda: 7)

    unavailable = GpuAvailability(available=False, devices=(), reason="CuPy is not installed.")
    dialog = PipelineSettingsDialog(
        workers=4,
        engine=ExecutionBackend.GPU,
        gpu_availability=unavailable,
    )
    qtbot.addWidget(dialog)

    status_label = dialog.findChild(QLabel, names.PIPELINE_GPU_STATUS_LABEL)
    engine_combo = dialog.findChild(QComboBox, names.PIPELINE_ENGINE_COMBO)
    device_combo = dialog.findChild(QComboBox, names.PIPELINE_GPU_DEVICE_COMBO)
    vram_spin = dialog.findChild(QSpinBox, names.PIPELINE_GPU_VRAM_CAP_SPIN)
    policy_combo = dialog.findChild(QComboBox, names.PIPELINE_GPU_MULTI_INSTANCE_COMBO)

    assert status_label is not None and "CuPy is not installed." in status_label.text()
    assert dialog.engine() == ExecutionBackend.CPU_FAST
    assert engine_combo is not None
    gpu_idx = engine_combo.findData(ExecutionBackend.GPU.value)
    assert gpu_idx >= 0
    model = engine_combo.model()
    assert isinstance(model, QStandardItemModel)
    gpu_item = model.item(gpu_idx)
    assert gpu_item is not None
    assert gpu_item.isEnabled() is False
    assert "CuPy is not installed." in str(gpu_item.data(Qt.ItemDataRole.ToolTipRole))

    assert device_combo is not None and not device_combo.isEnabled()
    assert vram_spin is not None and not vram_spin.isEnabled()
    assert policy_combo is not None and not policy_combo.isEnabled()


def test_pipeline_settings_dialog_gpu_available_controls_and_restore_defaults(qtbot, monkeypatch) -> None:
    """When GPUs are detected, GPU controls are enabled and Restore Defaults resets them."""
    monkeypatch.setattr(pipeline_settings_dialog, "physical_core_count", lambda: 8)
    monkeypatch.setattr(pipeline_settings_dialog, "default_worker_count", lambda: 7)

    gpus = (
        GpuInfo(
            device_id=0,
            name="NVIDIA GeForce RTX 4080",
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=10 * 1024**3,
            compute_capability=(8, 9),
            cuda_runtime_version=13040,
            cuda_driver_version=13040,
            cupy_version="14.2.0",
        ),
        GpuInfo(
            device_id=1,
            name="NVIDIA RTX A4000",
            total_vram_bytes=16 * 1024**3,
            free_vram_bytes=15 * 1024**3,
            compute_capability=(8, 6),
            cuda_runtime_version=13040,
            cuda_driver_version=13040,
            cupy_version="14.2.0",
        ),
    )
    available = GpuAvailability(available=True, devices=gpus, reason=None)

    dialog = PipelineSettingsDialog(
        workers=4,
        engine=ExecutionBackend.GPU,
        gpu_device_id=1,
        gpu_mem_fraction=0.60,
        gpu_multi_instance_policy=GpuMultiInstancePolicy.FALLBACK_CPU,
        gpu_availability=available,
    )
    qtbot.addWidget(dialog)

    status_label = dialog.findChild(QLabel, names.PIPELINE_GPU_STATUS_LABEL)
    device_combo = dialog.findChild(QComboBox, names.PIPELINE_GPU_DEVICE_COMBO)
    vram_spin = dialog.findChild(QSpinBox, names.PIPELINE_GPU_VRAM_CAP_SPIN)
    policy_combo = dialog.findChild(QComboBox, names.PIPELINE_GPU_MULTI_INSTANCE_COMBO)

    assert status_label is not None and "RTX 4080" in status_label.text() and "+1 more" in status_label.text()
    assert device_combo is not None and device_combo.isEnabled() and device_combo.count() == 2
    assert vram_spin is not None and vram_spin.isEnabled()
    assert policy_combo is not None and policy_combo.isEnabled()

    assert dialog.engine() == ExecutionBackend.GPU
    assert dialog.gpu_device_id() == 1
    assert dialog.gpu_mem_fraction() == 0.60
    assert dialog.gpu_multi_instance_policy() == GpuMultiInstancePolicy.FALLBACK_CPU

    buttons = dialog.findChild(QDialogButtonBox, names.PIPELINE_BUTTONS)
    assert buttons is not None
    buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()

    assert dialog.engine() == ExecutionBackend.CPU_FAST
    assert dialog.gpu_device_id() == 0
    assert dialog.gpu_mem_fraction() == 0.75
    assert dialog.gpu_multi_instance_policy() == GpuMultiInstancePolicy.COORDINATE
