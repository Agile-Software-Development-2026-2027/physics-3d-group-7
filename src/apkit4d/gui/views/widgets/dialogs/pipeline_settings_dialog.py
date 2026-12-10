"""Dialog for configuring pipeline-wide execution settings."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from apkit4d.core.gpu import (
    DEFAULT_VRAM_CAP_FRACTION,
    GpuAvailability,
    GpuMultiInstancePolicy,
    probe_gpu_availability,
)
from apkit4d.core.models import ExecutionBackend
from apkit4d.core.system import default_worker_count, physical_core_count
from apkit4d.gui.constants import names, texts
from apkit4d.gui.theme.stylesheet import make_primary
from apkit4d.gui.views.widgets.wheel_guard import install_wheel_guard

_VRAM_CAP_MIN_PERCENT: int = 10
_VRAM_CAP_MAX_PERCENT: int = 100


class PipelineSettingsDialog(QDialog):
    """Popup dialog for configuring pipeline execution settings.

    Exposes CPU worker count (bounded to ``[1, max_workers]``), compute backend
    selection (Auto, GPU, CPU Fast, CPU Legacy), and GPU runtime settings
    (device selector, VRAM cap percentage, and multi-instance policy).
    """

    def __init__(
        self,
        workers: int,
        parent: QWidget | None = None,
        *,
        max_workers: int | None = None,
        engine: ExecutionBackend = ExecutionBackend.CPU_FAST,
        gpu_device_id: int = 0,
        gpu_mem_fraction: float = DEFAULT_VRAM_CAP_FRACTION,
        gpu_multi_instance_policy: GpuMultiInstancePolicy = GpuMultiInstancePolicy.COORDINATE,
        gpu_availability: GpuAvailability | None = None,
    ) -> None:
        super().__init__(parent)
        self._max_workers = max(1, max_workers) if max_workers is not None else physical_core_count()
        self._default_workers = max(1, min(default_worker_count(), self._max_workers))
        self._default_engine = ExecutionBackend.CPU_FAST
        self._default_gpu_device_id = 0
        self._default_gpu_vram_cap_percent = round(DEFAULT_VRAM_CAP_FRACTION * 100)
        self._default_gpu_policy = GpuMultiInstancePolicy.COORDINATE
        self._gpu_availability = (
            gpu_availability if gpu_availability is not None else probe_gpu_availability()
        )

        self.setObjectName(names.PIPELINE_DIALOG)
        self.setWindowTitle(texts.PIPELINE_DIALOG_TITLE)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)

        info_label = QLabel(
            texts.PIPELINE_WORKERS_INFO.format(cores=self._max_workers, default=self._default_workers)
        )
        info_label.setObjectName(names.PIPELINE_WORKERS_INFO_LABEL)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        gpu_status_text = self._format_gpu_status(self._gpu_availability)
        self._gpu_status_label = QLabel(gpu_status_text)
        self._gpu_status_label.setObjectName(names.PIPELINE_GPU_STATUS_LABEL)
        self._gpu_status_label.setWordWrap(True)
        layout.addWidget(self._gpu_status_label)

        self._form = QFormLayout()
        layout.addLayout(self._form)

        self._workers_spin = QSpinBox()
        self._workers_spin.setObjectName(names.PIPELINE_WORKERS_SPIN)
        self._workers_spin.setRange(1, self._max_workers)
        self._workers_spin.setValue(max(1, min(workers, self._max_workers)))
        self._workers_spin.setToolTip(texts.PIPELINE_TOOLTIP_WORKERS.format(cores=self._max_workers))
        self._form.addRow(texts.PIPELINE_WORKERS_LABEL, self._workers_spin)

        self._engine_combo = QComboBox()
        self._engine_combo.setObjectName(names.PIPELINE_ENGINE_COMBO)
        self._engine_combo.addItem(texts.PIPELINE_ENGINE_AUTO, ExecutionBackend.AUTO.value)
        self._engine_combo.addItem(texts.PIPELINE_ENGINE_GPU, ExecutionBackend.GPU.value)
        self._engine_combo.addItem(texts.PIPELINE_ENGINE_CPU_FAST, ExecutionBackend.CPU_FAST.value)
        self._engine_combo.addItem(texts.PIPELINE_ENGINE_CPU_LEGACY, ExecutionBackend.CPU_LEGACY.value)
        self._engine_combo.setToolTip(texts.PIPELINE_TOOLTIP_ENGINE)
        self._configure_gpu_engine_option()

        effective_engine = (
            self._default_engine
            if engine == ExecutionBackend.GPU and not self._gpu_availability.available
            else engine
        )
        engine_idx = self._engine_combo.findData(effective_engine.value)
        self._engine_combo.setCurrentIndex(engine_idx if engine_idx >= 0 else 0)
        self._form.addRow(texts.PIPELINE_ENGINE_LABEL, self._engine_combo)

        self._gpu_device_combo = QComboBox()
        self._gpu_device_combo.setObjectName(names.PIPELINE_GPU_DEVICE_COMBO)
        if self._gpu_availability.available:
            for dev in self._gpu_availability.devices:
                self._gpu_device_combo.addItem(f"GPU {dev.device_id}: {dev.summary_label()}", dev.device_id)
            dev_idx = self._gpu_device_combo.findData(gpu_device_id)
            self._gpu_device_combo.setCurrentIndex(dev_idx if dev_idx >= 0 else 0)
            self._gpu_device_combo.setToolTip(texts.PIPELINE_TOOLTIP_GPU_DEVICE)
        else:
            self._gpu_device_combo.addItem(texts.PIPELINE_GPU_DEVICE_NONE, 0)
            self._gpu_device_combo.setEnabled(False)
            self._gpu_device_combo.setToolTip(self._gpu_availability.reason or texts.PIPELINE_GPU_DEVICE_NONE)
        self._form.addRow(texts.PIPELINE_GPU_DEVICE_LABEL, self._gpu_device_combo)

        clamped_pct = max(_VRAM_CAP_MIN_PERCENT, min(_VRAM_CAP_MAX_PERCENT, round(gpu_mem_fraction * 100)))
        self._gpu_vram_cap_spin = QSpinBox()
        self._gpu_vram_cap_spin.setObjectName(names.PIPELINE_GPU_VRAM_CAP_SPIN)
        self._gpu_vram_cap_spin.setRange(_VRAM_CAP_MIN_PERCENT, _VRAM_CAP_MAX_PERCENT)
        self._gpu_vram_cap_spin.setSingleStep(5)
        self._gpu_vram_cap_spin.setSuffix(texts.PIPELINE_GPU_VRAM_CAP_SUFFIX)
        self._gpu_vram_cap_spin.setValue(clamped_pct)
        self._gpu_vram_cap_spin.setEnabled(self._gpu_availability.available)
        self._gpu_vram_cap_spin.setToolTip(
            texts.PIPELINE_TOOLTIP_GPU_VRAM_CAP
            if self._gpu_availability.available
            else (self._gpu_availability.reason or texts.PIPELINE_GPU_DEVICE_NONE)
        )
        self._form.addRow(texts.PIPELINE_GPU_VRAM_CAP_LABEL, self._gpu_vram_cap_spin)

        self._gpu_policy_combo = QComboBox()
        self._gpu_policy_combo.setObjectName(names.PIPELINE_GPU_MULTI_INSTANCE_COMBO)
        self._gpu_policy_combo.addItem(
            texts.PIPELINE_GPU_POLICY_COORDINATE, GpuMultiInstancePolicy.COORDINATE.value
        )
        self._gpu_policy_combo.addItem(
            texts.PIPELINE_GPU_POLICY_FALLBACK_CPU, GpuMultiInstancePolicy.FALLBACK_CPU.value
        )
        policy_idx = self._gpu_policy_combo.findData(gpu_multi_instance_policy.value)
        self._gpu_policy_combo.setCurrentIndex(policy_idx if policy_idx >= 0 else 0)
        self._gpu_policy_combo.setEnabled(self._gpu_availability.available)
        self._gpu_policy_combo.setToolTip(
            texts.PIPELINE_TOOLTIP_GPU_MULTI_INSTANCE
            if self._gpu_availability.available
            else (self._gpu_availability.reason or texts.PIPELINE_GPU_DEVICE_NONE)
        )
        self._form.addRow(texts.PIPELINE_GPU_MULTI_INSTANCE_LABEL, self._gpu_policy_combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        buttons.setObjectName(names.PIPELINE_BUTTONS)
        make_primary(buttons.button(QDialogButtonBox.StandardButton.Ok))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            self._restore_defaults
        )
        layout.addWidget(buttons)

        self._wheel_guard = install_wheel_guard(self)

    @staticmethod
    def _format_gpu_status(availability: GpuAvailability) -> str:
        """Build a concise GPU status summary string for the dialog header."""
        if availability.available and availability.devices:
            primary = availability.devices[0].summary_label()
            extra = f" (+{len(availability.devices) - 1} more)" if len(availability.devices) > 1 else ""
            return texts.PIPELINE_GPU_STATUS_AVAILABLE.format(summary=f"{primary}{extra}")
        return texts.PIPELINE_GPU_STATUS_UNAVAILABLE.format(
            reason=availability.reason or texts.PIPELINE_GPU_DEVICE_NONE
        )

    def _configure_gpu_engine_option(self) -> None:
        """Disable the GPU backend entry with an informative tooltip if unavailable."""
        gpu_idx = self._engine_combo.findData(ExecutionBackend.GPU.value)
        if gpu_idx < 0 or self._gpu_availability.available:
            return
        model = self._engine_combo.model()
        if isinstance(model, QStandardItemModel):
            item = model.item(gpu_idx)
            if item is not None:
                item.setEnabled(False)
                item.setData(
                    self._gpu_availability.reason or texts.PIPELINE_GPU_DEVICE_NONE,
                    Qt.ItemDataRole.ToolTipRole,
                )

    def _restore_defaults(self) -> None:
        """Reset pipeline settings to system defaults."""
        self._workers_spin.setValue(self._default_workers)
        default_idx = self._engine_combo.findData(self._default_engine.value)
        if default_idx >= 0:
            self._engine_combo.setCurrentIndex(default_idx)
        dev_idx = self._gpu_device_combo.findData(self._default_gpu_device_id)
        if dev_idx >= 0:
            self._gpu_device_combo.setCurrentIndex(dev_idx)
        self._gpu_vram_cap_spin.setValue(self._default_gpu_vram_cap_percent)
        policy_idx = self._gpu_policy_combo.findData(self._default_gpu_policy.value)
        if policy_idx >= 0:
            self._gpu_policy_combo.setCurrentIndex(policy_idx)

    def workers(self) -> int:
        """Return the selected number of worker processes."""
        return self._workers_spin.value()

    def engine(self) -> ExecutionBackend:
        """Return the selected execution engine."""
        selected = self._engine_combo.currentData()
        if isinstance(selected, str):
            return ExecutionBackend(selected)
        return ExecutionBackend.CPU_FAST

    def gpu_device_id(self) -> int:
        """Return the selected CUDA device index."""
        selected = self._gpu_device_combo.currentData()
        if isinstance(selected, int):
            return selected
        return 0

    def gpu_mem_fraction(self) -> float:
        """Return the selected GPU VRAM cap as a fraction in ``(0.0, 1.0]``."""
        return self._gpu_vram_cap_spin.value() / 100.0

    def gpu_multi_instance_policy(self) -> GpuMultiInstancePolicy:
        """Return the selected multi-instance GPU sharing policy."""
        selected = self._gpu_policy_combo.currentData()
        if isinstance(selected, str):
            return GpuMultiInstancePolicy(selected)
        return GpuMultiInstancePolicy.COORDINATE
