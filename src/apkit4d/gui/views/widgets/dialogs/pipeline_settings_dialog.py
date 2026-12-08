"""Dialog for configuring pipeline-wide execution settings."""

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

from apkit4d.core.models import ExecutionBackend
from apkit4d.core.system import default_worker_count, physical_core_count
from apkit4d.gui.constants import names, texts
from apkit4d.gui.theme.stylesheet import make_primary
from apkit4d.gui.views.widgets.wheel_guard import install_wheel_guard


class PipelineSettingsDialog(QDialog):
    """Popup dialog for configuring pipeline execution settings such as workers and engine.

    The selectable worker count is bounded to ``[1, max_workers]``, where
    ``max_workers`` defaults to the system's physical core count (excluding
    logical threads).
    """

    def __init__(
        self,
        workers: int,
        parent: QWidget | None = None,
        *,
        max_workers: int | None = None,
        engine: ExecutionBackend = ExecutionBackend.CPU_FAST,
    ) -> None:
        super().__init__(parent)
        self._max_workers = max(1, max_workers) if max_workers is not None else physical_core_count()
        self._default_workers = max(1, min(default_worker_count(), self._max_workers))
        self._default_engine = ExecutionBackend.CPU_FAST

        self.setObjectName(names.PIPELINE_DIALOG)
        self.setWindowTitle(texts.PIPELINE_DIALOG_TITLE)
        self.setMinimumWidth(360)

        layout = QVBoxLayout(self)

        info_label = QLabel(
            texts.PIPELINE_WORKERS_INFO.format(cores=self._max_workers, default=self._default_workers)
        )
        info_label.setObjectName(names.PIPELINE_WORKERS_INFO_LABEL)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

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
        self._engine_combo.addItem(texts.PIPELINE_ENGINE_CPU_FAST, ExecutionBackend.CPU_FAST.value)
        self._engine_combo.addItem(texts.PIPELINE_ENGINE_CPU_LEGACY, ExecutionBackend.CPU_LEGACY.value)
        self._engine_combo.setToolTip(texts.PIPELINE_TOOLTIP_ENGINE)
        engine_idx = self._engine_combo.findData(engine.value)
        self._engine_combo.setCurrentIndex(engine_idx if engine_idx >= 0 else 0)
        self._form.addRow(texts.PIPELINE_ENGINE_LABEL, self._engine_combo)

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

    def _restore_defaults(self) -> None:
        """Reset pipeline settings to system defaults."""
        self._workers_spin.setValue(self._default_workers)
        default_idx = self._engine_combo.findData(self._default_engine.value)
        if default_idx >= 0:
            self._engine_combo.setCurrentIndex(default_idx)

    def workers(self) -> int:
        """Return the selected number of worker processes."""
        return self._workers_spin.value()

    def engine(self) -> ExecutionBackend:
        """Return the selected execution engine."""
        selected = self._engine_combo.currentData()
        if isinstance(selected, str):
            return ExecutionBackend(selected)
        return ExecutionBackend.CPU_FAST
