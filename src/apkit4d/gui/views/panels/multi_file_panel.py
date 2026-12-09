from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from apkit4d.gui.constants import texts
from apkit4d.gui.theme.stylesheet import make_primary


class MultiFilePanel(QWidget):
    """Show queued recordings, their progress, and the controls for starting a run.

    The list of the recordings is on the left, as wide as the window allows; the controls are in a
    narrow column on the right, so the panel stays low at the bottom of the window.

    The controller supplies the rows and status messages. Export settings are
    shared with the Batch Export section of the right panel.
    """

    def __init__(self) -> None:
        super().__init__()
        self.recordings = QListWidget()
        self.recordings.setToolTip(texts.MULTI_FILE_REORDER_HINT)
        self.status = QLabel()
        self.status.setWordWrap(True)
        queue = QVBoxLayout()
        queue.addWidget(self.recordings, 1)
        queue.addWidget(self.status)
        queue.addWidget(QLabel(texts.MULTI_FILE_EXPORT_HINT))

        self.settings_mode = QComboBox()
        self.settings_mode.addItems([texts.MULTI_FILE_COMMON_SETTINGS, texts.MULTI_FILE_PERSONAL_SETTINGS])
        self.settings_mode.setEnabled(False)
        self.tracking = QCheckBox(texts.MULTI_FILE_TRACKING)
        self.tracking.setChecked(True)
        self.remove = QPushButton(texts.MULTI_FILE_REMOVE)
        self.remove.setEnabled(False)
        self.run = QPushButton(texts.MULTI_FILE_RUN)
        make_primary(self.run)
        self.run.setEnabled(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.remove)
        buttons.addWidget(self.run)
        controls = QVBoxLayout()
        controls.addWidget(QLabel(texts.MULTI_FILE_SETTINGS))
        controls.addWidget(self.settings_mode)
        controls.addWidget(self.tracking)
        controls.addLayout(buttons)
        controls.addStretch()

        # the list takes the width of the window, the controls only the width they need
        layout = QHBoxLayout(self)
        layout.addLayout(queue, 1)
        layout.addLayout(controls)
