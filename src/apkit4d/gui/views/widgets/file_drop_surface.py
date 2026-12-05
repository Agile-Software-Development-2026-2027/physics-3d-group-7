from pathlib import Path
from typing import override

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent
from PySide6.QtWidgets import QLabel

from apkit4d.gui.constants import application, names, texts


class FileDropSurface(QLabel):
    """A drag-and-drop surface used to load files into the app."""

    files_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__(texts.PLACEHOLDER)
        self.setObjectName(names.CENTER_PLACEHOLDER)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setAcceptDrops(True)
        self.setProperty("dragActive", False)

    @override
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self._handle_drag_event(event)

    @override
    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        self._handle_drag_event(event)

    @override
    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_active(False)
        event.accept()

    @override
    def dropEvent(self, event: QDropEvent) -> None:
        paths = self._local_paths(event.mimeData())
        self._set_drag_active(False)
        if not paths:
            event.ignore()
            return
        self.files_dropped.emit(paths)
        event.acceptProposedAction()

    @staticmethod
    def _local_paths(mime_data: QMimeData) -> list[Path]:
        paths = []
        for url in mime_data.urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if (
                    path.suffix.lower() in (application.CZI_SUFFIX, application.JSON_SUFFIX)
                    and path.is_file()
                ):
                    paths.append(path)
        return paths

    def _handle_drag_event(self, event: QDragEnterEvent | QDragMoveEvent) -> None:
        paths = self._local_paths(event.mimeData())
        drag_active = len(paths) > 0
        self._set_drag_active(drag_active)
        if drag_active:
            event.acceptProposedAction()
        else:
            event.ignore()

    def _set_drag_active(self, active: bool) -> None:
        if self.property("dragActive") == active:
            return
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()
