"""
Entry point of the desktop GUI.

The ``gui`` command of the CLI calls ``run``. Nothing in the core imports this package.
"""

import sys
from pathlib import Path

import vtk
from PySide6.QtCore import QtMsgType, qInstallMessageHandler
from PySide6.QtWidgets import QApplication

from apkit4d.gui.controllers.main_controller import MainController
from apkit4d.gui.views.main_window import MainWindow
from apkit4d.visualization.viewport import Viewport

IGNORED_QT_WARNINGS = (
    "QWaylandTextInputv3::disableSurface",
    "QtWaylandClient::QWaylandTextInputv3",
    "AtSpiAdaptor::applicationInterface",
    "This plugin does not support propagateSizeHints()",
    "This plugin supports grabbing the mouse only for popup windows",
)


def _qt_message_handler(_mode: QtMsgType, _context, message: str) -> None:
    if any(ignored in message for ignored in IGNORED_QT_WARNINGS):
        return
    sys.stderr.write(f"{message}\n")


qInstallMessageHandler(_qt_message_handler)

vtk.vtkObject.GlobalWarningDisplayOff()


def _get_application() -> QApplication:
    """Return the running application, or create it. Qt allows only one."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication(sys.argv)


def run(path: Path | tuple[Path, ...] | None = None, *, mock: bool = False) -> int:
    """
    Show the main window and run the Qt event loop until the window is closed.

    Args:
        path: A startup file or an ordered queue of CZI and saved-results JSON files.
        mock: When True, open a synthetic mock recording instead of a file.

    Returns:
        Exit code of the Qt event loop, 0 when the window is closed normally.
    """
    app = _get_application()
    window = MainWindow()
    viewport = Viewport()
    window.set_view(viewport)
    controller = MainController(window, app, window, view=viewport)
    window.show()
    if mock:
        controller.open_mock()
    elif isinstance(path, tuple):
        window.files_selected.emit(list(path))
    elif path is not None and path.suffix.lower() == ".json":
        window.results_opened.emit(path)
    elif path is not None:
        window.open_file(path)
    return app.exec()
