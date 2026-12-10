"""Install a context-menu action that restores one widget's default value."""

from collections.abc import Callable

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMenu, QWidget

from apkit4d.gui.constants import texts


def install_reset_context_menu[T](
    widget: QWidget,
    default: T,
    reset: Callable[[T], None],
) -> None:
    """
    Add a right-click action to restore ``widget`` to its the value of ``default``.

    This is used through the inspectors and the appearance section wherever resetting
    a form control could be desired.
    """

    def show_reset_menu(position: QPoint) -> None:
        menu = QMenu(widget)
        menu.addAction(texts.BUTTON_RESET_DEFAULTS, lambda: reset(default))
        menu.exec(widget.mapToGlobal(position))

    widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)  # replace existing one
    widget.customContextMenuRequested.connect(show_reset_menu)
