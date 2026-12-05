"""Reusable pill-shaped segmented tab selector widget."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)


class SegmentedTabBar(QFrame):
    """Horizontal pill-shaped segmented control for switching between mutually exclusive tabs.

    Each tab is identified by a string key and rendered as an equally sized checkable button
    inside a rounded track container. Styled globally via ``apkit4d.gui.theme.stylesheet``.

    Signals:
        current_changed: Emitted with the newly selected tab key whenever the active tab changes.
    """

    current_changed: Signal = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(3, 3, 3, 3)
        self._layout.setSpacing(2)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.buttonClicked.connect(self._on_button_clicked)

        self._buttons: dict[str, QPushButton] = {}
        self._keys_by_button: dict[QAbstractButton, str] = {}
        self._current_key: str | None = None

    def add_tab(
        self,
        key: str,
        label: str,
        *,
        tooltip: str = "",
        object_name: str | None = None,
    ) -> QPushButton:
        """Append a new tab segment and return its button.

        The first tab added is selected automatically without emitting ``current_changed``.

        Args:
            key: Unique identifier for the tab.
            label: Text displayed inside the tab segment.
            tooltip: Optional hover tooltip text.
            object_name: Optional Qt object name for the tab button.

        Raises:
            ValueError: If ``key`` has already been added.
        """
        if key in self._buttons:
            raise ValueError(f"Duplicate tab key: {key!r}")

        button = QPushButton(label, self)
        button.setFlat(True)
        button.setCheckable(True)
        button.setProperty("segmentedTab", True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if tooltip:
            button.setToolTip(tooltip)
        if object_name:
            button.setObjectName(object_name)

        self._group.addButton(button)
        self._layout.addWidget(button, stretch=1)
        self._buttons[key] = button
        self._keys_by_button[button] = key

        if self._current_key is None:
            with QSignalBlocker(self._group), QSignalBlocker(button):
                button.setChecked(True)
            self._current_key = key

        return button

    def current_key(self) -> str | None:
        """Return the key of the currently selected tab, or None if empty."""
        return self._current_key

    def set_current_key(self, key: str, *, emit_signal: bool = True) -> None:
        """Select the tab matching ``key``.

        Args:
            key: Identifier of the tab to activate.
            emit_signal: When False, suppresses ``current_changed`` emission.

        Raises:
            KeyError: If ``key`` does not match any registered tab.
        """
        if key not in self._buttons:
            raise KeyError(f"Unknown tab key: {key!r}")
        if self._current_key == key:
            return

        button = self._buttons[key]
        with QSignalBlocker(self._group), QSignalBlocker(button):
            button.setChecked(True)
        self._current_key = key
        if emit_signal:
            self.current_changed.emit(key)

    def tab_button(self, key: str) -> QPushButton:
        """Return the ``QPushButton`` for ``key``."""
        return self._buttons[key]

    def tab_keys(self) -> tuple[str, ...]:
        """Return all registered tab keys in insertion order."""
        return tuple(self._buttons.keys())

    def _on_button_clicked(self, button: QAbstractButton) -> None:
        key = self._keys_by_button.get(button)
        if key is None or key == self._current_key:
            return
        self._current_key = key
        self.current_changed.emit(key)
