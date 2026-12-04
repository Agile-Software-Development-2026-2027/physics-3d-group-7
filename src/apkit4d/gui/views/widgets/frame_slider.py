"""
Slider to choose a frame: a thin groove that fills up with the accent color and a round handle.
"""

from typing import override

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QHideEvent, QMouseEvent, QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import QSlider, QStyle, QWidget

from apkit4d.gui.constants import appearance, texts
from apkit4d.gui.theme import tokens
from apkit4d.gui.theme.colors import mix
from apkit4d.gui.views.widgets.frame_bubble import make_bubble_font, paint_bubble

ColorRole = QPalette.ColorRole


class FrameSlider(QSlider):
    """
    Horizontal slider painted with the colors of the theme.

    Pressing anywhere on the groove jumps to that value, and the value follows the mouse while the
    button is held down. A standard Qt slider would move by a whole page instead.

    While the mouse is over the slider, a marker shows the frame under it and a bubble above the groove
    says its number, counting from 1, as the frame counter does. The bubble is drawn in the room that the
    slider keeps above the groove, so it follows the mouse in every window system.

    Args:
        parent: Qt parent.
        preview: Whether the marker and the bubble follow the mouse. Without them the slider keeps no
            room above the groove, and it can choose values that are not frames.
    """

    # a default of the class, and not only of the instance: Qt can still send events to the widget when Python
    # has already emptied the instance, and the handlers must find a value
    _hover: int | None = None

    def __init__(self, parent: QWidget | None = None, *, preview: bool = True) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._marked_range: tuple[int, int] | None = None
        self._preview = preview
        self.setFixedHeight(self._headroom() + appearance.SLIDER_HEIGHT)
        self.setMouseTracking(preview)  # to follow the mouse also when no button is pressed
        self._hover = None
        self._bubble_font = make_bubble_font(self.font())

    def set_marked_range(self, frame_range: tuple[int, int] | None) -> None:
        self._marked_range = frame_range
        self.update()

    @override
    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)

        palette = self.palette()
        window = palette.color(ColorRole.Window)
        ink = palette.color(ColorRole.WindowText)
        accent = palette.color(ColorRole.Highlight)
        enabled = self.isEnabled()

        pad = appearance.SLIDER_PADDING
        groove = appearance.SLIDER_GROOVE_HEIGHT
        top = self._center_y() - groove / 2
        x = self._position_of(self.value())
        radius = groove / 2

        groove_color = mix(window, ink, tokens.GROOVE_MIX if enabled else tokens.DISABLED_GROOVE_MIX)
        painter.setBrush(groove_color)
        painter.drawRoundedRect(QRectF(pad, top, self.width() - 2 * pad, groove), radius, radius)
        if enabled:
            painter.setBrush(accent)
            painter.drawRoundedRect(QRectF(pad, top, x - pad, groove), radius, radius)

        if self._marked_range is not None and enabled:
            start, end = self._marked_range

            painter.save()
            painter.setPen(QPen(ink, 2))

            for frame in (start, end):
                marker_x = self._position_of(frame)

                painter.drawLine(
                    QPointF(marker_x, top - 8),
                    QPointF(marker_x, top + groove + 8),
                )

            painter.restore()

        if self._hover is not None and enabled:
            self._paint_marker(painter, self._position_of(self._hover), ink)

        ring = accent if enabled else mix(window, ink, tokens.DISABLED_RING_MIX)
        painter.setPen(QPen(ring, appearance.SLIDER_HANDLE_RING))
        painter.setBrush(Qt.GlobalColor.white if enabled else window)
        painter.drawEllipse(
            QPointF(x, self._center_y()),
            appearance.SLIDER_HANDLE_RADIUS,
            appearance.SLIDER_HANDLE_RADIUS,
        )
        if self._hover is not None and enabled:
            tip = QPointF(self._position_of(self._hover), top - appearance.BUBBLE_GAP)
            text = texts.HOVER_FRAME.format(frame=self._hover + 1)
            paint_bubble(painter, palette, self._bubble_font, text, tip, (0, self.width()))

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.isEnabled():
            event.ignore()
            return
        self.setSliderDown(True)
        self.setValue(self._value_at(event.position().x()))
        self._follow(event.position().x())
        event.accept()

    @override
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._follow(event.position().x())
        if self.isSliderDown():
            self.setValue(self._value_at(event.position().x()))
        event.accept()

    @override
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            event.accept()

    @override
    def leaveEvent(self, event: QEvent) -> None:
        self._stop_following()
        super().leaveEvent(event)

    @override
    def hideEvent(self, event: QHideEvent) -> None:
        self._stop_following()
        super().hideEvent(event)

    @override
    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled():
            self._stop_following()
        super().changeEvent(event)

    def _follow(self, x: float) -> None:
        """Show the marker and the bubble for the frame under the horizontal position ``x``."""
        if not self._preview:
            return
        frame = self._value_at(x)
        if frame != self._hover:
            self._hover = frame
            self.update()

    def _stop_following(self) -> None:
        if self._hover is not None:
            self._hover = None
            self.update()

    def _paint_marker(self, painter: QPainter, x: int, ink: QColor) -> None:
        color = QColor(ink)
        color.setAlpha(appearance.HOVER_MARKER_OPACITY)
        painter.setPen(
            QPen(color, appearance.HOVER_MARKER_WIDTH, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        middle = self._center_y()
        half = appearance.HOVER_MARKER_HALF_HEIGHT
        painter.drawLine(QPointF(x, middle - half), QPointF(x, middle + half))

    def _center_y(self) -> float:
        """Vertical position of the middle of the groove, under the room kept for the bubble."""
        return self._headroom() + appearance.SLIDER_HEIGHT / 2

    def _headroom(self) -> int:
        """Room kept above the groove for the bubble, none without the preview."""
        return appearance.SLIDER_HEADROOM if self._preview else 0

    def _span(self) -> int:
        return self.width() - 2 * appearance.SLIDER_PADDING

    def _position_of(self, value: int) -> int:
        """Horizontal position of the center of the handle for ``value``."""
        return (
            QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), value, self._span())
            + appearance.SLIDER_PADDING
        )

    def _value_at(self, x: float) -> int:
        """Value that corresponds to the horizontal position ``x``."""
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), round(x) - appearance.SLIDER_PADDING, self._span()
        )
