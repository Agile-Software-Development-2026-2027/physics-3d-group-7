"""
Look of the plots of the histograms, taken from the theme and from the tokens.

The histograms are pyqtgraph plots, which paint themselves: neither the palette nor the stylesheet of
the application reaches them. Every histogram calls these functions in its ``apply_theme``, so that
all the plots have the same look, and the look of the rest of the interface, in every theme.
"""

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPalette, QPen

from apkit4d.gui.constants import appearance
from apkit4d.gui.theme import ThemeColors, build_palette, tokens
from apkit4d.gui.theme.colors import mix

ColorRole = QPalette.ColorRole


def style_plot(plot: pg.PlotWidget, colors: ThemeColors) -> None:
    """
    Paint the background and the axes of ``plot`` with the colors of the theme.

    Args:
        plot: The plot of a histogram.
        colors: Colors of the theme.
    """
    palette = build_palette(colors)
    # secondary text, like the titles of the group boxes: the data stays in the foreground
    muted = mix(palette.color(ColorRole.Window), palette.color(ColorRole.WindowText), tokens.MUTED_MIX)
    plot.setBackground(colors.raised_base)  # the surface of the sections, where the histograms are
    for name in ("bottom", "left"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen(muted, width=1))
        axis.setTextPen(pg.mkPen(muted))


def style_bars(colors: ThemeColors) -> tuple[QPen, QBrush]:
    """
    Pen of the outline and brush of the inside of the bars of a histogram: the accent color of the theme.

    Args:
        colors: Colors of the theme.

    Returns:
        The pen and the brush.
    """
    fill = QColor(colors.highlight)
    fill.setAlphaF(appearance.HISTOGRAM_FILL_OPACITY)
    return pg.mkPen(colors.highlight, width=appearance.HISTOGRAM_LINE_WIDTH), pg.mkBrush(fill)


def style_bound(line: pg.InfiniteLine, color: str) -> None:
    """
    Paint a bound or a threshold that can be dragged: dashed, and thicker while the mouse is over it.

    Args:
        line: The line.
        color: Color of the line, one of the colors of the theme for the histograms.
    """
    line.setPen(pg.mkPen(color, width=appearance.HISTOGRAM_BOUND_WIDTH, style=Qt.PenStyle.DashLine))
    line.setHoverPen(pg.mkPen(color, width=appearance.HISTOGRAM_BOUND_HOVER_WIDTH))
