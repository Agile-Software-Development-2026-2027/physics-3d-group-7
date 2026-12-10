"""
Unit tests for the look of the plots of the histograms.
"""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette

from apkit4d.gui.constants import appearance
from apkit4d.gui.theme import THEME_COLORS, Theme, build_palette, tokens
from apkit4d.gui.theme.colors import mix
from apkit4d.gui.views.histograms.plot_style import style_bars
from apkit4d.gui.views.histograms.preprocessed_intensity_histogram import PreprocessedIntensityHistogram
from apkit4d.gui.views.histograms.roi_intensity_histogram import RoiIntensityHistogram
from apkit4d.gui.views.histograms.seed_response_histogram import SeedResponseHistogram

ColorRole = QPalette.ColorRole
THEMES = pytest.mark.parametrize("theme", [Theme.LIGHT, Theme.DARK], ids=["light", "dark"])
HISTOGRAMS = pytest.mark.parametrize(
    "histogram_class",
    [RoiIntensityHistogram, PreprocessedIntensityHistogram, SeedResponseHistogram],
    ids=["roi", "preprocessed", "seed_response"],
)


@THEMES
@HISTOGRAMS
def test_histograms_have_the_background_and_the_axes_of_the_theme(qtbot, histogram_class, theme) -> None:
    colors = THEME_COLORS[theme]
    palette = build_palette(colors)
    muted = mix(palette.color(ColorRole.Window), palette.color(ColorRole.WindowText), tokens.MUTED_MIX)
    histogram = histogram_class()
    qtbot.addWidget(histogram)

    histogram.apply_theme(colors)

    assert histogram.backgroundBrush().color().name() == colors.raised_base
    for name in ("bottom", "left"):
        axis = histogram.getAxis(name)
        assert axis.pen().color() == muted
        assert axis.textPen().color() == muted


@THEMES
def test_bars_have_the_accent_color_of_the_theme(theme) -> None:
    colors = THEME_COLORS[theme]
    pen, brush = style_bars(colors)
    assert pen.color().name() == colors.highlight
    assert pen.widthF() == appearance.HISTOGRAM_LINE_WIDTH
    assert brush.color().name() == colors.highlight
    assert brush.color().alphaF() == pytest.approx(appearance.HISTOGRAM_FILL_OPACITY, abs=1 / 255)


@THEMES
def test_lines_that_can_be_dragged_have_the_same_look(qtbot, theme) -> None:
    colors = THEME_COLORS[theme]
    roi, seed = RoiIntensityHistogram(), SeedResponseHistogram()
    for histogram in (roi, seed):
        qtbot.addWidget(histogram)
        histogram.apply_theme(colors)

    lines = {
        colors.lowest_bound_hist: roi.lowest_line,
        colors.highest_bound_hist: roi.highest_line,
        colors.threshold_line_hist: seed._lo_g_threshold_line,
    }
    for color, line in lines.items():
        assert line.pen.color().name() == color
        assert line.pen.style() == Qt.PenStyle.DashLine
        assert line.pen.width() == appearance.HISTOGRAM_BOUND_WIDTH
        assert line.hoverPen.width() == appearance.HISTOGRAM_BOUND_HOVER_WIDTH
