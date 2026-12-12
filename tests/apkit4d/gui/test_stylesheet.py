"""
Unit tests for the stylesheet of the whole application.
"""

from pathlib import Path

import platformdirs
import pytest
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionSpinBox,
)

from apkit4d.gui.constants import appearance, names
from apkit4d.gui.theme import tokens
from apkit4d.gui.theme.apply import apply_theme, build_palette
from apkit4d.gui.theme.colors import focus_pen, plain_button_colors, primary_button_colors
from apkit4d.gui.theme.stylesheet import _ARROW_FOLDER, build_stylesheet, make_primary, make_warning
from apkit4d.gui.theme.themes import DARK_COLORS, LIGHT_COLORS, THEME_COLORS, Theme
from apkit4d.gui.views.widgets.accordion import AccordionSection
from apkit4d.gui.views.widgets.color_button import ColorButton
from apkit4d.gui.views.widgets.icon_button import IconButton
from apkit4d.gui.views.widgets.icons import Icon
from apkit4d.gui.views.widgets.number_stepper import NumberStepper
from apkit4d.gui.views.widgets.scroll_area import ModernScrollArea
from tests.apkit4d.gui.helper import painted_color

THEMES = pytest.mark.parametrize("theme", [Theme.LIGHT, Theme.DARK], ids=["light", "dark"])


def _css(color: QColor) -> str:
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()})"


def test_icon_cache_is_in_the_current_users_cache_directory() -> None:
    assert Path(platformdirs.user_cache_dir("apkit4d")) / "theme" == _ARROW_FOLDER


@THEMES
def test_buttons_have_the_shades_of_the_playback_bar(theme: Theme) -> None:
    palette = build_palette(THEME_COLORS[theme])
    stylesheet = build_stylesheet(palette, theme)
    for hovered, down in ((False, False), (True, False), (False, True)):
        background, _, _ = plain_button_colors(palette, enabled=True, down=down, hovered=hovered)
        assert _css(background) in stylesheet
    assert f"border-radius: {tokens.BUTTON_RADIUS}px" in stylesheet


@THEMES
def test_drop_down_arrow_is_an_image_of_the_text_color(theme: Theme) -> None:
    colors = THEME_COLORS[theme]
    stylesheet = build_stylesheet(build_palette(colors), theme)
    arrow = Path(stylesheet.split(".QComboBox::down-arrow {")[1].split('url("')[1].split('")')[0])
    assert arrow.exists()
    assert colors.window_text in arrow.read_text(encoding="utf-8")


@THEMES
def test_file_drop_surface_has_a_dashed_border_and_drag_style(theme: Theme) -> None:
    stylesheet = build_stylesheet(build_palette(THEME_COLORS[theme]), theme)
    selector = f"QLabel#{names.CENTER_PLACEHOLDER}"

    assert f"{selector} {{" in stylesheet
    assert "border: 2px dashed" in stylesheet
    assert f'{selector}[dragActive="true"] {{' in stylesheet
    assert f"{selector}:hover {{" not in stylesheet


@THEMES
def test_segmented_tab_bar_rules_exist(theme: Theme) -> None:
    stylesheet = build_stylesheet(build_palette(THEME_COLORS[theme]), theme)
    assert "SegmentedTabBar {" in stylesheet
    assert 'SegmentedTabBar QPushButton[segmentedTab="true"] {' in stylesheet
    assert 'SegmentedTabBar QPushButton[segmentedTab="true"]:checked {' in stylesheet


def test_apply_theme_sets_the_stylesheet(qapp) -> None:
    apply_theme(qapp, Theme.LIGHT)
    assert qapp.styleSheet() == build_stylesheet(build_palette(LIGHT_COLORS), Theme.LIGHT)
    apply_theme(qapp, Theme.DARK)
    assert qapp.styleSheet() == build_stylesheet(build_palette(DARK_COLORS), Theme.DARK)


def test_standard_controls_have_the_height_of_the_token(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    button, color_button, combo = QPushButton("Accept"), ColorButton("Color"), QComboBox()
    for widget in (button, color_button, combo):
        qtbot.addWidget(widget)
        widget.show()
        assert widget.sizeHint().height() == tokens.CONTROL_HEIGHT


def test_number_fields_have_the_frame_of_the_fields(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    for field in (QSpinBox(), QDoubleSpinBox()):
        qtbot.addWidget(field)
        field.show()
        assert field.height() == tokens.CONTROL_HEIGHT
        assert painted_color(field, field.width() // 2, 3) == DARK_COLORS.button  # above the number


def test_number_fields_have_minus_on_the_left_and_plus_on_the_right(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    field = QSpinBox()
    field.setRange(0, 99999)
    field.setValue(5)
    qtbot.addWidget(field)
    field.resize(field.minimumSizeHint())
    field.show()
    option = QStyleOptionSpinBox()
    field.initStyleOption(option)

    def button(control: QStyle.SubControl) -> QRect:
        return field.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, field)

    minus, plus = button(QStyle.SubControl.SC_SpinBoxDown), button(QStyle.SubControl.SC_SpinBoxUp)
    assert (
        minus.size() == plus.size() == QSize(appearance.STEPPER_BUTTON_SIZE, appearance.STEPPER_BUTTON_SIZE)
    )
    assert minus.right() < field.width() // 2 < plus.left()
    text = field.lineEdit().geometry()  # even at the smallest width, the number is between the buttons
    assert minus.right() < text.left() and text.right() < plus.left() + 1
    assert field.alignment() == Qt.AlignmentFlag.AlignCenter

    qtbot.mouseClick(field, Qt.MouseButton.LeftButton, pos=minus.center())
    assert field.value() == 4
    qtbot.mouseClick(field, Qt.MouseButton.LeftButton, pos=plus.center())
    assert field.value() == 5


def test_number_stepper_keeps_its_own_frame(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    stepper = NumberStepper(width=148, decimals=0, step=1)
    qtbot.addWidget(stepper)
    stepper.show()
    inner = stepper.findChild(QDoubleSpinBox)
    # the rule of the number fields skips the field inside: no border of its own between - and the number
    assert painted_color(stepper, inner.x(), stepper.height() // 2) == DARK_COLORS.button


@THEMES
def test_primary_button_has_the_colors_of_the_play_button(qapp, qtbot, theme: Theme) -> None:
    apply_theme(qapp, theme)
    palette = build_palette(THEME_COLORS[theme])
    plain, primary, disabled = QPushButton("Reset"), QPushButton("Export"), QPushButton("Run")
    make_primary(primary)
    make_primary(disabled)
    disabled.setEnabled(False)
    for button in (plain, primary, disabled):
        qtbot.addWidget(button)
        button.resize(160, tokens.CONTROL_HEIGHT)
        button.show()

    def background(button: QPushButton) -> str:
        return painted_color(button, button.width() // 2, 3)  # above the text

    def colors(**state: bool) -> QColor:
        return primary_button_colors(palette, **state)[0]

    assert background(plain) == THEME_COLORS[theme].button
    assert background(primary) == colors(enabled=True, down=False, hovered=False).name()
    assert background(disabled) == colors(enabled=False, down=False, hovered=False).name()


@THEMES
def test_warning_text_has_the_danger_color_of_the_theme(qapp, qtbot, theme: Theme) -> None:
    apply_theme(qapp, theme)
    plain, warning = QLabel("Status"), QLabel("Normalize the volume")
    make_warning(warning)
    for label in (plain, warning):
        qtbot.addWidget(label)
        label.show()
    # the labels of a section have their own rule, which the warnings must win over
    section, in_section = AccordionSection("Blob detection"), QLabel("Normalize the volume")
    make_warning(in_section)
    section.add_widget(in_section)
    qtbot.addWidget(section)
    section.set_expanded(True, animate=False)
    section.show()

    def ink(label: QLabel) -> str:
        return label.palette().color(label.foregroundRole()).name()

    assert ink(plain) == THEME_COLORS[theme].window_text
    assert ink(warning) == THEME_COLORS[theme].danger
    assert ink(in_section) == THEME_COLORS[theme].danger


def test_primary_button_with_the_focus_has_the_ring_of_the_play_button(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    button = QPushButton("Export")
    make_primary(button)
    qtbot.addWidget(button)
    button.resize(160, tokens.CONTROL_HEIGHT)
    button.show()
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)
    ring = focus_pen(build_palette(DARK_COLORS), primary=True).color().name()
    assert painted_color(button, button.width() // 2, 0) == ring


def test_flat_buttons_and_painted_buttons_are_left_alone(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    flat = QPushButton("Toggle")
    flat.setFlat(True)
    flat.setStyleSheet("QPushButton { padding: 0px; }")  # a button with its own stylesheet, like a header
    painted = IconButton(Icon.PLAY, 44, 22)
    for widget in (flat, painted):
        qtbot.addWidget(widget)
        widget.show()
    assert flat.minimumHeight() == 0
    assert flat.sizeHint().height() < tokens.CONTROL_HEIGHT
    assert painted.size().height() == 44


def test_open_drop_down_list_shows_every_item(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    combo = QComboBox()
    combo.addItems(["None", "Gaussian", "Percentile", "Rolling ball"])
    qtbot.addWidget(combo)
    combo.show()
    combo.showPopup()
    view = combo.view()
    last = view.visualRect(view.model().index(combo.count() - 1, 0))
    assert isinstance(combo.itemDelegate(), QStyledItemDelegate)  # it draws the items with the stylesheet
    assert last.bottom() <= view.viewport().height()  # the border of the list does not hide the last item
    combo.hidePopup()


def test_scroll_bars_are_slim(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    scroll_area = ModernScrollArea()
    scroll_area.setWidget(QLabel("\n".join(["Row"] * 100)))
    qtbot.addWidget(scroll_area)
    scroll_area.resize(200, 100)
    scroll_area.show()
    assert scroll_area.verticalScrollBar().isVisible()
    assert scroll_area.verticalScrollBar().width() == tokens.SPACING


def test_busy_progress_bar_stays_inside_its_round_corners(qapp, qtbot) -> None:
    apply_theme(qapp, Theme.DARK)
    accent = DARK_COLORS.highlight
    bar = QProgressBar()
    bar.setRange(0, 0)  # busy: a bar moves from side to side and wraps around
    qtbot.addWidget(bar)
    bar.resize(300, tokens.CONTROL_HEIGHT)
    bar.show()
    for _ in range(40):  # the moving bar reaches both ends several times
        qtbot.wait(50)
        image = bar.grab().toImage()
        for x in (1, bar.width() - 2):  # outside the round corners of the track
            assert image.pixelColor(x, 1).name() != accent
