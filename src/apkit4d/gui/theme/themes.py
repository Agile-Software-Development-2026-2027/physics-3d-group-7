"""
The themes of the application and their colors.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Theme(Enum):
    """The looks the application can have."""

    LIGHT = "light"
    DARK = "dark"

    @property
    def opposite(self) -> Theme:
        """The other theme, the one the switch button goes to."""
        return Theme.DARK if self is Theme.LIGHT else Theme.LIGHT


@dataclass(frozen=True)
class ThemeColors:
    """Colors of a theme, as hex strings. Each field feeds one role of the Qt palette."""

    window: str
    window_text: str
    base: str
    alternate_base: str
    raised_base: str
    text: str
    placeholder_text: str
    button: str
    button_text: str
    highlight: str
    highlighted_text: str
    link: str
    tool_tip_base: str
    tool_tip_text: str
    disabled_text: str
    separator: str
    lowest_bound_hist: str
    highest_bound_hist: str
    threshold_line_hist: str
    danger: str


@dataclass(frozen=True)
class StatusColors:
    """Muted status colors for pipeline step execution states."""

    idle_bg: str
    idle_text: str
    pending_bg: str
    pending_text: str
    running_bg: str
    running_text: str
    completed_bg: str
    completed_text: str


DARK_STATUS_COLORS: StatusColors = StatusColors(
    idle_bg="#383b41",
    idle_text="#dcdfe4",
    pending_bg="#1c2838",
    pending_text="#dcdfe4",
    running_bg="#2d2216",
    running_text="#dcdfe4",
    completed_bg="#162e22",
    completed_text="#dcdfe4",
)

LIGHT_STATUS_COLORS: StatusColors = StatusColors(
    idle_bg="#e6e8eb",
    idle_text="#1f2328",
    pending_bg="#f0f7ff",
    pending_text="#1e3a8a",
    running_bg="#fffbeb",
    running_text="#78350f",
    completed_bg="#f0fdf4",
    completed_text="#064e3b",
)

LIGHT_COLORS: ThemeColors = ThemeColors(
    window="#f2f3f5",
    window_text="#1f2328",
    base="#f2f3f5",
    alternate_base="#f6f8fa",
    raised_base="#ededed",
    text="#1f2328",
    placeholder_text="#8b949e",
    button="#e6e8eb",
    button_text="#1f2328",
    highlight="#3b6ea5",
    highlighted_text="#ffffff",
    link="#2a5d9f",
    tool_tip_base="#fbfbfb",
    tool_tip_text="#1f2328",
    disabled_text="#9aa1a9",
    separator="#adadad",
    lowest_bound_hist="#b45309",
    highest_bound_hist="#dc2626",
    threshold_line_hist="#dc2626",
    danger="#dc2626",
)

DARK_COLORS: ThemeColors = ThemeColors(
    window="#1f1f21",
    window_text="#dcdfe4",
    base="#1f1f21",
    alternate_base="#26282c",
    raised_base="#262728",
    text="#dcdfe4",
    placeholder_text="#7d838c",
    button="#383b41",
    button_text="#dcdfe4",
    highlight="#4b7fb8",
    highlighted_text="#ffffff",
    link="#6ea8e0",
    tool_tip_base="#383b41",
    tool_tip_text="#dcdfe4",
    disabled_text="#707680",
    separator="#404040",
    lowest_bound_hist="#e5c07b",
    highest_bound_hist="#e06c75",
    threshold_line_hist="#e06c75",
    danger="#e06c75",
)

THEME_COLORS: dict[Theme, ThemeColors] = {Theme.LIGHT: LIGHT_COLORS, Theme.DARK: DARK_COLORS}
STATUS_THEME_COLORS: dict[Theme, StatusColors] = {
    Theme.LIGHT: LIGHT_STATUS_COLORS,
    Theme.DARK: DARK_STATUS_COLORS,
}
DEFAULT_THEME: Theme = Theme.DARK  # the theme the application starts with
