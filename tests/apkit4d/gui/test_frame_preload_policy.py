"""Tests for the frame preloading policy."""

from apkit4d.gui.models.frame_preload_policy import select_preload_frames


def test_select_preload_frames() -> None:
    assert select_preload_frames(0, 100, 5.0, 1, 2.0) == list(range(1, 11))


def test_frame_step() -> None:
    assert select_preload_frames(100, 200, 5.0, 2, 2.0) == list(
        range(102, 121, 2)
    )


def test_fractional_lookahead() -> None:
    assert select_preload_frames(0, 100, 5.0, 1, 0.5) == [1, 2, 3]


def test_end_of_frame_range() -> None:
    assert select_preload_frames(7, 10, 10.0, 1, 2.0) == [8, 9, 10]


def test_step_reaches_last_frame() -> None:
    assert select_preload_frames(5, 10, 5.0, 4, 2.0) == [9, 10]


def test_already_at_last_frame() -> None:
    assert select_preload_frames(10, 10, 5.0, 1, 2.0) == []
