"""Unit tests for system CPU core and worker count helpers."""

from unittest.mock import MagicMock

import pytest

from apkit4d.core import system


def test_physical_core_count_prefers_physical_over_logical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify physical_core_count uses physical cores, not logical hyperthreads."""
    mock_psutil = MagicMock()
    mock_psutil.cpu_count.side_effect = lambda logical=True: 16 if logical else 8
    monkeypatch.setattr(system, "psutil", mock_psutil)

    assert system.physical_core_count() == 8


def test_physical_core_count_falls_back_when_physical_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify physical_core_count falls back to logical count and os.cpu_count()."""
    mock_psutil = MagicMock()
    mock_psutil.cpu_count.side_effect = lambda logical=True: 6 if logical else None
    monkeypatch.setattr(system, "psutil", mock_psutil)

    assert system.physical_core_count() == 6

    mock_psutil.cpu_count.side_effect = RuntimeError("probe failed")
    monkeypatch.setattr(system.os, "cpu_count", lambda: 4)
    assert system.physical_core_count() == 4

    monkeypatch.setattr(system.os, "cpu_count", lambda: None)
    assert system.physical_core_count() == 1


def test_default_worker_count_leaves_one_core_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default_worker_count returns physical_cores - 1 with a minimum of 1."""
    monkeypatch.setattr(system, "physical_core_count", lambda: 8)
    assert system.default_worker_count() == 7

    monkeypatch.setattr(system, "physical_core_count", lambda: 1)
    assert system.default_worker_count() == 1


def test_clamp_worker_count_bounds_to_physical_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clamp_worker_count enforces [1, physical_core_count()]."""
    monkeypatch.setattr(system, "physical_core_count", lambda: 6)

    assert system.clamp_worker_count(0) == 1
    assert system.clamp_worker_count(-3) == 1
    assert system.clamp_worker_count(4) == 4
    assert system.clamp_worker_count(6) == 6
    assert system.clamp_worker_count(12) == 6
