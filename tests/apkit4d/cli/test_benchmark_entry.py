"""Unit tests for the ``apkit4d.benchmark`` console entry-point shim."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest

from apkit4d.cli import benchmark_entry


def test_benchmark_main_invokes_runner_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cli = MagicMock()
    monkeypatch.setattr(
        benchmark_entry.importlib,
        "import_module",
        lambda name: SimpleNamespace(cli=fake_cli) if name == "benchmarks.runner" else None,
    )

    benchmark_entry.benchmark_main()
    fake_cli.assert_called_once_with()


def test_benchmark_main_raises_when_benchmarks_dir_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark_entry, "_find_benchmarks_root", lambda: None)

    with pytest.raises(click.ClickException, match="source checkout"):
        benchmark_entry.benchmark_main()
