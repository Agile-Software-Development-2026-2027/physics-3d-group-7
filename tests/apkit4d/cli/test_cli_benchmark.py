"""Unit tests for the ``apkit4d benchmark`` CLI subcommand."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from apkit4d.cli import cli
from apkit4d.cli.commands import benchmark as benchmark_cmd


def test_apkit4d_benchmark_is_registered() -> None:
    assert "benchmark" in cli.commands


def test_benchmark_forwards_args_to_runner_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_runner_cli = MagicMock()
    monkeypatch.setattr(benchmark_cmd.benchmark_runner, "cli", fake_runner_cli)

    runner = CliRunner()
    result = runner.invoke(cli, ["benchmark", "--suite", "detection", "--synthetic", "small"])

    assert result.exit_code == 0, result.output
    fake_runner_cli.main.assert_called_once()
    call_kwargs = fake_runner_cli.main.call_args.kwargs
    assert call_kwargs["args"] == ["--suite", "detection", "--synthetic", "small"]
    assert call_kwargs["standalone_mode"] is False


def test_benchmark_help_and_estimate_smoke() -> None:
    runner = CliRunner()

    help_res = runner.invoke(cli, ["benchmark", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "benchmark [OPTIONS]" in help_res.output
    assert "--estimate" in help_res.output

    est_res = runner.invoke(cli, ["benchmark", "--synthetic", "small", "--estimate"])
    assert est_res.exit_code == 0, est_res.output
    assert "Complexity class:   S" in est_res.output
