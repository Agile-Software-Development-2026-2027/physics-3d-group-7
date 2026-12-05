"""Development entry point shim for ``uv run apkit4d.benchmark``.

Keeps ``benchmarks/`` excluded from shipped wheels while allowing developers to
invoke ``uv run apkit4d.benchmark`` from any directory inside a source checkout.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import click


def _find_benchmarks_root() -> Path | None:
    """Locate a parent directory containing ``benchmarks/runner.py``."""
    search_starts = (Path(__file__).resolve().parent, Path.cwd().resolve())
    for start in search_starts:
        for candidate in (start, *start.parents):
            if (candidate / "benchmarks" / "runner.py").is_file():
                return candidate
    return None


def benchmark_main() -> None:
    """Invoke ``benchmarks.runner:cli`` from a source checkout."""
    root = _find_benchmarks_root()
    if root is None:
        raise click.ClickException(
            "Benchmark tooling is only available from a source checkout containing 'benchmarks/'."
        )

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    runner_mod = importlib.import_module("benchmarks.runner")
    runner_mod.cli()
