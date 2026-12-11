"""`apkit4d benchmark`: developer benchmarking and scientific-parity CLI subcommand."""

from __future__ import annotations

import click

__all__ = ["benchmark"]


@click.command(
    name="benchmark",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    add_help_option=False,
    help="Run developer performance and scientific-parity benchmarks.",
)
@click.pass_context
def benchmark(ctx: click.Context) -> None:
    """Delegate execution and CLI arguments to ``apkit4d.benchmarks.runner:cli``."""
    from apkit4d.benchmarks import runner as benchmark_runner

    benchmark_runner.cli.main(
        args=list(ctx.args),
        prog_name=ctx.command_path,
        standalone_mode=False,
    )
