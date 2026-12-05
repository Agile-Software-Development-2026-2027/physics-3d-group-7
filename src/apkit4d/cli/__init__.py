import click

from apkit4d.cli.commands.benchmark import benchmark
from apkit4d.cli.commands.gui import gui
from apkit4d.cli.commands.pipeline import pipeline


@click.group()
def cli():
    pass


main = cli


cli.add_command(benchmark)
cli.add_command(gui)
cli.add_command(pipeline)
