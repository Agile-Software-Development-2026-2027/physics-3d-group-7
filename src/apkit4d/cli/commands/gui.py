from pathlib import Path

import click


@click.command(
    help="Open the ApKit4D window. Open .czi recordings or saved results "
    + "(<stem>_blobs_params.json) at startup."
)
@click.argument(
    "file",
    required=False,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--mock",
    is_flag=True,
    default=False,
    help="Launch the GUI with a synthetic mock algae dataset (no CZI file required).",
)
def gui(file: tuple[Path, ...], mock: bool):
    from apkit4d.gui.app import run

    if file and mock:
        raise click.UsageError("Cannot specify both a file and --mock.")
    run(file if len(file) > 1 else next(iter(file), None), mock=mock)
