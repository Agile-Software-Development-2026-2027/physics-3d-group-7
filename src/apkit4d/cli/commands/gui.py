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
def gui(file: tuple[Path, ...]):
    from apkit4d.gui.app import run

    run(file if len(file) > 1 else next(iter(file), None))
