"""
``apkit4d pipeline``: analyse a recording without the GUI, or link again the blobs of saved results.

The results are written like the Batch export of the app (``<stem>_blobs``, ``<stem>_tracks`` and
``<stem>_blobs_params.json``), so they open in the app with ``apkit4d gui <json>`` or File > Open.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import click

from apkit4d.core.gpu import DEFAULT_VRAM_CAP_FRACTION, GpuMultiInstancePolicy
from apkit4d.core.system import clamp_worker_count, default_worker_count

if TYPE_CHECKING:
    from apkit4d.batching.processor import BatchResult
    from apkit4d.core.models import BatchConfig

__all__ = ["load_saved_params", "pipeline"]


@dataclass
class RecordingWithParams:
    path: pathlib.Path
    params: dict[str, Any]


def load_saved_params(czi: pathlib.Path) -> dict[str, Any]:
    # TODO: Unify the saved parameters path with the gui
    params_file = pathlib.Path("data/app_params.json")
    if not params_file.exists():
        return {}
    try:
        with params_file.open(encoding="utf-8") as file:
            saved_params = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise click.ClickException(f"Cannot load saved parameters: {exc}") from exc
    if not isinstance(saved_params, dict):
        raise click.ClickException("Saved parameters must be a JSON object.")
    stem = czi.stem.replace(" ", "_")
    return saved_params.get(stem, {})


class _PipelineCommand(click.Command):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # Keep the original order of --czi and --json.
        original_args = args.copy()
        # Click returns the arguments left over after parsing the declared options and arguments
        remaining = super().parse_args(ctx, args)
        # Collect option names that take a value, including aliases like --fs.
        options_with_values: set[str] = set()
        for param in self.params:
            if isinstance(param, click.Option) and not param.is_flag:
                options_with_values.update(param.opts)
        order = []
        index = 0
        while index < len(original_args):
            token = original_args[index]
            if token == "--":
                break
            name, equals, _ = token.partition("=")
            if name in {"--czi", "--json"}:
                order.append(name)
            if name in options_with_values and not equals:
                # Skip both the option and its separate value, e.g. --workers 4
                index += 2
            else:
                index += 1
        ctx.params["input_order"] = order
        return remaining


@click.command(
    cls=_PipelineCommand,
    help="Analyse one or more CZI recordings without the GUI. Multiple recordings use shared "
    + "parameters (or defaults) and each gets its own output folder. Use --czi FILE followed "
    + "by an optional --json SETTINGS to assign parameters to individual recordings. "
    + "A single positional FILE may also be a saved-results JSON to link its blobs again. "
    + "The results are written like the Batch export of the app, "
    + "so they open with `apkit4d gui <json>`.",
)
@click.argument(
    "file",
    nargs=-1,
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
)
@click.option(
    "--czi",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    help="Recording to process. Repeat for more recordings. Use instead of FILE or --input-dir.",
)
@click.option(
    "--json",
    "recording_json",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Parameters for the preceding --czi. A recording without --json uses defaults.",
)
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    help="Process all CZI recordings directly in this directory, sorted by filename. "
    + "Use this instead of FILE arguments.",
)
@click.option(
    "--params",
    type=click.STRING,
    help="JSON file with the channel, preproc, blob, tracking and roi parameters, like the json of "
    + "saved results. If omitted, multiple recordings use defaults. A single recording "
    + "uses its saved parameters when available.",
)
@click.option(
    "--first-frame",
    "--fs",
    "first_frame",
    type=click.INT,
    help="First frame to process (0-based, inclusive). "
    + "If omitted, the value from the parameters is used, otherwise 0.",
)
@click.option(
    "--last-frame",
    "--ls",
    "last_frame",
    type=click.INT,
    help="Last frame to process (0-based, inclusive). "
    + "If omitted, the value from the parameters is used, otherwise the last frame of the file.",
)
@click.option(
    "--only",
    type=click.Choice(["detection", "linking"]),
    default=None,
    help="Run only one step: detection on a .czi file, or linking on the json of saved results.",
)
@click.option(
    "--workers",
    type=click.INT,
    default=default_worker_count(),
    show_default=True,
    help="Number of parallel processes, capped at physical CPU cores and reduced automatically "
    + "if free RAM is insufficient.",
)
@click.option(
    "--chunk",
    type=click.INT,
    default=10,
    show_default=True,
    help="Number of frames assigned to each task.",
)
@click.option(
    "--format",
    type=click.Choice(["parquet", "csv"]),
    default="parquet",
    show_default=True,
    help="Format of the output tables. Parquet is smaller and faster to read; "
    + "use csv to open the tables in other programs.",
)
@click.option(
    "--engine",
    "--backend",
    "engine",
    type=click.Choice(["auto", "cpu-fast", "cpu-legacy", "gpu"], case_sensitive=False),
    default="cpu-fast",
    show_default=True,
    help="Execution backend for preprocessing, detection, and tracking "
    + "('auto', 'cpu-fast' exact optimized CPU, 'cpu-legacy' reference CPU, or 'gpu').",
)
@click.option(
    "--device",
    type=click.STRING,
    default=None,
    help="Compute device selector ('auto', 'cpu', 'cuda', or 'cuda:<index>', e.g. 'cuda:0'). "
    + "Overrides --engine/--backend when specified.",
)
@click.option(
    "--gpu-mem-fraction",
    type=click.FLOAT,
    default=DEFAULT_VRAM_CAP_FRACTION,
    show_default=True,
    help="Maximum fraction of GPU VRAM (0.0 < value <= 1.0) allowed for CuPy.",
)
@click.option(
    "--gpu-multi-instance",
    type=click.Choice(
        [GpuMultiInstancePolicy.COORDINATE.value, GpuMultiInstancePolicy.FALLBACK_CPU.value],
        case_sensitive=False,
    ),
    default=GpuMultiInstancePolicy.COORDINATE.value,
    show_default=True,
    help="Policy when multiple apkit4d processes share a GPU ('coordinate' or 'fallback-cpu').",
)
@click.option(
    "--out",
    type=click.Path(exists=False, dir_okay=True, file_okay=False, path_type=pathlib.Path),
    help="Directory where the results of a .czi file are written. It is created if it does not exist. "
    + "If omitted, the directory of the recording.",
)
@click.option(
    "--default-params",
    is_flag=True,
    help="Create params.json with the default pipeline parameters in the current directory, then exit.",
)
@click.option(
    "--params-output",
    type=click.Path(dir_okay=False, path_type=pathlib.Path),
    help="Output file for --default-params. Defaults to params.json.",
)
def pipeline(
    file: tuple[pathlib.Path, ...],
    czi: tuple[pathlib.Path, ...],
    recording_json: tuple[str, ...],
    input_order: list[str],
    input_dir: pathlib.Path | None,
    params: str | None,
    first_frame: int | None,
    last_frame: int | None,
    only: str | None,
    workers: int,
    chunk: int,
    format: str,
    engine: str,
    device: str | None,
    gpu_mem_fraction: float,
    gpu_multi_instance: str,
    out: pathlib.Path | None,
    default_params: bool,
    params_output: pathlib.Path | None,
) -> None:
    """Run detection and linking from the command line."""
    if params_output is not None and not default_params:
        raise click.UsageError("--params-output requires --default-params.")
    if default_params:
        from apkit4d.core.models import DetectionConfig, PreprocessingConfig, TrackingConfig

        defaults = {
            "channel": 0,
            "first_frame": 0,
            "last_frame": None,
            "roi": None,
            "preproc": PreprocessingConfig().model_dump(mode="json"),
            "blob": DetectionConfig().model_dump(mode="json"),
            "tracking": TrackingConfig().model_dump(mode="json"),
        }
        path = params_output or pathlib.Path("params.json")
        try:
            with path.open("x", encoding="utf-8") as file_handle:
                json.dump(defaults, file_handle, indent=2)
                file_handle.write("\n")
        except OSError as exc:
            raise click.ClickException(f"Cannot create {path}: {exc.strerror}") from exc
        click.echo(f"Created params at: {path.resolve()}")
        return

    from apkit4d.core.models import BatchConfig

    resolved_engine, gpu_device_id = _resolve_device_and_backend(engine, device)
    if not (0.0 < gpu_mem_fraction <= 1.0):
        raise click.BadParameter("Must be in (0.0, 1.0].", param_hint="--gpu-mem-fraction")
    gpu_policy = GpuMultiInstancePolicy(gpu_multi_instance.lower())

    try:
        resolved_engine.to_cpu_backend()
    except (NotImplementedError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if workers < 1:
        raise click.BadParameter("Must be at least 1.", param_hint="--workers")
    workers = clamp_worker_count(workers)
    if chunk < 1:
        raise click.BadParameter("Must be at least 1.", param_hint="--chunk")
    if first_frame is not None and first_frame < 0:
        raise click.BadParameter("Must be non-negative.", param_hint="--first-frame")
    if last_frame is not None and last_frame < 0:
        raise click.BadParameter("Must be non-negative.", param_hint="--last-frame")

    batch_config = BatchConfig(
        workers=workers,
        chunk_size=chunk,
        output_format=format,
        backend=resolved_engine,
        gpu_device_id=gpu_device_id,
        gpu_mem_fraction=gpu_mem_fraction,
        gpu_multi_instance_policy=gpu_policy,
    )

    if czi or recording_json:
        if file or input_dir is not None or params is not None:
            raise click.UsageError("Use --czi and --json separately from FILE, --input-dir and --params.")
        if only == "linking" or any(path.suffix.lower() != ".czi" for path in czi):
            raise click.UsageError("--czi requires CZI recordings for detection or full analysis.")

        recordings = _pair_recording_parameters(czi, recording_json, input_order)
        _process_recordings(recordings, first_frame, last_frame, batch_config, out, only == "detection")
        return
    if input_dir is not None:
        if file:
            raise click.UsageError("Specify FILE arguments or --input-dir, not both.")
        try:
            file = tuple(
                sorted(
                    path for path in input_dir.iterdir() if path.suffix.lower() == ".czi" and path.is_file()
                )
            )
        except OSError as exc:
            raise click.ClickException(f"Cannot read input directory {input_dir}: {exc}") from exc
        if not file:
            raise click.UsageError(f"No CZI recordings found in {input_dir}.")
    elif not file:
        raise click.UsageError("Specify at least one FILE or use --input-dir.")

    if input_dir is not None or len(file) > 1:
        if only == "linking" or any(path.suffix.lower() != ".czi" for path in file):
            raise click.UsageError("Multiple inputs must be CZI recordings for detection or full analysis.")
        entry = _read_params(params) if params is not None else {}
        if not isinstance(entry, dict):
            raise click.ClickException("Parameters must be a JSON object.")
        recordings = [RecordingWithParams(path=path, params=entry) for path in file]
        _process_recordings(recordings, first_frame, last_frame, batch_config, out, only == "detection")
        return

    recording = file[0]
    is_saved_results = recording.suffix.lower() == ".json"
    if is_saved_results and only == "detection":
        raise click.UsageError("Detection needs the recording: give the .czi file, not the saved results.")
    if not is_saved_results and only == "linking":
        raise click.UsageError("Linking needs detected blobs: give the json of saved results, not the .czi.")

    if params is not None:
        entry = _read_params(params)
    else:
        entry = {} if is_saved_results else load_saved_params(recording)
    if not isinstance(entry, dict):
        raise click.ClickException("Parameters must be a JSON object.")

    if is_saved_results:
        _link(recording, entry, format, backend=resolved_engine)
        return

    result = _detect(recording, entry, first_frame, last_frame, batch_config, out)
    if only != "detection":
        _link(result.params_path, entry, format, backend=resolved_engine)


def _resolve_device_and_backend(engine: str, device: str | None) -> tuple[Any, int]:
    """Resolve CLI ``--engine``/``--backend`` and ``--device`` options into ``(ExecutionBackend, gpu_id)``."""
    from apkit4d.core.models import ExecutionBackend

    base_engine = ExecutionBackend(engine.lower())
    if device is None:
        return base_engine, 0

    normalized = device.strip().lower()
    if normalized == "cpu":
        resolved = (
            ExecutionBackend.CPU_LEGACY
            if base_engine == ExecutionBackend.CPU_LEGACY
            else ExecutionBackend.CPU_FAST
        )
        return resolved, 0
    if normalized == "auto":
        return ExecutionBackend.AUTO, 0
    if normalized in {"cuda", "gpu"}:
        return ExecutionBackend.GPU, 0
    if normalized.startswith(("cuda:", "gpu:")):
        _, _, idx_str = normalized.partition(":")
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise click.BadParameter(
                f"Invalid CUDA device index in '{device}'; expected e.g. 'cuda:0'.",
                param_hint="--device",
            ) from exc
        if idx < 0:
            raise click.BadParameter(
                f"CUDA device index must be non-negative; got '{device}'.",
                param_hint="--device",
            )
        return ExecutionBackend.GPU, idx

    raise click.BadParameter(
        f"Unsupported device '{device}'; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'.",
        param_hint="--device",
    )


def _pair_recording_parameters(
    recordings: tuple[pathlib.Path, ...], params_paths: tuple[str, ...], input_order: list[str]
) -> list[RecordingWithParams]:
    pairs: list[RecordingWithParams] = []
    recording_index = 0
    params_index = 0
    can_assign = False
    for option in input_order:
        if option == "--czi":
            pairs.append(RecordingWithParams(path=recordings[recording_index], params={}))
            recording_index += 1
            can_assign = True
        else:
            if not can_assign:
                raise click.UsageError("Each --json must follow its own --czi.")
            params_path = params_paths[params_index]
            params_index += 1
            entry = _read_params(params_path)
            if not isinstance(entry, dict):
                raise click.ClickException(f"Parameters in {params_path} must be a JSON object.")
            # --json applies to the most recent --czi, which is the last entry in pairs.
            pairs[-1].params = entry
            can_assign = False
    return pairs


def _process_recordings(
    recordings: list[RecordingWithParams],
    first_frame: int | None,
    last_frame: int | None,
    config: BatchConfig,
    out: pathlib.Path | None,
    detection_only: bool,
) -> None:
    """Process each input independently and report failures after the batch.

    Args:
        recordings: Input CZI paths and their parameters in command-line order.
        first_frame: Optional first frame override, zero-based and inclusive.
        last_frame: Optional last frame override, zero-based and inclusive.
        config: Processing and output format settings.
        out: Optional parent directory for recording outputs.
        detection_only: Skip trajectory linking when true.

    Raises:
        click.ClickException: At least one recording failed.
    """
    failed = 0
    for item in recordings:
        recording = item.path.absolute()
        click.echo(f"Processing: {recording}")
        try:
            folder = _create_output_folder(out if out is not None else recording.parent, recording)
            result = _detect(recording, item.params, first_frame, last_frame, config, folder)
            if not detection_only:
                _link(result.params_path, item.params, config.output_format, backend=config.backend)
        except (click.ClickException, OSError, RuntimeError, ValueError) as exc:
            failed += 1
            click.echo(f"Failed to process {recording}: {exc}", err=True)
    if failed:
        raise click.ClickException(f"Processed {len(recordings) - failed} of {len(recordings)} recordings.")
    click.echo(f"Processed {len(recordings)} recordings.")


def _create_output_folder(parent: pathlib.Path, recording: pathlib.Path) -> pathlib.Path:
    """Reserve a fresh directory for one recording's results.

    Args:
        parent: Directory in which to create the result folder.
        recording: Recording whose name supplies the folder prefix.

    Returns:
        The newly created directory.
    """
    from apkit4d.batching.processor import stem_of

    name = f"{stem_of(recording)}-results"
    folder = parent / name
    suffix = 1
    while True:
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            suffix += 1
            folder = parent / f"{name}-{suffix}"
        else:
            return folder


def _read_params(params: str) -> Any:
    try:
        with open(params, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise click.ClickException(f"Cannot load parameters from {params}: {exc}") from exc


def _detect(
    czi: pathlib.Path,
    entry: dict[str, Any],
    first_frame: int | None,
    last_frame: int | None,
    config: BatchConfig,
    out: pathlib.Path | None,
) -> BatchResult:
    """Detect the blobs of ``czi`` and save them like the Batch export of the app."""
    from apkit4d.batching.processor import run_batch
    from apkit4d.core.models import DetectionConfig, PreprocessingConfig
    from apkit4d.core.roi import RegionOfInterest

    # Use frame values from CLI if provided otherwise use JSON values
    # Support legacy t0/t1 keys if first_frame/last_frame are missing
    start = first_frame if first_frame is not None else entry.get("first_frame", entry.get("t0", 0))
    end = last_frame if last_frame is not None else entry.get("last_frame", entry.get("t1"))

    if type(start) is not int or start < 0:
        raise click.ClickException("Invalid starting frame.")

    if end is not None:
        if type(end) is not int or end < 0:
            raise click.ClickException("Invalid ending frame.")
        if start > end:
            raise click.UsageError("--first-frame cannot be greater than --last-frame.")

    try:
        preproc_entry = entry.get("preproc")
        if isinstance(preproc_entry, dict) and preproc_entry.get("bg_mode") == "nessuno":
            preproc_entry = {**preproc_entry, "bg_mode": "None"}
        preproc_params = PreprocessingConfig(**({} if preproc_entry is None else preproc_entry))
        blob_params = DetectionConfig(**(entry.get("blob") or {}))
        roi = RegionOfInterest.from_dict(entry["roi"]) if entry.get("roi") else None
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"Invalid parameters: {exc}") from exc

    result = run_batch(
        czi=czi,
        channel=entry.get("channel", 0),
        config=config,
        preproc_params=preproc_params,
        blob_params=blob_params,
        t0=start,
        t1=end,
        out_dir=out if out is not None else czi.parent,
        roi=roi,
    )

    click.echo("Detection completed.")
    click.echo(f"Detected blobs: {result.num_blobs}")
    click.echo(f"Processed frames: {result.num_frames}")
    click.echo(f"Output: {result.table_path}")
    click.echo(f"Parameters: {result.params_path}")
    return result


def _link(
    params_path: pathlib.Path,
    entry: dict[str, Any],
    fmt: str,
    *,
    backend: Any = "cpu-fast",
) -> None:
    """Link the saved blobs of ``params_path`` into tracks, saved next to them."""
    from apkit4d.batching.export import save_tracks
    from apkit4d.core.models import TrackingConfig
    from apkit4d.io.saved_results import read_saved_results
    from apkit4d.tracking.linker import ParticleLinker
    from apkit4d.tracking.motion import compute_xy_side_um

    try:
        session = read_saved_results(params_path).load_session()
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Cannot read the saved results {params_path}: {exc}") from exc
    try:
        config = TrackingConfig(**entry["tracking"]) if entry.get("tracking") else session.tracking_config
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"Invalid tracking parameters: {exc}") from exc
    config = config or TrackingConfig()

    assert session.blobs is not None  # saved results always come back with their blobs table
    dt_s = (session.metadata or {}).get("info", {}).get("dt_s")
    xy_side_um = compute_xy_side_um(session.metadata)
    result = ParticleLinker(config, backend=backend).link(session.blobs, dt_s=dt_s, xy_side_um=xy_side_um)
    tracks_path = save_tracks(params_path, result.tracks, config, fmt)

    click.echo("Linking completed.")
    click.echo(f"Tracks: {result.metadata.get('num_tracks_retained', 0)}")
    click.echo(f"Output: {tracks_path}")
    click.echo(f"Open the results with: apkit4d gui {params_path}")
