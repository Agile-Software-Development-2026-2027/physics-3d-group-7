"""Click CLI entry point and JSON/Markdown scorecard exporter for apkit4d benchmarks.

Usage examples::

    uv run apkit4d benchmark --suite all --synthetic small
    uv run apkit4d benchmark --input path/to/recording.czi --estimate
    uv run apkit4d benchmark --suite detection --input path/to/recording.czi --tag baseline
    uv run apkit4d benchmark --suite tracking --blobs path/to/blobs.parquet
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click

from apkit4d.benchmarks.datasets import SyntheticPreset, WorkloadProfile
from apkit4d.benchmarks.suites import SuiteContext
from apkit4d.benchmarks.suites.bench_batch_pipeline import run_batch_pipeline_suite
from apkit4d.benchmarks.suites.bench_detection import run_detection_suite
from apkit4d.benchmarks.suites.bench_gpu_resilience import run_gpu_resilience_suite
from apkit4d.benchmarks.suites.bench_preprocessing import run_preprocessing_suite
from apkit4d.benchmarks.suites.bench_tracking import run_tracking_suite
from apkit4d.benchmarks.telemetry import BenchmarkCaseResult, DeviceInfo, collect_device_info

logger = logging.getLogger(__name__)

SuiteRunner = Callable[[SuiteContext], list[BenchmarkCaseResult]]

SUITE_REGISTRY: dict[str, SuiteRunner] = {
    "preprocessing": run_preprocessing_suite,
    "detection": run_detection_suite,
    "batch": run_batch_pipeline_suite,
    "tracking": run_tracking_suite,
    "gpu_resilience": run_gpu_resilience_suite,
}

DEFAULT_REPORT_DIR: Path = Path("benchmarks/reports")


def _sanitize_slug(text: str) -> str:
    """Convert a workload name into a safe filename slug."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "workload"


def _format_throughput(extra: dict[str, Any]) -> str:
    """Format size-normalized throughput for the Markdown scorecard."""
    if "mvoxels_per_s" in extra:
        return f"{extra['mvoxels_per_s']:.2f} MVox/s"
    if "detections_per_s" in extra:
        return f"{extra['detections_per_s']:.1f} det/s"
    return "—"


def format_workload_estimate(workload: WorkloadProfile, *, repeats: int, max_frames: int) -> str:
    """Format a human-readable complexity and resource estimate for ``--estimate``."""
    lines = [
        f"Workload:           {workload.label}",
        f"Source kind:        {workload.source_kind}",
        f"Complexity class:   {workload.complexity_class.value}",
        f"Voxel spacing (um): {workload.voxel_um} (anisotropy={workload.anisotropy_ratio:.2f}x)",
        f"Frame interval (s): {workload.dt_s}",
    ]
    if workload.shape_tzyx is not None and workload.voxels_per_frame is not None:
        mvox = workload.voxels_per_frame / 1e6
        lines.append(f"Shape (T,Z,Y,X):    {workload.shape_tzyx} ({mvox:.2f} MVox/frame)")
    if workload.estimated_frame_ram_mb is not None:
        lines.append(f"Est. frame RAM:     ~{workload.estimated_frame_ram_mb:.1f} MB working buffers")
    if workload.n_detections is not None:
        lines.append(
            f"Detections table:   {workload.n_detections} blobs across "
            f"{workload.n_blob_frames} frames ({workload.blobs_per_frame:.1f} blobs/frame)"
        )
    lines.append(f"Execution defaults: repeats={repeats}, max_frames={max_frames}")
    return "\n".join(lines)


def run_benchmarks(
    *,
    suite: str = "all",
    input_czi: Path | str | None = None,
    input_blobs: Path | str | None = None,
    synthetic: SyntheticPreset | str | None = None,
    backends: tuple[str, ...] = ("cpu_ref",),
    warmup: int = 1,
    repeats: int | None = None,
    max_frames: int | None = None,
) -> tuple[DeviceInfo, WorkloadProfile, list[BenchmarkCaseResult]]:
    """Execute one or all benchmark suites for a custom file or synthetic workload.

    Args:
        suite: Suite name in ``SUITE_REGISTRY`` or ``"all"``.
        input_czi: Optional path to a custom ``.czi`` recording.
        input_blobs: Optional path to a custom ``.parquet`` or ``.csv`` blobs table.
        synthetic: Synthetic size preset (``small``, ``medium``, ``large``). Defaults to
            ``small`` when neither ``input_czi`` nor ``input_blobs`` is specified.
        backends: Ordered backend identifiers (e.g. ``("cpu_ref", "cpu_opt")``).
        warmup: Warmup iterations per case.
        repeats: Timed iterations per case (``None`` uses the workload estimate default).
        max_frames: Frame limit for multi-frame/tracking suites (``None`` uses estimate default).

    Returns:
        Tuple of ``(device_info, workload, results)``.

    Raises:
        ValueError: If ``suite`` is unknown or conflicting input flags are supplied.
    """
    if suite == "all":
        selected_suites = tuple(SUITE_REGISTRY.keys())
    elif suite in SUITE_REGISTRY:
        selected_suites = (suite,)
    else:
        raise ValueError(f"Unknown suite '{suite}'. Expected 'all' or one of {sorted(SUITE_REGISTRY)}")

    device_info = collect_device_info()
    ctx = SuiteContext.from_inputs(
        input_czi=input_czi,
        input_blobs=input_blobs,
        synthetic=synthetic,
        backends=backends,
        warmup=warmup,
        repeats=repeats,
        max_frames=max_frames,
    )

    all_results: list[BenchmarkCaseResult] = []
    for suite_name in selected_suites:
        logger.info(
            "Running suite '%s' on workload '%s' (backends=%s)",
            suite_name,
            ctx.workload.label,
            backends,
        )
        suite_results = SUITE_REGISTRY[suite_name](ctx)
        all_results.extend(suite_results)

    return device_info, ctx.workload, all_results


def render_markdown_scorecard(
    device_info: DeviceInfo,
    workload: WorkloadProfile,
    results: list[BenchmarkCaseResult],
    *,
    timestamp_iso: str,
    suite: str,
) -> str:
    """Render a human-readable Markdown benchmark scorecard with speedups and parity badges."""
    ref_medians: dict[tuple[str, str, str], float] = {}
    for res in results:
        if res.status == "ok" and res.backend == "cpu_ref" and res.timing.median_ms > 0.0:
            ref_medians[(res.suite, res.case_name, res.workload)] = res.timing.median_ms

    shape_info = (
        f"`{workload.shape_tzyx}` ({workload.voxels_per_frame / 1e6:.2f} MVox/frame, "
        f"~{workload.estimated_frame_ram_mb:.1f} MB/frame RAM)"
        if workload.shape_tzyx is not None
        and workload.voxels_per_frame is not None
        and workload.estimated_frame_ram_mb is not None
        else f"{workload.n_detections} detections ({workload.blobs_per_frame:.1f} blobs/frame)"
    )

    lines: list[str] = [
        f"# Benchmark Scorecard — `{workload.label}` (`{suite}`)",
        "",
        f"- **Timestamp (UTC):** `{timestamp_iso}`",
        f"- **Workload:** `{workload.name}` (source=`{workload.source_kind}`, "
        f"complexity=`{workload.complexity_class.value}`, {shape_info})",
        f"- **Host:** `{device_info.hostname}` ({device_info.os_name}, Python {device_info.python_version})",
        (
            f"- **CPU / RAM:** {device_info.cpu_count_physical or '?'} physical / "
            f"{device_info.cpu_count_logical} logical cores, {device_info.ram_total_gb:.2f} GB RAM"
        ),
        (
            f"- **GPU:** {device_info.gpu_name} "
            f"({device_info.gpu_vram_total_mb} MB, {device_info.gpu_backend})"
            if device_info.gpu_available
            else "- **GPU:** None detected (CPU-only)"
        ),
        "",
        "## Summary Table",
        "",
        (
            "| Suite | Case | Backend | Median (ms) | Mean ± Std (ms) | Throughput | "
            "Speedup vs `cpu_ref` | Peak RSS (MB) | Parity / Status |"
        ),
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for res in results:
        if res.status != "ok":
            badge = f"SKIPPED ({res.note})" if res.note else res.status.upper()
            lines.append(
                f"| `{res.suite}` | `{res.case_name}` | `{res.backend}` | — | — | — | — | — | {badge} |"
            )
            continue

        ref_ms = ref_medians.get((res.suite, res.case_name, res.workload))
        if res.backend == "cpu_ref":
            speedup_str = "1.00×"
        elif ref_ms is not None and res.timing.median_ms > 0.0:
            speedup_str = f"{ref_ms / res.timing.median_ms:.2f}×"
        else:
            speedup_str = "—"

        if res.parity_verdict is not None:
            passed = bool(res.parity_verdict.get("passed", False))
            parity_badge = "PASS" if passed else "FAIL"
        elif res.backend == "cpu_ref":
            parity_badge = "BASELINE"
        else:
            parity_badge = "OK"

        throughput_str = _format_throughput(res.extra)
        lines.append(
            f"| `{res.suite}` | `{res.case_name}` | `{res.backend}` | "
            f"{res.timing.median_ms:.2f} | {res.timing.mean_ms:.2f} ± {res.timing.std_ms:.2f} | "
            f"{throughput_str} | {speedup_str} | {res.timing.peak_rss_mb:.1f} | **{parity_badge}** |"
        )

    stage_rows = [res for res in results if res.status == "ok" and res.stages_ms]
    if stage_rows:
        lines.extend(["", "## Per-Stage Breakdown (Median ms)", ""])
        for res in stage_rows:
            lines.append(f"### `{res.suite}/{res.case_name}` (`{res.backend}`)")
            lines.append("")
            lines.append("| Stage | Median (ms) |")
            lines.append("| :--- | ---: |")
            for stage_name, ms in res.stages_ms.items():
                lines.append(f"| `{stage_name}` | {ms:.2f} |")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_benchmark_report(
    device_info: DeviceInfo,
    workload: WorkloadProfile,
    results: list[BenchmarkCaseResult],
    *,
    output_dir: Path = DEFAULT_REPORT_DIR,
    suite: str,
    tag: str | None = None,
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown benchmark reports.

    Returns:
        Tuple of ``(json_path, markdown_path)``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    slug = _sanitize_slug(f"{workload.name}_{workload.complexity_class.value}")
    suffix = f"_{tag}" if tag else ""
    stem = f"{stamp}_{slug}_{suite}{suffix}"

    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"

    payload: dict[str, Any] = {
        "timestamp_utc": now.isoformat(),
        "suite": suite,
        "tag": tag,
        "workload": workload.to_dict(),
        "device_info": device_info.to_dict(),
        "results": [res.to_dict() for res in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = render_markdown_scorecard(
        device_info,
        workload,
        results,
        timestamp_iso=now.isoformat(),
        suite=suite,
    )
    md_path.write_text(md_text, encoding="utf-8")
    logger.info("Wrote benchmark reports: %s, %s", json_path, md_path)
    return json_path, md_path


@click.command(name="benchmarks")
@click.option(
    "--suite",
    type=click.Choice(["all", *SUITE_REGISTRY.keys()], case_sensitive=False),
    default="all",
    show_default=True,
    help="Benchmark suite to execute.",
)
@click.option(
    "--input",
    "input_czi",
    type=click.Path(exists=True, path_type=Path, file_okay=True, dir_okay=False),
    default=None,
    help="Path to a custom .czi recording to profile and benchmark.",
)
@click.option(
    "--blobs",
    "input_blobs",
    type=click.Path(exists=True, path_type=Path, file_okay=True, dir_okay=False),
    default=None,
    help="Path to a custom .parquet or .csv detections table for tracking benchmarks.",
)
@click.option(
    "--synthetic",
    type=click.Choice([p.value for p in SyntheticPreset], case_sensitive=False),
    default=None,
    help="Built-in synthetic workload size (defaults to 'small' when --input/--blobs are omitted).",
)
@click.option(
    "--estimate",
    is_flag=True,
    default=False,
    help="Dry-run: inspect input complexity, RAM estimate, and recommended defaults without executing.",
)
@click.option(
    "--compare",
    type=str,
    default="cpu_ref",
    show_default=True,
    help="Comma-separated list of backends to compare (e.g. 'cpu_ref,cpu_opt,gpu').",
)
@click.option(
    "--warmup",
    type=click.IntRange(min=0),
    default=1,
    show_default=True,
    help="Number of unmeasured warmup runs per benchmark case.",
)
@click.option(
    "--repeats",
    type=click.IntRange(min=1),
    default=None,
    help="Number of timed runs per benchmark case (defaults to complexity-based estimate).",
)
@click.option(
    "--max-frames",
    type=click.IntRange(min=1),
    default=None,
    help="Frame cap for multi-frame and tracking suites (defaults to complexity-based estimate).",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=DEFAULT_REPORT_DIR,
    show_default=True,
    help="Directory where JSON and Markdown reports will be saved.",
)
@click.option(
    "--tag",
    type=str,
    default=None,
    help="Optional label appended to the generated report filenames.",
)
def cli(
    suite: str,
    input_czi: Path | None,
    input_blobs: Path | None,
    synthetic: str | None,
    estimate: bool,
    compare: str,
    warmup: int,
    repeats: int | None,
    max_frames: int | None,
    output_dir: Path,
    tag: str | None,
) -> None:
    """Run apkit4d performance and scientific-parity benchmarks."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if synthetic is not None and (input_czi is not None or input_blobs is not None):
        raise click.UsageError("Cannot specify --synthetic together with --input or --blobs.")

    backends = tuple(part.strip() for part in compare.split(",") if part.strip())
    if not backends:
        raise click.BadParameter("At least one backend name is required.", param_hint="--compare")

    synthetic_enum = SyntheticPreset(synthetic.lower()) if synthetic is not None else None
    if estimate:
        ctx = SuiteContext.from_inputs(
            input_czi=input_czi,
            input_blobs=input_blobs,
            synthetic=synthetic_enum,
            backends=backends,
            warmup=warmup,
            repeats=repeats,
            max_frames=max_frames,
        )
        click.echo(format_workload_estimate(ctx.workload, repeats=ctx.repeats, max_frames=ctx.max_frames))
        return

    device_info, workload, results = run_benchmarks(
        suite=suite.lower(),
        input_czi=input_czi,
        input_blobs=input_blobs,
        synthetic=synthetic_enum,
        backends=backends,
        warmup=warmup,
        repeats=repeats,
        max_frames=max_frames,
    )
    json_path, md_path = write_benchmark_report(
        device_info,
        workload,
        results,
        output_dir=output_dir,
        suite=suite.lower(),
        tag=tag,
    )
    click.echo(f"Completed {len(results)} benchmark case(s) on {workload.label}.")
    click.echo(f"JSON report: {json_path}")
    click.echo(f"Markdown scorecard: {md_path}")


if __name__ == "__main__":
    cli()
