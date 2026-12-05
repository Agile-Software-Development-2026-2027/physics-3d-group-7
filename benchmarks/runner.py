"""Click CLI entry point and JSON/Markdown scorecard exporter for apkit4d benchmarks.

Usage examples::

    uv run python -m benchmarks.runner --suite all --tier T0_small --compare cpu_ref
    uv run python -m benchmarks.runner --suite detection --tier T3 --tag baseline_T3
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click

from benchmarks.datasets import BENCHMARK_DATA_DIR_ENV, DatasetTier
from benchmarks.suites import SuiteContext
from benchmarks.suites.bench_batch_pipeline import run_batch_pipeline_suite
from benchmarks.suites.bench_detection import run_detection_suite
from benchmarks.suites.bench_gpu_resilience import run_gpu_resilience_suite
from benchmarks.suites.bench_preprocessing import run_preprocessing_suite
from benchmarks.suites.bench_tracking import run_tracking_suite
from benchmarks.telemetry import BenchmarkCaseResult, DeviceInfo, collect_device_info

logger = logging.getLogger(__name__)

SuiteRunner = Callable[[SuiteContext], list[BenchmarkCaseResult]]

SUITE_REGISTRY: dict[str, SuiteRunner] = {
    "preprocessing": run_preprocessing_suite,
    "detection": run_detection_suite,
    "batch": run_batch_pipeline_suite,
    "tracking": run_tracking_suite,
    "gpu_resilience": run_gpu_resilience_suite,
}

DEFAULT_REPORT_DIR: Path = Path(__file__).resolve().parent / "reports"


def run_benchmarks(
    *,
    suite: str = "all",
    tier: DatasetTier = DatasetTier.T0_SMALL,
    backends: tuple[str, ...] = ("cpu_ref",),
    warmup: int = 1,
    repeats: int = 3,
    max_frames: int | None = None,
    data_dir: Path | None = None,
) -> tuple[DeviceInfo, list[BenchmarkCaseResult]]:
    """Execute one or all benchmark suites for the specified tier and backends.

    Args:
        suite: Suite name in ``SUITE_REGISTRY`` or ``"all"``.
        tier: Dataset tier to benchmark.
        backends: Ordered backend identifiers (e.g. ``("cpu_ref", "cpu_opt")``).
        warmup: Warmup iterations per case.
        repeats: Timed iterations per case.
        max_frames: Optional frame limit for multi-frame and tracking suites.
        data_dir: Optional directory containing real ``.czi`` / ``_blobs.parquet`` datasets.

    Returns:
        Tuple of ``(device_info, results)``.

    Raises:
        ValueError: If ``suite`` is unknown.
    """
    if suite == "all":
        selected_suites = tuple(SUITE_REGISTRY.keys())
    elif suite in SUITE_REGISTRY:
        selected_suites = (suite,)
    else:
        raise ValueError(f"Unknown suite '{suite}'. Expected 'all' or one of {sorted(SUITE_REGISTRY)}")

    device_info = collect_device_info()
    ctx = SuiteContext.from_tier(
        tier,
        backends=backends,
        warmup=warmup,
        repeats=repeats,
        max_frames=max_frames,
        data_dir=data_dir,
    )

    all_results: list[BenchmarkCaseResult] = []
    for suite_name in selected_suites:
        logger.info("Running suite '%s' on tier '%s' (backends=%s)", suite_name, tier.value, backends)
        suite_results = SUITE_REGISTRY[suite_name](ctx)
        all_results.extend(suite_results)

    return device_info, all_results


def render_markdown_scorecard(
    device_info: DeviceInfo,
    results: list[BenchmarkCaseResult],
    *,
    timestamp_iso: str,
    tier: str,
    suite: str,
) -> str:
    """Render a human-readable Markdown benchmark scorecard with speedups and parity badges."""
    ref_medians: dict[tuple[str, str, str], float] = {}
    for res in results:
        if res.status == "ok" and res.backend == "cpu_ref" and res.timing.median_ms > 0.0:
            ref_medians[(res.suite, res.case_name, res.tier)] = res.timing.median_ms

    lines: list[str] = [
        f"# Benchmark Scorecard — `{tier}` (`{suite}`)",
        "",
        f"- **Timestamp (UTC):** `{timestamp_iso}`",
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
            "| Suite | Case | Backend | Median (ms) | Mean ± Std (ms) | "
            "Speedup vs `cpu_ref` | Peak RSS (MB) | Parity / Status |"
        ),
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]

    for res in results:
        if res.status != "ok":
            badge = f"SKIPPED ({res.note})" if res.note else res.status.upper()
            lines.append(f"| `{res.suite}` | `{res.case_name}` | `{res.backend}` | — | — | — | — | {badge} |")
            continue

        ref_ms = ref_medians.get((res.suite, res.case_name, res.tier))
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

        lines.append(
            f"| `{res.suite}` | `{res.case_name}` | `{res.backend}` | "
            f"{res.timing.median_ms:.2f} | {res.timing.mean_ms:.2f} ± {res.timing.std_ms:.2f} | "
            f"{speedup_str} | {res.timing.peak_rss_mb:.1f} | **{parity_badge}** |"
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
    results: list[BenchmarkCaseResult],
    *,
    output_dir: Path = DEFAULT_REPORT_DIR,
    tier: str,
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
    suffix = f"_{tag}" if tag else ""
    stem = f"{stamp}_{tier}_{suite}{suffix}"

    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"

    payload: dict[str, Any] = {
        "timestamp_utc": now.isoformat(),
        "tier": tier,
        "suite": suite,
        "tag": tag,
        "device_info": device_info.to_dict(),
        "results": [res.to_dict() for res in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = render_markdown_scorecard(
        device_info,
        results,
        timestamp_iso=now.isoformat(),
        tier=tier,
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
    "--tier",
    type=click.Choice([t.value for t in DatasetTier], case_sensitive=True),
    default=DatasetTier.T0_SMALL.value,
    show_default=True,
    help="Dataset tier to benchmark.",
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
    default=3,
    show_default=True,
    help="Number of timed runs per benchmark case.",
)
@click.option(
    "--max-frames",
    type=click.IntRange(min=1),
    default=None,
    help="Optional frame cap for multi-frame and tracking suites.",
)
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=None,
    envvar=BENCHMARK_DATA_DIR_ENV,
    help="Directory containing real .czi/.parquet benchmark datasets (or set APKIT4D_BENCHMARK_DATA_DIR).",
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
    tier: str,
    compare: str,
    warmup: int,
    repeats: int,
    max_frames: int | None,
    data_dir: Path | None,
    output_dir: Path,
    tag: str | None,
) -> None:
    """Run apkit4d performance and scientific-parity benchmarks."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    backends = tuple(part.strip() for part in compare.split(",") if part.strip())
    if not backends:
        raise click.BadParameter("At least one backend name is required.", param_hint="--compare")

    tier_enum = DatasetTier(tier)
    device_info, results = run_benchmarks(
        suite=suite.lower(),
        tier=tier_enum,
        backends=backends,
        warmup=warmup,
        repeats=repeats,
        max_frames=max_frames,
        data_dir=data_dir,
    )
    json_path, md_path = write_benchmark_report(
        device_info,
        results,
        output_dir=output_dir,
        tier=tier_enum.value,
        suite=suite.lower(),
        tag=tag,
    )
    click.echo(f"Completed {len(results)} benchmark case(s).")
    click.echo(f"JSON report: {json_path}")
    click.echo(f"Markdown scorecard: {md_path}")


if __name__ == "__main__":
    cli()
