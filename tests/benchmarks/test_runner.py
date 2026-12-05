"""Unit tests for benchmarks.runner CLI and benchmark suites on T0_small."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from benchmarks.datasets import DatasetTier
from benchmarks.runner import (
    cli,
    render_markdown_scorecard,
    run_benchmarks,
    write_benchmark_report,
)
from benchmarks.telemetry import BenchmarkCaseResult, BenchmarkTiming, collect_device_info


class TestBenchmarkRunnerAndSuites:
    """End-to-end tests for benchmark suites, CLI, and JSON/Markdown report export."""

    def test_run_benchmarks_detection_and_tracking_t0_small(self) -> None:
        dev_info, det_results = run_benchmarks(
            suite="detection",
            tier=DatasetTier.T0_SMALL,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
        )
        assert dev_info.cpu_count_logical >= 1
        assert len(det_results) == 1
        det = det_results[0]
        assert det.status == "ok"
        assert det.suite == "detection"
        assert det.timing.median_ms > 0.0
        assert "log_response" in det.stages_ms
        assert "find_seeds" in det.stages_ms

        _, track_results = run_benchmarks(
            suite="tracking",
            tier=DatasetTier.T0_SMALL,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
            max_frames=8,
        )
        assert len(track_results) == 4
        assert all(r.status == "ok" for r in track_results)
        assert {r.case_name for r in track_results} == {"lap_mc20", "lap_mc0", "brownian", "conal"}

    def test_run_benchmarks_preprocessing_batch_and_gpu_resilience(self) -> None:
        _, pre_results = run_benchmarks(
            suite="preprocessing",
            tier=DatasetTier.T0_SMALL,
            backends=("cpu_ref", "cpu_opt"),
            warmup=0,
            repeats=1,
        )
        # 4 presets x 2 backends (cpu_ref ok, cpu_opt skipped cleanly until Plan 02)
        assert len(pre_results) == 8
        assert sum(1 for r in pre_results if r.backend == "cpu_ref" and r.status == "ok") == 4
        assert sum(1 for r in pre_results if r.backend == "cpu_opt" and r.status == "skipped") == 4

        _, batch_results = run_benchmarks(
            suite="batch",
            tier=DatasetTier.T0_SMALL,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
            max_frames=2,
        )
        assert len(batch_results) == 1
        assert batch_results[0].status == "ok"
        assert batch_results[0].extra["n_frames"] == 2

        _, gpu_results = run_benchmarks(
            suite="gpu_resilience",
            tier=DatasetTier.T0_SMALL,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
        )
        assert len(gpu_results) == 1
        assert gpu_results[0].status == "skipped"

    def test_unknown_suite_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown suite"):
            run_benchmarks(suite="nonexistent")

    def test_cli_exports_json_and_markdown_reports(self, tmp_path: Path) -> None:
        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "--suite",
                "detection",
                "--tier",
                "T0_small",
                "--compare",
                "cpu_ref",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--output-dir",
                str(tmp_path),
                "--tag",
                "ci_smoke",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "Completed 1 benchmark case(s)." in res.output

        json_files = list(tmp_path.glob("*_ci_smoke.json"))
        md_files = list(tmp_path.glob("*_ci_smoke.md"))
        assert len(json_files) == 1
        assert len(md_files) == 1

        payload = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert payload["tier"] == "T0_small"
        assert payload["suite"] == "detection"
        assert payload["tag"] == "ci_smoke"
        assert len(payload["results"]) == 1

        md_text = md_files[0].read_text(encoding="utf-8")
        assert "# Benchmark Scorecard" in md_text
        assert "**BASELINE**" in md_text
        assert "## Per-Stage Breakdown" in md_text

    def test_markdown_scorecard_speedup_and_parity_badges(self, tmp_path: Path) -> None:
        dev = collect_device_info()
        t_ref = BenchmarkTiming(1, 3, 100.0, 100.0, 98.0, 102.0, 1.5, 250.0)
        t_opt = BenchmarkTiming(1, 3, 25.0, 25.0, 24.0, 26.0, 0.8, 220.0)
        results = [
            BenchmarkCaseResult(
                suite="detection",
                case_name="find_blobs_default",
                backend="cpu_ref",
                tier="T0_small",
                timing=t_ref,
                stages_ms={"log_response": 40.0, "find_seeds": 30.0},
            ),
            BenchmarkCaseResult(
                suite="detection",
                case_name="find_blobs_default",
                backend="cpu_opt",
                tier="T0_small",
                timing=t_opt,
                parity_verdict={"passed": True, "tier": "tier_1_exact", "failures": []},
            ),
        ]
        md = render_markdown_scorecard(
            dev,
            results,
            timestamp_iso="2026-12-05T00:00:00+00:00",
            tier="T0_small",
            suite="detection",
        )
        assert "4.00×" in md
        assert "**PASS**" in md

        json_path, md_path = write_benchmark_report(
            dev,
            results,
            output_dir=tmp_path,
            tier="T0_small",
            suite="detection",
            tag="compare",
        )
        assert json_path.is_file()
        assert md_path.is_file()
