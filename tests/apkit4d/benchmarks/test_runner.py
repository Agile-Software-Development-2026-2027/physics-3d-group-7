"""Unit tests for apkit4d.benchmarks.runner CLI and benchmark suites."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from apkit4d.benchmarks.datasets import (
    SyntheticPreset,
    SyntheticTrackingConfig,
    estimate_synthetic_workload,
    generate_synthetic_tracks,
)
from apkit4d.benchmarks.runner import (
    cli,
    render_markdown_scorecard,
    run_benchmarks,
    write_benchmark_report,
)
from apkit4d.benchmarks.telemetry import BenchmarkCaseResult, BenchmarkTiming, collect_device_info


class TestBenchmarkRunnerAndSuites:
    """End-to-end tests for benchmark suites, CLI, workload estimation, and report export."""

    def test_run_benchmarks_detection_and_tracking_synthetic_small(self) -> None:
        dev_info, workload, det_results = run_benchmarks(
            suite="detection",
            synthetic=SyntheticPreset.SMALL,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
        )
        assert dev_info.cpu_count_logical >= 1
        assert workload.is_synthetic
        assert len(det_results) == 1
        det = det_results[0]
        assert det.status == "ok"
        assert det.suite == "detection"
        assert det.timing.median_ms > 0.0
        assert det.extra["mvoxels_per_s"] > 0.0
        assert "log_response" in det.stages_ms
        assert "find_seeds" in det.stages_ms

        _, _, track_results = run_benchmarks(
            suite="tracking",
            synthetic=SyntheticPreset.SMALL,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
            max_frames=8,
        )
        assert len(track_results) == 4
        assert all(r.status == "ok" for r in track_results)
        assert all(r.extra["detections_per_s"] > 0.0 for r in track_results)
        assert {r.case_name for r in track_results} == {"lap_mc20", "lap_mc0", "brownian", "conal"}

    def test_run_benchmarks_preprocessing_batch_and_gpu_resilience(self) -> None:
        _, _, pre_results = run_benchmarks(
            suite="preprocessing",
            synthetic="small",
            backends=("cpu_ref", "cpu_opt", "gpu"),
            warmup=0,
            repeats=1,
        )
        assert len(pre_results) == 12
        assert sum(1 for r in pre_results if r.backend == "cpu_ref" and r.status == "ok") == 4
        assert sum(1 for r in pre_results if r.backend == "cpu_opt" and r.status == "ok") == 4
        assert sum(1 for r in pre_results if r.backend == "gpu" and r.status == "skipped") == 4

        _, _, batch_results = run_benchmarks(
            suite="batch",
            synthetic="small",
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
            max_frames=2,
        )
        assert len(batch_results) == 1
        assert batch_results[0].status == "ok"
        assert batch_results[0].extra["n_frames"] == 2
        assert batch_results[0].extra["mvoxels_per_s"] > 0.0

        _, _, gpu_results = run_benchmarks(
            suite="gpu_resilience",
            synthetic="small",
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
        )
        assert len(gpu_results) == 1
        assert gpu_results[0].status == "skipped"

    def test_blobs_only_input_runs_tracking_and_skips_volumetric_suites(self, tmp_path: Path) -> None:
        synth = generate_synthetic_tracks(SyntheticTrackingConfig(n_frames=8, seed=5))
        blobs_pq = tmp_path / "custom_blobs.parquet"
        synth.detections.to_parquet(blobs_pq, index=False)

        _, workload, results = run_benchmarks(
            suite="all",
            input_blobs=blobs_pq,
            backends=("cpu_ref",),
            warmup=0,
            repeats=1,
            max_frames=8,
        )
        assert workload.source_kind == "blobs"
        by_suite = {r.suite: r.status for r in results}
        assert by_suite["preprocessing"] == "skipped"
        assert by_suite["detection"] == "skipped"
        assert by_suite["batch_pipeline"] == "skipped"
        assert by_suite["tracking"] == "ok"

    def test_unknown_suite_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown suite"):
            run_benchmarks(suite="nonexistent")

    def test_cli_estimate_and_validation(self, tmp_path: Path) -> None:
        runner = CliRunner()
        res_est = runner.invoke(cli, ["--synthetic", "large", "--estimate"])
        assert res_est.exit_code == 0, res_est.output
        assert "Complexity class:   L" in res_est.output
        assert "24.90 MVox/frame" in res_est.output

        blobs_csv = tmp_path / "b.csv"
        blobs_csv.write_text("frame\n0\n", encoding="utf-8")
        res_conflict = runner.invoke(cli, ["--synthetic", "small", "--blobs", str(blobs_csv)])
        assert res_conflict.exit_code == 2
        assert "Cannot specify --synthetic together" in res_conflict.output

    def test_cli_exports_json_and_markdown_reports(self, tmp_path: Path) -> None:
        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "--suite",
                "detection",
                "--synthetic",
                "small",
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
        assert "Completed 1 benchmark case(s)" in res.output

        json_files = list(tmp_path.glob("*_ci_smoke.json"))
        md_files = list(tmp_path.glob("*_ci_smoke.md"))
        assert len(json_files) == 1
        assert len(md_files) == 1

        payload = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert payload["workload"]["source_kind"] == "synthetic"
        assert payload["workload"]["complexity_class"] == "S"
        assert payload["suite"] == "detection"
        assert payload["tag"] == "ci_smoke"
        assert len(payload["results"]) == 1

        md_text = md_files[0].read_text(encoding="utf-8")
        assert "# Benchmark Scorecard" in md_text
        assert "MVox/s" in md_text
        assert "**BASELINE**" in md_text
        assert "## Per-Stage Breakdown" in md_text

    def test_markdown_scorecard_speedup_and_parity_badges(self, tmp_path: Path) -> None:
        dev = collect_device_info()
        wl = estimate_synthetic_workload(SyntheticPreset.SMALL)
        t_ref = BenchmarkTiming(1, 3, 100.0, 100.0, 98.0, 102.0, 1.5, 250.0)
        t_opt = BenchmarkTiming(1, 3, 25.0, 25.0, 24.0, 26.0, 0.8, 220.0)
        results = [
            BenchmarkCaseResult(
                suite="detection",
                case_name="find_blobs_default",
                backend="cpu_ref",
                workload=wl.label,
                timing=t_ref,
                stages_ms={"log_response": 40.0, "find_seeds": 30.0},
                extra={"mvoxels_per_s": 5.24},
            ),
            BenchmarkCaseResult(
                suite="detection",
                case_name="find_blobs_default",
                backend="cpu_opt",
                workload=wl.label,
                timing=t_opt,
                extra={"mvoxels_per_s": 20.97},
                parity_verdict={"passed": True, "tier": "tier_1_exact", "failures": []},
            ),
        ]
        md = render_markdown_scorecard(
            dev,
            wl,
            results,
            timestamp_iso="2026-12-05T00:00:00+00:00",
            suite="detection",
        )
        assert "4.00×" in md
        assert "20.97 MVox/s" in md
        assert "**PASS**" in md

        json_path, md_path = write_benchmark_report(
            dev,
            wl,
            results,
            output_dir=tmp_path,
            suite="detection",
            tag="compare",
        )
        assert json_path.is_file()
        assert md_path.is_file()
