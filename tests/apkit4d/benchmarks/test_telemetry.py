"""Unit tests for apkit4d.benchmarks.telemetry (StageTimer, run_with_warmup, and device info)."""

from __future__ import annotations

import json
import time

import pytest

from apkit4d.benchmarks.telemetry import (
    BenchmarkCaseResult,
    StageTimer,
    collect_device_info,
    run_with_warmup,
)


class TestTelemetry:
    """Tests for hardware probing, stage timing, and warmup execution."""

    def test_collect_device_info_returns_valid_metadata(self) -> None:
        info = collect_device_info()
        assert info.cpu_count_logical >= 1
        assert info.ram_total_gb > 0.0
        assert info.python_version != ""
        assert isinstance(info.gpu_available, bool)
        assert json.dumps(info.to_dict())

    def test_stage_timer_records_and_aggregates_stages(self) -> None:
        timer = StageTimer(sample_interval_s=0.01)
        with timer.stage("stage_a"):
            time.sleep(0.015)
        with timer.stage("stage_b"):
            time.sleep(0.01)
        with timer.stage("stage_a"):
            time.sleep(0.015)

        assert len(timer.records) == 3
        summary = timer.summary_ms()
        assert set(summary.keys()) == {"stage_a", "stage_b"}
        assert summary["stage_a"] > 0.0
        assert summary["stage_b"] > 0.0
        assert timer.total_ms() >= summary["stage_a"] + summary["stage_b"]
        assert timer.peak_rss_mb() > 0.0

        timer.clear()
        assert timer.records == []
        assert timer.total_ms() == 0.0

    def test_run_with_warmup_counts_and_statistics(self) -> None:
        calls = 0

        def _work() -> int:
            nonlocal calls
            calls += 1
            time.sleep(0.005)
            return calls

        result, timing = run_with_warmup(_work, warmup=2, repeats=3, sample_interval_s=None)
        assert calls == 5
        assert result == 5
        assert timing.warmup_runs == 2
        assert timing.repeat_runs == 3
        assert len(timing.samples_ms) == 3
        assert timing.min_ms <= timing.median_ms <= timing.max_ms
        assert timing.peak_rss_mb > 0.0
        assert json.dumps(timing.to_dict())

        case = BenchmarkCaseResult(
            suite="unit",
            case_name="noop",
            backend="cpu_ref",
            workload="synthetic:small [S]",
            timing=timing,
            stages_ms={"s1": 1.2},
            extra={"n": 10},
        )
        serialized = case.to_dict()
        assert serialized["suite"] == "unit"
        assert json.dumps(serialized)

    def test_run_with_warmup_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="warmup"):
            run_with_warmup(lambda: 1, warmup=-1, repeats=1)
        with pytest.raises(ValueError, match="repeats"):
            run_with_warmup(lambda: 1, warmup=0, repeats=0)
