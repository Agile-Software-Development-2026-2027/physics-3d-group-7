"""Unit tests for apkit4d.core.gpu (mocked CPU-safe and optional real-GPU)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from apkit4d.core import gpu


class OutOfMemoryError(MemoryError):
    """Fake CuPy OutOfMemoryError for CPU-only unit tests."""


class CUDARuntimeError(RuntimeError):
    """Fake CuPy CUDARuntimeError for CPU-only unit tests."""


class _FakeMemoryPool:
    def __init__(self) -> None:
        self.limit: int | None = None
        self.freed_count: int = 0

    def set_limit(self, *, size: int) -> None:
        self.limit = size

    def free_all_blocks(self) -> None:
        self.freed_count += 1


def _make_fake_cupy(
    *,
    devices: list[dict[str, Any]] | None = None,
    runtime_version: int = 13040,
    driver_version: int = 13040,
    cupy_version: str = "14.2.0",
    device_count_error: Exception | None = None,
) -> SimpleNamespace:
    """Create a lightweight fake CuPy module for deterministic unit tests."""
    device_list = (
        devices
        if devices is not None
        else [
            {
                "name": b"NVIDIA GeForce RTX 4080 Laptop GPU",
                "major": 8,
                "minor": 9,
                "free_bytes": 10 * 1024**3,
                "total_bytes": 12 * 1024**3,
            }
        ]
    )
    default_pool = _FakeMemoryPool()
    pinned_pool = _FakeMemoryPool()

    def get_device_count() -> int:
        if device_count_error is not None:
            raise device_count_error
        return len(device_list)

    def get_device_properties(device_id: int) -> dict[str, Any]:
        entry = device_list[device_id]
        if "props_error" in entry:
            raise entry["props_error"]
        props: dict[str, Any] = {"name": entry["name"]}
        if "major" in entry:
            props["major"] = entry["major"]
        if "minor" in entry:
            props["minor"] = entry["minor"]
        return props

    class _FakeDevice:
        def __init__(self, device_id: int) -> None:
            self._entry = device_list[device_id]
            self.compute_capability = self._entry.get("compute_capability", "89")

        @property
        def mem_info(self) -> tuple[int, int]:
            return (int(self._entry["free_bytes"]), int(self._entry["total_bytes"]))

    runtime = SimpleNamespace(
        getDeviceCount=get_device_count,
        getDeviceProperties=get_device_properties,
        runtimeGetVersion=lambda: runtime_version,
        driverGetVersion=lambda: driver_version,
    )
    cuda = SimpleNamespace(runtime=runtime, Device=_FakeDevice)
    return SimpleNamespace(
        __version__=cupy_version,
        cuda=cuda,
        get_default_memory_pool=lambda: default_pool,
        get_default_pinned_memory_pool=lambda: pinned_pool,
        _default_pool=default_pool,
        _pinned_pool=pinned_pool,
    )


class TestLazyImportAndDiscovery:
    """Tests for lazy CuPy import and GPU device discovery."""

    def test_import_cupy_missing_returns_none_and_caches_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        gpu.reset_cupy_cache()

        def _raise_missing(name: str) -> Any:
            raise ModuleNotFoundError(f"No module named '{name}'")

        monkeypatch.setattr(gpu.importlib, "import_module", _raise_missing)

        assert gpu.import_cupy() is None
        assert gpu.is_cupy_installed() is False
        assert gpu.is_cuda_available() is False
        assert gpu.cupy_import_error() is not None
        assert "cupy" in (gpu.cupy_import_error() or "")

        avail = gpu.probe_gpu_availability()
        assert avail.available is False
        assert avail.devices == ()
        assert avail.reason is not None and "CuPy" in avail.reason
        gpu.reset_cupy_cache()

    def test_discover_gpus_and_info_formatting(self) -> None:
        fake_cp = _make_fake_cupy()

        assert gpu.is_cuda_available(cupy_module=fake_cp) is True
        avail = gpu.probe_gpu_availability(cupy_module=fake_cp)
        assert avail.available is True
        assert avail.reason is None
        assert len(avail.devices) == 1

        info = avail.devices[0]
        assert info.device_id == 0
        assert info.name == "NVIDIA GeForce RTX 4080 Laptop GPU"
        assert info.compute_capability == (8, 9)
        assert info.compute_capability_str == "8.9"
        assert info.cuda_runtime_version_str == "13.4"
        assert info.cuda_driver_version_str == "13.4"
        assert info.total_vram_gb == pytest.approx(12.0)
        assert info.free_vram_gb == pytest.approx(10.0)
        assert "RTX 4080" in info.summary_label()
        assert "CUDA 13.4" in info.summary_label()

        telemetry = info.to_telemetry_dict()
        assert telemetry["device_id"] == 0
        assert telemetry["compute_capability"] == "8.9"
        assert telemetry["cupy_version"] == "14.2.0"

        assert gpu.get_gpu_info(0, cupy_module=fake_cp) == info
        assert gpu.get_gpu_info(1, cupy_module=fake_cp) is None
        assert gpu.get_gpu_info(-1, cupy_module=fake_cp) is None

    def test_discover_gpus_handles_zero_devices_and_driver_errors(self) -> None:
        empty_cp = _make_fake_cupy(devices=[])
        avail_empty = gpu.probe_gpu_availability(cupy_module=empty_cp)
        assert avail_empty.available is False
        assert avail_empty.reason == "No CUDA-capable GPU detected."
        assert gpu.discover_gpus(cupy_module=empty_cp) == ()

        broken_cp = _make_fake_cupy(device_count_error=CUDARuntimeError("no driver"))
        assert gpu.is_cuda_available(cupy_module=broken_cp) is False
        avail_err = gpu.probe_gpu_availability(cupy_module=broken_cp)
        assert avail_err.available is False
        assert "no driver" in (avail_err.reason or "")

    def test_discover_gpus_compute_capability_fallback_and_partial_failure(self) -> None:
        fake_cp = _make_fake_cupy(
            devices=[
                {"name": "Broken GPU", "props_error": CUDARuntimeError("bad pci")},
                {
                    "name": "RTX 5090",
                    "compute_capability": "120",
                    "free_bytes": 28 * 1024**3,
                    "total_bytes": 32 * 1024**3,
                },
            ]
        )
        devices = gpu.discover_gpus(cupy_module=fake_cp)
        assert len(devices) == 1
        assert devices[0].device_id == 1
        assert devices[0].compute_capability == (12, 0)


class TestVramEstimationAndTiling:
    """Tests for frame VRAM estimation and overlapping Z-slab tiling planner."""

    def test_estimate_frame_peak_vram(self) -> None:
        # 95 x 512 x 512 * 18 bytes ≈ 448.3 MB
        expected = 95 * 512 * 512 * gpu.FRAME_PEAK_BYTES_PER_VOXEL
        assert gpu.estimate_frame_peak_vram((95, 512, 512)) == expected

        with pytest.raises(ValueError):
            gpu.estimate_frame_peak_vram(())
        with pytest.raises(ValueError):
            gpu.estimate_frame_peak_vram((-1, 64, 64))
        with pytest.raises(ValueError):
            gpu.estimate_frame_peak_vram((10, 10, 10), bytes_per_voxel=0)

    def test_compute_z_slab_plan_single_pass(self) -> None:
        plan = gpu.compute_z_slab_plan((95, 512, 512), safe_budget_bytes=2 * 1024**3, halo_z=6)
        assert plan.fits_single_pass is True
        assert plan.can_tile is True
        assert plan.slab_z == 95
        assert plan.slices == ((0, 95, 0, 95),)

    def test_compute_z_slab_plan_tiled_with_halo(self) -> None:
        # 200 x 1024 x 1024 ≈ 3.77 GB peak; with 1.5 GB budget it must tile.
        plan = gpu.compute_z_slab_plan((200, 1024, 1024), safe_budget_bytes=1500 * 1024**2, halo_z=5)
        assert plan.fits_single_pass is False
        assert plan.can_tile is True
        assert len(plan.slices) > 1

        # Core slices must partition [0, 200) contiguously with zero gaps or overlaps.
        assert plan.slices[0][0] == 0
        assert plan.slices[-1][1] == 200
        for idx, (c0, c1, e0, e1) in enumerate(plan.slices):
            assert c0 < c1
            assert e0 == max(0, c0 - 5)
            assert e1 == min(200, c1 + 5)
            if idx > 0:
                assert c0 == plan.slices[idx - 1][1]

    def test_compute_z_slab_plan_unfit_routes_to_cpu(self) -> None:
        # Budget too small for even min_ext_z = 2*halo_z + 4 slices.
        plan = gpu.compute_z_slab_plan((200, 1024, 1024), safe_budget_bytes=100 * 1024**2, halo_z=8)
        assert plan.fits_single_pass is False
        assert plan.can_tile is False
        assert plan.slices == ()

        zero_plan = gpu.compute_z_slab_plan((10, 64, 64), safe_budget_bytes=0)
        assert zero_plan.can_tile is False


class TestGpuMemoryGuard:
    """Tests for live VRAM budgeting and CuPy memory pool caps."""

    def test_cli_vs_gui_reserve_and_budget(self) -> None:
        # 12 GB total, 10 GB free
        fake_cp = _make_fake_cupy()
        total = 12 * 1024**3
        free = 10 * 1024**3

        cli_guard = gpu.GpuMemoryGuard(0, gui_active=False, vram_cap_fraction=0.75, cupy_module=fake_cp)
        cli_reserve = cli_guard.compute_reserve_bytes(total)
        assert cli_reserve == int(0.15 * total)  # 1.8 GB > 512 MB
        assert cli_guard.compute_safe_budget() == min(int(0.75 * total), free - cli_reserve)

        vtk_bytes = 200 * 1024**2
        gui_guard = gpu.GpuMemoryGuard(
            0,
            gui_active=True,
            vram_cap_fraction=0.75,
            active_vtk_volume_bytes=vtk_bytes,
            cupy_module=fake_cp,
        )
        gui_reserve = gui_guard.compute_reserve_bytes(total)
        assert gui_reserve == int(0.20 * total) + 2 * vtk_bytes
        assert gui_guard.compute_safe_budget() == free - gui_reserve

        # Other process reservations reduce safe budget directly.
        other_res = 2 * 1024**3
        assert gui_guard.compute_safe_budget(other_reservations_bytes=other_res) == (
            free - gui_reserve - other_res
        )

    def test_pool_limit_and_context_manager(self) -> None:
        fake_cp = _make_fake_cupy()
        guard = gpu.GpuMemoryGuard(0, gui_active=False, cupy_module=fake_cp)

        with guard as active:
            assert active is guard
            assert fake_cp._default_pool.limit == guard.compute_safe_budget()
            assert guard.fits_frame((95, 512, 512)) is True
            assert fake_cp._default_pool.freed_count == 0

        assert fake_cp._default_pool.freed_count == 1
        guard.release_memory_pools(include_pinned=True)
        assert fake_cp._default_pool.freed_count == 2
        assert fake_cp._pinned_pool.freed_count == 1

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            gpu.GpuMemoryGuard(-1)
        with pytest.raises(ValueError):
            gpu.GpuMemoryGuard(0, vram_cap_fraction=0.0)
        with pytest.raises(ValueError):
            gpu.GpuMemoryGuard(0, vram_cap_fraction=1.5)
        with pytest.raises(ValueError):
            gpu.GpuMemoryGuard(0, active_vtk_volume_bytes=-10)


class TestGpuLeaseManager:
    """Tests for cross-process GPU lease and reservation coordination."""

    def test_reservations_and_stale_pid_pruning(self, tmp_path: Path) -> None:
        live_pids = {1001, 1002}
        mgr_a = gpu.GpuLeaseManager(
            0,
            runtime_dir=tmp_path,
            pid=1001,
            pid_exists_fn=lambda pid: pid in live_pids,
        )
        mgr_b = gpu.GpuLeaseManager(
            0,
            runtime_dir=tmp_path,
            pid=1002,
            pid_exists_fn=lambda pid: pid in live_pids,
        )

        # Seed a stale dead PID (9999) in the state file.
        mgr_a.state_path.write_text(
            json.dumps(
                {
                    "reservations": {"9999": {"estimated_vram_bytes": 500_000, "timestamp": 0.0}},
                    "waiters": ["9999"],
                }
            ),
            encoding="utf-8",
        )

        # Dead PID is pruned automatically.
        assert mgr_a.other_reserved_bytes() == 0
        assert mgr_a.has_other_waiters() is False

        mgr_a.register_reservation(400_000_000)
        assert mgr_b.other_reserved_bytes() == 400_000_000
        assert mgr_a.other_reserved_bytes() == 0

        mgr_a.release_reservation()
        assert mgr_b.other_reserved_bytes() == 0

    def test_fallback_cpu_policy_raises_immediately_on_contention(self, tmp_path: Path) -> None:
        live_pids = {2001, 2002}
        holder = gpu.GpuLeaseManager(
            0,
            policy=gpu.GpuMultiInstancePolicy.COORDINATE,
            runtime_dir=tmp_path,
            pid=2001,
            pid_exists_fn=lambda pid: pid in live_pids,
        )
        contender = gpu.GpuLeaseManager(
            0,
            policy=gpu.GpuMultiInstancePolicy.FALLBACK_CPU,
            runtime_dir=tmp_path,
            pid=2002,
            pid_exists_fn=lambda pid: pid in live_pids,
        )

        with holder.acquire_lease(300_000_000) as lease:
            assert lease.device_id == 0
            assert lease.pid == 2001
            assert contender.other_reserved_bytes() == 300_000_000

            with (
                pytest.raises(gpu.GpuLeaseContentionError),
                contender.acquire_lease(300_000_000),
            ):
                pass

        # After release, contender can acquire cleanly.
        with contender.acquire_lease(300_000_000) as lease2:
            assert lease2.pid == 2002

    def test_coordinate_policy_detects_waiter_and_hands_off(self, tmp_path: Path) -> None:
        live_pids = {3001, 3002}
        holder = gpu.GpuLeaseManager(
            0,
            policy=gpu.GpuMultiInstancePolicy.COORDINATE,
            runtime_dir=tmp_path,
            pid=3001,
            pid_exists_fn=lambda pid: pid in live_pids,
        )
        waiter = gpu.GpuLeaseManager(
            0,
            policy=gpu.GpuMultiInstancePolicy.COORDINATE,
            runtime_dir=tmp_path,
            pid=3002,
            pid_exists_fn=lambda pid: pid in live_pids,
        )

        waiter_acquired = threading.Event()
        saw_waiter = False

        def _waiter_thread() -> None:
            with waiter.acquire_lease(200_000_000, timeout_s=5.0, poll_interval_s=0.01):
                waiter_acquired.set()

        with holder.acquire_lease(200_000_000) as lease:
            thread = threading.Thread(target=_waiter_thread)
            thread.start()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if lease.has_other_waiters():
                    saw_waiter = True
                    break
                time.sleep(0.01)

        thread.join(timeout=5.0)
        assert saw_waiter is True
        assert waiter_acquired.is_set() is True


class TestGpuFallbackWrapper:
    """Tests for OOM tiling retry, CUDA error circuit breaker, and CPU fallback."""

    def test_gpu_success_path(self) -> None:
        session = gpu.GpuSessionState()
        result = gpu.run_with_gpu_fallback(
            gpu_fn=lambda: 42,
            cpu_fn=lambda: -1,
            session_state=session,
        )
        assert result.value == 42
        assert result.used_gpu is True
        assert result.tiled is False
        assert result.fallback_reason is None
        assert session.fallback_active is False

    def test_oom_retries_tiled_and_succeeds(self) -> None:
        fake_cp = _make_fake_cupy()
        guard = gpu.GpuMemoryGuard(0, cupy_module=fake_cp)
        session = gpu.GpuSessionState()

        def _oom() -> str:
            raise OutOfMemoryError("Out of memory allocating 2 GiB")

        result = gpu.run_with_gpu_fallback(
            gpu_fn=_oom,
            gpu_tiled_fn=lambda: "tiled-ok",
            cpu_fn=lambda: "cpu",
            memory_guard=guard,
            session_state=session,
        )
        assert result.value == "tiled-ok"
        assert result.used_gpu is True
        assert result.tiled is True
        assert fake_cp._default_pool.freed_count == 1
        assert session.fallback_active is False

    def test_oom_after_tiled_falls_back_to_cpu_and_trips_circuit_breaker(self) -> None:
        fake_cp = _make_fake_cupy()
        guard = gpu.GpuMemoryGuard(0, cupy_module=fake_cp)
        session = gpu.GpuSessionState()

        def _oom() -> str:
            raise OutOfMemoryError("cudaErrorMemoryAllocation")

        result = gpu.run_with_gpu_fallback(
            gpu_fn=_oom,
            gpu_tiled_fn=_oom,
            cpu_fn=lambda: "cpu-ok",
            memory_guard=guard,
            session_state=session,
        )
        assert result.value == "cpu-ok"
        assert result.used_gpu is False
        assert result.tiled is False
        assert result.fallback_reason is not None
        assert fake_cp._default_pool.freed_count == 2
        assert session.fallback_active is True

        # Subsequent calls skip gpu_fn immediately while circuit breaker is active.
        gpu_called = False

        def _should_not_run() -> str:
            nonlocal gpu_called
            gpu_called = True
            return "gpu"

        result2 = gpu.run_with_gpu_fallback(
            gpu_fn=_should_not_run,
            cpu_fn=lambda: "cpu-cached",
            session_state=session,
        )
        assert gpu_called is False
        assert result2.value == "cpu-cached"
        assert result2.used_gpu is False

        session.reset()
        assert session.fallback_active is False

    def test_non_cuda_exception_is_not_swallowed(self) -> None:
        def _bug() -> int:
            raise ValueError("invalid kernel argument")

        with pytest.raises(ValueError, match="invalid kernel argument"):
            gpu.run_with_gpu_fallback(gpu_fn=_bug, cpu_fn=lambda: 0)

    def test_build_gpu_telemetry(self) -> None:
        fake_cp = _make_fake_cupy()
        avail = gpu.probe_gpu_availability(cupy_module=fake_cp)
        payload = gpu.build_gpu_telemetry(
            requested_backend="auto",
            effective_backend="cpu-fast",
            gpu_device_id=0,
            gpu_mem_fraction=0.65,
            gpu_multi_instance_policy=gpu.GpuMultiInstancePolicy.FALLBACK_CPU,
            fallback_reason="OOM on full frame",
            gpu_availability=avail,
        )
        assert payload["requested_backend"] == "auto"
        assert payload["effective_backend"] == "cpu-fast"
        assert payload["gpu_available"] is True
        assert payload["gpu_mem_fraction"] == 0.65
        assert payload["gpu_multi_instance_policy"] == "fallback-cpu"
        assert payload["gpu_device"]["name"] == "NVIDIA GeForce RTX 4080 Laptop GPU"
        assert payload["execution_fallback"] == "OOM on full frame"

        unavail = gpu.GpuAvailability(available=False, devices=(), reason="No GPU")
        payload_cpu = gpu.build_gpu_telemetry(
            requested_backend="cpu-fast",
            effective_backend="cpu-fast",
            gpu_availability=unavail,
        )
        assert payload_cpu["gpu_available"] is False
        assert payload_cpu["gpu_device"] is None
        assert payload_cpu["gpu_unavailable_reason"] == "No GPU"


@pytest.mark.gpu
def test_real_gpu_discovery_and_guard() -> None:
    """Smoke test against a real CUDA GPU when CuPy and CUDA are available."""
    if not gpu.is_cuda_available():
        pytest.skip("CuPy or CUDA GPU not available on this host")

    avail = gpu.probe_gpu_availability()
    assert avail.available is True
    assert len(avail.devices) >= 1
    assert avail.devices[0].total_vram_bytes > 0

    guard = gpu.GpuMemoryGuard(device_id=avail.devices[0].device_id)
    with guard:
        budget = guard.compute_safe_budget()
        assert budget >= 0
