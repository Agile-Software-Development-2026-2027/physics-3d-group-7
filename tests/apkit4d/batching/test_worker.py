"""Unit tests for worker-level batching functions, process resource management, and detect_frame.

RefactorNode:
    Monkeypatching (`pytest.MonkeyPatch` / `monkeypatch.setattr`) is used to dynamically
    replace dependencies, specifically `psutil` in `apkit4d.batching.worker` during test execution.
    This simulates runtime environments (such as low system memory, large free memory pools,
    or unexpected system-level exceptions) without altering host machine resources, and ensures
    all mocks are automatically torn down after each test.
    This way we can ensure each machine is able to test for different scenarios.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import apkit4d.batching as batching_pkg
from apkit4d.batching.worker import (
    RAM_PER_WORKER_GB,
    _detect_frames_worker,
    cap_workers,
    detect_frame,
    estimate_worker_ram_gb,
)
from apkit4d.core.models import BgMode, DetectionConfig, PreprocessingConfig
from apkit4d.core.roi import RegionOfInterest
from apkit4d.io.czi import CziInfo, CziSource


class TestWorkerHelpers:
    def test_ram_per_worker_constant(self) -> None:
        """Verify RAM_PER_WORKER_GB is defined as a positive float."""
        assert RAM_PER_WORKER_GB > 0

    def test_cap_workers_real_system(self) -> None:
        """Verify cap_workers functions with real psutil on the system."""
        workers, reason = cap_workers(2)
        assert workers >= 1
        assert isinstance(reason, str)

    def test_cap_workers_exception_handling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify cap_workers gracefully handles runtime errors from psutil."""
        mock_psutil = MagicMock()
        mock_psutil.virtual_memory.side_effect = RuntimeError("Memory probe failed")
        monkeypatch.setattr("apkit4d.batching.worker.psutil", mock_psutil)
        workers, reason = cap_workers(16)
        assert workers == 16
        assert reason == ""

    def test_cap_workers_sufficient_memory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify cap_workers retains requested count when sufficient memory is free."""
        mock_psutil = MagicMock()
        mock_psutil.virtual_memory.return_value.available = 64e9  # 64 GB
        monkeypatch.setattr("apkit4d.batching.worker.psutil", mock_psutil)
        workers, reason = cap_workers(8, per_worker_gb=1.2, ram_fraction=0.6)
        assert workers == 8
        assert "64 GB free" in reason

    def test_cap_workers_limits_on_low_memory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify cap_workers restricts worker count on constrained systems."""
        mock_psutil = MagicMock()
        # 4 GB free -> 0.6 * 4 / 1.2 = 2 workers
        mock_psutil.virtual_memory.return_value.available = 4e9
        monkeypatch.setattr("apkit4d.batching.worker.psutil", mock_psutil)
        workers, reason = cap_workers(16, per_worker_gb=1.2, ram_fraction=0.6)
        assert workers == 2
        assert "reduced from 16 to 2" in reason

    def test_estimate_worker_ram_gb_scales_with_volume_and_preproc(self) -> None:
        """Verify dynamic per-worker RAM scales cleanly from small crops to giant volumes."""
        crop_gb = estimate_worker_ram_gb((21, 150, 150))
        t3_gb = estimate_worker_ram_gb((95, 512, 512))
        giant_gb = estimate_worker_ram_gb((200, 1024, 1024))

        assert 0.30 < crop_gb < 0.35
        assert 0.80 < t3_gb < 1.10
        assert giant_gb > 5.0

        t3_wide = estimate_worker_ram_gb(
            (95, 512, 512), preproc=PreprocessingConfig(bg_mode=BgMode.WIDE_GAUSSIAN)
        )
        t3_clahe = estimate_worker_ram_gb(
            (95, 512, 512), preproc=PreprocessingConfig(normalization_enabled=True, clahe_enabled=True)
        )
        assert t3_wide > t3_gb
        assert t3_clahe > t3_wide + 0.5


class TestDetectFrame:
    @pytest.fixture
    def mock_czi_source(self) -> MagicMock:
        """Create a mock CziSource with synthetic 3D volume."""
        src = MagicMock(spec=CziSource)
        src.info = CziInfo(
            path="test_sample.czi",
            n_t=5,
            n_z=10,
            n_y=20,
            n_x=20,
            n_c=1,
            dtype="uint16",
            px_size_x=1.0,
            px_size_y=1.0,
            px_size_z=1.0,
            dt_s=0.25,
            dt_source="test",
        )
        # Empty volume with a synthetic bright spot in the center to trigger a blob
        vol = np.zeros((10, 20, 20), dtype=np.uint16)
        vol[4:7, 8:12, 8:12] = 20000
        src.read.return_value = vol
        return src

    def test_detect_frame_basic(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame on a volume produces detection DataFrame."""
        pp = PreprocessingConfig(denoise_xy_scale_um=0.0, denoise_z_scale_um=0.0)
        bp = DetectionConfig(threshold=0.05, min_volume_um3=1.0)

        df = detect_frame(mock_czi_source, t=0, pp=pp, bp=bp, include_time=False)
        assert isinstance(df, pd.DataFrame)
        mock_czi_source.read.assert_called_once_with(0)

        if not df.empty:
            assert "frame" in df.columns
            assert "z_um" in df.columns
            assert "y_um" in df.columns
            assert "x_um" in df.columns
            assert "t_s" not in df.columns

    def test_detect_frame_with_time(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame inserts t_s column when include_time is True."""
        pp = PreprocessingConfig()
        bp = DetectionConfig(threshold=0.05, min_volume_um3=1.0)

        df = detect_frame(mock_czi_source, t=2, pp=pp, bp=bp, include_time=True)
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert "t_s" in df.columns
            assert df.iloc[0]["t_s"] == 2 * 0.25

    def test_detect_frame_dict_params(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame accepts dictionary configurations."""
        pp_dict = {"denoise_xy_scale_um": 1.0, "denoise_z_scale_um": 1.0}
        bp_dict = {"threshold": 0.05, "min_volume_um3": 1.0}

        df = detect_frame(mock_czi_source, t=1, pp=pp_dict, bp=bp_dict)
        assert isinstance(df, pd.DataFrame)

    def test_detect_frame_default_params(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame handles default pp=None and bp=None."""
        df = detect_frame(mock_czi_source, t=0, pp=None, bp=None)
        assert isinstance(df, pd.DataFrame)

    def test_detect_frame_with_region_of_interest(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame with RegionOfInterest instance."""
        roi = RegionOfInterest(x_min=5.0, x_max=15.0, y_min=5.0, y_max=15.0, z_min=2.0, z_max=8.0)
        df = detect_frame(mock_czi_source, t=0, pp=None, bp=None, roi=roi)
        assert isinstance(df, pd.DataFrame)

    def test_detect_frame_with_dict_roi(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame with dictionary ROI."""
        roi_dict = {"x_min": 2.0, "x_max": 18.0, "y_min": 2.0, "y_max": 18.0, "z_min": 1.0, "z_max": 8.0}
        df = detect_frame(mock_czi_source, t=0, pp=None, bp=None, roi=roi_dict)
        assert isinstance(df, pd.DataFrame)

    def test_detect_frame_with_duck_typed_roi(self, mock_czi_source: MagicMock) -> None:
        """Verify detect_frame with duck-typed object possessing coordinate attributes."""
        roi_obj = SimpleNamespace(x_min=2.0, x_max=18.0, y_min=2.0, y_max=18.0, z_min=1.0, z_max=8.0)
        df = detect_frame(mock_czi_source, t=0, pp=None, bp=None, roi=roi_obj)
        assert isinstance(df, pd.DataFrame)

    def test_detect_frames_worker(self, tmp_path: Path) -> None:
        """Verify _detect_frames_worker opens CziSource, processes frames, and closes."""
        mock_source = MagicMock(spec=CziSource)
        mock_source.info = CziInfo(
            path="dummy.czi",
            n_t=3,
            n_z=5,
            n_y=10,
            n_x=10,
            n_c=1,
            dtype="uint16",
            px_size_x=1.0,
            px_size_y=1.0,
            px_size_z=1.0,
            dt_s=0.5,
            dt_source="test",
        )
        mock_source.read.return_value = np.zeros((5, 10, 10), dtype=np.uint16)

        with patch("apkit4d.batching.worker.CziSource", return_value=mock_source):
            results = _detect_frames_worker(
                czi_path="dummy.czi",
                channel=0,
                pp_dict={},
                bp_dict={},
                frames=[0, 1],
            )
            assert len(results) == 2
            assert mock_source.read.call_count == 2
            mock_source.close.assert_called_once()

    def test_detect_frames_worker_none_dicts(self) -> None:
        """Verify _detect_frames_worker handles None parameter dictionaries."""
        mock_source = MagicMock(spec=CziSource)
        mock_source.info = CziInfo(
            path="dummy.czi",
            n_t=2,
            n_z=5,
            n_y=10,
            n_x=10,
            n_c=1,
            dtype="uint16",
            px_size_x=1.0,
            px_size_y=1.0,
            px_size_z=1.0,
            dt_s=0.5,
            dt_source="test",
        )
        mock_source.read.return_value = np.zeros((5, 10, 10), dtype=np.uint16)

        with patch("apkit4d.batching.worker.CziSource", return_value=mock_source):
            results = _detect_frames_worker(
                czi_path="dummy.czi",
                channel=0,
                pp_dict=None,
                bp_dict=None,
                frames=[0],
            )
            assert len(results) == 1
            mock_source.close.assert_called_once()

    def test_detect_frames_worker_with_roi(self) -> None:
        """Verify _detect_frames_worker passes roi down to detect_frame."""
        mock_source = MagicMock(spec=CziSource)
        mock_source.info = CziInfo(
            path="dummy.czi",
            n_t=2,
            n_z=5,
            n_y=10,
            n_x=10,
            n_c=1,
            dtype="uint16",
            px_size_x=1.0,
            px_size_y=1.0,
            px_size_z=1.0,
            dt_s=0.5,
            dt_source="test",
        )
        mock_source.read.return_value = np.zeros((5, 10, 10), dtype=np.uint16)
        roi = RegionOfInterest(x_min=0.0, x_max=10.0, y_min=0.0, y_max=10.0, z_min=1.0, z_max=3.0)

        with patch("apkit4d.batching.worker.CziSource", return_value=mock_source):
            results = _detect_frames_worker(
                czi_path="dummy.czi",
                channel=0,
                pp_dict=None,
                bp_dict=None,
                frames=[0],
                roi=roi,
            )
            assert len(results) == 1
            mock_source.close.assert_called_once()

    def test_detect_frames_worker_with_dataclasses(self) -> None:
        """Verify _detect_frames_worker accepts direct PreprocessingConfig and DetectionConfig objects."""
        mock_source = MagicMock(spec=CziSource)
        mock_source.info = CziInfo(
            path="dummy.czi",
            n_t=2,
            n_z=5,
            n_y=10,
            n_x=10,
            n_c=1,
            dtype="uint16",
            px_size_x=1.0,
            px_size_y=1.0,
            px_size_z=1.0,
            dt_s=0.5,
            dt_source="test",
        )
        mock_source.read.return_value = np.zeros((5, 10, 10), dtype=np.uint16)
        pp = PreprocessingConfig(denoise_xy_scale_um=1.0)
        bp = DetectionConfig(threshold=0.2)
        roi = RegionOfInterest(x_min=0.0, x_max=5.0, y_min=0.0, y_max=10.0, z_min=0.0, z_max=5.0)

        with patch("apkit4d.batching.worker.CziSource", return_value=mock_source):
            results = _detect_frames_worker(
                czi_path="dummy.czi",
                channel=0,
                pp=pp,
                bp=bp,
                frames=[0],
                roi=roi,
            )
            assert len(results) == 1
            mock_source.close.assert_called_once()

    def test_parameter_dataclasses_pickle_roundtrip(self) -> None:
        """Verify parameter dataclasses are natively picklable across ProcessPoolExecutor boundaries."""
        import pickle

        pp = PreprocessingConfig(denoise_xy_scale_um=1.5, denoise_z_scale_um=2.0)
        bp = DetectionConfig(threshold=0.15, min_volume_um3=100.0)
        roi = RegionOfInterest(x_min=4.0, x_max=30.0, y_min=5.0, y_max=25.0, z_min=2.0, z_max=10.0)

        payload = pickle.dumps((pp, bp, roi))
        pp_out, bp_out, roi_out = pickle.loads(payload)

        assert pp_out == pp
        assert bp_out == bp
        assert roi_out == roi

    def test_batching_package_imported(self) -> None:
        """Verify apkit4d.batching package is importable."""
        assert batching_pkg.__doc__ is not None
