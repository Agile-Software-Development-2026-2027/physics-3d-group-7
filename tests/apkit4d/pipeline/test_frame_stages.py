"""Unit tests for unified per-frame pipeline contracts and pure stage functions."""

from types import SimpleNamespace

import numpy as np
import pytest

from apkit4d.core.models import DetectionConfig, PreprocessingConfig
from apkit4d.core.roi import RegionOfInterest
from apkit4d.pipeline.contracts import (
    CroppedFrame,
    FrameDetectionResult,
    PreprocessedFrame,
)
from apkit4d.pipeline.frame_stages import (
    coerce_blob_params,
    coerce_preproc_params,
    coerce_roi,
    crop_frame,
    detect_blobs_in_frame,
    prepare_frame,
    preprocess_frame,
)


class TestCoercionHelpers:
    def test_coerce_roi_variants(self) -> None:
        assert coerce_roi(None) is None
        assert coerce_roi({}) is None

        roi = RegionOfInterest(x_min=1.0, x_max=5.0, y_min=2.0, y_max=6.0, z_min=0.0, z_max=4.0)
        assert coerce_roi(roi) is roi

        from_dict = coerce_roi(roi.to_dict())
        assert from_dict == roi

        duck = SimpleNamespace(x_min=1, x_max=5, y_min=2, y_max=6, z_min=0, z_max=4)
        assert coerce_roi(duck) == roi

    def test_coerce_preproc_params_variants(self) -> None:
        assert coerce_preproc_params(None) == PreprocessingConfig()
        custom = PreprocessingConfig(normalization_enabled=True, lowest_intensity=10.0)
        assert coerce_preproc_params(custom) is custom
        assert coerce_preproc_params({"normalization_enabled": True, "lowest_intensity": 10.0}) == custom

    def test_coerce_blob_params_variants(self) -> None:
        assert coerce_blob_params(None) == DetectionConfig()
        custom = DetectionConfig(threshold=0.25)
        assert coerce_blob_params(custom) is custom
        assert coerce_blob_params({"threshold": 0.25}) == custom


class TestFrameStages:
    def test_crop_frame_full_volume(self) -> None:
        vol = np.arange(8 * 10 * 12, dtype=np.uint16).reshape(8, 10, 12)
        cropped = crop_frame(vol, frame=3, voxel_um=(2.0, 1.0, 1.0), roi=None)

        assert isinstance(cropped, CroppedFrame)
        assert cropped.frame == 3
        assert cropped.raw_roi_volume is vol
        assert cropped.voxel_um == (2.0, 1.0, 1.0)
        assert cropped.origin_xyz_um == (0.0, 0.0, 0.0)
        assert cropped.voxel_offset_zyx == (0, 0, 0)

    def test_crop_frame_with_roi_preserves_slice_and_offsets(self) -> None:
        vol = np.arange(8 * 16 * 16, dtype=np.uint16).reshape(8, 16, 16)
        roi = RegionOfInterest(x_min=4.0, x_max=10.0, y_min=2.0, y_max=8.0, z_min=2.0, z_max=6.0)
        voxel = (2.0, 1.0, 1.0)

        cropped = crop_frame(vol, frame=1, voxel_um=voxel, roi=roi)

        oz, oy, ox = cropped.voxel_offset_zyx
        dz, dy, dx = cropped.raw_roi_volume.shape
        assert (oz, oy, ox) == (1, 2, 4)
        assert cropped.origin_xyz_um == (4.0, 2.0, 2.0)
        assert np.array_equal(vol[oz : oz + dz, oy : oy + dy, ox : ox + dx], cropped.raw_roi_volume)

    def test_prepare_frame_full_volume(self) -> None:
        vol = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
        params = PreprocessingConfig()

        prepared = prepare_frame(vol, 3, (2.0, 1.0, 1.0), None, params)

        assert isinstance(prepared, PreprocessedFrame)
        assert prepared.cropped.frame == 3
        assert prepared.cropped.raw_roi_volume is vol
        assert prepared.image.shape == vol.shape
        assert prepared.params == params

    def test_prepare_frame_with_roi(self) -> None:
        vol = np.arange(8 * 16 * 16, dtype=np.float32).reshape(8, 16, 16)
        roi = RegionOfInterest(
            x_min=4.0,
            x_max=10.0,
            y_min=2.0,
            y_max=8.0,
            z_min=2.0,
            z_max=6.0,
        )
        voxel = (2.0, 1.0, 1.0)
        params = PreprocessingConfig(normalization_enabled=True)

        prepared = prepare_frame(vol, 1, voxel, roi, params)
        expected = preprocess_frame(crop_frame(vol, 1, voxel, roi), params)

        assert prepared.cropped.voxel_offset_zyx == (1, 2, 4)
        assert prepared.cropped.origin_xyz_um == (4.0, 2.0, 2.0)
        assert prepared.is_normalized
        np.testing.assert_array_equal(
            prepared.cropped.raw_roi_volume,
            expected.cropped.raw_roi_volume,
        )
        np.testing.assert_allclose(prepared.image, expected.image)

    def test_prepare_frame_roi_owns_memory(self) -> None:
        vol = np.zeros((8, 16, 16), dtype=np.float32)
        roi = RegionOfInterest(
            x_min=4.0,
            x_max=10.0,
            y_min=2.0,
            y_max=8.0,
            z_min=2.0,
            z_max=6.0,
        )

        prepared = prepare_frame(vol, 0, (1.0, 1.0, 1.0), roi, PreprocessingConfig())

        cropped = prepared.cropped.raw_roi_volume

        assert not np.shares_memory(cropped, vol)
        assert not np.shares_memory(prepared.image, vol)
        assert cropped.flags.owndata
        assert cropped.nbytes < vol.nbytes

    def test_preprocessed_frame_nbytes_separate_arrays(self) -> None:
        vol = np.zeros((4, 4, 4), dtype=np.float32)
        cropped = crop_frame(vol, 0, (1.0, 1.0, 1.0))
        image = vol.copy()

        prepared = PreprocessedFrame(cropped, image, PreprocessingConfig())

        assert prepared.nbytes == vol.nbytes + image.nbytes

    def test_preprocessed_frame_nbytes_shared_memory(self) -> None:
        vol = np.zeros((4, 4, 4), dtype=np.float32)
        cropped = crop_frame(vol, 0, (1.0, 1.0, 1.0))

        prepared = PreprocessedFrame(cropped, vol.view(), PreprocessingConfig())

        assert prepared.nbytes == vol.nbytes

    def test_preprocess_and_detect_blobs_in_frame(self) -> None:
        vol = np.zeros((10, 20, 20), dtype=np.uint16)
        vol[4:7, 8:12, 8:12] = 20000
        roi = RegionOfInterest(x_min=4.0, x_max=16.0, y_min=4.0, y_max=16.0, z_min=2.0, z_max=8.0)

        cropped = crop_frame(vol, frame=2, voxel_um=(1.0, 1.0, 1.0), roi=roi)
        pp_norm = PreprocessingConfig(
            normalization_enabled=True, lowest_intensity=0.0, highest_intensity=20000.0
        )
        preproc = preprocess_frame(cropped, pp_norm)

        assert isinstance(preproc, PreprocessedFrame)
        assert preproc.is_normalized is True
        assert preproc.image.dtype == np.float32

        bp = DetectionConfig(threshold=0.05, min_volume_um3=1.0, diameter_xy_um=4.0, diameter_z_um=4.0)
        result = detect_blobs_in_frame(
            preproc,
            bp,
            dt_s=0.25,
            include_time=True,
            return_labels=True,
            require_normalized=True,
        )

        assert isinstance(result, FrameDetectionResult)
        assert result.frame == 2
        assert result.labels is not None
        assert not result.detections.empty
        assert list(result.detections.columns[:2]) == ["frame", "t_s"]
        assert result.detections.iloc[0]["frame"] == 2
        assert result.detections.iloc[0]["t_s"] == pytest.approx(0.5)
        # Coordinates must be shifted back into full-volume world coordinates
        assert result.detections.iloc[0]["x_um"] >= 4.0
        assert result.detections.iloc[0]["y_um"] >= 4.0
        assert result.detections.iloc[0]["z_um"] >= 2.0

    def test_detect_blobs_in_frame_require_normalized_raises(self) -> None:
        vol = np.zeros((6, 8, 8), dtype=np.uint16)
        cropped = crop_frame(vol, frame=0, voxel_um=(1.0, 1.0, 1.0))
        preproc = preprocess_frame(cropped, PreprocessingConfig(normalization_enabled=False))

        assert preproc.is_normalized is False
        with pytest.raises(ValueError, match="normalization must be enabled"):
            detect_blobs_in_frame(preproc, DetectionConfig(), require_normalized=True)

    def test_detect_blobs_in_frame_without_time_or_dt(self) -> None:
        vol = np.zeros((6, 8, 8), dtype=np.uint16)
        cropped = crop_frame(vol, frame=1, voxel_um=(1.0, 1.0, 1.0))
        preproc = preprocess_frame(cropped, PreprocessingConfig(normalization_enabled=True))

        res_no_time = detect_blobs_in_frame(preproc, DetectionConfig(), include_time=False)
        assert "t_s" not in res_no_time.detections.columns

        res_nan_time = detect_blobs_in_frame(preproc, DetectionConfig(), dt_s=None, include_time=True)
        assert "t_s" in res_nan_time.detections.columns
