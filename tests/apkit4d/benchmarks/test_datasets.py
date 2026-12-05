"""Unit tests for apkit4d.benchmarks.datasets (workload estimation, presets, and synthetic generators)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from apkit4d.benchmarks.datasets import (
    ComplexityClass,
    SyntheticPreset,
    SyntheticTrackingConfig,
    SyntheticVolumeConfig,
    classify_complexity,
    estimate_blobs_workload,
    estimate_czi_workload,
    estimate_synthetic_workload,
    generate_synthetic_stack,
    generate_synthetic_tracks,
    generate_synthetic_volume,
    get_parameter_presets,
    get_tracking_presets,
)
from apkit4d.benchmarks.metrics import compare_blobs, compare_tracks
from apkit4d.core.models import BgMode, DetectionConfig, LinkerType, PreprocessingConfig, TrackingConfig
from apkit4d.detection.blob_detection import DETECTION_COLUMNS, find_blobs
from apkit4d.detection.preprocessing import preprocess
from apkit4d.io.czi import CziInfo
from apkit4d.tracking.linker import ParticleLinker


class TestWorkloadEstimationAndPresets:
    """Tests for WorkloadProfile complexity estimation and canonical parameter presets."""

    def test_classify_complexity_buckets(self) -> None:
        assert classify_complexity(100_000)[0] == ComplexityClass.S
        assert classify_complexity(4_000_000)[0] == ComplexityClass.M
        assert classify_complexity(24_900_000)[0] == ComplexityClass.L
        assert classify_complexity(80_000_000)[0] == ComplexityClass.XL

    def test_estimate_synthetic_workloads(self) -> None:
        wl_s = estimate_synthetic_workload(SyntheticPreset.SMALL)
        assert wl_s.is_synthetic
        assert wl_s.complexity_class == ComplexityClass.S
        assert wl_s.shape_tzyx == (10, 32, 128, 128)
        assert wl_s.voxels_per_frame == 32 * 128 * 128
        assert wl_s.estimated_frame_ram_mb is not None and wl_s.estimated_frame_ram_mb > 0.0
        assert json.dumps(wl_s.to_dict())

        wl_l = estimate_synthetic_workload("large")
        assert wl_l.complexity_class == ComplexityClass.L
        assert wl_l.shape_tzyx == (10, 95, 512, 512)

    def test_estimate_czi_workload_with_auto_sibling_blobs(self, tmp_path: Path) -> None:
        czi_file = tmp_path / "custom_recording.czi"
        czi_file.write_bytes(b"")
        blobs_file = tmp_path / "custom_recording_blobs.csv"
        synth_tracks = generate_synthetic_tracks(SyntheticTrackingConfig(n_frames=8, seed=7))
        synth_tracks.detections.to_csv(blobs_file, index=False)

        fake_src = MagicMock()
        fake_src.info = CziInfo(
            path=str(czi_file),
            n_t=10,
            n_z=95,
            n_y=512,
            n_x=512,
            n_c=1,
            dtype="uint16",
            px_size_x=2.812,
            px_size_y=2.812,
            px_size_z=18.138,
            dt_s=0.0505,
            dt_source="test",
        )
        with patch("apkit4d.benchmarks.datasets.CziSource", return_value=fake_src):
            wl = estimate_czi_workload(czi_file)

        fake_src.close.assert_called_once()
        assert not wl.is_synthetic
        assert wl.source_kind == "czi"
        assert wl.complexity_class == ComplexityClass.L
        assert wl.blobs_path == blobs_file
        assert wl.n_detections == len(synth_tracks.detections)
        assert wl.n_blob_frames == 8
        assert wl.blobs_per_frame is not None and wl.blobs_per_frame > 0.0
        assert json.dumps(wl.to_dict())

    def test_estimate_blobs_workload_parquet_and_errors(self, tmp_path: Path) -> None:
        synth = generate_synthetic_tracks(SyntheticTrackingConfig(n_frames=10, seed=11))
        pq_path = tmp_path / "sample_blobs.parquet"
        synth.detections.to_parquet(pq_path, index=False)

        wl = estimate_blobs_workload(pq_path)
        assert wl.source_kind == "blobs"
        assert wl.complexity_class == ComplexityClass.S
        assert wl.n_detections == len(synth.detections)
        assert wl.n_blob_frames == 10
        assert wl.shape_tzyx is None

        with pytest.raises(FileNotFoundError):
            estimate_blobs_workload(tmp_path / "missing.parquet")
        with pytest.raises(FileNotFoundError):
            estimate_czi_workload(tmp_path / "missing.czi")

    def test_parameter_presets(self) -> None:
        presets = get_parameter_presets()
        assert set(presets.keys()) == {
            "default_fast",
            "full_preproc_pct",
            "full_preproc_wide_gauss",
            "full_preproc_clahe",
        }
        assert presets["default_fast"].preprocessing.bg_mode == BgMode.NONE
        assert presets["full_preproc_pct"].preprocessing.bg_mode == BgMode.PERCENTILE_PER_SLICE
        assert presets["full_preproc_pct"].preprocessing.logarithmic_compression_enabled
        assert presets["full_preproc_wide_gauss"].preprocessing.bg_mode == BgMode.WIDE_GAUSSIAN
        assert presets["full_preproc_clahe"].preprocessing.clahe_enabled

    def test_tracking_presets(self) -> None:
        presets = get_tracking_presets()
        assert set(presets.keys()) == {"lap_mc20", "lap_mc0", "brownian", "conal"}
        assert presets["lap_mc20"].linker_type == LinkerType.LAP
        assert presets["lap_mc20"].mc_resamples == 20
        assert presets["lap_mc0"].mc_resamples == 0
        assert presets["brownian"].linker_type == LinkerType.BROWNIAN
        assert presets["conal"].linker_type == LinkerType.CONAL


class TestSyntheticVolumeGenerator:
    """Tests for deterministic 3D anisotropic blob volume generation."""

    def test_determinism_and_schema(self) -> None:
        cfg = SyntheticVolumeConfig(
            shape_zyx=(24, 96, 96),
            n_isolated=10,
            n_touching_pairs=2,
            poisson_scale=0.5,
            seed=77,
        )
        res_a = generate_synthetic_volume(cfg, frame=3)
        res_b = generate_synthetic_volume(cfg, frame=3)

        assert np.array_equal(res_a.raw_volume, res_b.raw_volume)
        assert np.array_equal(res_a.clean_volume, res_b.clean_volume)
        assert res_a.ground_truth.equals(res_b.ground_truth)
        assert res_a.raw_volume.dtype == np.uint16
        assert res_a.clean_volume.dtype == np.float32
        assert list(res_a.ground_truth.columns) == [*DETECTION_COLUMNS, "is_touching"]
        assert (res_a.ground_truth["frame"] == 3).all()
        assert int(res_a.ground_truth["is_touching"].sum()) == 4
        assert len(res_a.ground_truth) == 14

        res_c = generate_synthetic_volume(
            SyntheticVolumeConfig(shape_zyx=(24, 96, 96), n_isolated=10, n_touching_pairs=2, seed=78)
        )
        assert not np.array_equal(res_a.raw_volume, res_c.raw_volume)

    def test_float32_mode_and_validation(self) -> None:
        cfg = SyntheticVolumeConfig(shape_zyx=(16, 64, 64), n_isolated=4, n_touching_pairs=0, as_uint16=False)
        res = generate_synthetic_volume(cfg)
        assert res.raw_volume.dtype == np.float32
        assert float(res.raw_volume.min()) >= 0.0

        with pytest.raises(ValueError, match="positive dimensions"):
            generate_synthetic_volume(SyntheticVolumeConfig(shape_zyx=(0, 64, 64)))

        with pytest.raises(ValueError, match="zero_inflation_frac"):
            generate_synthetic_volume(SyntheticVolumeConfig(zero_inflation_frac=1.0))

    def test_apkit4d_find_blobs_recovers_synthetic_ground_truth(self) -> None:
        cfg = SyntheticVolumeConfig(
            shape_zyx=(24, 128, 128),
            n_isolated=12,
            n_touching_pairs=2,
            touching_sep_factor=1.35,
            background_level=30.0,
            gradient_strength=0.0,
            gaussian_noise_std=4.0,
            zero_inflation_frac=0.0,
            seed=42,
        )
        synth = generate_synthetic_volume(cfg, frame=0)
        preproc_cfg = PreprocessingConfig(
            bg_mode=BgMode.PERCENTILE_PER_SLICE,
            bg_percentile=50.0,
            normalization_enabled=True,
            lowest_intensity=0.0,
            highest_intensity=1000.0,
        )
        det_cfg = DetectionConfig()
        preproc = preprocess(synth.raw_volume, preproc_cfg, synth.voxel_um)
        detected, _labels, _seeds_resp = find_blobs(
            image=preproc,
            p=det_cfg,
            voxel_dim=synth.voxel_um,
            intensity=synth.raw_volume,
            frame=0,
        )

        metrics = compare_blobs(
            synth.ground_truth,
            detected,
            diameter_xy_um=det_cfg.diameter_xy_um,
            diameter_z_um=det_cfg.diameter_z_um,
            voxel_um=synth.voxel_um,
        )
        assert metrics.f1 >= 0.90
        assert metrics.centroid_err_xy_vox_rmse < 0.5
        assert metrics.centroid_err_z_vox_rmse < 0.5


class TestSyntheticTrackingGenerator:
    """Tests for synthetic trajectory generation and 4D stack rendering."""

    def test_determinism_events_and_gaps(self) -> None:
        cfg = SyntheticTrackingConfig(
            n_frames=16,
            n_smooth_tracks=4,
            n_crossing_pairs=1,
            n_gapped_tracks=2,
            gap_length_frames=2,
            seed=321,
        )
        res_a = generate_synthetic_tracks(cfg)
        res_b = generate_synthetic_tracks(cfg)

        assert res_a.detections.equals(res_b.detections)
        assert res_a.ground_truth_tracks.equals(res_b.ground_truth_tracks)
        assert len(res_a.track_events) == 4 + 2 + 2
        assert list(res_a.track_events.values()).count("crossing") == 2
        assert list(res_a.track_events.values()).count("gapped") == 2
        assert list(res_a.track_events.values()).count("smooth") == 4

        # Verify gapped tracks actually contain a 2-frame gap (frame diff == 3)
        for tid, etype in res_a.track_events.items():
            if etype == "gapped":
                frames = res_a.ground_truth_tracks.loc[
                    res_a.ground_truth_tracks["track_id"] == tid, "frame"
                ].to_numpy()
                assert int(np.max(np.diff(frames))) == cfg.gap_length_frames + 1

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="n_frames"):
            generate_synthetic_tracks(SyntheticTrackingConfig(n_frames=4))
        with pytest.raises(ValueError, match="gap_length_frames"):
            generate_synthetic_tracks(SyntheticTrackingConfig(gap_length_frames=0))

    def test_particle_linker_recovers_synthetic_tracks(self) -> None:
        cfg = SyntheticTrackingConfig(
            n_frames=14,
            n_smooth_tracks=4,
            n_crossing_pairs=1,
            n_gapped_tracks=2,
            gap_length_frames=2,
            position_jitter_um=0.1,
            seed=99,
        )
        synth = generate_synthetic_tracks(cfg)
        linker_cfg = TrackingConfig(
            linker_type=LinkerType.LAP,
            max_dist_um=20.0,
            max_gap=3,
            gap_dist_um=25.0,
            min_len=5,
            mc_resamples=0,
        )
        linked = ParticleLinker(config=linker_cfg).link(synth.detections, seed=0, compute_stats=False)
        metrics = compare_tracks(synth.ground_truth_tracks, linked.tracks, match_by="label")

        assert metrics.ari >= 0.95
        assert metrics.nmi >= 0.95
        assert metrics.segment_jaccard >= 0.90

    def test_generate_synthetic_stack(self) -> None:
        cfg = SyntheticTrackingConfig(
            n_frames=6,
            shape_zyx=(12, 48, 48),
            n_smooth_tracks=2,
            n_crossing_pairs=0,
            n_gapped_tracks=0,
        )
        tracks = generate_synthetic_tracks(cfg)
        stack_u16 = generate_synthetic_stack(tracks, as_uint16=True, seed=1)
        assert stack_u16.shape == (6, 12, 48, 48)
        assert stack_u16.dtype == np.uint16
        assert int(stack_u16.max()) > 0

        stack_f32 = generate_synthetic_stack(tracks, as_uint16=False, seed=1)
        assert stack_f32.dtype == np.float32
