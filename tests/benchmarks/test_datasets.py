"""Unit tests for benchmarks.datasets (registry, presets, and synthetic ground-truth generators)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apkit4d.core.models import BgMode, DetectionConfig, LinkerType, PreprocessingConfig, TrackingConfig
from apkit4d.detection.blob_detection import DETECTION_COLUMNS, find_blobs
from apkit4d.detection.preprocessing import preprocess
from apkit4d.tracking.linker import ParticleLinker
from benchmarks.datasets import (
    BENCHMARK_DATA_DIR_ENV,
    DatasetTier,
    SyntheticTrackingConfig,
    SyntheticVolumeConfig,
    generate_synthetic_stack,
    generate_synthetic_tracks,
    generate_synthetic_volume,
    get_dataset_registry,
    get_parameter_presets,
    get_tracking_presets,
    is_dataset_available,
    resolve_dataset,
)
from benchmarks.metrics import compare_blobs, compare_tracks


class TestDatasetRegistryAndPresets:
    """Tests for dataset corpus resolution and canonical parameter presets."""

    def test_registry_contains_all_tiers(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(BENCHMARK_DATA_DIR_ENV, raising=False)

        # Without data_dir or env var, only synthetic T0 tiers are available
        registry_default = get_dataset_registry()
        assert set(registry_default.keys()) == set(DatasetTier)
        assert registry_default[DatasetTier.T0_SMALL].is_synthetic
        assert registry_default[DatasetTier.T0_SMALL].is_available
        assert not registry_default[DatasetTier.T3].is_synthetic
        assert registry_default[DatasetTier.T3].czi_path is None
        assert not registry_default[DatasetTier.T3].is_available

        # With explicit data_dir, real tiers resolve against that directory
        t0_small = resolve_dataset(DatasetTier.T0_SMALL, data_dir=tmp_path)
        assert t0_small.is_synthetic
        assert t0_small.is_available
        assert t0_small.shape_tzyx == (10, 32, 128, 128)
        assert is_dataset_available(DatasetTier.T0_SMALL, data_dir=tmp_path)

        t3_missing = resolve_dataset(DatasetTier.T3, data_dir=tmp_path)
        assert not t3_missing.is_synthetic
        assert t3_missing.czi_path == tmp_path / "Experiment-933-timeCrop-10frames.czi"
        assert not t3_missing.is_available
        assert not is_dataset_available(DatasetTier.T3, data_dir=tmp_path)

        # Creating the file inside data_dir makes the tier available
        (tmp_path / "Experiment-933-timeCrop-10frames.czi").write_bytes(b"")
        assert is_dataset_available(DatasetTier.T3, data_dir=tmp_path)

        # Environment variable fallback works when data_dir is omitted
        monkeypatch.setenv(BENCHMARK_DATA_DIR_ENV, str(tmp_path))
        assert is_dataset_available(DatasetTier.T3)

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
