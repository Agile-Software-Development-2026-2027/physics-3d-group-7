import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from apkit4d.core.image import Image
from apkit4d.core.models import DetectionConfig
from apkit4d.detection.blob_detection import (
    DETECTION_COLUMNS,
    _ellipsoid,
    _sigmas,
    find_blobs,
    find_seeds,
    find_seeds_reference,
    log_response,
    log_response_reference,
    max_by_label,
    stats_by_label,
    watershed_from_seeds,
    watershed_from_seeds_reference,
)


def test_sigmas():
    params = DetectionConfig(diameter_z_um=384.38, diameter_xy_um=29.234)
    voxel = (17.3, 3.324, 3.324)

    sigma_z = (params.diameter_z_um / 2) / np.sqrt(3) / voxel[0]
    sigma_xy = (params.diameter_xy_um / 2) / np.sqrt(3) / voxel[1]

    np.testing.assert_almost_equal(_sigmas(params, voxel), (sigma_z, sigma_xy, sigma_xy), decimal=7)


def test_sigmas_clamps_at_a_miniminum():
    params = DetectionConfig(diameter_z_um=1.0, diameter_xy_um=1.0)
    voxel = (1.0, 1.0, 1.0)
    assert _sigmas(params, voxel) == (0.5, 0.5, 0.5)


def test_log_response_of_a_flat_image_produces_zoeroes_response():
    img = np.ones((50, 50, 50), dtype=np.float32) * 10.0
    params = DetectionConfig()
    voxel = (1.0, 1.0, 1.0)

    _, resp = log_response(img, params, voxel)

    np.testing.assert_almost_equal(resp, 0.0)


def test_log_response_finds_the_peak_corresponding_to_a_blob():
    img = np.zeros((40, 40, 40), dtype=np.float32)
    img[20, 20, 20] = 100.0
    img = ndimage.gaussian_filter(img, sigma=3.0)  # diffuse the peak a bit

    params = DetectionConfig(diameter_xy_um=10.0, diameter_z_um=30.0)
    _, resp = log_response(img, params, (1.0, 1.0, 1.0))

    assert resp[16, 20, 16] > 0.0
    assert resp[20, 20, 20] > 0.0
    assert resp[0, 0, 0] < 0.0
    assert resp[11, 28, 39] < 0.0


def test_ellipsoid_radii_are_clampled_at_a_minimum_of_one():
    radii = (0.1, 0.0, -2.5)
    mask = _ellipsoid(radii)

    # Clamps at 1. Dimensions along an axis is 2(1) + 1 = 3
    assert mask.shape == (3, 3, 3)


def test_ellipsoid_corners_are_false():
    mask = _ellipsoid((2.0, 2.0, 2.0))

    assert mask[0, 0, 0] is np.False_
    assert mask[-1, -1, -1] is np.False_
    assert mask[2, 2, 2] is np.True_  # center
    assert mask[3, 3, 3] is np.True_
    assert mask[4, 4, 4] is np.False_
    assert mask[-2, -2, -2] is np.True_
    assert mask[-3, -3, -3] is np.True_
    assert mask[4, 3, 4] is np.False_


def test_find_seeds_finds_a_single_peak_above_the_threshold():
    response = np.zeros((7, 7, 7), dtype=np.float32)
    peak_coord = (4, 4, 4)
    response[peak_coord] = 0.8  # above threshold

    seeds = find_seeds(response, DetectionConfig(threshold=0.1), (1.0, 1.0, 1.0))

    assert len(seeds) == 1
    assert tuple(seeds[0]) == peak_coord


def test_find_seeds_seeds_below_threshold_are_excluded():
    response = np.zeros((10, 10, 10), dtype=np.float32)
    response[3, 2, 4] = 0.05
    response[7, 8, 6] = 0.5

    seeds = find_seeds(response, DetectionConfig(threshold=0.2), (1.0, 1.0, 1.0))

    assert len(seeds) == 1
    assert tuple(seeds[0]) == (7, 8, 6)


def test_find_seeds_passing_an_explicity_threshold_overrides_the_one_in_blob_params():
    response = np.zeros((7, 7, 7), dtype=np.float32)
    response[4, 3, 5] = 0.3

    seeds = find_seeds(response, DetectionConfig(threshold=0.1), (1.0, 1.0, 1.0), threshold=0.5)

    assert len(seeds) == 0


def test_find_seeds_suppresses_peaks_closer_than_the_split_distance():
    response = np.zeros((8, 8, 8), dtype=np.float32)

    # Distance along an axis is split * (diameter / voxel_dim) / 2 along that axis. So in this case
    # minimum distance is 2 * 2, because [-r : r + 1]
    response[6, 6, 3] = 0.9  # higher peak
    response[6, 6, 6] = 0.7  # secondary peak, thouches the previous
    response[1, 2, 3] = 0.5  # unrelated peak

    params = DetectionConfig(threshold=0.1, split=2.0, diameter_xy_um=2.1, diameter_z_um=2.1)

    seeds = find_seeds(response, params, (1.0, 1.0, 1.0))

    assert len(seeds) == 2
    assert [1, 2, 3] in seeds
    assert [6, 6, 3] in seeds


def test_watershed_floods_a_peak_and_generates_a_labeled_region():
    smoothed = np.zeros((30, 30, 30), dtype=np.float32)
    zz, yy, xx = np.ogrid[-10:10, -10:10, -10:10]
    blob = np.exp(-(zz**2 + yy**2 + xx**2) / 10.0).astype(np.float32)

    smoothed[5:25, 5:25, 5:25] = blob

    seeds = np.array([[15, 15, 15]], dtype=np.int64)

    labels = watershed_from_seeds(smoothed, seeds, DetectionConfig(grow_frac=0.3))

    assert labels[15, 15, 15] == 1
    assert labels[15, 14, 15] == 1
    assert labels[0, 0, 0] == 0


def test_watershed_does_nothing_with_empty_seeds():
    shape = (20, 20, 20)
    smoothed = np.ones(shape, dtype=np.float32)
    seeds = np.empty((0, 3), dtype=np.int64)

    labels = watershed_from_seeds(smoothed, seeds, DetectionConfig())

    assert labels.shape == shape
    assert np.all(labels == 0)


def test_watershed_segments_regions_with_multiple_seeds():
    smoothed = np.zeros((30, 30, 30), dtype=np.float32)
    smoothed[10, 10, 10] = 1.0
    smoothed[20, 20, 20] = 0.8
    seeds = np.array([[10, 10, 10], [20, 20, 20]], dtype=np.int64)

    labels = watershed_from_seeds(smoothed, seeds, DetectionConfig(grow_frac=0.1))

    assert labels[10, 10, 10] == 1
    assert labels[20, 20, 20] == 2


def test_find_blobs_returns_empty_df_and_seed_response_when_image_is_below_threshold():
    image = np.zeros((10, 10, 10), dtype=np.float32)
    image[1, 2, 3] = 0.3
    image[9, 8, 6] = 0.234

    df, labels, seed_resp = find_blobs(
        image, DetectionConfig(threshold=0.5), voxel_dim=(1.0, 1.0, 1.0), return_labels=True
    )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert list(df.columns) == DETECTION_COLUMNS
    assert labels is None
    assert len(seed_resp) == 0


def give_me_a_smooth_blob(size: tuple[int, int, int], spread: float) -> Image[np.float32]:
    z, y, x = size[0] // 2, size[1] // 2, size[2] // 2
    zz, yy, xx = np.ogrid[-z : z + 1, -y : y + 1, -x : x + 1]
    blob = np.exp(-(zz**2 + yy**2 + xx**2) / spread).astype(np.float32)  # better not to ask...
    return blob


def test_find_blobs_detects_the_blobs_measures_them_and_returns_the_filled_out_data_frame():
    shape = (10, 10, 10)
    image = np.zeros(shape, dtype=np.float32)

    image[2:9, 2:9, 2:9] = give_me_a_smooth_blob((7, 7, 7), 4.0) * 0.9

    params = DetectionConfig(diameter_xy_um=3.0, diameter_z_um=3.0, threshold=0.01, min_volume_um3=1.0)
    voxel_dim = (1.0, 1.0, 1.0)

    df, labels, seed_resp = find_blobs(
        image, params, voxel_dim, frame=2, offset=(3, 3, 3), return_labels=True
    )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.loc[0, "frame"] == 2
    assert df.loc[0, "z"] == 8.0  # 5 + offset 3
    assert df.loc[0, "y"] == 8.0
    assert df.loc[0, "x"] == 8.0
    assert labels is not None
    assert labels.shape == shape
    assert len(seed_resp) == 1


def test_find_blobs_removes_from_labels_blobs_that_have_a_volume_smaller_than_the_constraint():
    image = np.zeros((10, 10, 10), dtype=np.float32)

    image[2:7, 2:7, 2:7] = give_me_a_smooth_blob((5, 5, 5), 4.0) * 0.9

    params = DetectionConfig(
        diameter_xy_um=3.0,
        diameter_z_um=3.0,
        threshold=0.01,
        min_volume_um3=10000.0,  # min too big
    )
    df, labels, seed_resp = find_blobs(image, params, (1.0, 1.0, 1.0), return_labels=True)

    assert len(df) == 0
    assert labels is not None
    assert np.all(labels == 0)


def test_find_blobs_removes_from_labels_blobs_that_have_a_volume_bigger_than_the_constraint():
    shape = (10, 10, 10)
    image = np.zeros(shape, dtype=np.float32)
    image[2:9, 2:9, 2:9] = give_me_a_smooth_blob((7, 7, 7), 20.0) * 0.9

    params = DetectionConfig(
        diameter_xy_um=15.0,
        diameter_z_um=15.0,
        threshold=0.01,
        min_volume_um3=1.0,
        max_volume_um3=5.0,  # max too small
    )

    df, labels, seed_resp = find_blobs(image, params, (1.0, 1.0, 1.0), return_labels=True)

    assert len(df) == 0
    assert labels is not None
    assert np.all(labels == 0)


def test_max_by_label_believe_it_or_not_finds_the_max_for_each_label():
    shape = (3, 3, 3)
    labels = np.zeros(shape, dtype=np.int32)
    values = np.zeros(shape, dtype=np.float32)

    labels[0, 0, 0] = 1
    labels[0, 0, 1] = 1
    values[0, 0, 0] = 2.5
    values[0, 0, 1] = 5.0

    labels[2, 2, 2] = 2
    labels[2, 2, 1] = 2
    values[2, 2, 2] = 10.2
    values[2, 2, 1] = 4.1

    labels[1, 1, 1] = 0  # labeled as background, so should be ignored
    values[1, 1, 1] = 99.0

    out = max_by_label(labels, values, n_lab=3)

    assert isinstance(out, np.ndarray)
    assert out.shape == (3,)
    assert out[0] == 0.0  # background is 0
    assert out[1] == 5.0
    assert out[2] == 10.2


def test_max_by_label_finds_nothing_if_there_is_only_background():
    shape = (3, 3, 3)
    labels = np.zeros(shape, dtype=np.int32)
    values = np.ones(shape, dtype=np.float32) * 5.0

    out = max_by_label(labels, values, n_lab=2)

    assert out.shape == (2,)
    assert np.all(out == 0.0)


def test_max_by_label_returns_the_peak_in_a_singleton_regions():
    labels = np.array([[[1, 2], [0, 0]], [[0, 0], [3, 0]]], dtype=np.int32)
    values = np.array([[[5.4, 9.6], [0.0, 0.0]], [[0.0, 0.0], [1.4, 0.0]]], dtype=np.float32)

    out = max_by_label(labels, values, n_lab=4)

    assert out[0] == 0.0  # background is zeroed
    assert out[1] == 5.4
    assert out[2] == 9.6
    assert out[3] == 1.4


def test_stats_by_label_gives_stats_for_each_region():
    shape = (5, 5, 5)
    labels = np.zeros(shape, dtype=np.int32)
    intensity = np.zeros(shape, dtype=np.float32)

    labels[1, 2, 3] = 1
    intensity[1, 2, 3] = 10.0

    labels[3, 1, 1] = 2
    labels[3, 2, 1] = 2
    intensity[3, 1, 1] = 5.0
    intensity[3, 2, 1] = 15.0

    stats = stats_by_label(labels, intensity, n_lab=3)

    expected_keys = {"n", "mean", "z", "y", "x", "max", "z_extent"}
    assert expected_keys.issubset(stats.keys())
    for _, arr in stats.items():
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (3,)

    assert stats["n"][0] == 0
    assert stats["max"][0] == 0.0
    assert stats["z_extent"][0] == 0

    assert stats["n"][1] == 1
    assert stats["mean"][1] == 10.0
    assert stats["max"][1] == 10.0
    assert stats["z"][1] == 1.0
    assert stats["y"][1] == 2.0
    assert stats["x"][1] == 3.0
    assert stats["z_extent"][1] == 1  # z_max - z_min + 1

    assert stats["n"][2] == 2
    assert stats["mean"][2] == 10.0  # (5.0 + 15.0) / 2 = 10.0
    assert stats["max"][2] == 15.0
    assert stats["z"][2] == 3.0  # in region 2 both voxels have z = 3
    # Intensity-weighted Y centroid: (5.0*1 + 15.0*2) / (5.0 + 15.0) = (5 + 30) / 20 = 35 / 20 = 1.75
    assert stats["y"][2] == pytest.approx(1.75)
    assert stats["x"][2] == 1.0
    assert stats["z_extent"][2] == 1  # both voxels at z=3, z_extent = 3 - 3 + 1 = 1


def test_stats_by_label_returns_everything_empty_on_empty_volume():
    labels = np.zeros((4, 4, 4), dtype=np.int32)
    intensity = np.random.rand(4, 4, 4).astype(np.float32)

    stats = stats_by_label(labels, intensity, n_lab=2)

    assert stats["n"].tolist() == [0, 0]
    assert stats["mean"].tolist() == [0.0, 0.0]
    assert stats["max"].tolist() == [0.0, 0.0]
    assert stats["z_extent"].tolist() == [0, 0]


def test_find_blobs_empty_after_stats_filtering():
    image = np.zeros((10, 10, 10), dtype=np.float32)

    image[2:9, 2:9, 2:9] = give_me_a_smooth_blob((7, 7, 7), 4.0) * 0.9

    params = DetectionConfig(
        diameter_xy_um=3.0,
        diameter_z_um=3.0,
        threshold=0.01,
        grow_frac=1.5,  # everything is smoothed, no peak above the others
    )
    voxel_dim = (1.0, 1.0, 1.0)

    df, labels, seed_resp = find_blobs(image, params, voxel_dim, return_labels=True)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert list(df.columns) == list(DETECTION_COLUMNS)
    assert labels is not None
    assert isinstance(labels, np.ndarray)
    assert np.all(labels == 0)
    assert len(seed_resp) > 0


def test_blob_params_defaults_crystallized():
    params = DetectionConfig()
    assert params.diameter_xy_um == 15.0
    assert params.diameter_z_um == 70.0
    assert params.threshold == 0.1
    assert params.split == 1.0
    assert params.grow_frac == 0.3
    assert params.min_volume_um3 == 200.0
    assert params.max_volume_um3 == 1e6


def test_blob_params_to_dict_does_what_it_says():
    params = DetectionConfig(threshold=0.5, min_volume_um3=100.0)
    d = params.model_dump()

    assert isinstance(d, dict)
    assert d["threshold"] == 0.5
    assert d["min_volume_um3"] == 100.0
    assert d["diameter_xy_um"] == 15.0  # default


def test_blob_params_from_dict():
    params = DetectionConfig(**{"diameter_xy_um": 10.0, "threshold": 0.2, "grow_frac": 0.4})

    assert params.diameter_xy_um == 10.0
    assert params.threshold == 0.2
    assert params.grow_frac == 0.4
    assert params.diameter_z_um == 70.0  # default


def test_blob_params_from_dict_ignores_extra_keys():
    params = DetectionConfig(
        **{
            "threshold": 0.3,
            "unknown_parameter": 999,
            "another_bogus_key": "test",
        }
    )

    assert params.threshold == 0.3
    assert not hasattr(params, "unknown_parameter")


def test_blob_params_from_dict_handles_empty_dict():
    params_empty = DetectionConfig(**{})
    assert params_empty.threshold == 0.1  # default


def test_log_response_exact_parity_including_thin_dimensions():
    rng = np.random.default_rng(7)
    cfg = DetectionConfig(diameter_xy_um=15.0, diameter_z_um=70.0)
    voxel = (18.138, 2.812, 2.812)

    for shape in ((12, 32, 32), (1, 16, 16), (5, 2, 1), (2, 1, 3)):
        vol = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
        s_ref, r_ref = log_response_reference(vol, cfg, voxel)
        s_opt, r_opt = log_response(vol, cfg, voxel)
        np.testing.assert_array_equal(s_opt, s_ref)
        np.testing.assert_allclose(r_opt, r_ref, rtol=1e-5, atol=1e-6)


def test_find_seeds_exact_parity_peaks_plateaus_borders_and_dense_fallback():
    rng = np.random.default_rng(19)
    response = rng.uniform(-0.1, 0.25, size=(14, 28, 28)).astype(np.float32)
    # Add explicit border peaks and a 2-voxel exact plateau tie
    response[0, 0, 0] = 0.9
    response[13, 27, 27] = 0.85
    response[7, 14, 14] = 0.95
    response[7, 14, 15] = 0.95

    cfg = DetectionConfig(diameter_xy_um=12.0, diameter_z_um=40.0, threshold=0.2, split=1.0)
    voxel = (18.138, 2.812, 2.812)

    seeds_ref = find_seeds_reference(response, cfg, voxel)
    seeds_opt = find_seeds(response, cfg, voxel)
    np.testing.assert_array_equal(seeds_opt, seeds_ref)

    # Dense fallback when > 25% of voxels exceed threshold
    seeds_ref_dense = find_seeds_reference(response, cfg, voxel, threshold=-0.05)
    seeds_opt_dense = find_seeds(response, cfg, voxel, threshold=-0.05)
    np.testing.assert_array_equal(seeds_opt_dense, seeds_ref_dense)


def test_watershed_from_seeds_exact_parity_isolated_touching_and_noise_islands():
    shape = (14, 32, 32)
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    smoothed = np.zeros(shape, dtype=np.float32)
    # Isolated blob 1
    smoothed += np.exp(-((zz - 3) ** 2 + (yy - 6) ** 2 + (xx - 6) ** 2) / 4.0).astype(np.float32)
    # Touching pair (blobs 2 & 3 sharing one connected component)
    smoothed += 0.9 * np.exp(-((zz - 7) ** 2 + (yy - 16) ** 2 + (xx - 14) ** 2) / 6.0).astype(np.float32)
    smoothed += 0.85 * np.exp(-((zz - 7) ** 2 + (yy - 16) ** 2 + (xx - 18) ** 2) / 6.0).astype(np.float32)
    # 0-seed noise island above threshold (must remain 0)
    smoothed[11:13, 25:28, 25:28] = 0.5

    seeds = np.array([[3, 6, 6], [7, 16, 14], [7, 16, 18]], dtype=np.int64)
    cfg = DetectionConfig(grow_frac=0.2)

    labels_ref = watershed_from_seeds_reference(smoothed, seeds, cfg)
    labels_opt = watershed_from_seeds(smoothed, seeds, cfg)
    np.testing.assert_array_equal(labels_opt, labels_ref)
    assert np.all(labels_opt[11:13, 25:28, 25:28] == 0)


def test_find_blobs_cpu_opt_matches_cpu_ref_with_labels_and_volume_filter():
    shape = (16, 40, 40)
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    vol = np.zeros(shape, dtype=np.float32)
    vol += 0.9 * np.exp(-((zz - 5) ** 2 / 3.0 + (yy - 12) ** 2 / 6.0 + (xx - 12) ** 2 / 6.0)).astype(
        np.float32
    )
    vol += 0.8 * np.exp(-((zz - 10) ** 2 / 3.0 + (yy - 25) ** 2 / 6.0 + (xx - 24) ** 2 / 6.0)).astype(
        np.float32
    )
    vol += 0.75 * np.exp(-((zz - 10) ** 2 / 3.0 + (yy - 25) ** 2 / 6.0 + (xx - 29) ** 2 / 6.0)).astype(
        np.float32
    )

    cfg = DetectionConfig(
        diameter_xy_um=12.0,
        diameter_z_um=40.0,
        threshold=0.05,
        min_volume_um3=500.0,
        max_volume_um3=50000.0,
    )
    voxel = (18.138, 2.812, 2.812)

    df_ref, lab_ref, resp_ref = find_blobs(vol, cfg, voxel, return_labels=True, backend="cpu_ref")
    df_opt, lab_opt, resp_opt = find_blobs(vol, cfg, voxel, return_labels=True, backend="cpu_opt")

    pd.testing.assert_frame_equal(df_opt, df_ref, check_exact=False, rtol=1e-5, atol=1e-6)
    assert lab_ref is not None and lab_opt is not None
    np.testing.assert_array_equal(lab_opt, lab_ref)
    np.testing.assert_allclose(resp_opt, resp_ref, rtol=1e-5, atol=1e-6)
