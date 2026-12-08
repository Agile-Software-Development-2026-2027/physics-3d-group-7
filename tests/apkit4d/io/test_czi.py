from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.roi import RegionOfInterest
from apkit4d.io.czi import (
    CziInfo,
    CziSource,
    PrefetchingFrameReader,
    _parse_iso,
    save_cropped_czi,
    suggest_z_range,
)


@pytest.fixture
def mock_czi(monkeypatch, tmp_path):
    """Create a fake CZI file and replace the real CZI reader."""
    path = tmp_path / "sample.czi"
    path.touch()

    scene = MagicMock()
    scene.sizes = {
        "T": 3,
        "Z": 5,
        "Y": 20,
        "X": 30,
        "C": 2,
    }

    # Scales are defined in meters
    scene.coord_scales = {
        "X": 0.5e-6,
        "Y": 0.5e-6,
        "Z": 2e-6,
    }

    scene.dtype = np.dtype("uint16")

    reader = MagicMock()
    reader.scenes = [scene]

    # Simulate image data with zeros, since pixel values are not relevant to these tests
    reader.asarray.return_value = np.zeros((5, 20, 30), dtype=np.uint16)

    # Simulate a CZI file without time interval metadata
    reader.metadata.return_value = "<Metadata />"
    reader.attachments.return_value = []
    reader.subblocks.return_value = []

    # Replace the real CZI reader with a mock to avoid opening actual files during tests
    monkeypatch.setattr(
        "apkit4d.io.czi.czifile.CziFile",
        lambda path: reader,
    )

    return path, reader


@pytest.mark.parametrize("path_type", [str, Path])
def test_path_types(mock_czi, path_type):
    path, _ = mock_czi

    source = CziSource(path_type(path))

    assert source.path == path
    source.close()


def test_file_not_found(tmp_path):
    path = tmp_path / "missing.czi"

    with pytest.raises(FileNotFoundError):
        CziSource(path)


def test_metadata(mock_czi):
    path, _ = mock_czi
    source = CziSource(path)

    assert source.info.path == str(path)
    assert source.info.n_t == 3
    assert source.info.n_z == 5
    assert source.info.n_y == 20
    assert source.info.n_x == 30
    assert source.info.n_c == 2
    assert source.info.dtype == "uint16"
    assert source.info.dt_s is None
    assert source.info.dt_source == "not found"

    assert source.info.px_size_x == pytest.approx(0.5)
    assert source.info.px_size_y == pytest.approx(0.5)
    assert source.info.px_size_z == pytest.approx(2.0)

    # Verify the voxel size is returned in (Z, Y, X) order
    assert source.info.voxel == pytest.approx((2.0, 0.5, 0.5))

    source.close()


@pytest.mark.parametrize("channel", [0, 1])
def test_valid_channel(mock_czi, channel):
    path, reader = mock_czi
    source = CziSource(path, channel=channel)

    source.read()

    reader.asarray.assert_called_once_with(T=0, C=channel)
    source.close()


@pytest.mark.parametrize("channel", [-1, 2, 10])
def test_invalid_channel(mock_czi, channel):
    path, reader = mock_czi

    with pytest.raises(ValueError):
        CziSource(path, channel=channel)

    reader.close.assert_called_once()


@pytest.mark.parametrize("axis", ["Z", "Y", "X"])
def test_missing_required_axis(mock_czi, axis):
    path, reader = mock_czi
    del reader.scenes[0].sizes[axis]

    with pytest.raises(ValueError):
        CziSource(path)

    reader.close.assert_called_once()


def test_unsupported_lightfield_data(mock_czi):
    path, reader = mock_czi
    del reader.scenes[0].sizes["Z"]
    reader.scenes[0].sizes["H"] = 5

    with pytest.raises(ValueError, match="Unsupported CZI data"):
        CziSource(path)

    reader.close.assert_called_once()


@pytest.mark.parametrize("t", [0, 2])
def test_valid_time_point(mock_czi, t):
    path, reader = mock_czi
    source = CziSource(path)

    source.read(t=t)

    reader.asarray.assert_called_once_with(T=t, C=0)
    source.close()


@pytest.mark.parametrize("t", [-1, 3, 10])
def test_invalid_time_point(mock_czi, t):
    path, reader = mock_czi
    source = CziSource(path)

    with pytest.raises(IndexError):
        source.read(t)

    reader.asarray.assert_not_called()
    source.close()


@pytest.mark.parametrize(
    ("sizes", "expected_kwargs"),
    [
        ({"T": 3, "Z": 5, "Y": 20, "X": 30}, {"T": 1}),
        ({"C": 2, "Z": 5, "Y": 20, "X": 30}, {"C": 1}),
        ({"Z": 5, "Y": 20, "X": 30}, {}),
    ],
)
def test_read_optional_axes(mock_czi, sizes, expected_kwargs):
    """Verify that read() passes only available axes to the CZI reader."""
    path, reader = mock_czi
    reader.scenes[0].sizes = sizes

    channel = 1 if "C" in sizes else 0
    source = CziSource(path, channel=channel)

    source.read(t=1 if "T" in sizes else 0)

    reader.asarray.assert_called_once_with(**expected_kwargs)
    source.close()


@pytest.mark.parametrize("z_scale", [None, np.nan, np.inf])
def test_invalid_z_calibration(mock_czi, z_scale):
    path, reader = mock_czi

    if z_scale is None:
        del reader.scenes[0].coord_scales["Z"]
    else:
        reader.scenes[0].coord_scales["Z"] = z_scale

    with pytest.raises(ValueError, match="Z spatial calibration"):
        CziSource(path)

    reader.close.assert_called_once()


def test_missing_xy_calibration(mock_czi):
    path, reader = mock_czi
    reader.scenes[0].coord_scales = {"Z": 2e-6}

    source = CziSource(path)

    assert np.isnan(source.info.px_size_x)
    assert np.isnan(source.info.px_size_y)
    assert source.info.px_size_z == pytest.approx(2.0)

    source.close()


def test_time_increment_from_metadata(mock_czi):
    path, reader = mock_czi

    reader.metadata.return_value = """
    <Metadata>
        <Information>
            <Image>
                <Dimensions>
                    <T>
                        <Positions>
                            <Interval>
                                <Increment>2.5</Increment>
                            </Interval>
                        </Positions>
                    </T>
                </Dimensions>
            </Image>
        </Information>
    </Metadata>
    """

    source = CziSource(path)

    assert source.info.dt_s == pytest.approx(2.5)
    assert source.info.dt_source == "metadata (T Increment)"

    source.close()


def test_single_time_point(mock_czi):
    path, reader = mock_czi
    reader.scenes[0].sizes["T"] = 1

    source = CziSource(path)

    assert source.info.n_t == 1
    assert source.info.dt_s is None
    assert source.info.dt_source == "single frame"

    source.close()


def test_as_dask(mock_czi):
    path, reader = mock_czi
    source = CziSource(path)

    array = source.as_dask()

    assert array.shape == (3, 5, 20, 30)
    assert array.dtype == np.dtype("uint16")

    # Verify that image data is not loaded until compute() is called
    reader.asarray.assert_not_called()

    result = array.compute()

    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 5, 20, 30)
    assert reader.asarray.call_count == 3

    source.close()


def test_read_after_close(mock_czi):
    path, reader = mock_czi
    source = CziSource(path)

    source.close()

    with pytest.raises(ValueError, match="closed CZI file"):
        source.read()

    reader.asarray.assert_not_called()


def test_close(mock_czi):
    path, reader = mock_czi
    source = CziSource(path)

    source.close()
    source.close()

    reader.close.assert_called_once()


def test_parse_iso():
    result = _parse_iso("2026-10-22T12:30:45.1234567Z")

    assert result == datetime(2026, 10, 22, 12, 30, 45, 123456)


def test_time_increment_from_timestamps(mock_czi):
    path, reader = mock_czi

    # Simulate a CZI attachment containing timestamps
    attachment = MagicMock()
    attachment.attachment_entry.name = "TimeStamps"
    attachment.data.return_value = [0.0, 2.0, 4.0]

    reader.attachments.return_value = [attachment]

    source = CziSource(path)

    assert source.info.dt_s == pytest.approx(2.0)
    assert source.info.dt_source == "TimeStamps attachment"

    source.close()


def test_time_increment_from_acquisition(mock_czi):
    path, reader = mock_czi

    subblock1 = MagicMock()
    subblock1.directory_entry.dims = ["T", "Z", "C"]
    subblock1.directory_entry.start = [0, 0, 0]
    subblock1.metadata.return_value = "<AcquisitionTime>2026-10-22T12:00:00</AcquisitionTime>"

    subblock2 = MagicMock()
    subblock2.directory_entry.dims = ["T", "Z", "C"]
    subblock2.directory_entry.start = [2, 0, 0]
    subblock2.metadata.return_value = "<AcquisitionTime>2026-10-22T12:00:06</AcquisitionTime>"

    reader.subblocks.return_value = [subblock1, subblock2]

    source = CziSource(path)

    assert source.info.dt_s == pytest.approx(3.0)
    assert source.info.dt_source == "AcquisitionTime of volumes"

    source.close()


@pytest.mark.parametrize("increment", ["0", "-2", "invalid"])
def test_invalid_time_increment(mock_czi, increment):
    path, reader = mock_czi

    reader.metadata.return_value = (
        "<Metadata><Information><Image><Dimensions><T>"
        "<Positions><Interval>"
        f"<Increment>{increment}</Increment>"
        "</Interval></Positions>"
        "</T></Dimensions></Image></Information></Metadata>"
    )

    source = CziSource(path)

    assert source.info.dt_s is None
    assert source.info.dt_source == "not found"

    source.close()


def test_suggest_z_range():
    volume = np.ones((5, 4, 4))
    volume[2] = 100

    z_min, z_max, profile = suggest_z_range(volume)

    assert 0 <= z_min <= z_max < 5
    assert profile.shape == (5,)
    assert profile[2] == pytest.approx(100)


@pytest.mark.parametrize("shape", [(4, 4), (2, 3, 4, 5)])
def test_suggest_z_range_invalid_dimensions(shape):
    volume = np.zeros(shape)

    with pytest.raises(ValueError, match="Expected a 3D volume"):
        suggest_z_range(volume)


def test_suggest_z_range_empty_volume():
    volume = np.zeros((0, 4, 4))

    with pytest.raises(ValueError, match="Volume must not be empty"):
        suggest_z_range(volume)


def test_prefetching_frame_reader_order_early_close_and_error():
    class _FakeSource:
        def __init__(self, fail_at: int | None = None) -> None:
            self.fail_at = fail_at
            self.read_calls: list[int] = []

        def read(self, t: int = 0) -> np.ndarray:
            self.read_calls.append(t)
            if self.fail_at is not None and t == self.fail_at:
                raise RuntimeError(f"read failed at {t}")
            return np.full((2, 3, 3), t, dtype=np.uint16)

    # Full in-order consumption
    src = _FakeSource()
    with PrefetchingFrameReader(src, [0, 1, 2, 3, 4], max_prefetch=2) as reader:
        out = [(t, int(vol[0, 0, 0])) for t, vol in reader]
    assert out == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

    # Early exit does not deadlock the producer thread
    src_early = _FakeSource()
    with PrefetchingFrameReader(src_early, range(20), max_prefetch=2) as reader:
        first_two = []
        for t, vol in reader:
            first_two.append((t, int(vol[0, 0, 0])))
            if len(first_two) == 2:
                break
    assert first_two == [(0, 0), (1, 1)]

    # Background read errors propagate cleanly to the consumer
    src_err = _FakeSource(fail_at=2)
    with (
        pytest.raises(RuntimeError, match="read failed at 2"),
        PrefetchingFrameReader(src_err, [0, 1, 2, 3], max_prefetch=2) as reader,
    ):
        list(reader)

    with pytest.raises(ValueError, match="max_prefetch"):
        PrefetchingFrameReader(src, [0], max_prefetch=0)


class _InMemoryVolumeSource:
    def __init__(self, data: np.ndarray, *, voxel_zyx=(2.0, 0.5, 0.5), dt_s: float | None = 0.25):
        self._data = data
        self.info = CziInfo(
            path="memory.czi",
            n_t=int(data.shape[0]),
            n_z=int(data.shape[1]),
            n_y=int(data.shape[2]),
            n_x=int(data.shape[3]),
            n_c=1,
            dtype=str(data.dtype),
            px_size_x=float(voxel_zyx[2]),
            px_size_y=float(voxel_zyx[1]),
            px_size_z=float(voxel_zyx[0]),
            dt_s=dt_s,
            dt_source="memory",
        )

    def read(self, t: int) -> np.ndarray:
        return self._data[t]


def test_save_cropped_czi_crops_space_and_time_and_roundtrips(tmp_path):
    data = np.arange(5 * 6 * 8 * 10, dtype=np.uint16).reshape(5, 6, 8, 10)
    source = _InMemoryVolumeSource(data, voxel_zyx=(2.0, 0.5, 0.5), dt_s=0.25)
    roi = RegionOfInterest(x_min=1.0, x_max=3.0, y_min=1.0, y_max=2.5, z_min=2.0, z_max=6.0)
    frame_range = FrameRange(1, 3)
    progress_calls: list[tuple[int, int]] = []

    out_path = tmp_path / "cropped.czi"
    written = save_cropped_czi(
        source,
        out_path,
        roi=roi,
        frame_range=frame_range,
        progress=lambda done, total: progress_calls.append((done, total)),
    )

    assert written == out_path
    assert out_path.is_file()
    assert progress_calls == [(1, 3), (2, 3), (3, 3)]

    slices, _ = roi.to_voxel_slices((6, 8, 10), (2.0, 0.5, 0.5))
    reopened = CziSource(out_path)
    try:
        assert reopened.info.n_t == 3
        assert reopened.info.n_z == slices[0].stop - slices[0].start
        assert reopened.info.n_y == slices[1].stop - slices[1].start
        assert reopened.info.n_x == slices[2].stop - slices[2].start
        assert reopened.info.dtype == "uint16"
        assert reopened.info.px_size_x == pytest.approx(0.5)
        assert reopened.info.px_size_y == pytest.approx(0.5)
        assert reopened.info.px_size_z == pytest.approx(2.0)
        assert reopened.info.dt_s == pytest.approx(0.25)

        for out_t, src_t in enumerate(range(1, 4)):
            assert np.array_equal(reopened.read(out_t), data[src_t][slices])
    finally:
        reopened.close()


def test_save_cropped_czi_single_frame_full_volume(tmp_path):
    data = np.arange(4 * 3 * 5 * 6, dtype=np.uint16).reshape(4, 3, 5, 6)
    source = _InMemoryVolumeSource(data, dt_s=1.5)
    out_path = tmp_path / "single_frame.czi"

    save_cropped_czi(source, out_path, roi=None, frame_range=FrameRange(2, 2))

    reopened = CziSource(out_path)
    try:
        assert reopened.info.n_t == 1
        assert reopened.info.n_z == 3
        assert reopened.info.n_y == 5
        assert reopened.info.n_x == 6
        assert reopened.info.dt_s is None
        assert reopened.info.dt_source == "single frame"
        assert np.array_equal(reopened.read(0), data[2])
    finally:
        reopened.close()


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_save_cropped_czi_supports_uint8_and_float32(tmp_path, dtype):
    data = np.arange(2 * 3 * 4 * 5, dtype=dtype).reshape(2, 3, 4, 5)
    source = _InMemoryVolumeSource(data)
    out_path = tmp_path / f"typed_{np.dtype(dtype).name}.czi"

    save_cropped_czi(source, out_path)

    reopened = CziSource(out_path)
    try:
        assert reopened.info.dtype == np.dtype(dtype).name
        assert np.array_equal(reopened.read(0), data[0])
        assert np.array_equal(reopened.read(1), data[1])
    finally:
        reopened.close()


def test_save_cropped_czi_validates_inputs_and_cleans_up(tmp_path):
    empty_source = _InMemoryVolumeSource(np.zeros((0, 3, 4, 5), dtype=np.uint16))
    with pytest.raises(ValueError, match="empty recording"):
        save_cropped_czi(empty_source, tmp_path / "empty.czi")

    valid_source = _InMemoryVolumeSource(np.zeros((2, 3, 4, 5), dtype=np.uint16))
    with pytest.raises(ValueError, match="out of bounds"):
        save_cropped_czi(valid_source, tmp_path / "oob.czi", frame_range=FrameRange(0, 5))

    bad_dtype_source = _InMemoryVolumeSource(np.zeros((2, 3, 4, 5), dtype=np.bool_))
    dest = tmp_path / "bad_dtype.czi"
    with pytest.raises(ValueError, match="Unsupported pixel dtype"):
        save_cropped_czi(bad_dtype_source, dest)
    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []
