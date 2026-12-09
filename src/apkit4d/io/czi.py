import math
import os
import queue
import re
import tempfile
import threading
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import czifile
import dask.array as da
import numpy as np
from dask import delayed
from pylibCZIrw import czi as pylibczi

from apkit4d.core.frame_range import FrameRange
from apkit4d.core.roi import RegionOfInterest
from apkit4d.gui.constants.application import CZI_SUFFIX


@dataclass
class CziInfo:
    """Stores metadata of a CZI microscopy acquisition.

    Attributes:
        path: Path to the CZI file.
        n_t: Number of time points.
        n_z: Number of Z slices.
        n_y: Image height in pixels.
        n_x: Image width in pixels.
        n_c: Number of channels.
        dtype: Pixel data type.
        px_size_x: Pixel size along X in µm.
        px_size_y: Pixel size along Y in µm.
        px_size_z: Voxel spacing along Z in µm.
        dt_s: Time interval in seconds, if available.
        dt_source: Source of the time interval.
    """

    path: str
    n_t: int
    n_z: int
    n_y: int
    n_x: int
    n_c: int
    dtype: str

    px_size_x: float
    px_size_y: float
    px_size_z: float

    dt_s: float | None
    dt_source: str

    @property
    def voxel(self) -> tuple[float, float, float]:
        """Returns the physical voxel size.

        Returns:
            Voxel size (Z, Y, X) in micrometers.
        """
        return self.px_size_z, self.px_size_y, self.px_size_x


def _parse_iso(value: str) -> datetime:
    """Parse a Zeiss ISO timestamp with seven fractional digits.

    Args:
        value: Timestamp stored in CZI metadata.

    Returns:
        Parsed acquisition timestamp.
    """
    value = value.strip().rstrip("Z")

    if "." in value:
        head, fraction = value.split(".")
        value = f"{head}.{fraction[:6]}"

    return datetime.fromisoformat(value)


class CziSource:
    """
    Provide access to microscopy data from a CZI file.
    """

    def __init__(self, path: str | Path, channel: int = 0):
        """Opens a CZI file and loads its metadata.

        Args:
            path: Path to the CZI file.
            channel: Channel index to read. Defaults to 0.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required axes are missing or the channel is invalid.
        """
        self.path = Path(path)
        self.channel = channel
        self._lock = threading.Lock()
        self._closed = False

        if not self.path.is_file():
            raise FileNotFoundError(f"CZI file not found: {self.path}")

        self._czi = czifile.CziFile(self.path)

        try:
            scene = self._czi.scenes[0]
            sizes = scene.sizes

            # Reject raw lightfield data without a reconstructed Z axis.
            if "Z" not in sizes and "H" in sizes:
                raise ValueError(
                    "Unsupported CZI data: H axis detected without Z axis. "
                    "Expected a reconstructed 3D volume."
                )

            # Store axis dimensions for selecting time points and channels.
            self._dims = sizes

            # Valid 3D volume must contain Z, Y and X axes.
            required_axes = {"Z", "Y", "X"}
            missing_axes = required_axes - sizes.keys()

            if missing_axes:
                raise ValueError(f"CZI file is missing required axes: {sorted(missing_axes)}")

            n_channels = sizes.get("C", 1)

            # Check that the selected channel exists.
            if self.channel < 0 or self.channel >= n_channels:
                raise ValueError(f"Invalid channel {self.channel}. Available channels: 0-{n_channels - 1}")

            # CZI spatial calibration is stored in meters.
            # Convert it to micrometers, as expected by CziInfo.
            meters_to_um = 1e6

            scales = scene.coord_scales

            # Z calibration must be finite.
            if not np.isfinite(scales.get("Z", np.nan)):
                raise ValueError("CZI file is missing valid Z spatial calibration.")

            time_interval, time_source = self._read_dt(sizes.get("T", 1))

            self.info = CziInfo(
                path=str(self.path),
                n_t=sizes.get("T", 1),
                n_z=sizes["Z"],
                n_y=sizes["Y"],
                n_x=sizes["X"],
                n_c=n_channels,
                dtype=str(scene.dtype),
                px_size_x=scales.get("X", np.nan) * meters_to_um,
                px_size_y=scales.get("Y", np.nan) * meters_to_um,
                px_size_z=scales["Z"] * meters_to_um,
                dt_s=time_interval,
                dt_source=time_source,
            )

        except Exception:
            self.close()
            raise

    def _read_dt_increment(self) -> float | None:
        """Read the fixed time increment from CZI metadata."""
        with suppress(ET.ParseError, ValueError, TypeError):
            root = ET.fromstring(self._czi.metadata())

            increment = root.find(".//Information/Image/Dimensions/T/Positions/Interval/Increment")

            if increment is not None and increment.text is not None:
                dt_s = float(increment.text)

                if dt_s > 0:
                    return dt_s

        return None

    def _read_dt_timestamps(self) -> float | None:
        """Read the median time interval from the TimeStamps attachment."""
        try:
            for attachment in self._czi.attachments():
                if attachment.attachment_entry.name == "TimeStamps":
                    timestamps = np.asarray(attachment.data(), dtype=float)

                    if len(timestamps) > 1:
                        return float(np.median(np.diff(timestamps)))

        except Exception:
            pass

        return None

    def _read_dt_acquisition(self, n_t: int) -> float | None:
        """Calculate the time interval from acquisition timestamps.

        Args:
            n_t: Number of time frames.

        Returns:
            Average time interval in seconds, if available.
        """
        try:
            acquisition_times = {}

            for subblock in self._czi.subblocks():
                entry = subblock.directory_entry
                coordinates = dict(zip(entry.dims, entry.start, strict=True))

                if coordinates.get("Z") != 0:
                    continue

                if coordinates.get("C", 0) != self.channel:
                    continue

                t = coordinates.get("T", 0)

                if t not in (0, n_t - 1):
                    continue

                metadata = subblock.metadata()
                match = re.search(r"<AcquisitionTime>([^<]+)", metadata)

                if match is not None:
                    acquisition_times[t] = _parse_iso(match.group(1))

                if len(acquisition_times) == 2:
                    break

            if len(acquisition_times) == 2:
                span = (acquisition_times[n_t - 1] - acquisition_times[0]).total_seconds()

                if span > 0:
                    return span / (n_t - 1)

        except Exception:
            pass

        return None

    def _read_dt(self, n_t: int) -> tuple[float | None, str]:
        """Read the time interval between consecutive frames.

        Args:
            n_t: Number of time frames.

        Returns:
            Time interval in seconds and its metadata source.
        """
        if n_t < 2:
            return None, "single frame"

        increment = self._read_dt_increment()
        if increment is not None:
            return increment, "metadata (T Increment)"

        timestamps = self._read_dt_timestamps()
        if timestamps is not None:
            return timestamps, "TimeStamps attachment"

        acquisition = self._read_dt_acquisition(n_t)
        if acquisition is not None:
            return acquisition, "AcquisitionTime of volumes"

        return None, "not found"

    def read(self, t: int = 0) -> np.ndarray:
        """Read a single 3D volume at the specified time point.

        Args:
            t: Time point index. Defaults to 0.

        Returns:
            NumPy array containing the selected 3D volume.

        Raises:
            IndexError: If the time point is out of range.
            ValueError: If the CZI file is already closed.
        """
        # Select only axes that are present in the CZI file.
        with self._lock:
            if self._closed:
                raise ValueError("Cannot read from a closed CZI file.")

            # Check that the requested time point exists.
            if t < 0 or t >= self.info.n_t:
                raise IndexError(f"Invalid time point {t}. Available time points: 0-{self.info.n_t - 1}")

            if "T" in self._dims and "C" in self._dims:
                return self._czi.asarray(T=t, C=self.channel)

            if "T" in self._dims:
                return self._czi.asarray(T=t)

            if "C" in self._dims:
                return self._czi.asarray(C=self.channel)

            return self._czi.asarray()

    def as_dask(self) -> da.Array:
        """Create a lazy 4D array of the CZI acquisition.

        Returns:
            Dask array with shape (T, Z, Y, X).
        """
        info = self.info
        shape = (info.n_z, info.n_y, info.n_x)
        frames = [
            da.from_delayed(
                delayed(self.read)(t),
                shape=shape,
                dtype=info.dtype,
            )
            for t in range(info.n_t)
        ]

        return da.stack(frames)

    def close(self) -> None:
        """Close the CZI file and release its resources."""
        with self._lock:
            if not self._closed:
                self._czi.close()
                self._closed = True


def suggest_z_range(vol: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Suggest a useful Z range based on image intensity.

    Args:
        vol: 3D image volume with shape (Z, Y, X).

    Returns:
        Minimum Z index, maximum Z index, and intensity profile.

    Raises:
        ValueError: If the volume has invalid dimensions or is empty.
    """
    if vol.ndim != 3:
        raise ValueError("Expected a 3D volume with shape (Z, Y, X)")

    if any(size == 0 for size in vol.shape):
        raise ValueError("Volume must not be empty")

    n_z = vol.shape[0]

    profile = np.percentile(vol.reshape(n_z, -1), 99, axis=1)

    # A single Z slice cannot define a range.
    if n_z == 1:
        return 0, 0, profile

    threshold = np.percentile(profile, 20) * 1.5
    above_threshold = np.where(profile > threshold)[0]

    z_min = max(0, int(above_threshold[0]) - 1) if len(above_threshold) else 0

    gradient = np.gradient(profile)
    gradient_threshold = np.percentile(gradient, 90)

    z_max = n_z - 1

    for z in range(n_z - 1, n_z // 2, -1):
        if gradient[z] < gradient_threshold:
            z_max = z
            break

    if z_min >= z_max:
        z_min, z_max = 0, n_z - 1

    return z_min, z_max, profile


class _ReadableFrameSource(Protocol):
    """Minimal protocol for sequential frame readers supported by ``PrefetchingFrameReader``."""

    def read(self, t: int = 0) -> np.ndarray: ...


_PREFETCH_SENTINEL: object = object()


class PrefetchingFrameReader:
    """Asynchronous sequential frame prefetcher backed by a background thread and bounded queue.

    Overlaps CZI disk reads and decompression with downstream CPU/GPU compute by reading
    up to ``max_prefetch`` frames ahead. Supports early termination via ``close()`` or
    context-manager exit without deadlocking the producer thread.
    """

    def __init__(
        self,
        source: _ReadableFrameSource,
        frames: Iterable[int],
        *,
        max_prefetch: int = 4,
    ) -> None:
        """Initialize the prefetching reader.

        Args:
            source: Frame source exposing ``read(t) -> np.ndarray`` (e.g. ``CziSource``).
            frames: Ordered iterable of frame indices to read.
            max_prefetch: Maximum number of decoded volumes buffered ahead of consumption.
        """
        if max_prefetch < 1:
            raise ValueError("max_prefetch must be >= 1")
        self._source = source
        self._frames = list(frames)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_prefetch)
        self._stop_event = threading.Event()
        self._started = False
        self._closed = False
        self._thread: threading.Thread | None = None

    def _producer_loop(self) -> None:
        try:
            for frame_idx in self._frames:
                if self._stop_event.is_set():
                    break
                volume = self._source.read(frame_idx)
                while not self._stop_event.is_set():
                    try:
                        self._queue.put((frame_idx, volume), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            while not self._stop_event.is_set():
                try:
                    self._queue.put(exc, timeout=0.05)
                    break
                except queue.Full:
                    continue
        finally:
            while True:
                try:
                    self._queue.put(_PREFETCH_SENTINEL, timeout=0.05)
                    break
                except queue.Full:
                    if self._stop_event.is_set():
                        # Drain one item so sentinel fits if consumer already stopped
                        with suppress(queue.Empty):
                            self._queue.get_nowait()

    def _ensure_started(self) -> None:
        if not self._started and not self._closed:
            self._started = True
            self._thread = threading.Thread(
                target=self._producer_loop,
                name="PrefetchingFrameReader",
                daemon=True,
            )
            self._thread.start()

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        self._ensure_started()
        try:
            while True:
                item = self._queue.get()
                if item is _PREFETCH_SENTINEL:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.close()

    def close(self) -> None:
        """Stop prefetching early and join the background producer thread."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            # Drain buffered items so producer can exit immediately
            while self._thread.is_alive():
                with suppress(queue.Empty):
                    self._queue.get_nowait()
                self._thread.join(timeout=0.05)

    def __enter__(self) -> PrefetchingFrameReader:
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class _ReadableVolumeSource(Protocol):
    """Minimal recording contract needed to export a spatial/temporal ROI to CZI."""

    @property
    def info(self) -> CziInfo: ...

    def read(self, t: int) -> np.ndarray: ...


def _resolve_writable_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    """Return the native-endian NumPy scalar dtype supported by `pylibCZIrw`."""

    normalized = np.dtype(dtype).newbyteorder("<")

    if normalized not in pylibczi.CziWriter.GRAY_MAPPING:
        raise ValueError(f"Unsupported pixel dtype for CZI export: {dtype}")

    return normalized


def _scale_um_to_meters(size_um: float) -> float:
    """Convert positive finite spacing in micrometers to meters (0.0 if unavailable)."""

    if math.isfinite(size_um) and size_um > 0.0:
        return float(size_um) * 1e-6

    return 0.0


def _write_time_interval_metadata(czi_path: Path, dt_s: float) -> None:
    """Populate `Information/Image/Dimensions/T` interval metadata via `pylibCZIrw`."""

    with pylibczi.edit_czi(str(czi_path)) as editor, editor.edit_session() as builder:
        root = ET.fromstring(builder.get_xml())
        dimensions = root.find(".//Information/Image/Dimensions")

        if dimensions is None:
            image = root.find(".//Information/Image")

            if image is None:
                return

            dimensions = ET.SubElement(image, "Dimensions")

        t_el = dimensions.find("T")
        if t_el is None:
            t_el = ET.SubElement(dimensions, "T")

        positions = t_el.find("Positions")
        if positions is None:
            positions = ET.SubElement(t_el, "Positions")

        interval = positions.find("Interval")
        if interval is None:
            interval = ET.SubElement(positions, "Interval")

        increment = interval.find("Increment")
        if increment is None:
            increment = ET.SubElement(interval, "Increment")
        increment.text = repr(float(dt_s))

        timespan = interval.find("TimeSpan")
        if timespan is None:
            timespan = ET.SubElement(interval, "TimeSpan")

        value_el = timespan.find("Value")
        if value_el is None:
            value_el = ET.SubElement(timespan, "Value")
        value_el.text = repr(float(dt_s))

        unit_el = timespan.find("DefaultUnitFormat")
        if unit_el is None:
            unit_el = ET.SubElement(timespan, "DefaultUnitFormat")
        unit_el.text = "s"

        builder.set_xml(ET.tostring(root, encoding="unicode"))


def save_cropped_czi(
    source: _ReadableVolumeSource,
    output_path: str | Path,
    *,
    roi: RegionOfInterest | None = None,
    frame_range: FrameRange | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Write a spatial and temporal subset of `source` to a new CZI file using `pylibCZIrw`.

    Reads frames sequentially from `source`, applies the optional 3D `roi` crop,
    and writes a self-contained uncompressed `.czi` file preserving voxel spacing,
    pixel dtype, and time interval metadata.

    Args:
        source: Open recording providing `info` and `read(t)`.
        output_path: Destination `.czi` file path.
        roi: Optional 3D spatial Region of Interest in micrometers. If `None`,
            the full spatial volume is exported.
        frame_range: Optional zero-based inclusive frame range. If `None`, all
            frames in `source` are exported.
        progress: Optional callback invoked after each frame with `(done, total)`.

    Returns:
        The destination `Path` written.

    Raises:
        ValueError: If the recording has no frames, `frame_range` is out of bounds,
            a frame is not 3D, or the pixel dtype is unsupported for CZI export.
    """
    info = source.info
    if info.n_t <= 0:
        raise ValueError("Cannot export CZI from an empty recording.")

    selected_range = FrameRange.full(info.n_t) if frame_range is None else frame_range
    if selected_range.start < 0 or selected_range.end >= info.n_t:
        raise ValueError(
            f"Frame range {selected_range.start}..{selected_range.end} is out of bounds for "
            f"{info.n_t} frames."
        )

    slices: tuple[slice, slice, slice] | None = None
    if roi is not None:
        slices, _ = roi.to_voxel_slices((info.n_z, info.n_y, info.n_x), info.voxel)
        out_z = int(slices[0].stop - slices[0].start)
        out_y = int(slices[1].stop - slices[1].start)
        out_x = int(slices[2].stop - slices[2].start)
    else:
        out_z, out_y, out_x = info.n_z, info.n_y, info.n_x

    if out_z <= 0 or out_y <= 0 or out_x <= 0:
        raise ValueError(f"Exported ROI volume must be non-empty, got shape {(out_z, out_y, out_x)}.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=dest.parent,
        prefix=f".{dest.stem}_",
        suffix=CZI_SUFFIX,
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        target_dtype: np.dtype[Any] | None = None
        total_frames = selected_range.count

        with pylibczi.create_czi(str(tmp_path), exist_ok=True) as writer:
            for out_t, src_t in enumerate(range(selected_range.start, selected_range.end + 1)):
                volume = np.asarray(source.read(src_t))
                if volume.ndim != 3:
                    raise ValueError(f"Expected 3D volume (Z, Y, X) for frame {src_t}, got {volume.shape}.")

                cropped = volume[slices] if slices is not None else volume
                if cropped.shape != (out_z, out_y, out_x):
                    if slices is None and out_t == 0:
                        out_z, out_y, out_x = cropped.shape
                    else:
                        raise ValueError(
                            f"Inconsistent frame shape at frame {src_t}: "
                            f"expected {(out_z, out_y, out_x)}, got {cropped.shape}."
                        )

                if target_dtype is None:
                    target_dtype = _resolve_writable_dtype(cropped.dtype)

                for z in range(out_z):
                    plane = np.ascontiguousarray(cropped[z], dtype=target_dtype)
                    if not writer.write(plane, plane={"T": out_t, "Z": z, "C": 0}):
                        raise RuntimeError(f"Failed to write plane T={out_t}, Z={z} to CZI.")

                if progress is not None:
                    progress(out_t + 1, total_frames)

            writer.write_metadata(
                document_name=dest.stem,
                scale_x=_scale_um_to_meters(info.px_size_x),
                scale_y=_scale_um_to_meters(info.px_size_y),
                scale_z=_scale_um_to_meters(info.px_size_z),
            )

        if total_frames >= 2 and info.dt_s is not None and math.isfinite(info.dt_s) and info.dt_s > 0.0:
            _write_time_interval_metadata(tmp_path, info.dt_s)

        os.replace(tmp_path, dest)
        return dest
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
