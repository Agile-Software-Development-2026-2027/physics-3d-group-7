"""
Time the playback of a recording in the real app: how long each stage of a frame takes and how many frames
reach the screen.

Run it from the repo folder. The window opens, the recording plays by itself and a table is printed:
    uv run python scripts/playback_timing.py Experiment-933-Crop-01.czi
    uv run python scripts/playback_timing.py big.czi --lazy
    uv run python scripts/playback_timing.py big.czi --lazy --memmap
    uv run python scripts/playback_timing.py big.czi --full

Options:
    --fps             speed asked to the playback, default 240 (as fast as it can go)
    --seconds         how long to measure, default 12
    --memmap          read the czi through a memory map (czifile memmap=True) instead of normal file reads
    --lazy            keep no frame in memory (the Lazy loading mode) and play in a loop: every frame is
                      read when it is shown, so the reading is measured also on a short recording
    --full            read and prepare the frames before playing (the Full loading mode), then play in a loop
                      only the ones that fit in memory: reading costs nothing during the playback, so it
                      shows how fast the GUI alone can go
    --no-histograms   keep the histograms section closed

Without --lazy or --full the app keeps its default loading mode, which reads the next frames in advance while
playing, and the measure stops early if the playback reaches the last frame.

The code of the app is not changed: its functions are wrapped with a timer before the window is built. Some of
them are private methods of the controllers, so the script may need a fix when they change.

What the rows of the table mean:
    read frame            reading one 3D frame from the czi (background thread)
    crop + preprocess     ROI crop and preprocessing of that frame (background thread)
    background task       the two together
    request -> result     from asking for a frame to having it back in the GUI thread
    create_volume_grid    building the PyVista grid (GUI thread)
    show_volume           copying the grid into the 3D view (GUI thread)
    VTK render            drawing the 3D view (GUI thread)
    ... histogram         from starting a histogram to having it back in the GUI thread

Below the table:
    frames drawn on screen      draws of the 3D view per second while the frames change, what the user sees
    frames handed to the view   new frames per second given to the 3D view, some are replaced by the next
                                one before they are drawn
    event loop delay            how late the GUI thread runs a timer due every 5 ms, high when it is stuck
"""

import argparse
import inspect
import platform
import statistics
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import czifile
import psutil
from PySide6.QtCore import Qt, QTimer

import apkit4d.gui.controllers.volume_controller as volume_module
import apkit4d.pipeline.frame_stages as frame_stages
from apkit4d.core.frame_range import FrameRange
from apkit4d.gui import app as gui_app
from apkit4d.gui.controllers.histogram_controller import HistogramController
from apkit4d.gui.controllers.playback_controller import PlaybackController
from apkit4d.gui.controllers.volume_controller import VolumeController
from apkit4d.gui.models.frame_loading_config import FrameLoadingConfig, FrameLoadingMode
from apkit4d.io.czi import CziSource
from apkit4d.visualization.viewport import Viewport

SETTLE_MS = 4000  # time to open the recording and show the first frame before measuring
FULL_LOAD_TIMEOUT_S = 180.0

times: dict[str, list[float]] = defaultdict(list)  # milliseconds of each stage
threads: dict[str, set[str]] = defaultdict(set)  # where each stage ran
shown: list[float] = []  # when each frame was handed to the 3D view
drawn: list[float] = []  # when each draw of the 3D view ended
lateness: list[float] = []  # how late the event loop ran a 5 ms timer
measuring = False


def timed(label: str, function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``function`` so that each call made while measuring is timed under ``label``."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            if measuring:
                times[label].append((time.perf_counter() - start) * 1000)
                is_gui = threading.current_thread() is threading.main_thread()
                threads[label].add("gui" if is_gui else "thread")

    return wrapper


def wrap(owner: object, name: str, label: str) -> None:
    """Replace the function ``owner.name`` (of a class or a module) with a timed version of it."""
    original = inspect.getattr_static(owner, name)
    if isinstance(original, staticmethod):
        setattr(owner, name, staticmethod(timed(label, original.__func__)))
    else:
        setattr(owner, name, timed(label, original))


def time_between(label: str, cls: type, start_name: str, end_name: str) -> None:
    """Time from a call of ``cls.start_name`` to the next call of ``cls.end_name``."""
    start_method = getattr(cls, start_name)
    end_method = getattr(cls, end_name)
    started: list[float] = []

    def start(self: Any, *args: Any, **kwargs: Any) -> Any:
        started[:] = [time.perf_counter()]
        return start_method(self, *args, **kwargs)

    def end(self: Any, *args: Any, **kwargs: Any) -> Any:
        if measuring and started:
            times[label].append((time.perf_counter() - started.pop()) * 1000)
            threads[label].add("gui")
        return end_method(self, *args, **kwargs)

    setattr(cls, start_name, start)
    setattr(cls, end_name, end)


def wrap_the_app(memmap: bool) -> None:
    """Put the timers around the stages of a frame, before the window is built."""
    if memmap:
        open_normally = CziSource.__init__

        def open_with_memmap(self: CziSource, path: str | Path, channel: int = 0) -> None:
            open_normally(self, path, channel)
            self._czi.close()
            self._czi = czifile.CziFile(self.path, memmap=True)

        CziSource.__init__ = open_with_memmap

    wrap(CziSource, "read", "read frame")
    # imported inside the method of the controller, so it is replaced in its own module
    wrap(frame_stages, "prepare_frame", "crop + preprocess")
    wrap(VolumeController, "_read_prepared_frame", "background task")
    wrap(volume_module, "create_volume_grid", "create_volume_grid")
    wrap(Viewport, "show_volume", "show_volume")

    time_between("request -> result", VolumeController, "_start_reading", "_on_read")
    time_between("ROI histogram", HistogramController, "_start_roi_task", "_on_roi_hist_done")
    time_between(
        "preprocessed histogram", HistogramController, "_start_preproc_task", "_on_preproc_hist_done"
    )

    show = VolumeController._show

    def show_and_count(self: VolumeController, *args: Any, **kwargs: Any) -> bool:
        if measuring:
            shown.append(time.perf_counter())
        return show(self, *args, **kwargs)

    VolumeController._show = show_and_count


def memory_mb() -> float:
    """Resident memory of this process (the working set on Windows), in MB."""
    return psutil.Process().memory_info().rss / 1e6


def longest_cached_run(volume: VolumeController, n_t: int) -> tuple[int, int]:
    """First and last frame of the longest run of consecutive frames in the cache of the app."""
    best = (0, -1)
    first = 0
    for frame in range(n_t + 1):
        if frame < n_t and volume._frame_cache.get(frame) is not None:
            continue
        if frame - 1 - first > best[1] - best[0]:
            best = (first, frame - 1)
        first = frame + 1
    return best


def print_report(
    args: argparse.Namespace,
    view_size: tuple[int, int],
    memory: list[float],
    measured_s: float,
    reached_end: bool,
) -> None:
    battery = psutil.sensors_battery()  # a laptop on battery is slower
    power = "" if battery is None else "  plugged in" if battery.power_plugged else "  ON BATTERY"
    print(
        f"\n{args.czi.name}  {platform.system()} {platform.machine()}  Python {platform.python_version()}  "
        f"3D view {view_size[0]}x{view_size[1]} px{power}"
    )
    ended = " (the recording ended)" if reached_end else ""
    loading = "full" if args.full else "lazy" if args.lazy else "default"
    print(
        f"playback asked at {args.fps:g} fps, measured for {measured_s:.1f} s{ended}, loading {loading}, "
        f"memmap {'on' if args.memmap else 'off'}, histograms {'off' if args.no_histograms else 'on'}\n"
    )
    print(f"{'stage':<26}{'where':<9}{'count':>6}{'median':>9}{'p90':>9}{'max':>9}  ms")
    for label, values in times.items():
        values = sorted(values)
        p90 = values[max(0, int(len(values) * 0.9) - 1)]
        where = "/".join(sorted(threads[label]))
        median = statistics.median(values)
        print(f"{label:<26}{where:<9}{len(values):>6}{median:>9.2f}{p90:>9.2f}{values[-1]:>9.2f}")

    if len(shown) > 1:
        # only while the frames change, from the first frame handed to the view to the last one
        span = shown[-1] - shown[0]
        draws = sum(shown[0] <= end <= shown[-1] for end in drawn)
        print(f"\nframes drawn on screen: {draws}, {draws / span:.1f} per second (what the user sees)")
        print(f"frames handed to the view: {len(shown)}, {(len(shown) - 1) / span:.1f} per second")
    if lateness:
        late = sorted(lateness)
        print(
            f"event loop delay on a 5 ms timer: median {statistics.median(late):.1f} ms, "
            f"p90 {late[int(len(late) * 0.9)]:.1f} ms, max {late[-1]:.1f} ms"
        )
    if len(memory) == 2:
        print(f"memory: {memory[0]:.0f} -> {memory[1]:.0f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Time the playback of a recording in the real app.")
    parser.add_argument("czi", type=Path, help="recording to play")
    parser.add_argument("--fps", type=float, default=240.0, help="speed asked to the playback")
    parser.add_argument("--seconds", type=float, default=12.0, help="how long to measure")
    parser.add_argument("--memmap", action="store_true", help="read the czi through a memory map")
    loading = parser.add_mutually_exclusive_group()
    loading.add_argument("--lazy", action="store_true", help="keep no frame in memory, play in a loop")
    loading.add_argument("--full", action="store_true", help="play in a loop only frames in memory")
    parser.add_argument("--no-histograms", action="store_true", help="keep the histograms closed")
    args = parser.parse_args()
    if not args.czi.is_file():
        sys.exit(f"File not found: {args.czi}")

    wrap_the_app(args.memmap)

    app = gui_app._get_application()
    window = gui_app.MainWindow()
    viewport = Viewport()
    window.set_view(viewport)
    controller = gui_app.MainController(window, app, window, view=viewport)
    window.resize(1600, 1000)
    window.show()

    render_window = viewport.plotter.render_window
    assert render_window is not None
    render_started = [0.0]

    def on_render_start(*_: Any) -> None:
        render_started[0] = time.perf_counter()

    def on_render_end(*_: Any) -> None:
        if measuring:
            now = time.perf_counter()
            times["VTK render"].append((now - render_started[0]) * 1000)
            threads["VTK render"].add("gui")
            drawn.append(now)

    render_window.AddObserver("StartEvent", on_render_start)
    render_window.AddObserver("EndEvent", on_render_end)

    if not args.no_histograms:
        window.left_panel.histograms_section.set_expanded(True, animate=False)

    window.open_file(args.czi)
    playback = window.findChildren(PlaybackController)[0]
    volume = controller._volume_controller
    assert volume is not None

    def set_loading_mode(mode: FrameLoadingMode) -> None:
        config = FrameLoadingConfig(mode=mode)
        controller._frame_loading_config = config
        volume.set_frame_loading_config(config)

    probe = QTimer()
    probe.setTimerType(Qt.TimerType.PreciseTimer)
    probe.setInterval(5)
    last_probe = [time.perf_counter()]

    def on_probe() -> None:
        now = time.perf_counter()
        if measuring:
            lateness.append((now - last_probe[0]) * 1000 - 5)
            if not playback.is_playing:  # the playback stops by itself on the last frame
                if args.lazy or args.full:
                    playback.set_playing(True)  # a new round costs the same as the first one
                else:
                    stop()
        last_probe[0] = now

    probe.timeout.connect(on_probe)
    probe.start()
    memory: list[float] = []
    measure_started = [0.0]

    def start() -> None:
        global measuring
        if volume._source is None:
            print("The recording could not be opened, see the status bar of the window.")
            app.quit()
            return
        memory.append(memory_mb())
        measure_started[0] = time.perf_counter()
        measuring = True
        playback.set_speed(args.fps)
        playback.set_playing(True)
        QTimer.singleShot(int(args.seconds * 1000), stop)

    def stop() -> None:
        global measuring
        if not measuring:  # already stopped at the end of the recording
            return
        measuring = False
        measured_s = time.perf_counter() - measure_started[0]
        reached_end = not playback.is_playing
        memory.append(memory_mb())
        playback.set_playing(False)
        width, height = render_window.GetSize()
        print_report(args, (width, height), memory, measured_s, reached_end)
        app.quit()

    def start_lazy() -> None:
        set_loading_mode(FrameLoadingMode.LAZY)  # the frames in memory are dropped
        start()

    if not args.full:
        QTimer.singleShot(SETTLE_MS, start_lazy if args.lazy else start)
    else:
        poll = QTimer()
        poll.setInterval(250)
        load_started = [0.0]

        def load_every_frame() -> None:
            set_loading_mode(FrameLoadingMode.FULL)
            controller._refresh_preloading()
            load_started[0] = time.perf_counter()
            poll.start()

        def wait_until_loaded() -> None:
            elapsed = time.perf_counter() - load_started[0]
            loading = volume._busy or bool(volume._preload_queue)
            if loading and elapsed < FULL_LOAD_TIMEOUT_S:
                return
            poll.stop()
            source = volume._source
            n_t = source.info.n_t if source is not None else 0
            first, last = longest_cached_run(volume, n_t)
            print(f"prepared {len(volume._frame_cache)} of {n_t} frames in memory in {elapsed:.1f} s")
            if last <= first:
                print("Not enough frames fit in memory to play them.")
                app.quit()
                return
            # The Full mode goes on loading the frames after the one on screen, also outside the playback
            # range. The default mode loads only inside the range, where now every frame is in memory.
            set_loading_mode(FrameLoadingMode.AUTOMATIC)
            playback.set_frame_range(FrameRange(first, last))
            print(f"playing frames {first}-{last} in a loop, all of them from memory")
            QTimer.singleShot(1000, start)

        poll.timeout.connect(wait_until_loaded)
        QTimer.singleShot(SETTLE_MS, load_every_frame)

    app.exec()


if __name__ == "__main__":
    main()
