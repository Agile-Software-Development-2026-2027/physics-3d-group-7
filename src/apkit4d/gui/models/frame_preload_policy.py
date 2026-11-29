"""Policy for selecting frames for background preloading."""

import math


def select_preload_frames(
    current_frame: int,
    last_frame: int,
    fps: float,
    step: int,
    lookahead_seconds: float,
) -> list[int]:
    """Select upcoming frames according to the playback settings."""
    frame_count = math.ceil(fps * lookahead_seconds)
    frames: list[int] = []
    frame = current_frame

    for _ in range(frame_count):
        if frame >= last_frame:
            break

        frame = min(frame + step, last_frame)
        frames.append(frame)

    return frames
