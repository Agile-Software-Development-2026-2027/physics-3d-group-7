from enum import StrEnum


class TrajectoryColorMode(StrEnum):
    """Coloring mode for 3D trajectory rendering."""

    SPEED = "speed"
    TRACK_ID = "track_id"
    FLAT = "flat"
