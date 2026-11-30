"""
Texts of the tracking and linking stage (4).
"""

# trajectory linking inspector — linker tabs
INSPECTOR_TAB_LAP: str = "LAP"
INSPECTOR_TOOLTIP_TAB_LAP: str = (
    "Global Linear Assignment Problem (LAP) linker:\n"
    "1. Predicts each track's next position using EMA velocity.\n"
    "2. Solves globally optimal frame-to-frame matching within Max speed * dt.\n"
    "3. Bridges missing frames (up to Maximum gap) by linking segment ends to starts.\n"
    "4. Discards tracks shorter than Minimum track length."
)
INSPECTOR_TAB_BROWNIAN: str = "Brownian"
INSPECTOR_TOOLTIP_TAB_BROWNIAN: str = (
    "Greedy Brownian (isotropic nearest-neighbor) linker:\n"
    "1. Searches around each track's last observed position (no velocity prediction).\n"
    "2. Sorts in-radius pairs by distance and links closest pairs greedily.\n"
    "3. Does not close gaps: any missing frame ends the track.\n"
    "4. Discards tracks shorter than Minimum track length."
)
INSPECTOR_TAB_CONAL: str = "Conal"
INSPECTOR_TOOLTIP_TAB_CONAL: str = (
    "Greedy Conal (direction-constrained nearest-neighbor) linker:\n"
    "1. Searches around each track's last observed position (no velocity prediction).\n"
    "2. Keeps candidates inside the cone around the previous step (or inside the inner sphere).\n"
    "3. Sorts admissible pairs by distance and links closest pairs greedily.\n"
    "4. Does not close gaps and discards tracks shorter than Minimum track length."
)

# trajectory linking inspector — shared & LAP parameters
INSPECTOR_SECTION_TRACKING_PARAMETERS: str = "Tracking parameters"
INSPECTOR_LABEL_MIN_LEN: str = "Minimum track length"
INSPECTOR_TOOLTIP_MIN_LEN: str = (
    "Minimum number of detections required to keep a track.\nShorter tracks are discarded after linking."
)
INSPECTOR_LABEL_MAX_GAP: str = "Maximum gap"
INSPECTOR_TOOLTIP_MAX_GAP: str = (
    "Maximum number of consecutive missing frames bridged\n"
    "during the gap-closing step (0 disables gap closing)."
)
INSPECTOR_LABEL_MAX_SPEED: str = "Maximum speed (µm/s)"
INSPECTOR_TOOLTIP_MAX_SPEED: str = (
    "Maximum expected particle speed.\n"
    "Sets the frame-to-frame search gate (speed * dt) and gap-closing radius (1.25x)."
)
INSPECTOR_BUTTON_RESET_TRACKING = "Reset to defaults"
INSPECTOR_TOOLTIP_RESET_TRACKING: str = "Restore default parameters for the active linker tab."

# trajectory linking inspector — greedy (Brownian / Conal) parameters
INSPECTOR_LABEL_AUTO_RADIUS: str = "Auto radius (% XY side)"
INSPECTOR_TOOLTIP_AUTO_RADIUS: str = (
    "Compute the search radius automatically as\n"
    "XY side fraction * largest XY extent of the analyzed ROI/volume."
)
INSPECTOR_LABEL_MAX_DIST: str = "Max distance (µm)"
INSPECTOR_TOOLTIP_MAX_DIST: str = (
    "Maximum search radius around each track's last observed position\nwhen linking consecutive frames."
)
INSPECTOR_LABEL_SIDE_FRACTION: str = "XY side fraction"
INSPECTOR_TOOLTIP_SIDE_FRACTION: str = (
    "Fraction of the largest XY volume/ROI side used as\n"
    "the automatic search radius when Auto radius is enabled."
)
INSPECTOR_LABEL_MAX_ANGLE: str = "Cone half-angle (°)"
INSPECTOR_TOOLTIP_MAX_ANGLE: str = (
    "Maximum allowed turning angle relative to the track's previous step\n"
    "for candidates outside the inner sphere."
)
INSPECTOR_LABEL_INNER_FRACTION: str = "Inner sphere fraction"
INSPECTOR_TOOLTIP_INNER_FRACTION: str = (
    "Fraction of Max distance defining an inner sphere where direction\n"
    "is ignored so small centroid noise does not break tracks."
)
