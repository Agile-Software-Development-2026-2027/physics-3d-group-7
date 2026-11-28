"""
Texts of the tracking and linking stage (4).
"""

# trajectory linking inspector — linker tabs
INSPECTOR_TAB_LAP: str = "LAP"
INSPECTOR_TOOLTIP_TAB_LAP: str = (
    "Global Linear Assignment Problem (LAP) linker with velocity prediction and gap closing."
)
INSPECTOR_TAB_BROWNIAN: str = "Brownian"
INSPECTOR_TOOLTIP_TAB_BROWNIAN: str = (
    "Greedy nearest-neighbor linker without velocity prediction or gap closing."
)
INSPECTOR_TAB_CONAL: str = "Conal"
INSPECTOR_TOOLTIP_TAB_CONAL: str = (
    "Greedy nearest-neighbor linker restricted to a directional cone around the last step."
)

# trajectory linking inspector — shared & LAP parameters
INSPECTOR_SECTION_TRACKING_PARAMETERS: str = "Tracking parameters"
INSPECTOR_LABEL_MIN_LEN: str = "Minimum track length"
INSPECTOR_TOOLTIP_MIN_LEN: str = "Minimum number of detections required for a trajectory."
INSPECTOR_LABEL_MAX_GAP: str = "Maximum gap"
INSPECTOR_TOOLTIP_MAX_GAP: str = "Maximum number of consecutive missing frames allowed in a trajectory."
INSPECTOR_LABEL_MAX_SPEED: str = "Maximum speed (µm/s)"
INSPECTOR_TOOLTIP_MAX_SPEED: str = "Maximum allowed particle speed during trajectory linking."
INSPECTOR_BUTTON_RESET_TRACKING = "Reset to defaults"

# trajectory linking inspector — greedy (Brownian / Conal) parameters
INSPECTOR_LABEL_AUTO_RADIUS: str = "Auto radius (% XY side)"
INSPECTOR_TOOLTIP_AUTO_RADIUS: str = (
    "Compute search radius automatically as a fraction of the analyzed XY volume side."
)
INSPECTOR_LABEL_MAX_DIST: str = "Max distance (µm)"
INSPECTOR_TOOLTIP_MAX_DIST: str = "Maximum search radius around the track's last observed position."
INSPECTOR_LABEL_SIDE_FRACTION: str = "XY side fraction"
INSPECTOR_TOOLTIP_SIDE_FRACTION: str = (
    "Fraction of the largest XY volume/ROI side used as the automatic search radius."
)
INSPECTOR_LABEL_MAX_ANGLE: str = "Cone half-angle (°)"
INSPECTOR_TOOLTIP_MAX_ANGLE: str = "Maximum allowed turning angle from the track's previous step."
INSPECTOR_LABEL_INNER_FRACTION: str = "Inner sphere fraction"
INSPECTOR_TOOLTIP_INNER_FRACTION: str = (
    "Fraction of max distance within which direction is ignored due to centroid noise."
)
