"""Texts of the pipeline settings dialog."""

PIPELINE_DIALOG_TITLE: str = "Pipeline Settings"

PIPELINE_WORKERS_LABEL: str = "Number of workers"
PIPELINE_WORKERS_INFO: str = "Detected {cores} physical CPU cores (default: {default})."
PIPELINE_TOOLTIP_WORKERS: str = (
    "Parallel worker processes for sequence detection (1 to {cores} physical cores)."
)
PIPELINE_ENGINE_LABEL: str = "Execution engine"
PIPELINE_ENGINE_CPU_FAST: str = "CPU Fast (Exact)"
PIPELINE_ENGINE_CPU_LEGACY: str = "CPU Legacy (Reference)"
PIPELINE_TOOLTIP_ENGINE: str = (
    "Select the execution engine for preprocessing, detection, and tracking. "
    "Both CPU Fast and CPU Legacy produce mathematically exact Tier 1 results."
)
