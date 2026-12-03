"""Texts of the pipeline settings dialog."""

PIPELINE_DIALOG_TITLE: str = "Pipeline Settings"

PIPELINE_WORKERS_LABEL: str = "Number of workers"
PIPELINE_WORKERS_INFO: str = "Detected {cores} physical CPU cores (default: {default})."
PIPELINE_TOOLTIP_WORKERS: str = (
    "Parallel worker processes for sequence detection (1 to {cores} physical cores)."
)
