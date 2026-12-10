"""Texts of the pipeline settings dialog."""

PIPELINE_DIALOG_TITLE: str = "Pipeline Settings"

PIPELINE_WORKERS_LABEL: str = "Number of workers"
PIPELINE_WORKERS_INFO: str = "Detected {cores} physical CPU cores (default: {default})."
PIPELINE_TOOLTIP_WORKERS: str = (
    "Parallel worker processes for sequence detection (1 to {cores} physical cores)."
)
PIPELINE_ENGINE_LABEL: str = "Compute backend"
PIPELINE_ENGINE_AUTO: str = "Auto (GPU if available, else CPU Fast)"
PIPELINE_ENGINE_GPU: str = "GPU (CUDA)"
PIPELINE_ENGINE_CPU_FAST: str = "CPU Fast (Exact)"
PIPELINE_ENGINE_CPU_LEGACY: str = "CPU Legacy (Reference)"
PIPELINE_TOOLTIP_ENGINE: str = (
    "Select the execution engine for preprocessing, detection, and tracking. "
    "Auto, GPU (CUDA), CPU Fast, and CPU Legacy all target Tier 1 exact results."
)
PIPELINE_GPU_STATUS_AVAILABLE: str = "GPU detected: {summary}"
PIPELINE_GPU_STATUS_UNAVAILABLE: str = "GPU unavailable: {reason}"
PIPELINE_GPU_DEVICE_LABEL: str = "GPU device"
PIPELINE_GPU_DEVICE_NONE: str = "No CUDA GPU detected"
PIPELINE_TOOLTIP_GPU_DEVICE: str = "Select the CUDA GPU device used when GPU execution is active."
PIPELINE_GPU_VRAM_CAP_LABEL: str = "GPU VRAM cap"
PIPELINE_GPU_VRAM_CAP_SUFFIX: str = " %"
PIPELINE_TOOLTIP_GPU_VRAM_CAP: str = (
    "Maximum percentage of total GPU VRAM that CuPy may allocate (default: 75%)."
)
PIPELINE_GPU_MULTI_INSTANCE_LABEL: str = "Multi-instance GPU"
PIPELINE_GPU_POLICY_COORDINATE: str = "Coordinate (Share GPU)"
PIPELINE_GPU_POLICY_FALLBACK_CPU: str = "Fallback to CPU"
PIPELINE_TOOLTIP_GPU_MULTI_INSTANCE: str = (
    "Choose how concurrent apkit4d instances share the GPU: Coordinate yields between chunks, "
    "while Fallback to CPU runs on CPU immediately if another instance holds the GPU."
)
