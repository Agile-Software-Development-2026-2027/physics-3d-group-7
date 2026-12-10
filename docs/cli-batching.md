# Batch CLI

Pass multiple CZI files to `apkit4d pipeline` to process them in one run.

```bash
apkit4d pipeline first.czi second.czi --params params.json --out results
apkit4d pipeline --input-dir recordings --params params.json --out results
```

The recordings use one shared configuration. Without `--params`, a multi-file run uses
the default settings. Each input gets a fresh result folder under `--out` or, if omitted,
next to its recording. If a recording fails, processing continues with the remaining
inputs and the command exits with a nonzero status.

`--input-dir` processes CZI files directly inside the directory in filename order.
It applies the same batch behavior even if the directory contains only one recording.

## JSON parameters (`params.json`)

The `--params` option accepts a JSON file containing processing settings.

Generate a complete configuration with the default parameter values, edit it, and
pass it to the pipeline:

```bash
apkit4d pipeline --default-params
apkit4d pipeline recording.czi --params params.json
```

Use `--params-output` to choose another file name or path.

```bash
apkit4d pipeline --default-params --params-output my-settings.json
```

Example of a shorter configuration:


```json
{
  "channel": 0,
  "first_frame": 0,
  "last_frame": 2,
  "preproc": {
    "denoise_xy_scale_um": 0.0,
    "bg_mode": "None",
    "lowest_intensity": 0.0,
    "highest_intensity": 1000.0
  },
  "blob": {
    "diameter_xy_um": 15.0,
    "threshold": 0.1
  }
}
```

**Available parameters:**

- `channel` – CZI channel index (default: `0`).
- `first_frame`, `last_frame` – first and last frame (0-based, inclusive). Legacy keys `t0` and `t1` are also supported.
- `preproc` – preprocessing settings: `denoise_xy_scale_um`, `denoise_z_scale_um`, `bg_mode`, `bg_percentile`, `bg_sigma_xy_um`, `lowest_intensity`, `highest_intensity`, `logarithmic_compression_enabled`, `gamma_correction_to_apply`, `clahe_enabled`, `clahe_clip`, `clahe_kernel_xy_um`.
- `blob` – blob detection settings: `diameter_xy_um`, `diameter_z_um`, `threshold`, `split`, `grow_frac`, `min_volume_um3`, `max_volume_um3`.

Missing fields use their default values. For a single recording, omitting `--params` uses saved parameters when available.

CLI frame options (`--first-frame`, `--last-frame`) override the JSON values. If both new and legacy frame keys are present, the new keys take precedence.

## Compute backend & GPU options

`apkit4d pipeline` supports executiong the pipeline with different backends and GPU runtime, all controllable from the cli:

```bash
apkit4d pipeline recording.czi --backend auto --gpu-mem-fraction 0.75 --gpu-multi-instance coordinate
apkit4d pipeline recording.czi --device cpu --workers 8
apkit4d pipeline recording.czi --device cuda:0 --gpu-mem-fraction 0.6 --gpu-multi-instance fallback-cpu
```

| Option | Values / Default | Description |
| :--- | :--- | :--- |
| `--engine`, `--backend` | `auto`, `cpu-fast` *(default)*, `cpu-legacy`, `gpu` | Execution backend for preprocessing, detection, and tracking. `--backend` is an alias for `--engine`; the default is cpu-fast and not auto for consistency.   |
| `--device` | `auto`, `cpu`, `cuda`, `cuda:<index>` *(optional)* | Compute device selector (e.g. `cuda:0`). Overrides `--engine`/`--backend` when specified. (this assumes you know the id of the device you plan to use on multi-gpu systems)       |
| `--gpu-mem-fraction` | `0.0 < value <= 1.0` *(default: `0.75`)* | Maximum percentage of total GPU VRAM that CuPy may allocate. |
| `--gpu-multi-instance` | `coordinate` *(default)*, `fallback-cpu` | Policy when multiple `apkit4d` processes share the same GPU (`coordinate` yields between chunks; `fallback-cpu` falls back to CPU immediately on contention). IMPORTANT, havint multiple istances of apkit4d with coordinate will tank the performance. |

Batch runs record the resolved backend, detected GPU metadata, and any runtime fallback reason
under `execution_telemetry` and `execution_fallback` in `<stem>.json`. See
[GPU Architecture & Resilience](gpu-architecture.md) for details on VRAM budgeting,
multi-instance coordination, and overlapping Z-slab tiling.

## GUI batch export

The Batch stage uses the normal pipeline execution order. Choose CSV/Parquet
(default: Parquet), an output folder (default: the CZI file's parent directory),
and a frame range numbered from 1 like the playback slider. Use the stage's play
arrow to run the pipeline up to export. Progress and result paths appear in the
shared status panel. Export never reruns detection or preprocessing.

The preceding processing stage must supply completed detections and their actual
metadata before advancing to Batch:

```python
pipeline_model.set_batch_results(detections, metadata)
```

Metadata contains `czi`, `channel`, zero-based inclusive `t0`/`t1`, acquisition
`info`, `preproc` and `blob` settings. The GUI processing stages do not yet supply
this full-run data automatically; missing data produces an explicit export error.
Export integration can be tested with synthetic results without a real CZI.

Saved frame indices remain zero-based. If no detections are found, only JSON
metadata is saved. Existing matching files are overwritten; use another output
folder to retain previous exports.
