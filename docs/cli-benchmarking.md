# Benchmarking and Parity Framework

ApKit4D's developer benchmarking and scientific-parity validation framework: what each component does, what inputs and schemas it expects, and how to validate new CPU optimizations, GPU backends or algorithm variants before merging.

## Architecture Overview

| Component                                      | Responsibility                                                                                                                                                                                                       |
| :--------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Workload Estimation & Synthetic Generators** | Inspects `.czi` / `.parquet` / `.csv` inputs, compute a complexity buckets (`S` / `M` / `L` / `XL`), and optionally generates deterministic synthetic 3D/4D ground truth.                                            |
| **Parity Metrics & Gates**                     | Compares volumes, 3D blob tables, and trajectories against the `cpu_ref` oracle and evaluates formal Tier 1 / Tier 2 / Tier 3 pass/fail verdicts.                                                                    |
| **Telemetry**                                  | Measures wall-clock latency with per-stage breakdown, peak RSS, CPU %, and optional GPU VRAM/utilization.                                                                                                            |
| **Benchmark Suites**                           | Executes preprocessing, detection, multi-frame batching, tracking, and GPU resilience benchmarks across requested backends.                                                                                          |
| **CLI Runner & Reports**                       | Click CLI `uv run apkit4d benchmark` that estimates workloads, runs suites, and writes timestamped JSON (machine-readable) + Markdown (human-readable) scorecards to `--output-dir` (default: `benchmarks/reports`). |
| **CI Parity Tests**                            | Fast pytest suite validating every registered backend/variant against `cpu_ref` on deterministic synthetic volumes/tracks, with automatic `@pytest.mark.gpu` skipping on CPU-only hosts.                             |

---

## Running Benchmarks (`apkit4d benchmark`)

### Quick Start

Run all suites on the built-in `small` synthetic workload (no `.czi` files required):

```bash
uv run apkit4d benchmark --suite all --synthetic small --compare cpu_ref
```

Inspect a custom recording's header, estimated RAM footprint, and recommended
execution defaults before running (`--estimate` dry-run):

```bash
uv run apkit4d benchmark --input path/to/recording.czi --estimate
```

Run against custom `.czi` or pre-extracted `.parquet`/`.csv` detection tables:

```bash
uv run apkit4d benchmark --suite detection --input path/to/recording.czi --tag baseline
uv run apkit4d benchmark --suite tracking --blobs path/to/blobs.parquet --max-frames 100
```

Compare candidate backends against the `cpu_ref` reference oracle:

```bash
uv run apkit4d benchmark --suite all --synthetic small --compare cpu_ref,cpu_opt,gpu
```

### CLI Options

| Option         | Type / Choices                                                             | Default                                            | Description                                                                                                                                                          |
| :------------- | :------------------------------------------------------------------------- | :------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--suite`      | `all`, `preprocessing`, `detection`, `batch`, `tracking`, `gpu_resilience` | `all`                                              | Benchmark suite to execute.                                                                                                                                          |
| `--input`      | File path (`.czi`)                                                         | Unset                                              | Custom `.czi` recording to profile and benchmark. Automatically discovers sibling `<stem>_blobs.parquet` or `<stem>_blobs.csv` for tracking if `--blobs` is omitted. |
| `--blobs`      | File path (`.parquet` / `.csv`)                                            | Unset                                              | Custom detections table for tracking benchmarks. May be used alone (volumetric suites skip cleanly) or alongside `--input`.                                          |
| `--synthetic`  | `small`, `medium`, `large`                                                 | `small` (when `--input` and `--blobs` are omitted) | Built-in synthetic workload preset. Cannot be combined with `--input` or `--blobs`.                                                                                  |
| `--estimate`   | Flag                                                                       | `False`                                            | Dry-run: inspect input dimensions, complexity class, estimated working RAM, and recommended `repeats`/`max_frames` without running benchmarks.                       |
| `--compare`    | Comma-separated names                                                      | `cpu_ref`                                          | Ordered list of backends to compare against `cpu_ref`.                                                                                                               |
| `--warmup`     | Integer (`>= 0`)                                                           | `1`                                                | Unmeasured warmup iterations per benchmark case.                                                                                                                     |
| `--repeats`    | Integer (`>= 1`)                                                           | Complexity-based                                   | Timed iterations per benchmark case (defaults to `WorkloadProfile.recommended_repeats`).                                                                             |
| `--max-frames` | Integer (`>= 1`)                                                           | Complexity-based                                   | Frame cap for multi-frame (`batch`) and `tracking` suites (defaults to `WorkloadProfile.recommended_max_frames`).                                                    |
| `--output-dir` | Directory path                                                             | `benchmarks/reports`                               | Output directory for timestamped JSON and Markdown scorecards.                                                                                                       |
| `--tag`        | String                                                                     | Unset                                              | Optional label appended to generated report filenames.                                                                                                               |

---

## Workload Complexity Estimation & Synthetic Ground Truth

### Built-In Synthetic Presets

|  Preset  | Shape `(T, Z, Y, X)` | Isolated Blobs + Touching Pairs | Default Complexity Class |
| :------: | :------------------: | :-----------------------------: | :----------------------: |
| `small`  | `(10, 32, 128, 128)` |      20 isolated + 4 pairs      |  `S` (0.52 MVox/frame)   |
| `medium` | `(50, 64, 256, 256)` |     60 isolated + 10 pairs      |  `M` (4.19 MVox/frame)   |
| `large`  | `(10, 95, 512, 512)` |     200 isolated + 30 pairs     |  `L` (24.90 MVox/frame)  |

### Automatic Complexity Buckets

For volumetric inputs inspects voxels per frame =`Z * Y * X` (header-only via without decoding frames) and estimates needed RAM (`~6 * vexels * 4 bytes` for detection buffers):

| Class | Per-Frame Voxels (`Z * Y * X`) | Recommended `max_frames` | Recommended `repeats` |
| :---: | :----------------------------- | :----------------------: | :-------------------: |
|  `S`  | `< 1,000,000`                  |           `20`           |          `3`          |
|  `M`  | `1,000,000` – `9,999,999`      |           `10`           |          `3`          |
|  `L`  | `10,000,000` – `49,999,999`    |           `5`            |          `2`          |
| `XL`  | `>= 50,000,000`                |           `3`            |          `1`          |

For standalone detection tables, complexity is bucketed by total row count:

| Class | Total Row Count | Recommended `max_frames` | Recommended `repeats` |
| :---: | :-------------- | :----------------------: | :-------------------: |
| `S` | `< 5,000` | `100` | `3` |
| `M` | `5,000` – `29,999` | `100` | `2` |
| `L` | `30,000` – `149,999` | `50` | `2` |
| `XL` | `>= 150,000` | `25` | `1` |

 Explicit `--repeats` and `--max-frames` CLI flags always override these recommendations.

### Synthetic Generators

- **Volume**: Anisotropic 3D Gaussian blobs matched to the Zeiss lightfield calibration `(18.138, 2.812, 2.812)`, including isolated blobs, touching/overlapping pairs (to test watershed splitting), smooth 3D illumination gradients, optional Poisson/Gaussian noise, and zero-inflation.
- **Tracks**: 3D+T trajectories combining smooth swimmers, orthogonal crossing pairs, and multi-frame dropout gaps.
- **Stack**: Renders a 4D `(T, Z, Y, X)` volume stack from a synthetic tracking.

---

## Parity Framework

Every optimization or new backend must be classified into one of three formal parity tiers, which determines both its numerical acceptance gate and how it can be exposed in the UI/config:

| Parity Tier                                                   | Definition                                                                                                                   | Acceptance Gates                                                                                                                                                                                                                                                                | Allowed UX Surface                                                                  |
| :------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------- |
| **Tier 1: Exact Parity**                     | Mathematically identical algorithm; differences limited to IEEE-754 float32 rounding or reduction order.                     | • Volume: `nan_inf_count == 0`, `max_abs_err <= 1e-5`, `allclose(rtol=1e-5, atol=1e-6)`<br>• Detection: `F1 >= 0.999`, p99 centroid error `< 0.01` vox, p99 `n_voxels` diff `<= 1`<br>• Tracking: `segment_jaccard == 1.0`, `ARI == 1.0`, `NMI == 1.0`                          | Automatic default (exact CPU fast-path) or backend switch (`CPU` / `GPU` / `Auto`). |
| **Tier 2: High-Fidelity Approximate**  | Different numerical approximation of the same operator (e.g., DoG vs LoG, FFT wide-Gaussian, bounded watershed).             | • Volume: `nan_inf_count == 0`, `ssim_3d >= 0.98`<br>• Detection: `F1 >= 0.98`, XY RMSE `<= 0.25` vox, Z RMSE `<= 0.15` vox, volume $R^2 \ge 0.98$, median relative volume error `<= 5%`<br>• Tracking: `segment_jaccard >= 0.95`, median step & net displacement delta `<= 3%` | Explicit variant selector in the stage inspector, recorded in teh exported `.json`. |
| **Tier 3: Distinct Algorithm**            | Qualitatively different model (e.g., quadric peak fitting without watershed, dual-variable stability replacing Monte Carlo). | Evaluated on synthetic ground-truth accuracy and reliability Spearman rank correlation (`>= 0.90`).                                                                                                                                                                             | Always an explicit algorithm selector with its own config enum and parameters.      |

### Parity Comparators & Expected Inputs

1. **`compare_volumes(reference, candidate)`**
   - **Expects:** Two 3D NumPy arrays with identical `(Z, Y, X)` shape.
   - **Returns:** `VolumeParityMetrics` (`max_abs_err`, `p99_abs_err`, `rmse`, slice-averaged `ssim_3d`, `zero_fraction_delta`, `nan_inf_count`, `allclose_tier1`).
2. **`compare_blobs(ref_blobs, cand_blobs, *, diameter_xy_um, diameter_z_um, voxel_um)`**
   - **Expects:** Two DataFrames with `z_um`, `y_um`, `x_um` (plus optional `frame`, `n_voxels`, `volume_um3`, and `mean_intensity`/`max_intensity`/`peak`).
   - **What it does:** Performs per-frame 1-to-1 optimal matching using an anisotropy-scaled ellipsoid gate (`0.5 * diameter_xy_um` laterally, `0.5 * diameter_z_um` axially) via `KDTree` connected components and `linear_sum_assignment`.
   - **Returns:** `BlobParityMetrics` (`precision`, `recall`, `f1`, XY/Z centroid error percentiles and voxel RMSE, `centroid_err_vox_p99`, `n_voxels_abs_diff_p99`, `volume_rel_err_median`, `volume_r2`, `intensity_r2`).
3. **`compare_tracks(ref_tracks, cand_tracks, *, match_by="label")`**
   - **Expects:** Two DataFrames with `track_id`, `frame`, `z_um`, `y_um`, `x_um` (plus `label` when `match_by="label"`, or falls back to per-frame spatial matching when `match_by="spatial"`).
   - **Returns:** `TrackParityMetrics` (directed segment exact match rate & Jaccard, pure-NumPy `ari` & `nmi`, track-length 2-sample KS statistic, median step & net displacement relative deltas, and optional `reliability` Spearman rank correlation).

---

## CI Parity Test Suite

Every PR runs fast synthetic parity tests without external `.czi` files:

```bash
uv run pytest tests/apkit4d/parity --no-cov
```

### Registering a New Backend or Variant

To automatically validate a new optimization or GPU backend in CI, add a`ParityVariant` entry to the appropriate registry in`tests/apkit4d/parity/conftest.py`:

```python
PREPROCESSING_VARIANTS = (
    ParityVariant(name="cpu_ref", tier=ParityTier.TIER_1_EXACT, fn=_preprocess_cpu_ref),
    ParityVariant(name="cpu_opt", tier=ParityTier.TIER_1_EXACT, fn=_preprocess_cpu_opt),
    ParityVariant(
        name="gpu_cupy",
        tier=ParityTier.TIER_1_EXACT,
        fn=_preprocess_gpu,
        requires_gpu=True,
    ),
)
```

- Variants with `requires_gpu=True` are automatically marked `@pytest.mark.gpu` and skipped cleanly when no CUDA device is detected on the host.
- All registered variants are parametrized against the `cpu_ref` oracle on the session-scoped `t0_volume` and `t0_tracks` fixtures and evaluated using their declared `ParityTier`.

---

## Output Reports

Each CLI run writes two files to `--output-dir` (default `benchmarks/reports/`, git-ignored):

- **`<timestamp>_<workload>_<complexity>_<suite>[_<tag>].json`**: Full machine-readable record with `workload` fingerprint (`WorkloadProfile`), `device_info`, per-case `timing` statistics, `stages_ms`, `extra` (including `mvoxels_per_s` `detections_per_s`), `parity_metrics`, and `parity_verdict`.
- **`<timestamp>_<workload>_<complexity>_<suite>[_<tag>].md`**: Markdown scorecard showing median/mean±std latency, normalized `Throughput` (`MVox/s` or `det/s`), speedup ratios vs `cpu_ref`, peak RSS, `BASELINE` / `PASS` / `FAIL` / `SKIPPED` parity badges, and per-stage breakdown tables.

---

## Benchmark Suites: What They Run & Expect

### 1. `preprocessing`

- **What it does:** Benchmarks single-frame 3D preprocessing across all 4 canonical presets (`default_fast`, `full_preproc_pct`, `full_preproc_wide_gauss`, `full_preproc_clahe`), reporting wall-clock latency and throughput (`mvoxels_per_s`).
- **What it expects:** A volumetric source (`--input` or `--synthetic`) providing a 3D `(Z, Y, X)` frame and physical `voxel_um` tuple. If run on a `--blobs` only workload, the suite cleanly emits a `skipped` result. Candidate backends must return a `float32` 3D array with the exact same shape as `cpu_ref`; parity is checked via `compare_volumes`.

### 2. `detection`

- **What it does:** Benchmarks end-to-end `find_blobs` (with `default_fast` preprocessing), reports `mvoxels_per_s`, and records an instrumented per-stage breakdown (`log_response`, `find_seeds`, `watershed_from_seeds`, `max_by_label_and_mask`, `stats_by_label`).
- **What it expects:** A volumetric source (`--input` or `--synthetic`) providing a preprocessed `float32` volume, raw intensity volume, `DetectionConfig`, and `voxel_um` (skips cleanly on `--blobs`-only workloads). Candidate backends must emit a `pandas.DataFrame` with exact `DETECTION_COLUMNS` schema; parity is checked via `compare_blobs`.

### 3. `batch`

- **What it does:** Measures multi-frame sequential detection throughput (`fps`, `ms_per_frame`, `mvoxels_per_s`, total blobs) over up to `--max-frames` frames. 
- **What it expects:** A sequence of 3D frames and `voxel_um` (skips cleanly on `--blobs` only workloads). Returns a combined detections DataFrame checked against `cpu_ref` via `compare_blobs`.

### 4. `tracking`

- **What it does:** Benchmarks all 4 canonical tracking presets (`lap_mc20`, `lap_mc0`, `brownian`, `conal`) plus `compute_track_statistics` with per-stage timing (`link` vs `compute_track_statistics`), reporting `detections_per_s` and `blobs_per_frame`.
- **What it expects:** A detections table (`frame`, `label`, `z_um`, `y_um`, `x_um`, plus optional `t_s`) loaded from synthetic tracks, `--blobs`, or an auto-discovered `<stem>_blobs.parquet`/`.csv` next to `--input`. If a `.czi` has no detections table and `--blobs` was omitted, the suite emits a `skipped` result. Parity is checked against `cpu_ref` via `compare_tracks(..., match_by="label")`.

### 5. `gpu_resilience`

- **What it does:** Probes CUDA availability via `collect_device_info()`. On CPU-only hosts, records a clean `skipped` result so `--suite all` succeeds everywhere.