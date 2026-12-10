# GPU Architecture & Resilience

`apkit4d` provides optional CUDA/CuPy GPU acceleration via `apkit4d.core.gpu` with zero hard
dependency on CuPy on CPU-only installations. This document describes how concurrent `apkit4d`
instances (WILL) vcoordinate GPU access and how large 3D volumes are tiled safely on low-VRAM GPUs.

## Multi-Instance GPU Coordination

Multi-instance GPU coordination is handled by `GpuLeaseManager` paired with `GpuMemoryGuard`
for live VRAM budgeting.

### 1. How do two `apkit4d` instances know if the GPU is in use?

Every `apkit4d` process targeting GPU `<id>` coordinates through two shared files in the OS
per-user runtime directory (`platformdirs.user_runtime_dir("apkit4d")`):

- **OS advisory lock file (`gpu_device_<id>.lock`)**:
  - Locked exclusively via `msvcrt.locking` (Windows) or `fcntl.flock` (Linux/macOS) while an
    instance holds a GPU execution lease (for example, for one batch chunk).
  - Because it is an OS kernel file lock, if a process crashes or is forcefully terminated
    (`SIGKILL` / Task Manager), the OS automatically releases the lock so no stale lockfile
    can block future runs.
- **Shared JSON state file (`gpu_device_<id>_state.json`)**, protected by a short-lived
  metadata lock (`gpu_device_<id>_state.lock`):
  - Records active VRAM reservations per PID
    (`{"reservations": {"<pid>": {"estimated_vram_bytes": ..., "timestamp": ...}}}`) and any
    waiting PIDs (`{"waiters": ["<pid>"]}`).
  - On every read/write, stale PIDs from dead processes are pruned automatically via
    `psutil.pid_exists(pid)`.

### 2. What happens under each multi-instance policy?

When a second `apkit4d` instance calls `lease_manager.acquire_lease(estimated_vram_bytes)`:

- **`coordinate` (`Coordinate (Share GPU)`, default)**:
  1. Instance B attempts a non-blocking exclusive lock on `gpu_device_<id>.lock`.
  2. Since Instance A holds the lock, Instance B adds its PID to `"waiters"` in the state file
     and polls until the lock becomes available (up to `timeout_s`).
  3. Between chunks, Instance A checks `lease.has_other_waiters()`. When it detects Instance B
     waiting, it releases its CuPy memory pool (`free_all_blocks()`) and releases the lock so
     Instance B gets a turn sharing the GPU without OOM or starvation.
- **`fallback-cpu` (`Fallback to CPU`)**:
  1. Instance B attempts a non-blocking exclusive lock on `gpu_device_<id>.lock`.
  2. If locked by Instance A, it immediately raises `GpuLeaseContentionError`, which
     `run_with_gpu_fallback` catches to run on CPU instead of waiting.

### 3. How is VRAM used by other apps and concurrent reservations accounted for?

Before allocating GPU buffers, `GpuMemoryGuard.compute_safe_budget(other_reservations_bytes=...)`
computes the safe CuPy memory pool ceiling as follows:

1. Queries **live free and total VRAM** directly from CUDA (`Device.mem_info`), which
   automatically reflects memory occupied by external applications (Windows DWM, PyVista/VTK
   OpenGL textures, browsers, or other GPU workloads).
2. Subtracts mandatory OS/VTK headroom:
   - **Headless CLI**: `max(512 MiB, 0.15 * total_bytes)`
   - **Active GUI**: `max(1024 MiB, 0.20 * total_bytes) + 2 * active_vtk_volume_bytes`
3. Subtracts `lease_manager.other_reserved_bytes()` (the sum of active VRAM reservations from
   other live `apkit4d` PIDs).
4. Caps the result at the user-configured VRAM limit (`total_bytes * vram_cap_fraction`,
   default `0.75`) and enforces it via `cp.get_default_memory_pool().set_limit(size=safe_budget)`.
5. If the remaining safe budget cannot fit a full frame, execution automatically degrades to
   overlapping Z-slab tiling or transparent CPU fallback rather than crashing with OOM.

---

## Overlapping Z-Slab Tiling Algorithm

A **Z-slab** is a contiguous horizontal block of Z-planes sliced out of a 3D volume `(Z, Y, X)`
so that large volumes can be processed in bounded GPU memory without triggering out-of-memory
errors or Windows WDDM's 2-second kernel timeout (TDR).

### Why an overlap halo is required

3D operators such as Gaussian denoising, Laplacian-of-Gaussian (LoG) filtering, and ellipsoid
maximum filtering depend on neighboring Z-slices above and below each voxel. Splitting a volume
at hard Z boundaries without padding would create seam artifacts.

### Algorithm (`compute_z_slab_plan`)

Given a 3D volume of shape `(Z, Y, X)`, a `safe_budget_bytes` ceiling from `GpuMemoryGuard`, a
filter overlap radius `halo_z`, an estimated peak footprint of `bytes_per_voxel` (default `18`
bytes/voxel), and a per-launch WDDM TDR voxel cap `max_voxels_per_launch` (default
`64,000,000` voxels):

1. **Single-pass fast check:**
   - Compute `total_voxels = Z * Y * X` and `peak_bytes = total_voxels * bytes_per_voxel`.
   - If `peak_bytes <= safe_budget_bytes` and `total_voxels <= max_voxels_per_launch`, process
     the full volume in one pass: `slices = ((0, Z, 0, Z),)` (`fits_single_pass = True`).
2. **Maximum extended slab thickness:**
   - Compute the per-slice footprint `slice_voxels = Y * X` and
     `slice_bytes = slice_voxels * bytes_per_voxel`.
   - Bound the extended slab height by both 75% of the safe VRAM budget and the TDR voxel cap:
     - `vram_max_ext_z = int(0.75 * safe_budget_bytes) // slice_bytes`
     - `tdr_max_ext_z = max_voxels_per_launch // slice_voxels`
     - `max_ext_z = min(vram_max_ext_z, tdr_max_ext_z)`
3. **Minimum viable slab check (CPU fallback gate):**
   - Require `max_ext_z >= 2 * halo_z + 4` so each slab has a meaningful interior after
     subtracting top and bottom halos.
   - If `max_ext_z < 2 * halo_z + 4` (or `safe_budget_bytes <= 0`), return `can_tile = False`
     with empty `slices` so the caller routes the frame directly to CPU.
4. **Partitioning with overlap halos:**
   - Set `core_slab_z = max(1, max_ext_z - 2 * halo_z)`.
   - Walk `z0` from `0` to `Z` in steps of `core_slab_z`, emitting
     `(core_z0, core_z1, ext_z0, ext_z1)` where:
     - `core_z0 = z0`, `core_z1 = min(Z, z0 + core_slab_z)` (non-overlapping output region)
     - `ext_z0 = max(0, core_z0 - halo_z)`, `ext_z1 = min(Z, core_z1 + halo_z)` (padded GPU input)
   - Each slab is filtered on `[ext_z0, ext_z1)` and only detections/voxels inside
     `[core_z0, core_z1)` are retained, producing seamless results equivalent to a full-volume
     pass.
