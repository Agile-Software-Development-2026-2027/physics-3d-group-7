# Background work in the GUI: threads, processes or free threading

This is the research story SCRUM-142. The GUI runs its slow work (reading and preparing the frames of a recording, the histograms, the steps of the pipeline) in background threads through `TaskRunner`. Python threads run Python code one at a time because of the GIL, so the question was whether free threading (Python without the GIL) or processes would make the GUI faster.

**Decision**: `TaskRunner` keeps using threads. Free threading cannot be used yet, and processes cost more than they save for the tasks of the GUI. What helped was doing less work during the playback (#110). The rest of this page shows where the time goes and what is left to gain.

## How it was measured

`scripts/playback_timing.py` opens the real app, plays a recording by itself and prints how long each stage of a frame takes and how many frames reach the screen (see the last section, How to measure). It wraps the functions of the app with a timer, so the code of the app is not changed.

The numbers are from Windows, on a laptop plugged in to mains power, with a Ryzen 7 7730U (8 cores), an integrated AMD Radeon GPU, 16 GB of RAM, a 60 Hz screen and a 3D view of 1050 x 826 pixels. Most cases were run two or three times for 12 s, and the tables show the range of the runs: single runs of the same case differ by up to 15%. "Frames drawn per second" counts the draws of the 3D view while the frames change, which is what the user sees.

The recordings:

- Crop-01 (21 x 150 x 150 voxels per frame) and Crop-02 (11 x 100 x 100), the sample files, under 1 MB per frame;
- timeCrop-10frames, 10 frames of real size (95 x 512 x 512 voxels, 50 MB per frame).

## Where the time goes

### Sample files: the GUI thread is the limit

| frames drawn per second | Crop-01 | Crop-02 |
|---|---|---|
| normal playback | 39-41 | 41-45 |
| every frame already in memory | 44-46 | 47-50 |

The second row is measured with `--full`: all the frames are read and prepared before the playback, so reading costs nothing. Even then the playback gains only about 10-15%, because the GUI thread is busy with the VTK draw (about 8 ms per frame), Qt and a 60 Hz screen. In the background a Crop-01 frame takes about 3 ms to read and up to 10 ms to crop and preprocess, while the work itself is about 1.5 and 1 ms: the rest is spent waiting for the GIL (see below).

### A big recording: the background work is the limit

| | frames drawn per second | read | crop + preprocess |
|---|---|---|---|
| normal playback (`--lazy`) | 4.7-5.3 | 75-81 ms | 63-67 ms |
| histograms closed | 5.6 | 71 ms | 62 ms |
| every frame already in memory (9 of 10) | 8.1 | | |

With only 10 frames the default loading mode would soon have them all in memory, so the first row uses `--lazy`, which reads every frame when it is shown.

Here the order is the opposite of the sample files. The GUI thread spends about 75 ms per frame (building the PyVista grid ~18 ms, copying it into the view ~19 ms, the VTK draw ~37 ms) and could show about 8 frames per second, but reading and preparing a frame takes about 140 ms, one frame at a time, so the playback shows about 5.

- Reading a frame takes about 22 ms in a test without the GUI (with the file already in the cache of the system, as in the app when it plays in a loop) and 75-81 ms in the app, because the reader waits for the GIL while the GUI thread works (see below).
- Preparing a frame takes about 55 ms without the GUI and 63-67 ms in the app. It is limited by the speed of the memory: the frame is copied to float32 (100 MB) and the normalization goes over it again.

### The 3D view keeps the GIL while it draws

Reading and preparing a frame of Crop-01 in a background thread takes 1.8 ms when the GUI thread is idle and 11 ms while VTK draws the 3D view. VTK keeps the GIL for the whole draw, and czifile reads a frame one Z slice at a time, taking the GIL back for every slice. So the background threads spend most of their time waiting for the GUI thread, not working. A frame of the big recording has 95 slices, so a read has many chances to wait, and it takes 3 to 4 times longer in the app than alone.

## What was tried

### Free threading

On 3 December 2026 PySide6 and shiboken6 (6.12.1) had no wheels for free-threaded Python (cp314t), and on 9 December it was still the same: they publish only stable ABI wheels (cp310-abi3), which free-threaded Python cannot load. All the other dependencies (numpy, vtk, scipy, scikit-image, pandas, pyarrow) had free-threaded wheels. Without PySide6 the GUI cannot run on free-threaded Python, so this path is closed for now.

### Processes

- **Histograms in processes**: an option of `TaskRunner` ran the tasks in a `ProcessPoolExecutor`. The playback went from 48 to 35-38 frames per second, a histogram was ready in 26-28 ms instead of 22, and the first one took 4.6 s to start the processes. A histogram costs 2-3 ms, sending the 1.9 MB volume to the process costs about the same, and packing it runs in the GUI process, under the GIL.
- **Reading in a process**: in a test without the GUI on Crop-01, with the main thread kept busy by pure Python code, a read in a thread took 121 ms (1.4 ms when the main thread is idle). In a worker process the read itself took 2.4 ms, but getting the frame back took 37 ms with shared memory and 208 ms with a `ProcessPoolExecutor`, because the thread that receives the result in the main process also needs the GIL.

A process would also have to send back the prepared frame, 100 MB of float32 for a big recording, and the preparation is limited by the speed of the memory, which processes share like threads do.

### A shorter switch interval

`sys.setswitchinterval(0.0005)` makes the threads pass the GIL more often. It helped in a test without the GUI but made the real app slower: 34.6 instead of 40 frames per second.

### Memory map

czifile can map the file into memory (`CziFile(path, memmap=True)`) instead of reading it with normal file calls. All 600 frames of Crop-01 and Crop-02 are identical to the normal read, and reading alone is faster (Crop-01 from 0.95 to 0.76 ms, Crop-02 from 0.60 to 0.40 ms). In the app the gain is small and close to the spread between runs:

| frames drawn per second | normal read | memory map |
|---|---|---|
| Crop-01, normal playback | 39-41 | 40-44 |
| big recording, `--lazy` | 4.7-5.3 | 5.1-5.6 |

On the big recording the read goes from 75-81 to 61-69 ms. The app does not use the memory map yet.

### Two frames read at once

`VolumeController` reads and prepares one frame at a time. A version that read two at once (a frame that arrives after a newer one is cached but not shown) was measured twice:

- before #122 (SCRUM-166), on battery, it gave +17% on the big recording and -10% to -12% on the sample files, where the two threads compete for the GIL with the GUI;
- after #122, which prepares each frame on several threads, it makes the big recording slower: from 5.1-5.2 to 3.7-4.0 frames drawn per second, and the GUI thread runs a 5 ms timer about 100-110 ms late instead of 16-19 ms, so the window also responds later. Crop-01 goes from 41.0 to 38.6, Crop-02 stays the same.

It was not merged.

## What was merged

#110 recomputes the histograms at most 5 times per second during the playback. The first frame after a pause updates at once, the last frame is always shown, and dragging the intensity lines is still immediate.

| | before | after |
|---|---|---|
| Crop-01 at 30 fps | 27 fps | 30 fps |
| Crop-02 at max speed | 45 fps | 54 fps |
| Crop-01 at max speed | 48 fps | 48 fps |
| event loop delay | 15-18 ms | ~1 ms |

## What is left

- **Sample files**: the GUI thread is the limit, mostly the VTK draw. Faster reading or preparing can give at most 10-15%.
- **Big recordings**: there is room between the 5 frames per second of the playback and the 8 of the GUI alone.
  - The memory map gives a small gain for a one-line change in `CziSource`.
  - Reading in a separate process would avoid the GIL waits of the reader (22 ms of work, 75-81 ms in the app), at the cost of sending 50 MB per frame back to the GUI process. It was not tried on big frames.
  - In the GUI thread, building a new grid and copying it into the view take about 37 ms per frame. Updating the existing grid instead could save part of it.
- **Free threading**: worth another try when PySide6 publishes wheels for free-threaded Python.

## How to measure

Run the script from the repo folder:

```bash
uv run python scripts/playback_timing.py Experiment-933-Crop-01.czi
uv run python scripts/playback_timing.py big.czi --lazy
uv run python scripts/playback_timing.py big.czi --lazy --memmap
uv run python scripts/playback_timing.py big.czi --full
```

- without options the app keeps its default loading mode, which reads the next frames in advance;
- `--lazy` keeps no frame in memory and plays in a loop, so the reading is measured also on a short recording;
- `--full` prepares the frames before playing and then plays only the ones in memory, so it measures how fast the GUI alone can go;
- `--memmap` reads the file through a memory map.

On a laptop keep the charger plugged in. On battery the processor is slower and the numbers change, so the report says "ON BATTERY". Run every case more than once: single runs differ by up to 15%.
