# User Guide

This guide explains how to do most tasks using ApKit4D. It assumes you have already [obtained the software](getting-started).

## Overview of the ApKit4D Graphical User Interface (GUI)

Right after starting the ApKit4D GUI, you will see the **main window**, which contains a menu bar, a left panel, a right panel, and a center panel.

The **left panel** hosts three collapsible sections:

1. _Appearance_: enables you to manipulate the visual appearance of the 3D view and the window in general;
2. _Visualization Sub-ROI_: to select a [sub-region of interest](#the-visualization-sub-roi) (ROI) in the 3D view;
3. _Histograms_: hosts three interactive histograms. During playback, the histograms are updated at each time frame.

The **center panel** lets you drop a file to open and then displays its contents in an interactive **3D view**. Right under it there are the controls for the playback of the 4D recording, which allow you to play, pause, and navigate through the time dimension. Here you can move through time frames, adjust the playback speed by updating the frame per seconds (FPS) value, and change the palyback step which allows you to jump every n-th frame.

> [!TIP]
> By hovering your mouse cursor on most of the controls, a tooltip will appear with a short description of its functionality.


The **right panel** is home to the [pipeline](#running-the-processing-pipeline), consisting of five collapsible sections, each corresponding to a step in the processing pipeline, and each contains a set of controls that allow you to configure the parameters for that specific step. At the bottom end of the panel an interactive summary of the processing is found. This shows the current status of the processing, with estimated time of arrival (ETA) and progress bar.

![main window](images/user_guide/window_overview.png)

## Loading a CZI file

You can load a CZI file by either dragging and dropping it into the center panel or by using the **File > Open...** menu in the menu bar. Once the file is loaded, you will see its contents displayed in the 3D view and at least the histogram of the _Raw ROI Intensities_ populated (the histogram of the _Preprocessed ROI intensities in [0, 1]_ is populated only if normalization is enabled under the _Preprocessing_ step of the pipeline. The histogram of the _LoG response of the candidates_ is populated only after carrying out blob detection on the current frame).

![loading a CZI file](images/user_guide/loading_a_czi.png)

## The 3D view

Initially, the 3D view plots the intensity values of the loaded CZI file. In fact, the **first histogram** plots the distribution of occurrences of intensity values in the loaded CZI file, before they undergo any processing. This is also reflected by the **scalar bar** in the bottom right of the 3D view. The values are normalized to the range [0, 1] by default at the beginning.

In the 3D view, you can rotate and zoom the volume by clicking-and-dragging and using the mouse wheel, respectively.

## Running the processing pipeline

By clicking on the ▶️ button on a step of the pipeline, you _run_ that step. If that step depends on previous steps being completed you are scheduling the pipeline to run up to that step: the previous steps will start running immediately and in order.

Changing parameters of a step that is required for a later step will invalidate the later steps.

> [!TIP]
> You can reset most controls to their default value by accessing their context-menu by right-clicking on them.
> ![Right click menu](images/user_guide/right_click_menu.png)

The steps are color coded to indicate their status:

- <span class="pipeline-status pipeline-status--idle">Gray</span>: the step has not been run yet
- <span class="pipeline-status pipeline-status--running">Orange</span>: the step is currently running
- <span class="pipeline-status pipeline-status--pending">Blue</span>: the step is waiting for previous steps to complete
- <span class="pipeline-status pipeline-status--completed">Green</span>: the step has completed successfully

> [!TIP]
> The parameters of the whole pipeline can be imported and exported to and from a `.json` file that you can store on disk and share. In the _File_ entry of the menu bar you will find the corresponding actions. Note that if for example the pipeline contains a ROI that exceeds the size of the current volume, the pipeline parameters cannot be imported.

### Selecting a region of interest (ROI) and cropping a range of frames

If you do not want to process the entire volume, you can select a region of interest (ROI) in the 3D view. To do so, click on the _Select ROI on 3D View_ button in the _Cropping & ROI_ section of the right panel. This will enable you to adjust a rectangular box around the region you want to process. Once you have selected the ROI, click on the _Accept_ button to confirm your selection. In the same panel you can also see the coordinates of the ROI you have selected, which you can also edit manually. You can later undo the cropping and return to the previous volume.

The **first histogram** hosts two adjustable vertical lines that indicate the minimum and maximum intensity values of the selected ROI, which are used to define a range for normalization.

The **second histogram** shows the distribution of occurrences of intensity values of the normalized ROI.

Other than selecting a ROI, you can also crop a range of frames to process. The rest of the processing will be restricted to the selected range of frames.

![Selecting a region of interest](images/user_guide/roi.png)

#### Save a cropped CZI

After selecting a region of interest and/or cropping the frame range, you can choose to save the results of such operations as a new `.czi` file via the _Save Cropped CZI_ button. The new `.czi` file will contain only the selected region of the original volume and the selected frame range.

### Preprocessing

The preprocessing takes the ROI and applies a series of filters to it. The filters are applied in the exact order they are listed in the _Preprocessing_ section of the right panel. Changing any of the parameters will have an immediately visible effect on the 3D view, and invalidate the later steps of the pipeline.

![user guide preprocessing](images/user_guide/preproc.png)

> [!NOTE]
> Normalization is required for the rest of the pipeline. It should remain enabled almost all the time.

### Blob detection

Blob detection is about identifying the algae and placing in the center of their highest density a sphere, by which we model the real organisms. You can adjust the minimum and maximum size of the blobs to be detected, as well as the threshold for detection.

The **third histogram** plots the response of the blob detection algorithm. The adjustable vertical line indicates the threshold for detection. Higher threshold means fewer blobs are detected, so more false negatives, while lower threshold means more blobs are detected, so more false positives.

You can find blobs on each frame you move to by enabling the _Find blobs (current frame)_ checkbox. Or you can find blobs on all frames in batch by clicking the ▶️ button.

From the _Appearance_ section you can adjust the size of the displayed blobs (_Blob size_) and their color (_Blob color_).

![blob detection](images/user_guide/blob_detection.png)

### Tracking and linking

The tracking and linking step is about linking the detected blobs across time frames. The 3D view will show the paths of the tracked blobs color-mapped based on the speed of the blob. From the _Appearance_ section, it is also possible to color the paths using a flat color or using a different color for each one, to better discern them.

Other than the linear assignment problem (LAP) we also have two greedy algorithms, the Brownian and the Conal. Being greedy algorithms, they are faster than the LAP, but they are also less accurate.

For the tracking, the _Appearance_ section lets you change

- the strategy for coloring the paths
  - by _Speed_: the color of the path is based on the speed of the blob,
  - by _Path_: the color of the path is based on the path ID, so each path has a different color,
  - _Flat_: all paths have the same color, which you can choose from the color picker
- the color map used to color the paths based on speed
- and the trail length, i.e. how many previous frames to show for each path.

![tracking and linking](images/user_guide/tracking_linking.png)

### Exporting the results

The last step of the pipeline collects the computed results and saves them on disk. You can choose between the [parquet](https://en.wikipedia.org/wiki/Apache_Parquet) (smaller) format or the CSV format. The ▶️ button runs the export.

Three files will be produced in the example in the image below:

- `Experiment-933-Crop-01_blobs.parquet`
- `Experiment-933-Crop-01_blobs_params.json`
- `Experiment-933-Crop-01_tracks.parquet`

The `..._tracks.parquet` file contains the information about the tracked and linked blobs, and the `..._blobs.parquet` file contains the detected blobs' information.

> [!WARNING]
> The `..._blobs_params.json` file contains the parameters for the whole pipeline and references the other two files and the `.czi`, so make sure to keep them together if you move them around.

Here you can also reduce the frame range further, by discarding the results for some of the computed frames, whose results won't be exported.

![exporting the results](images/user_guide/export.png)

## The Visualization Sub-ROI

The [ROI](#selecting-a-region-of-interest-roi-and-cropping-a-range-of-frames) selectable at the beginning of the [pipeline](#running-the-processing-pipeline) excludes a portion of the original volume, ignores it, discards it. Only what remains is considered for processing and [saving](#save-a-cropped-czi).

The **Visualization Sub-ROI** applies the same concepts but limits it to visualization: the volume outside the Sub-ROI is not discarded, and preprocessing results are still saved for it. Instead, you can adjust the opacity of the objects outside of the sub-ROI, so that you can focus further on a specific region of the preexisting ROI. The Sub-ROI is retained when [exporting a video](#exporting-a-recording-as-a-video).

![Visualization Sub-ROI](images/user_guide/sub_roi.png)

## Layers

```{image} images/user_guide/layers.png
:alt: layers
:width: 30%
:align: right
```

The _Layers_ item in the menu bar lets you toggle the visibility of each single item in the 3D view. [Detection](#blob-detection) and [tracking](#tracking-and-linking) add layers, that can be hidden or shown.

Layers are useful when you want to focus on a specific aspect of the results. They are also useful to control what is shown in the [exported video](#exporting-a-recording-as-a-video).

## Exporting a recording as a video

```{image} images/user_guide/export_video.png
:alt: export video dialog
:width: 50%
:align: left
```

If you have a file loaded, you can export a video of the recording by using the **File > Export as video...** menu in the menu bar. The exported video will show the 3D view as it is currently configured, so you can use the [Layers](#layers) and you can adjust the zoom and rotation directly.

The export video dialog lets you choose a range of frames to include in the video. This range must be contained in the range set in the [first step of the pipeline](#selecting-a-region-of-interest-roi-and-cropping-a-range-of-frames).

The _Video Settings_ let you adjust

- the video quality over file size ratio
- the frames per second, which affects the speed of the produced video
- the resolution of each frame in pixels
- the video encoder standard to use (H265 and AV1 are more efficient when compressing but they may be slower or less supported in general)
- the encoding preset to influence quality (slower -> more video quality)

The export will store an `.mp4` file on disk at the location you specified.

## Loading results back into the application

The results saved at the [end of the pipeline](#exporting-the-results) can be loaded back into the application. You can do so via dragging and dropping the `.json` produced by the export or by selecting the file via the menu bar **File > Open...**.

Since the `.json` file stores all the parameters of the pipeline and references the tabular results of [blob detection](#blob-detection) and [tracking](#tracking-and-linking), after loading the files you will see all the results being restored back into the application. This way you do not have to start from the beginning each time.

## Working with multiple CZI files at once

It is possible to run the processing on multiple `.czi` files in a queue. To do this you can navigate to **File > Open...** and select multiple files or drop a multiple selection into the application when there is no file loaded.

At any time you can add other files by navigating to **File > Add files...**.

> [!NOTE]
> In general, **File > Open...** _replaces_ the current opened file(s).

Right after loading more than one `.czi` file the _Multi-file processing_ pane will appear. You can toggle its visibility independently from the menu bar at **View > Multi-file processing**. Here, you will be able to switch between the processed files by double-clicking on each of them.

In the pane, for the currently selected file, visible in the 3D view, you can apply the _Common settings_ or some settings specific for it. When you are done, you press the **Run** button.

Once processing completes it will save the results separately for each input `.czi` file. In the example pictured below it stores the following file hierarchy

```text
multi
└── apkit4d-batch-2026-12-05
    ├── 1
    │   ├── Experiment-933-Crop-01_blobs.parquet
    │   ├── Experiment-933-Crop-01_blobs_params.json
    │   └── Experiment-933-Crop-01_tracks.parquet
    └── 2
        ├── Experiment-933-Crop-02_blobs.parquet
        ├── Experiment-933-Crop-02_blobs_params.json
        └── Experiment-933-Crop-02_tracks.parquet
```

At this point, when switching between the files, you will be able to see the results of the processing in the 3D view. Note that the entry in bold corresponds to the currently selected file.

![Multi file processing](images/user_guide/multi.png)
