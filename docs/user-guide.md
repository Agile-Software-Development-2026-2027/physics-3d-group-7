# User Guide

This guide explains how to do most tasks using ApKit4D. It assumes you have already [obtained the software](getting-started).

## Overview of the ApKit4D Graphical User Interface (GUI)

Right after starting the ApKit4D GUI, you will see the **main window**, which contains a menu bar, a left panel, a right panel, and a center panel.

The **left panel** hosts three collapsible sections:

1. _Appearance_: enables you to manipulate the visual appearance of the 3D view and the window in general;
2. _Visualization Sub-ROI_: to select a sub-region of interest (ROI) in the 3D view after the processing has completed, thus allowing you to focus on a specific region of the results at a time;
3. _Histograms_: hosts three interactive histograms. During playback, the histograms are updated at each time frame.

The **center panel** let's you drop a file to open and then displays its contents in an interactive **3D view**. Right under it there are the controls for the playback of the 4D recording, which allow you to play, pause, and navigate through the time dimension. Here you can move through time frames, adjust the playback speed by updating the frame per second (FPS) value, and change the payback step which allows you to jump every n-th frame.

> [!TIP]
> By hovering your mouse cursor on most of the controls, a tooltip will appear with a short description of its functionality.

The **right panel** is home to the [pipeline](#running-the-processing-pipeline), consisting of five collapsible sections, each corresponding to a step in the processing pipeline, and each contains a set of controls that allow you to configure the parameters for that specific step. At the bottom end of the panel an interactive summary of the processing is found. This shows the current status of the processing, with estimated time of arrival (ETA) and progress bar.

![main window](images/user_guide_window_overview.png)

## Loading a CZI file

You can load a CZI file by either dragging and dropping it into the center panel or by using the **File > Open...** menu in the menu bar. Once the file is loaded, you will see its contents displayed in the 3D view and the histograms starting to get populated.

![loading a CZI file](images/user_guide_loading_a_czi.png)

## The 3D view

Initially, the 3D view plots the intensity values of the loaded CZI file. In fact, the **first histogram** plots the distribution of occurrences of intensity values in the loaded CZI file, before they undergo any processing. This is also reflected by the **scalar bar** in the bottom right of the 3D view. The values are normalized to the range [0, 1] by default at the beginning.

In the 3D view, you can rotate and zoom the volume by clicking-and-dragging and using the mouse wheel, respectively.

## Running the processing pipeline

By clicking on the ▶️ button on a step of the pipeline, you _run_ that step. If that step depends on previous steps being completed you are scheduling the pipeline to run up-to that step: the previous steps will start running immediately and in order.

Changing parameters of a step that is required for a later step will invalidate the later steps.

The steps are color coded to indicate their status:

- <span class="pipeline-status pipeline-status--idle">Gray</span>: the step has not been run yet
- <span class="pipeline-status pipeline-status--running">Orange</span>: the step is currently running
- <span class="pipeline-status pipeline-status--pending">Blue</span>: the step is waiting for previous steps to complete
- <span class="pipeline-status pipeline-status--completed">Green</span>: the step has completed successfully

### Selecting a region of interest (ROI) and cropping a range of frames

If you do not want to process the entire volume, you can select a region of interest (ROI) in the 3D view. To do so, click on the _Select ROI on 3D View_ button in the _Cropping & ROI_ section of the right panel. This will enable you to adjust a rectangular box around the region you want to process. Once you have selected the ROI, click on the _Accept_ button to confirm your selection. In the same panel you can also see the coordinates of the ROI you have selected, which you can also edit manually. You can later undo the cropping and return to the previous volume.

The **first histogram** hosts to adjustable vertical lines that indicate the minimum and maximum intensity values of the selected ROI, that are used to define a range for normalization.

The **second histogram** shows the distribution of occurrences of intensity values of the normalized ROI.

Other than selecting a ROI, you can also crop a range of frames to process. The rest of the processing will be restricted to the selected range of frames.

![user-guide-roi](images/user_guide_roi.png)

### Preprocessing

The preprocessing takes the ROI and applies a series of filters to it. The filters are applied in the exact order they are listed in the _Preprocessing_ section of the right panel. Changing any of the parameters will have an immediately visible effect on the 3D view, and invalidate the later steps of the pipeline.

![user guide preprocessing](images/user_guide_preproc.png)

> [!NOTE]
> Normalization is required for the rest of the pipeline. It should remain enabled almost all the time.

### Blob detection

Blob detection is about identifying the algae and placing in the center of their highest density a sphere, by which we model the real organisms. You can adjust the minimum and maximum size of the blobs to be detected, as well as the threshold for detection.

The **third histogram** plots the response of the blob detection algorithm. The adjustable vertical line indicates the threshold for detection. Higher threshold means less blobs are detected, so more false negatives, while lower threshold means more blobs are detected, so more false positives.

You can find blobs on each frame you move to by enabling the _Find blobs (current frame)_ checkbox. Or you can find blobs on all frames in batch by clicking the ▶️ button.

![blob detection](images/user_guide_blob_detection.png)

### Tracking and linking

The tracking and linking step is about linking the detected blobs across time frames. The 3D view will show the paths of the tracked blobs color mapped based on the speed of the blob. From the _Appearance_ section, it is also possible to color the paths using a flat color or using a different color for each one, to better discern them.

Other then the linear assignment problem (LAP) we also have two greedy algorithms, the Brownian and the Conal. Being greedy algorithms, they are faster than the LAP, but they are also less accurate.

![tracking and linking](images/user_guide_tracking_linking.png)

### Exporting the results

The last step of the pipeline collects the computed results and saves them on disk. You can choose between the [parquet](https://en.wikipedia.org/wiki/Apache_Parquet) (smaller) format or the CSV format, the ▶️ will run the export.

Three files will be produced in the example in the image below:

- `Experiment-933-Crop-01_tracks.parquet`
- `Experiment-933-Crop-01_blobs_params.json`
- `Experiment-933-Crop-01_blobs.parquet`

The `tracks.parquet` file contains the information about the tracked and linked blobs, and the `blobs.parquet` file contains the detected blobs' information. The `blobs_params.json` file contains the parameters for the whole pipeline and references the other two files, so make sure to keep them together if you move them around.

Here you can also reduce the frame range further, by discarding the results for some of the computed frames, whose results won't be exported.

![exporting the results](images/user_guide_export.png)

## Layers

```{image} images/user_guide_layers.png
:alt: layers
:width: 30%
:align: right
```

The _Layers_ item in the menu bar lets you toggle the visibility of each single item in the 3D view. [Detection](#blob-detection) and [tracking](#tracking-and-linking) add layers, that can be hidden or shown.

Layers are useful when you want to focus on a specific aspect of the results. They are also useful to control what is shown in the [exported video](#exporting-a-recording-as-a-video).

## Exporting a recording as a video

TODO

## Loading results back into the application

TODO

## Working with multiple CZI files at once

TODO
