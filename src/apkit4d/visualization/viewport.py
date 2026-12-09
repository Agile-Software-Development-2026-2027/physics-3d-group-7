from __future__ import annotations

import time
from enum import Enum, auto
from typing import Any, override

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkCommonCore import vtkCommand
from vtkmodules.vtkInteractionWidgets import vtkBoxRepresentation, vtkBoxWidget2
from vtkmodules.vtkRenderingCore import vtkPolyDataMapper

from apkit4d.core.roi import RegionOfInterest, _clamp_bounds_6d
from apkit4d.visualization.fps_counter import FpsCounter
from apkit4d.visualization.vis_sub_roi import (
    DEFAULT_OUTSIDE_OPACITY,
    VisSubRoiState,
    build_sub_roi_blobs_polydata,
    clamp_outside_opacity,
    compute_inside_mask,
    world_bounds_to_normalized_tex_coords,
)

"""
    in this file we define the viewport class, that is the widget that will be placed 
    at the center of the main window to visualize the 3D data.

    it is a subclass of Qwidget and it contains the QtInteractor that is used to interact with the 3D data.

"""

type Vec3D = np.ndarray[tuple[int], np.dtype[np.float64]]
type Bounds6D = tuple[float, float, float, float, float, float]

# two wheel steps closer than this (in seconds) are a fast scroll, and the zoom step grows
FAST_SCROLL_THRESHOLD = 0.12

# when the wheel stops for this long (in seconds) the view is drawn again at full quality.
# it must stay above FAST_SCROLL_THRESHOLD, otherwise during a fast scroll a full quality frame
# could be drawn between two steps
FULL_QUALITY_DELAY = 0.2

# while the view moves the volume is drawn with one ray every 2x2 pixels, scaled up to the whole view.
# it is about 2 times faster when zoomed in and the blobs keep their shape, only a bit softer
MOVING_IMAGE_SAMPLE_DISTANCE = 2.0

# the minimum time that must pass between two drag event to be processed
DRAG_RENDER_TIME_DEBOUNCE_SECONDS = 0.030

# how the view looks until the user changes it from the left panel
DEFAULT_COLORMAP = "inferno"
DEFAULT_VOLUME_OPACITY = 1.0
DEFAULT_BACKGROUND = "gray"
DEFAULT_OUTLINE_COLOR = "white"
DEFAULT_TEXT_COLOR = "black"
VIS_SUB_ROI_PREVIEW_COLOR = "#f59e0b"

TRANSLATION_TOLERANCE = 1e-5  # tolerance for translation in ROI editing
_WIDGET_PLACE_TOLERANCE = 1e-9  # tolerance below which rep.PlaceWidget is skipped during drag

# Fixed topology for an axis-aligned 3D box wireframe: 12 2-point edges connecting 8 corners.
_BOX_WIREFRAME_LINES = np.array(
    (
        (2, 0, 1),
        (2, 1, 2),
        (2, 2, 3),
        (2, 3, 0),
        (2, 4, 5),
        (2, 5, 6),
        (2, 6, 7),
        (2, 7, 4),
        (2, 0, 4),
        (2, 1, 5),
        (2, 2, 6),
        (2, 3, 7),
    ),
    dtype=np.int64,
).ravel()

DEFAULT_VELOCITY_SCALAR_BAR_TITLE = "Velocity (µm/s)"


class RoiMode(Enum):
    INACTIVE = auto()
    WAITING_FIRST_POINT = auto()
    DRAGGING = auto()
    EDITING = auto()


class VisSubRoiMode(Enum):
    INACTIVE = auto()
    WAITING_FIRST_POINT = auto()
    DRAGGING = auto()
    EDITING = auto()


class ScalarBarMode(Enum):
    VOLUME = auto()
    VELOCITY = auto()


class Viewport(QWidget):
    # signals emitted in the Roi selection
    roi_selection_started = Signal()
    roi_updated = Signal(object)
    roi_accepted = Signal(object)
    roi_cancelled = Signal()

    # signals emitted for displayed volume bounds and Visualization Sub-ROI interaction
    displayed_volume_bounds_updated = Signal(object)
    vis_sub_roi_selection_started = Signal()
    vis_sub_roi_bounds_changed = Signal(object)
    vis_sub_roi_interaction_ended = Signal()

    """ 
        the idea is to use a GLSL shader, that is if you do not know a small program run on GPU
        during the rendering, for each voxel of the volume that the GPU is rendering, the
        shader will check if the voxel is inside the sub-ROI, 
        and if it is not it will change its opacity


        VTK generates the shader code for the volume rendering, and we can add our own code to it
        using the hooks that VTK provides. the one we use is VTK::ComputeLighting::Exit, 
        so the code we write will be added there.

        VTK::ComputeLighting::Exit is a hook that is called after the lighting of the voxel 
        is computed, allowing us to modify the final color of the voxel.

        the code we add is in the _VIS_SUB_ROI_SHADER_SNIPPET variable, and it is very simple:
        -we check if the sub-roi is active
        -compute the limits of the sub-roi in the texture coordinates of the volume using mix()
        -we check if the voxel is inside the sub-roi (g_dataPos is the position of the voxel)
        -apply the outside opacity to the final color if it is not inside the sub-roi
    """

    _VIS_SUB_ROI_SHADER_HOOK: str = "//VTK::ComputeLighting::Exit"
    _VIS_SUB_ROI_SHADER_SNIPPET: str = """if (u_visRoiEnabled == 1) {
    vec3 roiTexMin = mix(in_texMin[0], in_texMax[0], u_visRoiMin);
    vec3 roiTexMax = mix(in_texMin[0], in_texMax[0], u_visRoiMax);
    bool insideRoi = all(greaterThanEqual(g_dataPos, roiTexMin)) &&
                    all(lessThanEqual(g_dataPos, roiTexMax));
    if (!insideRoi) {
        finalColor.a *= u_outsideOpacity;
    }
    }
    //VTK::ComputeLighting::Exit
    """

    """
        now we do the same thing for the trajectories, but we have to use a different hook, 
        because the trajectories are not rendered with the volume shader, but with the fragment 
        shader of the lines. so we use the hook VTK::Light::Impl, that is called for each fragment
        of the lines, and we can modify the final color of the fragment.

        the code we add is in the _TRAJECTORY_SUB_ROI_SNIPPET variable, and it is very similar 
        to the volume one:
        -we check if the sub-roi is active
        -compute the world position of the fragment using the inverse view projection matrix
        -we check if the world position is inside the sub-roi
        -apply the outside opacity to the final color if it is not inside the sub-roi
    """
    _TRAJECTORY_SUB_ROI_HOOK: str = "//VTK::Light::Impl"
    _TRAJECTORY_SUB_ROI_SNIPPET: str = """if (u_visRoiEnabled == 1) {
    vec4 ndc = vec4(
        (gl_FragCoord.xy - u_vpOrigin) / u_vpSize * 2.0 - 1.0,
        gl_FragCoord.z * 2.0 - 1.0,
        1.0
    );
    vec4 wp = u_invViewProj * ndc;
    vec3 worldPos = wp.xyz / wp.w;
    bool inside = all(greaterThanEqual(worldPos, u_visRoiMin)) &&
                  all(lessThanEqual(worldPos, u_visRoiMax));
    if (!inside) {
        if (u_outsideOpacity <= 0.0) { discard; }
        fragOutput0.a *= u_outsideOpacity;
    }
}
"""

    def __init__(self, parent=None):
        super().__init__(parent)

        # Set up the vertical layout for the widget
        self.main_layout = QVBoxLayout(self)

        self._volume_grid: pv.ImageData | None = None
        self._volume_visible: bool = True
        self._outline_visible: bool = True

        """Strong Python reference to the volume mapper so that PyVista does not delete '_lut' 
        (which is the lookup table) after removing the `"values"` scalar bar or replacing 'plotter.mapper'"""
        self._volume_mapper: Any = None

        self._blobs_poly: pv.PolyData | None = None
        self._blobs_visible: bool = True
        self._trajectories_poly: pv.PolyData | None = None
        self._blobs_source_poly: pv.PolyData | None = None
        self._blobs_inside_mask: np.ndarray | None = None
        self._blob_size = 4.0
        self._blob_color = (255, 0, 0)
        self._trajectories_line_width: float = 2.5

        # Set the margins to 0 so that we use the entire space
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        # that's the interactor we were talking about and here we add it to the layout
        # auto_update is off: by default pyvistaqt redraws the view 5 times a second even when
        # nothing changes, which keeps a weak GPU always busy. so the view is not redrawn by itself:
        # after changing the scene from the code (actors, opacity, colors, camera...) we must call
        # self._request_render(), as the methods below do, or the old frame stays on screen
        # until the mouse moves the view
        self.plotter = QtInteractor(self, auto_update=False)
        self.main_layout.addWidget(self.plotter.interactor)

        # store it for later when we have to restore it on show_volume(...., reset_camera=True)
        self._initial_camera_position = self.plotter.camera_position

        # when we drag the 3D view a lot of events fire and they slow down the main thread.
        # with this we ignore events that happen too cloose to each other
        self._last_drag_render_time: float = 0.0
        self._deferred_move_event: (
            tuple[Qt.MouseButton, Qt.MouseButton, Qt.KeyboardModifier, QPointF] | None
        ) = None
        self._drag_coalesce_timer = QTimer(self)
        self._drag_coalesce_timer.setSingleShot(True)
        self._drag_coalesce_timer.setInterval(30)
        self._drag_coalesce_timer.timeout.connect(self._flush_deferred_mouse_move)
        self.plotter.installEventFilter(self)

        # set up of some viewport things
        self.plotter.set_background(DEFAULT_BACKGROUND)
        self.plotter.add_axes()
        self.plotter.enable_terrain_style()
        self.min_zoom_dist: float = 0.0
        self.max_zoom_dist: float = float("inf")

        # we store the center and bounds
        self.volume_center: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None
        self.volume_bounds: Bounds6D | None = None

        # the look of the volume chosen by the user. we keep it here because a volume of another size
        # is added again from scratch, and without these it would go back to the defaults
        self._colormap: str = DEFAULT_COLORMAP
        self._volume_opacity: float = DEFAULT_VOLUME_OPACITY
        self._outline_color: str = DEFAULT_OUTLINE_COLOR
        self._text_color: str = DEFAULT_TEXT_COLOR
        # opacity unit distance that PyVista gives to the volume, set_volume_opacity scales it
        self._base_opacity_unit_distance: float = 1.0

        # scalar bar state: switches from volume intensities ("values") to trajectory velocity
        self._scalar_bar_mode: ScalarBarMode = ScalarBarMode.VOLUME
        self._scalar_bar_visible: bool = True
        self._velocity_scalar_bar_title: str | None = None
        self._velocity_scalar_bar_requested_visible: bool = True
        self._velocity_lut: pv.LookupTable | None = None
        self._velocity_bar_mapper: vtkPolyDataMapper | None = None

        # visualization-only Sub-ROI state (does not modify volume data or DATA ROI)
        self._vis_sub_roi_state: VisSubRoiState = VisSubRoiState(
            enabled=False,
            bounds=None,
            outside_opacity=DEFAULT_OUTSIDE_OPACITY,
        )
        # we save the last uniforms used to draw the volume and the trajectories,
        # so that we don't update them if they are the same
        self._last_volume_sub_roi_uniforms: (
            tuple[
                int,
                int,
                tuple[float, float, float],
                tuple[float, float, float],
                float,
            ]
            | None
        ) = None
        self._last_trajectories_sub_roi_uniforms: (
            tuple[
                int,
                int,
                tuple[float, float, float],
                tuple[float, float, float],
                float,
            ]
            | None
        ) = None

        # separate interaction state and 3D box widget for Visualization Sub-ROI
        self._vis_sub_roi_mode: VisSubRoiMode = VisSubRoiMode.INACTIVE
        self._vis_sub_roi_start_point: Vec3D | None = None
        self._vis_sub_roi_drag_bounds: Bounds6D | None = None
        self._vis_sub_roi_box_poly: pv.PolyData | None = None
        self._vis_sub_roi_box_rep: vtkBoxRepresentation | None = None
        self._vis_sub_roi_box_widget: vtkBoxWidget2 | None = None
        self._vis_sub_roi_widget_bounds: Bounds6D | None = None
        self._vis_sub_roi_virtual_bounds: Bounds6D | None = None

        # they are used in the zoom acceleration function
        self.last_zoom_time: float = 0.0
        self.current_zoom_factor: float = 0.01

        # state for the ROI selection
        self._roi_mode: RoiMode = RoiMode.INACTIVE
        self._roi_start_point: Vec3D | None = None
        self._current_roi: RegionOfInterest | None = None
        self._roi_box_poly: pv.PolyData | None = None

        """
            i'll use vtkBoxWidget2 and vtkBoxRepresentation to show the ROI as a 3D box 
            with handles that can be dragged to modify it. we will have 6 handels + 1
            at the center to drag the entire box
        """
        self._roi_box_rep: vtkBoxRepresentation | None = None
        self._roi_box_widget: vtkBoxWidget2 | None = None

        """
            to fix the box moving when the cursor is still outside the volume
            i'll keep a virtual box who follows us outside the volume,
            and we show instead only the version who fits in the volume
        """
        self._roi_widget_bounds: Bounds6D | None = None
        self._roi_virtual_bounds: Bounds6D | None = None

        iren = self.plotter.iren.interactor  # vtkRenderWindowInteractor

        # disable the default zoom so i can implement mine.
        # _stop_wheel_event already stops the wheel event before the default zoom, the factor at 0
        # is kept on purpose as a second guard
        style = iren.GetInteractorStyle()
        if style is not None:
            style.SetMouseWheelMotionFactor(0.0)

        for event in ("MouseWheelForwardEvent", "MouseWheelBackwardEvent"):
            iren.AddObserver(event, self._update_zoom_acceleration, 10.0)

        # observers for the zoom events with a lower priority than acceleration, so that
        # the acceleration is updated first
        self._wheel_forward_tag = iren.AddObserver(
            "MouseWheelForwardEvent", self._on_mouse_wheel_forward, 5.0
        )
        self._wheel_backward_tag = iren.AddObserver(
            "MouseWheelBackwardEvent", self._on_mouse_wheel_backward, 5.0
        )

        # while the wheel turns the view is drawn at the lower quality used for moving cameras,
        # when it stops for FULL_QUALITY_DELAY it is drawn once at full quality
        self._full_quality_timer = QTimer(self)
        self._full_quality_timer.setSingleShot(True)
        self._full_quality_timer.setInterval(round(FULL_QUALITY_DELAY * 1000))
        self._full_quality_timer.timeout.connect(self._request_full_quality_render)

        self._render_fps_ticker = FpsCounter(window_seconds=1.0)

        # before every redraw the quality of the volume is chosen, see _set_volume_quality
        render_window = self.plotter.render_window
        if render_window is not None:
            render_window.AddObserver("StartEvent", self._set_volume_quality)
            render_window.AddObserver("StartEvent", self._sync_trajectories_camera_uniforms)
            render_window.AddObserver("EndEvent", self._on_render_end)

        # the wheel events are not here: _stop_wheel_event stops them before they get to this observer,
        # so the wheel zoom is kept inside the limits by the clamp in compute_local_zoom_step
        for event in ("InteractionEvent", "EndInteractionEvent"):
            iren.AddObserver(event, self._limit_zoom, -1.0)

        # observers for the ROI selection, they have a high priority
        # so that we can block the rotation of the camera
        self._left_press_tag = iren.AddObserver("LeftButtonPressEvent", self._on_left_button_press, 10.0)
        self._mouse_move_tag = iren.AddObserver("MouseMoveEvent", self._on_mouse_move, 10.0)
        self._left_release_tag = iren.AddObserver(
            "LeftButtonReleaseEvent", self._on_left_button_release, 10.0
        )

        # TODO: the next step is also deactivating the default panning and maybe implement a custom one

    def screenshot(
        self, window_size: tuple[int, int] | None = None
    ) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
        """
        Captures the current 3D viewport rendered frame as an RGB numpy array.

        Args:
            window_size: Optional output size as (width, height) in pixels.

        Returns:
            np.ndarray: Sized [Height x Width x 3] with dtype uint8.
        """

        with self.plotter.window_size_context(window_size):
            # Scene updates are deferred through QWidget.update; screenshots need a fresh render.
            self.plotter.render()
            img = self.plotter.screenshot(return_img=True)
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]  # discard the alpha channel
        return arr

    def show_volume(self, grid: pv.ImageData, reset_camera: bool = True, force_update: bool = False) -> None:
        """
        This function is used to visualize the 3D data in the viewport.

        Parameters:
            grid (pv.ImageData): PyVista ImageData object that we mapped in the data_mapper.py file.
                                 it contains the 3D data that we want to visualize.

            reset_camera (bool): restores camera position, zoom, rotation, distance to their initial
                                 values.

            force_update (bool): force a full copy of the PyVista grid. It is slow. Use it when the
                                 intensity between two frame is widely different. Otherwise the view
                                 will not update correctly.

        Returns:
            None
        """

        if grid is None or grid.n_points == 0:
            return

        # with this if we want to avoid to recreate the volume when we will change frames
        # we just update the values
        if (
            not force_update
            and self._volume_grid is not None
            and self._volume_grid.dimensions == grid.dimensions
            and self._volume_grid.spacing == grid.spacing
            and self._volume_grid.origin == grid.origin
        ):
            # "values" is the name of the point data we used in the data_mapper.py file
            # it represents the 3D data in a flattened format, which is the intensity
            # values of the voxels
            # I don't know if replace this with .active_scalars so that if we change the
            # name in the mapper we don't have to change it here too,
            # but for now we keep it as it is
            values = grid.point_data["values"]
            np.copyto(self._volume_grid.point_data["values"], values)

            # fixed the bug of blobs not moving caused by the missing call on
            # .Modified() on the scalars and the point data, that was needed to tell
            #  VTK that the data has changed
            self._volume_grid.GetPointData().GetScalars().Modified()
            self._volume_grid.point_data.Modified()
            self._volume_grid.Modified()

            # update the scalar range of the volume mapper and the volume scalar bar,
            # so that the colors are correct
            vmin, vmax = float(np.min(values)), float(np.max(values))
            vol_mapper = self._volume_mapper or self.plotter.actors["volume"].mapper
            vol_mapper.scalar_range = (vmin, vmax)
            if self._scalar_bar_mode == ScalarBarMode.VOLUME and "values" in self.plotter.scalar_bars:
                self.plotter.update_scalar_bar_range((vmin, vmax), name="values")

            # if is none we set it to the bounds of the volume
            # so that we can use it to clamp the sub-ROI bounds
            # in the shader and in the box widget
            if self.volume_bounds is None:
                self.volume_bounds = self._volume_grid.bounds

            if reset_camera:
                self.plotter.camera_position = self._initial_camera_position
                self.plotter.renderer.reset_camera(render=False)
            self._request_render()
            self.displayed_volume_bounds_updated.emit(self.volume_bounds)
            return

        self._volume_grid = grid.copy()

        # here we add the volume, that is the blob data
        # render=False here and below: PyVista would draw the view after each call (the scalar bar too),
        # we draw it once at the end
        actor = self.plotter.add_volume(
            self._volume_grid,
            cmap=self._colormap,
            opacity="linear",
            name="volume",
            mapper="gpu",
            render=False,
            show_scalar_bar=(self._scalar_bar_mode == ScalarBarMode.VOLUME),
            scalar_bar_args={"render": False},
        )
        actor.SetVisibility(self._volume_visible)
        if self._scalar_bar_mode == ScalarBarMode.VOLUME and "values" in self.plotter.scalar_bars:
            self.plotter.scalar_bars["values"].SetVisibility(self._scalar_bar_visible)

        # Keep a strong Python reference so PyVista's _BaseVolumeMapper.__del__ does not delete _lut
        # when the "values" scalar bar is removed or another actor replaces plotter.mapper.
        self._volume_mapper = actor.mapper

        # the gpu mapper lets us draw the moving frames at a lower resolution (see _set_volume_quality),
        # the smart one (PyVista's default) does not. with the sample distance taken from the voxel
        # spacing, as the smart mapper does, the still image is the same as before
        actor.mapper.LockSampleDistanceToInputSpacingOn()

        # the new volume and its scalar bar get the opacity and the text color chosen by the user
        self._base_opacity_unit_distance = actor.prop.opacity_unit_distance
        self._apply_volume_opacity(actor)
        self._configure_volume_sub_roi_shader(actor)
        self._paint_text()

        # with this we can see the cube borders
        outline = self.plotter.add_mesh(
            self._volume_grid.outline(),
            color=self._outline_color,
            line_width=2,
            name="outline",
            render=False,
        )
        outline.SetVisibility(self._outline_visible)

        # store the center and bounds
        self.volume_center = np.array(self._volume_grid.center, dtype=np.float64)
        self.volume_bounds = self._volume_grid.bounds

        # Re-sync uniforms and polygonal display layers now that
        # self._volume_grid.bounds is updated for the new grid.
        effective_sub_roi = self._effective_vis_sub_roi_state()
        self._sync_volume_sub_roi_uniforms(actor, state=effective_sub_roi)
        self._sync_blobs_sub_roi(state=effective_sub_roi)
        self._sync_trajectories_sub_roi(state=effective_sub_roi)

        # Keep an already-visible VIS_SUB_ROI box clamped inside the newly displayed grid bounds.
        if (
            self._vis_sub_roi_state.bounds is not None
            and self.volume_bounds is not None
            and (
                self._vis_sub_roi_mode == VisSubRoiMode.EDITING
                or "vis_sub_roi_preview" in self.plotter.actors
            )
        ):
            clamped = RegionOfInterest.from_bounds(
                self._vis_sub_roi_state.bounds,
                volume_bounds=self.volume_bounds,
            ).bounds
            self._update_vis_sub_roi_preview_box(clamped)
            if self._vis_sub_roi_mode == VisSubRoiMode.EDITING:
                self._enable_vis_sub_roi_box_widget(clamped)

        # i think setting max and min zoom only the first time we show the volume or when we reset
        # should work, that kinda depends on how we are going to handle future ROIs
        if self.max_zoom_dist == float("inf") or reset_camera:
            diagonal = self._volume_grid.length
            self.min_zoom_dist = diagonal * 0.1
            self.max_zoom_dist = diagonal * 4.0

        # since we work with 4D data i've put the reset as an option, we don't want to reset on every frame,
        # but it could be useful in some cases, so we leave it as an option for now.
        # we call the reset_camera of the renderer: the one of the plotter draws the view
        # even with render=False
        if reset_camera:
            self.plotter.renderer.reset_camera(render=False)

        self._request_render()
        self.displayed_volume_bounds_updated.emit(self.volume_bounds)

    def set_volume_visible(self, visible: bool) -> None:
        """Show or hide the volume without discarding its current data."""
        self._volume_visible = bool(visible)
        actor = self.plotter.actors.get("volume")
        if actor is not None:
            actor.SetVisibility(self._volume_visible)
            self._request_render()

    def set_outline_visible(self, visible: bool) -> None:
        """Show or hide the outline of the volume."""
        self._outline_visible = bool(visible)
        actor = self.plotter.actors.get("outline")
        if actor is not None:
            actor.SetVisibility(self._outline_visible)
            self._request_render()

    def set_scalar_bar_visible(self, visible: bool) -> None:
        """Show or hide the active scalar bar without changing its mode or lookup table."""
        self._scalar_bar_visible = bool(visible)
        if self._scalar_bar_mode == ScalarBarMode.VOLUME:
            scalar_bar = None
            if "values" in self.plotter.scalar_bars:
                scalar_bar = self.plotter.scalar_bars["values"]
            bar_visible = self._scalar_bar_visible
        else:
            title = self._velocity_scalar_bar_title
            scalar_bar = None
            if title is not None and title in self.plotter.scalar_bars:
                scalar_bar = self.plotter.scalar_bars[title]
            bar_visible = self._scalar_bar_visible and self._velocity_scalar_bar_requested_visible
        if scalar_bar is not None:
            scalar_bar.SetVisibility(bar_visible)
            self._request_render()

    def set_axes_visible(self, visible: bool) -> None:
        """Show or hide the orientation axes indicator."""
        axes = self.plotter.renderer.axes_actor
        if axes is not None:
            axes.SetVisibility(bool(visible))
            self._request_render()

    def set_colormap(self, name: str) -> None:
        """
        This function changes the colors of the volume. the scalar bar uses the same colors,
        so it changes too.

        Parameters:
            name (str): name of a matplotlib colormap, for example "inferno" or "viridis"

        Returns:
            None

        Raises:
            ValueError: if matplotlib has no colormap with this name
        """
        # we check the name now: a wrong one would break the next volume we add
        if name not in colormaps:
            raise ValueError(f"unknown colormap: {name}")

        self._colormap = name
        actor = self.plotter.actors.get("volume")
        if actor is not None:
            # the lookup table builds the new colors and keeps the opacity it already has
            vol_mapper = self._volume_mapper or actor.mapper
            vol_mapper.lookup_table.cmap = name
            self._request_render()

    def set_volume_opacity(self, opacity: float) -> None:
        """
        This function makes the volume more or less opaque.

        Parameters:
            opacity (float): 1.0 is the default look, 2.0 is twice as opaque, 0.5 half as opaque

        Returns:
            None

        Raises:
            ValueError: if the opacity is not greater than 0
        """
        if opacity <= 0:
            raise ValueError(f"the opacity must be greater than 0, got {opacity}")

        self._volume_opacity = opacity
        actor = self.plotter.actors.get("volume")
        if actor is not None:
            self._apply_volume_opacity(actor)
            self._request_render()

    def set_background(self, color: str) -> None:
        """
        This function changes the background color of the view.

        Parameters:
            color (str): a color name or a hex string, for example "black" or "#2b2d31"

        Returns:
            None
        """
        # the background stays when the volume is added again, so we don't need to keep it
        self.plotter.set_background(color)
        self._request_render()

    def set_outline_color(self, color: str) -> None:
        """
        This function changes the color of the lines around the volume.

        Parameters:
            color (str): a color name or a hex string, for example "white" or "#1f2328"

        Returns:
            None
        """
        self._outline_color = color
        actor = self.plotter.actors.get("outline")
        if actor is not None:
            actor.prop.color = color
            self._request_render()

    def set_text_color(self, color: str) -> None:
        """
        This function changes the color of the text of the scalar bar and of the axes,
        so that it can be read on the background.

        Parameters:
            color (str): a color name or a hex string, for example "black" or "#dcdfe4"

        Returns:
            None
        """
        self._text_color = color
        self._paint_text()
        self._request_render()

    @property
    def scalar_bar_mode(self) -> ScalarBarMode:
        """Whether the viewport scalar bar currently represents volume intensities or velocity."""
        return self._scalar_bar_mode

    @property
    def scalar_bar_visible(self) -> bool:
        """Whether the user-facing scalar bar layer is enabled."""
        return self._scalar_bar_visible

    def show_velocity_scalar_bar(
        self,
        vmin: float,
        vmax: float,
        colormap: str,
        *,
        visible: bool = True,
        title: str = DEFAULT_VELOCITY_SCALAR_BAR_TITLE,
    ) -> None:
        """Switch the viewport scalar bar to trajectory velocity with an independent lookup table."""
        cmap = colormap if colormap in colormaps else "turbo"
        lo = float(vmin) if np.isfinite(vmin) else 0.0
        hi = float(vmax) if np.isfinite(vmax) and vmax > lo else lo + 1.0

        # the lookup table is used to color the scalar bar and the trajectories, so we keep it here
        lut = pv.LookupTable(cmap=cmap)
        lut.scalar_range = (lo, hi)

        if self._velocity_bar_mapper is None:
            self._velocity_bar_mapper = vtkPolyDataMapper()
        # use the mapper to set the lookup table and the scalar range for the scalar bar
        self._velocity_bar_mapper.SetLookupTable(lut)
        self._velocity_bar_mapper.SetScalarRange(lo, hi)

        if "values" in self.plotter.scalar_bars:
            self.plotter.remove_scalar_bar("values", render=False)

        if (
            self._velocity_scalar_bar_title is not None
            and self._velocity_scalar_bar_title != title
            and self._velocity_scalar_bar_title in self.plotter.scalar_bars
        ):
            self.plotter.remove_scalar_bar(self._velocity_scalar_bar_title, render=False)

        if title in self.plotter.scalar_bars:
            self.plotter.scalar_bars[title].SetLookupTable(lut)
        else:
            self.plotter.add_scalar_bar(
                title=title, mapper=self._velocity_bar_mapper, fmt="%.1f", render=False
            )

        self._scalar_bar_mode = ScalarBarMode.VELOCITY
        self._velocity_scalar_bar_title = title
        self._velocity_scalar_bar_requested_visible = bool(visible)
        self._velocity_lut = lut
        self.plotter.scalar_bars[title].SetVisibility(bool(visible) and self._scalar_bar_visible)
        self._paint_text()
        self._request_render()

    def restore_volume_scalar_bar(self) -> None:
        """Remove the velocity scalar bar and restore the volume intensity ('values') scalar bar."""
        vol_actor = self.plotter.actors.get("volume")
        had_velocity_bar = (
            self._velocity_scalar_bar_title is not None
            and self._velocity_scalar_bar_title in self.plotter.scalar_bars
        )
        if (
            self._scalar_bar_mode == ScalarBarMode.VOLUME
            and not had_velocity_bar
            and (vol_actor is None or "values" in self.plotter.scalar_bars)
        ):
            return

        if had_velocity_bar and self._velocity_scalar_bar_title is not None:
            self.plotter.remove_scalar_bar(self._velocity_scalar_bar_title, render=False)

        self._scalar_bar_mode = ScalarBarMode.VOLUME
        self._velocity_scalar_bar_title = None
        self._velocity_lut = None

        if vol_actor is not None and "values" not in self.plotter.scalar_bars:
            vol_mapper = self._volume_mapper or vol_actor.mapper
            scalar_bar = self.plotter.add_scalar_bar(
                title="values", mapper=vol_mapper, fmt="%.1f", render=False
            )
            scalar_bar.SetVisibility(self._scalar_bar_visible)
            self._paint_text()

        self._request_render()

    def _apply_volume_opacity(self, actor: pv.Actor) -> None:
        """
        This function gives the volume the opacity chosen by the user.

        the opacity unit distance is how thick the volume must be to have the opacity of its colors:
        when it is smaller, the light goes through less volume and the volume looks more solid.
        so dividing it by the opacity makes the volume more opaque when the opacity grows.
        we don't touch the opacity of the colors: changing it with a list of values blanks the volume.

        Parameters:
            actor (pv.Actor): the actor of the volume

        Returns:
            None
        """
        actor.prop.opacity_unit_distance = self._base_opacity_unit_distance / self._volume_opacity  # pyright: ignore[reportAttributeAccessIssue]

    @property
    def vis_sub_roi_state(self) -> VisSubRoiState:
        """Current visualization-only Sub-ROI state for the volume actor."""
        return self._vis_sub_roi_state

    @property
    def vis_sub_roi_mode(self) -> VisSubRoiMode:
        """Current interactive selection/editing mode for the Visualization Sub-ROI."""
        return self._vis_sub_roi_mode

    @property
    def vis_sub_roi_handles_visible(self) -> bool:
        """Whether the Visualization Sub-ROI 3D interactive handles are currently enabled."""
        return self._vis_sub_roi_box_widget is not None and self._vis_sub_roi_box_widget.GetEnabled() != 0

    @property
    def vis_sub_roi_box_visible(self) -> bool:
        """Whether the Visualization Sub-ROI 3D wireframe or box handles are currently visible."""
        return "vis_sub_roi_preview" in self.plotter.actors or self.vis_sub_roi_handles_visible

    def _configure_volume_sub_roi_shader(self, actor: pv.Actor) -> None:
        """Attach the code GLSL we wrote to the shader"""
        # we get the property
        shader_prop = getattr(actor, "GetShaderProperty", lambda: None)()
        if shader_prop is not None and hasattr(shader_prop, "AddFragmentShaderReplacement"):
            # we clear the previous shader code, if any, and add the new one
            shader_prop.ClearFragmentShaderReplacement(self._VIS_SUB_ROI_SHADER_HOOK, False)
            """
            AddFragmentShaderReplacement arguments:
            - hook: the hook where we want to add our code
            - before: if True, the code is added before the hook, if False, after
            - code: the code we want to add
            - replace: if True, the code replaces the hook, if False, it is added to it
            """
            shader_prop.AddFragmentShaderReplacement(
                self._VIS_SUB_ROI_SHADER_HOOK,
                False,
                self._VIS_SUB_ROI_SHADER_SNIPPET,
                False,
            )
        # Reset uniform cache for the newly configured volume actor and sync immediately
        self._last_volume_sub_roi_uniforms = None
        self._sync_volume_sub_roi_uniforms(actor)

    def _sync_volume_sub_roi_uniforms(
        self,
        actor: pv.Actor | None = None,
        *,
        state: VisSubRoiState | None = None,
    ) -> None:
        """Transfer the current Sub-ROI state to the GLSL shader."""
        # take the actor
        vol_actor = actor if actor is not None else self.plotter.actors.get("volume")
        if vol_actor is None:
            return

        # get the shader property and its uniforms
        shader_prop = getattr(vol_actor, "GetShaderProperty", lambda: None)()
        uniforms = (
            shader_prop.GetFragmentCustomUniforms()
            if shader_prop is not None and hasattr(shader_prop, "GetFragmentCustomUniforms")
            else None
        )
        if uniforms is None:
            return

        # guarantee that the Sub-ROI bounds are clamped to the volume grid bounds
        grid_bounds = self._volume_grid.bounds if self._volume_grid is not None else None
        effective = state if state is not None else self._effective_vis_sub_roi_state()

        # check if sub-roi is active
        active = bool(effective.enabled and effective.bounds is not None and grid_bounds is not None)
        # convert the bounds in shader coordinates
        if active and effective.bounds is not None and grid_bounds is not None:
            u_min, u_max = world_bounds_to_normalized_tex_coords(effective.bounds, grid_bounds)
        else:
            # if not active we assign the bounds of the full volume so that the shader
            # get always valid values, even if they are not used
            u_min = (0.0, 0.0, 0.0)
            u_max = (1.0, 1.0, 1.0)

        enabled_i = 1 if active else 0
        outside_opacity = float(effective.outside_opacity)
        uniform_key = (id(vol_actor), enabled_i, u_min, u_max, outside_opacity)
        if self._last_volume_sub_roi_uniforms == uniform_key:
            return

        # here there is the actual transfer
        uniforms.SetUniformi("u_visRoiEnabled", enabled_i)
        uniforms.SetUniform3f("u_visRoiMin", [u_min[0], u_min[1], u_min[2]])
        uniforms.SetUniform3f("u_visRoiMax", [u_max[0], u_max[1], u_max[2]])
        uniforms.SetUniformf("u_outsideOpacity", outside_opacity)
        self._last_volume_sub_roi_uniforms = uniform_key

    def _effective_vis_sub_roi_state(self) -> VisSubRoiState:
        """Return current VisSubRoiState with bounds clamped to the displayed volume grid."""
        grid_bounds = (
            self.volume_bounds
            if self.volume_bounds is not None
            else (self._volume_grid.bounds if self._volume_grid is not None else None)
        )
        if grid_bounds is not None:
            return self._vis_sub_roi_state.with_clamped_bounds(grid_bounds)
        return self._vis_sub_roi_state

    def _apply_vis_sub_roi_state(self, state: VisSubRoiState) -> bool:
        """Update ``_vis_sub_roi_state`` and sync volume, blobs, and trajectories without rendering.

        Returns ``True`` when the visual attenuation state changed and a render is needed.
        """
        grid_bounds = (
            self.volume_bounds
            if self.volume_bounds is not None
            else (self._volume_grid.bounds if self._volume_grid is not None else None)
        )
        clamped = state.with_clamped_bounds(grid_bounds) if grid_bounds is not None else state
        prev_state = self._vis_sub_roi_state
        if clamped == prev_state:
            return False

        self._vis_sub_roi_state = clamped

        if not prev_state.enabled and not clamped.enabled:
            return False

        opacity_only = (
            prev_state.enabled
            and clamped.enabled
            and prev_state.bounds == clamped.bounds
            and prev_state.outside_opacity != clamped.outside_opacity
        )
        self._sync_volume_sub_roi_uniforms(state=clamped)
        self._sync_blobs_sub_roi(state=clamped, opacity_only=opacity_only)
        self._sync_trajectories_sub_roi(state=clamped)
        return True

    def set_vis_sub_roi_state(self, state: VisSubRoiState) -> None:
        """Apply a ``VisSubRoiState`` across volume, blobs, and trajectories without mutating data."""
        if self._apply_vis_sub_roi_state(state):
            self._request_render()

    def set_vis_sub_roi_enabled(self, enabled: bool) -> None:
        """Enable or disable the volume Sub-ROI effect while preserving bounds and opacity."""
        self.set_vis_sub_roi_state(
            VisSubRoiState(
                enabled=bool(enabled),
                bounds=self._vis_sub_roi_state.bounds,
                outside_opacity=self._vis_sub_roi_state.outside_opacity,
            )
        )

    def set_vis_sub_roi_bounds(self, bounds: Bounds6D | None) -> None:
        """Set world-space Sub-ROI bounds for volume attenuation without modifying volume data."""
        self.set_vis_sub_roi_state(
            VisSubRoiState(
                enabled=self._vis_sub_roi_state.enabled,
                bounds=bounds,
                outside_opacity=self._vis_sub_roi_state.outside_opacity,
            )
        )

    def set_vis_sub_roi_outside_opacity(self, outside_opacity: float) -> None:
        """Update outside opacity in ``[0.0, 1.0]`` while preserving bounds and enabled state."""
        self.set_vis_sub_roi_state(
            VisSubRoiState(
                enabled=self._vis_sub_roi_state.enabled,
                bounds=self._vis_sub_roi_state.bounds,
                outside_opacity=clamp_outside_opacity(outside_opacity),
            )
        )

    def clear_vis_sub_roi(self) -> None:
        """Clear Sub-ROI bounds and disable attenuation while preserving ``outside_opacity``."""
        self.stop_vis_sub_roi_interaction()
        self.set_vis_sub_roi_state(
            VisSubRoiState(
                enabled=False,
                bounds=None,
                outside_opacity=self._vis_sub_roi_state.outside_opacity,
            )
        )

    def reset_vis_sub_roi_state(self) -> None:
        """Stop VIS_SUB_ROI interaction and reset state to defaults (including outside opacity)."""
        self.stop_vis_sub_roi_interaction()
        self.set_vis_sub_roi_state(
            VisSubRoiState(
                enabled=False,
                bounds=None,
                outside_opacity=DEFAULT_OUTSIDE_OPACITY,
            )
        )

    # Visualization Sub-ROI interactive 3D selection and box handle methods
    # mirrored from ROI selection

    def start_vis_sub_roi_selection(self) -> None:
        """Enter click-and-drag selection mode for the Visualization Sub-ROI.

        Does nothing if no volume is currently displayed. If a DATA_ROI interaction is still
        active on the viewport, cancels it defensively so the two modes never overlap.
        """
        if self.volume_bounds is None:
            return

        if self._roi_mode != RoiMode.INACTIVE:
            self.cancel_roi_selection()

        self._disable_vis_sub_roi_box_widget()
        self._remove_vis_sub_roi_preview_actor()
        self._vis_sub_roi_start_point = None
        self._vis_sub_roi_drag_bounds = None
        self._vis_sub_roi_mode = VisSubRoiMode.WAITING_FIRST_POINT
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._request_render()
        self.vis_sub_roi_selection_started.emit()

    def stop_vis_sub_roi_interaction(self) -> None:
        """Exit VIS_SUB_ROI 3D selection/editing and hide its wireframe and handles.

        Preserves ``_vis_sub_roi_state`` (enabled flag, bounds, and outside opacity).
        """
        was_waiting_or_dragging = self._vis_sub_roi_mode in (
            VisSubRoiMode.WAITING_FIRST_POINT,
            VisSubRoiMode.DRAGGING,
        )
        had_interaction = self._vis_sub_roi_mode != VisSubRoiMode.INACTIVE or self.vis_sub_roi_box_visible

        self._vis_sub_roi_mode = VisSubRoiMode.INACTIVE
        self._vis_sub_roi_start_point = None
        self._vis_sub_roi_drag_bounds = None
        self._disable_vis_sub_roi_box_widget()
        self._remove_vis_sub_roi_preview_actor()

        if was_waiting_or_dragging and self._roi_mode == RoiMode.INACTIVE:
            self.unsetCursor()

        if had_interaction:
            self._full_quality_timer.stop()
            self._request_full_quality_render()
            self.vis_sub_roi_interaction_ended.emit()

    def show_vis_sub_roi_box(self, bounds: Bounds6D | None = None) -> None:
        """Display the VIS_SUB_ROI 3D wireframe and editing handles without altering effect state.

        Does nothing if no volume is displayed, no bounds are available, or DATA_ROI is active.
        """
        target_bounds = bounds if bounds is not None else self._vis_sub_roi_state.bounds
        if self.volume_bounds is None or target_bounds is None or self._roi_mode != RoiMode.INACTIVE:
            return

        clamped_bounds = RegionOfInterest.from_bounds(
            target_bounds,
            volume_bounds=self.volume_bounds,
        ).bounds
        self._vis_sub_roi_start_point = None
        self._vis_sub_roi_drag_bounds = None
        self._vis_sub_roi_mode = VisSubRoiMode.EDITING
        self.unsetCursor()
        self._update_vis_sub_roi_preview_box(clamped_bounds)
        self._enable_vis_sub_roi_box_widget(clamped_bounds)
        self._request_full_quality_render()

    def set_vis_sub_roi_box_visible(self, visible: bool, bounds: Bounds6D | None = None) -> None:
        """Show or hide the VIS_SUB_ROI 3D editing box independently of visualization state."""
        if visible:
            self.show_vis_sub_roi_box(bounds)
        else:
            self.stop_vis_sub_roi_interaction()

    def set_vis_sub_roi_handles_visible(
        self,
        visible: bool,
        bounds: Bounds6D | None = None,
    ) -> None:
        """Show or hide only the 3D editing handles while keeping the Sub-ROI wireframe outline."""
        if visible:
            self.show_vis_sub_roi_box(bounds)
            return

        was_waiting_or_dragging = self._vis_sub_roi_mode in (
            VisSubRoiMode.WAITING_FIRST_POINT,
            VisSubRoiMode.DRAGGING,
        )
        self._vis_sub_roi_mode = VisSubRoiMode.INACTIVE
        self._vis_sub_roi_start_point = None
        self._vis_sub_roi_drag_bounds = None
        self._disable_vis_sub_roi_box_widget()

        if was_waiting_or_dragging and self._roi_mode == RoiMode.INACTIVE:
            self.unsetCursor()

        target_bounds = bounds if bounds is not None else self._vis_sub_roi_state.bounds
        if (
            self.volume_bounds is not None
            and target_bounds is not None
            and self._roi_mode == RoiMode.INACTIVE
        ):
            clamped_bounds = RegionOfInterest.from_bounds(
                target_bounds,
                volume_bounds=self.volume_bounds,
            ).bounds
            self._update_vis_sub_roi_preview_box(clamped_bounds)

        self._full_quality_timer.stop()
        self._request_full_quality_render()

    def _remove_vis_sub_roi_preview_actor(self) -> None:
        """Remove the Visualization Sub-ROI wireframe actor from the plotter if it exists."""
        if "vis_sub_roi_preview" in self.plotter.actors:
            self.plotter.remove_actor("vis_sub_roi_preview", render=False)
        self._vis_sub_roi_box_poly = None

    @staticmethod
    def _box_corners(bounds: Bounds6D) -> np.ndarray:
        """Return the 8 corner coordinates (8, 3) of an axis-aligned bounding box."""
        x0, x1, y0, y1, z0, z1 = bounds
        return np.array(
            (
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y1, z0),
                (x0, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x1, y1, z1),
                (x0, y1, z1),
            ),
            dtype=np.float64,
        )

    def _update_vis_sub_roi_preview_box(self, bounds: Bounds6D) -> None:
        """Create or update in-place the Visualization Sub-ROI 3D wireframe box."""
        corners = self._box_corners(bounds)

        if self._vis_sub_roi_box_poly is not None and "vis_sub_roi_preview" in self.plotter.actors:
            np.copyto(np.asarray(self._vis_sub_roi_box_poly.points), corners)
            pts = self._vis_sub_roi_box_poly.GetPoints()
            if pts is not None:
                pts.Modified()
            self._vis_sub_roi_box_poly.Modified()
            return

        self._vis_sub_roi_box_poly = pv.PolyData(corners, lines=_BOX_WIREFRAME_LINES.copy())
        self.plotter.add_mesh(
            self._vis_sub_roi_box_poly,
            color=VIS_SUB_ROI_PREVIEW_COLOR,
            line_width=2.5,
            name="vis_sub_roi_preview",
            render=False,
        )

    def _ensure_vis_sub_roi_box_widget(self) -> None:
        """Lazily create a dedicated axis-aligned VTK box widget for Visualization Sub-ROI."""
        if self._vis_sub_roi_box_widget is not None and self._vis_sub_roi_box_rep is not None:
            return

        iren = self.plotter.iren.interactor
        if iren is None:
            return

        rep = vtkBoxRepresentation()
        rep.SetPlaceFactor(1.0)
        rep.InsideOutOn()
        rep.SetHandleSize(14.0)
        rep.GetOutlineProperty().SetColor(*pv.Color(VIS_SUB_ROI_PREVIEW_COLOR).float_rgb)

        widget = vtkBoxWidget2()
        widget.SetInteractor(iren)
        widget.SetRepresentation(rep)
        widget.SetRotationEnabled(False)

        widget.AddObserver(vtkCommand.StartInteractionEvent, self._on_vis_sub_roi_box_start_interaction)
        widget.AddObserver(vtkCommand.InteractionEvent, self._on_vis_sub_roi_box_interaction)
        widget.AddObserver(vtkCommand.EndInteractionEvent, self._on_vis_sub_roi_box_end_interaction)

        self._vis_sub_roi_box_rep = rep
        self._vis_sub_roi_box_widget = widget

    def _enable_vis_sub_roi_box_widget(self, bounds: Bounds6D) -> None:
        """Place the VIS_SUB_ROI box widget on ``bounds`` and enable handle interaction."""
        self._ensure_vis_sub_roi_box_widget()
        rep = self._vis_sub_roi_box_rep
        if rep is None or self._vis_sub_roi_box_widget is None:
            return

        rep.PlaceWidget(list(bounds))
        self._vis_sub_roi_box_widget.On()
        self._vis_sub_roi_virtual_bounds = None
        self._vis_sub_roi_widget_bounds = self._read_widget_bounds(rep)

    def _disable_vis_sub_roi_box_widget(self) -> None:
        """Turn off the VIS_SUB_ROI box widget handles if active."""
        if self._vis_sub_roi_box_widget is not None:
            self._vis_sub_roi_box_widget.Off()

        self._vis_sub_roi_virtual_bounds = None
        self._vis_sub_roi_widget_bounds = None

    # Sub-ROI selection and editing mouse event handlers

    def _on_vis_sub_roi_left_button_press(self) -> None:
        self._stop_wheel_event(self._left_press_tag)

        hit = self.pick_volume_bounds_point(clamp_if_outside=False)
        if hit is None:
            return

        self._vis_sub_roi_start_point = hit
        self._vis_sub_roi_drag_bounds = None
        self._vis_sub_roi_mode = VisSubRoiMode.DRAGGING

    def _on_vis_sub_roi_mouse_move(self) -> None:
        if self._vis_sub_roi_start_point is None or self.volume_bounds is None:
            return

        self._stop_wheel_event(self._mouse_move_tag)

        second_point = self.pick_volume_bounds_point(clamp_if_outside=True)
        if second_point is None:
            return

        view_dir = self._get_camera_view_direction()
        drag_bounds = RegionOfInterest.from_points(
            self._vis_sub_roi_start_point,
            second_point,
            volume_bounds=self.volume_bounds,
            view_direction=view_dir,
        ).bounds

        self._apply_vis_sub_roi_state(
            VisSubRoiState(
                enabled=True,
                bounds=drag_bounds,
                outside_opacity=self._vis_sub_roi_state.outside_opacity,
            )
        )
        applied_bounds = self._vis_sub_roi_state.bounds
        if applied_bounds is None:
            return
        self._vis_sub_roi_drag_bounds = applied_bounds
        self._update_vis_sub_roi_preview_box(applied_bounds)
        self._request_moving_render()
        self.vis_sub_roi_bounds_changed.emit(applied_bounds)

    def _on_vis_sub_roi_left_button_release(self) -> None:
        self._stop_wheel_event(self._left_release_tag)

        if (
            self._vis_sub_roi_drag_bounds is None
            and self._vis_sub_roi_start_point is not None
            and self.volume_bounds is not None
        ):
            view_dir = self._get_camera_view_direction()
            click_bounds = RegionOfInterest.from_points(
                self._vis_sub_roi_start_point,
                self._vis_sub_roi_start_point,
                volume_bounds=self.volume_bounds,
                view_direction=view_dir,
            ).bounds
            self._apply_vis_sub_roi_state(
                VisSubRoiState(
                    enabled=True,
                    bounds=click_bounds,
                    outside_opacity=self._vis_sub_roi_state.outside_opacity,
                )
            )
            applied_bounds = self._vis_sub_roi_state.bounds
            if applied_bounds is not None:
                self._vis_sub_roi_drag_bounds = applied_bounds
                self._update_vis_sub_roi_preview_box(applied_bounds)

        final_bounds = self._vis_sub_roi_drag_bounds
        self._vis_sub_roi_start_point = None
        self._vis_sub_roi_drag_bounds = None

        if final_bounds is not None:
            self._enable_vis_sub_roi_box_widget(final_bounds)
            self._vis_sub_roi_mode = VisSubRoiMode.EDITING
        else:
            self._vis_sub_roi_mode = VisSubRoiMode.INACTIVE

        self.unsetCursor()
        self._full_quality_timer.stop()
        self._request_full_quality_render()
        if final_bounds is not None:
            self.vis_sub_roi_bounds_changed.emit(final_bounds)

    def _on_vis_sub_roi_box_start_interaction(self, _obj: object, _event: str) -> None:
        self._vis_sub_roi_virtual_bounds = None

    def _on_vis_sub_roi_box_interaction(self, _obj: object, _event: str) -> None:
        if (
            self._vis_sub_roi_mode != VisSubRoiMode.EDITING
            or self._roi_mode != RoiMode.INACTIVE
            or self._vis_sub_roi_box_rep is None
            or self.volume_bounds is None
        ):
            return

        rep = self._vis_sub_roi_box_rep
        volume = self.volume_bounds

        new_bounds = self._read_widget_bounds(rep)
        previous_bounds = self._vis_sub_roi_widget_bounds or self._vis_sub_roi_state.bounds or new_bounds
        virtual_prev = self._vis_sub_roi_virtual_bounds or previous_bounds

        virtual: Bounds6D = (
            virtual_prev[0] + (new_bounds[0] - previous_bounds[0]),
            virtual_prev[1] + (new_bounds[1] - previous_bounds[1]),
            virtual_prev[2] + (new_bounds[2] - previous_bounds[2]),
            virtual_prev[3] + (new_bounds[3] - previous_bounds[3]),
            virtual_prev[4] + (new_bounds[4] - previous_bounds[4]),
            virtual_prev[5] + (new_bounds[5] - previous_bounds[5]),
        )

        biggest_side = max(volume[1] - volume[0], volume[3] - volume[2], volume[5] - volume[4])
        tol = TRANSLATION_TOLERANCE * biggest_side

        if self._is_pure_translation(new_bounds, previous_bounds, tol):
            size = (
                previous_bounds[1] - previous_bounds[0],
                previous_bounds[3] - previous_bounds[2],
                previous_bounds[5] - previous_bounds[4],
            )
            shown = self._slide_inside_volume(virtual, size, volume)
        else:
            shown = virtual

        self._vis_sub_roi_virtual_bounds = virtual
        clamped_bounds = _clamp_bounds_6d(shown, volume, min_size=1e-3)

        if any(abs(c - n) > _WIDGET_PLACE_TOLERANCE for c, n in zip(clamped_bounds, new_bounds, strict=True)):
            rep.PlaceWidget(list(clamped_bounds))
            self._vis_sub_roi_widget_bounds = self._read_widget_bounds(rep)
        else:
            self._vis_sub_roi_widget_bounds = new_bounds

        self._apply_vis_sub_roi_state(
            VisSubRoiState(
                enabled=self._vis_sub_roi_state.enabled,
                bounds=clamped_bounds,
                outside_opacity=self._vis_sub_roi_state.outside_opacity,
            )
        )
        applied_bounds = self._vis_sub_roi_state.bounds
        if applied_bounds is None:
            return
        self._update_vis_sub_roi_preview_box(applied_bounds)
        self._request_moving_render()
        self.vis_sub_roi_bounds_changed.emit(applied_bounds)

    def _on_vis_sub_roi_box_end_interaction(self, _obj: object, _event: str) -> None:
        self._vis_sub_roi_virtual_bounds = None

        if self._vis_sub_roi_mode != VisSubRoiMode.EDITING:
            return

        self._full_quality_timer.stop()
        self._request_full_quality_render()

    def _paint_text(self) -> None:
        """
        This function paints the text of the scalar bar and of the axes with the text color.
        PyVista has no option to change it after they are added, so we change it on the VTK objects.

        Returns:
            None
        """
        rgb = pv.Color(self._text_color).float_rgb
        for scalar_bar in self.plotter.scalar_bars.values():
            scalar_bar.GetLabelTextProperty().SetColor(rgb)
            scalar_bar.GetTitleTextProperty().SetColor(rgb)
            scalar_bar.GetTitleTextProperty().SetLineOffset(-15)

        axes = self.plotter.renderer.axes_actor
        if axes is not None:
            for caption in (
                axes.GetXAxisCaptionActor2D(),
                axes.GetYAxisCaptionActor2D(),
                axes.GetZAxisCaptionActor2D(),
            ):
                caption.GetCaptionTextProperty().SetColor(rgb)

    def _sync_blobs_sub_roi(
        self,
        *,
        state: VisSubRoiState | None = None,
        opacity_only: bool = False,
    ) -> None:
        """Update display RGBA for blobs in-place from immutable source copy without recreating actor."""
        if self._blobs_source_poly is None or self._blobs_poly is None or "blobs" not in self.plotter.actors:
            return

        actor = self.plotter.actors["blobs"]
        effective = state if state is not None else self._effective_vis_sub_roi_state()
        n_points = self._blobs_source_poly.n_points

        # If the number of points is unchanged and the display polydata already has an RGBA array,
        # we can update the RGBA values in-place without rebuilding the polydata.
        if self._blobs_poly.n_points == n_points and "rgba" in self._blobs_poly.point_data:
            rgba = np.asarray(self._blobs_poly.point_data["rgba"])
            if not opacity_only:
                r, g, b = self._blob_color
                rgba[:, 0] = min(255, max(0, int(r)))
                rgba[:, 1] = min(255, max(0, int(g)))
                rgba[:, 2] = min(255, max(0, int(b)))

            if effective.enabled and effective.bounds is not None:
                if (
                    not opacity_only
                    or self._blobs_inside_mask is None
                    or len(self._blobs_inside_mask) != n_points
                ):
                    self._blobs_inside_mask = compute_inside_mask(
                        np.asarray(self._blobs_source_poly.points),
                        effective.bounds,
                    )
                rgba[:, 3] = effective.outside_alpha
                rgba[self._blobs_inside_mask, 3] = 255
            else:
                self._blobs_inside_mask = None
                rgba[:, 3] = 255

            vtk_rgba = self._blobs_poly.GetPointData().GetArray("rgba")
            if vtk_rgba is not None:
                vtk_rgba.Modified()
            self._blobs_poly.Modified()

            # If the mapper input is not the same as the display polydata,
            # we need to update it as well, i've encountered a bug where
            # the shape of the array was different and it caused a crash,
            # so we check for that too
            mapper_input = actor.mapper.GetInput()
            if mapper_input is not None and mapper_input is not self._blobs_poly:
                mapper_rgba = mapper_input.GetPointData().GetArray("rgba")
                if mapper_rgba is not None and mapper_input.GetNumberOfPoints() == n_points:
                    mapper_arr = np.asarray(mapper_input.point_data["rgba"])
                    if mapper_arr.shape != rgba.shape:
                        mapper_input.ShallowCopy(self._blobs_poly)
                    elif not np.shares_memory(mapper_arr, rgba):
                        np.copyto(mapper_arr, rgba)
                    updated_rgba = mapper_input.GetPointData().GetArray("rgba")
                    if updated_rgba is not None:
                        updated_rgba.Modified()
                else:
                    mapper_input.ShallowCopy(self._blobs_poly)
                mapper_input.Modified()

            actor.mapper.Modified()
            actor.SetVisibility(self._blobs_visible)
            return

        self._blobs_inside_mask = None
        display_poly = build_sub_roi_blobs_polydata(
            self._blobs_source_poly,
            effective,
            base_rgb=self._blob_color,
        )
        self._blobs_poly.shallow_copy(display_poly)
        self._blobs_poly.Modified()
        # same check as above but if n_points changed
        mapper_input = actor.mapper.GetInput()
        if mapper_input is not None and mapper_input is not self._blobs_poly:
            mapper_input.ShallowCopy(display_poly)
            mapper_input.Modified()
        actor.mapper.Modified()
        actor.SetVisibility(self._blobs_visible)

    def show_blobs(self, poly: pv.PolyData) -> None:
        """
        This function is used to visualize the real blobs after the blob detection

        Parameters:
            poly (pv.PolyData): PyVista PolyData object that we mapped in the data_mapper.py file.
            it contains the data of specific blobs that we want to visualize.

        Returns:
            None
        """

        # remove past blobs if the new poly is empty, and return
        if poly is None or poly.n_points == 0:
            self._blobs_source_poly = None
            self._blobs_inside_mask = None
            if "blobs" in self.plotter.actors:
                self.plotter.remove_actor("blobs", render=False)
                self._blobs_poly = None
                self._request_render()
            else:
                self._blobs_poly = None
            return

        # Keep an immutable deep copy of caller data so display RGBA updates never mutate source data
        self._blobs_source_poly = poly.copy(deep=True)
        self._blobs_inside_mask = None
        display_poly = build_sub_roi_blobs_polydata(
            self._blobs_source_poly,
            self._effective_vis_sub_roi_state(),
            base_rgb=self._blob_color,
        )

        # if the blobs are already in the plotter we just update them
        if self._blobs_poly is not None and "blobs" in self.plotter.actors:
            # i can't use np.copyto here because the number of points can change
            # shallow copy substitues the pointers to the data
            self._blobs_poly.shallow_copy(display_poly)
            self._blobs_poly.Modified()
            actor = self.plotter.actors["blobs"]
            # again, check if the mapper input is not the same as the display polydata,
            # and if so, update it
            mapper_input = actor.mapper.GetInput()
            if mapper_input is not None and mapper_input is not self._blobs_poly:
                mapper_input.ShallowCopy(display_poly)
                mapper_input.Modified()
            actor.mapper.Modified()
            actor.SetVisibility(self._blobs_visible)
            self._request_render()
            return

        # Keep the display polydata for later updates
        self._blobs_poly = display_poly

        actor = self.plotter.add_mesh(
            self._blobs_poly,
            scalars="rgba",
            rgba=True,
            style="points_gaussian",
            emissive=False,
            render_points_as_spheres=True,
            show_scalar_bar=False,
            name="blobs",
            render=False,
        )

        actor.mapper.scale_factor = self._blob_size
        actor.SetVisibility(self._blobs_visible)
        self._request_render()

    def set_blob_size(self, size: float) -> None:
        """Set the size of the displayed blobs."""
        self._blob_size = size

        if "blobs" in self.plotter.actors:
            self.plotter.actors["blobs"].mapper.scale_factor = size
            self._request_render()

    def set_blob_color(self, color: tuple[int, int, int]) -> None:
        """Set the color of the displayed blobs."""
        self._blob_color = color
        self._sync_blobs_sub_roi()
        self._request_render()

    def set_blobs_visible(self, visible: bool) -> None:
        """Toggle visibility of rendered blob markers without discarding current-frame detections."""
        self._blobs_visible = bool(visible)
        if "blobs" in self.plotter.actors:
            self.plotter.actors["blobs"].SetVisibility(self._blobs_visible)
            self._request_render()

    def _configure_trajectories_sub_roi_shader(self, actor: pv.Actor) -> None:
        """Attach the FS-only Visualization Sub-ROI GLSL snippet and default uniforms to tracks."""
        shader_prop = getattr(actor, "GetShaderProperty", lambda: None)()
        if shader_prop is not None and hasattr(shader_prop, "AddFragmentShaderReplacement"):
            # Clear any previous Sub-ROI shader snippet to avoid duplicates
            # and add the new one, which is a no-op if the snippet is already present
            shader_prop.ClearFragmentShaderReplacement(self._TRAJECTORY_SUB_ROI_HOOK, False)
            shader_prop.AddFragmentShaderReplacement(
                self._TRAJECTORY_SUB_ROI_HOOK,
                False,
                self._TRAJECTORY_SUB_ROI_SNIPPET,
                False,
            )

        # get the shader uniforms and initialize them to default values,
        # which will be updated before rendering
        uniforms = (
            shader_prop.GetFragmentCustomUniforms()
            if shader_prop is not None and hasattr(shader_prop, "GetFragmentCustomUniforms")
            else None
        )
        if uniforms is not None:
            uniforms.SetUniformi("u_visRoiEnabled", 0)
            uniforms.SetUniform3f("u_visRoiMin", [0.0, 0.0, 0.0])
            uniforms.SetUniform3f("u_visRoiMax", [0.0, 0.0, 0.0])
            uniforms.SetUniformf("u_outsideOpacity", 1.0)
            uniforms.SetUniformMatrix4x4(
                "u_invViewProj",
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
            )
            uniforms.SetUniform2f("u_vpOrigin", [0.0, 0.0])
            uniforms.SetUniform2f("u_vpSize", [1.0, 1.0])

        # reset the uniform cache so the next sync will always update the shader uniforms
        self._last_trajectories_sub_roi_uniforms = None

    def _sync_trajectories_camera_uniforms(self, _obj: object, _event: str) -> None:
        """Update inverse view-projection and viewport uniforms before rendering trajectories.

        the idea is to get the current camera projection matrix and the viewport size and origin,
        and then compute the inverse of the projection matrix, which is needed for the shader to
        correctly transform the world coordinates of the trajectories into screen space.

        ps. help me i hate optimization and linear algebra, this is Orlando's fault
        """
        plotter = getattr(self, "plotter", None)
        if plotter is None or plotter.render_window is None or plotter.renderer is None:
            return

        # if no tracks we exit
        actor = plotter.actors.get("tracks_highlighted")
        if actor is None:
            return

        # if the sub_roi is not enabled or the bounds are None we exit
        state = self._vis_sub_roi_state
        if not state.enabled or state.bounds is None:
            return

        renderer = plotter.renderer
        # guard against zero-sized viewport, which can happen during window
        # resizing or when the plotter is hidden
        w, h = renderer.GetSize()
        if w <= 0 or h <= 0:
            return

        # fetch the shader property and its fragment custom uniforms, if available
        shader_prop = getattr(actor, "GetShaderProperty", lambda: None)()
        uniforms = (
            shader_prop.GetFragmentCustomUniforms()
            if shader_prop is not None and hasattr(shader_prop, "GetFragmentCustomUniforms")
            else None
        )
        if uniforms is None:
            return

        # force VTK to recompute the camera clipping range and get the current
        # composite projection matrix
        renderer.ResetCameraClippingRange()
        mat = plotter.camera.GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(),
            -1.0,
            1.0,
        )
        arr = np.array(
            [[mat.GetElement(r, c) for c in range(4)] for r in range(4)],
            dtype=np.float64,
        )
        try:
            # computer the matrix the shader needs, im honestly scared of math
            inv_t = np.linalg.inv(arr).T.astype(np.float32).ravel().tolist()
        except np.linalg.LinAlgError:
            return

        # we get the origin of the viwport and set the uniforms for the shader
        ox, oy = renderer.GetOrigin()
        uniforms.SetUniformMatrix4x4("u_invViewProj", inv_t)
        uniforms.SetUniform2f("u_vpOrigin", [float(ox), float(oy)])
        uniforms.SetUniform2f("u_vpSize", [float(w), float(h)])

    def _sync_trajectories_sub_roi(self, *, state: VisSubRoiState | None = None) -> None:
        """Transfer the current Sub-ROI state in world coordinates to the trajectories shader."

        takes an optional state argument, when _apply_vis_sub_roi_state calls this function
        it passes the new state, otherwise it uses the current state of the viewport.
        so that the already clamped VisSubRoiState is not clamped twice
        """

        # as always early exits

        actor = self.plotter.actors.get("tracks_highlighted")
        if actor is None:
            return

        shader_prop = getattr(actor, "GetShaderProperty", lambda: None)()
        uniforms = (
            shader_prop.GetFragmentCustomUniforms()
            if shader_prop is not None and hasattr(shader_prop, "GetFragmentCustomUniforms")
            else None
        )
        if uniforms is None:
            return

        effective = state if state is not None else self._effective_vis_sub_roi_state()
        active = bool(effective.enabled and effective.bounds is not None)
        # unpack the 6D bounds into 3D min and max
        # unlike the volume shader gere we dont need normalized coordinates,
        # the trajectories are already in world space
        if active and effective.bounds is not None:
            x0, x1, y0, y1, z0, z1 = effective.bounds
            u_min = (float(x0), float(y0), float(z0))
            u_max = (float(x1), float(y1), float(z1))
        else:
            u_min = (0.0, 0.0, 0.0)
            u_max = (0.0, 0.0, 0.0)

        enabled_i = 1 if active else 0
        outside_opacity = float(effective.outside_opacity)
        # by default an actor with opacity < 1.0 is considered translucent,
        # but we want to force it to be treated as opaque
        actor.SetForceTranslucent(bool(active and outside_opacity < 1.0))

        # cache the last uniforms
        uniform_key = (id(actor), enabled_i, u_min, u_max, outside_opacity)
        if self._last_trajectories_sub_roi_uniforms == uniform_key:
            return

        uniforms.SetUniformi("u_visRoiEnabled", enabled_i)
        uniforms.SetUniform3f("u_visRoiMin", [u_min[0], u_min[1], u_min[2]])
        uniforms.SetUniform3f("u_visRoiMax", [u_max[0], u_max[1], u_max[2]])
        uniforms.SetUniformf("u_outsideOpacity", outside_opacity)
        self._last_trajectories_sub_roi_uniforms = uniform_key

    def show_trajectories(
        self,
        highlighted: pv.PolyData | None,
        *,
        line_width: float = 2.5,
    ) -> None:
        """Render or update grouped 3D trajectory polylines colored by per-vertex RGB scalars."""
        if highlighted is None or highlighted.n_points == 0 or highlighted.n_cells == 0:
            self.clear_trajectories()
            return

        self._trajectories_line_width = float(line_width)
        # lightweight wrapper to share highlighted's underlying point/line/color memory buffers
        # while giving us a separate PolyData wrapper so setting active scalars or adding "rgb"
        # does not mutate the caller's highlighted object
        display_poly = pv.PolyData()
        display_poly.shallow_copy(highlighted)
        if "rgb" not in display_poly.point_data:
            if "rgba" not in display_poly.point_data:
                raise ValueError("Trajectory PolyData must contain 'rgb' or 'rgba' point_data.")
            rgb = np.ascontiguousarray(np.asarray(display_poly.point_data["rgba"], dtype=np.uint8)[:, :3])
            display_poly.point_data["rgb"] = rgb
        display_poly.set_active_scalars("rgb", preference="point")

        if self._trajectories_poly is not None and "tracks_highlighted" in self.plotter.actors:
            self._trajectories_poly.shallow_copy(display_poly)
            self._trajectories_poly.Modified()
            actor = self.plotter.actors["tracks_highlighted"]
            # if the mapper input is not the same as the display polydata,
            # we need to update it as well
            mapper_input = actor.mapper.GetInput()
            if mapper_input is not None and mapper_input is not self._trajectories_poly:
                mapper_input.ShallowCopy(display_poly)
                mapper_input.Modified()
            actor.mapper.Modified()
            actor.GetProperty().SetLineWidth(self._trajectories_line_width)
            self._sync_trajectories_sub_roi()
            self._request_render()
            return

        self._trajectories_poly = display_poly
        actor = self.plotter.add_mesh(
            self._trajectories_poly,
            scalars="rgb",
            rgb=True,
            line_width=self._trajectories_line_width,
            show_scalar_bar=False,
            name="tracks_highlighted",
            render=False,
        )
        self._configure_trajectories_sub_roi_shader(actor)
        self._sync_trajectories_sub_roi()
        self._request_render()

    def clear_trajectories(self) -> None:
        """Remove rendered trajectory polyline actors from the 3D scene."""
        self._last_trajectories_sub_roi_uniforms = None
        if "tracks_highlighted" in self.plotter.actors:
            self.plotter.remove_actor("tracks_highlighted", render=False)
            self._trajectories_poly = None
            self._request_render()
        else:
            self._trajectories_poly = None

    def clear(self):
        """
        This function is used to clear the viewport.

        it removes all the things from the plotter and resets the camera.

        Returns:
            None
        """
        self._volume_grid = None
        self._volume_mapper = None
        self._blobs_source_poly = None
        self._blobs_inside_mask = None
        self._blobs_poly = None
        self._trajectories_poly = None
        self.volume_center = None
        self.volume_bounds = None
        self.min_zoom_dist = 0.0
        self.max_zoom_dist = float("inf")
        self._vis_sub_roi_state = VisSubRoiState(
            enabled=False,
            bounds=None,
            outside_opacity=DEFAULT_OUTSIDE_OPACITY,
        )
        self._last_volume_sub_roi_uniforms = None
        self._last_trajectories_sub_roi_uniforms = None
        self._disable_roi_box_widget()
        self._disable_vis_sub_roi_box_widget()
        self._scalar_bar_mode = ScalarBarMode.VOLUME
        self._velocity_scalar_bar_title = None
        self._velocity_lut = None
        self._velocity_bar_mapper = None
        self.plotter.clear()
        # the reset_camera of the renderer as in show_volume, so the view is drawn only once, below
        self.plotter.renderer.reset_camera(render=False)

        # if the wheel has just moved, the full quality redraw is still waiting on the timer:
        # we stop it and draw the empty view at full quality now
        self._full_quality_timer.stop()
        self._request_full_quality_render()

        # clear the ROI selection
        self._roi_mode = RoiMode.INACTIVE
        self._roi_start_point = None
        self._current_roi = None
        self._roi_box_poly = None

        # clear the Visualization Sub-ROI interaction state
        self._vis_sub_roi_mode = VisSubRoiMode.INACTIVE
        self._vis_sub_roi_start_point = None
        self._vis_sub_roi_drag_bounds = None
        self._vis_sub_roi_box_poly = None
        self.unsetCursor()

    def clamp_point_to_bounds(self, point: Vec3D, bounds: Bounds6D | None) -> Vec3D:
        """
        This function is used to clamp a point to the 3d bounds of the volume, to ensure that
        the focal point of the zoom is always inside

        Parameters:
            point: the point to be clamped
            bounds: the bounds of the volume

        Returns:
            the clamped point
        """
        point = np.asarray(point, dtype=np.float64)

        # if the bounds are not set, we return the point as it is,
        # since we don't have any bounds to clamp
        if bounds is None or len(bounds) != 6:
            return point

        mins = np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float64)
        maxs = np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float64)
        return np.clip(point, mins, maxs)

    def clamp_camera_position(
        self, position: Vec3D, focal_point: Vec3D, min_dist: float, max_dist: float
    ) -> Vec3D:
        """
        This function is used to clamp the camera position to a certain distance
        from the focal point.

        Parameters:
            position: the current position of the camera
            focal_point: the focal point of the camera
            min_dist: the minimum distance from the focal point
            max_dist: the maximum distance from the focal point

        Returns:
            the new position of the camera clamped to the min and max distance
            from the focal point
        """

        # _limit_zoom passes already array but since this function could be useful in other context
        # i'll leave the conversion also here
        # i could also take min dist and max dist from the class but for the same reason
        # i'll leave them as parameters
        position = np.asarray(position, dtype=np.float64)
        focal_point = np.asarray(focal_point, dtype=np.float64)

        vec = position - focal_point
        dist = np.linalg.norm(vec)

        if dist == 0:
            return position

        # clip the distance to be within the min and max distance
        new_dist = np.clip(dist, min_dist, max_dist)
        return focal_point + (vec / dist) * new_dist

    def _limit_zoom(self, _obj: object, _event: str) -> None:
        """
        This function is used to limit the zoom of the camera.

        it is called while the user drags the view with the mouse and when the drag ends
        (the wheel zoom is limited in compute_local_zoom_step), it checks distance between
        camera position and focal point, it calls the clamp function and updates
        the camera position if needed.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """

        camera = self.plotter.camera
        position = np.array(camera.GetPosition(), dtype=np.float64)
        focal_point = np.array(camera.GetFocalPoint(), dtype=np.float64)

        new_pos = self.clamp_camera_position(position, focal_point, self.min_zoom_dist, self.max_zoom_dist)

        # avoid waste of rendering if the position is the same
        if not np.allclose(new_pos, position):
            camera.SetPosition(*new_pos)
            self.plotter.renderer.ResetCameraClippingRange()
            self._request_render()

    def _update_zoom_acceleration(self, _obj: object, _event: str) -> None:
        """
        This function is used to update the zoom acceleration of the camera.
        it is called when the user zooms in or out and checks the time between
        the last zoom event and the current zoom event, and updates the zoom factor

        Parameters:
            _obj: the object that called the event
            _event: the event that was called
        Returns:
            None
        """

        now = time.perf_counter()
        dt = now - self.last_zoom_time
        self.last_zoom_time = now

        # if the user is scrolling quickly, we increase the zoom factor
        if dt < FAST_SCROLL_THRESHOLD:
            # increase the zoom factor by 50% but clamp it to a maximum of 0.35
            self.current_zoom_factor = min(self.current_zoom_factor * 1.5, 0.35)
        else:
            # factor reset
            self.current_zoom_factor = 0.01

        # second guard on the default zoom, kept on purpose (see the comment in __init__)
        style = self.plotter.iren.interactor.GetInteractorStyle()
        if style is not None:
            style.SetMouseWheelMotionFactor(0.0)

    def compute_local_zoom_step(
        self,
        position: Vec3D,
        focal_point: Vec3D,
        target_point: Vec3D,
        volume_center: Vec3D | None = None,
        direction: int = 1,
        zoom_factor: float | None = None,
        min_dist: float | None = None,
        max_dist: float | None = None,
        bounds: Bounds6D | None = None,
    ) -> tuple[Vec3D, Vec3D]:
        """
        This function is used to compute the new camera position and focal point
        for cursor-based zooming, and re-centering zoom out

        Parameters:
            position: the current position of the camera
            focal_point: the current focal point of the camera
            target_point: the point under the cursor
            volume_center: the center of the volume
            direction: 1 for zoom in, -1 for zoom out
            zoom_factor: the zoom factor to be applied for the dynamic acceleration
            min_dist: the minimum distance from the focal point
            max_dist: the maximum distance from the focal point
            bounds: optional bounds to clamp the focal point

        Returns:
            tuple containing the new camera position and focal point as numpy arrays
        """

        # if the volume center is not provided, we use the focal point as the center
        center = volume_center if volume_center is not None else focal_point

        # use self values if they are not provided
        zoom_factor = self.current_zoom_factor if zoom_factor is None else zoom_factor
        min_dist = self.min_zoom_dist if min_dist is None else min_dist
        max_dist = self.max_zoom_dist if max_dist is None else max_dist
        bounds = self.volume_bounds if bounds is None else bounds

        vec = position - focal_point
        dist = float(np.linalg.norm(vec))
        if dist == 0.0:
            return position, focal_point

        # the direction vector from the focal point to the camera position (versor)
        view_dir_from_focal = vec / dist

        # calculate the step based on the zoom factor clamped between a range
        step = float(np.clip(zoom_factor, 0.01, 0.35))

        if direction > 0:
            # zoom in
            # we divide by (1 + step) so that the more we zoom in the less we zoom
            new_dist = max(dist / (1.0 + step), min_dist)

            """
                calculate the effective alpha for focal point adjustment based on the distance 
                change. the effective alpha is a value between 0 and 1 that represents how much 
                we move the focal point towards the target point

                why we use effective alpha? Theorem of similar triangles:
                if the camera zoom towards the object reducing the distance of 20%, the field
                of view is reduced also by 20%, if we want the target point to stay under the 
                cursor the focal point must move towards the target point also by 20%

                 


            """
            effective_alpha = (dist - new_dist) / dist if dist > 0 else 0.0

            # adjust the focal point
            new_focal = focal_point + effective_alpha * (target_point - focal_point)
            if bounds is not None:
                new_focal = self.clamp_point_to_bounds(new_focal, bounds)
        else:
            # zoom out that recenters the focal point towards the center of the volume
            # inverse of the zoom in formula
            new_dist = min(dist * (1.0 + step), max_dist)

            # calculate how close we are to a global view based on the distance from the center of the volume
            if np.isfinite(max_dist) and max_dist > min_dist:
                # global_ref_dist is the distance at which the volume is visible in its entirety
                global_ref_dist = min_dist + 0.45 * (max_dist - min_dist)
                # a value between 0 and 1 that represents how close we are to the global view
                homing_progress = float(
                    np.clip((new_dist - min_dist) / max(global_ref_dist - min_dist, 1e-6), 0.0, 1.0)
                )
                """
                    when we are close to the global view we want to move the focal point 
                    faster towards the center of the volume
                    so we increase the weightbased on the homing progress (how close we are), but we clamp it 
                    so that we don't move too fast neither too slow
                """
                homing_weight = float(np.clip(step + 0.25 * homing_progress, 0.05, 0.65))
            else:
                homing_weight = float(np.clip(step * 1.5, 0.10, 0.50))

            # adjust the focal point
            new_focal = focal_point + homing_weight * (center - focal_point)
            if bounds is not None:
                new_focal = self.clamp_point_to_bounds(new_focal, bounds)

        # update the camera position based on the new focal point and distance
        # new focal + new distance multiplied by the versor
        new_pos = new_focal + view_dir_from_focal * new_dist

        # this clamp must stay: it is the only thing that keeps the wheel zoom inside the limits,
        # because _stop_wheel_event stops the wheel event before it gets to _limit_zoom
        new_pos = self.clamp_camera_position(new_pos, new_focal, min_dist, max_dist)

        return new_pos, new_focal

    def _get_cursor_target_3d(self) -> Vec3D:
        """
        this function projects the current 2D mouse cursor position onto the 3D plane orthogonal
        to the camera passing through the current focal point (we take is z), clamped to volume bounds.

        Parameters:
            None

        Returns:
            the 3D coordinates of the target point under the cursor, clamped,
            as a numpy array of shape (3,)
        """
        camera = self.plotter.camera
        focal = np.array(camera.GetFocalPoint(), dtype=np.float64)

        iren = self.plotter.iren.interactor
        if iren is None:
            return focal

        x, y = iren.GetEventPosition()
        renderer = self.plotter.renderer

        """
            here we get the depth of the focal point:

            focal is a 3D point in world space, we need to get its depth in display space, 
            so that we can unproject the cursor position.

            to do this, we use:
            SetWorldPoint to set the world coordinates of the focal point, the 4th is
            the homogeneous coordinate. 

            then we call WorldToDisplay to convert it to display coordinates 

            and at the end we call GetDisplayPoint to get the display coordinates of the focal point, 
            which is a 3D point in display space where the 3rd coordinate is the depth value.

            now we have the depth

            (Idea stolen from Mario xD)
            dictionary:

            Homogeneous coordinates: are a system of coordinates used in projective and computer 
            geometry that represent an n-dimensional point using n+1 numbers.
            they are used to do Unified Matrix Transformations, which allows to represent translations, 
            rotations, scaling, and perspective projections in a single matrix form.

            World space: is the coordinate system in which the 3D objects are defined, it is a global
            coordinate system that is independent of the camera or the viewer.

            Display space: is the coordinate system in which the 2D screen coordinates are defined,
            it is a local coordinate system that depends on the camera and the viewport.

            World Coordinates: are the coordinates of a point in world space, they are usually represented
            as (x, y, z) or (x, y, z, w)

            Display Coordinates: are the coordinates of a point in display space, they are usually represented
            as (x, y, z) where z is the depth value.
        """

        renderer.SetWorldPoint(focal[0], focal[1], focal[2], 1.0)
        renderer.WorldToDisplay()
        focal_depth = renderer.GetDisplayPoint()[2]

        # now we set the display point to the cursor position with the depth of the focal point,
        # and we call DisplayToWorld to get the world coordinates of the cursor position at that
        # depth, which is the point on the plane orthogonal to the camera passing through the focal point.
        renderer.SetDisplayPoint(float(x), float(y), float(focal_depth))
        renderer.DisplayToWorld()
        # 4d point in world coordinates
        world_pt = renderer.GetWorldPoint()

        if world_pt[3] == 0.0:
            return focal

        # to get the 3D coordinates of the target point,
        # we divide the first three coordinates by the 4th coordinate
        target_3d = np.array(world_pt[:3], dtype=np.float64) / world_pt[3]

        # clamp the target just in case it is outside bounds
        if self.volume_bounds is not None:
            target_3d = self.clamp_point_to_bounds(target_3d, self.volume_bounds)

        return target_3d

    def _apply_wheel_zoom(self, direction: int) -> None:
        """
        this function executes a single zoom step toward the cursor.

        Parameters:
            direction: 1 for zoom in, -1 for zoom out
        Returns:
            None
        """
        camera = self.plotter.camera
        position = np.array(camera.GetPosition(), dtype=np.float64)
        focal_point = np.array(camera.GetFocalPoint(), dtype=np.float64)

        target_3d = self._get_cursor_target_3d()

        vol_center = self.volume_center if self.volume_center is not None else focal_point

        new_pos, new_focal = self.compute_local_zoom_step(
            position=position,
            focal_point=focal_point,
            target_point=target_3d,
            volume_center=vol_center,
            direction=direction,
        )

        # avoid waste of rendering again as in the limit zoom
        if not (np.allclose(new_pos, position) and np.allclose(new_focal, focal_point)):
            camera.SetFocalPoint(*new_focal)
            camera.SetPosition(*new_pos)
            self.plotter.renderer.ResetCameraClippingRange()
            self._request_moving_render()

    def _request_render(self) -> None:
        """
        This function asks Qt to repaint the view, and the repaint draws it once.
        more requests before the repaint are merged into one, so we can call it after every change.

        we don't use self.plotter.render(): it draws the view right away, and then the repaint that
        pyvistaqt asks for draws it a second time.

        Returns:
            None
        """
        # the plotter has two update(): QWidget.update from Qt and BasePlotter.update from PyVista.
        # we want the Qt one, so we call it by name instead of relying on the order of the parent classes
        QWidget.update(self.plotter)

    def _request_moving_render(self) -> None:
        """
        This function asks for a redraw of the view at the lower quality used while the camera moves,
        and starts the timer that asks for a full quality redraw when the wheel stops.

        Returns:
            None
        """
        render_window = self.plotter.render_window
        if render_window is None or self.plotter.iren is None:
            return

        render_window.SetDesiredUpdateRate(self.plotter.iren.interactor.GetDesiredUpdateRate())
        self._request_render()
        self._full_quality_timer.start()

    def _request_full_quality_render(self) -> None:
        """
        This function asks for a redraw of the view at full quality.
        it is called by the timer when the wheel stops, and by clear.

        Returns:
            None
        """
        # the timer can fire after the plotter has been closed
        render_window = self.plotter.render_window
        if render_window is None or self.plotter.iren is None:
            return

        # if the user started dragging the view in the meantime, VTK draws it at full quality itself
        # when the drag ends (state 0 means no interaction)
        style = self.plotter.iren.interactor.GetInteractorStyle()
        if style is not None and style.GetState() != 0:
            return

        render_window.SetDesiredUpdateRate(self.plotter.iren.interactor.GetStillUpdateRate())
        self._request_render()

    def _set_volume_quality(self, _obj: object, _event: str) -> None:
        """
        This function is called by VTK before every redraw: while the view moves the volume is drawn
        at a lower resolution, when it is still at full resolution.
        the view moves when the render window asks for more frames per second than the still rate:
        VTK does it while the user drags the view, _request_moving_render does it for the wheel.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        render_window = self.plotter.render_window
        if render_window is None or self.plotter.iren is None:
            return
        actor = self.plotter.actors.get("volume")
        if actor is None:
            return

        moving = render_window.GetDesiredUpdateRate() > self.plotter.iren.interactor.GetStillUpdateRate()
        actor.mapper.SetImageSampleDistance(MOVING_IMAGE_SAMPLE_DISTANCE if moving else 1.0)

    def _stop_wheel_event(self, tag: int) -> None:
        """
        This function stops the wheel event after our zoom, so it does not reach the default VTK zoom.
        with the wheel factor at 0 the default zoom does not move the camera, but it still draws
        the view two more times, once at full quality.

        Parameters:
            tag: the tag returned by AddObserver for our wheel observer

        Returns:
            None
        """
        self.plotter.iren.interactor.GetCommand(tag).SetAbortFlag(1)

    def _on_mouse_wheel_forward(self, _obj: object, _event: str) -> None:
        self._apply_wheel_zoom(direction=1)
        self._stop_wheel_event(self._wheel_forward_tag)

    def _on_mouse_wheel_backward(self, _obj: object, _event: str) -> None:
        self._apply_wheel_zoom(direction=-1)
        self._stop_wheel_event(self._wheel_backward_tag)

    """
        here i start the logic for the roi selection by click and drag
        for doing this i need to use the ray concept, it identifies the line that goes from
        the camera through the 3d space, so every point on this line.

        once we identify the ray we have to find the intersection with the volume
    """

    # i could refactor get_cursor_target_3d using this func, but i'll do it in the future
    # this is like the abstracted version of the code in get_cursor_target_3d
    def _display_to_world(self, x: float, y: float, depth: float) -> Vec3D | None:
        """
        This function converts a 2d point at a certain depth in display space to 3d world coordinates.

        Parameters:
            x: first coordinate in display space
            y: second coordinate in display space
            depth: the depth value in display space

        Returns:
            the 3D coordinates in world space as a numpy array of shape (3,)
            or None if the conversion is not possible
        """
        renderer = self.plotter.renderer
        # we set the display point to the given coordinates
        renderer.SetDisplayPoint(float(x), float(y), float(depth))
        # convert the coordinates
        renderer.DisplayToWorld()
        # get the world coordinates
        world_pt = renderer.GetWorldPoint()

        if world_pt[3] == 0.0:
            return None
        # we divide the first three coordinates by the fourth to get the 3D coordinates in world space
        # as i already mentioned we have a 4th coordinate because of GetWorldPoint,
        # which returns a 4D point in homogeneous coordinates
        return np.array(world_pt[:3], dtype=np.float64) / world_pt[3]

    def _get_cursor_ray_3d(self, screen_pos: tuple[int, int] | None = None) -> tuple[Vec3D, Vec3D] | None:
        """
        This function computes the 3D ray in the world space corresponding to the 2d cursor position

        Parameters:
            screen_pos: optional tuple of (x, y) coordinates in display space

        Returns:
            a tuple of two numpy arrays (ray_start, ray_end) representing the ray in 3D space
            this ray goes from Near plane(depth = 0.0) to Far plane(depth = 1.0)
        """

        if screen_pos is None:
            iren = self.plotter.iren.interactor
            if iren is None:
                return None
            x, y = iren.GetEventPosition()
        else:
            x, y = screen_pos

        ray_start = self._display_to_world(x, y, 0.0)
        ray_end = self._display_to_world(x, y, 1.0)
        if ray_start is None or ray_end is None:
            return None

        return ray_start, ray_end

    @staticmethod
    def _ray_intersects_bounds(ray_start: Vec3D, ray_end: Vec3D, bounds: Bounds6D) -> Vec3D | None:
        """
        this function calculates the first 3d point of intersection between a ray and the
        volume bounds aligned with the axes.
        it uses the slab method.

        SLAB METHOD: the idea is to consider the volume as the intersection of three slabs, one for each axis.
        a ray intersects the volume if and only if the time interval during which it travels inside all
        three slabs simultaneously is valid and overlapping

        Parameters:
            ray_start: the starting point of the ray in 3D space
            ray_end: the ending point of the ray in 3D space
            bounds: the bounds of the volume as a tuple (xmin, xmax, ymin, ymax, zmin, zmax)

        Returns:
            the first intersection point of the ray with the volume bounds as a numpy array of shape (3,)
            or None if there is no intersection
        """

        start = np.asarray(ray_start, dtype=np.float64)
        end = np.asarray(ray_end, dtype=np.float64)

        direction = end - start

        # box_min and box_max are the minimum and maximum coordinates of the volume bounds
        box_min = np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float64)
        box_max = np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float64)

        t_enter = 0.0
        t_exit = 1.0

        # now we iterate over the three axes (x, y, z) to compute the intersection intervals
        for i in range(3):
            # first case: ray parallel to the slab
            if abs(direction[i]) < 1e-12:
                # we check if the ray is outside the slab, if it is we return None, otherwise we continue
                if start[i] < box_min[i] or start[i] > box_max[i]:
                    return None

            # second case: ray not parallel to the slab
            else:
                # the ray is P(t) = start + t * direction,
                # in the i axes we have start[i] + t * direction[i]
                # i use inv_d just for efficiency
                inv_d = 1.0 / direction[i]
                # t value when it intersects box_min and box_max in the i axes, box[i] is our P(t)
                # we just resolve box_[i] = start[i] + t * direction[i] for t
                t1 = (box_min[i] - start[i]) * inv_d
                t2 = (box_max[i] - start[i]) * inv_d
                # we don't know which one is the near and which one is the far intersection
                # (dir could be negative), so we take the min and max
                t_near = min(t1, t2)
                t_far = max(t1, t2)

                # update t_enter and t_exit
                t_enter = max(t_enter, t_near)
                t_exit = min(t_exit, t_far)

                # if the enter time is greater than the exit time, the ray misses the box,
                # so we return None
                if t_enter > t_exit:
                    return None

        # we now return the first intersection point of the ray with the volume
        return start + t_enter * direction

    def pick_volume_bounds_point(
        self,
        screen_pos: tuple[int, int] | None = None,
        *,
        clamp_if_outside: bool = False,
    ) -> Vec3D | None:
        """
        find the 3D point on ``self.volume_bounds`` under the mouse cursor.


        Parameters:
            screen_pos: coordinates (x, y) in pixel optional (se None usa GetEventPosition()).
            clamp_if_outside:
                - False (used on the first click): returns None if the user clicks outside the volume.
                - True (used during the drag): if the cursor goes outside the volume's bounds,
                  it still projects the point and clamps it to the edges of ``self.volume_bounds``.

        Returns:
            the 3D coordinates of the point on the volume bounds under the cursor, or None
            if the cursor is outside the volume and ``clamp_if_outside`` is False
        """
        if self.volume_bounds is None:
            return None

        ray = self._get_cursor_ray_3d(screen_pos)
        if ray is None:
            return None

        hit = self._ray_intersects_bounds(ray[0], ray[1], self.volume_bounds)
        if hit is not None:
            return hit

        if not clamp_if_outside:
            return None

        # Fallback during the drag outside the volume:
        # we use the point projected on the focal plane and already clamped to self.volume_bounds
        return self._get_cursor_target_3d()

    # ROI selection methods

    @property
    def roi_mode(self) -> RoiMode:
        """
        This property returns the current ROI selection mode.

        Returns:
            str: The current ROI selection mode, which can be one of the following:
                - RoiMode.INACTIVE: No ROI selection is active.
                - RoiMode.WAITING_FIRST_POINT: waiting the first click to start the ROI selection.
                - RoiMode.DRAGGING: the user is dragging the mouse to select the ROI.
                - RoiMode.EDITING: the user is editing the ROI after it has been created.
        """
        return self._roi_mode

    @property
    def current_roi(self) -> RegionOfInterest | None:
        """
        This property returns the current Region of Interest being selected or edited or None.

        Returns:
            RegionOfInterest | None: The current ROI object if one is being selected or edited,
            otherwise None.
        """
        return self._current_roi

    def start_roi_selection(self) -> None:
        """
        This method starts the ROI selection process.
        It sets the ROI mode to "waiting_first_point" and prepares the viewport for ROI selection.
        if there is no volume loaded, it does nothing.

        Returns:
            None
        """
        if self.volume_bounds is None:
            return

        self.stop_vis_sub_roi_interaction()
        self._disable_roi_box_widget()
        self._remove_roi_preview_actor()
        self._roi_start_point = None
        self._current_roi = None
        self._roi_mode = RoiMode.WAITING_FIRST_POINT
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._request_render()
        self.roi_selection_started.emit()

    def cancel_roi_selection(self) -> None:
        """
        This method cancels the ROI selection process.
        It resets the ROI mode to "inactive" and removes any ROI preview from the viewport.

        Returns:
            None
        """
        self._roi_mode = RoiMode.INACTIVE
        self._roi_start_point = None
        self._current_roi = None
        self._disable_roi_box_widget()
        self._remove_roi_preview_actor()
        self.unsetCursor()
        self._full_quality_timer.stop()
        self._request_full_quality_render()
        self.roi_cancelled.emit()

    def _remove_roi_preview_actor(self) -> None:
        """
        removes the ROI preview actor from the plotter if it exists
        """
        if "roi_preview" in self.plotter.actors:
            self.plotter.remove_actor("roi_preview", render=False)
        self._roi_box_poly = None

    def _update_roi_preview_box(self, bounds: Bounds6D) -> None:
        """
        Creates or updates in-place the roi_preview that shows the ROI in 3D space.
        Parameters:
            bounds: The bounds of the ROI to visualize as a 3D box.

        Returns:
            None
        """
        # we create a box from the bounds and extract its edges to visualize it as a wireframe
        box_edges = pv.Box(bounds=bounds).extract_all_edges()

        # if the roi_preview already exists, we update it in-place to avoid creating a new actor
        if self._roi_box_poly is not None and "roi_preview" in self.plotter.actors:
            self._roi_box_poly.shallow_copy(box_edges)  # pyright: ignore[reportArgumentType]
            self._roi_box_poly.Modified()
            return

        # if the roi_preview does not exist, we create it and add it to the plotter
        self._roi_box_poly = pv.PolyData(box_edges)  # pyright: ignore[reportArgumentType]
        self.plotter.add_mesh(
            self._roi_box_poly,
            color="cyan",
            line_width=2.5,
            name="roi_preview",
            render=False,
        )

    def _get_camera_view_direction(self) -> Vec3D:
        """Returns the view direction of the camera (focal_point - position)"""
        camera = self.plotter.camera
        pos = np.array(camera.GetPosition(), dtype=np.float64)
        focal = np.array(camera.GetFocalPoint(), dtype=np.float64)
        return focal - pos

    def _on_left_button_press(self, _obj: object, _event: str) -> None:
        """
        when the user left-clicks, we check if we are in ROI selection mode and
        if we are waiting for the first point, if so, we block the camera rotation

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        if self._roi_mode == RoiMode.WAITING_FIRST_POINT:
            # just for comodity, i use stop_wheel_event here and in the func below,
            # to abort the default vtk event, we could refactor the func and make it more generic
            # but it is not a big deal for now
            self._stop_wheel_event(self._left_press_tag)

            # we pick the 3D point on the volume bounds under the cursor, without clamping it
            # if the user clicks outside the volume, we don't start the ROI selection as i said
            # in the function pick_volume_bounds_point
            hit = self.pick_volume_bounds_point(clamp_if_outside=False)
            if hit is None:
                return

            self._roi_start_point = hit
            self._roi_mode = RoiMode.DRAGGING
            return

        if self._roi_mode == RoiMode.INACTIVE and self._vis_sub_roi_mode == VisSubRoiMode.WAITING_FIRST_POINT:
            self._on_vis_sub_roi_left_button_press()

    def _on_mouse_move(self, _obj: object, _event: str) -> None:
        """
        during mouse movement, if we are in ROI dragging mode, we calculate the second 3D point on the volume,
        construct the ROI with extended depth, and update the preview box on screen.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        if self._roi_mode == RoiMode.DRAGGING:
            if self._roi_start_point is None or self.volume_bounds is None:
                return

            self._stop_wheel_event(self._mouse_move_tag)

            # we pick the 3D point on the volume bounds under the cursor, clamping it if it's outside
            second_point = self.pick_volume_bounds_point(clamp_if_outside=True)
            if second_point is None:
                return

            # we construct the ROI with the two points and the current view direction
            view_dir = self._get_camera_view_direction()
            self._current_roi = RegionOfInterest.from_points(
                self._roi_start_point,
                second_point,
                volume_bounds=self.volume_bounds,
                view_direction=view_dir,
            )
            self._update_roi_preview_box(self._current_roi.bounds)
            self._request_moving_render()
            self.roi_updated.emit(self._current_roi)
            return

        if self._roi_mode == RoiMode.INACTIVE and self._vis_sub_roi_mode == VisSubRoiMode.DRAGGING:
            self._on_vis_sub_roi_mouse_move()

    def _on_left_button_release(self, _obj: object, _event: str) -> None:
        """
        on left mouse button release, if we are in ROI dragging mode, we finalize the ROI selection.
        it passes to 'editing' mode, restores the cursor, and requests a full quality render of the viewport.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        if self._roi_mode == RoiMode.DRAGGING:
            self._stop_wheel_event(self._left_release_tag)

            # if the user did not move the mouse, we still create a valid initial ROI around the clicked point
            # we are covered by the min size of the ROI, so we don't need to worry about it being too small
            # the user could restart the selection it is his fault don't blame me for that
            if (
                self._current_roi is None
                and self._roi_start_point is not None
                and self.volume_bounds is not None
            ):
                view_dir = self._get_camera_view_direction()
                self._current_roi = RegionOfInterest.from_points(
                    self._roi_start_point,
                    self._roi_start_point,
                    volume_bounds=self.volume_bounds,
                    view_direction=view_dir,
                )
                self._update_roi_preview_box(self._current_roi.bounds)

            if self._current_roi is not None:
                self._enable_roi_box_widget(self._current_roi.bounds)
            self._roi_mode = RoiMode.EDITING
            self.unsetCursor()
            self._full_quality_timer.stop()
            self._request_full_quality_render()
            self.roi_updated.emit(self._current_roi)
            return

        if self._roi_mode == RoiMode.INACTIVE and self._vis_sub_roi_mode == VisSubRoiMode.DRAGGING:
            self._on_vis_sub_roi_left_button_release()

    def _ensure_roi_box_widget(self) -> None:
        """
        Creates and configures the VTK box widget and its representation the first time
        they are needed. Rotation is disabled so the box always stays axis-aligned

        Parameters:
            None

        Returns:
            None
        """
        if self._roi_box_widget is not None and self._roi_box_rep is not None:
            return

        iren = self.plotter.iren.interactor
        if iren is None:
            return

        rep = vtkBoxRepresentation()
        # if i don't put 1.0, the default is 0.5 so every time it would be like half the size
        rep.SetPlaceFactor(1.0)
        # we want the box to be drawn from the inside, so the user can see the volume inside it
        # normally the box is drawn from the outside, so it occludes the volume inside it
        rep.InsideOutOn()

        rep.SetHandleSize(14.0)

        # TODO: we could make the color of handles and box choosable in the left panel
        # and maybe also some hover effect on the handles, but for now we keep it simple

        widget = vtkBoxWidget2()
        widget.SetInteractor(iren)
        widget.SetRepresentation(rep)

        # disable rotation so the user can only resize faces or translate the box along X, Y, Z
        widget.SetRotationEnabled(False)

        # when the user grabs a handle, a new drag starts: forget the virtual box of the previous one
        widget.AddObserver(vtkCommand.StartInteractionEvent, self._on_box_widget_start_interaction)

        # while the user drags a handle, update and clamp the ROI at moving quality
        widget.AddObserver(vtkCommand.InteractionEvent, self._on_box_widget_interaction)
        # when the user releases the handle, draw the volume at full quality
        widget.AddObserver(vtkCommand.EndInteractionEvent, self._on_box_widget_end_interaction)

        self._roi_box_rep = rep
        self._roi_box_widget = widget

    def _enable_roi_box_widget(self, bounds: Bounds6D) -> None:
        """
        Places the VTK box widget on ``bounds`` and turns it on for interactive editing.

        Parameters:
            bounds: The bounds of the ROI to visualize as a 3D box.

        Returns:
            None
        """
        self._ensure_roi_box_widget()
        rep = self._roi_box_rep
        if rep is None or self._roi_box_widget is None:
            return

        rep.PlaceWidget(list(bounds))
        self._roi_box_widget.On()

        # a new box was placed so the virtual box is forgotten,
        # and we store where the widget handles are, to compute the next delta from it
        self._roi_virtual_bounds = None
        self._roi_widget_bounds = self._read_widget_bounds(rep)

    def _disable_roi_box_widget(self) -> None:
        """
        Turns off the VTK box widget handles if they are active.

        Parameters:
            None
        Returns:
            None
        """
        if self._roi_box_widget is not None:
            self._roi_box_widget.Off()

        # nothing is being edited anymore
        self._roi_virtual_bounds = None
        self._roi_widget_bounds = None

    def _on_box_widget_start_interaction(self, _obj: object, _event: str) -> None:
        """
        Called by VTK when the user grabs a handle of the box widget (a new drag starts).
        The virtual box is forgotten, so the new drag begins from the box that is displayed.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        self._roi_virtual_bounds = None

    def _on_box_widget_interaction(self, _obj: object, _event: str) -> None:
        """
        Called by VTK whenever the user drags a handle of the box widget.

        The widget moves by deltas, so we keep a "virtual" box that receives every delta with no
        limits, like the cursor does. The box we display is derived from the virtual one:

        - If the whole box is being moved, it is slid inside the volume keeping its size, so it
          stops at the edge and starts moving again only when the cursor comes back to the point
          where the virtual box fits in the volume again.
        - If a face is being dragged, the bounds are clamped one by one, so the face stops at the
          edge (the size changes because the user is resizing).

        The widget is always placed on the displayed box, so its handles never leave the volume.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        if (
            self._roi_mode != RoiMode.EDITING
            or self._roi_box_rep is None
            or self.volume_bounds is None
            or self._current_roi is None
        ):
            return

        rep = self._roi_box_rep
        volume = self.volume_bounds

        # new_bounds is the widget after the cursor moved
        new_bounds = self._read_widget_bounds(rep)
        # previous_bounds is the widget before the cursor moved, or the displayed ROI if we have no record
        previous_bounds = self._roi_widget_bounds or self._current_roi.bounds

        # the virtual box starts from the displayed one at the beginning of every drag
        virtual = self._roi_virtual_bounds or previous_bounds
        # add the movement of this event to every bound, with no limit from the volume
        # it's like where it would be if the user could drag outside the volume
        # we compute the movement by subtracting the new bounds from the previous bounds,
        # and we add it to the virtual box
        movement = np.subtract(new_bounds, previous_bounds)
        virtual = tuple(np.add(virtual, movement))

        # the tolerance depends on the size of the volume, see TRANSLATION_TOLERANCE
        # we take the biggest side of the volume, so the tolerance is proportional
        # to the size of the volume
        biggest_side = max(volume[1] - volume[0], volume[3] - volume[2], volume[5] - volume[4])
        tol = TRANSLATION_TOLERANCE * biggest_side

        if self._is_pure_translation(new_bounds, previous_bounds, tol):
            # moving the whole box: keep the size of the box that is displayed and slide it inside
            size = (
                # max x - min x, max y - min y, max z - min z
                previous_bounds[1] - previous_bounds[0],
                previous_bounds[3] - previous_bounds[2],
                previous_bounds[5] - previous_bounds[4],
            )
            shown = self._slide_inside_volume(virtual, size, volume)
        else:
            # if is a resize we take virtual as it is and clamp it
            # later when we call from_bounds
            shown = virtual

        # update the virtual box for the next event, and create the new ROI
        self._roi_virtual_bounds = virtual
        self._current_roi = RegionOfInterest.from_bounds(shown, volume_bounds=volume)

        # snap the widget handles back inside volume_bounds if the user dragged past the volume edge,
        # and remember what the widget holds, to compute the next delta from it
        rep.PlaceWidget(list(self._current_roi.bounds))
        self._roi_widget_bounds = self._read_widget_bounds(rep)

        # call to update the render
        self._update_roi_preview_box(self._current_roi.bounds)
        self._request_moving_render()
        self.roi_updated.emit(self._current_roi)

    def _on_box_widget_end_interaction(self, _obj: object, _event: str) -> None:
        """
        Called by VTK when the user finishes dragging a handle on the box widget.
        Forgets the virtual box (the next drag starts from the displayed one) and
        requests a full-quality render of the volume.

        Parameters:
            _obj: the object that called the event
            _event: the event that was called

        Returns:
            None
        """
        self._roi_virtual_bounds = None

        if self._roi_mode != RoiMode.EDITING:
            return

        self._full_quality_timer.stop()
        self._request_full_quality_render()

    def accept_roi_selection(self) -> RegionOfInterest | None:
        """
        Confirms the currently edited ROI, turns off the 3D editing handles and preview box,
        resets the mode to INACTIVE, and emits ``roi_accepted`` with the final RegionOfInterest.

        Parameters:
            None

        Returns:
            RegionOfInterest | None: The confirmed ROI, or None if no ROI was in editing mode.
        """
        if self._roi_mode != RoiMode.EDITING or self._current_roi is None:
            if self._roi_mode != RoiMode.INACTIVE:
                self._roi_mode = RoiMode.INACTIVE
                self._roi_start_point = None
                self._disable_roi_box_widget()
                self._remove_roi_preview_actor()
                self.unsetCursor()
                self._request_render()
            return None

        # read the latest bounds from the box widget representation one last time
        if self._roi_box_rep is not None and self.volume_bounds is not None:
            self._current_roi = RegionOfInterest.from_bounds(
                self._roi_box_rep.GetBounds(),
                volume_bounds=self.volume_bounds,
            )

        accepted_roi = self._current_roi

        # clean up the interactive widget and preview wireframe
        self._roi_mode = RoiMode.INACTIVE
        self._roi_start_point = None
        self._disable_roi_box_widget()
        self._remove_roi_preview_actor()
        self.unsetCursor()
        self._full_quality_timer.stop()
        self._request_full_quality_render()

        self.roi_accepted.emit(accepted_roi)
        return accepted_roi

    def set_roi_preview(self, roi: RegionOfInterest) -> None:
        """
        Sets or updates the ROI preview and 3D box widget from external coordinates
        (for example when the user types coordinates in the UI text fields).

        Parameters:
            roi: The RegionOfInterest object containing the new bounds to visualize.

        Returns:
            None
        """
        if self.volume_bounds is None:
            return

        self.stop_vis_sub_roi_interaction()
        self._current_roi = RegionOfInterest.from_bounds(
            roi.bounds,
            volume_bounds=self.volume_bounds,
        )
        self._roi_mode = RoiMode.EDITING
        self.unsetCursor()
        self._update_roi_preview_box(self._current_roi.bounds)
        self._enable_roi_box_widget(self._current_roi.bounds)
        self._request_full_quality_render()
        self.roi_updated.emit(self._current_roi)

    @staticmethod
    def _read_widget_bounds(rep: vtkBoxRepresentation) -> Bounds6D:
        """
        Reads the bounds a VTK box representation holds right now, as a tuple of Python floats.

        Parameters:
            rep: the representation of the box widget. The caller must already have checked
                that it exists, so this method never has to return None.

        Returns:
            Bounds6D: (x_min, x_max, y_min, y_max, z_min, z_max)
        """
        b = rep.GetBounds()
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))

    @staticmethod
    def _is_pure_translation(new_bounds: Bounds6D, old_bounds: Bounds6D, tol: float) -> bool:
        """
        Tells if ``new_bounds`` is ``old_bounds`` only moved, with the same size on every axis.
        Moving the whole box keeps its size, while dragging a face changes the size on one axis.

        Parameters:
            new_bounds: the bounds after the event.
            old_bounds: the bounds before the event.
            tol: the size can differ by this much (in micrometers) and still count as the same.

        Returns:
            bool: True if the box was only moved, False if it was resized.
        """
        for axis in range(3):
            lo, hi = 2 * axis, 2 * axis + 1  # positions of min and max of this axis in the tuple
            new_size = new_bounds[hi] - new_bounds[lo]
            old_size = old_bounds[hi] - old_bounds[lo]
            if abs(new_size - old_size) > tol:
                return False
        return True

    @staticmethod
    def _slide_inside_volume(
        virtual_bounds: Bounds6D,
        size: tuple[float, float, float],
        volume_bounds: Bounds6D,
    ) -> Bounds6D:
        """
        Puts a box of the given size as near as possible to ``virtual_bounds`` while staying inside
        the volume. Every axis is handled on its own, so if the box is stopped by the edge on X it
        still follows the cursor on Y and Z (it "slides" along the edge).

        The size never changes: the box stops at the edge, it is not cut.

        Parameters:
            virtual_bounds: where the box would be with no limits (only the min of each axis is used).
            size: (size_x, size_y, size_z) of the box, in micrometers.
            volume_bounds: the limits of the volume.

        Returns:
            Bounds6D: the bounds of the box, inside the volume.
        """
        out: list[float] = []
        for axis in range(3):
            lo, hi = 2 * axis, 2 * axis + 1
            # the min can't go above (volume max - size), or the max of the box would exit the volume
            highest_min = volume_bounds[hi] - size[axis]
            """
            we clamp the lower bound:
            with min(virtual_bounds[lo], highest_min) we ensure that the min cannot be greater
            than volume_max (it is like the border we cannot cross it) - size 
            because that would make the max go outside the volume bounds

            then we take the max between volume_min (same as above we want to make 
            sure that roi start before the border) and the previous result, 
            so that the min cannot be less than volume_min for the same reason as above

            i don't know if u will understand what i'm trying to say, it'd be easier to 
            explain with a drawing, if whoever is reviewing wants one i can send it on whatsapp
            """
            new_min = max(volume_bounds[lo], min(virtual_bounds[lo], highest_min))
            # the upper bound is just the lower bound plus the size, we don't need to clamp it
            out.extend((new_min, new_min + size[axis]))
        return (out[0], out[1], out[2], out[3], out[4], out[5])

    def _on_render_end(self, _obj: object, _event: str) -> None:
        self._last_drag_render_time = time.perf_counter()
        self._render_fps_ticker.tick()

    @property
    def render_fps(self) -> float:
        """Current 3D VTK render rate in frames per second."""
        return self._render_fps_ticker.fps()

    @override
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.plotter and isinstance(event, QMouseEvent):
            etype = event.type()
            if etype == QEvent.Type.MouseMove and event.buttons() != Qt.MouseButton.NoButton:
                now = time.perf_counter()
                if now - self._last_drag_render_time < DRAG_RENDER_TIME_DEBOUNCE_SECONDS:
                    # the event happened too close to the last one, save it for later
                    self._deferred_move_event = (
                        event.button(),
                        event.buttons(),
                        event.modifiers(),
                        event.position(),
                    )
                    if not self._drag_coalesce_timer.isActive():
                        self._drag_coalesce_timer.start()
                    return True
                self._deferred_move_event = None
                self._drag_coalesce_timer.stop()
            elif etype == QEvent.Type.MouseButtonRelease:
                self._drag_coalesce_timer.stop()
                if self._deferred_move_event is not None:
                    self._flush_deferred_mouse_move()
        return super().eventFilter(watched, event)

    def _flush_deferred_mouse_move(self) -> None:
        """When the mouse is released replay the last deferred drag event synthetically"""

        if self._deferred_move_event is None:
            return
        btn, btns, mods, pos = self._deferred_move_event
        self._deferred_move_event = None
        synthetic = QMouseEvent(QEvent.Type.MouseMove, pos, btn, btns, mods)
        self.plotter.mouseMoveEvent(synthetic)
