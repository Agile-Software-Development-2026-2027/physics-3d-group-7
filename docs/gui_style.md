# GUI style guide

How the GUI of apkit4d is organized, how the interface gets its look, and what to do so that a new
component fits in. This is the outcome of the GUI unification (SCRUM-104): every component follows
the look of the **playback bar**, which is the reference.

In short: each kind of code has its folder in `apkit4d/gui`; sizes come from `theme/tokens.py`,
colors from the palette of the active theme, and the look of every standard control and component is
written in one place, `theme/stylesheet.py`.

## Folder structure

The GUI is in `src/apkit4d/gui` and follows MVC: models hold the state, views show it, controllers
connect the two to the rest of apkit4d. Nothing outside `gui` imports from it, except the `gui`
command of the CLI.

```
gui/
├── app.py          entry point: creates the application and the main window
├── constants/      fixed values: sizes, object names, texts, shortcuts
│   ├── names/      object names, one module per area of the window
│   └── texts/      texts shown to the user, one module per area of the window
├── models/         state of the GUI, without Qt widgets
├── controllers/    connect the views to the models and to the rest of apkit4d
├── theme/          colors, tokens and stylesheet
└── views/          what the user sees
    ├── main_window.py
    ├── panels/     the three columns of the window
    ├── stages/     the inspector of each stage of the pipeline (right column)
    ├── display/    sections that change how the 3D view shows the data (left column)
    ├── histograms/ the histograms of the left column
    ├── playback/   the bar under the 3D view
    └── widgets/    reusable widgets
        └── dialogs/
```

What goes in each folder:

| Folder | What goes there | What does not |
|---|---|---|
| `app.py` | Creating the `QApplication`, the main window and the main controller, and starting the event loop. | Anything else: the logic of the window belongs to the controllers. |
| `constants/` | Values that never change at run time: `application` (name, Qt style), `appearance` (sizes of one component), `playback`, `shortcuts`, `view_style`. Import the module, not the value: `from apkit4d.gui.constants import texts`. | Sizes shared by many components (they are tokens, in `theme/`) and colors (in `theme/`). |
| `constants/names/` | The object name of every component that a test finds with `findChild` or that the stylesheet selects. One module per area of the window, all re-exported: `names.ROI_INSPECTOR_X_MIN`. | Texts shown to the user. |
| `constants/texts/` | Every text shown to the user (labels, tooltips, messages, menu entries). Templates use `{...}` and `str.format`. Used as `texts.BUTTON_PLAY`. | Texts written inline in a view. |
| `models/` | State of the GUI and its rules, as plain Python (enums, dataclasses, pydantic models): the pipeline with the status of its stages, the frame loading settings, the output types. They may use the models of `apkit4d.core`. | Widgets, and imports from `views/` or `controllers/`. |
| `controllers/` | One controller per feature (`roi_controller`, `playback_controller`, `theme_controller`, ...), plus `main_controller`, which creates and owns the others. A controller listens to the signals of the views, calls the core of apkit4d (detection, tracking, IO), updates the models and tells the views what to show. Long work runs off the GUI thread with `task_runner`. | Building widgets or layouts. |
| `theme/` | Everything about the look: themes, tokens, derived colors, stylesheet, palette (see [Where the look lives](#where-the-look-lives)). | Sizes of one component only (`constants/appearance.py`). |
| `views/` | Widgets and layouts. A view shows what it is given and emits signals when the user acts; it knows nothing about controllers. | Calls to the core of apkit4d, files, threads, and imports from `controllers/`. |
| `views/panels/` | The three columns of the window: `side_panel` (base of the two side columns), `left_panel`, `center_panel` (3D view and playback bar), `right_panel` (the pipeline). | The content of a single stage or section: it goes in its own module. |
| `views/stages/` | The inspector of each stage of the pipeline, in the right column: ROI, preprocessing, blob detection, linking, batch. | Sections of the left column. |
| `views/display/` | Sections of the left column that change how the 3D view shows the data, such as the visualization sub-ROI. | The histograms, which have their folder. |
| `views/histograms/` | The histograms of the left column and the section that holds them. They are pyqtgraph plots, themed with `apply_theme`. | |
| `views/playback/` | The playback bar and its parts. It paints its own controls and is the reference of the look. | |
| `views/widgets/` | Reusable widgets that know nothing about the application: `accordion`, `scroll_area`, `grip_splitter`, `frame_slider`, `icon_button`, `number_stepper`, ... A new generic widget goes here. | Widgets that know a stage, a file or a controller. |
| `views/widgets/dialogs/` | Dialog windows (video export, performance settings). | |

Where to put a new piece of code:

- a new **stage** of the pipeline: an inspector in `views/stages/`, a controller in `controllers/`,
  its names and texts in a new module of `constants/names/` and `constants/texts/`;
- a new **section** of the left column: in `views/display/` (or `views/histograms/` for a plot), as an
  `AccordionSection`;
- a new **generic widget**: in `views/widgets/`, with no imports from the rest of `gui` except
  `constants` and `theme`;
- a new **text** or **object name**: always in `constants/texts/` and `constants/names/`.

The tests are in `tests/apkit4d/gui/`, one flat folder with a test module per view, model or controller
(`test_roi_inspector.py`, `test_roi_controller.py`, ...); `helper.py` holds what several tests share.

## Where the look lives

Everything is in the package `apkit4d.gui.theme`:

| Module | What it holds |
|---|---|
| `themes.py` | The `Theme` enum (light, dark), the base colors of each theme (`ThemeColors`) and the colors of the status of the pipeline steps (`StatusColors`). |
| `tokens.py` | The design tokens: sizes, fonts and color mixes shared by every component. |
| `colors.py` | Shades derived from the palette with the mixes of the tokens: `mix`, `plain_button_colors`, `primary_button_colors`, `focus_pen`. |
| `stylesheet.py` | The stylesheet of the whole application, built from the palette, the tokens and the shades of `colors.py`. Also `set_style_property`. |
| `apply.py` | `build_palette` and `apply_theme`, which sets the Qt style (Fusion), the palette and the stylesheet on the application. |

The active theme is kept by `ThemeController` (`controllers/theme_controller.py`). It applies the
theme at startup and every time the user switches it, and then emits `theme_changed` for the parts
that the palette and the stylesheet do not reach.

## Tokens

The tokens are the measures of the playback bar. Use them instead of writing numbers:

- **corners**: `BUTTON_RADIUS` (9 px) for every control, `SMALL_RADIUS` (7 px) for small surfaces such
  as the slider bubble or the progress bar;
- **controls**: `CONTROL_HEIGHT` (32 px), `CONTROL_PADDING`, `ICON_SIZE`, `SMALL_ICON_SIZE`, `ICON_GAP`;
- **spacing**: `SPACING` between the items of a row, `ROW_SPACING` between rows, `GROUP_SPACING`
  around a divider;
- **focus**: `FOCUS_RING_WIDTH`, the ring around the control reached with the keyboard;
- **fonts**: `FONT_POINTS`, `LARGE_FONT_POINTS`, `SMALL_FONT_POINTS`;
- **mixes**: `BORDER_MIX`, `HOVER_MIX`, `GROOVE_MIX`, `MUTED_MIX`, ... (see below).

A size that belongs to one component only (the width of the speed field, the size of the play
button, ...) stays in `constants/appearance.py`, not in the tokens.

## Colors

The themes define only a few base colors (window, text, button, accent, ...), which `build_palette`
puts in the Qt palette. Every other shade is **derived**, never written by hand:

- a **mix** goes from the window color (0) to the text color (1). For example the border of a control
  is `mix(window, text, BORDER_MIX)`, and the background under the mouse is
  `mix(button, text, HOVER_MIX)`. The same mix gives the right shade in the light and in the dark theme;
- `plain_button_colors` and `primary_button_colors` give background, border and text of a button in
  each state (disabled, hovered, pressed), and `focus_pen` the ring of the focus. The stylesheet and
  the widgets painted by hand use the same functions, so they always match;
- the colors of the status of a step (idle, pending, running, completed) are in `STATUS_THEME_COLORS`.

Rules:

- do not write hex or `rgba(...)` values in a view: take the color from the palette
  (`widget.palette()`) or from `THEME_COLORS[theme]`;
- do not check whether the theme is dark (`is_dark`) to choose a color: use a mix, which works in both;
- if a shade is missing, add a mix to `tokens.py` and, if it is used by more than one component, a
  function to `colors.py`.
