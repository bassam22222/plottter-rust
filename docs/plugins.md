# Writing Plugins

A plugin is a single Python file that adds one of three things to Plottter:

| Kind | Shows up in | Base class |
|------|-------------|------------|
| **Generator** | The generator dropdown of its mode (Math Art, Image to Lines, …) | `Generator` |
| **Processing plugin** | **Tools › Processing Plugins**, run on the active layer (undoable) | `ProcessingPlugin` |
| **Export format** | The Export dialog's format list | `ExportPlugin` |

The full worked example is [`plugins/sunflower_halftone.py`](../plugins/sunflower_halftone.py):
an Image to Lines generator, commented so it can be read top to bottom and
copied as a starting point. This guide explains the pieces.

---

## Where plugins live and when they load

Plottter loads every `*.py` file (except names starting with `_`) from:

1. `~/.config/plottter/plugins/` — your own plugins. **Tools › Manage Plugins…** creates this folder.
2. `plugins/` in the folder Plottter was started from. The repository's
   `plugins/` holds the bundled ones (TurtleToy, Vectorize / Trace Bitmap and
   the Sunflower Halftone example), so they load when you run Plottter from
   the repository.

Plugins load at startup. **Tools › Manage Plugins…** loads files added since
then and lists everything registered. It does **not** reload a file that is
already loaded, so **restart Plottter after editing a plugin**. A new
generator appears in the dropdown the next time you switch to its mode.

If a plugin fails to import, Plottter skips it and logs the error. Start
Plottter from a terminal (`plottter`) to see the message.

---

## The smallest generator

```python
import math

from plottter.generators import register_generator
from plottter.generators.base import FloatParam, Generator, IntParam


@register_generator
class ConcentricCirclesGenerator(Generator):
    name = "Concentric Circles"
    category = "math"

    def get_parameters(self):
        return [
            IntParam("count", "Circle count", min=1, max=100, default=10),
            FloatParam("spacing_mm", "Spacing (mm)", min=0.5, max=50.0, step=0.5, default=5.0),
        ]

    def get_presets(self):
        return []

    def generate(self, params, canvas, progress_callback=None, cancelled_callback=None):
        cx, cy = canvas.width_mm / 2, canvas.height_mm / 2
        paths = []
        for i in range(1, params.get("count", 10) + 1):
            r = i * params.get("spacing_mm", 5.0)
            n = max(64, int(2 * math.pi * r / 0.5))
            paths.append([(cx + r * math.cos(2 * math.pi * k / n),
                           cy + r * math.sin(2 * math.pi * k / n)) for k in range(n + 1)])
        return paths
```

Save it as `~/.config/plottter/plugins/concentric_circles.py`, restart, and it
is in the Math Art dropdown.

---

## Generator reference

### Class attributes

| Attribute | Meaning |
|-----------|---------|
| `name` | Dropdown label. Must be unique across all generators. |
| `category` | `"math"` (Math Art), `"image"` (Image to Lines), `"3d"` or `"map"`. |
| `uses_source_image` | `True` to receive the loaded image in `params["_source_image"]`. |
| `uses_color_source` | With `uses_source_image`, receive RGB (H×W×3) instead of grayscale (H×W). |
| `emits_multiple_layers` | `True` to return several pen layers from `generate_layers()` (see below). |

### Parameters

`get_parameters()` returns the controls the settings panel shows; each value
reaches `generate()` as `params[<name>]`. Read them with `params.get(name, default)`.
Common types, all from `plottter.generators.base`:

| Type | Control | Extra fields |
|------|---------|--------------|
| `FloatParam`, `IntParam` | Number box | `min`, `max`, `step`, `default` |
| `ChoiceParam` | Dropdown | `choices`, `default`, `choice_descriptions` (tooltips) |
| `BoolParam` | Checkbox | `default` |
| `StringParam` | Text box | `default`, `multiline` |
| `FileParam` | File path with Browse button | `default`, `filter` (Qt file filter) |
| `FontParam` | Font picker | `default` (font file path) |

Every parameter also takes `description` (tooltip), `visible_when`
(e.g. `{"mark": ["Filled"]}` shows it only while `mark` is `Filled`) and
`randomizable` (whether **Randomize** may change it; default `True`).

`get_presets()` returns `Preset(name, params, description)` entries. A preset
only needs the parameters it changes.

### `generate()`

```python
def generate(self, params, canvas, progress_callback=None, cancelled_callback=None):
    ...
    return paths  # list of polylines; a polyline is a list of (x_mm, y_mm)
```

- **Millimetres.** All coordinates are mm on the paper, origin top-left, y down.
  `canvas.width_mm` / `canvas.height_mm` are the paper size and
  `canvas.drawing_area()` returns `(x1, y1, x2, y2)` inside the margins.
- **Dots.** A polyline of two identical points is a single pen tap.
- **Progress and cancel.** Call `progress_callback(percent)` now and then, and
  return early when `cancelled_callback()` returns `True`. Both may be `None`.
- **Randomness.** Take a `seed` parameter and use
  `random.Random(seed)` / `numpy.random.default_rng(seed)`, so regenerating
  with the same settings gives the same drawing.
- **Travel order** is optional: **Tools › Optimize Current Layer** reorders paths. Emitting
  them in a sensible order still makes the unoptimised plot quicker.

### Images

Set `category = "image"` and `uses_source_image = True`. In Image to Lines
mode the panel passes:

- `params["_source_image"]`: the image after the Preprocessing controls
  (brightness, contrast, blur, …), as a grayscale uint8 array. It is missing
  until an image is loaded, so return `[]` then.
- `image_fit_mode`, `image_width_mm`, `image_height_mm`,
  `image_offset_x_mm`, `image_offset_y_mm`: the Image Fit, size and offset
  controls.

Map the image with `compute_image_rect`. Don't stretch it over
`canvas.drawing_area()`, or the fit, size and offset controls will have no
effect on your generator:

```python
from plottter.generators._helpers import compute_image_rect

x1, y1, x2, y2 = compute_image_rect(
    str(params.get("image_fit_mode", "fill")), img_w, img_h, *canvas.drawing_area(),
    custom_w_mm=params.get("image_width_mm"),
    custom_h_mm=params.get("image_height_mm"),
    offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
    offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
)
# Pixel (px, py) of the image lands at
#   x = x1 + px / img_w * (x2 - x1),  y = y1 + py / img_h * (y2 - y1)
```

`plugins/sunflower_halftone.py` shows the whole pattern, including sampling
the image's darkness at each point.

A Math Art generator can take an image too (set `uses_source_image = True`
and keep `category = "math"`); it receives the image loaded in Image to
Lines mode, and should still work when there is none.

### Several pen layers

Set `emits_multiple_layers = True` and implement `generate_layers()`, which
takes the same arguments as `generate()` and returns `LayerSpec(name, color, paths)`
objects (`from plottter.generators.base import LayerSpec`). Each becomes its
own layer; regenerating replaces the layers of the previous run. `generate()`
must still exist (it is abstract): returning every layer's paths as one list
is enough. Pixel Art, Pointillist and CRT TV are built this way.

---

## Processing plugins

A processing plugin transforms the active layer's paths. It appears under
**Tools › Processing Plugins**; running it shows a dialog with its parameters
(`FloatParam`, `IntParam`, `BoolParam`, `ChoiceParam` and `StringParam` are
supported) and the change can be undone.

```python
import math
import random

from plottter.generators.base import FloatParam, IntParam
from plottter.processing.plugin import ProcessingPlugin, register_processing_plugin


@register_processing_plugin
class HandDrawnWobble(ProcessingPlugin):
    name = "Hand-Drawn Wobble"
    description = "Bend every line into a gentle wave, as if drawn by hand."

    def get_parameters(self):
        return [
            FloatParam("amount_mm", "Wobble (mm)", min=0.0, max=3.0, step=0.1, default=0.4),
            FloatParam("wavelength_mm", "Wavelength (mm)", min=1.0, max=50.0, step=1.0, default=8.0),
            IntParam("seed", "Seed", min=0, max=9999, default=0),
        ]

    def process(self, paths, params):
        rng = random.Random(params.get("seed", 0))
        amount = params.get("amount_mm", 0.4)
        wavelength = params.get("wavelength_mm", 8.0)
        result = []
        for path in paths:
            phase = rng.uniform(0.0, 2.0 * math.pi)
            new_path = [path[0]]
            travelled = 0.0
            for (x0, y0), (x1, y1) in zip(path, path[1:]):
                seg = math.hypot(x1 - x0, y1 - y0)
                if seg == 0.0:
                    continue
                nx, ny = -(y1 - y0) / seg, (x1 - x0) / seg  # unit normal
                steps = max(1, int(seg))  # a point about every millimetre
                for i in range(1, steps + 1):
                    t = i / steps
                    shift = amount * math.sin(2.0 * math.pi * (travelled + seg * t) / wavelength + phase)
                    new_path.append((x0 + (x1 - x0) * t + nx * shift,
                                     y0 + (y1 - y0) * t + ny * shift))
                travelled += seg
            result.append(new_path)
        return result
```

Return new lists rather than changing `paths` in place.

---

## Export formats

An export plugin writes the project to a file. It is listed in the Export
dialog's format dropdown.

```python
from plottter.export.plugin import ExportPlugin, register_export_plugin


@register_export_plugin
class CsvPointsExport(ExportPlugin):
    name = "CSV Points"
    file_extension = ".csv"
    description = "Every point as a row: layer, colour, path number, x and y in mm."

    def export(self, paths_by_layer, canvas, file_path):
        with open(file_path, "w") as f:
            f.write("layer,color,path,x_mm,y_mm\n")
            for layer_name, color, paths in paths_by_layer:
                for i, path in enumerate(paths):
                    for x, y in path:
                        f.write(f"{layer_name},{color},{i},{x:.3f},{y:.3f}\n")
```

`paths_by_layer` is a list of `(layer name, "#rrggbb" colour, polylines)`;
`canvas` has the paper size and margins.

---

## Testing a plugin

Plugins can be tested without the GUI. Load them with `load_plugins`, then
call the generator with a `Canvas`:

```python
import numpy as np

from plottter.generators import GENERATORS, load_plugins
from plottter.models import Canvas

load_plugins(extra_dirs=["plugins"])
gen = GENERATORS["Sunflower Halftone"]()
paths = gen.generate({"_source_image": np.zeros((50, 50), np.uint8)}, Canvas.from_preset("A4"))
assert paths
```

`tests/test_sunflower_halftone_plugin.py` tests the example this way, and also
runs the code samples in this guide.
