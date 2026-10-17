"""Sunflower Halftone — Plottter's example plugin.

Turns an image into dots laid out like the seeds of a sunflower: each dot sits
one golden angle (≈137.5°) round from the last, so they pack evenly with no
grid pattern.  Dark parts of the image get big dots, light parts small or none.

This file is meant to be read and copied.  It is a complete Image to Lines
generator that shows the parts most plugins need:

1. Registering a generator: ``@register_generator`` plus ``name``/``category``.
2. Parameters, including one shown only for one choice (``visible_when``).
3. Presets.
4. Reading the source image and placing it where the panel's Image Fit,
   size and offset controls say (``compute_image_rect``).
5. Working in millimetres inside ``canvas.drawing_area()``.
6. Reporting progress and stopping when the user cancels.

The guide that walks through it is docs/plugins.md.  To make your own, copy
this file to ``~/.config/plottter/plugins/``, change ``name`` and the class
name, and restart Plottter.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from plottter.generators import register_generator
from plottter.generators._helpers import compute_image_rect
from plottter.generators.base import (
    ChoiceParam,
    FloatParam,
    Generator,
    IntParam,
    Parameter,
    Preset,
)
from plottter.models import Canvas, Polyline

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))  # radians, ≈137.5°


@register_generator
class SunflowerHalftoneGenerator(Generator):
    # Shown in the generator dropdown; must be unique across all generators.
    name = "Sunflower Halftone"
    # "image" puts it in Image to Lines mode ("math" → Math Art, "3d", "map").
    category = "image"
    # Ask the panel for the preprocessed image in params["_source_image"]:
    # a grayscale H×W uint8 array with brightness, contrast etc. already
    # applied.  (Set uses_color_source = True as well to get H×W×3 RGB.)
    uses_source_image = True

    def get_parameters(self) -> list[Parameter]:
        # Each parameter becomes a control in the settings panel; its value
        # arrives in generate() as params[<name>].
        return [
            FloatParam(
                "spacing_mm", "Dot spacing (mm)", min=1.0, max=15.0, step=0.1, default=3.0,
                description="Average distance between neighbouring dots.",
            ),
            IntParam(
                "max_dot_pct", "Largest dot (% of spacing)", min=10, max=100, step=5,
                default=90,
                description="Size of the dot for pure black.",
            ),
            FloatParam(
                "min_darkness", "Skip lighter than", min=0.0, max=0.9, step=0.01,
                default=0.08,
                description="Leave out dots where the image is lighter than this (0 = white … 1 = black).",
            ),
            ChoiceParam(
                "mark", "Dot style", choices=["Circle", "Filled", "Cross"], default="Circle",
                choice_descriptions={
                    "Circle": "One outline per dot.",
                    "Filled": "A tight spiral that fills the dot with ink.",
                    "Cross": "Two strokes per dot.",
                },
            ),
            FloatParam(
                "fill_pitch_mm", "Fill line spacing (mm)", min=0.1, max=2.0, step=0.05,
                default=0.4,
                description="Gap between the turns of a filled dot; about your pen's line width.",
                # Only shown while "Dot style" is "Filled".
                visible_when={"mark": ["Filled"]},
            ),
        ]

    def get_presets(self) -> list[Preset]:
        # Presets only need the parameters they change; the rest keep their values.
        return [
            Preset("Classic Circles", {"spacing_mm": 3.0, "max_dot_pct": 90, "mark": "Circle"}),
            Preset(
                "Bold Filled",
                {"spacing_mm": 4.0, "max_dot_pct": 95, "mark": "Filled", "fill_pitch_mm": 0.5},
                description="Solid ink dots: slow to plot, strong tone.",
            ),
            Preset("Fine Crosses", {"spacing_mm": 1.8, "max_dot_pct": 80, "mark": "Cross"}),
        ]

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        gray = params.get("_source_image")
        if gray is None:
            return []  # No image loaded yet: nothing to draw.
        gray = np.asarray(gray)
        if gray.ndim == 3:
            from plottter.io.image_import import to_grayscale

            gray = to_grayscale(gray)
        img_h, img_w = gray.shape[:2]

        # Where the image goes on the paper, in mm.  Always use this rather
        # than the drawing area itself, or the Image Fit / size / offset
        # controls will do nothing for your generator.
        x1, y1, x2, y2 = compute_image_rect(
            str(params.get("image_fit_mode", "fill")), img_w, img_h,
            *canvas.drawing_area(),
            custom_w_mm=params.get("image_width_mm"),
            custom_h_mm=params.get("image_height_mm"),
            offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
            offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
        )
        if x2 <= x1 or y2 <= y1:
            return []

        spacing = float(params.get("spacing_mm", 3.0))
        max_radius = spacing * int(params.get("max_dot_pct", 90)) / 200.0
        min_darkness = float(params.get("min_darkness", 0.08))
        mark = str(params.get("mark", "Circle"))
        pitch = float(params.get("fill_pitch_mm", 0.4))

        # Seed n sits at radius spacing·√(n·k) and angle n·golden angle.  With
        # k = √3/(2π) each seed has the area of a hexagonal cell of that
        # spacing, so neighbours end up about `spacing` apart.
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        reach = math.hypot(x2 - x1, y2 - y1) / 2.0
        k = math.sqrt(3.0) / (2.0 * math.pi)
        count = int((reach / spacing) ** 2 / k) + 1
        n = np.arange(count)
        r = spacing * np.sqrt(n * k)
        theta = n * GOLDEN_ANGLE
        xs, ys = cx + r * np.cos(theta), cy + r * np.sin(theta)
        inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
        xs, ys, r, theta = xs[inside], ys[inside], r[inside], theta[inside]

        # Darkness under each seed: 0 = white paper, 1 = black.
        px = np.clip(((xs - x1) / (x2 - x1) * img_w).astype(int), 0, img_w - 1)
        py = np.clip(((ys - y1) / (y2 - y1) * img_h).astype(int), 0, img_h - 1)
        darkness = 1.0 - gray[py, px].astype(np.float32) / 255.0

        # Halftone tone comes from inked *area*, so the radius follows √darkness.
        radii = max_radius * np.sqrt(darkness)
        keep = darkness >= min_darkness
        xs, ys, r, theta, radii = xs[keep], ys[keep], r[keep], theta[keep], radii[keep]

        # Consecutive seeds are 137.5° apart, so drawing them in seed order
        # would send the pen back and forth across the page.  Sweep ring by
        # ring instead, alternating direction.  (Tools → Optimize Current Layer can
        # still improve the order; this just gives it a good start.)
        ring = np.floor(r / spacing).astype(int)
        angle = np.mod(theta, 2.0 * math.pi)
        order = np.lexsort((np.where(ring % 2 == 0, angle, -angle), ring))

        paths: list[Polyline] = []
        total = len(order)
        for i, j in enumerate(order):
            if i % 500 == 0:
                # Cancel stops the worker; returning early is enough.
                if cancelled_callback and cancelled_callback():
                    return []
                if progress_callback and total:
                    progress_callback(int(100 * i / total))
            paths.extend(_mark(mark, float(xs[j]), float(ys[j]), float(radii[j]), pitch))

        if progress_callback:
            progress_callback(100)
        return paths


def _mark(style: str, x: float, y: float, radius: float, pitch: float) -> list[Polyline]:
    """The polylines (in mm) for one dot of *radius* centred on (x, y)."""
    if radius < 0.05:
        return [[(x, y), (x, y)]]  # Too small to draw a shape: a single pen tap.
    if style == "Cross":
        return [[(x - radius, y), (x + radius, y)], [(x, y - radius), (x, y + radius)]]
    if style == "Filled":
        # An Archimedean spiral from the centre out to the rim, then once
        # round the rim so the edge is clean.
        turns = max(radius / max(pitch, 0.05), 1.0)
        steps = max(int(turns * 24), 12)
        t = np.linspace(0.0, 1.0, steps)
        a = t * turns * 2.0 * math.pi
        spiral = [(x + radius * s * math.cos(b), y + radius * s * math.sin(b)) for s, b in zip(t, a)]
        rim = _circle(x, y, radius, start=float(a[-1]))
        return [spiral + rim[1:]]
    return [_circle(x, y, radius)]


def _circle(x: float, y: float, radius: float, start: float = 0.0) -> Polyline:
    """A closed circle with segments about 0.3 mm long."""
    steps = max(int(2.0 * math.pi * radius / 0.3), 8)
    return [
        (x + radius * math.cos(start + 2.0 * math.pi * i / steps),
         y + radius * math.sin(start + 2.0 * math.pi * i / steps))
        for i in range(steps + 1)
    ]
