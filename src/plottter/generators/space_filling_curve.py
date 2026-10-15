"""SpaceFillingCurveGenerator — a single Hilbert curve that renders image tone.

Two modes, both producing one continuous path:

* **Adaptive Detail** — the Hilbert curve's quadtree recursion stops at a
  depth chosen per cell from the local darkness, so dark areas become dense
  squiggles and light areas sparse sweeps.  Because every cell of the Hilbert
  construction enters and exits at corners consistent with its parent, a
  mixed-depth traversal is still gap-free (Velho & Gomes 1991; the "Hilbert
  curve portrait" technique).
* **Wobble** — a fixed-depth curve with a sinusoidal offset whose amplitude
  follows darkness.

See ``specs/space-filling-curve-halftone.md``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from plottter.generators import register_generator
from plottter.generators._helpers import compute_image_rect
from plottter.generators.base import (
    BoolParam,
    ChoiceParam,
    FloatParam,
    Generator,
    IntParam,
    Parameter,
    Preset,
)
from plottter.models import Canvas, Polyline


# ----------------------------------------------------------------------
# Hilbert construction
# ----------------------------------------------------------------------


def _hilbert_points(depth: int) -> list[tuple[float, float]]:
    """Cell centres of the order-*depth* Hilbert curve in the unit square (y down)."""
    pts: list[tuple[float, float]] = []

    def rec(x0: float, y0: float, xi: float, xj: float, yi: float, yj: float, n: int) -> None:
        if n <= 0:
            pts.append((x0 + (xi + yi) / 2.0, y0 + (xj + yj) / 2.0))
            return
        rec(x0, y0, yi / 2, yj / 2, xi / 2, xj / 2, n - 1)
        rec(x0 + xi / 2, y0 + xj / 2, xi / 2, xj / 2, yi / 2, yj / 2, n - 1)
        rec(x0 + xi / 2 + yi / 2, y0 + xj / 2 + yj / 2, xi / 2, xj / 2, yi / 2, yj / 2, n - 1)
        rec(x0 + xi / 2 + yi, y0 + xj / 2 + yj, -yi / 2, -yj / 2, -xi / 2, -xj / 2, n - 1)

    rec(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, max(0, depth))
    return pts


def _max_pyramid(darkness: np.ndarray, max_depth: int) -> list[np.ndarray]:
    """``levels[L]`` is the (2^L × 2^L) array of per-cell maximum darkness."""
    n = 2 ** max_depth
    assert darkness.shape == (n, n)
    levels = []
    for level in range(max_depth + 1):
        cells = 2 ** level
        side = n // cells
        levels.append(darkness.reshape(cells, side, cells, side).max(axis=(1, 3)))
    return levels


def _hilbert_adaptive(darkness: np.ndarray, min_depth: int, max_depth: int) -> list[tuple[float, float]]:
    """Hilbert traversal whose recursion depth per cell follows *darkness*.

    *darkness* is a (2^max_depth)² array in [0, 1] over the unit square.  A
    cell at level L is subdivided while L is below its required depth
    ``min_depth + round(max_darkness · (max_depth − min_depth))``; otherwise
    its centre is emitted.  Using the cell's *maximum* darkness means a small
    dark feature is never averaged away by its light surroundings.
    """
    max_depth = max(0, int(max_depth))
    min_depth = max(0, min(int(min_depth), max_depth))
    levels = _max_pyramid(darkness, max_depth)
    n = 2 ** max_depth
    span = max_depth - min_depth
    pts: list[tuple[float, float]] = []

    def rec(x0: float, y0: float, xi: float, xj: float, yi: float, yj: float, level: int) -> None:
        if level < max_depth:
            # Cell rect in grid units -> lookup in the pyramid at this level.
            side = n >> level
            gx = int(round(min(x0, x0 + xi + yi) * n)) // side
            gy = int(round(min(y0, y0 + xj + yj) * n)) // side
            cells = 2 ** level
            dmax = float(levels[level][min(gy, cells - 1), min(gx, cells - 1)])
            required = min_depth + int(round(dmax * span))
            if level < required:
                rec(x0, y0, yi / 2, yj / 2, xi / 2, xj / 2, level + 1)
                rec(x0 + xi / 2, y0 + xj / 2, xi / 2, xj / 2, yi / 2, yj / 2, level + 1)
                rec(x0 + xi / 2 + yi / 2, y0 + xj / 2 + yj / 2, xi / 2, xj / 2, yi / 2, yj / 2, level + 1)
                rec(x0 + xi / 2 + yi, y0 + xj / 2 + yj, -yi / 2, -yj / 2, -xi / 2, -xj / 2, level + 1)
                return
        pts.append((x0 + (xi + yi) / 2.0, y0 + (xj + yj) / 2.0))

    rec(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0)
    return pts


def _wobble(
    path: list[tuple[float, float]],
    darkness_at: Any,
    amplitude: float,
    period: float,
) -> list[tuple[float, float]]:
    """Resample *path* (mm) every period/8 and offset along the normal by
    ``amplitude · darkness · sin(phase)``."""
    if len(path) < 2 or period <= 0.0:
        return path
    arr = np.asarray(path, dtype=np.float64)
    seg = np.diff(arr, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 0.0:
        return path
    step = period / 8.0
    s = np.arange(0.0, total, step)
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    t = (s - cum[idx]) / np.maximum(seg_len[idx], 1e-12)
    pos = arr[idx] + seg[idx] * t[:, None]
    tangent = seg[idx] / np.maximum(seg_len[idx], 1e-12)[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    dark = darkness_at(pos)
    phase = 2.0 * math.pi * s / period
    out = pos + normal * (amplitude * dark * np.sin(phase))[:, None]
    pts = [(float(x), float(y)) for x, y in out]
    pts.append((float(arr[-1, 0]), float(arr[-1, 1])))
    return pts


# ----------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------


@register_generator
class SpaceFillingCurveGenerator(Generator):
    """One continuous Hilbert curve whose density or wobble follows image tone."""

    name = "Space-Filling Curve"
    category = "image"

    def get_parameters(self) -> list[Parameter]:
        return [
            ChoiceParam(
                name="mode", label="Mode",
                choices=["Adaptive Detail", "Wobble"], default="Adaptive Detail",
                description="Adaptive Detail subdivides the curve more finely where the image is dark; Wobble keeps one depth and wiggles the line by darkness.",
            ),
            IntParam(
                name="min_depth", label="Min Depth", min=1, max=6, step=1, default=3,
                visible_when={"mode": ["Adaptive Detail"]},
                description="Curve order in the lightest areas (2^depth cells per side).",
            ),
            IntParam(
                name="max_depth", label="Max Depth", min=3, max=9, step=1, default=7,
                description="Curve order in the darkest areas (Adaptive) or everywhere (Wobble). 7 = 128 cells per side; each extra level quadruples the points.",
            ),
            ChoiceParam(
                name="fit", label="Fit",
                choices=["Stretch", "Square"], default="Stretch",
                description="Stretch the square curve over the whole image rect (cells become rectangles) or use the largest centred square.",
            ),
            FloatParam(
                name="tone_gamma", label="Tone Gamma", min=0.3, max=3.0, step=0.05, default=1.0,
                description="Darkness curve: above 1 keeps midtones lighter so only true darks get dense.",
            ),
            FloatParam(
                name="white_threshold", label="White Threshold", min=0.0, max=0.5, step=0.01, default=0.06,
                description="Darkness below this counts as paper white (coarsest curve, no wobble).",
            ),
            FloatParam(
                name="wobble_amplitude_mm", label="Wobble Amplitude (mm)", min=0.1, max=4.0, step=0.1, default=0.8,
                visible_when={"mode": ["Wobble"]},
                description="Peak sideways offset in the darkest areas.",
            ),
            FloatParam(
                name="wobble_period_mm", label="Wobble Period (mm)", min=0.5, max=10.0, step=0.1, default=2.0,
                visible_when={"mode": ["Wobble"]},
                description="Length of one full wiggle along the curve.",
            ),
            IntParam(
                name="smooth_iterations", label="Smoothing", min=0, max=3, step=1, default=1,
                description="Chaikin corner-cutting passes; rounds the curve's right angles.",
            ),
            # Shared image parameters
            BoolParam(name="invert", label="Invert", default=False, description="Treat light as dark."),
            FloatParam(name="brightness", label="Brightness", min=-100.0, max=100.0, step=1.0, default=0.0),
            FloatParam(name="contrast", label="Contrast", min=-100.0, max=100.0, step=1.0, default=0.0),
            FloatParam(name="blur_radius", label="Blur Radius", min=0.0, max=10.0, step=0.5, default=0.0),
            FloatParam(name="x_offset_mm", label="X Offset (mm)", min=-200.0, max=200.0, step=1.0, default=0.0, randomizable=False),
            FloatParam(name="y_offset_mm", label="Y Offset (mm)", min=-200.0, max=200.0, step=1.0, default=0.0, randomizable=False),
        ]

    def get_presets(self) -> list[Preset]:
        base = {p.name: p.default for p in self.get_parameters()}

        def preset(name: str, description: str, **over: Any) -> Preset:
            params = dict(base)
            params.update(over)
            return Preset(name=name, params=params, description=description)

        return [
            preset("Portrait", "Adaptive detail, depths 3–7: a readable portrait in one line."),
            preset("Fine Detail", "Depths 4–8 with a lifted tone curve — dense, high-resolution.", min_depth=4, max_depth=8, tone_gamma=1.2),
            preset("Bold Blocks", "Depths 2–6, no smoothing: chunky right-angled blocks.", min_depth=2, max_depth=6, smooth_iterations=0),
            preset("Squiggle", "Wobble mode: a depth-6 curve that wiggles where it is dark.", mode="Wobble", max_depth=6, wobble_amplitude_mm=1.0, wobble_period_mm=2.5),
            preset("Tight Squiggle", "Wobble mode with a short, small wiggle and a lifted tone curve.", mode="Wobble", max_depth=6, wobble_amplitude_mm=0.6, wobble_period_mm=1.5, tone_gamma=1.3),
            preset("Square Crop", "Adaptive detail on the largest centred square of the image.", fit="Square"),
        ]

    # ------------------------------------------------------------------

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        source: np.ndarray | None = params.get("_source_image")
        if source is None:
            return []
        import cv2

        gray = source
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        gray = np.ascontiguousarray(gray)

        from plottter.io.image_import import adjust_brightness, adjust_contrast, apply_blur, invert_image

        if float(params.get("brightness", 0.0)) != 0.0:
            gray = adjust_brightness(gray, float(params["brightness"]))
        if float(params.get("contrast", 0.0)) != 0.0:
            gray = adjust_contrast(gray, float(params["contrast"]))
        if float(params.get("blur_radius", 0.0)) > 0.0:
            gray = apply_blur(gray, float(params["blur_radius"]))
        if bool(params.get("invert", False)):
            gray = invert_image(gray)
        img_h, img_w = gray.shape[:2]

        # Image placement, then the square (or stretched rect) the curve covers.
        x1, y1, x2, y2 = canvas.drawing_area()
        rx1, ry1, rx2, ry2 = compute_image_rect(
            str(params.get("image_fit_mode", "fill")), img_w, img_h, x1, y1, x2, y2,
            custom_w_mm=params.get("image_width_mm"),
            custom_h_mm=params.get("image_height_mm"),
            offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
            offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
        )
        rw, rh = rx2 - rx1, ry2 - ry1
        if str(params.get("fit", "Stretch")) == "Square":
            side = min(rw, rh)
            ox, oy = rx1 + (rw - side) / 2.0, ry1 + (rh - side) / 2.0
            sw = sh = side
            # Crop the image to the matching centred square.
            px0 = int(round((ox - rx1) / rw * img_w))
            py0 = int(round((oy - ry1) / rh * img_h))
            px1 = int(round((ox + side - rx1) / rw * img_w))
            py1 = int(round((oy + side - ry1) / rh * img_h))
            gray = gray[max(0, py0):max(py0 + 1, py1), max(0, px0):max(px0 + 1, px1)]
        else:
            ox, oy, sw, sh = rx1, ry1, rw, rh

        max_depth = int(params.get("max_depth", 7))
        min_depth = min(int(params.get("min_depth", 3)), max_depth)
        n = 2 ** max_depth
        small = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
        darkness = 1.0 - small / 255.0
        gamma = float(params.get("tone_gamma", 1.0))
        if gamma != 1.0:
            darkness = np.power(np.clip(darkness, 0.0, 1.0), gamma)
        darkness[darkness < float(params.get("white_threshold", 0.06))] = 0.0
        if progress_callback:
            progress_callback(10)
        if cancelled_callback and cancelled_callback():
            return []

        def to_mm(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
            return [(ox + u * sw, oy + v * sh) for u, v in pts]

        mode = str(params.get("mode", "Adaptive Detail"))
        if mode == "Wobble":
            path = to_mm(_hilbert_points(max_depth))
            if progress_callback:
                progress_callback(50)

            def darkness_at(pos: np.ndarray) -> np.ndarray:
                u = np.clip(((pos[:, 0] - ox) / sw * n).astype(int), 0, n - 1)
                v = np.clip(((pos[:, 1] - oy) / sh * n).astype(int), 0, n - 1)
                return darkness[v, u]

            path = _wobble(
                path, darkness_at,
                float(params.get("wobble_amplitude_mm", 0.8)),
                float(params.get("wobble_period_mm", 2.0)),
            )
        else:
            path = to_mm(_hilbert_adaptive(darkness, min_depth, max_depth))
        if progress_callback:
            progress_callback(80)
        if cancelled_callback and cancelled_callback():
            return []

        smooth = int(params.get("smooth_iterations", 1))
        if smooth > 0:
            from .contour._smoothing import _chaikin_smooth

            path = _chaikin_smooth(path, smooth)

        dx = float(params.get("x_offset_mm", 0.0))
        dy = float(params.get("y_offset_mm", 0.0))
        if dx or dy:
            path = [(x + dx, y + dy) for x, y in path]
        # Keep the curve inside the drawing area whatever the offsets/wobble did.
        path = [(min(max(x, x1), x2), min(max(y, y1), y2)) for x, y in path]
        if progress_callback:
            progress_callback(100)
        return [path] if len(path) >= 2 else []
