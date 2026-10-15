"""CirclePackingGenerator — non-overlapping circles that render tone or fill space.

Image Halftone mode packs circles whose radius follows local darkness
(stippling via circle packing); Abstract Packing mode fills the drawing area
Apollonian-style, large circles first.  Greedy insertion with a k-d tree fit
test.  See ``specs/circle-packing.md``.
"""

from __future__ import annotations

import math
import random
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

_REBUILD_EVERY = 256
#: A candidate is accepted only if it keeps at least this fraction of its target radius.
_SHRINK_FLOOR = 0.7


class _Packer:
    """Greedy non-overlapping circle packing inside a rectangle."""

    def __init__(self, rect: tuple[float, float, float, float], gap: float, r_min: float) -> None:
        self.x1, self.y1, self.x2, self.y2 = rect
        self.gap = max(0.0, gap)
        self.r_min = max(1e-3, r_min)
        self.centres: list[tuple[float, float]] = []
        self.radii: list[float] = []
        self._tree = None
        self._tree_n = 0  # circles covered by the tree
        self._max_r = 0.0

    def _rebuild(self) -> None:
        from scipy.spatial import cKDTree

        self._tree = cKDTree(np.asarray(self.centres, dtype=np.float64))
        self._tree_n = len(self.centres)

    def allowed_radius(self, x: float, y: float, target: float) -> float:
        """Largest radius ≤ target that fits at (x, y), or 0 if below r_min."""
        r = min(target, x - self.x1, self.x2 - x, y - self.y1, self.y2 - y)
        if r < self.r_min:
            return 0.0
        if self._tree_n:
            # Any circle that could conflict lies within r + max_r + gap.
            reach = r + self._max_r + self.gap
            for j in self._tree.query_ball_point((x, y), reach):
                cx, cy = self.centres[j]
                r = min(r, math.hypot(cx - x, cy - y) - self.radii[j] - self.gap)
                if r < self.r_min:
                    return 0.0
        for j in range(self._tree_n, len(self.centres)):
            cx, cy = self.centres[j]
            r = min(r, math.hypot(cx - x, cy - y) - self.radii[j] - self.gap)
            if r < self.r_min:
                return 0.0
        return r

    def add(self, x: float, y: float, r: float) -> None:
        self.centres.append((x, y))
        self.radii.append(r)
        self._max_r = max(self._max_r, r)
        if len(self.centres) - self._tree_n >= _REBUILD_EVERY:
            self._rebuild()


def _circle_outline(cx: float, cy: float, r: float, seg_mm: float = 0.4) -> Polyline:
    n = max(12, int(math.ceil(2.0 * math.pi * r / seg_mm)))
    pts = [(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    pts.append(pts[0])
    return pts


def _render(centres: list[tuple[float, float]], radii: list[float], style: str, ring_spacing: float) -> list[Polyline]:
    out: list[Polyline] = []
    if style == "Spiral Disc":
        from plottter.generators._pointillist_core import _disc_template

        cache: dict[float, list[tuple[float, float]]] = {}
        for (cx, cy), r in zip(centres, radii):
            key = round(r, 2)
            tpl = cache.get(key)
            if tpl is None:
                tpl = cache[key] = _disc_template(key, ring_spacing)
            out.append([(cx + dx, cy + dy) for dx, dy in tpl])
        return out
    for (cx, cy), r in zip(centres, radii):
        out.append(_circle_outline(cx, cy, r))
        if style == "Concentric":
            rr = r - ring_spacing
            while rr >= 0.5 * ring_spacing:
                out.append(_circle_outline(cx, cy, rr))
                rr -= ring_spacing
    return out


@register_generator
class CirclePackingGenerator(Generator):
    """Circle-packed halftones and abstract packings."""

    name = "Circle Packing"
    category = "image"

    def get_parameters(self) -> list[Parameter]:
        return [
            ChoiceParam(
                name="mode", label="Mode",
                choices=["Image Halftone", "Abstract Packing"], default="Image Halftone",
                description="Pack circles by image tone, or fill the drawing area with an abstract packing (no image needed).",
            ),
            FloatParam(name="r_min_mm", label="Min Radius (mm)", min=0.2, max=20.0, step=0.1, default=0.5,
                       description="Smallest circle allowed; candidates that cannot fit this are rejected."),
            FloatParam(name="r_max_mm", label="Max Radius (mm)", min=0.5, max=60.0, step=0.5, default=5.0,
                       description="Largest circle."),
            FloatParam(name="gap_mm", label="Gap (mm)", min=0.0, max=5.0, step=0.05, default=0.3,
                       description="Minimum clearance between circles."),
            ChoiceParam(
                name="tone_mode", label="Tone",
                choices=["Density", "Size"], default="Density",
                visible_when={"mode": ["Image Halftone"]},
                description="Density: dark areas get small, tightly packed circles. Size: dark areas get big circles (use with Spiral Disc).",
                choice_descriptions={
                    "Density": "Dark = small circles, packed densely; tone comes from how many outlines there are.",
                    "Size": "Dark = large circles; tone comes from circle size — best with filled discs.",
                },
            ),
            FloatParam(name="tone_gamma", label="Tone Gamma", min=0.3, max=3.0, step=0.05, default=1.0,
                       visible_when={"mode": ["Image Halftone"]},
                       description="Darkness curve; above 1 keeps midtones lighter."),
            FloatParam(name="white_threshold", label="White Threshold", min=0.0, max=0.5, step=0.01, default=0.08,
                       visible_when={"mode": ["Image Halftone"]},
                       description="Darkness below this gets no circles at all."),
            IntParam(name="max_circles", label="Max Circles", min=100, max=20000, step=100, default=3000,
                     description="Stop after this many circles."),
            IntParam(name="candidates_per_level", label="Candidates per Size", min=50, max=5000, step=50, default=600,
                     visible_when={"mode": ["Abstract Packing"]},
                     description="Placement attempts at each radius level, from largest to smallest."),
            ChoiceParam(
                name="style", label="Style",
                choices=["Outline", "Spiral Disc", "Concentric"], default="Outline",
                description="How each circle is drawn.",
            ),
            FloatParam(name="ring_spacing_mm", label="Ring / Spiral Spacing (mm)", min=0.3, max=5.0, step=0.1, default=0.8,
                       visible_when={"style": ["Spiral Disc", "Concentric"]}),
            IntParam(name="seed", label="Random Seed", min=0, max=99999, step=1, default=11, randomizable=False),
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
            preset("Stippled Portrait", "Outlines, dark = small dense circles (0.4–3 mm).", r_min_mm=0.4, r_max_mm=3.0, gap_mm=0.2, max_circles=6000),
            preset("Bold Discs", "Spiral-filled discs, dark = big (0.8–6 mm).", tone_mode="Size", style="Spiral Disc", r_min_mm=0.8, r_max_mm=6.0, gap_mm=0.5, ring_spacing_mm=0.6, max_circles=2500),
            preset("Dark Halftone", "Small spiral discs packed densely in the darks.", style="Spiral Disc", r_min_mm=0.4, r_max_mm=2.5, gap_mm=0.3, ring_spacing_mm=0.5, max_circles=6000),
            preset("Bubble Wrap", "Abstract outlines, 1–25 mm.", mode="Abstract Packing", r_min_mm=1.0, r_max_mm=25.0, gap_mm=0.4, max_circles=2500),
            preset("Apollonian", "Abstract, touching circles from 45 mm down to 0.4 mm.", mode="Abstract Packing", r_min_mm=0.4, r_max_mm=45.0, gap_mm=0.0, max_circles=6000, candidates_per_level=1200),
            preset("Concentric Cells", "Abstract packing drawn as concentric rings.", mode="Abstract Packing", style="Concentric", r_min_mm=2.0, r_max_mm=20.0, gap_mm=0.5, ring_spacing_mm=1.0, max_circles=1500),
        ]

    # ------------------------------------------------------------------

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        mode = str(params.get("mode", "Image Halftone"))
        r_min = float(params.get("r_min_mm", 0.5))
        r_max = max(r_min, float(params.get("r_max_mm", 5.0)))
        gap = float(params.get("gap_mm", 0.3))
        max_circles = int(params.get("max_circles", 3000))
        seed = int(params.get("seed", 11))
        rng = np.random.default_rng(seed)
        x1, y1, x2, y2 = canvas.drawing_area()

        if mode == "Abstract Packing":
            packer = _Packer((x1, y1, x2, y2), gap, r_min)
            self._pack_abstract(packer, r_min, r_max, max_circles,
                                int(params.get("candidates_per_level", 600)), rng,
                                progress_callback, cancelled_callback)
        else:
            source: np.ndarray | None = params.get("_source_image")
            if source is None:
                return []
            gray = self._prepare_gray(source, params)
            img_h, img_w = gray.shape[:2]
            rect = compute_image_rect(
                str(params.get("image_fit_mode", "fill")), img_w, img_h, x1, y1, x2, y2,
                custom_w_mm=params.get("image_width_mm"),
                custom_h_mm=params.get("image_height_mm"),
                offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
                offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
            )
            # Keep the packing inside both the image rect and the drawing area.
            rect = (max(rect[0], x1), max(rect[1], y1), min(rect[2], x2), min(rect[3], y2))
            packer = _Packer(rect, gap, r_min)
            self._pack_image(packer, gray, rect, params, r_min, r_max, max_circles, seed,
                             progress_callback, cancelled_callback)

        if cancelled_callback and cancelled_callback():
            return []
        paths = _render(packer.centres, packer.radii, str(params.get("style", "Outline")),
                        float(params.get("ring_spacing_mm", 0.8)))
        dx = float(params.get("x_offset_mm", 0.0))
        dy = float(params.get("y_offset_mm", 0.0))
        if dx or dy:
            paths = [[(x + dx, y + dy) for x, y in p] for p in paths]
        if progress_callback:
            progress_callback(100)
        return paths

    # ------------------------------------------------------------------

    @staticmethod
    def _prepare_gray(source: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        gray = source
        if gray.ndim == 3:
            import cv2

            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        from plottter.io.image_import import adjust_brightness, adjust_contrast, apply_blur, invert_image

        if float(params.get("brightness", 0.0)) != 0.0:
            gray = adjust_brightness(gray, float(params["brightness"]))
        if float(params.get("contrast", 0.0)) != 0.0:
            gray = adjust_contrast(gray, float(params["contrast"]))
        if float(params.get("blur_radius", 0.0)) > 0.0:
            gray = apply_blur(gray, float(params["blur_radius"]))
        if bool(params.get("invert", False)):
            gray = invert_image(gray)
        return np.ascontiguousarray(gray)

    @staticmethod
    def _pack_image(packer, gray, rect, params, r_min, r_max, max_circles, seed,
                    progress_callback, cancelled_callback) -> None:
        from plottter.generators.stipple import _weighted_sample_initial_points

        img_h, img_w = gray.shape[:2]
        rx1, ry1, rx2, ry2 = rect
        sx, sy = (rx2 - rx1) / img_w, (ry2 - ry1) / img_h
        gamma = float(params.get("tone_gamma", 1.0))
        white = float(params.get("white_threshold", 0.08))
        size_mode = str(params.get("tone_mode", "Density")) == "Size"
        n_cand = max(2000, max_circles * 20)
        cand = _weighted_sample_initial_points(gray, n_cand, random.Random(seed))
        cols = np.clip(cand[:, 0].astype(int), 0, img_w - 1)
        rows = np.clip(cand[:, 1].astype(int), 0, img_h - 1)
        dark = 1.0 - gray[rows, cols].astype(np.float64) / 255.0
        if gamma != 1.0:
            dark = np.power(np.clip(dark, 0.0, 1.0), gamma)
        t = dark if size_mode else 1.0 - dark
        targets = r_min + (r_max - r_min) * t
        xs = rx1 + cand[:, 0] * sx
        ys = ry1 + cand[:, 1] * sy
        # Size mode: place the big (dark) circles first so they are not
        # crowded out by small ones.
        order = np.argsort(-targets) if size_mode else np.arange(n_cand)
        report = max(1, n_cand // 50)
        for k, i in enumerate(order):
            if len(packer.centres) >= max_circles:
                break
            if cancelled_callback and k % 500 == 0 and cancelled_callback():
                return
            if progress_callback and k % report == 0:
                progress_callback(int(90 * k / n_cand))
            if dark[i] < white:
                continue
            r = packer.allowed_radius(float(xs[i]), float(ys[i]), float(targets[i]))
            # A circle may shrink a little to fit, but not collapse into a
            # gap-filler: otherwise light areas fill up with tiny circles and
            # the tone contrast is lost.
            if r >= _SHRINK_FLOOR * float(targets[i]):
                packer.add(float(xs[i]), float(ys[i]), r)

    @staticmethod
    def _pack_abstract(packer, r_min, r_max, max_circles, per_level, rng,
                       progress_callback, cancelled_callback) -> None:
        x1, y1, x2, y2 = packer.x1, packer.y1, packer.x2, packer.y2
        # Geometric radius levels from r_max down to r_min.
        n_levels = max(1, int(math.ceil(math.log(r_max / r_min) / math.log(1.3)))) + 1
        levels = np.geomspace(r_max, r_min, n_levels)
        for li, target in enumerate(levels):
            if len(packer.centres) >= max_circles:
                break
            if cancelled_callback and cancelled_callback():
                return
            # Small circles have many more gaps to find: scale the attempts
            # with the size ratio so the packing fills in Apollonian-style.
            n_try = min(40000, int(per_level * (r_max / target) ** 0.75))
            xs = rng.uniform(x1, x2, n_try)
            ys = rng.uniform(y1, y2, n_try)
            for x, y in zip(xs, ys):
                if len(packer.centres) >= max_circles:
                    break
                r = packer.allowed_radius(float(x), float(y), float(target))
                # At this level only accept circles that reach most of the
                # target: smaller fits are left for the later, smaller levels.
                if r >= _SHRINK_FLOOR * target:
                    packer.add(float(x), float(y), r)
            if progress_callback:
                progress_callback(int(90 * (li + 1) / n_levels))
