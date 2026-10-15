"""ReactionDiffusionGenerator — Gray-Scott Turing patterns traced into lines.

Two virtual chemicals react and diffuse on a grid (Gray-Scott model, after
Karl Sims' tutorial and Pearson's parameter map); the resulting spots,
stripes, worms or coral are traced as iso-contours and optionally
hatch-filled.  Contouring and filling reuse the Contour generator's helpers.
See ``specs/reaction-diffusion.md``.
"""

from __future__ import annotations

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


def _laplacian(f: np.ndarray) -> np.ndarray:
    """3x3 Laplacian (centre -1, edges 0.2, diagonals 0.05).

    Edges replicate their neighbours (zero-flux boundary) rather than wrap:
    with periodic edges an image-seeded pattern leaks from one side of the
    drawing to the opposite one.
    """
    p = np.pad(f, 1, mode="edge")
    return (
        0.2 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        + 0.05 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        - f
    )


def simulate_gray_scott(
    a: np.ndarray,
    b: np.ndarray,
    feed: float,
    kill: np.ndarray | float,
    da: float,
    db: float,
    steps: int,
    progress_callback: Any = None,
    cancelled_callback: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run *steps* Euler updates (dt = 1) of the Gray-Scott system in place."""
    report = max(1, steps // 50)
    for i in range(steps):
        if cancelled_callback and i % 20 == 0 and cancelled_callback():
            break
        abb = a * b * b
        a += da * _laplacian(a) - abb + feed * (1.0 - a)
        b += db * _laplacian(b) + abb - (kill + feed) * b
        # Explicit Euler at dt = 1 can overshoot where a large B region meets
        # A = 1 (e.g. an image seed); clamping keeps the concentrations physical.
        np.clip(a, 0.0, 1.0, out=a)
        np.clip(b, 0.0, 1.0, out=b)
        if progress_callback and i % report == 0:
            progress_callback(int(80 * i / steps))
    return a, b


def _grid_shape(canvas: Canvas, resolution: int) -> tuple[int, int]:
    x1, y1, x2, y2 = canvas.drawing_area()
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    if w >= h:
        return max(8, int(round(resolution * h / w))), resolution
    return resolution, max(8, int(round(resolution * w / h)))


@register_generator
class ReactionDiffusionGenerator(Generator):
    """Gray-Scott reaction-diffusion patterns as contour lines."""

    name = "Reaction-Diffusion"
    category = "math"
    uses_source_image = True  # optional: seed or style the pattern from an image

    def get_parameters(self) -> list[Parameter]:
        return [
            FloatParam(
                name="feed", label="Feed Rate (f)", min=0.005, max=0.12, step=0.0005, default=0.0545,
                description="Rate chemical A is fed in. With the kill rate, selects the pattern regime.",
            ),
            FloatParam(
                name="kill", label="Kill Rate (k)", min=0.03, max=0.08, step=0.0005, default=0.062,
                description="Rate chemical B is removed. Spots, worms, stripes and coral live in a narrow band of f/k.",
            ),
            FloatParam(
                name="diffusion_a", label="Diffusion A", min=0.1, max=2.0, step=0.05, default=1.0,
                description="Diffusion rate of chemical A (keep above B's).",
            ),
            FloatParam(
                name="diffusion_b", label="Diffusion B", min=0.05, max=1.0, step=0.05, default=0.5,
                description="Diffusion rate of chemical B.",
            ),
            IntParam(
                name="steps", label="Simulation Steps", min=100, max=20000, step=100, default=4000,
                description="More steps let the pattern develop further (and take longer).",
            ),
            IntParam(
                name="resolution", label="Grid Resolution (px)", min=64, max=800, step=16, default=256,
                description="Cells along the long side of the drawing area. Larger = finer features, slower.",
            ),
            ChoiceParam(
                name="seed_mode", label="Seed",
                choices=["Random Spots", "Centre", "Noise"], default="Random Spots",
                description="Where chemical B starts: scattered spots, one central patch, or everywhere at random.",
            ),
            IntParam(
                name="seed_count", label="Seed Spots", min=1, max=200, step=1, default=12,
                visible_when={"seed_mode": ["Random Spots"]},
            ),
            ChoiceParam(
                name="image_mode", label="Image Use",
                choices=["None", "Seed", "Style Map"], default="None",
                description="Seed: B starts where the image is dark. Style Map: the kill rate follows image brightness, so light and dark areas grow different patterns.",
            ),
            FloatParam(
                name="style_span", label="Style Span", min=0.0, max=0.03, step=0.001, default=0.012,
                visible_when={"image_mode": ["Style Map"]},
                description="How far the kill rate swings between the lightest and darkest pixels.",
            ),
            ChoiceParam(
                name="render", label="Render",
                choices=["Contours", "Hatched Blobs", "Outline + Hatch"], default="Contours",
                description="Iso-lines of the pattern, hatch-filled blobs, or blob outlines plus hatching.",
            ),
            IntParam(
                name="num_levels", label="Contour Levels", min=1, max=8, step=1, default=2,
                visible_when={"render": ["Contours"]},
                description="Number of iso-levels between 20 % and 80 % of the pattern's range.",
            ),
            FloatParam(
                name="hatch_spacing_mm", label="Hatch Spacing (mm)", min=0.3, max=5.0, step=0.1, default=0.8,
                visible_when={"render": ["Hatched Blobs", "Outline + Hatch"]},
            ),
            FloatParam(
                name="hatch_angle", label="Hatch Angle", min=0.0, max=180.0, step=5.0, default=45.0,
                visible_when={"render": ["Hatched Blobs", "Outline + Hatch"]},
            ),
            FloatParam(
                name="simplify_mm", label="Simplify (mm)", min=0.0, max=2.0, step=0.05, default=0.15,
                description="Douglas-Peucker tolerance applied to the traced lines.",
            ),
            IntParam(
                name="smooth_iterations", label="Smoothing", min=0, max=5, step=1, default=1,
                description="Chaikin corner-cutting passes on the traced lines.",
            ),
            IntParam(
                name="min_contour_px", label="Min Contour Length (px)", min=0, max=500, step=5, default=20,
                description="Drop traced loops shorter than this many grid pixels (specks).",
            ),
            IntParam(name="seed", label="Random Seed", min=0, max=99999, step=1, default=7, randomizable=False),
        ]

    def get_presets(self) -> list[Preset]:
        base = {p.name: p.default for p in self.get_parameters()}

        def preset(name: str, description: str, **over: Any) -> Preset:
            params = dict(base)
            params.update(over)
            return Preset(name=name, params=params, description=description)

        return [
            preset("Coral", "Branching coral growth (f 0.0545, k 0.062), two contour levels."),
            preset("Mitosis Spots", "Spots that grow and divide (f 0.0367, k 0.0649).", feed=0.0367, kill=0.0649, steps=5000),
            preset("Worms", "Short wriggling worms (f 0.054, k 0.063).", feed=0.054, kill=0.063, steps=6000, num_levels=1),
            preset("Zebra Stripes", "Labyrinthine stripes (f 0.035, k 0.060).", feed=0.035, kill=0.060, steps=6000, num_levels=1, seed_mode="Noise"),
            preset("Solitons", "Isolated spots, hatch-filled (f 0.030, k 0.062).", feed=0.030, kill=0.062, steps=5000, render="Hatched Blobs", seed_count=30),
            preset("Maze", "Dense maze (f 0.029, k 0.057), outlines plus hatching.", feed=0.029, kill=0.057, steps=6000, render="Outline + Hatch", hatch_spacing_mm=1.0, seed_mode="Noise"),
            preset("Image Styled", "Kill rate follows the loaded image: different textures in light and dark areas.", image_mode="Style Map", feed=0.040, kill=0.060, steps=6000, seed_mode="Noise", num_levels=1),
        ]

    # ------------------------------------------------------------------

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        rng = np.random.default_rng(int(params.get("seed", 7)))
        h, w = _grid_shape(canvas, int(params.get("resolution", 256)))
        a = np.ones((h, w), dtype=np.float32)
        b = np.zeros((h, w), dtype=np.float32)

        darkness = self._image_darkness(params, canvas, w, h)
        image_mode = str(params.get("image_mode", "None"))
        if image_mode == "Seed" and darkness is not None:
            b[:] = (darkness > 0.5).astype(np.float32)
            b += 0.02 * rng.random((h, w), dtype=np.float32)
        else:
            self._seed(b, str(params.get("seed_mode", "Random Spots")), int(params.get("seed_count", 12)), rng)

        kill: np.ndarray | float = float(params.get("kill", 0.062))
        if image_mode == "Style Map" and darkness is not None:
            span = float(params.get("style_span", 0.012))
            kill = (kill + (darkness - 0.5) * span).astype(np.float32)

        simulate_gray_scott(
            a, b,
            float(params.get("feed", 0.0545)), kill,
            float(params.get("diffusion_a", 1.0)), float(params.get("diffusion_b", 0.5)),
            int(params.get("steps", 4000)),
            progress_callback, cancelled_callback,
        )
        if cancelled_callback and cancelled_callback():
            return []

        # B-rich cells become ink: map B to a grayscale image where ink is dark.
        lo, hi = float(b.min()), float(b.max())
        if hi - lo < 1e-6:
            return []
        gray = (255.0 * (1.0 - (b - lo) / (hi - lo))).astype(np.uint8)

        from plottter.processing.fill import fill_polygon_hatch
        from .contour._isolines import _extract_contours_with_hierarchy, _trace_isolines

        x1, y1, x2, y2 = canvas.drawing_area()
        simplify = float(params.get("simplify_mm", 0.15))
        smooth = int(params.get("smooth_iterations", 1))
        min_len = int(params.get("min_contour_px", 20))
        render = str(params.get("render", "Contours"))

        result: list[Polyline] = []
        if render == "Contours":
            n = max(1, int(params.get("num_levels", 2)))
            levels = np.linspace(0.2, 0.8, n) if n > 1 else np.array([0.5])
            for i, lv in enumerate(levels):
                result.extend(_trace_isolines(
                    gray, int(255 * (1.0 - lv)), w, h, x1, y1, x2, y2,
                    simplify, min_len, smooth,
                ))
                if progress_callback:
                    progress_callback(80 + int(20 * (i + 1) / n))
        else:
            pairs = _extract_contours_with_hierarchy(
                gray, 127, w, h, x1, y1, x2, y2, simplify, min_len, smooth,
            )
            spacing = float(params.get("hatch_spacing_mm", 0.8))
            angle = float(params.get("hatch_angle", 45.0))
            for idx, (outer, holes) in enumerate(pairs):
                if render == "Outline + Hatch":
                    result.append(outer)
                    result.extend(holes)
                result.extend(fill_polygon_hatch(outer, holes, angle, spacing))
                if progress_callback and pairs:
                    progress_callback(80 + int(20 * (idx + 1) / len(pairs)))
        if progress_callback:
            progress_callback(100)
        return result

    # ------------------------------------------------------------------

    @staticmethod
    def _seed(b: np.ndarray, mode: str, count: int, rng: np.random.Generator) -> None:
        h, w = b.shape
        size = max(2, int(0.05 * min(h, w)))
        if mode == "Noise":
            b[:] = (rng.random((h, w), dtype=np.float32) < 0.02).astype(np.float32)
            return
        if mode == "Centre":
            cy, cx = h // 2, w // 2
            b[cy - size:cy + size, cx - size:cx + size] = 1.0
            return
        for _ in range(max(1, count)):
            cy = int(rng.integers(size, max(size + 1, h - size)))
            cx = int(rng.integers(size, max(size + 1, w - size)))
            b[cy - size:cy + size, cx - size:cx + size] = 1.0

    @staticmethod
    def _image_darkness(params: dict[str, Any], canvas: Canvas, w: int, h: int) -> np.ndarray | None:
        """Source-image darkness (0–1) resampled onto the h×w grid, or None.

        The image is placed with :func:`compute_image_rect` (fit mode / size /
        offset), and grid cells outside its rect read as white (0 darkness).
        """
        source = params.get("_source_image")
        if source is None:
            return None
        gray = np.asarray(source)
        if gray.ndim == 3:
            from plottter.io.image_import import to_grayscale

            gray = to_grayscale(gray)
        ih, iw = gray.shape[:2]
        x1, y1, x2, y2 = canvas.drawing_area()
        rx1, ry1, rx2, ry2 = compute_image_rect(
            str(params.get("image_fit_mode", "fill")), iw, ih, x1, y1, x2, y2,
            custom_w_mm=params.get("image_width_mm"),
            custom_h_mm=params.get("image_height_mm"),
            offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
            offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
        )
        # Grid cell centres in mm -> image pixel lookups.
        xs = x1 + (np.arange(w) + 0.5) * (x2 - x1) / w
        ys = y1 + (np.arange(h) + 0.5) * (y2 - y1) / h
        u = (xs - rx1) / max(rx2 - rx1, 1e-9)
        v = (ys - ry1) / max(ry2 - ry1, 1e-9)
        px = np.clip((u * iw).astype(int), 0, iw - 1)
        py = np.clip((v * ih).astype(int), 0, ih - 1)
        dark = 1.0 - gray[py][:, px].astype(np.float32) / 255.0
        inside = ((u >= 0) & (u < 1))[None, :] & ((v >= 0) & (v < 1))[:, None]
        return np.where(inside, dark, 0.0).astype(np.float32)
