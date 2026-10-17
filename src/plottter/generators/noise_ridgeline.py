"""NoiseRidgelineGenerator — Joy-Division ridgelines from Perlin terrain.

The Audio Waveform generator's ridgeline renderer (``audio_utils.ridgeline_hlr``,
hidden-line removal between rows) fed by a procedural height field instead
of a spectrogram: layered Perlin noise, ridged noise, or an image used as a
height map, shaped by an envelope so the "mountains" taper toward the edges.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import noise as _noise_lib

    _NOISE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NOISE_AVAILABLE = False

from plottter.generators import register_generator
from plottter.generators._helpers import compute_image_rect
from plottter.generators.audio_utils import (
    fit_ridgeline_to_canvas,
    ridgeline_hlr,
    ridgeline_no_hlr,
)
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


def _value_noise(rows: int, cols: int, scale: float, octaves: int, persistence: float,
                 lacunarity: float, rng: np.random.Generator) -> np.ndarray:
    """Fallback fractal value noise (used only when the ``noise`` package is missing)."""
    out = np.zeros((rows, cols))
    amp, freq, total = 1.0, 1.0, 0.0
    for _ in range(max(1, octaves)):
        gh, gw = max(2, int(2 * scale * freq) + 1), max(2, int(2 * scale * freq * cols / max(rows, 1)) + 1)
        grid = rng.random((gh, gw))
        ys = np.linspace(0, gh - 1, rows)
        xs = np.linspace(0, gw - 1, cols)
        y0 = np.clip(ys.astype(int), 0, gh - 2)
        x0 = np.clip(xs.astype(int), 0, gw - 2)
        fy = (ys - y0)[:, None]
        fx = (xs - x0)[None, :]
        g = (grid[y0][:, x0] * (1 - fx) * (1 - fy) + grid[y0][:, x0 + 1] * fx * (1 - fy)
             + grid[y0 + 1][:, x0] * (1 - fx) * fy + grid[y0 + 1][:, x0 + 1] * fx * fy)
        out += amp * (g * 2.0 - 1.0)
        total += amp
        amp *= persistence
        freq *= lacunarity
    return out / max(total, 1e-9)


def height_field(
    rows: int,
    cols: int,
    *,
    mode: str,
    scale: float,
    octaves: int,
    persistence: float,
    lacunarity: float,
    seed: int,
    power: float,
    envelope: str,
    envelope_strength: float,
    sea_level: float = 0.45,
    aspect: float = 0.5,
    image: np.ndarray | None = None,
    image_bright_high: bool = False,
) -> np.ndarray:
    """(rows × cols) heights in [0, 1]; row 0 is the front row.

    *aspect* is the field's physical height / width (rows × row spacing over
    the drawn width) so the noise is sampled isotropically in mm — otherwise a
    tall stack of rows stretches the hills front-to-back.

    *sea_level* is subtracted first (and the rest re-normalised): normalised
    noise sits mostly around 0.5, which draws gentle rolling rows everywhere;
    cutting the lower part leaves sparse peaks rising from flat lines — the
    Unknown Pleasures look, where the spectrogram rows were sparse too.
    """
    rng = np.random.default_rng(seed)
    if mode == "Image" and image is not None:
        import cv2

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
        # Image row 0 is the top of the picture = the back of the ridgeline.
        h = (small if image_bright_high else 1.0 - small)[::-1]
    else:
        if _NOISE_AVAILABLE:
            base = int(seed) % 1024
            xs = np.arange(cols) / max(cols - 1, 1) * scale
            ys = np.arange(rows) / max(rows - 1, 1) * scale * max(aspect, 1e-3)
            h = np.empty((rows, cols))
            for r in range(rows):
                for c in range(cols):
                    h[r, c] = _noise_lib.pnoise2(
                        xs[c], ys[r], octaves=max(1, octaves),
                        persistence=persistence, lacunarity=lacunarity, base=base,
                    )
        else:
            h = _value_noise(rows, cols, scale, octaves, persistence, lacunarity, rng)
        if mode == "Ridged":
            h = 1.0 - np.abs(h) * 2.0  # sharp crests
            h = (h - h.min()) / max(h.max() - h.min(), 1e-9)
        else:
            h = (h - h.min()) / max(h.max() - h.min(), 1e-9)
    sea = min(max(float(sea_level), 0.0), 0.95)
    if sea > 0.0:
        h = np.clip((h - sea) / (1.0 - sea), 0.0, 1.0)
    h = np.clip(h, 0.0, 1.0) ** max(0.05, power)

    if envelope != "None" and envelope_strength > 0.0:
        x = np.linspace(-1.0, 1.0, cols)[None, :]
        y = np.linspace(-1.0, 1.0, rows)[:, None]
        if envelope == "Hann":
            env = 0.5 * (1.0 + np.cos(math.pi * x)) * np.ones_like(y)
        elif envelope == "Centre Peak":
            # A guaranteed mountain in the middle, textured by the noise.
            env = np.exp(-(x ** 2) * 3.0) * np.exp(-(y ** 2) * 1.5)
            h = 0.6 * env + 0.4 * h
        else:  # Radial
            env = np.clip(1.0 - np.sqrt(x ** 2 + y ** 2), 0.0, 1.0)
        h = h * ((1.0 - envelope_strength) + envelope_strength * env)
    return h


@register_generator
class NoiseRidgelineGenerator(Generator):
    """Unknown-Pleasures ridgelines from Perlin terrain or an image height map."""

    name = "Noise Ridgeline"
    category = "math"
    uses_source_image = True  # optional: Image mode uses the loaded picture as a height map

    def get_parameters(self) -> list[Parameter]:
        return [
            ChoiceParam(
                name="terrain", label="Terrain",
                choices=["Perlin", "Ridged", "Image"], default="Perlin",
                description="Height source: smooth Perlin hills, ridged (sharp-crested) noise, or the loaded image as a height map.",
            ),
            IntParam(name="rows", label="Rows", min=5, max=200, step=1, default=60, description="Number of ridgelines, front to back."),
            IntParam(name="cols", label="Samples per Row", min=50, max=800, step=10, default=300),
            FloatParam(name="noise_scale", label="Noise Scale", min=0.2, max=10.0, step=0.1, default=3.0,
                       description="Noise features across the width (higher = more, smaller hills)."),
            IntParam(name="octaves", label="Octaves", min=1, max=8, step=1, default=4,
                     description="Noise layers; more octaves add fine detail."),
            FloatParam(name="persistence", label="Persistence", min=0.1, max=0.9, step=0.05, default=0.5),
            FloatParam(name="lacunarity", label="Lacunarity", min=1.5, max=3.5, step=0.1, default=2.0),
            FloatParam(name="sea_level", label="Sea Level", min=0.0, max=0.9, step=0.05, default=0.45,
                       description="Heights below this fraction are flattened to the baseline, leaving sparse peaks on flat rows."),
            FloatParam(name="terrain_power", label="Peakiness", min=0.5, max=4.0, step=0.1, default=1.5,
                       description="Heights raised to this power: above 1 flattens valleys and sharpens peaks."),
            ChoiceParam(
                name="envelope", label="Envelope",
                choices=["None", "Hann", "Centre Peak", "Radial"], default="Hann",
                description="Tapers the heights toward the edges so the ridges fade into flat lines.",
            ),
            FloatParam(name="envelope_strength", label="Envelope Strength", min=0.0, max=1.0, step=0.05, default=1.0,
                       visible_when={"envelope": ["Hann", "Centre Peak", "Radial"]}),
            FloatParam(name="amplitude", label="Amplitude", min=0.2, max=30.0, step=0.1, default=8.0,
                       description="Peak height in units of row spacing. Higher = more occlusion between rows."),
            FloatParam(name="row_spacing_mm", label="Row Spacing (mm)", min=0.5, max=10.0, step=0.1, default=1.5,
                       description="Distance between rows; sets how deep the terrain is relative to its width.",
                       # In Image mode the image's shape sets the depth instead.
                       visible_when={"terrain": ["Perlin", "Ridged"]}),
            FloatParam(name="smoothing", label="Smoothing", min=0.0, max=10.0, step=0.5, default=1.0,
                       description="Gaussian smoothing of each row (samples)."),
            BoolParam(name="hlr", label="Hidden Line Removal", default=True,
                      description="Front rows hide the rows behind them (the classic look)."),
            BoolParam(name="mirror", label="Mirror", default=False, description="Also draw each ridge downward."),
            ChoiceParam(
                name="image_height", label="Image Height",
                choices=["Dark = high", "Bright = high"], default="Dark = high",
                visible_when={"terrain": ["Image"]},
            ),
            IntParam(name="seed", label="Random Seed", min=0, max=99999, step=1, default=3, randomizable=False),
        ]

    def get_presets(self) -> list[Preset]:
        base = {p.name: p.default for p in self.get_parameters()}

        def preset(name: str, description: str, **over: Any) -> Preset:
            params = dict(base)
            params.update(over)
            return Preset(name=name, params=params, description=description)

        return [
            preset("Mountain Range", "Perlin hills tapering to flat edges — the classic album-cover look."),
            preset("Sharp Ridges", "Ridged noise: knife-edge crests.", terrain="Ridged", terrain_power=2.0, amplitude=10.0, smoothing=0.5, sea_level=0.5),
            preset("Lone Peak", "One central mountain rising from flat ground.", envelope="Centre Peak", noise_scale=3.0, amplitude=16.0, rows=70, sea_level=0.3, terrain_power=1.2),
            preset("Rolling Hills", "Gentle low hills, little occlusion.", amplitude=2.5, terrain_power=1.0, noise_scale=1.5, octaves=2, sea_level=0.2),
            preset("Dense Weave", "Many close rows with strong hidden-line removal.", rows=120, row_spacing_mm=0.9, amplitude=12.0, noise_scale=3.0),
            preset("Mirrored", "Ridges drawn up and down from each baseline.", mirror=True, amplitude=4.0, rows=40, row_spacing_mm=3.0),
            preset("Image Heightmap", "The loaded image as terrain (dark = high).", terrain="Image", envelope="None", amplitude=5.0, rows=80, sea_level=0.0, terrain_power=1.0),
        ]

    # ------------------------------------------------------------------

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        rows = int(params.get("rows", 60))
        cols = int(params.get("cols", 300))
        terrain = str(params.get("terrain", "Perlin"))
        image = params.get("_source_image")
        if terrain == "Image" and image is None:
            terrain = "Perlin"  # no image loaded: fall back rather than return nothing
        left, top, right, bottom = canvas.drawing_area()
        row_spacing = float(params.get("row_spacing_mm", 1.5))
        if terrain == "Image":
            row_spacing = self._image_row_spacing(np.asarray(image), params, canvas, rows)
        h = height_field(
            rows, cols,
            mode=terrain,
            scale=float(params.get("noise_scale", 2.0)),
            octaves=int(params.get("octaves", 4)),
            persistence=float(params.get("persistence", 0.5)),
            lacunarity=float(params.get("lacunarity", 2.0)),
            seed=int(params.get("seed", 3)),
            power=float(params.get("terrain_power", 1.5)),
            sea_level=float(params.get("sea_level", 0.45)),
            aspect=(rows * row_spacing) / max(right - left, 1e-6),
            envelope=str(params.get("envelope", "Hann")),
            envelope_strength=float(params.get("envelope_strength", 1.0)),
            image=np.asarray(image) if image is not None else None,
            image_bright_high=str(params.get("image_height", "Dark = high")) == "Bright = high",
        )
        if progress_callback:
            progress_callback(40)
        if cancelled_callback and cancelled_callback():
            return []

        render = ridgeline_hlr if bool(params.get("hlr", True)) else ridgeline_no_hlr
        polylines = render(
            h,
            width=right - left,
            amplitude_scale=float(params.get("amplitude", 8.0)) * row_spacing,
            row_spacing=row_spacing,
            smoothing_sigma=float(params.get("smoothing", 1.0)),
            mirror=bool(params.get("mirror", False)),
        )
        if progress_callback:
            progress_callback(85)
        result = fit_ridgeline_to_canvas(polylines, canvas, padding_mm=5.0)
        if progress_callback:
            progress_callback(100)
        return result

    @staticmethod
    def _image_row_spacing(image: np.ndarray, params: dict[str, Any], canvas: Canvas, rows: int) -> float:
        """Row spacing that keeps the image's proportions in Image mode.

        The rows run across the drawing width and are stacked ``rows ×
        spacing`` deep, and the height map is resampled to rows × samples.
        For the picture not to be squashed, that depth must be the drawing
        width × the image's height / width, taken from compute_image_rect so
        Fit keeps the image's own shape, Fill Canvas the canvas's and Custom
        Size the custom one.  The whole ridgeline is then scaled to the page
        as in the other terrain modes, so the image's size and offset don't
        move it.
        """
        img_h, img_w = image.shape[:2]
        left, top, right, bottom = canvas.drawing_area()
        x1, y1, x2, y2 = compute_image_rect(
            str(params.get("image_fit_mode", "fit")), img_w, img_h, left, top, right, bottom,
            custom_w_mm=params.get("image_width_mm"),
            custom_h_mm=params.get("image_height_mm"),
        )
        aspect = (y2 - y1) / max(x2 - x1, 1e-6)
        return (right - left) * aspect / max(rows, 1)
