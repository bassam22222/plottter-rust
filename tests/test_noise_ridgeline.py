"""Noise Ridgeline generator — ridgeline renderer shared with Audio Waveform."""

from __future__ import annotations

import numpy as np
import pytest

from plottter.generators.audio_utils import fit_ridgeline_to_canvas
from plottter.generators.noise_ridgeline import NoiseRidgelineGenerator, height_field
from plottter.models.canvas import Canvas


def make_canvas() -> Canvas:
    return Canvas.from_preset("A4", margin=10.0)


def within_bounds(paths, canvas, tol=1e-6):
    x1, y1, x2, y2 = canvas.drawing_area()
    return all(x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol for p in paths for x, y in p)


def defaults(gen, **over):
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(cols=120, rows=30)
    params.update(over)
    return params


def test_height_field_shapes_and_range():
    h = height_field(20, 50, mode="Perlin", scale=2.0, octaves=3, persistence=0.5, lacunarity=2.0,
                     seed=1, power=1.0, envelope="None", envelope_strength=1.0)
    assert h.shape == (20, 50) and h.min() >= 0.0 and h.max() <= 1.0 and h.max() > 0.5
    hann = height_field(20, 50, mode="Perlin", scale=2.0, octaves=3, persistence=0.5, lacunarity=2.0,
                        seed=1, power=1.0, envelope="Hann", envelope_strength=1.0)
    assert hann[:, 0].max() < 1e-6 and hann[:, -1].max() < 1e-6  # edges taper to zero


def test_height_field_from_image_dark_is_high_and_front_is_bottom():
    img = np.full((40, 60), 255, dtype=np.uint8)
    img[30:, :] = 0  # dark band at the bottom of the picture
    h = height_field(8, 12, mode="Image", scale=1, octaves=1, persistence=0.5, lacunarity=2, seed=0,
                     power=1.0, envelope="None", envelope_strength=0.0, sea_level=0.0, image=img)
    assert h[0].mean() > 0.9  # front row = bottom of the image = dark = high
    assert h[-1].mean() < 0.1


def test_fit_helper_flips_and_fits():
    canvas = make_canvas()
    raw = [[(0.0, 0.0), (10.0, 5.0)], [(0.0, 3.0), (10.0, 3.0)]]
    out = fit_ridgeline_to_canvas(raw, canvas, padding_mm=5.0)
    assert within_bounds(out, canvas)
    # Peak (raw y=5) ends up above the baseline (smaller canvas y).
    assert out[0][1][1] < out[0][0][1]
    assert fit_ridgeline_to_canvas([], canvas) == []


class TestGenerator:
    def setup_method(self):
        self.gen = NoiseRidgelineGenerator()
        self.canvas = make_canvas()

    def test_registration(self):
        from plottter.generators import GENERATORS

        assert "Noise Ridgeline" in GENERATORS and self.gen.category == "math"

    def test_default_generate_within_bounds(self):
        paths = self.gen.generate(defaults(self.gen), self.canvas)
        assert paths and within_bounds(paths, self.canvas)

    def test_hlr_hides_lines_behind_peaks(self):
        full = self.gen.generate(defaults(self.gen, hlr=False, amplitude=10.0), self.canvas)
        hlr = self.gen.generate(defaults(self.gen, hlr=True, amplitude=10.0), self.canvas)
        assert len(full) == 30  # one polyline per row
        assert sum(len(p) for p in hlr) < sum(len(p) for p in full)

    def test_mirror_doubles_rows_without_hlr(self):
        paths = self.gen.generate(defaults(self.gen, hlr=False, mirror=True), self.canvas)
        assert len(paths) == 60

    def test_all_presets_generate(self):
        img = np.tile(np.linspace(0, 255, 60, dtype=np.uint8), (40, 1))
        for preset in self.gen.get_presets():
            params = defaults(self.gen, _source_image=img)
            params.update(preset.params)
            params.update(cols=120, rows=30)
            paths = self.gen.generate(params, self.canvas)
            assert paths and within_bounds(paths, self.canvas), preset.name

    def test_every_preset_carries_every_parameter(self):
        names = {p.name for p in self.gen.get_parameters()}
        for preset in self.gen.get_presets():
            assert names <= set(preset.params), preset.name

    def test_seed_reproducibility(self):
        a = self.gen.generate(defaults(self.gen, seed=4), self.canvas)
        b = self.gen.generate(defaults(self.gen, seed=4), self.canvas)
        c = self.gen.generate(defaults(self.gen, seed=5), self.canvas)
        assert a == b and a != c

    def test_image_mode_without_image_falls_back(self):
        paths = self.gen.generate(defaults(self.gen, terrain="Image"), self.canvas)
        assert paths

    def test_cancellation(self):
        assert self.gen.generate(defaults(self.gen), self.canvas, cancelled_callback=lambda: True) == []
