"""Reaction-Diffusion generator (specs/reaction-diffusion.md)."""

from __future__ import annotations

import numpy as np
import pytest

from plottter.generators.reaction_diffusion import (
    ReactionDiffusionGenerator,
    _grid_shape,
    _laplacian,
    simulate_gray_scott,
)
from plottter.models.canvas import Canvas


def make_canvas() -> Canvas:
    return Canvas.from_preset("A4", margin=10.0)


def within_bounds(paths, canvas, tol=1e-6):
    x1, y1, x2, y2 = canvas.drawing_area()
    return all(x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol for p in paths for x, y in p)


def fast(gen, **over):
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(steps=600, resolution=96)
    params.update(over)
    return params


class TestModel:
    def test_laplacian_of_constant_is_zero_and_conserves_mass(self):
        f = np.full((10, 12), 0.3, dtype=np.float32)
        assert np.allclose(_laplacian(f), 0.0, atol=1e-6)
        spike = np.zeros((10, 12), dtype=np.float32)
        spike[4, 5] = 1.0
        lap = _laplacian(spike)
        assert lap[4, 5] == pytest.approx(-1.0)
        assert lap.sum() == pytest.approx(0.0, abs=1e-5)

    def test_grid_shape_follows_canvas_aspect(self):
        h, w = _grid_shape(make_canvas(), 200)  # A4 portrait: taller than wide
        assert h == 200 and 0 < w < 200
        h, w = _grid_shape(Canvas(300.0, 100.0, 10.0), 200)
        assert w == 200 and h == pytest.approx(200 * 80 / 280, abs=1)

    def test_simulation_grows_pattern_from_seed(self):
        a = np.ones((64, 64), dtype=np.float32)
        b = np.zeros((64, 64), dtype=np.float32)
        b[28:36, 28:36] = 1.0
        simulate_gray_scott(a, b, 0.0545, 0.062, 1.0, 0.5, 400)
        assert 0.0 <= b.min() and b.max() <= 1.0
        assert (b > 0.1).sum() > 64  # spread beyond the 8x8 seed

    def test_cancel_stops_simulation(self):
        a = np.ones((32, 32), dtype=np.float32)
        b = np.zeros((32, 32), dtype=np.float32)
        b[12:20, 12:20] = 1.0
        n = {"calls": 0}

        def cancelled():
            n["calls"] += 1
            return n["calls"] > 2

        simulate_gray_scott(a, b, 0.0545, 0.062, 1.0, 0.5, 100000, cancelled_callback=cancelled)
        assert n["calls"] <= 4


class TestGenerator:
    def setup_method(self):
        self.gen = ReactionDiffusionGenerator()
        self.canvas = make_canvas()

    def test_registration(self):
        from plottter.generators import GENERATORS

        assert "Reaction-Diffusion" in GENERATORS
        assert self.gen.category == "math" and self.gen.uses_source_image

    def test_default_generate_within_bounds(self):
        paths = self.gen.generate(fast(self.gen), self.canvas)
        assert paths and all(len(p) >= 2 for p in paths)
        assert within_bounds(paths, self.canvas)

    def test_all_presets_generate(self):
        for preset in self.gen.get_presets():
            params = fast(self.gen)
            params.update(preset.params)
            params.update(steps=600, resolution=96)
            paths = self.gen.generate(params, self.canvas)
            assert paths, preset.name
            assert within_bounds(paths, self.canvas), preset.name

    def test_every_preset_carries_every_parameter(self):
        names = {p.name for p in self.gen.get_parameters()}
        for preset in self.gen.get_presets():
            assert names <= set(preset.params), preset.name

    def test_seed_reproducibility(self):
        a = self.gen.generate(fast(self.gen, seed=3), self.canvas)
        b = self.gen.generate(fast(self.gen, seed=3), self.canvas)
        c = self.gen.generate(fast(self.gen, seed=4), self.canvas)
        assert a == b and a != c

    def test_hatched_render_adds_fill_lines(self):
        contours = self.gen.generate(fast(self.gen, render="Contours", num_levels=1), self.canvas)
        hatched = self.gen.generate(fast(self.gen, render="Outline + Hatch"), self.canvas)
        assert len(hatched) > len(contours)

    def test_image_seed_puts_ink_where_image_is_dark(self):
        img = np.full((200, 140), 255, dtype=np.uint8)
        img[:100, :] = 0  # top half dark
        params = fast(self.gen, image_mode="Seed", _source_image=img, image_fit_mode="fill",
                      steps=200, num_levels=1)
        paths = self.gen.generate(params, self.canvas)
        y1, y2 = self.canvas.drawing_area()[1], self.canvas.drawing_area()[3]
        mid = (y1 + y2) / 2
        pts = [pt for p in paths for pt in p]
        assert pts
        # Ink is a band around the dark region's boundary and inside it; nothing deep in the light half.
        assert sum(1 for _, y in pts if y > mid + 20) == 0

    def test_style_map_changes_result(self):
        img = np.zeros((200, 140), dtype=np.uint8)
        img[:, 70:] = 255
        plain = self.gen.generate(fast(self.gen, seed_mode="Noise"), self.canvas)
        styled = self.gen.generate(
            fast(self.gen, seed_mode="Noise", image_mode="Style Map", _source_image=img), self.canvas
        )
        assert plain != styled

    def test_cancellation_returns_empty(self):
        paths = self.gen.generate(fast(self.gen), self.canvas, cancelled_callback=lambda: True)
        assert paths == []

    def test_progress_reaches_100(self):
        seen: list[int] = []
        self.gen.generate(fast(self.gen), self.canvas, progress_callback=seen.append)
        assert seen[-1] == 100 and seen == sorted(seen)
