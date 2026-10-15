"""Space-Filling Curve Halftone (specs/space-filling-curve-halftone.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plottter.generators.space_filling_curve import (
    SpaceFillingCurveGenerator,
    _hilbert_adaptive,
    _hilbert_points,
)
from plottter.models.canvas import Canvas


def make_canvas() -> Canvas:
    return Canvas.from_preset("A4", margin=10.0)


def within_bounds(paths, canvas, tol=1e-6):
    x1, y1, x2, y2 = canvas.drawing_area()
    return all(x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol for p in paths for x, y in p)


def solid(v: int, h: int = 120, w: int = 90) -> np.ndarray:
    return np.full((h, w), v, dtype=np.uint8)


def defaults(gen, **over):
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(over)
    return params


def path_length(p):
    return sum(math.dist(p[i], p[i + 1]) for i in range(len(p) - 1))


class TestCurve:
    def test_depth_two_hilbert_order(self):
        pts = _hilbert_points(2)
        assert len(pts) == 16
        # Known order of the 4x4 Hilbert curve cell centres (unit square, y down).
        cells = [(int(x * 4), int(y * 4)) for x, y in pts]
        assert cells[:4] == [(0, 0), (0, 1), (1, 1), (1, 0)]
        assert cells[-1] == (0, 3)  # the curve ends on the same edge it started, opposite corner
        # Every consecutive pair is edge-adjacent.
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(cells, cells[1:]))

    def test_adaptive_uniform_dark_equals_full_depth(self):
        n = 2 ** 4
        dark = np.ones((n, n))
        pts = _hilbert_adaptive(dark, 2, 4)
        assert len(pts) == 4 ** 4

    def test_adaptive_uniform_light_equals_min_depth(self):
        n = 2 ** 4
        pts = _hilbert_adaptive(np.zeros((n, n)), 2, 4)
        assert len(pts) == 4 ** 2

    def test_adaptive_detail_follows_darkness_and_stays_connected(self):
        n = 2 ** 5
        dark = np.zeros((n, n))
        dark[:, : n // 2] = 1.0  # left half dark
        pts = _hilbert_adaptive(dark, 1, 5)
        left = sum(1 for x, _ in pts if x < 0.5)
        assert left > 0.9 * len(pts)
        # Consecutive points never jump more than one coarse cell (level 1 = half the square).
        assert all(math.dist(a, b) <= 0.5 + 1e-9 for a, b in zip(pts, pts[1:]))


class TestGenerator:
    def setup_method(self):
        self.gen = SpaceFillingCurveGenerator()
        self.canvas = make_canvas()

    def test_registration_and_shared_params(self):
        from plottter.generators import GENERATORS
        from plottter.generators.base import BoolParam

        assert "Space-Filling Curve" in GENERATORS
        assert self.gen.category == "image"
        names = {p.name: p for p in self.gen.get_parameters()}
        for n in ("invert", "brightness", "contrast", "blur_radius", "x_offset_mm", "y_offset_mm"):
            assert n in names
        assert isinstance(names["invert"], BoolParam)

    def test_no_image_returns_empty(self):
        assert self.gen.generate(defaults(self.gen), self.canvas) == []

    def test_single_path_within_bounds(self):
        img = solid(60)
        paths = self.gen.generate(defaults(self.gen, _source_image=img, max_depth=5), self.canvas)
        assert len(paths) == 1 and len(paths[0]) > 16
        assert within_bounds(paths, self.canvas)

    def test_darker_image_gives_more_detail(self):
        light = self.gen.generate(defaults(self.gen, _source_image=solid(230), max_depth=6), self.canvas)
        dark = self.gen.generate(defaults(self.gen, _source_image=solid(20), max_depth=6), self.canvas)
        assert len(dark[0]) > 4 * len(light[0])

    def test_white_image_is_coarse_curve(self):
        paths = self.gen.generate(
            defaults(self.gen, _source_image=solid(255), min_depth=2, max_depth=6, smooth_iterations=0),
            self.canvas,
        )
        assert len(paths[0]) == 16

    def test_wobble_longer_when_dark(self):
        light = self.gen.generate(defaults(self.gen, mode="Wobble", _source_image=solid(240), max_depth=5), self.canvas)
        dark = self.gen.generate(defaults(self.gen, mode="Wobble", _source_image=solid(10), max_depth=5), self.canvas)
        assert len(light) == len(dark) == 1
        assert path_length(dark[0]) > 1.3 * path_length(light[0])

    def test_all_presets_generate(self):
        img = np.tile(np.linspace(0, 255, 90, dtype=np.uint8), (120, 1))
        for preset in self.gen.get_presets():
            params = defaults(self.gen, _source_image=img)
            params.update(preset.params)
            params["max_depth"] = min(params["max_depth"], 6)
            paths = self.gen.generate(params, self.canvas)
            assert len(paths) == 1 and len(paths[0]) >= 2, preset.name
            assert within_bounds(paths, self.canvas), preset.name

    def test_every_preset_carries_every_parameter(self):
        names = {p.name for p in self.gen.get_parameters()}
        for preset in self.gen.get_presets():
            assert names <= set(preset.params), preset.name

    def test_offsets_shift_output(self):
        base = self.gen.generate(defaults(self.gen, _source_image=solid(100), max_depth=4), self.canvas)
        moved = self.gen.generate(
            defaults(self.gen, _source_image=solid(100), max_depth=4, x_offset_mm=5.0, y_offset_mm=-3.0),
            self.canvas,
        )
        assert moved[0][0][0] == pytest.approx(base[0][0][0] + 5.0)
        assert moved[0][0][1] == pytest.approx(base[0][0][1] - 3.0)

    def test_square_fit_stays_inside_centred_square(self):
        img = solid(50, h=100, w=100)
        paths = self.gen.generate(
            defaults(self.gen, _source_image=img, fit="Square", max_depth=4, image_fit_mode="fill"),
            self.canvas,
        )
        x1, y1, x2, y2 = self.canvas.drawing_area()
        side = min(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        for x, y in paths[0]:
            assert abs(x - cx) <= side / 2 + 1e-6 and abs(y - cy) <= side / 2 + 1e-6
