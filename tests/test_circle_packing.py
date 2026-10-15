"""Circle Packing generator (specs/circle-packing.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plottter.generators.circle_packing import CirclePackingGenerator, _Packer
from plottter.models.canvas import Canvas


def make_canvas() -> Canvas:
    return Canvas.from_preset("A4", margin=10.0)


def solid(v: int, h: int = 120, w: int = 90) -> np.ndarray:
    return np.full((h, w), v, dtype=np.uint8)


def defaults(gen, **over):
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(over)
    return params


def circles_of(paths):
    """Recover (cx, cy, r) from outline polylines (closed polygons)."""
    out = []
    for p in paths:
        xs = [x for x, _ in p]
        ys = [y for _, y in p]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        out.append((cx, cy, (max(xs) - min(xs)) / 2))
    return out


class TestPacker:
    def test_rejects_overlap_and_shrinks_to_fit(self):
        p = _Packer((0.0, 0.0, 100.0, 100.0), gap=1.0, r_min=1.0)
        assert p.allowed_radius(50.0, 50.0, 10.0) == 10.0
        p.add(50.0, 50.0, 10.0)
        # 15 mm away: 15 - 10 - 1 = 4 mm allowed.
        assert p.allowed_radius(65.0, 50.0, 10.0) == pytest.approx(4.0)
        # Inside the existing circle: nothing fits.
        assert p.allowed_radius(52.0, 50.0, 10.0) == 0.0
        # Near the edge: limited by the rect.
        assert p.allowed_radius(3.0, 50.0, 10.0) == pytest.approx(3.0)

    def test_tree_and_brute_force_agree_after_many_insertions(self):
        rng = np.random.default_rng(0)
        p = _Packer((0.0, 0.0, 200.0, 200.0), gap=0.2, r_min=0.5)
        for x, y in rng.uniform(0, 200, (600, 2)):
            r = p.allowed_radius(float(x), float(y), 4.0)
            if r > 0:
                p.add(float(x), float(y), r)
        c = np.asarray(p.centres)
        r = np.asarray(p.radii)
        d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        need = r[:, None] + r[None, :] + 0.2
        np.fill_diagonal(d, np.inf)
        assert np.all(d >= need - 1e-6)


class TestGenerator:
    def setup_method(self):
        self.gen = CirclePackingGenerator()
        self.canvas = make_canvas()

    def test_registration_and_shared_params(self):
        from plottter.generators import GENERATORS

        assert "Circle Packing" in GENERATORS and self.gen.category == "image"
        names = {p.name for p in self.gen.get_parameters()}
        assert {"invert", "brightness", "contrast", "blur_radius", "x_offset_mm", "y_offset_mm"} <= names

    def test_image_mode_without_image_is_empty(self):
        assert self.gen.generate(defaults(self.gen), self.canvas) == []

    def test_abstract_needs_no_image_and_never_overlaps(self):
        paths = self.gen.generate(defaults(self.gen, mode="Abstract Packing", max_circles=400, r_max_mm=15.0), self.canvas)
        cs = circles_of(paths)
        assert 50 < len(cs) <= 400
        x1, y1, x2, y2 = self.canvas.drawing_area()
        for cx, cy, r in cs:
            assert x1 - 1e-6 <= cx - r and cx + r <= x2 + 1e-6 and y1 - 1e-6 <= cy - r and cy + r <= y2 + 1e-6
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = cs[i], cs[j]
                assert math.hypot(a[0] - b[0], a[1] - b[1]) >= a[2] + b[2] + 0.3 - 1e-3

    def test_density_mode_dark_image_has_more_circles(self):
        light = self.gen.generate(defaults(self.gen, _source_image=solid(200), max_circles=20000), self.canvas)
        dark = self.gen.generate(defaults(self.gen, _source_image=solid(40), max_circles=20000), self.canvas)
        assert len(dark) > 2 * len(light)

    def test_white_image_gives_nothing(self):
        assert self.gen.generate(defaults(self.gen, _source_image=solid(255)), self.canvas) == []

    def test_size_mode_dark_image_has_bigger_circles(self):
        light = circles_of(self.gen.generate(defaults(self.gen, tone_mode="Size", _source_image=solid(200), max_circles=500), self.canvas))
        dark = circles_of(self.gen.generate(defaults(self.gen, tone_mode="Size", _source_image=solid(30), max_circles=500), self.canvas))
        assert np.mean([r for _, _, r in dark]) > 2 * np.mean([r for _, _, r in light])

    def test_max_circles_respected(self):
        paths = self.gen.generate(defaults(self.gen, _source_image=solid(60), max_circles=150), self.canvas)
        assert len(paths) == 150

    def test_styles(self):
        p = defaults(self.gen, _source_image=solid(60), max_circles=50, r_min_mm=2.0, r_max_mm=4.0)
        outline = self.gen.generate(dict(p, style="Outline"), self.canvas)
        disc = self.gen.generate(dict(p, style="Spiral Disc"), self.canvas)
        conc = self.gen.generate(dict(p, style="Concentric", ring_spacing_mm=0.5), self.canvas)
        assert len(outline) == len(disc) == 50
        assert len(conc) > 100  # several rings per circle
        assert all(len(d) > 30 for d in disc)  # spiral + rim

    def test_all_presets_generate(self):
        img = np.tile(np.linspace(0, 255, 90, dtype=np.uint8), (120, 1))
        for preset in self.gen.get_presets():
            params = defaults(self.gen, _source_image=img)
            params.update(preset.params)
            params["max_circles"] = 300
            paths = self.gen.generate(params, self.canvas)
            assert paths and all(len(p) >= 2 for p in paths), preset.name

    def test_every_preset_carries_every_parameter(self):
        names = {p.name for p in self.gen.get_parameters()}
        for preset in self.gen.get_presets():
            assert names <= set(preset.params), preset.name

    def test_seed_reproducibility_and_offsets(self):
        a = self.gen.generate(defaults(self.gen, _source_image=solid(80), max_circles=200, seed=5), self.canvas)
        b = self.gen.generate(defaults(self.gen, _source_image=solid(80), max_circles=200, seed=5), self.canvas)
        c = self.gen.generate(defaults(self.gen, _source_image=solid(80), max_circles=200, seed=6), self.canvas)
        assert a == b and a != c
        moved = self.gen.generate(defaults(self.gen, _source_image=solid(80), max_circles=200, seed=5, x_offset_mm=4.0), self.canvas)
        assert moved[0][0][0] == pytest.approx(a[0][0][0] + 4.0)

    def test_cancellation(self):
        paths = self.gen.generate(defaults(self.gen, _source_image=solid(60)), self.canvas, cancelled_callback=lambda: True)
        assert paths == []
