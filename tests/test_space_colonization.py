"""Space Colonization generator (specs/space-colonization.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plottter.generators.space_colonization import SpaceColonizationGenerator, Tree, grow
from plottter.models.canvas import Canvas


def make_canvas() -> Canvas:
    return Canvas.from_preset("A4", margin=10.0)


def within_bounds(paths, canvas, tol=1e-6):
    x1, y1, x2, y2 = canvas.drawing_area()
    return all(x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol for p in paths for x, y in p)


def defaults(gen, **over):
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(attractors=400)
    params.update(over)
    return params


class TestTree:
    def test_branches_and_widths(self):
        t = Tree([(0.0, 0.0)])
        a = t.add(0.0, -1.0, 0)
        b = t.add(0.0, -2.0, a)
        c = t.add(-1.0, -3.0, b)  # fork at b
        d = t.add(1.0, -3.0, b)
        e = t.add(1.0, -4.0, d)
        chains = t.branches()
        # Trunk root..b, then two branches each starting at the fork b.
        assert [0, a, b] in chains
        assert [b, c] in chains and [b, d, e] in chains
        w = t.widths(tip=1.0, max_width=10.0)
        assert w[c] == w[e] == 1.0
        assert w[b] == pytest.approx(math.sqrt(2.0))
        assert w[0] == pytest.approx(math.sqrt(2.0))

    def test_grow_reaches_attractors_and_kills_them(self):
        rng = np.random.default_rng(0)
        t = Tree([(0.0, 0.0)])
        attractors = np.column_stack([rng.uniform(-20, 20, 200), rng.uniform(-60, -20, 200)])
        left = grow(t, attractors, segment=2.0, influence=30.0, kill=4.0, rng=rng)
        assert len(t) > 20
        assert len(left) < 200
        # Nodes grew toward the cloud (upward, negative y).
        assert min(t.y) < -40

    def test_unreachable_attractors_stop_immediately(self):
        rng = np.random.default_rng(0)
        t = Tree([(0.0, 0.0)])
        left = grow(t, np.array([[500.0, 500.0]]), segment=2.0, influence=10.0, kill=4.0, rng=rng)
        assert len(t) == 1 and len(left) == 1


class TestGenerator:
    def setup_method(self):
        self.gen = SpaceColonizationGenerator()
        self.canvas = make_canvas()

    def test_registration(self):
        from plottter.generators import GENERATORS

        assert "Space Colonization" in GENERATORS and self.gen.category == "math"

    def test_default_tree_grows_up_from_the_bottom(self):
        paths = self.gen.generate(defaults(self.gen), self.canvas)
        assert len(paths) > 5 and within_bounds(paths, self.canvas)
        x1, y1, x2, y2 = self.canvas.drawing_area()
        ys = [y for p in paths for _, y in p]
        assert max(ys) > y2 - 0.1 * (y2 - y1)  # trunk starts near the bottom
        assert min(ys) < y1 + 0.5 * (y2 - y1)  # crown reaches the upper half

    def test_branches_connect(self):
        """Every non-root branch starts at a point that lies on another branch."""
        paths = self.gen.generate(defaults(self.gen, smooth_iterations=0), self.canvas)
        all_pts = {pt for p in paths for pt in p}
        starts = [p[0] for p in paths]
        root_hits = 0
        for s in starts:
            on_other = sum(1 for p in paths if s in p) >= 2
            if not on_other:
                root_hits += 1
        assert root_hits <= 1  # only the trunk's start is on no other branch
        assert len(all_pts) > 50

    def test_max_nodes_cap(self):
        paths = self.gen.generate(defaults(self.gen, max_nodes=250, smooth_iterations=0), self.canvas)
        assert sum(len(p) for p in paths) <= 250 * 2  # each node appears in at most two chains

    def test_image_region_grows_into_dark_half(self):
        img = np.full((200, 140), 255, dtype=np.uint8)
        img[:, :70] = 0  # left half dark
        params = defaults(self.gen, region="Image Darkness", _source_image=img, image_fit_mode="fill",
                          root_position="Centre", attractors=800, tropism=0.0)
        paths = self.gen.generate(params, self.canvas)
        x1, _, x2, _ = self.canvas.drawing_area()
        mid = (x1 + x2) / 2
        xs = [x for p in paths for x, _ in p]
        assert sum(1 for x in xs if x < mid) > 0.8 * len(xs)

    def test_thickness_adds_strokes(self):
        thin = self.gen.generate(defaults(self.gen, thickness=False), self.canvas)
        thick = self.gen.generate(defaults(self.gen, thickness=True, max_width_mm=6.0, stroke_spacing_mm=0.5), self.canvas)
        assert len(thick) > len(thin)

    def test_all_presets_generate(self):
        img = np.tile(np.linspace(0, 255, 60, dtype=np.uint8), (40, 1))
        for preset in self.gen.get_presets():
            params = defaults(self.gen, _source_image=img)
            params.update(preset.params)
            params["attractors"] = min(params["attractors"], 500)
            paths = self.gen.generate(params, self.canvas)
            assert paths and within_bounds(paths, self.canvas), preset.name

    def test_every_preset_carries_every_parameter(self):
        names = {p.name for p in self.gen.get_parameters()}
        for preset in self.gen.get_presets():
            assert names <= set(preset.params), preset.name

    def test_seed_reproducibility(self):
        a = self.gen.generate(defaults(self.gen, seed=2), self.canvas)
        b = self.gen.generate(defaults(self.gen, seed=2), self.canvas)
        c = self.gen.generate(defaults(self.gen, seed=3), self.canvas)
        assert a == b and a != c

    def test_cancellation(self):
        assert self.gen.generate(defaults(self.gen), self.canvas, cancelled_callback=lambda: True) == []
