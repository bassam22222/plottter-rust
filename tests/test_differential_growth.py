"""Differential Growth generator (specs/differential-growth.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plottter.generators.differential_growth import DifferentialGrowthGenerator, _Growth, _seed_points
from plottter.models.canvas import Canvas


def make_canvas() -> Canvas:
    return Canvas.from_preset("A4", margin=10.0)


def within_bounds(paths, canvas, tol=1e-6):
    x1, y1, x2, y2 = canvas.drawing_area()
    return all(x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol for p in paths for x, y in p)


def defaults(gen, **over):
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(over)
    return params


class TestGenerator:
    def setup_method(self):
        self.gen = DifferentialGrowthGenerator()
        self.canvas = make_canvas()

    def test_registration(self):
        from plottter.generators import GENERATORS

        assert "Differential Growth" in GENERATORS
        assert self.gen.category == "math"
        assert self.gen.uses_source_image is True

    def test_default_generate_is_one_closed_loop_within_bounds(self):
        paths = self.gen.generate(defaults(self.gen, iterations=60), self.canvas)
        assert len(paths) == 1
        loop = paths[0]
        assert loop[0] == loop[-1]
        assert len(loop) > 60  # it grew
        assert within_bounds(paths, self.canvas)

    def test_all_presets_generate(self):
        for preset in self.gen.get_presets():
            params = defaults(self.gen)
            params.update(preset.params)
            params["iterations"] = 40
            paths = self.gen.generate(params, self.canvas)
            assert paths and all(len(p) >= 2 for p in paths), preset.name
            assert within_bounds(paths, self.canvas), preset.name

    def test_every_preset_carries_every_parameter(self):
        names = {p.name for p in self.gen.get_parameters()}
        for preset in self.gen.get_presets():
            assert names <= set(preset.params), preset.name

    def test_seed_reproducibility(self):
        a = self.gen.generate(defaults(self.gen, iterations=50, seed=7), self.canvas)
        b = self.gen.generate(defaults(self.gen, iterations=50, seed=7), self.canvas)
        c = self.gen.generate(defaults(self.gen, iterations=50, seed=8), self.canvas)
        assert a == b
        assert a != c

    def test_line_seed_stays_open(self):
        paths = self.gen.generate(defaults(self.gen, seed_shape="Line", iterations=50), self.canvas)
        assert len(paths) == 1
        assert paths[0][0] != paths[0][-1]

    def test_growth_rate_zero_only_relaxes(self):
        n0 = 40
        params = defaults(self.gen, seed_nodes=n0, growth_rate=0.0, iterations=80, jitter_mm=0.0)
        paths = self.gen.generate(params, self.canvas)
        # No growth injection; only edge-length splits/prunes, which keep the
        # node count near the seed's (circle of radius 15 with 40 nodes has
        # ~2.4 mm edges, just over the 2 mm spacing -> a few splits).
        assert n0 <= len(paths[0]) - 1 <= 2 * n0
        grown = self.gen.generate(defaults(self.gen, seed_nodes=n0, growth_rate=0.05, iterations=80), self.canvas)
        assert len(grown[0]) > 2 * n0

    def test_max_nodes_caps_growth(self):
        params = defaults(self.gen, growth_rate=0.3, iterations=200, max_nodes=300)
        paths = self.gen.generate(params, self.canvas)
        assert len(paths[0]) - 1 <= 300

    def test_record_every_yields_history_rings(self):
        params = defaults(self.gen, iterations=100, record_every=25)
        paths = self.gen.generate(params, self.canvas)
        # 25, 50, 75 recorded + final
        assert len(paths) == 4
        assert all(p[0] == p[-1] for p in paths)

    def test_circle_bounds_confine_growth(self):
        params = defaults(self.gen, bounds="Circle", bounds_radius_mm=30.0, iterations=150, growth_rate=0.05)
        paths = self.gen.generate(params, self.canvas)
        x1, y1, x2, y2 = self.canvas.drawing_area()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        assert all(math.hypot(x - cx, y - cy) <= 30.0 + 1e-6 for x, y in paths[0])

    def test_cancellation_returns_early(self):
        calls = {"n": 0}

        def cancelled():
            calls["n"] += 1
            return calls["n"] > 5

        paths = self.gen.generate(defaults(self.gen, iterations=500), self.canvas, cancelled_callback=cancelled)
        assert len(paths) == 1 and calls["n"] <= 7

    def test_progress_reaches_100(self):
        seen = []
        self.gen.generate(defaults(self.gen, iterations=50), self.canvas, progress_callback=seen.append)
        assert seen[-1] == 100 and seen == sorted(seen)

    def test_image_darkness_grows_into_the_dark_half(self):
        # Left half black, right half white; the loop sits in the middle.
        img = np.full((200, 300), 255, dtype=np.uint8)
        img[:, :150] = 0
        params = defaults(
            self.gen, growth_scheme="Image Darkness", growth_rate=0.15, iterations=150,
            seed_radius_mm=8.0, _source_image=img, image_fit_mode="fill",
        )
        paths = self.gen.generate(params, self.canvas)
        x1, _, x2, _ = self.canvas.drawing_area()
        mid = (x1 + x2) / 2
        pts = paths[0]
        left = sum(1 for x, _ in pts if x < mid)
        assert left > 0.7 * len(pts)

    def test_image_scheme_without_image_falls_back_to_uniform(self):
        a = self.gen.generate(defaults(self.gen, growth_scheme="Image Darkness", iterations=40), self.canvas)
        b = self.gen.generate(defaults(self.gen, growth_scheme="Uniform", iterations=40), self.canvas)
        assert a == b


class TestSimulation:
    def test_seed_shapes(self):
        pts, closed = _seed_points("Circle", 0.0, 0.0, 10.0, 12)
        assert closed and pts.shape == (12, 2)
        assert np.allclose(np.linalg.norm(pts, axis=1), 10.0)
        pts, closed = _seed_points("Square", 0.0, 0.0, 10.0, 8)
        assert closed and np.all(np.abs(pts).max(axis=1) == pytest.approx(10.0))
        pts, closed = _seed_points("Line", 0.0, 0.0, 10.0, 5)
        assert not closed and pts[0][0] == -10.0 and pts[-1][0] == 10.0

    def _sim(self, pts, closed, **over):
        kw = dict(
            spacing=2.0, repulsion_radius=6.0, attraction=0.2, repulsion=0.5, alignment=0.3,
            max_step=0.5, jitter=0.0, growth_rate=0.0, max_nodes=10000,
            rng=np.random.default_rng(0), bounds=None,
        )
        kw.update(over)
        return _Growth(pts, closed, **kw)

    def test_split_inserts_midpoints_of_long_edges(self):
        pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        sim = self._sim(pts, True)
        sim._split_and_grow()
        assert len(sim.pts) == 8
        assert [5.0, 0.0] in sim.pts.tolist() and [0.0, 5.0] in sim.pts.tolist()

    def test_prune_removes_crowded_nodes_but_never_adjacent_pairs(self):
        pts = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [5.0, 0.0], [5.0, 5.0]])
        sim = self._sim(pts, True)
        sim._prune()
        assert 3 <= len(sim.pts) < 6

    def test_repulsion_pushes_close_strands_apart(self):
        # Two parallel strands 1 mm apart: after a step they are farther apart.
        top = [(x, 0.0) for x in np.linspace(0, 20, 11)]
        bottom = [(x, 1.0) for x in np.linspace(20, 0, 11)]
        pts = np.array(top + bottom)
        sim = self._sim(pts, False, attraction=0.0, alignment=0.0)
        sim.step()
        ys = sim.pts[:, 1]
        assert ys[:11].mean() < 0.0 and ys[11:].mean() > 1.0

    def test_curvature_is_zero_on_straight_and_high_at_corners(self):
        pts = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [10.0, 5.0]])
        sim = self._sim(pts, False)
        c = sim._curvature()
        assert c[1] == pytest.approx(0.0)
        assert c[2] == pytest.approx(1.0)
