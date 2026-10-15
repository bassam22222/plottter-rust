"""Tests for processing/knockout.py — coverage regions and trimming."""

from __future__ import annotations

import math
import random
import time

import pytest
from shapely.geometry import Point

from plottter.processing.knockout import COVERAGE_MODELS, coverage_region, trim_paths


def _sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _ends(runs):
    return [(r[0], r[-1]) for r in runs]


# ---------------------------------------------------------------------------
# coverage_region
# ---------------------------------------------------------------------------


class TestCoverageRegion:
    def test_lines_model_is_stroke_footprint(self):
        reg = coverage_region([[(0, 0), (10, 0)]], "Lines", 1.0)
        assert reg.area == pytest.approx(20.0 + math.pi, rel=0.01)

    def test_lines_model_dot_covers_a_disc(self):
        reg = coverage_region([[(5, 5), (5, 5)]], "Lines", 1.0)
        assert reg.area == pytest.approx(math.pi, rel=0.02)
        assert reg.contains(Point(5.5, 5.5))

    def test_shapes_model_fills_interior(self):
        reg = coverage_region([_sq(0, 0, 10, 10)], "Shapes", 0.0)
        assert reg.contains(Point(5, 5)) and reg.area == pytest.approx(100.0)

    def test_shapes_model_keeps_holes_open(self):
        reg = coverage_region([_sq(0, 0, 30, 30), _sq(10, 10, 20, 20)], "Shapes", 1.0)
        assert not reg.contains(Point(15, 15))
        assert reg.contains(Point(5, 5))

    def test_shapes_model_ignores_open_paths(self):
        assert coverage_region([[(0, 0), (10, 0), (10, 10)]], "Shapes", 1.0).is_empty

    def test_lines_model_leaves_interior_of_outline_uncovered(self):
        reg = coverage_region([_sq(0, 0, 30, 30)], "Lines", 1.0)
        assert not reg.contains(Point(15, 15))

    def test_radius_grows_region(self):
        a = coverage_region([_sq(0, 0, 10, 10)], "Shapes", 0.0).area
        b = coverage_region([_sq(0, 0, 10, 10)], "Shapes", 1.0).area
        assert b > a

    def test_empty_and_unknown(self):
        for model in COVERAGE_MODELS:
            assert coverage_region([], model, 1.0).is_empty
        with pytest.raises(ValueError):
            coverage_region([_sq(0, 0, 1, 1)], "Blobs", 1.0)


# ---------------------------------------------------------------------------
# trim_paths
# ---------------------------------------------------------------------------


@pytest.fixture
def square_region():
    """Square 40..60 grown by 1 mm → covers 39..61."""
    return coverage_region([_sq(40, 40, 60, 60)], "Shapes", 1.0)


class TestTrimPaths:
    def test_crossing_line_split_at_region_edge(self, square_region):
        runs = trim_paths([[(0, 50), (100, 50)]], square_region)
        assert _ends(runs) == [((0.0, 50.0), (39.0, 50.0)), ((61.0, 50.0), (100.0, 50.0))]

    def test_mask_keeps_inside_piece(self, square_region):
        runs = trim_paths([[(0, 50), (100, 50)]], square_region, keep="inside")
        assert _ends(runs) == [((39.0, 50.0), (61.0, 50.0))]

    def test_path_wholly_inside_removed(self, square_region):
        assert trim_paths([[(45, 45), (55, 55)]], square_region) == []

    def test_path_wholly_outside_unchanged(self, square_region):
        far = [(0, 0), (10, 0), (10, 10)]
        out = trim_paths([far], square_region)
        assert out == [far] and out[0] is far

    def test_multi_point_path_stays_continuous_outside_region(self, square_region):
        zig = [(0, 50), (20, 45), (30, 55), (100, 50)]
        runs = trim_paths([zig], square_region)
        assert len(runs) == 2
        assert runs[0][:3] == [(0, 50), (20, 45), (30, 55)]

    def test_self_crossing_path_not_split_at_its_own_crossing(self):
        """A figure-8 (crossing itself at (10, 10)) grazed by the region on the
        right keeps one continuous run — an overlay of the whole polyline
        would also cut it at the crossing."""
        fig8 = [(0, 0), (20, 20), (20, 0), (0, 20), (0, 0)]
        region = coverage_region([_sq(18, -5, 30, 25)], "Shapes", 0.0)
        runs = trim_paths([fig8], region)
        assert len(runs) == 1

    def test_closed_ring_cut_once_is_one_run(self):
        """Region cuts the ring away from its start point: the piece before
        and after the start/end point join into one run."""
        ring = _sq(0, 0, 40, 40)  # starts at (0, 0)
        region = coverage_region([_sq(15, 35, 25, 45)], "Shapes", 0.0)  # cuts top edge
        runs = trim_paths([ring], region)
        assert len(runs) == 1
        # The top edge runs right to left, so the joined run picks up at the
        # cut's left side and ends at its right side.
        assert runs[0][0] == (15.0, 40.0) and runs[0][-1] == (25.0, 40.0)

    def test_short_crumbs_dropped(self, square_region):
        graze = [(38.8, 0), (38.8, 39.0), (39.5, 39.5), (38.8, 40.0), (38.8, 100)]
        lengths = [
            sum(math.dist(r[i], r[i + 1]) for i in range(len(r) - 1))
            for r in trim_paths([graze], square_region, min_length_mm=0.3)
        ]
        assert all(L >= 0.3 for L in lengths)

    def test_dots(self, square_region):
        inside, outside = [(50, 50), (50, 50)], [(0, 0), (0, 0)]
        assert trim_paths([inside, outside], square_region) == [outside]
        assert trim_paths([inside, outside], square_region, keep="inside") == [inside]

    def test_empty_region_keeps_everything(self):
        from shapely.geometry import Polygon

        paths = [[(0, 0), (1, 1)], [(2, 2), (3, 3)]]
        assert trim_paths(paths, Polygon()) == paths
        assert trim_paths(paths, Polygon(), keep="inside") == []

    def test_invalid_keep_raises(self, square_region):
        with pytest.raises(ValueError):
            trim_paths([[(0, 0), (1, 1)]], square_region, keep="sideways")

    def test_cancel_returns_partial(self, square_region):
        paths = [[(0, i), (10, i)] for i in range(50)]
        calls = {"n": 0}

        def cancelled():
            calls["n"] += 1
            return calls["n"] > 10

        out = trim_paths(paths, square_region, cancelled=cancelled)
        assert 0 < len(out) < 50

    def test_ink_never_closer_than_radius(self):
        """No trimmed point comes within the spacing of the cover strokes
        (up to the buffer's polygonal approximation of round ends, < 0.2 %)."""
        cover = [[(0, y), (100, y + 30)] for y in range(0, 100, 7)]
        region = coverage_region(cover, "Lines", 0.7)
        target = [[(x, 0), (x + 20, 120)] for x in range(0, 100, 3)]
        from shapely.geometry import MultiLineString

        cover_geom = MultiLineString(cover)
        for run in trim_paths(target, region, min_length_mm=0.0):
            for p in run:
                assert cover_geom.distance(Point(p)) >= 0.7 * 0.998

    def test_performance_10k_segments_dense_cover(self):
        random.seed(1)
        hatch = [[(0, y * 0.5), (297, y * 0.5 + 40)] for y in range(840)]
        segs = []
        for _ in range(10_000):
            x, y = random.uniform(0, 297), random.uniform(0, 420)
            a = random.uniform(0, math.pi)
            segs.append([(x, y), (x + 5 * math.cos(a), y + 5 * math.sin(a))])
        t = time.time()
        trim_paths(segs, coverage_region(hatch, "Lines", 0.3))
        assert time.time() - t < 15.0
