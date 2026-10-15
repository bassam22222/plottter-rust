"""Tests for processing/fill.py — closed-path detection, even-odd nesting,
the fill-style dispatcher and the layer-level ``fill_closed_paths``.

The per-style algorithms have their own tests (hatch / concentric in
test_image_generators.py and test_subpixel_contour.py, adaptive in
test_contour_adaptive_fill.py).
"""

from __future__ import annotations

import math

import pytest
from shapely.geometry import LineString, Polygon

from plottter.processing.fill import (
    FILL_STYLES,
    fill_closed_paths,
    fill_polygon,
    group_closed_rings,
    split_closed_paths,
)


def _sq(x0, y0, x1, y1):
    """Closed axis-aligned rectangle."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _bounds(ring):
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return (min(xs), min(ys), max(xs), max(ys))


def _total_len(lines):
    return sum(
        math.dist(line[i], line[i + 1]) for line in lines for i in range(len(line) - 1)
    )


def _points_strictly_inside(lines, x0, y0, x1, y1):
    return [
        (x, y) for line in lines for x, y in line if x0 < x < x1 and y0 < y < y1
    ]


# ---------------------------------------------------------------------------
# split_closed_paths
# ---------------------------------------------------------------------------


class TestSplitClosedPaths:
    def test_exactly_closed(self):
        closed, open_ = split_closed_paths([_sq(0, 0, 10, 10)])
        assert len(closed) == 1 and open_ == []

    def test_closed_within_tolerance(self):
        ring = _sq(0, 0, 10, 10)[:-1] + [(0.03, 0.0)]
        closed, _ = split_closed_paths([ring], close_tol_mm=0.05)
        assert len(closed) == 1
        _, open_ = split_closed_paths([ring], close_tol_mm=0.01)
        assert len(open_) == 1

    def test_open_and_two_point_paths(self):
        line = [(0, 0), (10, 0), (10, 10)]
        two = [(0, 0), (0, 0)]
        closed, open_ = split_closed_paths([line, two])
        assert closed == [] and open_ == [line, two]

    def test_order_preserved_and_paths_untouched(self):
        a, b, c = _sq(0, 0, 1, 1), [(0, 0), (5, 5)], _sq(2, 2, 3, 3)
        closed, open_ = split_closed_paths([a, b, c])
        assert closed[0] is a and closed[1] is c and open_[0] is b


# ---------------------------------------------------------------------------
# group_closed_rings — even-odd nesting
# ---------------------------------------------------------------------------


class TestGroupClosedRings:
    def test_empty(self):
        assert group_closed_rings([]) == []

    def test_single_ring_is_outer(self):
        groups = group_closed_rings([_sq(0, 0, 10, 10)])
        assert len(groups) == 1
        outer, holes = groups[0]
        assert _bounds(outer) == (0, 0, 10, 10) and holes == []

    def test_inner_ring_is_hole(self):
        groups = group_closed_rings([_sq(0, 0, 10, 10), _sq(3, 3, 7, 7)])
        assert len(groups) == 1
        assert len(groups[0][1]) == 1

    def test_two_separate_outers(self):
        groups = group_closed_rings([_sq(0, 0, 5, 5), _sq(10, 0, 15, 5)])
        assert len(groups) == 2
        assert all(holes == [] for _, holes in groups)

    def test_b_like_two_counters(self):
        groups = group_closed_rings(
            [_sq(0, 0, 10, 20), _sq(1, 1, 9, 9), _sq(1, 11, 9, 19)]
        )
        assert len(groups) == 1 and len(groups[0][1]) == 2

    def test_order_does_not_matter(self):
        outer, inner = _sq(0, 0, 10, 10), _sq(3, 3, 7, 7)
        for rings in ([outer, inner], [inner, outer]):
            groups = group_closed_rings(rings)
            assert len(groups) == 1 and len(groups[0][1]) == 1
            assert _bounds(groups[0][0]) == (0, 0, 10, 10)

    def test_island_inside_hole_is_outer_again(self):
        """Depth 0 outer, depth 1 hole, depth 2 island → two filled shapes."""
        groups = group_closed_rings(
            [_sq(0, 0, 30, 30), _sq(5, 5, 25, 25), _sq(10, 10, 20, 20)]
        )
        assert len(groups) == 2
        by_size = sorted(groups, key=lambda g: Polygon(g[0]).area, reverse=True)
        assert len(by_size[0][1]) == 1  # big ring has the hole
        assert by_size[1][1] == []  # island has none

    def test_concave_ring_centroid_outside(self):
        """A 'C' whose centroid falls in its own mouth must not become a hole
        of the small square sitting in that mouth (and vice versa)."""
        c_shape = [(0, 0), (10, 0), (10, 2), (2, 2), (2, 8), (10, 8), (10, 10), (0, 10), (0, 0)]
        mouth = _sq(4, 4, 6, 6)
        groups = group_closed_rings([c_shape, mouth])
        assert len(groups) == 2
        assert all(holes == [] for _, holes in groups)

    def test_self_intersecting_bowtie_becomes_two_outers(self):
        bowtie = [(0, 0), (10, 10), (10, 0), (0, 10), (0, 0)]
        groups = group_closed_rings([bowtie])
        assert len(groups) == 2
        assert all(holes == [] for _, holes in groups)

    def test_duplicated_outline_counts_once(self):
        """A shape drawn twice must not cancel itself as outer + hole."""
        ring = _sq(0, 0, 10, 10)
        shifted_start = [(10, 0), (10, 10), (0, 10), (0, 0), (10, 0)]
        groups = group_closed_rings([ring, shifted_start])
        assert len(groups) == 1 and groups[0][1] == []

    def test_duplicate_outer_with_hole_listed_first(self):
        """The hole must not count both copies of a doubled outline."""
        hole = _sq(3, 3, 7, 7)
        groups = group_closed_rings([hole, _sq(0, 0, 10, 10), _sq(0, 0, 10, 10)])
        assert len(groups) == 1 and len(groups[0][1]) == 1

    def test_open_ring_input_is_closed_on_output(self):
        groups = group_closed_rings([_sq(0, 0, 10, 10)[:-1]])
        outer = groups[0][0]
        assert outer[0] == outer[-1]

    def test_specks_dropped(self):
        assert group_closed_rings([_sq(0, 0, 1e-4, 1e-4)]) == []


# ---------------------------------------------------------------------------
# fill_polygon — style dispatcher
# ---------------------------------------------------------------------------


class TestFillPolygon:
    @pytest.mark.parametrize("style", FILL_STYLES)
    def test_every_style_fills_inside_only(self, style):
        outer = _sq(0, 0, 20, 10)
        lines = fill_polygon(outer, [], style, 1.0, 30.0, rings=1)
        assert lines
        region = Polygon(outer).buffer(1e-6)
        assert all(region.covers(LineString(l)) for l in lines if len(l) >= 2)

    @pytest.mark.parametrize("style", FILL_STYLES)
    def test_every_style_respects_hole(self, style):
        lines = fill_polygon(_sq(0, 0, 20, 20), [_sq(5, 5, 15, 15)], style, 1.0, 0.0)
        assert lines
        assert _points_strictly_inside(lines, 5.0, 5.0, 15.0, 15.0) == []

    def test_hole_reduces_fill_length(self):
        outer, inner = _sq(0, 0, 10, 10), _sq(3, 3, 7, 7)
        no_hole = fill_polygon(outer, [], "Hatching", 0.5, 0.0)
        with_hole = fill_polygon(outer, [inner], "Hatching", 0.5, 0.0)
        assert _total_len(with_hole) < _total_len(no_hole)

    def test_solid_ignores_angle(self):
        outer = _sq(0, 0, 20, 10)
        assert fill_polygon(outer, [], "Solid", 1.0, 0.0) == fill_polygon(
            outer, [], "Solid", 1.0, 60.0
        )

    def test_cross_hatch_is_two_passes(self):
        outer = _sq(0, 0, 20, 20)
        one = fill_polygon(outer, [], "Hatching", 1.0, 0.0)
        cross = fill_polygon(outer, [], "Cross-hatch", 1.0, 0.0)
        assert len(cross) == 2 * len(one)

    def test_unknown_style_raises(self):
        with pytest.raises(ValueError):
            fill_polygon(_sq(0, 0, 10, 10), [], "Plaid", 1.0)


# ---------------------------------------------------------------------------
# fill_closed_paths — layer level
# ---------------------------------------------------------------------------


class TestFillClosedPaths:
    def test_open_paths_produce_no_fill(self):
        assert fill_closed_paths([[(0, 0), (10, 0), (10, 10)]], "Hatching", 1.0) == []

    def test_returns_fill_lines_only(self):
        ring = _sq(0, 0, 10, 10)
        lines = fill_closed_paths([ring], "Hatching", 1.0, 0.0)
        assert lines and ring not in lines

    def test_b_glyph_counters_stay_empty(self):
        paths = [_sq(0, 0, 10, 20), _sq(2, 2, 8, 8), _sq(2, 12, 8, 18)]
        lines = fill_closed_paths(paths, "Solid (Adaptive)", 0.5, 45.0, rings=1)
        assert lines
        assert _points_strictly_inside(lines, 2.0, 2.0, 8.0, 8.0) == []
        assert _points_strictly_inside(lines, 2.0, 12.0, 8.0, 18.0) == []

    def test_near_closed_ring_is_filled(self):
        ring = _sq(0, 0, 10, 10)[:-1] + [(0.0, 0.02)]
        assert fill_closed_paths([ring], "Hatching", 1.0, close_tol_mm=0.05)

    def test_unknown_style_raises(self):
        with pytest.raises(ValueError):
            fill_closed_paths([_sq(0, 0, 10, 10)], "Plaid", 1.0)

    def test_progress_reaches_100(self):
        seen: list[int] = []
        fill_closed_paths(
            [_sq(0, 0, 5, 5), _sq(10, 0, 15, 5)], "Hatching", 1.0,
            progress_callback=seen.append,
        )
        assert seen and seen[-1] == 100

    def test_cancel_stops_early(self):
        shapes = [_sq(i * 10, 0, i * 10 + 5, 5) for i in range(5)]
        calls = {"n": 0}

        def cancelled() -> bool:
            calls["n"] += 1
            return calls["n"] > 1  # allow the first shape only

        partial = fill_closed_paths(shapes, "Hatching", 1.0, 0.0, cancelled=cancelled)
        full = fill_closed_paths(shapes, "Hatching", 1.0, 0.0)
        assert 0 < len(partial) < len(full)


# ---------------------------------------------------------------------------
# Regressions found while validating Fill Closed Paths (2026-10-15)
# ---------------------------------------------------------------------------


def _chords(outer, holes, lines, spacing, angle, rings):
    """Off-angle segments whose midpoint is far from the shape's edge — a
    straight line cutting across the fill instead of following an edge."""
    from shapely.geometry import Point

    boundary = Polygon(outer, holes).boundary
    found = []
    for line in lines:
        for a, b in zip(line, line[1:]):
            if math.dist(a, b) <= 1.5 * spacing:
                continue
            ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
            off = abs(ang - angle % 180.0)
            if min(off, 180.0 - off) <= 5.0:
                continue  # a fill row
            mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if boundary.distance(mid) > (rings + 1) * spacing:
                found.append((a, b))
    return found


class TestConcentricHoles:
    def test_rings_follow_the_hole_too(self):
        """A frame's concentric fill has rings around the hole, one spacing
        out from it, not only inward copies of the outer edge."""
        outer, hole = _sq(0, 0, 70, 50), _sq(12, 10, 58, 40)
        rings = fill_polygon(outer, [hole], "Concentric", 1.0)
        first_round_hole = [r for r in rings if _bounds(r) == pytest.approx((11, 9, 59, 41), abs=0.05)]
        assert first_round_hole, "expected a ring 1 spacing outside the hole"

    def test_letter_counter_gets_rings(self):
        """An 'o'-like ring: rings both inside the outer edge and around the
        counter, so both edges of the stroke are traced."""
        outer, counter = _sq(0, 0, 20, 20), _sq(6, 6, 14, 14)
        rings = fill_polygon(outer, [counter], "Concentric", 1.0)
        around_counter = [r for r in rings if _bounds(r)[0] > 4.5 and _bounds(r)[2] < 15.5]
        assert around_counter
        assert _points_strictly_inside(rings, 6.0, 6.0, 14.0, 14.0) == []


class TestAdaptiveNoChords:
    @pytest.mark.parametrize("rings", [0, 1, 2])
    @pytest.mark.parametrize("angle", [0.0, 45.0, 30.0])
    def test_frame_with_hole_has_no_cross_fill_chords(self, rings, angle):
        """Zigzag row connectors may follow an edge but must not cut across
        the band of a frame from the hole's corner to the far side."""
        outer, hole = _sq(0, 0, 70, 50), _sq(12, 10, 58, 40)
        lines = fill_polygon(outer, [hole], "Solid (Adaptive)", 1.0, angle, rings)
        assert _chords(outer, [hole], lines, 1.0, angle, rings) == []

    def test_notched_shape_has_no_cross_fill_chords(self):
        """A U shape: rows on either side of the notch must not be joined by a
        line across the notch's open end region inside the ink."""
        u = [(0, 0), (40, 0), (40, 40), (28, 40), (28, 12), (12, 12), (12, 40), (0, 40), (0, 0)]
        lines = fill_polygon(u, [], "Solid (Adaptive)", 1.0, 45.0, 1)
        assert _chords(u, [], lines, 1.0, 45.0, 1) == []

    @pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 90.0])
    def test_plain_rectangle_core_is_still_one_zigzag(self, angle):
        """Edge-following connectors still chain a simple block's rows into
        one continuous zigzag."""
        from plottter.processing.fill import _zigzag_fill

        block = Polygon(_sq(0, 0, 40, 20))
        assert len(_zigzag_fill(block.buffer(-0.5), block, 0.5, angle)) == 1
