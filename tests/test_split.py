"""Tests for :func:`plottter.processing.split.split_paths_by_mask`."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from plottter.processing.split import split_paths_by_mask

PX = 5  # mask pixels per mm, as in Mask Paint
SIZE_MM = 100


def _mask(*rects: tuple[float, float, float, float]) -> np.ndarray:
    """A 100 × 100 mm mask painted inside each (x0, y0, x1, y1) mm rectangle."""
    mask = np.zeros((SIZE_MM * PX, SIZE_MM * PX), dtype=np.float32)
    for x0, y0, x1, y1 in rects:
        mask[int(y0 * PX):int(y1 * PX), int(x0 * PX):int(x1 * PX)] = 1.0
    return mask


def _split(paths, mask, **kw):
    return split_paths_by_mask(paths, mask, PX, **kw)


def _length(paths) -> float:
    return sum(math.dist(a, b) for p in paths for a, b in zip(p, p[1:]))


def test_path_that_never_crosses_comes_back_unchanged():
    path = [(10.0, 10.0), (12.5, 11.0), (20.0, 15.0)]
    inside, outside = _split([path], _mask((50, 50, 90, 90)))
    assert inside == []
    assert outside == [path]

    inside, outside = _split([path], _mask((0, 0, 100, 100)))
    assert inside == [path]
    assert outside == []


def test_crossing_is_on_the_mask_edge_and_shared_by_both_sides():
    inside, outside = _split([[(10.0, 50.0), (90.0, 50.0)]], _mask((40, 40, 60, 60)))

    assert len(inside) == 1
    assert len(outside) == 2
    (enter, leave), = inside
    assert enter == pytest.approx((40.0, 50.0), abs=1e-3)
    assert leave == pytest.approx((60.0, 50.0), abs=1e-3)
    # No gap: each outside piece ends exactly where the inside piece starts.
    assert outside[0] == [(10.0, 50.0), enter]
    assert outside[1] == [leave, (90.0, 50.0)]


def test_keeps_original_vertices_and_adds_only_the_crossings():
    """The old clip replaced vertices with a point every 0.2 mm (13× more
    points on a real layer). A split adds one point per side per crossing."""
    curve = [(5.0 + i * 0.9, 50.0 + 20.0 * math.sin(i / 8.0)) for i in range(100)]
    inside, outside = _split([curve], _mask((30.5, 0, 50.5, 100)))  # edges 30.4 / 50.4: not on a vertex

    pieces = inside + outside
    crossings = len(pieces) - 1
    assert crossings == 2
    assert sum(len(p) for p in pieces) == len(curve) + 2 * crossings
    originals = set(curve)
    kept = {pt for p in pieces for pt in p}
    assert originals <= kept


def test_split_preserves_total_length():
    rng = random.Random(7)
    paths = [
        [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(rng.randint(2, 12))]
        for _ in range(200)
    ]
    mask = _mask((10, 10, 45, 70), (60, 30, 95, 95))
    inside, outside = _split(paths, mask, min_piece_mm=0)
    assert _length(inside) + _length(outside) == pytest.approx(_length(paths), rel=1e-9)


def test_pieces_alternate_sides_and_meet_end_to_start():
    mask = _mask((20, 0, 30, 100), (60, 0, 70, 100))
    inside, outside = _split([[(0.0, 50.0), (100.0, 50.0)]], mask)
    assert [p[0][0] for p in inside] == pytest.approx([20.0, 60.0], abs=1e-3)
    assert [p[0][0] for p in outside] == pytest.approx([0.0, 30.0, 70.0], abs=1e-3)
    assert outside[1][0] == inside[0][-1]
    assert inside[1][0] == outside[1][-1]


def test_closed_ring_rejoins_across_its_start_point():
    """A ring starting inside the mask, leaving and coming back, is one
    inside piece — not two meeting at the start point."""
    ring = [(30.0, 30.0), (70.0, 30.0), (70.0, 70.0), (30.0, 70.0), (30.0, 30.0)]
    inside, outside = _split([ring], _mask((0, 0, 50, 100)))
    assert len(inside) == 1
    assert len(outside) == 1
    assert inside[0][0] == pytest.approx((50.0, 70.0), abs=1e-3)
    assert inside[0][-1] == pytest.approx((50.0, 30.0), abs=1e-3)
    assert _length(inside) + _length(outside) == pytest.approx(160.0)


def test_short_middle_sliver_stays_with_its_neighbours():
    """A line grazing a mask corner must not leave a pen-down dot in the
    other colour."""
    inside, outside = _split([[(0.0, 50.0), (100.0, 50.0)]], _mask((50, 50, 50.2, 60)))
    assert inside == []
    assert outside == [[(0.0, 50.0), pytest.approx((50.0, 50.0), abs=1e-3),
                        pytest.approx((50.2, 50.0), abs=1e-3), (100.0, 50.0)]]


def test_short_end_sliver_follows_its_neighbour():
    inside, outside = _split([[(39.8, 50.0), (90.0, 50.0)]], _mask((0, 0, 40, 100)))
    assert inside == []
    assert len(outside) == 1


def test_min_piece_zero_keeps_slivers():
    inside, outside = _split(
        [[(0.0, 50.0), (100.0, 50.0)]], _mask((50, 50, 50.2, 60)), min_piece_mm=0
    )
    assert len(inside) == 1
    assert len(outside) == 2


def test_points_off_the_mask_count_as_outside():
    mask = _mask((0, 0, 100, 100))
    inside, outside = _split([[(-10.0, 50.0), (10.0, 50.0)]], mask)
    assert inside[0][0] == pytest.approx((0.0, 50.0), abs=1e-3)
    assert outside == [[(-10.0, 50.0), inside[0][0]]]


def test_feathered_mask_uses_the_half_way_threshold():
    mask = _mask((0, 0, 100, 100)) * 0.4
    inside, outside = _split([[(10.0, 10.0), (20.0, 20.0)]], mask)
    assert inside == []
    assert len(outside) == 1


def test_degenerate_paths_are_dropped():
    inside, outside = _split([[], [(5.0, 5.0)]], _mask((0, 0, 100, 100)))
    assert inside == [] and outside == []
