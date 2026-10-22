"""Split paths along the edge of a painted mask.

Used by Mask Paint mode: **Apply to Layer** keeps the inside part, and
**Split to New Layer** keeps both parts, the inside going to a new layer.

Each path is cut where it crosses the mask edge. The result keeps the
original vertices and adds one point per crossing, shared by the pieces on
both sides, so the two halves meet with no gap and no extra points.
"""

from __future__ import annotations

import math

import numpy as np

from plottter.models.path import Polyline

#: A mask pixel counts as inside when its value is above this (feathered
#: masks blend from 0 to 1 at the edge).
MASK_THRESHOLD = 0.5

#: Bisection steps that pin a crossing onto the mask edge. Each halves the
#: error from one sample step (one mask pixel), so 10 gives ~0.2 µm.
_BISECT_STEPS = 10


def split_paths_by_mask(
    paths: list[Polyline],
    mask: np.ndarray,
    px_per_mm: float,
    min_piece_mm: float = 0.5,
) -> tuple[list[Polyline], list[Polyline]]:
    """Cut *paths* at the mask edge into ``(inside, outside)`` pieces.

    *mask* is a 2-D array covering the canvas from (0, 0) at *px_per_mm*;
    anything beyond it counts as outside. A piece shorter than
    *min_piece_mm* that lies between other pieces joins its neighbours'
    side, so a line grazing the edge doesn't leave a pen-down dot in the
    other colour. A closed path whose two ends land on the same side is
    rejoined into one piece there. Paths with fewer than two points are
    dropped.
    """
    inside: list[Polyline] = []
    outside: list[Polyline] = []
    mask_in = np.asarray(mask) > MASK_THRESHOLD
    step_mm = 1.0 / px_per_mm

    for path in paths:
        if len(path) < 2:
            continue
        for piece, is_inside in _split_one(path, mask_in, px_per_mm, step_mm, min_piece_mm):
            (inside if is_inside else outside).append(piece)
    return inside, outside


def _lookup(mask_in: np.ndarray, pts: np.ndarray, px_per_mm: float) -> np.ndarray:
    """Inside flags for an ``(n, 2)`` array of mm points."""
    h, w = mask_in.shape
    px = np.floor(pts[:, 0] * px_per_mm).astype(np.int64)
    py = np.floor(pts[:, 1] * px_per_mm).astype(np.int64)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    flags = np.zeros(len(pts), dtype=bool)
    flags[ok] = mask_in[py[ok], px[ok]]
    return flags


def _split_one(
    path: Polyline,
    mask_in: np.ndarray,
    px_per_mm: float,
    step_mm: float,
    min_piece_mm: float,
) -> list[tuple[Polyline, bool]]:
    pts = np.asarray(path, dtype=np.float64)
    deltas = np.diff(pts, axis=0)
    seg_len = np.hypot(deltas[:, 0], deltas[:, 1])

    # Sample every segment at most one mask pixel apart. Sample m lies on
    # segment seg[m] at parameter t[m]; the last vertex is appended after.
    counts = np.maximum(1, np.ceil(seg_len / step_mm)).astype(np.int64)
    seg = np.repeat(np.arange(len(deltas)), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    t = (np.arange(len(seg)) - first) / np.repeat(counts, counts)
    samples = np.vstack([pts[seg] + deltas[seg] * t[:, None], pts[-1:]])
    flags = _lookup(mask_in, samples, px_per_mm)

    changes = np.flatnonzero(flags[:-1] != flags[1:])
    if len(changes) == 0:
        return [(list(path), bool(flags[0]))]

    # Each change lies between sample m and m + 1, both on segment seg[m].
    # Bisect the parameter to find where the mask flips.
    cseg = seg[changes]
    lo = t[changes].copy()
    hi = lo + 1.0 / counts[cseg]
    start_flag = flags[changes]
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        mid_pts = pts[cseg] + deltas[cseg] * mid[:, None]
        same = _lookup(mask_in, mid_pts, px_per_mm) == start_flag
        lo = np.where(same, mid, lo)
        hi = np.where(same, hi, mid)
    crossings = pts[cseg] + deltas[cseg] * hi[:, None]

    # Walk the vertices, closing a piece at each crossing.
    pieces: list[list[tuple[float, float]]] = []
    sides: list[bool] = []
    current: list[tuple[float, float]] = []
    side = bool(flags[0])
    c = 0
    for i in range(len(pts)):
        vertex = (float(pts[i, 0]), float(pts[i, 1]))
        if not current or current[-1] != vertex:
            current.append(vertex)
        while c < len(cseg) and cseg[c] == i:
            point = (float(crossings[c, 0]), float(crossings[c, 1]))
            if current[-1] != point:
                current.append(point)
            pieces.append(current)
            sides.append(side)
            current = [point]
            side = not side
            c += 1
    pieces.append(current)
    sides.append(side)

    closed = math.dist(path[0], path[-1]) < 1e-9
    if closed:
        _join_ends(pieces, sides)
    pieces, sides = _absorb_slivers(pieces, sides, min_piece_mm)
    if closed:
        _join_ends(pieces, sides)

    return [(p, s) for p, s in zip(pieces, sides) if len(p) >= 2]


def _join_ends(pieces: list[list[tuple[float, float]]], sides: list[bool]) -> None:
    """On a closed path, join the last piece onto the first when both are on
    the same side: they meet at the path's start point."""
    if len(pieces) > 1 and sides[0] == sides[-1]:
        pieces[0] = pieces.pop() + pieces[0][1:]
        sides.pop()


def _absorb_slivers(
    pieces: list[list[tuple[float, float]]],
    sides: list[bool],
    min_piece_mm: float,
) -> tuple[list[list[tuple[float, float]]], list[bool]]:
    """Give each piece shorter than *min_piece_mm* the side of its
    neighbours, then join runs of same-side pieces.

    A middle piece flips only while both neighbours share a side, and an
    end piece follows its one neighbour, so a flip never cascades along
    the path.
    """
    if len(pieces) < 2 or min_piece_mm <= 0:
        return pieces, sides
    sides = list(sides)
    last = len(pieces) - 1
    for k in range(len(pieces)):
        if _length(pieces[k]) >= min_piece_mm:
            continue
        if k == 0:
            target = sides[1]
        elif k == last:
            target = sides[k - 1]
        elif sides[k - 1] == sides[k + 1]:
            target = sides[k - 1]
        else:
            continue
        sides[k] = target

    merged: list[list[tuple[float, float]]] = [pieces[0]]
    merged_sides = [sides[0]]
    for piece, side in zip(pieces[1:], sides[1:]):
        if side == merged_sides[-1]:
            merged[-1] = merged[-1] + piece[1:]
        else:
            merged.append(piece)
            merged_sides.append(side)
    return merged, merged_sides


def _length(piece: list[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(piece, piece[1:]))
