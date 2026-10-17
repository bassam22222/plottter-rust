"""Cross-layer knockout — trim one layer's paths where other layers draw.

Used by Tools → Trim Under Layers….  Two steps:

1. :func:`coverage_region` turns the cover layers' paths into the area
   their ink occupies, grown by the spacing to keep: either every stroke's
   footprint (``"Lines"``) or the interior of every closed shape
   (``"Shapes"``, even-odd nesting so holes stay open).
2. :func:`trim_paths` removes the parts of the target paths inside that
   region (``keep="outside"``, knockout) or everything outside it
   (``keep="inside"``, mask).

Trimming works segment by segment and stitches the surviving pieces back
into continuous runs.  A GEOS overlay of a whole polyline would also split
it at its own self-crossings, adding pen lifts far from the region.
"""

from __future__ import annotations

import math
from typing import Callable

from plottter.models import Polyline

#: Coverage models, in the order the dialog lists them.
COVERAGE_MODELS: tuple[str, ...] = ("Lines", "Shapes")


def knockout_radius(target_width_mm: float, cover_width_mm: float, gap_mm: float) -> float:
    """Centre-line spacing that leaves *gap_mm* of clear paper between two
    pens: half of each pen's line plus the gap."""
    return target_width_mm / 2.0 + cover_width_mm / 2.0 + gap_mm


def coverage_region_for_layers(
    covers: "list[tuple[list[Polyline], float]]", model: str
):
    """Union of :func:`coverage_region` over ``(paths, radius_mm)`` pairs —
    one per cover layer, each grown by its own spacing."""
    import shapely
    from shapely.geometry import Polygon

    regions = [coverage_region(paths, model, radius) for paths, radius in covers]
    regions = [r for r in regions if not r.is_empty]
    if not regions:
        return Polygon()
    return regions[0] if len(regions) == 1 else shapely.union_all(regions)

#: Side length of the tiles the region is cut into (mm).  Keeps per-path
#: work local when a dense cover unions into one huge polygon with
#: thousands of holes.
_TILE_MM = 10.0

#: Pieces whose ends are closer than this (mm) are one continuous run.
_JOIN_TOL = 1e-7

#: Segments per quarter circle when buffering.  Round ends are polygons, so
#: they fall short of the true radius by r·(1 − cos(π/4/q)): 0.12 % at 16
#: (Shapely's default 8 is 0.5 %).
_QUAD_SEGS = 16


def coverage_region(
    paths: list[Polyline],
    model: str,
    radius_mm: float,
    close_tol_mm: float = 0.05,
):
    """Area covered by *paths*, grown by *radius_mm*, as a Shapely geometry.

    ``"Lines"``: the union of every path buffered by *radius_mm* (a path
    with one point, or all points equal, covers a disc).  ``"Shapes"``: the
    union of the closed paths' interiors (even-odd: a ring inside a shape is
    a hole and stays uncovered), buffered by *radius_mm*; open paths are
    ignored.  Returns an empty geometry when nothing is covered.
    """
    import shapely
    from shapely.geometry import LineString, Point, Polygon

    if model not in COVERAGE_MODELS:
        raise ValueError(f"Unknown coverage model {model!r}; expected one of {COVERAGE_MODELS}")
    radius = max(0.0, float(radius_mm))

    if model == "Lines":
        geoms = []
        for p in paths:
            if not p:
                continue
            if len(p) == 1 or all(q == p[0] for q in p[1:]):
                geoms.append(Point(p[0]))
            else:
                geoms.append(LineString(p))
        if not geoms or radius <= 0.0:
            return Polygon()
        return shapely.union_all(shapely.buffer(geoms, radius, quad_segs=_QUAD_SEGS))

    from plottter.processing.fill import group_closed_rings, split_closed_paths

    closed, _ = split_closed_paths(paths, close_tol_mm)
    polys = []
    for outer, holes in group_closed_rings(closed):
        poly = Polygon(outer, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            polys.append(poly)
    if not polys:
        return Polygon()
    region = shapely.union_all(polys)
    return region.buffer(radius, quad_segs=_QUAD_SEGS) if radius > 0.0 else region


def trim_paths(
    paths: list[Polyline],
    region,
    keep: str = "outside",
    min_length_mm: float = 0.3,
    progress_callback: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[Polyline]:
    """Cut *paths* by *region*, keeping the parts ``"outside"`` or ``"inside"`` it.

    Paths that don't touch the region are returned unchanged (outside) or
    dropped (inside); paths that cross its edge are split there, staying
    continuous everywhere else.  Pieces shorter than *min_length_mm* are
    dropped — crumbs where a path only grazes the region.  A path that is a
    single point (a dot) is kept or dropped by where that point lies.
    ``progress_callback`` receives 0..100; if ``cancelled`` returns True the
    paths processed so far are returned.
    """
    import shapely
    from shapely.geometry import LineString, Point
    from shapely.strtree import STRtree

    if keep not in ("outside", "inside"):
        raise ValueError(f"keep must be 'outside' or 'inside', not {keep!r}")
    want_inside = keep == "inside"

    tiles = _tiles(region)
    tree = STRtree(tiles) if tiles else None
    out: list[Polyline] = []
    total = len(paths)
    step = max(1, total // 100)

    for i, path in enumerate(paths):
        if cancelled is not None and cancelled():
            break
        if progress_callback is not None and i % step == 0:
            progress_callback(int(100 * i / max(1, total)))
        if not path:
            continue

        is_dot = len(path) == 1 or all(q == path[0] for q in path[1:])
        geom = Point(path[0]) if is_dot else LineString(path)
        hits = tree.query(geom) if tree is not None else []
        if len(hits) == 0:
            if not want_inside:
                out.append(path)
            continue
        local = shapely.union_all([tiles[k] for k in hits])

        if is_dot:
            if local.covers(geom) == want_inside:
                out.append(path)
            continue
        if local.disjoint(geom):
            if not want_inside:
                out.append(path)
            continue
        if local.contains(geom):
            if want_inside:
                out.append(path)
            continue
        out.extend(
            run for run in _split_path(path, local, want_inside)
            if _length(run) >= max(min_length_mm, _JOIN_TOL)
        )

    if progress_callback is not None:
        progress_callback(100)
    return out


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _tiles(region) -> list:
    """Cut *region* into ~_TILE_MM squares (non-empty pieces only)."""
    import shapely

    if region is None or region.is_empty:
        return []
    minx, miny, maxx, maxy = region.bounds
    nx = max(1, math.ceil((maxx - minx) / _TILE_MM))
    ny = max(1, math.ceil((maxy - miny) / _TILE_MM))
    if nx * ny == 1:
        return [region]
    # Each edge is computed once and shared by both neighbouring tiles, so
    # they meet exactly and their union has no seam.
    xs = [minx + k * _TILE_MM for k in range(nx)] + [maxx]
    ys = [miny + k * _TILE_MM for k in range(ny)] + [maxy]
    tiles = []
    for ix in range(nx):
        for iy in range(ny):
            piece = shapely.clip_by_rect(region, xs[ix], ys[iy], xs[ix + 1], ys[iy + 1])
            if not piece.is_empty and piece.area > 0.0:
                tiles.append(piece)
    return tiles


def _split_path(path: Polyline, local, want_inside: bool) -> list[Polyline]:
    """Pieces of *path* inside / outside *local*, stitched into continuous runs."""
    import numpy as np
    import shapely

    pts = np.asarray(path, dtype=float)
    segs = shapely.linestrings(np.stack([pts[:-1], pts[1:]], axis=1))
    touches = shapely.intersects(segs, local)
    cut = shapely.intersection if want_inside else shapely.difference
    parts = np.empty(len(segs), dtype=object)
    if touches.any():
        parts[touches] = cut(segs[touches], local)

    runs: list[Polyline] = []
    current: Polyline = []
    for k in range(len(segs)):
        a = (float(pts[k][0]), float(pts[k][1]))
        b = (float(pts[k + 1][0]), float(pts[k + 1][1]))
        if not touches[k]:
            pieces = [] if want_inside else [(a, b)]
        else:
            pieces = _ordered_pieces(parts[k], a)
        for p0, p1 in pieces:
            if current and math.dist(current[-1], p0) <= _JOIN_TOL:
                current.append(p1)
            else:
                if len(current) >= 2:
                    runs.append(current)
                current = [p0, p1]
    if len(current) >= 2:
        runs.append(current)
    # A closed path cut somewhere along its length: the last run ends where
    # the first one starts (the path's start/end point), so they are one run.
    if (
        len(runs) >= 2
        and path[0] == path[-1]
        and math.dist(runs[0][0], path[0]) <= _JOIN_TOL
        and math.dist(runs[-1][-1], path[-1]) <= _JOIN_TOL
    ):
        runs[0] = runs.pop() + runs[0][1:]
    return runs


def _ordered_pieces(geom, start) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Straight pieces of a segment's cut result, oriented and sorted from *start*."""
    pieces = []
    if geom is None or geom.is_empty:
        return pieces
    lines = geom.geoms if hasattr(geom, "geoms") else [geom]
    for g in lines:
        # Hair-thin slivers: where two region tiles meet, each computed the
        # edge crossing on its own, so their union can leave a ~1e-14 mm gap.
        if g.geom_type != "LineString" or g.length <= _JOIN_TOL:
            continue
        coords = list(g.coords)
        p0 = (float(coords[0][0]), float(coords[0][1]))
        p1 = (float(coords[-1][0]), float(coords[-1][1]))
        if math.dist(start, p1) < math.dist(start, p0):
            p0, p1 = p1, p0
        pieces.append((p0, p1))
    pieces.sort(key=lambda pc: math.dist(start, pc[0]))
    return pieces


def _length(path: Polyline) -> float:
    return sum(math.dist(path[i], path[i + 1]) for i in range(len(path) - 1))
