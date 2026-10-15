"""Polygon fills — hatch, concentric, solid and adaptive — for any closed shape.

The single home of every fill algorithm: the Contour generator's Line-Art
fills, Text's filled glyphs, Reaction-Diffusion's hatch render, Shape
Drawing's fills and the Tools → Fill Closed Paths… processing tool all call
into this module.

Two levels of API:

* **Per polygon** — :func:`fill_polygon` dispatches a style name from
  :data:`FILL_STYLES` to :func:`fill_polygon_hatch`,
  :func:`fill_polygon_concentric` or :func:`fill_polygon_adaptive`.  Each
  takes an outer boundary plus its holes, in mm.
* **Per layer** — :func:`fill_closed_paths` finds the closed paths in a list
  of polylines (:func:`split_closed_paths`), pairs outer boundaries with
  their holes by even-odd nesting (:func:`group_closed_rings`) and fills
  each shape.  It returns the fill lines only; whether the outlines are kept
  is the caller's choice.

**Solid (Adaptive)** does what CNC pocketing and 3D-print slicers do.  The
plain Solid fill clips independent horizontal scanlines to each polygon; on
a drawing made of thin strokes that cuts every stroke into hundreds of short
dashes — one pen lift each — and the dashes' ends make a ragged edge.
Instead:

1. **Perimeter rings** — ``perimeter_rings`` inward offsets of the shape at
   ``spacing_mm`` steps follow the shape's own outline, so a stroke only a
   few pen widths wide is consumed entirely by long paths that run *along*
   it, and every edge is crisp.
2. **Zigzag core** — whatever area remains inside the last ring is filled
   with scanlines that are chained into continuous boustrophedon paths.
   Consecutive rows are connected whenever the straight connector between
   them stays inside the shape — its length does not matter, since a
   connector inside the ink is just more ink — so a broad area becomes one
   path instead of one path per row.

Only broad regions reach step 2, which is where scanlines are efficient.

3. **Chaining** — the rings and zigzag chains of one shape are stitched
   into as few pen-down paths as possible.  A short straight connector
   (a few spacings, inside the ink) is drawn directly.  A longer one would
   be a visible chord cutting across the fill at an arbitrary angle, so
   instead the pen walks along the innermost perimeter ring — every chain
   end and ring vertex sits on it — retracing a line that is drawn anyway.
"""

from __future__ import annotations

import math
from typing import Callable

from plottter.models import Polyline

#: Fill style names, in the order every fill picker lists them.
FILL_STYLES: tuple[str, ...] = (
    "Solid",
    "Solid (Adaptive)",
    "Hatching",
    "Cross-hatch",
    "Concentric",
)

#: Styles whose line direction is set by ``angle_deg``.
ANGLED_FILL_STYLES: tuple[str, ...] = ("Solid (Adaptive)", "Hatching", "Cross-hatch")

#: Rings smaller than this (mm²) are specks, not fillable shapes.
_MIN_RING_AREA = 1e-6

#: Containment tolerance for connectors, as a fraction of the spacing.
_CONTAIN_TOL = 0.05

#: Straight connectors between pieces longer than this many spacings are not
#: drawn as chords; the pen walks along the perimeter ring instead (or lifts).
_MAX_CONNECT_SPACINGS = 3.0

#: Longest connector routed along the innermost perimeter ring, in spacings.
#: Retracing a ring further than this reads as a darker edge on paper.
_MAX_WALK_SPACINGS = 10.0

#: A zigzag row connector must stay within this many spacings of the filled
#: area's edge.  Connectors that follow an edge pass at any length; one that
#: cuts across the fill (e.g. from a hole's corner to the far side of a
#: frame) does not.  An edge-following connector can sit up to ~1.4 spacings
#: off the edge where it cuts a corner (it ends one row further on, on the
#: adjacent edge), hence 2 rather than 1.
_ROW_CONNECT_HUG = 2.0


# ----------------------------------------------------------------------
# Per-layer API
# ----------------------------------------------------------------------


def split_closed_paths(
    paths: list[Polyline],
    close_tol_mm: float = 0.05,
) -> tuple[list[Polyline], list[Polyline]]:
    """Partition *paths* into ``(closed, open)``.

    A path is closed when it has at least three points and its first and
    last points lie within *close_tol_mm* of each other.  Paths keep their
    original order within each list and are not modified.
    """
    closed: list[Polyline] = []
    open_: list[Polyline] = []
    for p in paths:
        if len(p) >= 3 and math.dist(p[0], p[-1]) <= close_tol_mm:
            closed.append(p)
        else:
            open_.append(p)
    return closed, open_


def fill_closed_paths(
    paths: list[Polyline],
    style: str,
    spacing_mm: float,
    angle_deg: float = 45.0,
    rings: int = 1,
    close_tol_mm: float = 0.05,
    progress_callback: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[Polyline]:
    """Fill every closed shape among *paths*; return the fill lines only.

    Open paths are ignored.  Closed paths are paired into outer boundaries
    and holes by :func:`group_closed_rings` (even-odd), so letter counters,
    windows in a building outline or a ring drawn inside another stay
    empty.  ``progress_callback`` receives 0..100; if ``cancelled`` returns
    True the fills computed so far are returned.
    """
    if style not in FILL_STYLES:
        raise ValueError(f"Unknown fill style {style!r}; expected one of {FILL_STYLES}")
    closed, _ = split_closed_paths(paths, close_tol_mm)
    groups = group_closed_rings(closed)
    result: list[Polyline] = []
    total = len(groups)
    for i, (outer, holes) in enumerate(groups):
        if cancelled is not None and cancelled():
            break
        result.extend(fill_polygon(outer, holes, style, spacing_mm, angle_deg, rings))
        if progress_callback is not None:
            progress_callback(int(100 * (i + 1) / total))
    return result


def group_closed_rings(
    rings: list[Polyline],
) -> list[tuple[Polyline, list[Polyline]]]:
    """Pair closed rings into ``(outer, [holes])`` shapes by even-odd nesting.

    A ring's depth is the number of strictly larger rings containing a point
    inside it: even depth is an outer boundary (0, 2, 4 … enclosing rings),
    odd depth a hole, which belongs to its smallest enclosing ring.  This is
    geometric, so it works regardless of winding direction (TrueType vs CFF
    glyphs, hand-drawn shapes).  A representative point is used rather than
    the centroid, which can fall outside a concave ring.

    Self-intersecting rings are split into their valid parts first.  A ring
    drawn twice (same outline) is counted once — otherwise the copy would
    nest inside the original as a hole and cancel the fill.  Rings may be
    given open (first != last); returned rings are always closed.
    """
    try:
        from shapely.geometry import Polygon
        from shapely.strtree import STRtree
        from shapely.validation import make_valid
    except ImportError:  # pragma: no cover
        return []

    polys: list = []
    for ring in rings:
        if len(ring) < 3:
            continue
        try:
            poly = Polygon(ring)
        except Exception:
            continue
        if not poly.is_valid:
            for part in _polygons_of(make_valid(poly)):
                for r in (part.exterior, *part.interiors):
                    polys.append(Polygon(r))
        else:
            polys.append(poly)
    polys = [p for p in polys if p.area >= _MIN_RING_AREA]
    if not polys:
        return []

    n = len(polys)
    areas = [p.area for p in polys]
    points = [p.representative_point() for p in polys]
    tree = STRtree(polys)

    def same_area(i: int, j: int) -> bool:
        return abs(areas[j] - areas[i]) <= 1e-9 * max(areas[i], 1.0)

    # Pass 1: the same outline drawn again — keep the first copy.  Done
    # before counting depth so no ring counts both copies as containers.
    duplicate = [False] * n
    for i in range(n):
        for j in tree.query(points[i]):
            j = int(j)
            if (
                j < i
                and not duplicate[j]
                and same_area(i, j)
                and polys[i].symmetric_difference(polys[j]).area <= 1e-6 * areas[i]
            ):
                duplicate[i] = True
                break

    # Pass 2: nesting depth and smallest enclosing ring.
    depth = [0] * n
    parent: list[int | None] = [None] * n
    for i in range(n):
        if duplicate[i]:
            continue
        for j in tree.query(points[i]):
            j = int(j)
            if j == i or duplicate[j] or areas[j] < areas[i] or same_area(i, j):
                continue
            if not polys[j].contains(points[i]):
                continue
            depth[i] += 1
            if parent[i] is None or areas[j] < areas[parent[i]]:
                parent[i] = j

    holes_of: dict[int, list[int]] = {}
    for i in range(n):
        if duplicate[i] or depth[i] % 2 == 0:
            continue
        p = parent[i]
        if p is not None and depth[p] % 2 == 0:
            holes_of.setdefault(p, []).append(i)

    def ring_of(k: int) -> Polyline:
        return [(float(x), float(y)) for x, y in polys[k].exterior.coords]

    return [
        (ring_of(i), [ring_of(h) for h in holes_of.get(i, [])])
        for i in range(n)
        if not duplicate[i] and depth[i] % 2 == 0
    ]


# ----------------------------------------------------------------------
# Per-polygon fills
# ----------------------------------------------------------------------


def fill_polygon(
    outer: Polyline,
    holes: list[Polyline],
    style: str,
    spacing_mm: float,
    angle_deg: float = 45.0,
    rings: int = 1,
) -> list[Polyline]:
    """Fill one polygon (minus *holes*) in the named style from :data:`FILL_STYLES`.

    ``Solid`` is horizontal hatching (the angle is ignored); ``Cross-hatch``
    is two hatch passes at ``angle_deg`` and ``angle_deg + 90``; ``rings``
    is the perimeter ring count of ``Solid (Adaptive)``.
    """
    if style == "Solid":
        return fill_polygon_hatch(outer, holes, 0.0, spacing_mm)
    if style == "Solid (Adaptive)":
        return fill_polygon_adaptive(outer, holes, spacing_mm, rings, angle_deg)
    if style == "Hatching":
        return fill_polygon_hatch(outer, holes, angle_deg, spacing_mm)
    if style == "Cross-hatch":
        return (
            fill_polygon_hatch(outer, holes, angle_deg, spacing_mm)
            + fill_polygon_hatch(outer, holes, angle_deg + 90.0, spacing_mm)
        )
    if style == "Concentric":
        return fill_polygon_concentric(outer, holes, spacing_mm)
    raise ValueError(f"Unknown fill style {style!r}; expected one of {FILL_STYLES}")


def fill_polygon_hatch(
    polygon_pts: Polyline,
    hole_pts_list: list[Polyline],
    angle_deg: float,
    spacing_mm: float,
) -> list[Polyline]:
    """Fill a polygon with parallel hatch lines clipped to its interior.

    Uses Shapely to clip scan lines to the polygon (minus any holes).
    Returns a list of Polylines (line segments inside the polygon).

    Parameters
    ----------
    polygon_pts:    Outer boundary as a list of (x_mm, y_mm) points (closed).
    hole_pts_list:  List of hole boundaries (each a closed Polyline).
    angle_deg:      Angle of hatch lines in degrees (0 = horizontal).
    spacing_mm:     Distance between hatch lines in mm.
    """
    try:
        from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
        from shapely.ops import unary_union
    except ImportError:  # pragma: no cover
        return []

    if len(polygon_pts) < 3:
        return []

    # Build Shapely polygon with optional holes
    shell = [(p[0], p[1]) for p in polygon_pts]
    holes = [[(p[0], p[1]) for p in h] for h in hole_pts_list if len(h) >= 3]
    try:
        poly = Polygon(shell, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return []
    except Exception:
        return []

    # Handle MultiPolygon (e.g. from self-intersecting contours normalised by
    # buffer(0)): process each sub-polygon independently and combine results.
    if poly.geom_type == "MultiPolygon":
        combined: list[Polyline] = []
        for sub_poly in poly.geoms:
            if sub_poly.is_empty:
                continue
            sub_pts: Polyline = [(float(c[0]), float(c[1])) for c in sub_poly.exterior.coords]
            sub_holes_pts: list[Polyline] = [
                [(float(c[0]), float(c[1])) for c in ring.coords]
                for ring in sub_poly.interiors
            ]
            combined.extend(fill_polygon_hatch(sub_pts, sub_holes_pts, angle_deg, spacing_mm))
        return combined

    # Rotate coordinate system so hatch lines are always horizontal,
    # then rotate results back.
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    cos_na = math.cos(-angle_rad)
    sin_na = math.sin(-angle_rad)

    def rotate(x: float, y: float, c: float, s: float) -> tuple[float, float]:
        return (c * x - s * y, s * x + c * y)

    # Get bounds of rotated polygon
    coords = list(poly.exterior.coords)
    rot_coords = [rotate(x, y, cos_a, sin_a) for x, y in coords]
    xs = [c[0] for c in rot_coords]
    ys = [c[1] for c in rot_coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    if spacing_mm <= 0:
        return []

    result: list[Polyline] = []
    y = min_y
    while y <= max_y + spacing_mm:
        # Create a long scan line in the rotated coordinate system
        x0 = min_x - 1.0
        x1 = max_x + 1.0
        # Rotate the scan line back to original coordinates
        p0 = rotate(x0, y, cos_na, sin_na)
        p1 = rotate(x1, y, cos_na, sin_na)
        scan = LineString([p0, p1])

        try:
            clipped = poly.intersection(scan)
        except Exception:
            y += spacing_mm
            continue

        if clipped.is_empty:
            y += spacing_mm
            continue

        # Collect all line segments from the intersection result
        geoms = []
        if clipped.geom_type == "LineString":
            geoms = [clipped]
        elif clipped.geom_type in ("MultiLineString", "GeometryCollection"):
            geoms = [g for g in clipped.geoms if g.geom_type == "LineString"]

        for geom in geoms:
            pts = list(geom.coords)
            if len(pts) >= 2:
                result.append([(float(p[0]), float(p[1])) for p in pts])

        y += spacing_mm

    return result


def fill_polygon_concentric(
    polygon_pts: Polyline,
    hole_pts_list: list[Polyline],
    spacing_mm: float,
) -> list[Polyline]:
    """Fill a polygon with progressively inward offset contours (concentric).

    Uses Shapely buffer(-offset) to compute inward offsets until the shape
    collapses.  Each ring of each offset — around the outside and around
    every hole — is added as a separate closed Polyline.

    Parameters
    ----------
    polygon_pts:    Outer boundary as a list of (x_mm, y_mm) points.
    hole_pts_list:  List of hole boundaries (each a closed Polyline).
    spacing_mm:     Inward offset step in mm.
    """
    try:
        from shapely.geometry import MultiPolygon, Polygon
    except ImportError:  # pragma: no cover
        return []

    if len(polygon_pts) < 3 or spacing_mm <= 0:
        return []

    shell = [(p[0], p[1]) for p in polygon_pts]
    holes = [[(p[0], p[1]) for p in h] for h in hole_pts_list if len(h) >= 3]
    try:
        poly = Polygon(shell, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return []
    except Exception:
        return []

    result: list[Polyline] = []
    offset = spacing_mm

    # Safety cap: max 500 rings to avoid infinite loops on degenerate shapes
    for _ in range(500):
        shrunk = poly.buffer(-offset)
        if shrunk.is_empty:
            break

        # Every ring of the offset shape: its outer edge *and* the edges
        # around its holes, so a frame or a letter with a counter gets rings
        # following both sides, not just the outside.
        result.extend(_rings_of(shrunk))

        offset += spacing_mm

    return result


def fill_polygon_adaptive(
    polygon_pts: Polyline,
    hole_pts_list: list[Polyline],
    spacing_mm: float,
    perimeter_rings: int = 2,
    angle_deg: float = 0.0,
) -> list[Polyline]:
    """Fill a polygon with perimeter rings plus a zigzag core.

    Parameters
    ----------
    polygon_pts:      Outer boundary as a closed list of (x_mm, y_mm).
    hole_pts_list:    Hole boundaries (each a closed Polyline).
    spacing_mm:       Distance between fill lines / rings in mm.
    perimeter_rings:  Number of inward offset rings before the zigzag core
                      (0 = zigzag only).
    angle_deg:        Direction of the zigzag scanlines (0 = horizontal).
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:  # pragma: no cover
        return []

    if len(polygon_pts) < 3 or spacing_mm <= 0:
        return []

    shell = [(p[0], p[1]) for p in polygon_pts]
    holes = [[(p[0], p[1]) for p in h] for h in hole_pts_list if len(h) >= 3]
    try:
        poly = Polygon(shell, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return []
    except Exception:
        return []

    result: list[Polyline] = []
    for sub in _polygons_of(poly):
        result.extend(_fill_one(sub, spacing_mm, max(0, int(perimeter_rings)), angle_deg))
    return result


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _polygons_of(geom) -> list:
    """Flatten a (Multi)Polygon / GeometryCollection into Polygons."""
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        out = []
        for g in geom.geoms:
            out.extend(_polygons_of(g))
        return out
    return []


def _rings_of(geom) -> list[Polyline]:
    """Every exterior *and* interior ring of a (Multi)Polygon as closed Polylines."""
    rings: list[Polyline] = []
    for p in _polygons_of(geom):
        for ring in (p.exterior, *p.interiors):
            coords = [(float(c[0]), float(c[1])) for c in ring.coords]
            if len(coords) >= 3:
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                rings.append(coords)
    return rings


def _fill_one(poly, spacing: float, n_rings: int, angle_deg: float) -> list[Polyline]:
    rings: list[Polyline] = []
    chains: list[Polyline] = []
    core = poly
    consumed = False
    for i in range(1, n_rings + 1):
        shrunk = poly.buffer(-i * spacing)
        if shrunk.is_empty:
            consumed = True  # thin shape: the rings covered it
            break
        rings.extend(_rings_of(shrunk))
        core = shrunk
    # The innermost ring: zigzag chain ends and the last ring's vertices all
    # lie on it, so long connectors can travel along it instead of across
    # the fill.  With no rings the chain ends sit on the outer boundary,
    # which we must not retrace (the user may have turned the outline off).
    walk_boundary = core if (n_rings > 0 and not consumed) else None
    if not consumed:
        if n_rings > 0:
            # Drop core slivers no point of which is further than half a
            # spacing from the last ring: the pen drawing that ring already
            # covers them, and scanlines through a hair-thin sliver would
            # only produce confetti.
            from shapely.geometry import MultiPolygon
            keep = [sub for sub in _polygons_of(core) if not sub.buffer(-0.5 * spacing).is_empty]
            core = MultiPolygon(keep) if keep else None
        if core is not None and not core.is_empty:
            chains = _zigzag_fill(core, poly, spacing, angle_deg)
    return _chain_pieces(rings, chains, poly, spacing, walk_boundary)


class _RingWalker:
    """Connectors that follow a (Multi)Polygon's boundary rings.

    ``arc(a, b)`` gives the length of the shorter arc between *a* and *b*
    along whichever ring carries both (within *tol*), and ``path(a, b)``
    the vertices of that arc.  The arc is drawn ink-on-ink over a ring that
    is part of the fill anyway, so it never shows as a stray line.
    Projections are cached per point: the same chain ends are re-examined
    on every greedy step.
    """

    def __init__(self, geom, tol: float) -> None:
        from shapely.geometry import LineString
        from shapely.strtree import STRtree

        self._tol = tol
        self._rings: list = []
        self._cache: dict[tuple[float, float], tuple[int, float] | None] = {}
        for p in _polygons_of(geom):
            for ring in (p.exterior, *p.interiors):
                if len(ring.coords) >= 4:
                    self._rings.append(LineString(ring.coords))
        self._tree = STRtree(self._rings)

    def _locate(self, pt: tuple[float, float]) -> tuple[int, float] | None:
        """(ring index, measure along it) for a point on a ring, else None.

        The first ring (in ring order) within *tol* wins; the index only
        skips rings whose bounding box is further than *tol* away.
        """
        if pt in self._cache:
            return self._cache[pt]
        from shapely.geometry import Point, box

        p = Point(pt)
        t = self._tol
        found = None
        near = box(pt[0] - t, pt[1] - t, pt[0] + t, pt[1] + t)
        for i in sorted(int(k) for k in self._tree.query(near)):
            ring = self._rings[i]
            if ring.distance(p) <= t:
                found = (i, ring.project(p))
                break
        self._cache[pt] = found
        return found

    def arc(self, a: tuple[float, float], b: tuple[float, float]) -> float | None:
        la, lb = self._locate(a), self._locate(b)
        if la is None or lb is None or la[0] != lb[0]:
            return None
        length = self._rings[la[0]].length
        forward = (lb[1] - la[1]) % length
        return min(forward, length - forward)

    def path(self, a: tuple[float, float], b: tuple[float, float]) -> Polyline | None:
        from shapely.ops import substring

        la, lb = self._locate(a), self._locate(b)
        if la is None or lb is None or la[0] != lb[0]:
            return None
        ring = self._rings[la[0]]
        length = ring.length
        ma, mb = la[1], lb[1]
        forward = (mb - ma) % length
        if forward <= length - forward:
            # Walk in the ring's own direction from ma to mb.
            if ma <= mb:
                parts = [substring(ring, ma, mb)]
            else:
                parts = [substring(ring, ma, length), substring(ring, 0.0, mb)]
        else:
            # Walk against the ring's direction from ma back to mb.
            if mb <= ma:
                parts = [substring(ring, ma, mb)]  # start > end: reversed
            else:
                parts = [substring(ring, ma, 0.0), substring(ring, length, mb)]
        return _coords_of(parts)


def _coords_of(parts) -> Polyline:
    """Concatenate LineString parts into one Polyline, dropping repeats."""
    out: Polyline = []
    for part in parts:
        if part.is_empty or part.geom_type != "LineString":
            continue
        for c in part.coords:
            pt = (float(c[0]), float(c[1]))
            if not out or out[-1] != pt:
                out.append(pt)
    return out


def _chain_pieces(
    rings: list[Polyline],
    chains: list[Polyline],
    container,
    spacing: float,
    walk_boundary=None,
) -> list[Polyline]:
    """Join a shape's rings and zigzag chains into as few paths as possible.

    Greedy from the current path's end, by connector *cost*: a straight
    connector of up to ``_MAX_CONNECT_SPACINGS`` spacings that lies inside
    the shape costs its length; otherwise, if both ends sit on
    *walk_boundary* (the innermost ring), the connector follows that ring
    and costs the arc length, allowed up to ``_MAX_WALK_SPACINGS``.  A
    longer straight line would be a visible chord across the fill, and a
    longer walk retraces the ring far enough to read as a darker edge, so
    neither is drawn: the path ends and a new one starts.

    A closed ring is entered at the point nearest the current end (the ring
    is cut there), an open chain at whichever end costs less.
    """
    from shapely.geometry import LineString, MultiPoint, Point, box
    from shapely.ops import substring
    from shapely.prepared import prep
    from shapely.strtree import STRtree

    pieces: list[tuple[bool, Polyline]] = [(True, r) for r in rings] + [(False, c) for c in chains]
    if len(pieces) <= 1:
        return [pl for _, pl in pieces]
    tol = _CONTAIN_TOL * spacing
    inside = prep(container.buffer(tol))
    max_connect = _MAX_CONNECT_SPACINGS * spacing
    max_walk = _MAX_WALK_SPACINGS * spacing
    walker = _RingWalker(walk_boundary, tol) if walk_boundary is not None else None
    ring_ls = {i: LineString(pl) for i, (closed, pl) in enumerate(pieces) if closed}

    # Every allowed connector is at most `reach` long as the crow flies: a
    # straight one at most max_connect, a ring walk at most max_walk along
    # the ring (never shorter than the straight distance, give or take the
    # 2·tol slack in locating both ends on the ring).  So only pieces with a
    # connection point within `reach` of the current end can win; an STRtree
    # over each piece's connection geometry (a ring's line, a chain's two
    # ends) finds them, and they are scored in the same index order as a
    # full scan, so ties and the result are unchanged.
    reach = max(max_connect, max_walk) + 2.0 * tol + 1e-9
    tree = STRtree([
        ring_ls[i] if closed else MultiPoint([pl[0], pl[-1]])
        for i, (closed, pl) in enumerate(pieces)
    ])

    def connector_cost(end: tuple[float, float], pt: tuple[float, float]) -> tuple[float, bool] | None:
        """(cost, walk?) for joining *end* to *pt*, or None if not allowed."""
        d = math.dist(end, pt)
        if d <= max_connect and (d < 1e-9 or inside.covers(LineString([end, pt]))):
            return d, False
        if walker is not None:
            arc = walker.arc(end, pt)
            if arc is not None and arc <= max_walk:
                return arc, True
        return None

    remaining = list(range(len(pieces)))
    left = set(remaining)
    out: list[Polyline] = []
    current: Polyline = []
    while remaining:
        if not current:
            first = remaining.pop(0)
            left.discard(first)
            closed, pl = pieces[first]
            current = list(pl)
            continue
        end = current[-1]
        best = None
        best_cost = math.inf
        window = box(end[0] - reach, end[1] - reach, end[0] + reach, end[1] + reach)
        for idx in sorted(k for k in map(int, tree.query(window)) if k in left):
            closed, pl = pieces[idx]
            if closed:
                ls = ring_ls[idx]
                m = ls.project(Point(end))
                e = ls.interpolate(m)
                cands = [((float(e.x), float(e.y)), m)]
            else:
                cands = [(pl[0], None), (pl[-1], None)]
            for pt, measure in cands:
                cc = connector_cost(end, pt)
                if cc is not None and cc[0] < best_cost:
                    best, best_cost = (idx, pt, measure, cc[1]), cc[0]
        if best is None:
            out.append(current)
            current = []
            continue
        idx, pt, measure, walk = best
        closed, pl = pieces[idx]
        if closed:
            ls = ring_ls[idx]
            nxt = _coords_of([substring(ls, measure, ls.length), substring(ls, 0.0, measure)])
        else:
            nxt = list(pl) if pt == pl[0] else list(reversed(pl))
        remaining.remove(idx)
        left.discard(idx)
        if walk:
            current.extend(walker.path(end, pt) or [])
        current.extend(nxt)
    if current:
        out.append(current)
    return out


def _zigzag_fill(core, container, spacing: float, angle_deg: float) -> list[Polyline]:
    """Scanline-fill *core* and chain consecutive rows into zigzag paths.

    A row's segment continues the path of a previous-row segment when the
    connector from that path's end to the segment's nearer end lies inside
    *container* (the un-offset shape, so a connector may cross the perimeter
    band but never leave the ink) and within ``_ROW_CONNECT_HUG`` spacings
    of *core*'s edge.  Neither span overlap nor connector length is
    required: on a thin diagonal stroke consecutive rows shift sideways by
    more than their own width, and along an edge that runs nearly parallel
    to the rows the next row's end can be far away — such connectors run
    along the edge.  The inside test stops bridging a gap; the edge test
    stops a connector cutting across the fill, which in a shape with a hole
    or a notch can join a row end to a segment on the far side (a visible
    off-angle chord through the hatching).
    """
    from shapely import affinity
    from shapely.geometry import LineString
    from shapely.prepared import prep

    if core.is_empty:
        return []

    # Rotate so scanlines are horizontal; rotate results back at the end.
    if angle_deg % 180.0 != 0.0:
        core_r = affinity.rotate(core, -angle_deg, origin=(0.0, 0.0))
        cont_r = affinity.rotate(container, -angle_deg, origin=(0.0, 0.0))
    else:
        core_r, cont_r = core, container
    # With no rings the row endpoints sit exactly on the boundary and the
    # clip can leave them a hair outside; a tolerance of a few percent of the
    # spacing keeps those connectors (a 25 µm excursion at 0.5 mm is nothing)
    # without letting one cross a real gap.
    inside = prep(cont_r.buffer(_CONTAIN_TOL * spacing))
    near_edge = prep(core_r.boundary.buffer(_ROW_CONNECT_HUG * spacing))

    min_x, min_y, max_x, max_y = core_r.bounds

    chains: list[Polyline] = []
    # Open chains from the previous row: (end_x, end_y, span_lo, span_hi, index)
    open_prev: list[tuple[float, float, float, float, int]] = []

    y = min_y + 0.5 * spacing
    while y <= max_y:
        scan = LineString([(min_x - 1.0, y), (max_x + 1.0, y)])
        try:
            clipped = core_r.intersection(scan)
        except Exception:
            y += spacing
            continue
        segments: list[tuple[float, float]] = []
        geoms = []
        if clipped.geom_type == "LineString":
            geoms = [clipped]
        elif clipped.geom_type in ("MultiLineString", "GeometryCollection"):
            geoms = [g for g in clipped.geoms if g.geom_type == "LineString"]
        for g in geoms:
            xs = [float(c[0]) for c in g.coords]
            if len(xs) < 2:
                continue  # degenerate/empty piece from the clip
            lo, hi = min(xs), max(xs)
            if hi - lo > 1e-9:
                segments.append((lo, hi))
        segments.sort()

        open_now: list[tuple[float, float, float, float, int]] = []
        used: set[int] = set()
        for lo, hi in segments:
            best = None
            best_d = math.inf
            for k, (ex, ey, s_lo, s_hi, idx) in enumerate(open_prev):
                if k in used:
                    continue  # already extended this row
                # Enter the segment at whichever end is nearer the chain's end.
                d_lo = math.hypot(lo - ex, y - ey)
                d_hi = math.hypot(hi - ex, y - ey)
                d, start = (d_lo, "lo") if d_lo <= d_hi else (d_hi, "hi")
                if d < best_d:
                    best, best_d = (k, start), d
            if best is not None:
                k, start = best
                ex, ey, _, _, idx = open_prev[k]
                first, last = ((lo, y), (hi, y)) if start == "lo" else ((hi, y), (lo, y))
                connector = LineString([(ex, ey), first])
                if inside.covers(connector) and near_edge.covers(connector):
                    used.add(k)
                    chains[idx].extend([first, last])
                    open_now.append((last[0], last[1], lo, hi, idx))
                    continue
            # Start a new path on this segment.
            chains.append([(lo, y), (hi, y)])
            open_now.append((hi, y, lo, hi, len(chains) - 1))
        open_prev = open_now
        y += spacing

    if angle_deg % 180.0 != 0.0:
        c = math.cos(math.radians(angle_deg))
        s = math.sin(math.radians(angle_deg))
        chains = [[(c * x - s * yy, s * x + c * yy) for x, yy in ch] for ch in chains]
    return chains
