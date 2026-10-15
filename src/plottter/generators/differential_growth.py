"""DifferentialGrowthGenerator — organic growth of a line by local rules.

A loop (or open line) of nodes evolves under three forces — attraction
between connected nodes, repulsion from every node within a radius, and
alignment toward the midpoint of the two neighbours — while new nodes are
injected so the line keeps buckling into the available space.  The result
is the coral / brain / walnut look of differential growth (Hoff 2016,
*Shepherding Random Growth*; Webb's 2d-differential-growth-experiments).
See ``specs/differential-growth.md`` for the algorithm and sources.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from plottter.generators import register_generator
from plottter.generators._helpers import compute_image_rect
from plottter.generators.base import (
    ChoiceParam,
    FloatParam,
    Generator,
    IntParam,
    Parameter,
    Preset,
)
from plottter.models import Canvas, Polyline

_TWO_PI = 2.0 * math.pi


# ----------------------------------------------------------------------
# Seeds
# ----------------------------------------------------------------------


def _seed_points(shape: str, cx: float, cy: float, r: float, n: int) -> tuple[np.ndarray, bool]:
    """Initial node positions and whether the path is closed."""
    n = max(3, int(n))
    if shape == "Line":
        xs = np.linspace(cx - r, cx + r, max(2, n))
        return np.column_stack([xs, np.full_like(xs, cy)]), False
    if shape == "Square":
        # n points evenly spaced along the perimeter of a square of half-size r.
        per = 4.0 * 2.0 * r
        t = np.linspace(0.0, per, n, endpoint=False)
        pts = np.empty((n, 2))
        for k, s in enumerate(t):
            side, u = divmod(s, 2.0 * r)
            if side == 0:
                pts[k] = (cx - r + u, cy - r)
            elif side == 1:
                pts[k] = (cx + r, cy - r + u)
            elif side == 2:
                pts[k] = (cx + r - u, cy + r)
            else:
                pts[k] = (cx - r, cy + r - u)
        return pts, True
    ang = np.linspace(0.0, _TWO_PI, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]), True


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------


class _Growth:
    """One differential-growth line.  All lengths in mm."""

    def __init__(
        self,
        pts: np.ndarray,
        closed: bool,
        *,
        spacing: float,
        repulsion_radius: float,
        attraction: float,
        repulsion: float,
        alignment: float,
        max_step: float,
        jitter: float,
        growth_rate: float,
        max_nodes: int,
        rng: np.random.Generator,
        bounds: Any,
        growth_mode: str = "uniform",
        darkness: Any = None,
    ) -> None:
        self.pts = np.asarray(pts, dtype=np.float64)
        self.closed = closed
        self.spacing = max(1e-3, spacing)
        #: Prune below this; a freshly split edge (rest / 2) must survive it.
        self.min_edge = 0.3 * self.spacing
        #: Rest length of the edge springs — between the prune and split limits.
        self.rest = 0.75 * self.spacing
        self.r = max(1e-3, repulsion_radius)
        #: Nodes this close *along the chain* never repel each other: a straight
        #: or gently curved strand must not push itself apart (that would
        #: inflate every loop regardless of growth); only folds that come back
        #: near each other do.
        self.chain_exclusion = max(1, int(math.ceil(self.r / self.rest)))
        self.attraction = attraction
        self.repulsion = repulsion
        self.alignment = alignment
        self.max_step = max(1e-4, max_step)
        self.jitter = jitter
        self.growth_rate = growth_rate
        self.max_nodes = max_nodes
        self.rng = rng
        self.bounds = bounds  # callable(pts) -> pts
        self.growth_mode = growth_mode  # "uniform" | "curvature" | "image"
        self.darkness = darkness  # callable(mids) -> weights in [0, 1], image mode only

    # -- helpers --------------------------------------------------------

    def _edges(self) -> np.ndarray:
        """Vectors from each node to the next (closed: wraps; open: N-1 rows)."""
        p = self.pts
        if self.closed:
            return np.roll(p, -1, axis=0) - p
        return p[1:] - p[:-1]

    def _curvature(self) -> np.ndarray:
        """Hoff's estimate ``1 - |dot(a, b)|`` of adjacent unit edges, per node."""
        e = self._edges()
        length = np.linalg.norm(e, axis=1)
        u = e / np.maximum(length, 1e-12)[:, None]
        if self.closed:
            prev_u = np.roll(u, 1, axis=0)
            return 1.0 - np.abs(np.sum(prev_u * u, axis=1))
        c = np.zeros(len(self.pts))
        c[1:-1] = 1.0 - np.abs(np.sum(u[:-1] * u[1:], axis=1))
        return c

    # -- one iteration --------------------------------------------------

    def step(self) -> None:
        p = self.pts
        n = len(p)
        disp = np.zeros_like(p)

        # Attraction: each edge is a spring with rest length ``rest`` — it
        # pulls connected nodes together when stretched and apart when
        # compressed, so the chain neither collapses nor inflates on its own.
        e = self._edges()
        d = np.linalg.norm(e, axis=1)
        u = e / np.maximum(d, 1e-12)[:, None]
        f = self.attraction * (d - self.rest)[:, None] * u
        m = len(e)
        if self.closed:
            disp += f
            disp -= np.roll(f, 1, axis=0)
        else:
            disp[:m] += f
            disp[1:] -= f

        # Alignment toward the midpoint of the two neighbours (smoothing).
        if self.closed:
            prev_p = np.roll(p, 1, axis=0)
            next_p = np.roll(p, -1, axis=0)
            disp += self.alignment * (0.5 * (prev_p + next_p) - p)
        else:
            disp[1:-1] += self.alignment * (0.5 * (p[:-2] + p[2:]) - p[1:-1])

        # Repulsion from every node within the radius that is not a near
        # neighbour along the chain.
        if self.repulsion > 0.0 and n > 2:
            from scipy.spatial import cKDTree

            pairs = cKDTree(p).query_pairs(self.r, output_type="ndarray")
            if len(pairs):
                i, j = pairs[:, 0], pairs[:, 1]
                gap = j - i
                if self.closed:
                    gap = np.minimum(gap, n - gap)
                keep = gap > self.chain_exclusion
                i, j = i[keep], j[keep]
                if len(i):
                    v = p[i] - p[j]
                    d = np.linalg.norm(v, axis=1)
                    mag = self.repulsion * self.spacing * (1.0 - d / self.r) / np.maximum(d, 1e-9)
                    f = v * mag[:, None]
                    disp[:, 0] += np.bincount(i, weights=f[:, 0], minlength=n)
                    disp[:, 0] -= np.bincount(j, weights=f[:, 0], minlength=n)
                    disp[:, 1] += np.bincount(i, weights=f[:, 1], minlength=n)
                    disp[:, 1] -= np.bincount(j, weights=f[:, 1], minlength=n)

        if self.jitter > 0.0:
            disp += self.rng.normal(0.0, self.jitter, size=p.shape)

        # Image guidance: movement is damped over light pixels (near-frozen on
        # white), so the form can only expand where the image is dark.
        if self.growth_mode == "image" and self.darkness is not None:
            disp *= (0.03 + 0.97 * self.darkness(p))[:, None]

        # Clamp the per-node displacement.
        norm = np.linalg.norm(disp, axis=1)
        too_far = norm > self.max_step
        if np.any(too_far):
            disp[too_far] *= (self.max_step / norm[too_far])[:, None]
        p = p + disp
        if self.bounds is not None:
            p = self.bounds(p)
        self.pts = p

        self._split_and_grow()
        self._prune()

    def _split_and_grow(self) -> None:
        p = self.pts
        n = len(p)
        if n >= self.max_nodes:
            return
        e = self._edges()
        length = np.linalg.norm(e, axis=1)
        split = length > self.spacing
        if self.growth_rate > 0.0:
            eligible = length > 2.0 * self.min_edge  # both halves survive pruning
            if self.growth_mode == "curvature":
                # Curvature at each edge's start node, scaled so the sharpest
                # fifth of the bends split at the full growth rate (raw values
                # are tiny on a smooth line and would starve growth).
                c = self._curvature()[: len(e)]
                w = np.clip(c / max(float(np.quantile(c, 0.8)), 1e-9), 0.0, 1.0)
            elif self.growth_mode == "image" and self.darkness is not None:
                w = self.darkness(p[: len(e)] + 0.5 * e)
            else:
                w = 1.0
            grow = eligible & (self.rng.random(len(e)) < self.growth_rate * w)
            split |= grow
        if not np.any(split):
            return
        idx = np.nonzero(split)[0]
        room = self.max_nodes - n
        if len(idx) > room:
            idx = self.rng.choice(idx, size=room, replace=False)
            idx.sort()
        mids = p[idx] + 0.5 * e[idx]
        # np.insert places each midpoint after its edge's start node; for a
        # closed loop the wrap edge (start = n-1) lands at the end, as it must.
        self.pts = np.insert(p, idx + 1, mids, axis=0)

    def _prune(self) -> None:
        p = self.pts
        n = len(p)
        if n <= (3 if self.closed else 2):
            return
        e = self._edges()
        length = np.linalg.norm(e, axis=1)
        short = length < self.min_edge
        if not np.any(short):
            return
        drop = np.zeros(n, dtype=bool)
        ends = np.nonzero(short)[0] + 1
        if self.closed:
            ends %= n
        else:
            ends = ends[ends < n - 1]  # never drop the open line's endpoints
        drop[ends] = True
        # Never drop two adjacent nodes in one pass (would delete a whole run).
        drop[1:] &= ~drop[:-1]
        if self.closed and drop[0] and drop[-1]:
            drop[0] = False
        keep = ~drop
        if keep.sum() >= (3 if self.closed else 2):
            self.pts = p[keep]

    def polyline(self) -> Polyline:
        pts = [(float(x), float(y)) for x, y in self.pts]
        if self.closed and pts:
            pts.append(pts[0])
        return pts


# ----------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------


@register_generator
class DifferentialGrowthGenerator(Generator):
    """Grow a loop or line into organic coral-like forms."""

    name = "Differential Growth"
    category = "math"
    uses_source_image = True  # optional: "Image Darkness" growth scheme

    def get_parameters(self) -> list[Parameter]:
        return [
            ChoiceParam(
                name="seed_shape",
                label="Seed Shape",
                choices=["Circle", "Square", "Line"],
                default="Circle",
                description="Starting path. Circle and Square are closed loops; Line is an open stroke.",
            ),
            FloatParam(
                name="seed_radius_mm",
                label="Seed Size (mm)",
                min=2.0, max=150.0, step=1.0, default=15.0,
                description="Circle radius, square half-size, or half the line length.",
            ),
            IntParam(
                name="seed_nodes",
                label="Seed Nodes",
                min=6, max=500, step=1, default=60,
                description="Number of nodes on the starting path.",
            ),
            IntParam(
                name="iterations",
                label="Iterations",
                min=10, max=3000, step=10, default=500,
                description="Growth steps. More steps = more growth (and more nodes).",
            ),
            FloatParam(
                name="spacing_mm",
                label="Node Spacing (mm)",
                min=0.3, max=20.0, step=0.1, default=2.0,
                description="Edges longer than this are split; nodes closer than half of it merge. Sets the detail scale.",
            ),
            FloatParam(
                name="repulsion_radius_mm",
                label="Repulsion Radius (mm)",
                min=0.5, max=60.0, step=0.5, default=6.0,
                description="How far nodes push each other apart. Sets the width of the folds.",
            ),
            FloatParam(
                name="attraction",
                label="Attraction",
                min=0.0, max=1.0, step=0.01, default=0.2,
                description="Pull toward connected neighbours.",
            ),
            FloatParam(
                name="repulsion",
                label="Repulsion",
                min=0.0, max=2.0, step=0.05, default=0.5,
                description="Push away from nearby nodes (prevents the line crossing itself).",
            ),
            FloatParam(
                name="alignment",
                label="Alignment",
                min=0.0, max=1.0, step=0.01, default=0.05,
                description="Smoothing toward the midpoint of the two neighbours. Keep small: it also shrinks loops.",
            ),
            FloatParam(
                name="max_step_mm",
                label="Max Step (mm)",
                min=0.02, max=5.0, step=0.02, default=0.5,
                description="Largest move a node may make per iteration.",
            ),
            FloatParam(
                name="jitter_mm",
                label="Jitter (mm)",
                min=0.0, max=2.0, step=0.01, default=0.05,
                description="Random Brownian wobble; breaks symmetry.",
            ),
            ChoiceParam(
                name="growth_scheme",
                label="Growth Scheme",
                choices=["Uniform", "Curvature", "Image Darkness"],
                default="Uniform",
                description="Where new nodes are injected: everywhere, in bends, or where the source image is dark.",
                choice_descriptions={
                    "Uniform": "Every edge may split with the same probability.",
                    "Curvature": "Edges in tight bends split more often — fronds grow from fronds.",
                    "Image Darkness": "Edges over dark image pixels split more often (needs a loaded image).",
                },
            ),
            FloatParam(
                name="growth_rate",
                label="Growth Rate",
                min=0.0, max=1.0, step=0.001, default=0.012,
                description=(
                    "Probability per edge per iteration of injecting a node. Growth compounds: "
                    "0.012 over 500 iterations gives a blob of ~2,000 nodes; 0.04 over 700 fills an A4 page. 0 = relax only."
                ),
            ),
            ChoiceParam(
                name="bounds",
                label="Bounds",
                choices=["Drawing Area", "Circle"],
                default="Drawing Area",
                description="Region the growth is confined to.",
            ),
            FloatParam(
                name="bounds_radius_mm",
                label="Bounds Radius (mm)",
                min=5.0, max=300.0, step=1.0, default=80.0,
                visible_when={"bounds": ["Circle"]},
                description="Radius of the circular bound, centred on the drawing area.",
            ),
            IntParam(
                name="record_every",
                label="Record Every N Iterations",
                min=0, max=500, step=5, default=0,
                description="Also draw the line as it was every N iterations (nested growth rings). 0 = final line only.",
            ),
            IntParam(
                name="max_nodes",
                label="Max Nodes",
                min=200, max=60000, step=100, default=15000,
                randomizable=False,
                description="Growth stops once the line has this many nodes (keeps generation time bounded).",
            ),
            IntParam(
                name="seed",
                label="Random Seed",
                min=0, max=99999, step=1, default=42,
                randomizable=False,
            ),
        ]

    def get_presets(self) -> list[Preset]:
        base = {p.name: p.default for p in self.get_parameters()}

        def preset(name: str, description: str, **over: Any) -> Preset:
            params = dict(base)
            params.update(over)
            return Preset(name=name, params=params, description=description)

        return [
            preset("Coral Blob", "A circle that buckles into a coral-like blob (growth x iterations ~ 3)."),
            preset(
                "Page-Filling Maze",
                "Fast growth until the line packs the whole drawing area — one continuous maze.",
                growth_rate=0.04, iterations=700,
            ),
            preset(
                "Growth Rings",
                "The outline recorded every 60 iterations — nested outlines around each lobe, like a walnut.",
                record_every=60, iterations=600, growth_rate=0.008,
                seed_radius_mm=20.0, repulsion_radius_mm=10.0,
            ),
            preset(
                "Ribbon",
                "An open line that folds into a meandering ribbon.",
                seed_shape="Line", seed_radius_mm=60.0, seed_nodes=80,
                iterations=400, growth_rate=0.015,
            ),
            preset(
                "Dense Walnut",
                "Fine spacing and a small repulsion radius: tight, brain-like folds.",
                spacing_mm=1.2, repulsion_radius_mm=4.0, growth_rate=0.02,
                max_step_mm=0.3, iterations=600,
            ),
            preset(
                "Curvature Fronds",
                "Growth concentrated in the bends, so fronds sprout from fronds.",
                growth_scheme="Curvature", growth_rate=0.03, iterations=500,
            ),
            preset(
                "Image Guided",
                "Growth only where the loaded image is dark — the form fills the subject.",
                growth_scheme="Image Darkness", growth_rate=0.06, iterations=700,
                seed_radius_mm=10.0,
            ),
        ]

    # ------------------------------------------------------------------

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        x1, y1, x2, y2 = canvas.drawing_area()
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        spacing = float(params.get("spacing_mm", 2.0))
        iterations = int(params.get("iterations", 400))
        record_every = int(params.get("record_every", 0))
        rng = np.random.default_rng(int(params.get("seed", 42)))

        pts, closed = _seed_points(
            str(params.get("seed_shape", "Circle")), cx, cy,
            float(params.get("seed_radius_mm", 15.0)), int(params.get("seed_nodes", 60)),
        )
        jitter = float(params.get("jitter_mm", 0.05))
        if jitter > 0.0:
            pts = pts + rng.normal(0.0, jitter, size=pts.shape)

        # Bounds: clamp to the drawing area (inset so the pen stays inside), or
        # project onto a centred circle.
        inset = 0.5 * spacing
        if str(params.get("bounds", "Drawing Area")) == "Circle":
            radius = max(1.0, float(params.get("bounds_radius_mm", 80.0)))

            def bounds(p: np.ndarray) -> np.ndarray:
                v = p - (cx, cy)
                d = np.linalg.norm(v, axis=1)
                out = d > radius
                if np.any(out):
                    p = p.copy()
                    p[out] = (cx, cy) + v[out] * (radius / d[out])[:, None]
                lo = (x1 + inset, y1 + inset)
                hi = (x2 - inset, y2 - inset)
                return np.clip(p, lo, hi)
        else:
            lo = (x1 + inset, y1 + inset)
            hi = (x2 - inset, y2 - inset)

            def bounds(p: np.ndarray) -> np.ndarray:
                return np.clip(p, lo, hi)

        scheme = str(params.get("growth_scheme", "Uniform"))
        darkness = self._darkness_sampler(params, canvas) if scheme == "Image Darkness" else None
        if scheme == "Curvature":
            growth_mode = "curvature"
        elif scheme == "Image Darkness" and darkness is not None:
            growth_mode = "image"
        else:
            growth_mode = "uniform"  # Image Darkness without an image falls back

        sim = _Growth(
            pts, closed,
            spacing=spacing,
            repulsion_radius=float(params.get("repulsion_radius_mm", 6.0)),
            attraction=float(params.get("attraction", 0.2)),
            repulsion=float(params.get("repulsion", 0.5)),
            alignment=float(params.get("alignment", 0.3)),
            max_step=float(params.get("max_step_mm", 0.5)),
            jitter=jitter,
            growth_rate=float(params.get("growth_rate", 0.02)),
            max_nodes=int(params.get("max_nodes", 15000)),
            rng=rng,
            bounds=bounds,
            growth_mode=growth_mode,
            darkness=darkness,
        )

        result: list[Polyline] = []
        report_every = max(1, iterations // 50)
        for it in range(1, iterations + 1):
            if cancelled_callback and cancelled_callback():
                break
            sim.step()
            if record_every > 0 and it % record_every == 0 and it < iterations:
                result.append(sim.polyline())
            if progress_callback and it % report_every == 0:
                progress_callback(int(100 * it / iterations))
        result.append(sim.polyline())
        if progress_callback:
            progress_callback(100)
        return result

    # ------------------------------------------------------------------

    @staticmethod
    def _darkness_sampler(params: dict[str, Any], canvas: Canvas):
        """Return ``f(points) -> darkness in [0, 1]`` for the source image, or None.

        The image is mapped into the rect from :func:`compute_image_rect`
        (fit mode / size / offset params), so the panel's image-position
        controls apply; points outside the rect read as white (no growth).
        """
        source = params.get("_source_image")
        if source is None:
            return None
        gray = np.asarray(source)
        if gray.ndim == 3:
            from plottter.io.image_import import to_grayscale

            gray = to_grayscale(gray)
        gray = gray.astype(np.float32)
        h, w = gray.shape[:2]
        rx1, ry1, rx2, ry2 = compute_image_rect(
            str(params.get("image_fit_mode", "fill")), w, h, *canvas.drawing_area(),
            custom_w_mm=params.get("image_width_mm"),
            custom_h_mm=params.get("image_height_mm"),
            offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
            offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
        )
        rw, rh = max(rx2 - rx1, 1e-9), max(ry2 - ry1, 1e-9)

        def darkness(pts: np.ndarray) -> np.ndarray:
            u = (pts[:, 0] - rx1) / rw
            v = (pts[:, 1] - ry1) / rh
            inside = (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
            px = np.clip((u * w).astype(int), 0, w - 1)
            py = np.clip((v * h).astype(int), 0, h - 1)
            return np.where(inside, 1.0 - gray[py, px] / 255.0, 0.0)

        return darkness
