"""SpaceColonizationGenerator — trees, roots, veins and lightning grown toward
attractor points (Runions, Lane & Prusinkiewicz 2007).

Every iteration each attractor within the influence radius pulls its nearest
node; nodes grow a fixed step along the mean pull; attractors within the kill
radius disappear.  Branches come out as one polyline each (branch point to
tip), optionally thickened with parallel strokes by the pipe model.  See
``specs/space-colonization.md``.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from plottter.generators import register_generator
from plottter.generators._helpers import compute_image_rect
from plottter.generators.base import (
    BoolParam,
    ChoiceParam,
    FloatParam,
    Generator,
    IntParam,
    Parameter,
    Preset,
)
from plottter.models import Canvas, Polyline


class Tree:
    """Node arrays for one space-colonization run."""

    def __init__(self, roots: list[tuple[float, float]]) -> None:
        self.x: list[float] = [r[0] for r in roots]
        self.y: list[float] = [r[1] for r in roots]
        self.parent: list[int] = [-1] * len(roots)

    def __len__(self) -> int:
        return len(self.x)

    def positions(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def add(self, x: float, y: float, parent: int) -> int:
        self.x.append(x)
        self.y.append(y)
        self.parent.append(parent)
        return len(self.x) - 1

    def children(self) -> list[list[int]]:
        kids: list[list[int]] = [[] for _ in range(len(self))]
        for i, p in enumerate(self.parent):
            if p >= 0:
                kids[p].append(i)
        return kids

    def branches(self) -> list[list[int]]:
        """Node-index chains: each starts at a root or just after a branch
        point (including the branch point itself so strokes connect) and runs
        to the next branch point or tip."""
        kids = self.children()
        out: list[list[int]] = []
        for i in range(len(self)):
            p = self.parent[i]
            if p == -1:
                chain = [i]
            elif len(kids[p]) >= 2:
                chain = [p, i]
            else:
                continue
            cur = i
            while len(kids[cur]) == 1:
                cur = kids[cur][0]
                chain.append(cur)
            if len(chain) >= 2:
                out.append(chain)
        return out

    def widths(self, tip: float, max_width: float, exponent: float = 2.0) -> list[float]:
        """Pipe-model widths: tips are *tip* wide, a parent is
        ``(Σ child^n)^(1/n)``, capped at *max_width*."""
        kids = self.children()
        w = [0.0] * len(self)
        for i in range(len(self) - 1, -1, -1):  # children are created after parents
            if not kids[i]:
                w[i] = tip
            else:
                w[i] = min(max_width, sum(w[c] ** exponent for c in kids[i]) ** (1.0 / exponent))
        return w


def grow(
    tree: Tree,
    attractors: np.ndarray,
    *,
    segment: float,
    influence: float,
    kill: float,
    tropism: float = 0.0,
    max_nodes: int = 8000,
    max_iterations: int = 3000,
    rng: np.random.Generator,
    progress_callback: Any = None,
    cancelled_callback: Any = None,
) -> np.ndarray:
    """Run the colonization until no attractor can be reached; returns the
    attractors that survived."""
    from scipy.spatial import cKDTree

    attractors = np.asarray(attractors, dtype=np.float64).reshape(-1, 2)
    n_start = max(1, len(attractors))
    for it in range(max_iterations):
        if cancelled_callback and cancelled_callback():
            break
        if len(attractors) == 0 or len(tree) >= max_nodes:
            break
        pos = tree.positions()
        dist, nearest = cKDTree(pos).query(attractors, k=1)
        influenced = dist <= influence
        if not np.any(influenced):
            break
        idx = nearest[influenced]
        vec = attractors[influenced] - pos[idx]
        vec /= np.maximum(np.linalg.norm(vec, axis=1), 1e-9)[:, None]
        n = len(tree)
        sum_x = np.bincount(idx, weights=vec[:, 0], minlength=n)
        sum_y = np.bincount(idx, weights=vec[:, 1], minlength=n)
        active = np.nonzero((sum_x != 0.0) | (sum_y != 0.0))[0]
        grew = 0
        for i in active:
            dx, dy = sum_x[i], sum_y[i] + tropism
            dx += rng.normal(0.0, 0.05)
            dy += rng.normal(0.0, 0.05)
            norm = math.hypot(dx, dy)
            if norm < 1e-9:
                continue
            tree.add(pos[i, 0] + dx / norm * segment, pos[i, 1] + dy / norm * segment, int(i))
            grew += 1
            if len(tree) >= max_nodes:
                break
        if grew == 0:
            break
        # Kill attractors reached by the new nodes.
        new_pos = tree.positions()[n:]
        if len(new_pos):
            d_new, _ = cKDTree(new_pos).query(attractors, k=1)
            attractors = attractors[d_new > kill]
        if progress_callback and it % 5 == 0:
            progress_callback(int(10 + 70 * (1.0 - len(attractors) / n_start)))
    return attractors


def _attractors_in_region(
    region: str,
    rect: tuple[float, float, float, float],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    x1, y1, x2, y2 = rect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = (x2 - x1) / 2, (y2 - y1) / 2
    if region == "Rectangle":
        return np.column_stack([rng.uniform(x1, x2, n), rng.uniform(y1, y2, n)])
    # Ellipse / circle: uniform in area.
    if region == "Circle":
        rx = ry = min(rx, ry)
    r = np.sqrt(rng.random(n))
    t = rng.uniform(0.0, 2.0 * math.pi, n)
    return np.column_stack([cx + rx * r * np.cos(t), cy + ry * r * np.sin(t)])


@register_generator
class SpaceColonizationGenerator(Generator):
    """Trees, roots, veins and lightning by space colonization."""

    name = "Space Colonization"
    category = "math"
    uses_source_image = True  # optional: attractors from the image's dark pixels

    def get_parameters(self) -> list[Parameter]:
        return [
            ChoiceParam(
                name="region", label="Attractor Region",
                choices=["Crown Ellipse", "Rectangle", "Circle", "Image Darkness"], default="Crown Ellipse",
                description="Where the attractor points lie: a crown shape above the root, or the loaded image's dark pixels.",
            ),
            IntParam(name="attractors", label="Attractors", min=100, max=20000, step=100, default=1500,
                     description="Number of attractor points; more = denser branching."),
            FloatParam(name="region_width_pct", label="Region Width (%)", min=10.0, max=100.0, step=5.0, default=70.0,
                       visible_when={"region": ["Crown Ellipse", "Rectangle", "Circle"]},
                       description="Crown width as a percentage of the drawing area."),
            FloatParam(name="region_height_pct", label="Region Height (%)", min=10.0, max=100.0, step=5.0, default=60.0,
                       visible_when={"region": ["Crown Ellipse", "Rectangle", "Circle"]},
                       description="Crown height as a percentage of the drawing area (crown sits above the root)."),
            ChoiceParam(
                name="root_position", label="Root",
                choices=["Bottom Centre", "Bottom Spread", "Top Centre", "Centre"], default="Bottom Centre",
                description="Where growth starts.",
            ),
            IntParam(name="roots", label="Root Count", min=1, max=8, step=1, default=1,
                     visible_when={"root_position": ["Bottom Spread"]}),
            FloatParam(name="segment_mm", label="Segment (mm)", min=0.5, max=10.0, step=0.1, default=2.0,
                       description="Growth step per iteration; sets the branch resolution."),
            FloatParam(name="influence_mm", label="Influence Radius (mm)", min=2.0, max=150.0, step=1.0, default=30.0,
                       description="An attractor pulls on the nearest node only within this distance."),
            FloatParam(name="kill_mm", label="Kill Radius (mm)", min=0.5, max=40.0, step=0.5, default=4.0,
                       description="Attractors this close to a node are consumed. Smaller = finer, denser twigs."),
            FloatParam(name="tropism", label="Tropism", min=-1.0, max=1.0, step=0.05, default=-0.1,
                       description="Constant pull: negative = toward the top of the page (trees), positive = downward (roots)."),
            IntParam(name="max_nodes", label="Max Nodes", min=200, max=50000, step=100, default=8000, randomizable=False),
            BoolParam(name="thickness", label="Branch Thickness", default=False,
                      description="Thicken branches toward the trunk with parallel strokes (pipe model)."),
            FloatParam(name="tip_width_mm", label="Tip Width (mm)", min=0.1, max=3.0, step=0.1, default=0.3,
                       visible_when={"thickness": [True]}),
            FloatParam(name="max_width_mm", label="Trunk Width (mm)", min=0.5, max=20.0, step=0.5, default=4.0,
                       visible_when={"thickness": [True]}),
            FloatParam(name="stroke_spacing_mm", label="Stroke Spacing (mm)", min=0.2, max=2.0, step=0.1, default=0.5,
                       visible_when={"thickness": [True]}),
            IntParam(name="smooth_iterations", label="Smoothing", min=0, max=4, step=1, default=1,
                     description="Chaikin passes that round the branch polylines."),
            IntParam(name="seed", label="Random Seed", min=0, max=99999, step=1, default=5, randomizable=False),
        ]

    def get_presets(self) -> list[Preset]:
        base = {p.name: p.default for p in self.get_parameters()}

        def preset(name: str, description: str, **over: Any) -> Preset:
            params = dict(base)
            params.update(over)
            return Preset(name=name, params=params, description=description)

        return [
            preset("Oak", "A broad crown on a short trunk."),
            preset("Poplar", "Tall and narrow.", region="Rectangle", region_width_pct=25.0, region_height_pct=85.0, tropism=-0.3, kill_mm=3.0),
            preset("Root System", "Roots spreading down from a point at the top.", region="Circle", root_position="Top Centre", tropism=0.3, region_width_pct=80.0, region_height_pct=80.0, kill_mm=3.0),
            preset("Lightning", "A few long jagged bolts from the top.", root_position="Top Centre", region="Rectangle", region_width_pct=60.0, region_height_pct=90.0, attractors=300, kill_mm=12.0, influence_mm=120.0, segment_mm=4.0, tropism=0.4, smooth_iterations=0),
            preset("Veins", "Dense venation filling an ellipse.", attractors=6000, kill_mm=2.0, influence_mm=12.0, segment_mm=1.0, tropism=0.0),
            preset("Thick Trunk", "Pipe-model thickness with parallel strokes.", thickness=True, max_width_mm=6.0, attractors=1200),
            preset("Image Fill", "Branches grow into the loaded image's dark areas.", region="Image Darkness", attractors=4000, kill_mm=2.5, influence_mm=20.0, segment_mm=1.5, tropism=0.0, root_position="Centre"),
        ]

    # ------------------------------------------------------------------

    def generate(
        self,
        params: dict[str, Any],
        canvas: Canvas,
        progress_callback: Any = None,
        cancelled_callback: Any = None,
    ) -> list[Polyline]:
        seed = int(params.get("seed", 5))
        rng = np.random.default_rng(seed)
        x1, y1, x2, y2 = canvas.drawing_area()
        w, h = x2 - x1, y2 - y1
        n_attr = int(params.get("attractors", 1500))
        region = str(params.get("region", "Crown Ellipse"))
        root_pos = str(params.get("root_position", "Bottom Centre"))

        # Attractors.
        source = params.get("_source_image")
        if region == "Image Darkness" and source is not None:
            attractors = self._image_attractors(source, params, canvas, n_attr, seed)
        else:
            if region == "Image Darkness":
                region = "Crown Ellipse"  # no image loaded
            rw = w * float(params.get("region_width_pct", 70.0)) / 100.0
            rh = h * float(params.get("region_height_pct", 60.0)) / 100.0
            if region == "Circle":
                rw = rh = min(rw, rh)
            cx = (x1 + x2) / 2
            # The region's near edge sits a short way from the root so the
            # first attractors are always within the influence radius.
            gap = 0.04 * h
            if root_pos == "Top Centre":
                rect = (cx - rw / 2, y1 + gap, cx + rw / 2, min(y2, y1 + gap + rh))
            elif root_pos == "Centre":
                cy = (y1 + y2) / 2
                rect = (cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2)
            else:
                rect = (cx - rw / 2, max(y1, y2 - gap - rh), cx + rw / 2, y2 - gap)
            attractors = _attractors_in_region(region, rect, n_attr, rng)

        # Roots.
        n_roots = int(params.get("roots", 1)) if root_pos == "Bottom Spread" else 1
        if root_pos == "Top Centre":
            roots = [((x1 + x2) / 2, y1 + 0.02 * h)]
        elif root_pos == "Centre":
            roots = [((x1 + x2) / 2, (y1 + y2) / 2)]
        elif root_pos == "Bottom Spread":
            xs = np.linspace(x1 + 0.1 * w, x2 - 0.1 * w, n_roots) if n_roots > 1 else [(x1 + x2) / 2]
            roots = [(float(x), y2 - 0.02 * h) for x in xs]
        else:
            roots = [((x1 + x2) / 2, y2 - 0.02 * h)]
        tree = Tree(roots)
        if progress_callback:
            progress_callback(10)

        grow(
            tree, attractors,
            segment=float(params.get("segment_mm", 2.0)),
            influence=float(params.get("influence_mm", 30.0)),
            kill=float(params.get("kill_mm", 4.0)),
            tropism=float(params.get("tropism", -0.1)),
            max_nodes=int(params.get("max_nodes", 8000)),
            rng=rng,
            progress_callback=progress_callback,
            cancelled_callback=cancelled_callback,
        )
        if cancelled_callback and cancelled_callback():
            return []

        chains = tree.branches()
        paths: list[Polyline] = [[(tree.x[i], tree.y[i]) for i in chain] for chain in chains]
        smooth = int(params.get("smooth_iterations", 1))
        if smooth > 0:
            from .contour._smoothing import _chaikin_smooth

            paths = [_chaikin_smooth(p, smooth) for p in paths]

        if bool(params.get("thickness", False)) and paths:
            from plottter.processing.offset import offset_paths

            widths = tree.widths(float(params.get("tip_width_mm", 0.3)), float(params.get("max_width_mm", 4.0)))
            spacing = max(0.05, float(params.get("stroke_spacing_mm", 0.5)))
            thick: list[Polyline] = []
            for chain, path in zip(chains, paths):
                width = float(np.mean([widths[i] for i in chain]))
                per_side = int(round(width / spacing / 2.0))
                if per_side >= 1:
                    thick.extend(offset_paths([path], distance_mm=spacing, sides="both", count=per_side,
                                              join_style="round", include_original=True))
                else:
                    thick.append(path)
            paths = thick

        # Keep everything inside the drawing area.
        paths = [[(min(max(x, x1), x2), min(max(y, y1), y2)) for x, y in p] for p in paths]
        if progress_callback:
            progress_callback(100)
        return [p for p in paths if len(p) >= 2]

    # ------------------------------------------------------------------

    @staticmethod
    def _image_attractors(source: np.ndarray, params: dict[str, Any], canvas: Canvas, n: int, seed: int) -> np.ndarray:
        """Attractors sampled from the image's dark pixels (stipple sampler), placed
        through compute_image_rect so the panel's image-position controls apply."""
        from plottter.generators.stipple import _weighted_sample_initial_points

        gray = np.asarray(source)
        if gray.ndim == 3:
            from plottter.io.image_import import to_grayscale

            gray = to_grayscale(gray)
        ih, iw = gray.shape[:2]
        pts = _weighted_sample_initial_points(gray, n, random.Random(seed))
        rx1, ry1, rx2, ry2 = compute_image_rect(
            str(params.get("image_fit_mode", "fill")), iw, ih, *canvas.drawing_area(),
            custom_w_mm=params.get("image_width_mm"),
            custom_h_mm=params.get("image_height_mm"),
            offset_x_mm=float(params.get("image_offset_x_mm", 0.0)),
            offset_y_mm=float(params.get("image_offset_y_mm", 0.0)),
        )
        xs = rx1 + pts[:, 0] / iw * (rx2 - rx1)
        ys = ry1 + pts[:, 1] / ih * (ry2 - ry1)
        return np.column_stack([xs, ys])
