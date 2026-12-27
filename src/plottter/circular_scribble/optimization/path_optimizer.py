"""Continuous-path optimisation for plotter-friendly output."""

from __future__ import annotations

import math
import numpy as np

from plottter.circular_scribble.config.schema import OptimizationConfig
from plottter.circular_scribble.core.types import Point, Sample


class PathOptimizer:
    def __init__(self, config: OptimizationConfig) -> None:
        self.config = config

    def order_samples(self, samples: list[Sample]) -> list[Point]:
        points = [(s.x, s.y) for s in samples]
        ordered = self.nearest_neighbor(points)
        if len(ordered) <= self.config.max_two_opt_points:
            ordered = self.two_opt(ordered, self.config.two_opt_iterations)
        return ordered

    def nearest_neighbor(self, points: list[Point]) -> list[Point]:
        n = len(points)
        if n <= 2:
            return list(points)
        pts = np.asarray(points, dtype=np.float64)
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(pts)
            used = np.zeros(n, dtype=bool)
            order = [0]
            used[0] = True
            current = 0
            for _ in range(n - 1):
                k = min(16, n)
                while True:
                    _, idxs = tree.query(pts[current], k=k)
                    for idx in np.atleast_1d(idxs):
                        i = int(idx)
                        if not used[i]:
                            used[i] = True
                            order.append(i)
                            current = i
                            break
                    else:
                        if k < n:
                            k = min(n, k * 2)
                            continue
                        d = np.sum((pts - pts[current]) ** 2, axis=1)
                        d[used] = np.inf
                        i = int(np.argmin(d))
                        used[i] = True
                        order.append(i)
                        current = i
                    break
            return [(float(pts[i, 0]), float(pts[i, 1])) for i in order]
        except Exception:
            remaining = set(range(1, n))
            order = [0]
            while remaining:
                last = pts[order[-1]]
                nxt = min(remaining, key=lambda i: float(np.sum((pts[i] - last) ** 2)))
                remaining.remove(nxt)
                order.append(nxt)
            return [(float(pts[i, 0]), float(pts[i, 1])) for i in order]

    def two_opt(self, path: list[Point], iterations: int) -> list[Point]:
        if len(path) < 5 or iterations <= 0:
            return list(path)
        best = list(path)
        n = len(best)
        for _ in range(iterations):
            improved = False
            # Deterministic sparse sweep; full O(n^2) is too expensive for art-scale paths.
            stride = max(1, n // 900)
            for i in range(1, n - 3, stride):
                a, b = best[i - 1], best[i]
                for j in range(i + 2, min(n - 1, i + 220), stride):
                    c, d = best[j], best[j + 1]
                    if self._dist(a, c) + self._dist(b, d) + self._turn_penalty(a, c, d) < self._dist(a, b) + self._dist(c, d):
                        best[i : j + 1] = reversed(best[i : j + 1])
                        improved = True
            if not improved:
                break
        return best

    def _dist(self, a: Point, b: Point) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _turn_penalty(self, a: Point, b: Point, c: Point) -> float:
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - b[0], c[1] - b[1]
        nu = math.hypot(ux, uy)
        nv = math.hypot(vx, vy)
        if nu < 1e-8 or nv < 1e-8:
            return 0.0
        cosang = max(-1.0, min(1.0, (ux * vx + uy * vy) / (nu * nv)))
        return float(self.config.turn_weight) * (1.0 - cosang)
