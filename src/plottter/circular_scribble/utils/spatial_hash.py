"""Spatial hash grid used by sampling and collision tests."""

from __future__ import annotations

from collections import defaultdict
import math

from plottter.circular_scribble.core.types import Point


class SpatialHashGrid:
    def __init__(self, cell_size: float) -> None:
        self.cell_size = max(1e-6, float(cell_size))
        self._cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.points: list[Point] = []
        self.radii: list[float] = []

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self.cell_size), math.floor(y / self.cell_size))

    def add(self, point: Point, radius: float = 0.0) -> int:
        idx = len(self.points)
        self.points.append(point)
        self.radii.append(float(radius))
        self._cells[self._key(point[0], point[1])].append(idx)
        return idx

    def nearby_indices(self, point: Point, distance: float) -> list[int]:
        cx, cy = self._key(point[0], point[1])
        reach = max(1, int(math.ceil(distance / self.cell_size)))
        out: list[int] = []
        for yy in range(cy - reach, cy + reach + 1):
            for xx in range(cx - reach, cx + reach + 1):
                out.extend(self._cells.get((xx, yy), ()))
        return out

    def has_collision(self, point: Point, spacing: float, radius: float = 0.0) -> bool:
        limit = max(spacing, radius)
        for idx in self.nearby_indices(point, limit + self.cell_size):
            qx, qy = self.points[idx]
            min_dist = max(spacing, radius + self.radii[idx])
            if (point[0] - qx) ** 2 + (point[1] - qy) ** 2 < min_dist * min_dist:
                return True
        return False
