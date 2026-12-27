"""Small interpolation helpers."""

from __future__ import annotations

import numpy as np


def bilinear(field: np.ndarray, x: float, y: float) -> float:
    h, w = field.shape[:2]
    x = float(np.clip(x, 0.0, w - 1.0))
    y = float(np.clip(y, 0.0, h - 1.0))
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx = x - x0
    ty = y - y0
    a = (1.0 - tx) * float(field[y0, x0]) + tx * float(field[y0, x1])
    b = (1.0 - tx) * float(field[y1, x0]) + tx * float(field[y1, x1])
    return (1.0 - ty) * a + ty * b
