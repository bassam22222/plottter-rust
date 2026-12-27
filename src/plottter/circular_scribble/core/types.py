"""Shared value objects for the circular scribble engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

Point = tuple[float, float]
Polyline = list[Point]


@dataclass(slots=True)
class PreprocessedImage:
    gray: np.ndarray
    source_shape: tuple[int, int]
    scale: float


@dataclass(slots=True)
class FeatureMap:
    sobel_x: np.ndarray
    sobel_y: np.ndarray
    magnitude: np.ndarray
    orientation: np.ndarray
    tensor_jxx: np.ndarray
    tensor_jxy: np.ndarray
    tensor_jyy: np.ndarray
    edge_confidence: np.ndarray
    local_contrast: np.ndarray
    laplacian: np.ndarray


@dataclass(slots=True)
class Sample:
    x: float
    y: float
    radius: float
    spacing: float
    luminance: float
    edge_confidence: float
