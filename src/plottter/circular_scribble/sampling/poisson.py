"""Adaptive Poisson disk and importance sampling."""

from __future__ import annotations

import math
import random
import numpy as np

from plottter.circular_scribble.config.schema import SamplingConfig
from plottter.circular_scribble.core.tone import ToneModel
from plottter.circular_scribble.core.types import FeatureMap, Sample
from plottter.circular_scribble.utils.spatial_hash import SpatialHashGrid


class AdaptivePoissonSampler:
    def __init__(self, config: SamplingConfig, tone: ToneModel) -> None:
        self.config = config
        self.tone = tone

    def sample(self, gray: np.ndarray, features: FeatureMap, seed: int) -> list[Sample]:
        h, w = gray.shape[:2]
        rng = random.Random(seed)
        density = self.tone.density_map(gray)
        # Feature confidence increases sampling around eyes/edges/contours.
        importance = np.clip(0.82 * density + 0.18 * features.edge_confidence, 0.0, 1.0)
        total_importance = float(importance.sum())
        if total_importance <= 1e-8:
            return []

        flat = (importance.ravel() / total_importance).astype(np.float64)
        cdf = np.cumsum(flat)
        grid = SpatialHashGrid(self.tone.config.min_spacing_px / math.sqrt(2.0))
        samples: list[Sample] = []
        max_attempts = max(100, int(self.config.target_samples * self.config.max_attempt_factor))

        for _ in range(max_attempts):
            if len(samples) >= self.config.target_samples:
                break
            idx = int(np.searchsorted(cdf, rng.random(), side="right"))
            idx = min(idx, h * w - 1)
            y, x = divmod(idx, w)
            px = min(w - 1.0, max(0.0, x + rng.random() - 0.5))
            py = min(h - 1.0, max(0.0, y + rng.random() - 0.5))
            lum = self.tone.luminance(gray, px, py)
            spacing = self.tone.spacing_at_luminance(lum)
            radius = self.tone.radius_at_luminance(lum)
            edge = float(features.edge_confidence[int(py), int(px)])

            if edge > 0.92 and rng.random() < self.config.edge_rejection_weight:
                continue
            if grid.has_collision((px, py), spacing, radius * 0.35):
                continue
            grid.add((px, py), radius * 0.35)
            samples.append(Sample(px, py, radius, spacing, lum, edge))

        return samples

    def segment_crosses_strong_edge(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        features: FeatureMap,
        threshold: float = 0.72,
    ) -> bool:
        steps = max(2, int(self.config.edge_crossing_samples))
        for t in np.linspace(0.0, 1.0, steps):
            x = int(np.clip(a[0] + (b[0] - a[0]) * float(t), 0, features.edge_confidence.shape[1] - 1))
            y = int(np.clip(a[1] + (b[1] - a[1]) * float(t), 0, features.edge_confidence.shape[0] - 1))
            if float(features.edge_confidence[y, x]) >= threshold:
                return True
        return False
