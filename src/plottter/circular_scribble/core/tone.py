"""Continuous tone model for circular scribble art."""

from __future__ import annotations

import numpy as np

from plottter.circular_scribble.config.schema import ToneConfig


class ToneModel:
    def __init__(self, config: ToneConfig) -> None:
        self.config = config

    def luminance(self, gray: np.ndarray, x: float, y: float) -> float:
        h, w = gray.shape[:2]
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))
        return float(gray[iy, ix]) / 255.0

    def density_map(self, gray: np.ndarray) -> np.ndarray:
        lum = gray.astype(np.float32) / 255.0
        density = np.power(1.0 - lum, max(0.05, float(self.config.density_gamma)))
        return np.clip(density, 0.0, 1.0).astype(np.float32)

    def radius_at_luminance(self, luminance: float) -> float:
        t = float(np.clip(luminance, 0.0, 1.0)) ** max(0.05, self.config.radius_gamma)
        return self.config.min_radius_px + t * (self.config.max_radius_px - self.config.min_radius_px)

    def spacing_at_luminance(self, luminance: float) -> float:
        t = float(np.clip(luminance, 0.0, 1.0)) ** max(0.05, self.config.density_gamma)
        return self.config.min_spacing_px + t * (self.config.max_spacing_px - self.config.min_spacing_px)

    def speed_at_luminance(self, luminance: float) -> float:
        t = float(np.clip(luminance, 0.0, 1.0)) ** max(0.05, self.config.density_gamma)
        return self.config.min_speed_px + t * (self.config.max_speed_px - self.config.min_speed_px)
