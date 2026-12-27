"""Flow-deformed circular scribble synthesis."""

from __future__ import annotations

import math
import random
import numpy as np

from plottter.circular_scribble.config.schema import ScribbleConfig
from plottter.circular_scribble.core.tone import ToneModel
from plottter.circular_scribble.core.types import Point, Polyline
from plottter.circular_scribble.flow.field import ContinuousFlowField


class ScribbleSynthesizer:
    def __init__(self, config: ScribbleConfig, tone: ToneModel) -> None:
        self.config = config
        self.tone = tone

    def synthesize(self, centers: list[Point], gray: np.ndarray, flow: ContinuousFlowField, seed: int) -> Polyline:
        if len(centers) < 2:
            return []
        rng = random.Random(seed ^ 0x5C11BB1E)
        angle_step = math.radians(max(1.0, float(self.config.angle_step_deg)))
        theta = rng.random() * math.tau
        out: Polyline = []

        for idx in range(len(centers) - 1):
            x0, y0 = centers[idx]
            x1, y1 = centers[idx + 1]
            dx, dy = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len <= 1e-8:
                continue
            t = 0.0
            while t < 1.0:
                cx = x0 + dx * t
                cy = y0 + dy * t
                lum = self.tone.luminance(gray, cx, cy)
                if self.config.skip_background and lum >= self.config.background_luminance:
                    t += max(1.0, self.tone.config.max_speed_px * 2.0) / seg_len
                    continue
                radius = self.tone.radius_at_luminance(lum)
                speed = self.tone.speed_at_luminance(lum)
                fx, fy = flow.sample(cx, cy)
                # Blend path tangent and image-structure tangent for coherence.
                tx, ty = dx / seg_len, dy / seg_len
                bw = float(np.clip(self.config.flow_weight, 0.0, 1.0))
                ox = (1.0 - bw) * tx + bw * fx
                oy = (1.0 - bw) * ty + bw * fy
                om = math.hypot(ox, oy)
                if om <= 1e-8:
                    ox, oy = 1.0, 0.0
                else:
                    ox, oy = ox / om, oy / om
                nx, ny = -oy, ox
                jitter = 1.0 + rng.uniform(-self.config.radial_jitter, self.config.radial_jitter)
                r_major = radius * jitter
                r_minor = radius * (1.0 - self.config.eccentricity * bw) * (2.0 - jitter)
                phase_noise = rng.uniform(-1.0, 1.0) * self.config.noise_weight
                ct = math.cos(theta + phase_noise)
                st = math.sin(theta + phase_noise)
                out.append((cx + ox * r_major * ct + nx * r_minor * st, cy + oy * r_major * ct + ny * r_minor * st))
                theta += angle_step * (0.82 + 0.36 * (1.0 - lum))
                t += max(0.05, speed) / seg_len

        return out


def chaikin(path: Polyline, iterations: int = 1) -> Polyline:
    if len(path) < 3:
        return list(path)
    pts = list(path)
    for _ in range(max(0, iterations)):
        new_pts: Polyline = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            q = (0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1])
            r = (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])
            new_pts.extend([q, r])
        new_pts.append(pts[-1])
        pts = new_pts
    return pts
