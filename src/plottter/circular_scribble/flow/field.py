"""Continuous feature-preserving flow field."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np

from plottter.circular_scribble.config.schema import FlowConfig
from plottter.circular_scribble.core.types import FeatureMap
from plottter.circular_scribble.utils.interpolation import bilinear


class ContinuousFlowField:
    def __init__(self, vx: np.ndarray, vy: np.ndarray) -> None:
        mag = np.sqrt(vx * vx + vy * vy)
        self.vx = np.where(mag > 1e-8, vx / (mag + 1e-8), 1.0).astype(np.float32)
        self.vy = np.where(mag > 1e-8, vy / (mag + 1e-8), 0.0).astype(np.float32)

    @property
    def shape(self) -> tuple[int, int]:
        return self.vx.shape[:2]

    def sample(self, x: float, y: float) -> tuple[float, float]:
        vx = bilinear(self.vx, x, y)
        vy = bilinear(self.vy, x, y)
        mag = float(np.hypot(vx, vy))
        if mag <= 1e-8:
            return (1.0, 0.0)
        return (vx / mag, vy / mag)


class FlowFieldBuilder:
    def __init__(self, config: FlowConfig, max_workers: int | None = None) -> None:
        self.config = config
        self.max_workers = max_workers or max(1, min(4, os.cpu_count() or 1))

    def build(self, gray: np.ndarray, features: FeatureMap) -> ContinuousFlowField:
        import cv2

        tensor_vx = np.cos(features.orientation).astype(np.float32)
        tensor_vy = np.sin(features.orientation).astype(np.float32)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            etf_future = pool.submit(self._edge_tangent_flow, features)
            smooth_future = pool.submit(self._smooth_tensor, tensor_vx, tensor_vy)
            etf_vx, etf_vy = etf_future.result()
            tensor_vx, tensor_vy = smooth_future.result()

        edge = features.edge_confidence
        weight = np.clip(float(self.config.feature_weight) * edge + (1.0 - edge) * 0.35, 0.0, 1.0)
        vx = weight * etf_vx + (1.0 - weight) * tensor_vx
        vy = weight * etf_vy + (1.0 - weight) * tensor_vy

        for _ in range(max(0, int(self.config.diffusion_iterations))):
            sigma = max(0.1, float(self.config.diffusion_sigma))
            sx = cv2.GaussianBlur(vx, (0, 0), sigma)
            sy = cv2.GaussianBlur(vy, (0, 0), sigma)
            # Preserve high-confidence edge tangents while diffusing low-confidence regions.
            blend = np.clip(0.25 + 0.65 * (1.0 - edge), 0.0, 1.0)
            vx = (1.0 - blend) * vx + blend * sx
            vy = (1.0 - blend) * vy + blend * sy
            mag = np.sqrt(vx * vx + vy * vy)
            vx = np.where(mag > 1e-8, vx / (mag + 1e-8), vx)
            vy = np.where(mag > 1e-8, vy / (mag + 1e-8), vy)

        return ContinuousFlowField(vx.astype(np.float32), vy.astype(np.float32))

    def _smooth_tensor(self, vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        sigma = max(0.1, float(self.config.etf_sigma))
        sx = cv2.GaussianBlur(vx, (0, 0), sigma)
        sy = cv2.GaussianBlur(vy, (0, 0), sigma)
        mag = np.sqrt(sx * sx + sy * sy)
        return (
            np.where(mag > 1e-8, sx / (mag + 1e-8), 1.0).astype(np.float32),
            np.where(mag > 1e-8, sy / (mag + 1e-8), 0.0).astype(np.float32),
        )

    def _edge_tangent_flow(self, features: FeatureMap) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        mag = features.magnitude
        gx = features.sobel_x
        gy = features.sobel_y
        denom = np.sqrt(gx * gx + gy * gy) + 1e-8
        vx = (-gy / denom).astype(np.float32)
        vy = (gx / denom).astype(np.float32)
        sigma = max(0.1, float(self.config.etf_sigma))
        for _ in range(max(1, int(self.config.etf_iterations))):
            sx = cv2.GaussianBlur(vx * mag, (0, 0), sigma)
            sy = cv2.GaussianBlur(vy * mag, (0, 0), sigma)
            sm = cv2.GaussianBlur(mag, (0, 0), sigma) + 1e-6
            vx = sx / sm
            vy = sy / sm
            norm = np.sqrt(vx * vx + vy * vy)
            vx = np.where(norm > 1e-8, vx / (norm + 1e-8), vx)
            vy = np.where(norm > 1e-8, vy / (norm + 1e-8), vy)
        return vx.astype(np.float32), vy.astype(np.float32)
