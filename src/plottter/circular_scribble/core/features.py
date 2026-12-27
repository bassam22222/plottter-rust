"""Feature extraction for tone- and feature-aware scribble generation."""

from __future__ import annotations

import numpy as np

from plottter.circular_scribble.config.schema import FeatureConfig
from plottter.circular_scribble.core.types import FeatureMap


class FeatureExtractor:
    def __init__(self, config: FeatureConfig) -> None:
        self.config = config

    def compute(self, gray: np.ndarray) -> FeatureMap:
        import cv2

        gray_f = gray.astype(np.float32) / 255.0
        sobel_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=5)
        sobel_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=5)
        magnitude = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)
        mag_max = float(magnitude.max())
        if mag_max > 1e-8:
            magnitude = magnitude / mag_max

        sigma = max(0.1, float(self.config.tensor_sigma))
        gx = cv2.GaussianBlur(sobel_x, (0, 0), sigma)
        gy = cv2.GaussianBlur(sobel_y, (0, 0), sigma)
        integ = max(0.1, float(self.config.tensor_integration_sigma))
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), integ)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), integ)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), integ)

        # Dominant structure tangent: minor eigenvector of the structure tensor.
        orientation = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + (np.pi * 0.5)

        edges = cv2.Canny(gray, int(self.config.edge_low), int(self.config.edge_high)).astype(np.float32) / 255.0
        edge_confidence = np.maximum(edges, magnitude)
        edge_confidence = cv2.GaussianBlur(edge_confidence, (0, 0), 1.1)
        edge_confidence = np.clip(edge_confidence, 0.0, 1.0).astype(np.float32)

        c_sigma = max(0.5, float(self.config.contrast_sigma))
        mean = cv2.GaussianBlur(gray_f, (0, 0), c_sigma)
        mean_sq = cv2.GaussianBlur(gray_f * gray_f, (0, 0), c_sigma)
        local_contrast = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
        lc_max = float(local_contrast.max())
        if lc_max > 1e-8:
            local_contrast = local_contrast / lc_max

        laplacian = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
        return FeatureMap(
            sobel_x=sobel_x.astype(np.float32),
            sobel_y=sobel_y.astype(np.float32),
            magnitude=magnitude.astype(np.float32),
            orientation=orientation.astype(np.float32),
            tensor_jxx=jxx.astype(np.float32),
            tensor_jxy=jxy.astype(np.float32),
            tensor_jyy=jyy.astype(np.float32),
            edge_confidence=edge_confidence,
            local_contrast=local_contrast.astype(np.float32),
            laplacian=laplacian.astype(np.float32),
        )
