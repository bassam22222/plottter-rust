"""Image loading and preprocessing for circular scribble art."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from plottter.circular_scribble.config.schema import PreprocessConfig
from plottter.circular_scribble.core.types import PreprocessedImage
from plottter.io.image_import import load_image, to_grayscale


class ImagePipeline:
    """High-quality deterministic preprocessing pipeline."""

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config

    def load(self, path: str | Path) -> PreprocessedImage:
        return self.process(load_image(str(path)))

    def process(self, image: np.ndarray) -> PreprocessedImage:
        import cv2

        gray = to_grayscale(image)
        original_h, original_w = gray.shape[:2]
        longest = max(original_h, original_w)
        target = int(np.clip(self.config.resize_longest_side, 1800, 2500))
        scale = target / float(longest) if longest > 0 and longest != target else 1.0
        if abs(scale - 1.0) > 1e-6:
            new_w = max(1, int(round(original_w * scale)))
            new_h = max(1, int(round(original_h * scale)))
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)

        clahe_grid = max(2, int(self.config.clahe_tile_grid_size))
        clahe = cv2.createCLAHE(
            clipLimit=max(0.1, float(self.config.clahe_clip_limit)),
            tileGridSize=(clahe_grid, clahe_grid),
        )
        gray = clahe.apply(gray)

        d = max(1, int(self.config.bilateral_diameter))
        if d % 2 == 0:
            d += 1
        gray = cv2.bilateralFilter(
            gray,
            d=d,
            sigmaColor=float(self.config.bilateral_sigma_color),
            sigmaSpace=float(self.config.bilateral_sigma_space),
        )

        if self.config.gaussian_sigma > 0:
            gray = cv2.GaussianBlur(gray, (0, 0), float(self.config.gaussian_sigma))

        if abs(self.config.gamma - 1.0) > 1e-6:
            inv = max(1e-4, float(self.config.gamma))
            lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
            gray = lut[gray]

        gray_f = gray.astype(np.float32) / 255.0
        sigma = max(1.0, float(self.config.adaptive_norm_sigma))
        local_mean = cv2.GaussianBlur(gray_f, (0, 0), sigma)
        local_sq = cv2.GaussianBlur(gray_f * gray_f, (0, 0), sigma)
        local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 1e-5))
        normalized = 0.5 + (gray_f - local_mean) / (3.5 * local_std + 1e-5)
        blended = 0.72 * gray_f + 0.28 * np.clip(normalized, 0.0, 1.0)
        gray = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
        return PreprocessedImage(gray=gray, source_shape=(original_h, original_w), scale=scale)
