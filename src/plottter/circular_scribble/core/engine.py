"""High-level circular scribble engine orchestration."""

from __future__ import annotations

import numpy as np

from plottter.circular_scribble.config.schema import CircularScribbleConfig
from plottter.circular_scribble.core.features import FeatureExtractor
from plottter.circular_scribble.core.image_pipeline import ImagePipeline
from plottter.circular_scribble.core.scribble import ScribbleSynthesizer, chaikin
from plottter.circular_scribble.core.tone import ToneModel
from plottter.circular_scribble.core.types import Polyline, PreprocessedImage
from plottter.circular_scribble.flow.field import FlowFieldBuilder
from plottter.circular_scribble.optimization.path_optimizer import PathOptimizer
from plottter.circular_scribble.sampling.poisson import AdaptivePoissonSampler


class CircularScribbleEngine:
    """End-to-end tone- and feature-aware circular scribble generator."""

    def __init__(self, config: CircularScribbleConfig | None = None) -> None:
        self.config = config or CircularScribbleConfig()
        self.pipeline = ImagePipeline(self.config.preprocess)
        self.features = FeatureExtractor(self.config.features)
        self.tone = ToneModel(self.config.tone)
        self.flow = FlowFieldBuilder(self.config.flow, max_workers=self.config.max_workers)
        self.sampler = AdaptivePoissonSampler(self.config.sampling, self.tone)
        self.optimizer = PathOptimizer(self.config.optimization)
        self.synthesizer = ScribbleSynthesizer(self.config.scribble, self.tone)

    def generate_from_array(self, image: np.ndarray) -> Polyline:
        preprocessed = self.pipeline.process(image)
        return self.generate_from_preprocessed(preprocessed)

    def generate_from_preprocessed(self, image: PreprocessedImage) -> Polyline:
        feature_map = self.features.compute(image.gray)
        flow = self.flow.build(image.gray, feature_map)
        samples = self.sampler.sample(image.gray, feature_map, self.config.seed)
        if len(samples) < 2:
            return []
        center_path = self.optimizer.order_samples(samples)
        scribble = self.synthesizer.synthesize(center_path, image.gray, flow, self.config.seed)
        return chaikin(scribble, iterations=max(0, int(self.config.scribble.smoothing_steps // 3)))
