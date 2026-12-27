from __future__ import annotations

import numpy as np

from plottter.circular_scribble.config.schema import CircularScribbleConfig
from plottter.circular_scribble.core.engine import CircularScribbleEngine
from plottter.circular_scribble.core.features import FeatureExtractor
from plottter.circular_scribble.core.tone import ToneModel
from plottter.circular_scribble.flow.field import FlowFieldBuilder
from plottter.circular_scribble.sampling.poisson import AdaptivePoissonSampler
from plottter.circular_scribble.svg.exporter import SvgPathExporter


def _gradient(h: int = 64, w: int = 96) -> np.ndarray:
    return np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))


def _edge(h: int = 64, w: int = 64) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint8)
    img[:, w // 2 :] = 255
    return img


def test_config_round_trips_json(tmp_path):
    cfg = CircularScribbleConfig(seed=123)
    cfg.tone.min_radius_px = 1.5
    path = tmp_path / "scribble.json"
    cfg.to_json(path)
    loaded = CircularScribbleConfig.from_json(path)
    assert loaded.seed == 123
    assert loaded.tone.min_radius_px == 1.5


def test_feature_extractor_computes_expected_maps():
    cfg = CircularScribbleConfig()
    features = FeatureExtractor(cfg.features).compute(_edge())
    assert features.sobel_x.shape == (64, 64)
    assert features.edge_confidence.max() > 0.5
    assert np.isfinite(features.orientation).all()


def test_flow_field_follows_vertical_edge_tangent():
    cfg = CircularScribbleConfig()
    img = _edge()
    features = FeatureExtractor(cfg.features).compute(img)
    flow = FlowFieldBuilder(cfg.flow).build(img, features)
    vx, vy = flow.sample(32, 32)
    assert abs(vy) >= abs(vx)


def test_adaptive_sampler_places_more_points_in_dark_half():
    cfg = CircularScribbleConfig(seed=7)
    cfg.sampling.target_samples = 300
    cfg.tone.min_spacing_px = 2.5
    cfg.tone.max_spacing_px = 12.0
    img = _gradient()
    features = FeatureExtractor(cfg.features).compute(img)
    samples = AdaptivePoissonSampler(cfg.sampling, ToneModel(cfg.tone)).sample(img, features, cfg.seed)
    left = sum(1 for s in samples if s.x < img.shape[1] / 2)
    right = len(samples) - left
    assert left > right


def test_engine_output_is_deterministic_and_continuous():
    img = _gradient(48, 72)
    cfg = CircularScribbleConfig(seed=11)
    cfg.preprocess.resize_longest_side = 72
    cfg.sampling.target_samples = 120
    cfg.optimization.two_opt_iterations = 1
    a = CircularScribbleEngine(cfg).generate_from_array(img)
    b = CircularScribbleEngine(cfg).generate_from_array(img)
    assert a == b
    assert len(a) > 100


def test_svg_export_writes_single_path(tmp_path):
    out = tmp_path / "out.svg"
    SvgPathExporter(CircularScribbleConfig().svg).export([(0, 0), (1.2, 3.4), (5.6, 7.8)], out)
    text = out.read_text(encoding="utf-8")
    assert text.count("<path") == 1
    assert "M 0.000 0.000 L 1.200 3.400" in text
