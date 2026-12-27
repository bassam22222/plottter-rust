"""JSON-serialisable configuration for the circular scribble engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PreprocessConfig:
    resize_longest_side: int = 2200
    clahe_clip_limit: float = 2.2
    clahe_tile_grid_size: int = 8
    bilateral_diameter: int = 7
    bilateral_sigma_color: float = 32.0
    bilateral_sigma_space: float = 7.0
    gaussian_sigma: float = 0.65
    gamma: float = 1.0
    adaptive_norm_sigma: float = 48.0


@dataclass(slots=True)
class FeatureConfig:
    tensor_sigma: float = 2.0
    tensor_integration_sigma: float = 6.0
    edge_low: int = 40
    edge_high: int = 140
    contrast_sigma: float = 7.0


@dataclass(slots=True)
class FlowConfig:
    etf_iterations: int = 5
    etf_sigma: float = 5.0
    diffusion_iterations: int = 4
    diffusion_sigma: float = 1.2
    feature_weight: float = 0.82


@dataclass(slots=True)
class ToneConfig:
    min_radius_px: float = 2.0
    max_radius_px: float = 20.0
    min_spacing_px: float = 4.0
    max_spacing_px: float = 28.0
    min_speed_px: float = 1.2
    max_speed_px: float = 14.0
    density_gamma: float = 1.85
    radius_gamma: float = 1.35


@dataclass(slots=True)
class SamplingConfig:
    target_samples: int = 4200
    candidates_per_active: int = 18
    edge_rejection_weight: float = 0.82
    edge_crossing_samples: int = 7
    max_attempt_factor: int = 55


@dataclass(slots=True)
class ScribbleConfig:
    angle_step_deg: float = 16.0
    flow_weight: float = 0.78
    noise_weight: float = 0.13
    radial_jitter: float = 0.12
    eccentricity: float = 0.22
    smoothing_steps: int = 6
    skip_background: bool = True
    background_luminance: float = 0.985


@dataclass(slots=True)
class OptimizationConfig:
    grid_size: int = 12
    two_opt_iterations: int = 3
    turn_weight: float = 0.12
    max_two_opt_points: int = 6500


@dataclass(slots=True)
class SvgConfig:
    stroke_width_mm: float = 0.28
    precision: int = 3
    page: str = "A4"
    fit_margin_mm: float = 10.0
    split_layers: bool = False


@dataclass(slots=True)
class CircularScribbleConfig:
    seed: int = 42
    max_workers: int | None = None
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    tone: ToneConfig = field(default_factory=ToneConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    scribble: ScribbleConfig = field(default_factory=ScribbleConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    svg: SvgConfig = field(default_factory=SvgConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "CircularScribbleConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CircularScribbleConfig":
        kwargs = dict(data)
        for key, typ in (
            ("preprocess", PreprocessConfig),
            ("features", FeatureConfig),
            ("flow", FlowConfig),
            ("tone", ToneConfig),
            ("sampling", SamplingConfig),
            ("scribble", ScribbleConfig),
            ("optimization", OptimizationConfig),
            ("svg", SvgConfig),
        ):
            if isinstance(kwargs.get(key), dict):
                kwargs[key] = typ(**kwargs[key])
        return cls(**kwargs)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
