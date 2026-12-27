"""Production circular scribble art engine.

The package is intentionally split along the processing pipeline so the CPU
implementation can later be replaced module-by-module by GPU kernels.
"""

from plottter.circular_scribble.config.schema import CircularScribbleConfig
from plottter.circular_scribble.core.engine import CircularScribbleEngine

__all__ = ["CircularScribbleConfig", "CircularScribbleEngine"]
