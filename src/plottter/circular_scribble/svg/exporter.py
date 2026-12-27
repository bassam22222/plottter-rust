"""Single-path plotter-friendly SVG exporter."""

from __future__ import annotations

from pathlib import Path

from plottter.circular_scribble.config.schema import SvgConfig
from plottter.circular_scribble.core.types import Polyline


class SvgPathExporter:
    PAGE_SIZES_MM = {"A4": (210.0, 297.0), "A3": (297.0, 420.0)}

    def __init__(self, config: SvgConfig) -> None:
        self.config = config

    def export(self, path: Polyline, destination: str | Path) -> None:
        width, height = self.PAGE_SIZES_MM.get(self.config.page.upper(), self.PAGE_SIZES_MM["A4"])
        precision = max(0, int(self.config.precision))
        d = self._path_data(path, precision)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" '
            f'viewBox="0 0 {width} {height}">\n'
            f'  <path d="{d}" fill="none" stroke="black" stroke-width="{self.config.stroke_width_mm}" '
            'stroke-linecap="round" stroke-linejoin="round"/>\n'
            '</svg>\n'
        )
        Path(destination).write_text(svg, encoding="utf-8")

    def _path_data(self, path: Polyline, precision: int) -> str:
        if not path:
            return ""
        fmt = f"{{:.{precision}f}}"
        parts = [f"M {fmt.format(path[0][0])} {fmt.format(path[0][1])}"]
        parts.extend(f"L {fmt.format(x)} {fmt.format(y)}" for x, y in path[1:])
        return " ".join(parts)
