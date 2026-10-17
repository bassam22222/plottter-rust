"""The example plugin (plugins/sunflower_halftone.py) and the plugin guide's
code samples (docs/plugins.md), so the guide can't drift from the API."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from plottter.generators import GENERATORS, load_plugins
from plottter.models import Canvas

_ROOT = Path(__file__).resolve().parent.parent
load_plugins(extra_dirs=[_ROOT / "plugins"])

_A4 = Canvas.from_preset("A4")


def _gen():
    return GENERATORS["Sunflower Halftone"]()


def _gradient(h: int = 100, w: int = 200) -> np.ndarray:
    """Black on the left fading to white on the right."""
    return np.tile(np.linspace(0, 255, w).astype(np.uint8), (h, 1))


def _dots(paths) -> list[tuple[float, float, float]]:
    """(centre x, centre y, radius) of each Circle-style dot."""
    out = []
    for p in paths:
        a = np.asarray(p)
        c = a[:-1].mean(axis=0) if len(a) > 2 else a[0]
        out.append((c[0], c[1], float(np.hypot(*(a[0] - c)))))
    return out


def test_registered_as_an_image_generator():
    gen = _gen()
    assert gen.category == "image"
    assert gen.uses_source_image
    names = {p.name for p in gen.get_parameters()}
    for preset in gen.get_presets():
        assert set(preset.params) <= names, preset.name


def test_no_image_draws_nothing():
    assert _gen().generate({}, _A4) == []


def test_darker_areas_get_bigger_dots_and_white_gets_none():
    paths = _gen().generate({"_source_image": _gradient(), "mark": "Circle"}, _A4)
    dots = _dots(paths)
    x1, _, x2, _ = _A4.drawing_area()
    third = (x2 - x1) / 3
    left = [r for x, _, r in dots if x < x1 + third]
    middle = [r for x, _, r in dots if x1 + third <= x < x2 - third]
    assert left and middle
    assert np.mean(left) > np.mean(middle)
    # The lightest strip (darkness < 0.08 by default) is left empty.
    assert all(x < x2 - 0.07 * (x2 - x1) for x, _, _ in dots)


def test_dots_follow_the_image_fit_controls():
    params = {
        "_source_image": np.zeros((50, 50), np.uint8),
        "image_fit_mode": "custom", "image_width_mm": 40.0, "image_height_mm": 40.0,
        "image_offset_x_mm": 30.0, "image_offset_y_mm": -20.0,
    }
    dots = _dots(_gen().generate(params, _A4))
    assert dots
    cx = _A4.width_mm / 2 + 30.0
    cy = _A4.height_mm / 2 - 20.0
    for x, y, _ in dots:
        assert abs(x - cx) <= 20.0 + 1e-6 and abs(y - cy) <= 20.0 + 1e-6


@pytest.mark.parametrize("mark", ["Circle", "Filled", "Cross"])
def test_each_dot_style_draws(mark):
    paths = _gen().generate({"_source_image": np.zeros((20, 20), np.uint8), "mark": mark}, _A4)
    assert paths
    per_dot = 2 if mark == "Cross" else 1
    circles = _gen().generate({"_source_image": np.zeros((20, 20), np.uint8)}, _A4)
    assert len(paths) == per_dot * len(circles)


def test_neighbouring_dots_are_about_spacing_apart():
    from scipy.spatial import cKDTree

    paths = _gen().generate(
        {"_source_image": np.zeros((50, 50), np.uint8), "spacing_mm": 4.0, "max_dot_pct": 10},
        _A4,
    )
    centres = np.array([(x, y) for x, y, _ in _dots(paths)])
    d, _ = cKDTree(centres).query(centres, k=2)
    assert np.median(d[:, 1]) == pytest.approx(4.0, rel=0.15)


def test_cancel_returns_nothing_and_progress_reaches_100():
    img = np.zeros((20, 20), np.uint8)
    assert _gen().generate({"_source_image": img}, _A4, cancelled_callback=lambda: True) == []
    seen: list[int] = []
    _gen().generate({"_source_image": img}, _A4, progress_callback=seen.append)
    assert seen[-1] == 100 and seen == sorted(seen)


# ----------------------------------------------------------------------
# docs/plugins.md code samples
# ----------------------------------------------------------------------


def _doc_samples() -> list[str]:
    text = (_ROOT / "docs" / "plugins.md").read_text()
    return re.findall(r"```python\n(.*?)```", text, re.S)


def test_guide_samples_compile():
    samples = _doc_samples()
    assert len(samples) >= 3
    for code in samples:
        compile(code, "docs/plugins.md", "exec")


def test_guide_plugins_work(tmp_path):
    from plottter.export.plugin import EXPORT_PLUGINS
    from plottter.processing.plugin import PROCESSING_PLUGINS

    registered = (set(GENERATORS), set(PROCESSING_PLUGINS), set(EXPORT_PLUGINS))
    try:
        for i, code in enumerate(_doc_samples()):
            if "register_" in code:
                exec(compile(code, f"docs/plugins.md#{i}", "exec"), {"__name__": f"_doc_{i}"})
        gen = GENERATORS["Concentric Circles"]()
        rings = gen.generate({"count": 3, "spacing_mm": 10.0}, _A4)
        assert len(rings) == 3
        cx, cy = _A4.width_mm / 2, _A4.height_mm / 2
        assert math.hypot(rings[2][0][0] - cx, rings[2][0][1] - cy) == pytest.approx(30.0)

        wobbly = PROCESSING_PLUGINS["Hand-Drawn Wobble"]().process(
            [[(0.0, 0.0), (100.0, 0.0)]], {"amount_mm": 0.5, "seed": 1}
        )
        assert len(wobbly[0]) > 2
        assert all(abs(y) <= 0.5 for _, y in wobbly[0])

        out = tmp_path / "paths.csv"
        EXPORT_PLUGINS["CSV Points"]().export(
            [("Layer 1", "#000000", [[(1.0, 2.0), (3.0, 4.0)]])], _A4, str(out)
        )
        assert out.read_text().splitlines() == [
            "layer,color,path,x_mm,y_mm",
            "Layer 1,#000000,0,1.000,2.000",
            "Layer 1,#000000,0,3.000,4.000",
        ]
    finally:
        for registry, before in zip((GENERATORS, PROCESSING_PLUGINS, EXPORT_PLUGINS), registered):
            for name in set(registry) - before:
                del registry[name]
