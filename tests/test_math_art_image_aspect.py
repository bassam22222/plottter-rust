"""Math Art generators that take an image keep its proportions.

Noise Ridgeline used to squeeze the image into rows × row-spacing (a portrait
image came out at half height), Voronoi and Dot Grid stretched it over the
drawing area, and Math Art mode never passed the Image Fit / size / offset
settings, so Differential Growth, Reaction-Diffusion and Space Colonization
fell back to stretching too.
"""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from plottter.generators import GENERATORS
from plottter.models import Canvas

_A4 = Canvas.from_preset("A4")


def _disc_image(w: int, h: int) -> np.ndarray:
    img = np.full((h, w), 255, np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, 0, -1)
    return img


def _ridge_disc_aspect(paths) -> float:
    """Height / width of the raised disc in a no-HLR ridgeline (1.0 = round)."""
    xs, ys = [], []
    for p in paths:
        a = np.asarray(p)
        base = a[:, 1].max()  # peaks point up (smaller y)
        raised = a[base - a[:, 1] > 1e-3]
        if len(raised):
            xs.extend(raised[:, 0])
            ys.append(base)
    return (max(ys) - min(ys)) / (max(xs) - min(xs))


_RIDGE = dict(
    terrain="Image", envelope="None", sea_level=0.0, terrain_power=1.0, amplitude=0.3,
    smoothing=0.0, hlr=False, rows=80, cols=400,
)


@pytest.mark.parametrize("size", [(300, 400), (400, 300), (400, 400)])
def test_noise_ridgeline_image_keeps_its_shape(size):
    """A disc in the image is drawn round (it came out at 0.47 × for 3:4)."""
    params = {**_RIDGE, "_source_image": _disc_image(*size)}
    paths = GENERATORS["Noise Ridgeline"]().generate(params, _A4)
    assert _ridge_disc_aspect(paths) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("size", [(300, 400), (400, 300), (200, 600)])
@pytest.mark.parametrize("rows, spacing", [(80, 1.5), (20, 4.0)])
def test_noise_ridgeline_rows_span_the_image_height(size, rows, spacing):
    """Row r samples image band r of *rows*, so the baselines must span
    (rows - 1) / rows of the image's height at the drawn width, whatever the
    Rows and Row Spacing settings."""
    w, h = size
    params = {
        **_RIDGE, "rows": rows, "row_spacing_mm": spacing,
        "_source_image": np.full((h, w), 255, np.uint8),  # flat: rows are baselines
    }
    paths = GENERATORS["Noise Ridgeline"]().generate(params, _A4)
    pts = np.concatenate([np.asarray(p) for p in paths])
    depth = np.ptp(pts[:, 1])
    width = np.ptp(pts[:, 0])
    assert depth / width == pytest.approx(h / w * (rows - 1) / rows, rel=0.01)


def test_noise_ridgeline_custom_size_sets_the_shape():
    params = {
        **_RIDGE, "_source_image": _disc_image(400, 400),
        "image_fit_mode": "custom", "image_width_mm": 100.0, "image_height_mm": 50.0,
    }
    paths = GENERATORS["Noise Ridgeline"]().generate(params, _A4)
    assert _ridge_disc_aspect(paths) == pytest.approx(0.5, abs=0.05)


def test_noise_ridgeline_row_spacing_hidden_in_image_mode():
    spacing = next(
        p for p in GENERATORS["Noise Ridgeline"]().get_parameters() if p.name == "row_spacing_mm"
    )
    assert spacing.visible_when == {"terrain": ["Perlin", "Ridged"]}


def test_voronoi_density_keeps_the_image_shape():
    from plottter.generators.voronoi import _prepare_density_image

    black = np.zeros((100, 100), np.uint8)  # square image on a landscape area
    density = _prepare_density_image(black, {"image_fit_mode": "fit"}, 200.0, 100.0)
    h, w = density.shape
    assert w == 2 * h
    row = density[h // 2]
    assert row[w // 2] == 0                       # the image, centred …
    assert row[w // 8] == 255 and row[-w // 8] == 255  # … white either side
    assert (row == 0).sum() == pytest.approx(h, abs=2)  # square, not stretched


def test_voronoi_density_fill_still_stretches():
    from plottter.generators.voronoi import _prepare_density_image

    density = _prepare_density_image(np.zeros((100, 100), np.uint8), {}, 200.0, 100.0)
    assert (density == 0).all()


def test_dot_grid_convergence_only_inside_the_image():
    gen = GENERATORS["Dot Grid"]()
    base = {"convergence": 1.0}
    plain = gen.generate(base, _A4)
    # A dark-to-light ramp in a 40 mm image at the page centre.
    img = np.tile(np.linspace(0, 255, 40).astype(np.uint8), (40, 1))
    params = {
        **base, "_source_image": img, "image_fit_mode": "custom",
        "image_width_mm": 40.0, "image_height_mm": 40.0,
    }
    moved = gen.generate(params, _A4)
    assert len(plain) == len(moved)
    cx, cy = _A4.width_mm / 2, _A4.height_mm / 2
    inside = changed = 0
    for a, b in zip(plain, moved):
        x, y = np.asarray(a).mean(axis=0)
        if abs(x - cx) < 20.0 and abs(y - cy) < 20.0:
            inside += 1
            changed += not np.allclose(a, b)
        else:
            assert np.allclose(a, b), "dots outside the image must not move"
    assert inside and changed
    # Before, the image was stretched over the whole page and moved every dot.
    full = gen.generate({**base, "_source_image": img}, _A4)
    assert sum(not np.allclose(a, b) for a, b in zip(plain, full)) > inside


# ----------------------------------------------------------------------
# Math Art mode passes the image placement
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "fit_text, expected",
    [
        ("Fit (Keep Aspect)", {"image_fit_mode": "fit"}),
        ("Custom Size", {"image_fit_mode": "custom", "image_width_mm": 91.0}),
    ],
)
def test_math_art_generate_passes_image_placement(qapp, qtbot, fit_text, expected):
    from plottter.gui.project_controller import ProjectController
    from plottter.gui.settings_panel import SettingsPanel
    from plottter.models import Layer, Project

    proj = Project(name="P", canvas=Canvas.from_preset("A4"))
    proj.add_layer(Layer(name="Layer 1"))
    sp = SettingsPanel(ProjectController(proj))
    qtbot.addWidget(sp)
    sp.on_mode_changed("Math Art")
    combo = sp._generator_type_combo
    combo.setCurrentIndex(combo.findText("Noise Ridgeline"))
    sp._preprocessed_image = _disc_image(60, 80)
    sp._image_fit_combo.setCurrentText(fit_text)
    sp._image_width_spin.setValue(91.0)
    sp._clip_to_canvas_check.setChecked(False)

    with patch("plottter.gui.generator_worker.GeneratorWorker") as worker:
        sp._on_generate()
    params = worker.call_args.args[1]
    assert params["_source_image"] is sp._preprocessed_image
    for key, value in expected.items():
        assert params[key] == value
