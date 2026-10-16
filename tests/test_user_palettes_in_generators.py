"""User-saved pen palettes are offered by, and used by, every generator with
a pen-palette picker: Pointillist, CRT TV and Pixel Art (Pen Palettes)."""

from __future__ import annotations

import numpy as np
import pytest

from plottter.color.palette import PenPalette, save_user_palette
from plottter.models import Canvas

_USER = PenPalette(name="boatdance", colors=("#000000", "#B45F5B", "#1F515B"))


@pytest.fixture(autouse=True)
def _user_palette_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("plottter.color.palette.palette_dir", lambda: tmp_path)
    save_user_palette(_USER)


def _image() -> np.ndarray:
    """Top half black, bottom half the palette's red."""
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[10:] = [0xB4, 0x5F, 0x5B]
    return img


def _choices(gen, name: str) -> list[str]:
    return next(p for p in gen.get_parameters() if p.name == name).choices


def _pointillist():
    from plottter.generators.pointillist import PointillistGenerator

    gen = PointillistGenerator()
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(_source_image=_image(), palette="boatdance", density_per_cm2=50.0)
    return gen, "palette", params


def _crt():
    from plottter.generators.crt_tv import CrtTvGenerator

    gen = CrtTvGenerator()
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(
        _source_image=_image(), palette="boatdance", crt_resolution_w=20,
        dither="none", scanline_intensity=0.0, vignette_strength=0.0,
        barrel_strength=0.0,
    )
    return gen, "palette", params


def _pixel_art():
    from plottter.generators.pixel_art import PixelArtGenerator

    gen = PixelArtGenerator()
    params = {p.name: p.default for p in gen.get_parameters()}
    params.update(
        _source_image=_image(), grid_width=8, palette_group="Pen Palettes",
        palette_pen="boatdance",
    )
    return gen, "palette_pen", params


@pytest.mark.parametrize("make", [_pointillist, _crt, _pixel_art], ids=["pointillist", "crt", "pixel_art"])
class TestUserPalette:
    def test_listed_after_builtins(self, make):
        from plottter.color import PALETTE_PRESETS

        gen, param, _ = make()
        choices = _choices(gen, param)
        assert choices[: len(PALETTE_PRESETS)] == list(PALETTE_PRESETS)
        assert "boatdance" in choices[len(PALETTE_PRESETS):]

    def test_generates_with_its_colours(self, make):
        gen, _, params = make()
        specs = gen.generate_layers(params, Canvas.from_preset("A4"))
        colours = {s.color.upper() for s in specs}
        assert colours and colours <= {c.upper() for c in _USER.colors}
        assert "#000000" in colours and "#B45F5B" in colours

    def test_missing_palette_raises_clearly(self, make):
        gen, param, params = make()
        params[param] = "deleted palette"
        with pytest.raises(KeyError, match="renamed or deleted"):
            gen.generate_layers(params, Canvas.from_preset("A4"))


def test_palette_saved_later_appears_after_switching_mode(qtbot):
    """The panel builds its combos from get_parameters() each time a generator
    is selected, so a palette saved while Pointillist is open shows up once
    the user switches mode and back."""
    from plottter.gui.project_controller import ProjectController
    from plottter.gui.settings_panel import SettingsPanel
    from plottter.models import Project

    sp = SettingsPanel(ProjectController(Project(name="P", canvas=Canvas.from_preset("A4"))))
    qtbot.addWidget(sp)

    def pick_pointillist():
        sp.on_mode_changed("Image to Lines")
        combo = sp._generator_type_combo
        combo.setCurrentIndex(combo.findText("Pointillist"))
        return [
            sp._param_widgets["palette"].itemText(i)
            for i in range(sp._param_widgets["palette"].count())
        ]

    assert "midfish" not in pick_pointillist()
    save_user_palette(PenPalette(name="midfish", colors=("#123456",)))
    sp.on_mode_changed("Math Art")
    assert "midfish" in pick_pointillist()
