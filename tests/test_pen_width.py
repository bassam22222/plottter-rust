"""Per-layer pen widths (roadmap A4, specs/pen-library.md): the model and its
file format, palettes, the canvas, SVG export, the Set Pen dialog, colour
separation and the Fill dialog.  Trim Under Layers spacing is covered in
test_knockout_tool.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from plottter.color.palette import PenPalette, palette_from_dict, palette_to_dict
from plottter.models import Canvas, Layer, Project


def _project(*layers: Layer) -> Project:
    proj = Project(name="P", canvas=Canvas.from_preset("A4"))
    for layer in layers:
        proj.add_layer(layer)
    return proj


# ----------------------------------------------------------------------
# Model and project file
# ----------------------------------------------------------------------


class TestLayerModel:
    def test_default_is_unset_and_falls_back(self):
        layer = Layer(name="L")
        assert layer.pen_width_mm is None
        assert layer.effective_pen_width_mm(0.3) == 0.3
        layer.pen_width_mm = 0.7
        assert layer.effective_pen_width_mm(0.3) == 0.7

    def test_project_file_round_trip(self, tmp_path):
        from plottter.io.project_file import load_project, save_project

        proj = _project(Layer(name="Gel", pen_width_mm=0.7), Layer(name="Plain"))
        path = tmp_path / "p.plottter"
        save_project(proj, str(path))
        loaded = load_project(str(path))
        assert [l.pen_width_mm for l in loaded.layers] == [0.7, None]

    @pytest.mark.parametrize("raw", [None, "nope", 0, -1])
    def test_missing_or_bad_saved_width_loads_as_unset(self, raw):
        from plottter.io.project_file import _dict_to_layer

        data = {"name": "L", "paths": []}
        if raw is not None:
            data["pen_width_mm"] = raw
        assert _dict_to_layer(data).pen_width_mm is None

    def test_merge_takes_first_layer_width_duplicate_keeps_it(self):
        a = Layer(name="A", color="#112233", pen_width_mm=0.5, paths=[[(0, 0), (1, 1)]])
        b = Layer(name="B", pen_width_mm=1.2, paths=[[(2, 2), (3, 3)]])
        proj = _project(a, b)
        assert proj.merge_layers([a.id, b.id]).pen_width_mm == 0.5
        assert proj.duplicate_layer(b.id).pen_width_mm == 1.2


def test_controller_set_pen_width_is_undoable_and_clamped(qapp):
    from plottter.gui.project_controller import ProjectController

    layer = Layer(name="L")
    ctrl = ProjectController(_project(layer))
    ctrl.set_layer_pen_width(layer.id, 0.7)
    assert layer.pen_width_mm == 0.7
    ctrl.set_layer_pen_width(layer.id, 99.0)
    assert layer.pen_width_mm == 5.0
    ctrl.undo_stack.undo()
    ctrl.undo_stack.undo()
    assert layer.pen_width_mm is None


# ----------------------------------------------------------------------
# Palettes
# ----------------------------------------------------------------------


class TestPaletteWidth:
    def test_dict_round_trip(self):
        p = PenPalette(name="Gel", colors=("#000000",), width_mm=0.7)
        d = palette_to_dict(p)
        assert d["width_mm"] == 0.7
        assert palette_from_dict(json.loads(json.dumps(d))) == p

    def test_unset_width_not_written_and_legacy_file_loads(self):
        d = palette_to_dict(PenPalette(name="X", colors=("#000000",)))
        assert "width_mm" not in d
        assert palette_from_dict({"name": "Old", "colors": ["#FF0000"]}).width_mm is None

    def test_out_of_range_width_rejected(self):
        with pytest.raises(ValueError):
            PenPalette(name="X", colors=("#000000",), width_mm=0.0)

    def test_inkjoy_is_0_7(self):
        from plottter.color.palettes import get_preset

        assert get_preset("PaperMate InkJoy 30").width_mm == 0.7

    def test_editor_saves_width(self, qtbot, tmp_path, monkeypatch):
        from plottter.gui.dialogs.palette_editor_dialog import PaletteEditorDialog

        monkeypatch.setattr("plottter.color.palette.palette_dir", lambda: tmp_path)
        dlg = PaletteEditorDialog(initial=PenPalette(name="Mine", colors=("#123456",)))
        qtbot.addWidget(dlg)
        assert dlg._width_spin.text().strip() == "Not set"
        dlg._width_spin.setValue(0.5)
        dlg._on_save()
        assert dlg.get_result().width_mm == 0.5
        saved = json.loads((tmp_path / "mine.json").read_text())
        assert saved["width_mm"] == 0.5


# ----------------------------------------------------------------------
# Canvas and SVG export
# ----------------------------------------------------------------------


def _stroke_rows(widget, layer) -> int:
    """Rows of ink a horizontal line on *layer* covers when drawn."""
    from PyQt6.QtGui import QColor, QImage, QPainter

    img = QImage(200, 100, QImage.Format.Format_ARGB32)
    img.fill(QColor("white"))
    painter = QPainter(img)
    widget._draw_layer(painter, layer, device_size_px=(200, 100))
    painter.end()
    h, w = img.height(), img.width()
    ptr = img.bits()
    ptr.setsize(h * w * 4)
    px = np.frombuffer(ptr, dtype=np.uint8).reshape(h, w, 4)
    column = px[:, 100, :3].astype(int).sum(axis=1)
    return int((column < 3 * 128).sum())


def test_canvas_draws_layer_at_its_pen_width(qapp):
    from PyQt6.QtCore import QPointF

    from plottter.gui.canvas_widget import CanvasWidget
    from plottter.gui.project_controller import ProjectController

    plain = Layer(name="plain", paths=[[(0.0, 10.0), (50.0, 10.0)]])
    wide = Layer(name="wide", paths=[[(0.0, 10.0), (50.0, 10.0)]], pen_width_mm=2.0)
    widget = CanvasWidget(ProjectController(_project(plain, wide)))
    widget._fitted = True
    widget.resize(200, 100)
    widget._zoom = 4.0          # px per mm
    widget._pan_offset = QPointF(0.0, 0.0)
    widget.set_preview_pen_width_mm(0.5)
    assert _stroke_rows(widget, plain) == pytest.approx(2, abs=1)   # 0.5 mm × 4
    assert _stroke_rows(widget, wide) == pytest.approx(8, abs=1)    # 2.0 mm × 4


def test_svg_export_strokes_each_layer_at_its_pen_width(tmp_path):
    from plottter.export.svg import export_combined_svg

    proj = _project(
        Layer(name="gel", paths=[[(10.0, 10.0), (20.0, 20.0)]], pen_width_mm=0.7),
        Layer(name="plain", paths=[[(30.0, 30.0), (40.0, 40.0)]]),
    )
    out = tmp_path / "out.svg"
    export_combined_svg(proj, str(out), {"stroke_width": 0.3, "registration_marks": False})
    svg = out.read_text()
    assert 'id="layer_gel"' in svg and 'stroke-width="0.700mm"' in svg
    assert 'stroke-width="0.300mm"' in svg


# ----------------------------------------------------------------------
# Set Pen dialog and the layer panel action
# ----------------------------------------------------------------------


def test_pen_dialog_palette_pen_sets_colour_and_width(qtbot):
    from plottter.gui.dialogs.pen_dialog import PenDialog

    dlg = PenDialog("#ff0000", None, default_width_mm=0.3)
    qtbot.addWidget(dlg)
    assert dlg.get_width_mm() is None
    i = next(
        i for i in range(dlg._palette_combo.count())
        if dlg._palette_combo.itemData(i).name == "PaperMate InkJoy 30"
    )
    dlg._palette_combo.setCurrentIndex(i)
    dlg._on_pen_clicked("#2F97AD")       # Teal
    assert dlg.get_color() == "#2F97AD"
    assert dlg.get_width_mm() == pytest.approx(0.7)
    dlg._default_check.setChecked(True)
    assert dlg.get_width_mm() is None


def test_pen_dialog_opens_on_palette_containing_layer_colour(qtbot):
    from PyQt6.QtCore import QSettings

    from plottter.gui.dialogs.pen_dialog import PenDialog

    QSettings("Plottter", "Plottter").remove("pen_dialog/palette")
    dlg = PenDialog("#2f97ad", 0.7)  # InkJoy Teal, lower-case as layers store it
    qtbot.addWidget(dlg)
    assert dlg._palette_combo.currentData().name == "PaperMate InkJoy 30"
    assert dlg.get_width_mm() == pytest.approx(0.7)


def test_apply_pen_is_one_undo_step(qapp):
    from plottter.gui.layer_panel import apply_pen
    from plottter.gui.project_controller import ProjectController

    layer = Layer(name="L", color="#000000")
    ctrl = ProjectController(_project(layer))
    apply_pen(ctrl, layer.id, "#2F97AD", 0.7)
    assert (layer.color.upper(), layer.pen_width_mm) == ("#2F97AD", 0.7)
    assert ctrl.undo_stack.undoText() == "Set Pen"
    ctrl.undo_stack.undo()
    assert (layer.color, layer.pen_width_mm) == ("#000000", None)
    # No change → nothing pushed.
    before = ctrl.undo_stack.count()
    apply_pen(ctrl, layer.id, "#000000", None)
    assert ctrl.undo_stack.count() == before


def test_layer_row_shows_pen_width():
    from plottter.gui.layer_panel import _count_text

    assert _count_text(12, None) == "[12]"
    assert _count_text(12, 0.7) == "[12] 0.7 mm"


# ----------------------------------------------------------------------
# Colour separation and the Fill dialog
# ----------------------------------------------------------------------


def test_custom_palette_separation_passes_the_palette_width():
    from plottter.gui.settings_panel._colorsep import _compute_separation

    img = np.full((20, 20, 3), 255, np.uint8)
    img[5:15, 5:15] = (0, 0, 0)
    pal = PenPalette(name="Gel", colors=("#000000", "#FFFFFF"), width_mm=0.7)
    payload = _compute_separation(
        "Custom Palette", source=img, params={}, max_px=0, num=2, thresholds=None,
        enabled_channels={}, k_amount=1.0, dither="none", palette=pal, edge_aware=False,
    )
    assert payload["pen_width_mm"] == 0.7


def test_separated_layers_get_the_pen_width(qapp, qtbot, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from plottter.gui.project_controller import ProjectController
    from plottter.gui.settings_panel import SettingsPanel

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    ctrl = ProjectController(_project())
    sp = SettingsPanel(ctrl)
    qtbot.addWidget(sp)
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    sp._apply_separation_results(
        [(mask, "#000000")], ["Pen: #000000"], "Custom Palette",
        np.zeros((10, 10, 3), np.uint8), pen_width_mm=0.7,
    )
    assert [l.pen_width_mm for l in ctrl.current_project.layers] == [0.7]


def test_fill_dialog_match_pen(qtbot):
    from plottter.gui.dialogs.fill_dialog import FillSettingsDialog

    square = [[(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]]
    dlg = FillSettingsDialog(square, pen_width_mm=0.7)
    qtbot.addWidget(dlg)
    dlg._match_pen_btn.click()
    assert dlg._spacing_spin.value() == pytest.approx(0.56)

    plain = FillSettingsDialog(square)
    qtbot.addWidget(plain)
    assert not plain._match_pen_btn.isEnabled()
