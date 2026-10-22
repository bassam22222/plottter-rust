"""Mask Paint → Split to New Layer (and the shared checks in Apply to Layer)."""

from __future__ import annotations

import numpy as np
import pytest

from plottter.models import Canvas, Layer, Project

PX = 5  # mask pixels per mm
LINE = [(10.0, 50.0), (190.0, 50.0)]   # crosses the masked band
OTHER = [(10.0, 250.0), (190.0, 250.0)]  # below it, never touched


@pytest.fixture
def controller(qapp):
    from plottter.gui.project_controller import ProjectController

    project = Project(name="Split", canvas=Canvas.from_preset("A4"))
    project.add_layer(Layer(name="Ink", color="#000000", paths=[list(LINE), list(OTHER)]))
    project.add_layer(Layer(name="Top", color="#00ff00", paths=[]))
    return ProjectController(project)


@pytest.fixture
def panel(controller, qtbot):
    from plottter.gui.canvas_widget import CanvasWidget
    from plottter.gui.settings_panel import SettingsPanel

    canvas = CanvasWidget(controller)
    qtbot.addWidget(canvas)
    sp = SettingsPanel(controller)
    sp.set_canvas(canvas)
    qtbot.addWidget(sp)
    sp._refresh_layer_combo()
    ink = controller.current_project.layers[0]
    sp._mask_target_layer_combo.setCurrentIndex(sp._mask_target_layer_combo.findData(ink.id))
    return sp


def _band_mask(x0: float = 80.0, x1: float = 120.0) -> np.ndarray:
    """Painted from x0 to x1 mm across the top 150 mm of the A4 page."""
    mask = np.zeros((297 * PX, 210 * PX), dtype=np.float32)
    mask[:150 * PX, int(x0 * PX):int(x1 * PX)] = 1.0
    return mask


@pytest.fixture
def pen_dialog(monkeypatch):
    """Answer the Set Pen dialog without showing it; records each opening."""
    from plottter.gui.dialogs.pen_dialog import PenDialog

    state = {"accept": True, "opened": 0}

    def fake_exec(self):
        state["opened"] += 1
        return PenDialog.DialogCode.Accepted if state["accept"] else PenDialog.DialogCode.Rejected

    monkeypatch.setattr(PenDialog, "exec", fake_exec)
    monkeypatch.setattr(PenDialog, "get_color", lambda self: "#2F97AD")
    monkeypatch.setattr(PenDialog, "get_width_mm", lambda self: 0.7)
    return state


def _layers(controller):
    return controller.current_project.layers


def test_split_moves_the_inside_lines_to_a_new_layer_below(panel, controller, pen_dialog):
    panel._canvas_ref.set_mask(_band_mask())
    panel._on_split_mask()

    ink, split, top = _layers(controller)
    assert [ink.name, split.name, top.name] == ["Ink", "Ink split", "Top"]
    assert split.color == "#2F97AD"
    assert split.pen_width_mm == 0.7
    assert split.generator_info is None
    assert len(split.paths) == 1
    assert split.paths[0][0] == pytest.approx((80.0, 50.0), abs=1e-3)
    assert split.paths[0][-1] == pytest.approx((120.0, 50.0), abs=1e-3)
    # The original keeps both outside halves and the untouched line.
    assert len(ink.paths) == 3
    assert OTHER in ink.paths
    assert ink.paths[0][-1] == split.paths[0][0]


def test_split_is_one_undo_step(panel, controller, pen_dialog):
    panel._canvas_ref.set_mask(_band_mask())
    panel._on_split_mask()
    split_state = [(lyr.name, [list(p) for p in lyr.paths]) for lyr in _layers(controller)]

    controller.undo_stack.undo()
    assert [lyr.name for lyr in _layers(controller)] == ["Ink", "Top"]
    assert _layers(controller)[0].paths == [LINE, OTHER]

    controller.undo_stack.redo()
    assert [(lyr.name, [list(p) for p in lyr.paths]) for lyr in _layers(controller)] == split_state


def test_second_split_gets_a_numbered_name(panel, controller, pen_dialog):
    panel._canvas_ref.set_mask(_band_mask(80, 100))
    panel._on_split_mask()
    panel._canvas_ref.set_mask(_band_mask(140, 160))
    panel._on_split_mask()
    assert [lyr.name for lyr in _layers(controller)] == ["Ink", "Ink split 2", "Ink split", "Top"]


def test_cancelling_the_pen_dialog_changes_nothing(panel, controller, pen_dialog):
    pen_dialog["accept"] = False
    panel._canvas_ref.set_mask(_band_mask())
    panel._on_split_mask()
    assert pen_dialog["opened"] == 1
    assert [lyr.name for lyr in _layers(controller)] == ["Ink", "Top"]
    assert _layers(controller)[0].paths == [LINE, OTHER]
    assert controller.undo_stack.count() == 0


def test_locked_layer_is_not_split(panel, controller, pen_dialog):
    ink = _layers(controller)[0]
    ink.locked = True
    blocked = []
    controller.edit_blocked.connect(blocked.append)
    panel._canvas_ref.set_mask(_band_mask())

    panel._on_split_mask()

    assert pen_dialog["opened"] == 0
    assert blocked
    assert [lyr.name for lyr in _layers(controller)] == ["Ink", "Top"]


@pytest.mark.parametrize("mask, message", [
    (None, "No mask painted yet."),
    ("empty", "No mask painted yet."),
    ("miss", "doesn't cover any lines"),
    ("all", "nothing to split off"),
])
def test_nothing_to_split_explains_why(panel, controller, pen_dialog, mask, message):
    arrays = {
        "empty": np.zeros((297 * PX, 210 * PX), dtype=np.float32),
        "miss": _band_mask(0, 5),
        "all": np.ones((297 * PX, 210 * PX), dtype=np.float32),
    }
    if mask is not None:
        panel._canvas_ref.set_mask(arrays[mask])
    panel._on_split_mask()
    assert message in panel._mask_status_label.text()
    assert pen_dialog["opened"] == 0
    assert len(_layers(controller)) == 2


def test_apply_to_layer_keeps_only_the_inside(panel, controller):
    panel._canvas_ref.set_mask(_band_mask())
    panel._on_apply_mask()
    ink = _layers(controller)[0]
    assert len(ink.paths) == 1
    assert ink.paths[0][0] == pytest.approx((80.0, 50.0), abs=1e-3)


def test_apply_to_locked_layer_does_not_claim_it_applied(panel, controller):
    _layers(controller)[0].locked = True
    panel._mask_status_label.setText("")
    panel._canvas_ref.set_mask(_band_mask())
    panel._on_apply_mask()
    assert "Applied" not in panel._mask_status_label.text()
    assert _layers(controller)[0].paths == [LINE, OTHER]
