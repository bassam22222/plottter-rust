"""Tests for Tools → Trim Under Layers… — KnockoutDialog and the MainWindow
handler.  Geometry is covered by test_knockout.py."""

from __future__ import annotations

import time

import pytest

from plottter.models import Canvas, Layer, Project


def _sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


_LINE = [(10.0, 50.0), (190.0, 50.0)]
_COVER = _sq(80.0, 30.0, 120.0, 70.0)


def _layers():
    bottom = Layer(name="Bottom", color="#cc3300", paths=[[(0, 0), (1, 1)]])
    target = Layer(name="Target", color="#336699", paths=[list(_LINE)])
    above = Layer(name="Above", color="#000000", paths=[list(_COVER)])
    hidden = Layer(name="Hidden", color="#00aa00", paths=[[(0, 0), (5, 5)]], visible=False)
    empty = Layer(name="Empty", color="#aaaaaa")
    return [bottom, target, above, hidden, empty]


class TestKnockoutDialog:
    def _dlg(self, qtbot, layers, target_id):
        from plottter.gui.dialogs.knockout_dialog import KnockoutDialog

        dlg = KnockoutDialog(layers, target_id, 0.4)
        qtbot.addWidget(dlg)
        return dlg

    def test_default_ticks_layers_plotted_after_target(self, qtbot):
        layers = _layers()
        dlg = self._dlg(qtbot, layers, layers[1].id)
        # Above is after the target, visible and non-empty; Bottom is before,
        # Hidden is invisible, Empty has no paths.
        assert dlg.get_cover_layer_ids() == [layers[2].id]

    def test_target_not_listed(self, qtbot):
        layers = _layers()
        dlg = self._dlg(qtbot, layers, layers[1].id)
        listed = [
            dlg._layer_list.item(i).data(0x0100)  # Qt.ItemDataRole.UserRole
            for i in range(dlg._layer_list.count())
        ]
        assert layers[1].id not in listed and len(listed) == 4

    def test_ok_disabled_with_nothing_ticked(self, qtbot):
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QDialogButtonBox

        layers = _layers()
        dlg = self._dlg(qtbot, layers, layers[-1].id)  # last layer: nothing after it
        ok = dlg._buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert dlg.get_cover_layer_ids() == [] and not ok.isEnabled()
        dlg._layer_list.item(0).setCheckState(Qt.CheckState.Checked)
        assert ok.isEnabled()

    def test_params_carry_default_pen_and_gap(self, qtbot):
        from plottter.processing.knockout import knockout_radius

        layers = _layers()
        dlg = self._dlg(qtbot, layers, layers[1].id)
        dlg._pen_spin.setValue(0.5)
        dlg._gap_spin.setValue(0.25)
        params = dlg.get_params()
        assert params["default_pen_mm"] == pytest.approx(0.5)
        assert params["gap_mm"] == pytest.approx(0.25)
        # Same pen on both layers: half + half + gap = pen + gap.
        assert knockout_radius(0.5, 0.5, 0.25) == pytest.approx(0.75)
        assert params["model"] in ("Lines", "Shapes")
        assert params["keep"] in ("outside", "inside")

    def test_settings_persist(self, qtbot):
        layers = _layers()
        dlg = self._dlg(qtbot, layers, layers[1].id)
        dlg._coverage_combo.setCurrentText("Their closed shapes (whole area)")
        dlg._gap_spin.setValue(0.6)
        dlg._keep_combo.setCurrentText("Keep only what's under them")
        dlg._on_accept()
        again = self._dlg(qtbot, layers, layers[1].id)
        p = again.get_params()
        assert p["model"] == "Shapes" and p["keep"] == "inside"
        assert again._gap_spin.value() == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# MainWindow handler
# ---------------------------------------------------------------------------


def _setup(qtbot, monkeypatch, params):
    from plottter.gui.dialogs.knockout_dialog import KnockoutDialog
    from plottter.gui.main_window import MainWindow
    from plottter.gui.project_controller import ProjectController

    proj = Project(name="KO", canvas=Canvas.from_preset("A4"))
    layers = _layers()
    for l in layers:
        proj.add_layer(l)
    ctrl = ProjectController(proj)
    ctrl.set_active_layer(layers[1].id)
    win = MainWindow(ctrl)
    win._prompt_save_if_modified = lambda: True
    qtbot.addWidget(win)
    monkeypatch.setattr(KnockoutDialog, "exec", lambda self: KnockoutDialog.DialogCode.Accepted)
    monkeypatch.setattr(KnockoutDialog, "get_params", lambda self: dict(params))
    return win, ctrl, layers


def _run(win, qtbot, timeout: float = 10.0) -> None:
    from PyQt6 import sip

    win._on_knockout_layer()
    worker = win._knockout_worker
    deadline = time.time() + timeout
    while time.time() < deadline:
        qtbot.wait(50)
        if sip.isdeleted(worker):
            return
    pytest.fail("knockout worker did not finish")


# Default pen 0.8 on both layers + gap 0.2 → spacing 0.4 + 0.4 + 0.2 = 1.0 mm.
_SHAPES = {
    "model": "Shapes", "default_pen_mm": 0.8, "gap_mm": 0.2,
    "keep": "outside", "min_length_mm": 0.3,
}


class TestKnockoutHandler:
    def test_trims_target_under_ticked_layer(self, qtbot, monkeypatch):
        win, ctrl, layers = _setup(qtbot, monkeypatch, _SHAPES)
        _run(win, qtbot)
        runs = ctrl.get_layer(layers[1].id).paths
        assert [(r[0], r[-1]) for r in runs] == [
            ((10.0, 50.0), (79.0, 50.0)),
            ((121.0, 50.0), (190.0, 50.0)),
        ]
        # cover and other layers untouched
        assert ctrl.get_layer(layers[2].id).paths == [_COVER]

    def test_mask_mode(self, qtbot, monkeypatch):
        win, ctrl, layers = _setup(qtbot, monkeypatch, {**_SHAPES, "keep": "inside"})
        _run(win, qtbot)
        runs = ctrl.get_layer(layers[1].id).paths
        assert [(r[0], r[-1]) for r in runs] == [((79.0, 50.0), (121.0, 50.0))]

    def test_undo_restores(self, qtbot, monkeypatch):
        win, ctrl, layers = _setup(qtbot, monkeypatch, _SHAPES)
        _run(win, qtbot)
        ctrl.undo_stack.undo()
        assert ctrl.get_layer(layers[1].id).paths == [_LINE]

    def test_each_layer_uses_its_own_pen_width(self, qtbot, monkeypatch):
        """Target pen 0.4, cover pen 2.0, gap 0.2 → spacing 0.2 + 1.0 + 0.2."""
        win, ctrl, layers = _setup(qtbot, monkeypatch, _SHAPES)
        ctrl.get_layer(layers[1].id).pen_width_mm = 0.4
        ctrl.get_layer(layers[2].id).pen_width_mm = 2.0
        _run(win, qtbot)
        runs = ctrl.get_layer(layers[1].id).paths
        assert [(r[0], r[-1]) for r in runs] == [
            ((10.0, 50.0), (78.6, 50.0)),
            ((121.4, 50.0), (190.0, 50.0)),
        ]

    def test_menu_action_exists(self, qtbot, monkeypatch):
        win, _, _ = _setup(qtbot, monkeypatch, _SHAPES)
        assert win._act_knockout in win._tools_menu.actions()
