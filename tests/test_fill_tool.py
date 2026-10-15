"""Tests for Tools → Fill Closed Paths… — FillSettingsDialog and the
MainWindow handler (output modes, undo, open paths left alone).

The fill algorithms themselves are covered by test_fill.py.
"""

from __future__ import annotations

import time

import pytest

from plottter.models import Canvas, Layer, Project


def _sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


_OPEN = [(10.0, 150.0), (100.0, 150.0)]
_RING = _sq(20.0, 20.0, 80.0, 60.0)
_HOLE = _sq(40.0, 30.0, 60.0, 50.0)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class TestFillSettingsDialog:
    def _dlg(self, qtbot, paths):
        from plottter.gui.dialogs.fill_dialog import FillSettingsDialog

        dlg = FillSettingsDialog(paths)
        qtbot.addWidget(dlg)
        return dlg

    def test_summary_counts_closed_and_open(self, qtbot):
        dlg = self._dlg(qtbot, [_RING, _HOLE, _OPEN])
        text = dlg._summary_label.text()
        assert "2 closed" in text and "1 open" in text

    def test_ok_disabled_without_closed_paths(self, qtbot):
        from PyQt6.QtWidgets import QDialogButtonBox

        dlg = self._dlg(qtbot, [_OPEN])
        assert not dlg._buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()

    def test_gap_tolerance_updates_summary(self, qtbot):
        from PyQt6.QtWidgets import QDialogButtonBox

        near = _sq(0, 0, 10, 10)[:-1] + [(0.0, 0.5)]  # 0.5 mm gap
        dlg = self._dlg(qtbot, [near])
        dlg._close_tol_spin.setValue(0.05)
        ok = dlg._buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert not ok.isEnabled()
        dlg._close_tol_spin.setValue(1.0)
        assert ok.isEnabled()

    def test_angle_and_rings_visibility_follow_style(self, qtbot):
        dlg = self._dlg(qtbot, [_RING])
        dlg.show()
        dlg._style_combo.setCurrentText("Concentric")
        assert not dlg._angle_spin.isVisible() and not dlg._rings_spin.isVisible()
        dlg._style_combo.setCurrentText("Hatching")
        assert dlg._angle_spin.isVisible() and not dlg._rings_spin.isVisible()
        dlg._style_combo.setCurrentText("Solid (Adaptive)")
        assert dlg._angle_spin.isVisible() and dlg._rings_spin.isVisible()

    def test_params_match_fill_closed_paths_signature(self, qtbot):
        import inspect

        from plottter.processing.fill import fill_closed_paths

        dlg = self._dlg(qtbot, [_RING])
        accepted = set(inspect.signature(fill_closed_paths).parameters)
        assert set(dlg.get_params()) <= accepted
        assert dlg.get_output_mode() in ("add", "replace", "new_layer")

    def test_settings_persist_on_accept(self, qtbot):
        dlg = self._dlg(qtbot, [_RING])
        dlg._style_combo.setCurrentText("Concentric")
        dlg._spacing_spin.setValue(1.25)
        dlg._output_combo.setCurrentText("Put fill on a new layer")
        dlg._on_accept()

        again = self._dlg(qtbot, [_RING])
        assert again._style_combo.currentText() == "Concentric"
        assert again._spacing_spin.value() == pytest.approx(1.25)
        assert again.get_output_mode() == "new_layer"


# ---------------------------------------------------------------------------
# MainWindow handler
# ---------------------------------------------------------------------------


def _setup(qtbot, monkeypatch, output: str):
    from plottter.gui.dialogs.fill_dialog import FillSettingsDialog
    from plottter.gui.main_window import MainWindow
    from plottter.gui.project_controller import ProjectController

    proj = Project(name="Fill", canvas=Canvas.from_preset("A4"))
    layer = Layer(name="Shapes", color="#336699", paths=[_RING, _HOLE, _OPEN])
    proj.add_layer(layer)
    ctrl = ProjectController(proj)
    ctrl.set_active_layer(layer.id)
    win = MainWindow(ctrl)
    win._prompt_save_if_modified = lambda: True
    qtbot.addWidget(win)

    monkeypatch.setattr(
        FillSettingsDialog, "exec", lambda self: FillSettingsDialog.DialogCode.Accepted
    )
    monkeypatch.setattr(
        FillSettingsDialog,
        "get_params",
        lambda self: {
            "style": "Hatching",
            "spacing_mm": 1.0,
            "angle_deg": 0.0,
            "rings": 1,
            "close_tol_mm": 0.05,
        },
    )
    monkeypatch.setattr(FillSettingsDialog, "get_output_mode", lambda self: output)
    return win, ctrl, layer.id


def _run(win, qtbot, timeout: float = 10.0) -> None:
    """Start the fill and wait until its result has been applied.

    The handler deleteLater()s the worker once it has applied the result, so
    a deleted worker means done.
    """
    from PyQt6 import sip

    win._on_fill_layer()
    worker = win._fill_worker
    deadline = time.time() + timeout
    while time.time() < deadline:
        qtbot.wait(50)
        if sip.isdeleted(worker):
            return
    pytest.fail("fill worker did not finish")


def _inside_hole(paths):
    return [(x, y) for p in paths for x, y in p if 40.0 < x < 60.0 and 30.0 < y < 50.0]


class TestFillHandler:
    def test_add_keeps_everything_and_appends_fill(self, qtbot, monkeypatch):
        win, ctrl, lid = _setup(qtbot, monkeypatch, "add")
        _run(win, qtbot)
        paths = ctrl.get_layer(lid).paths
        assert paths[:3] == [_RING, _HOLE, _OPEN]
        fills = paths[3:]
        assert fills, "fill lines should be appended"
        assert _inside_hole(fills) == [], "the hole must stay empty"

    def test_replace_drops_closed_outlines_keeps_open(self, qtbot, monkeypatch):
        win, ctrl, lid = _setup(qtbot, monkeypatch, "replace")
        _run(win, qtbot)
        paths = ctrl.get_layer(lid).paths
        assert _RING not in paths and _HOLE not in paths
        assert paths[0] == _OPEN and len(paths) > 1

    def test_new_layer_leaves_source_untouched(self, qtbot, monkeypatch):
        win, ctrl, lid = _setup(qtbot, monkeypatch, "new_layer")
        _run(win, qtbot)
        layers = ctrl.current_project.layers
        assert ctrl.get_layer(lid).paths == [_RING, _HOLE, _OPEN]
        assert len(layers) == 2
        new = layers[1]
        assert new.name == "Shapes fill" and new.color == "#336699" and new.paths

    def test_undo_restores_original_paths(self, qtbot, monkeypatch):
        win, ctrl, lid = _setup(qtbot, monkeypatch, "add")
        _run(win, qtbot)
        assert len(ctrl.get_layer(lid).paths) > 3
        ctrl.undo_stack.undo()
        assert ctrl.get_layer(lid).paths == [_RING, _HOLE, _OPEN]

    def test_menu_action_exists(self, qtbot, monkeypatch):
        win, _, _ = _setup(qtbot, monkeypatch, "add")
        assert win._act_fill in win._tools_menu.actions()
