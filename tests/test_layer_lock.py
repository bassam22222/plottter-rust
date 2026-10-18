"""A locked layer is read-only: its paths can't be generated, edited,
processed or merged. Name, colour, visibility, opacity, order and plotting
stay available; deleting one asks first.

Before, only Optimize All and drag-to-move honoured the lock.
"""

from __future__ import annotations

import pytest

from plottter.generators.base import Generator
from plottter.models import Canvas, Layer, Project

PATHS = [[(1.0, 1.0), (5.0, 5.0)]]


@pytest.fixture
def ctrl():
    from plottter.gui.project_controller import ProjectController

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    project.add_layer(Layer(name="Locked", paths=[list(p) for p in PATHS], locked=True))
    project.add_layer(Layer(name="Open", paths=[list(p) for p in PATHS]))
    c = ProjectController(project)
    c.blocked = []
    c.edit_blocked.connect(c.blocked.append)
    return c


def _layers(ctrl):
    return ctrl.current_project.layers


class TestController:
    def test_set_paths_refused(self, ctrl):
        locked = _layers(ctrl)[0]
        before = ctrl.undo_stack.count()
        ctrl.set_layer_paths(locked.id, [[(0.0, 0.0), (9.0, 9.0)]], "Generate")
        assert locked.paths == PATHS
        assert ctrl.undo_stack.count() == before
        assert ctrl.blocked and "“Locked” is locked" in ctrl.blocked[0]
        assert ctrl.blocked[0].startswith("Generate:")

    def test_append_paths_refused(self, ctrl):
        locked = _layers(ctrl)[0]
        ctrl.add_paths_to_layer(locked.id, [[(0.0, 0.0), (9.0, 9.0)]])
        assert locked.paths == PATHS and ctrl.blocked

    def test_merge_refused(self, ctrl):
        ids = [layer.id for layer in _layers(ctrl)]
        assert ctrl.merge_layers(ids) is None
        assert [layer.name for layer in _layers(ctrl)] == ["Locked", "Open"]

    def test_unlocked_layer_still_editable(self, ctrl):
        open_layer = _layers(ctrl)[1]
        ctrl.set_layer_paths(open_layer.id, [], "Clear")
        assert open_layer.paths == [] and not ctrl.blocked

    def test_properties_still_editable(self, ctrl):
        locked = _layers(ctrl)[0]
        ctrl.set_layer_name(locked.id, "Renamed")
        ctrl.set_layer_color(locked.id, "#FF0000")
        ctrl.set_layer_visible(locked.id, False)
        ctrl.set_layer_opacity(locked.id, 0.5)
        ctrl.reorder_layer(locked.id, 1)
        assert (locked.name, locked.color, locked.visible, locked.opacity) == (
            "Renamed", "#FF0000", False, 0.5
        )
        assert _layers(ctrl)[1] is locked and not ctrl.blocked


class _Lines(Generator):
    name = "Lines"
    category = "math"

    def get_parameters(self):
        return []

    def get_presets(self):
        return []

    def generate(self, params, canvas, progress_callback=None, cancelled_callback=None):
        return [[(10.0, 10.0), (20.0, 20.0)]]


@pytest.fixture
def panel(ctrl, qtbot, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from plottter.gui.settings_panel import SettingsPanel

    boxes = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: boxes.append(a[2]))
    p = SettingsPanel(ctrl)
    qtbot.addWidget(p)
    p.on_mode_changed("Math Art")
    p.boxes = boxes
    return p


def test_generate_on_locked_target_refused_before_work(panel, qtbot):
    panel.set_generator(_Lines())
    locked = _layers(panel._controller)[0]
    panel._layer_combo.setCurrentIndex(panel._layer_combo.findData(locked.id))
    panel._on_generate()
    qtbot.wait(200)  # a worker, had one started, would have landed by now
    assert panel._worker is None
    assert locked.paths == PATHS
    assert panel.boxes and "locked" in panel.boxes[0]


def test_regenerating_a_run_with_a_locked_member_is_refused(panel):
    from plottter.generators.pixel_art import PixelArtGenerator

    ctrl = panel._controller
    run_layer = Layer(
        name="Pen 1",
        paths=[list(p) for p in PATHS],
        locked=True,
        generator_info={"_generator_name": PixelArtGenerator.name, "_generator_run_id": "r1"},
    )
    ctrl.add_layer(run_layer)
    panel.on_mode_changed("Image to Lines")
    panel.set_generator(PixelArtGenerator())
    panel._on_generate()
    assert ctrl.get_layer(run_layer.id) is not None
    assert panel.boxes and "“Pen 1” is locked" in panel.boxes[-1]


def test_delete_locked_layer_asks_first(ctrl, qtbot, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from plottter.gui.layer_panel import LayerPanel

    lp = LayerPanel(ctrl)
    qtbot.addWidget(lp)
    locked = _layers(ctrl)[0]
    monkeypatch.setattr(lp, "_current_layer_id", lambda: locked.id)

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    lp._on_delete()
    assert ctrl.get_layer(locked.id) is not None

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    lp._on_delete()
    assert ctrl.get_layer(locked.id) is None


def test_tool_on_locked_layer_refused_before_its_dialog(ctrl, qtbot, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from plottter.gui.dialogs import simplify_dialog
    from plottter.gui.main_window import MainWindow

    boxes = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: boxes.append(a[2]))
    monkeypatch.setattr(
        simplify_dialog.SimplifyDialog, "exec",
        lambda self: pytest.fail("the dialog must not open for a locked layer"),
    )
    win = MainWindow(ctrl)
    qtbot.addWidget(win)
    ctrl.set_active_layer(_layers(ctrl)[0].id)
    win._on_simplify_layer()
    assert boxes and boxes[0].startswith("Simplify Paths:")


def test_drag_move_of_locked_layer_refused(ctrl, qtbot):
    from plottter.gui.main_window import MainWindow

    win = MainWindow(ctrl)
    qtbot.addWidget(win)
    locked = _layers(ctrl)[0]
    ctrl.set_active_layer(locked.id)
    win._on_layer_move_finished(5.0, 5.0)
    assert locked.paths == PATHS and ctrl.blocked


def test_reseparating_over_a_locked_separation_layer_is_refused(panel):
    import numpy as np

    locked = _layers(panel._controller)[0]
    panel.on_mode_changed("Color Separation")
    panel._raw_image = np.full((8, 8, 3), 128, dtype=np.uint8)
    panel._separated_layer_ids = [locked.id]
    panel._on_separate()
    assert panel._controller.get_layer(locked.id) is locked
    assert panel.boxes and panel.boxes[-1].startswith("Separate Into Layers:")
