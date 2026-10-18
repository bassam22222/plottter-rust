"""Project-metadata edits (3D camera, map/image placement, colour-sep line
settings) are saved with the project, so they must mark it modified; they
used to be written straight onto the model, and quitting after only such a
change gave no "unsaved changes" prompt."""

from __future__ import annotations

import pytest

from plottter.models import Canvas, Layer, Project


@pytest.fixture
def ctrl():
    from plottter.gui.project_controller import ProjectController

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    project.add_layer(Layer(name="L"))
    return ProjectController(project)


def test_set_project_metadata_marks_modified_only_on_change(ctrl):
    ctrl.set_project_metadata("k", {"a": 1})
    assert ctrl.current_project.metadata["k"] == {"a": 1} and ctrl.modified
    ctrl.mark_saved()
    ctrl.set_project_metadata("k", {"a": 1})
    assert not ctrl.modified
    ctrl.set_project_metadata("k", None)
    assert "k" not in ctrl.current_project.metadata and ctrl.modified
    ctrl.mark_saved()
    ctrl.set_project_metadata("absent", None)
    assert not ctrl.modified


@pytest.fixture
def panel(ctrl, qtbot):
    from plottter.gui.settings_panel import SettingsPanel

    p = SettingsPanel(ctrl)
    qtbot.addWidget(p)
    ctrl.mark_saved()
    return p


def test_camera_change_marks_modified(panel):
    panel._cam_azimuth_spin.setValue(panel._cam_azimuth_spin.value() + 10)
    assert "scene3d_camera" in panel._controller.current_project.metadata
    assert panel._controller.modified


def test_map_and_image_drags_mark_modified(panel):
    panel._on_canvas_map_view_changed(51.5, -0.1, 2.0)
    assert panel._controller.current_project.metadata["map_view"]["scale"] == 2.0
    assert panel._controller.modified
    panel._controller.mark_saved()
    panel._on_canvas_image_view_changed(10.0, 10.0, 60.0, 80.0)
    assert "image_view" in panel._controller.current_project.metadata
    assert panel._controller.modified


def test_no_direct_metadata_writes_in_settings_panel():
    import pathlib
    import re

    root = pathlib.Path(__file__).parent.parent / "src/plottter/gui/settings_panel"
    hits = [
        f"{f.name}:{i}"
        for f in root.glob("*.py")
        for i, line in enumerate(f.read_text().splitlines(), 1)
        if re.search(r"\.metadata\[[^\]]+\]\s*=|\.metadata\.(pop|update|setdefault)\(", line)
    ]
    assert hits == [], "write via ProjectController.set_project_metadata"


def test_opening_a_project_with_metadata_is_not_modified(qtbot):
    """Restoring saved placements on open must not itself mark the project."""
    from plottter.gui.main_window import MainWindow

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    project.add_layer(Layer(name="L", paths=[[(0.0, 0.0), (5.0, 5.0)]]))
    project.metadata.update({
        "scene3d_camera": {"azimuth": 30.0, "elevation": 20.0, "distance": 8.0, "look_at_x": 0.0,
                           "look_at_y": 0.0, "look_at_z": 0.0, "fov": 45.0, "projection": "Perspective"},
        "map_view": {"center_lat": 51.5, "center_lon": -0.1, "scale": 2.0},
        "map_attribution": "© OpenStreetMap contributors",
        "image_view": {"fit_mode": "custom", "custom_w_mm": 50.0, "custom_h_mm": 70.0,
                       "offset_x_mm": 0.0, "offset_y_mm": 0.0},
    })
    from plottter.gui.project_controller import ProjectController

    start = Project(name="Start", canvas=Canvas.from_preset("A4"))
    start.add_layer(Layer(name="Layer 1"))
    win = MainWindow(ProjectController(start))
    qtbot.addWidget(win)
    win._controller.load_project(project)
    qtbot.wait(100)  # let queued restore signals run
    assert not win._controller.modified
