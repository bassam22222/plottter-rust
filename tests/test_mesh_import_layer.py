"""Import Mesh File… creates a layer whose settings restore as 3D Scene.

It wrote the generator under "generator", but snapshots are read from
"generator_name", so selecting the layer left whichever 3D generator was
showing (e.g. Mesh Slicer) and pushed the mesh settings into it.
"""

from __future__ import annotations

import pytest

from plottter.models import Canvas, Layer, Project


@pytest.fixture
def panel(qtbot):
    from plottter.gui.project_controller import ProjectController
    from plottter.gui.settings_panel import SettingsPanel

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    project.add_layer(Layer(name="L"))
    p = SettingsPanel(ProjectController(project))
    qtbot.addWidget(p)
    p.on_mode_changed("3D Scene")
    return p


def test_imported_mesh_layer_restores_3d_scene(panel, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QFileDialog

    mesh = tmp_path / "teapot.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(mesh), ""))

    combo = panel._generator_type_combo
    combo.setCurrentIndex(combo.findText("Mesh Slicer"))
    panel._on_generator_type_changed()

    panel._on_import_mesh()
    ctrl = panel._controller
    layer = next(l for l in ctrl.current_project.layers if l.name == "teapot")
    ctrl.set_active_layer(layer.id)

    assert combo.currentText() == "3D Scene"
    assert panel._param_widgets["shape_type"].currentText() == "Mesh Import"
