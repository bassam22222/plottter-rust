"""The settings panel's layer pickers keep their selection across layer edits.

They used to re-select by name after every layer change, so renaming the
selected layer dropped the picker to the first layer (Generate then drew on
the wrong layer), and of two same-named layers the first always won.
"""

from __future__ import annotations

import pytest

from plottter.models import Canvas, Layer, Project

COMBOS = ("_layer_combo", "_mask_target_layer_combo", "_sd_target_layer_combo")


@pytest.fixture
def panel(qtbot):
    from plottter.gui.project_controller import ProjectController
    from plottter.gui.settings_panel import SettingsPanel

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    for name in ("Top", "Middle", "Same", "Same"):
        project.add_layer(Layer(name=name))
    p = SettingsPanel(ProjectController(project))
    qtbot.addWidget(p)
    return p


def _select(combo, layer_id):
    combo.setCurrentIndex(combo.findData(layer_id))
    assert combo.currentData() == layer_id


@pytest.mark.parametrize("combo_name", COMBOS)
def test_rename_keeps_selected_layer(panel, combo_name):
    combo = getattr(panel, combo_name)
    middle = panel._controller.current_project.layers[1]
    _select(combo, middle.id)
    panel._controller.set_layer_name(middle.id, "Renamed")
    assert combo.currentData() == middle.id
    assert combo.currentText() == "Renamed"


@pytest.mark.parametrize("combo_name", COMBOS)
def test_same_named_layers_keep_the_chosen_one(panel, combo_name):
    combo = getattr(panel, combo_name)
    second_same = panel._controller.current_project.layers[3]
    _select(combo, second_same.id)
    panel._controller.set_layer_name(panel._controller.current_project.layers[0].id, "Top 2")
    assert combo.currentData() == second_same.id
