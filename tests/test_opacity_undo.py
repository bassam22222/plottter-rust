"""Dragging a layer's opacity slider is one undo step, not one per tick."""

from __future__ import annotations

import pytest

from plottter.models import Canvas, Layer, Project


@pytest.fixture
def item(qtbot):
    from plottter.gui.layer_panel import _LayerItem
    from plottter.gui.project_controller import ProjectController

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    layer = Layer(name="L")
    project.add_layer(layer)
    ctrl = ProjectController(project)
    w = _LayerItem(layer.id, "L", "#000000", True, False, 0, ctrl, opacity=1.0)
    qtbot.addWidget(w)
    return w


def _drag(slider, *values):
    slider.sliderPressed.emit()
    slider.setSliderDown(True)
    for v in values:
        slider.setValue(v)
    slider.setSliderDown(False)
    slider.sliderReleased.emit()


def _opacity(item):
    return item._controller.get_layer(item.layer_id).opacity


def test_one_drag_is_one_undo_step(item):
    stack = item._controller.undo_stack
    before = stack.count()
    _drag(item._opacity_slider, 90, 70, 40)
    assert _opacity(item) == pytest.approx(0.4)
    assert stack.count() == before + 1
    stack.undo()
    assert _opacity(item) == pytest.approx(1.0)


def test_separate_drags_are_separate_steps(item):
    stack = item._controller.undo_stack
    before = stack.count()
    _drag(item._opacity_slider, 80, 60)
    _drag(item._opacity_slider, 50, 30)
    assert stack.count() == before + 2
    stack.undo()
    assert _opacity(item) == pytest.approx(0.6)


def test_drag_back_to_start_leaves_no_step(item):
    stack = item._controller.undo_stack
    before = stack.count()
    _drag(item._opacity_slider, 80, 100)
    assert stack.count() == before


def test_keyboard_steps_stay_individual(item):
    stack = item._controller.undo_stack
    before = stack.count()
    item._opacity_slider.setValue(90)
    item._opacity_slider.setValue(80)
    assert stack.count() == before + 2
