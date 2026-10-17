"""Regenerating a multi-layer generator keeps the panel's image settings.

Regression: after changing Image Fit (e.g. to Custom Size) and generating
Pixel Art again, the panel snapped back to the previous fit and size.
Removing the old run's layers made the layer panel re-select another layer
(the original "Layer 1"), whose older settings snapshot was applied; the new
run's settings then restored only the generator params.  Run layers now store
the full snapshot (image layout included) and restore all of it.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from PIL import Image

from plottter.models import Canvas, Layer, Project


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    from plottter.gui.main_window import MainWindow
    from plottter.gui.project_controller import ProjectController

    img = np.zeros((40, 60, 3), np.uint8)
    img[:, 30:] = (200, 60, 40)
    path = tmp_path / "src.png"
    Image.fromarray(img).save(path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), "")))
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))

    proj = Project(name="P", canvas=Canvas.from_preset("A4"))
    proj.add_layer(Layer(name="Layer 1"))
    ctrl = ProjectController(proj)
    win = MainWindow(ctrl)
    win._prompt_save_if_modified = lambda: True
    qtbot.addWidget(win)
    sp = win._settings_panel
    sp.on_mode_changed("Image to Lines")
    sp._on_load_image()
    return win, sp


def _generate(sp, qtbot):
    sp._on_generate()
    deadline = time.time() + 30
    while time.time() < deadline:
        qtbot.wait(20)
        if (sp._worker is None or not sp._worker.isRunning()) and sp._generate_btn.isEnabled():
            break
    qtbot.wait(100)


def _layout(sp):
    return sp._image_fit_combo.currentText(), sp._image_width_spin.value()


@pytest.mark.parametrize("generator", ["Pixel Art", "Pointillist"])
def test_regenerate_keeps_changed_image_fit(window, qtbot, generator):
    _win, sp = window
    combo = sp._generator_type_combo
    combo.setCurrentIndex(combo.findText(generator))
    sp._image_fit_combo.setCurrentText("Fit (Keep Aspect)")
    sp._image_width_spin.setValue(120.0)
    _generate(sp, qtbot)
    assert _layout(sp) == ("Fit (Keep Aspect)", 120.0)

    sp._image_fit_combo.setCurrentText("Custom Size")
    sp._image_width_spin.setValue(91.0)
    _generate(sp, qtbot)
    assert _layout(sp) == ("Custom Size", 91.0)
    assert sp._generator_type_combo.currentText() == generator


def test_run_settings_store_the_image_layout(window, qtbot):
    _win, sp = window
    combo = sp._generator_type_combo
    combo.setCurrentIndex(combo.findText("Pixel Art"))
    sp._image_fit_combo.setCurrentText("Custom Size")
    sp._image_width_spin.setValue(91.0)
    settings = sp._capture_multilayer_run_settings()
    assert settings["image_fit_mode"] == "custom"
    assert settings["image_width_mm"] == 91.0
    assert settings["generator_name"] == "Pixel Art"
