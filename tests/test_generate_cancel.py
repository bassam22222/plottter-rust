"""Cancel, then Generate again while the cancelled run is still working.

The settings panel's Generate replaced ``self._worker`` with the new worker,
dropping its only reference to the cancelled one. When that thread's run()
returned, Python freed the QThread from inside the thread, before Qt marked it
finished, and the app aborted with "QThread: Destroyed while thread is still
running" (2 in 30 runs of this scenario).
"""

from __future__ import annotations

import threading

import pytest

from plottter.generators.base import Generator
from plottter.models import Canvas, Layer, Project


class _GatedGenerator(Generator):
    """First run blocks until released, ignoring cancel (like one long
    numpy step); later runs return at once."""

    name = "Gated"
    category = "math"

    def __init__(self) -> None:
        self.release = threading.Event()
        self.calls = 0

    def get_parameters(self):
        return []

    def get_presets(self):
        return []

    def generate(self, params, canvas, progress_callback=None, cancelled_callback=None):
        self.calls += 1
        if self.calls == 1:
            self.release.wait(timeout=10)
            return [[(1.0, 1.0), (2.0, 2.0)]]
        return [[(10.0, 10.0), (20.0, 20.0)]]


@pytest.fixture
def panel(qtbot):
    from plottter.gui.project_controller import ProjectController
    from plottter.gui.settings_panel import SettingsPanel

    project = Project(name="P", canvas=Canvas.from_preset("A4"))
    project.add_layer(Layer(name="L"))
    p = SettingsPanel(ProjectController(project))
    qtbot.addWidget(p)
    p.on_mode_changed("Math Art")
    return p


def test_cancelled_worker_is_kept_until_it_exits(panel, qtbot):
    gen = _GatedGenerator()
    panel.set_generator(gen)

    panel._on_generate()
    first = panel._worker
    qtbot.waitUntil(lambda: gen.calls == 1, timeout=5000)
    panel._on_cancel()

    panel._on_generate()
    assert panel._worker is not first
    assert first in panel._orphaned_workers  # still referenced while running

    gen.release.set()
    qtbot.waitUntil(lambda: not panel._worker.isRunning(), timeout=5000)
    qtbot.waitUntil(lambda: first not in panel._orphaned_workers, timeout=5000)
    assert not first.isRunning()

    # Only the second run's result lands; the cancelled one is dropped.
    layer = panel._controller.current_project.layers[0]
    assert layer.paths == [[(10.0, 10.0), (20.0, 20.0)]]
