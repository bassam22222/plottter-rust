"""Per-layer stats and plot-time estimates (gui/layer_stats.py) and where they show."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from plottter.export.plot_estimate import estimate_plot_time  # noqa: E402
from plottter.gui.layer_stats import (  # noqa: E402
    LayerStats,
    compute_layer_stats,
    format_distance,
    stats_line,
    stats_tooltip,
)
from plottter.models import Canvas, Layer, Project  # noqa: E402

_SETTINGS = {
    "speed_pendown": 25, "speed_penup": 75, "pen_pos_down": 40, "pen_pos_up": 60,
    "pen_delay_down": 125, "pen_delay_up": 0, "const_speed": False,
}

_SQUARE = [(20.0, 20.0), (120.0, 20.0), (120.0, 120.0), (20.0, 120.0), (20.0, 20.0)]
_LINE = [(30.0, 150.0), (130.0, 150.0)]


def _controller(*layers: Layer):
    from plottter.gui.project_controller import ProjectController

    project = Project(name="t", canvas=Canvas.from_preset("A4"))
    for layer in layers:
        project.add_layer(layer)
    return ProjectController(project)


def _service(controller, settings=None, calls=None):
    from plottter.gui.layer_stats import LayerStatsService

    current = {"value": dict(settings or _SETTINGS)}

    def loader():
        if calls is not None:
            calls.append(1)
        return dict(current["value"])

    service = LayerStatsService(controller, debounce_ms=1, settings_loader=loader)
    service._test_settings = current  # lets a test change what the loader returns
    return service


# ----------------------------------------------------------------------
# Pure functions
# ----------------------------------------------------------------------


def test_compute_layer_stats_matches_the_estimator():
    paths = [_SQUARE, _LINE, [(5.0, 5.0)]]
    stats = compute_layer_stats(paths, _SETTINGS)
    est = estimate_plot_time([paths], _SETTINGS)
    assert stats.paths == 3
    assert stats.points == 8
    assert stats.lifts == 2  # the one-point path is never drawn
    assert stats.draw_mm == pytest.approx(500.0)
    assert stats.seconds == pytest.approx(est.seconds)
    assert stats.travel_mm == pytest.approx(est.travel_mm)
    assert stats.seconds == pytest.approx(
        stats.draw_seconds + stats.travel_seconds + stats.pen_seconds
    )


def test_compute_layer_stats_empty_layer():
    stats = compute_layer_stats([], _SETTINGS)
    assert (stats.paths, stats.points, stats.lifts, stats.seconds) == (0, 0, 0, 0.0)


@pytest.mark.parametrize(
    "mm, text",
    [(0, "0 mm"), (850.4, "850 mm"), (4200, "4.2 m"), (412_000, "412 m"),
     (1_250_000, "1.2 km"), (12_345_678, "12.3 km")],
)
def test_format_distance(mm, text):
    assert format_distance(mm) == text


def _stats(**kw) -> LayerStats:
    base = dict(paths=22323, points=558075, draw_mm=412_000.0, travel_mm=38_000.0,
                lifts=22323, seconds=8580.0, draw_seconds=6660.0,
                travel_seconds=540.0, pen_seconds=1380.0)
    base.update(kw)
    return LayerStats(**base)


def test_stats_line():
    assert stats_line(0, None) == "Empty"
    assert stats_line(1, None) == "1 path · …"
    assert stats_line(22323, None) == "22,323 paths · …"
    assert stats_line(22323, _stats()) == "22,323 paths · 412 m · ~2 h 23 min"


def test_stats_tooltip_names_the_settings_used():
    text = stats_tooltip(_stats(), dict(_SETTINGS, const_speed=True))
    assert "Drawing: 412 m" in text and "Travel: 38 m" in text
    assert "Pen lifts: 22,323" in text and "Points: 558,075" in text
    assert "~2 h 23 min" in text
    assert "drawing 25%" in text and "travel 75%" in text and "constant speed" in text
    assert stats_tooltip(None, _SETTINGS).startswith("Measuring")


# ----------------------------------------------------------------------
# The service
# ----------------------------------------------------------------------


def test_service_measures_every_layer(qtbot):
    a, b = Layer(name="A", paths=[_SQUARE]), Layer(name="B", paths=[_LINE, _LINE])
    service = _service(_controller(a, b))
    assert service.wait_idle()
    assert service.stats(a.id).draw_mm == pytest.approx(400.0)
    assert service.stats(b.id).paths == 2
    assert service.is_current(a.id) and service.is_current(b.id)


def test_service_recomputes_when_paths_change(qtbot):
    layer = Layer(name="A", paths=[_SQUARE])
    ctrl = _controller(layer)
    service = _service(ctrl)
    assert service.wait_idle()
    with qtbot.waitSignal(service.stats_changed, timeout=5000) as blocker:
        ctrl.set_layer_paths(layer.id, [_LINE])
        assert not service.is_current(layer.id)
    assert blocker.args == [layer.id]
    assert service.stats(layer.id).draw_mm == pytest.approx(100.0)
    assert service.is_current(layer.id)


def test_service_ignores_name_opacity_and_visibility(qtbot, monkeypatch):
    layer = Layer(name="A", paths=[_SQUARE])
    ctrl = _controller(layer)
    service = _service(ctrl)
    assert service.wait_idle()

    import plottter.gui.layer_stats as mod

    computed = []
    real = mod.compute_layer_stats
    monkeypatch.setattr(mod, "compute_layer_stats", lambda *a: computed.append(1) or real(*a))
    ctrl.set_layer_name(layer.id, "renamed")
    ctrl.set_layer_opacity(layer.id, 0.4)
    ctrl.set_layer_visible(layer.id, False)
    ctrl.set_layer_color(layer.id, "#ff0000")
    assert service.wait_idle()
    assert computed == []
    assert service.is_current(layer.id)


def test_service_drops_results_for_superseded_paths(qtbot):
    layer = Layer(name="A", paths=[_SQUARE])
    ctrl = _controller(layer)
    service = _service(ctrl)
    assert service.wait_idle()
    # A result computed for an older version must not overwrite newer stats.
    version = service._versions[layer.id]
    service._on_layer_done(layer.id, version - 1, _stats())
    assert service.stats(layer.id).draw_mm == pytest.approx(400.0)
    # Nor may one for a layer that has since been removed.
    ctrl.remove_layer(layer.id)
    service._on_layer_done(layer.id, version, _stats())
    assert service.stats(layer.id) is None


def test_service_handles_added_removed_and_loaded_projects(qtbot):
    ctrl = _controller(Layer(name="A", paths=[_SQUARE]))
    service = _service(ctrl)
    assert service.wait_idle()
    new = Layer(name="B", paths=[_LINE])
    ctrl.add_layer(new)
    assert service.wait_idle()
    assert service.stats(new.id).draw_mm == pytest.approx(100.0)

    ctrl.remove_layer(new.id)
    assert service.stats(new.id) is None

    other = Layer(name="C", paths=[_LINE, _SQUARE])
    project = Project(name="other", canvas=Canvas.from_preset("A4"), layers=[other])
    with qtbot.waitSignal(service.all_stats_changed, timeout=1000):
        ctrl.load_project(project)
    assert service.wait_idle()
    assert service.stats(other.id).draw_mm == pytest.approx(500.0)


def test_service_reestimates_when_plot_settings_change(qtbot):
    layer = Layer(name="A", paths=[_SQUARE, _LINE])
    ctrl = _controller(layer)
    service = _service(ctrl)
    assert service.wait_idle()
    slow = service.stats(layer.id).seconds

    service.refresh_settings()  # unchanged → nothing to do
    assert service.is_current(layer.id)

    service._test_settings["value"] = dict(_SETTINGS, speed_pendown=80)
    with qtbot.waitSignal(service.all_stats_changed, timeout=1000):
        service.refresh_settings()
    assert service.wait_idle()
    assert service.stats(layer.id).seconds < slow
    assert service.settings()["speed_pendown"] == 80


def test_service_reads_the_axidraw_dialogs_remembered_settings(qtbot):
    from PyQt6.QtCore import QSettings
    from plottter.gui.layer_stats import LayerStatsService

    QSettings("Plottter", "Plottter").setValue("axidraw/speed_pendown", 61)
    try:
        service = LayerStatsService(_controller(Layer(name="A")))
        assert service.settings()["speed_pendown"] == 61
    finally:
        QSettings("Plottter", "Plottter").remove("axidraw/speed_pendown")


# ----------------------------------------------------------------------
# Layer rows and the status bar
# ----------------------------------------------------------------------


def _row(panel, layer_id):
    return panel._row_widget(layer_id)


def test_layer_row_shows_stats_line(qtbot):
    from plottter.gui.layer_panel import LayerPanel

    full = Layer(name="Full", paths=[_SQUARE, _LINE])
    empty = Layer(name="Empty")
    ctrl = _controller(full, empty)
    service = _service(ctrl)
    panel = LayerPanel(ctrl, stats_service=service)
    qtbot.addWidget(panel)
    assert service.wait_idle()
    row = _row(panel, full.id)
    stats = service.stats(full.id)
    assert row._stats_label.text() == stats_line(2, stats)
    assert row._stats_label.text().startswith("2 paths · 500 mm · ~")
    assert "Pen lifts: 2" in row._stats_label.toolTip()
    assert _row(panel, empty.id)._stats_label.text() == "Empty"

    # New paths: the count updates at once, the rest once measured.
    ctrl.set_layer_paths(full.id, [_LINE])
    assert row._stats_label.text() == "1 path · …"
    assert service.wait_idle()
    assert row._stats_label.text().startswith("1 path · 100 mm · ~")


def test_layer_row_without_a_service_shows_the_count(qtbot):
    from plottter.gui.layer_panel import LayerPanel

    layer = Layer(name="A", paths=[_SQUARE] * 1234)
    ctrl = _controller(layer, Layer(name="B"))
    panel = LayerPanel(ctrl)
    qtbot.addWidget(panel)
    assert _row(panel, layer.id)._stats_label.text() == "1,234 paths"
    assert _row(panel, ctrl.current_project.layers[1].id)._stats_label.text() == "Empty"


def test_layer_row_pen_badge_only_when_set(qtbot):
    from plottter.gui.layer_panel import LayerPanel

    layer = Layer(name="A", paths=[_LINE])
    ctrl = _controller(layer)
    panel = LayerPanel(ctrl)
    qtbot.addWidget(panel)
    row = _row(panel, layer.id)
    assert row._pen_label.isHidden()
    ctrl.set_layer_pen_width(layer.id, 0.7)
    assert not row._pen_label.isHidden() and row._pen_label.text() == "0.7 mm"


@pytest.fixture
def main_window(qtbot):
    from plottter.gui.main_window import MainWindow

    ctrl = _controller(
        Layer(name="A", paths=[_SQUARE]), Layer(name="B", paths=[_LINE, _LINE])
    )
    win = MainWindow(ctrl)
    # pytest-qt closes the window after the test; a modified project would
    # block that close on the "Save changes?" question.
    win._prompt_save_if_modified = lambda: True
    qtbot.addWidget(win)
    assert win._layer_stats.wait_idle()
    return win, ctrl


def test_status_bar_sums_visible_layers(main_window):
    win, ctrl = main_window
    a, b = ctrl.current_project.layers
    service = win._layer_stats
    text = win._status_travel.text()
    expected = service.stats(a.id).seconds + service.stats(b.id).seconds
    from plottter.export.plot_estimate import format_duration

    assert "Draw: 600 mm" in text
    assert f"Plot: ~{format_duration(expected)}" in text

    ctrl.set_layer_visible(b.id, False)
    text = win._status_travel.text()
    assert "Draw: 400 mm" in text
    assert f"Plot: ~{format_duration(service.stats(a.id).seconds)}" in text


def test_status_bar_waits_for_new_layers(main_window):
    win, ctrl = main_window
    ctrl.add_layer(Layer(name="C", paths=[_LINE]))
    assert "Plot: …" in win._status_travel.text()
    assert win._layer_stats.wait_idle()
    assert "Draw: 700 mm" in win._status_travel.text()


def test_opacity_drag_does_not_remeasure_the_drawing(main_window, monkeypatch):
    """Every opacity tick used to re-walk every point (~270 ms at 1.1 M points)."""
    win, ctrl = main_window
    layer = ctrl.current_project.layers[0]
    import plottter.gui.layer_stats as mod

    calls = []
    monkeypatch.setattr(mod, "estimate_plot_time", lambda *a, **k: calls.append(1))
    for value in (0.9, 0.8, 0.7):
        ctrl.set_layer_opacity(layer.id, value)
    ctrl.set_layer_name(layer.id, "renamed")
    assert win._layer_stats.wait_idle()
    assert calls == []
    assert "Draw: 600 mm" in win._status_travel.text()
