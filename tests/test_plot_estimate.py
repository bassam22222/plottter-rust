"""Plot-time estimation (export/plot_estimate.py).

The analytic model mirrors pyaxidraw's planner; when pyaxidraw is installed
the model is checked against its preview-mode simulation.
"""

from __future__ import annotations

import importlib.util
import math

import pytest

from plottter.export.plot_estimate import (
    PlotEstimate,
    estimate_plot_time,
    format_duration,
    pen_cycle_ms,
    simulate_plot_time,
)

_HAS_PYAXIDRAW = importlib.util.find_spec("pyaxidraw") is not None

_SETTINGS = {
    "speed_pendown": 25,
    "speed_penup": 75,
    "pen_pos_down": 40,
    "pen_pos_up": 60,
    "pen_delay_down": 125,
    "pen_delay_up": 0,
    "const_speed": False,
    "model": 6,
}


def _zigzag(rows: int, width: float, spacing: float, x0: float = 20.0, y0: float = 20.0) -> list:
    pts = []
    for r in range(rows):
        y = y0 + r * spacing
        xs = (x0, x0 + width) if r % 2 == 0 else (x0 + width, x0)
        pts.append((xs[0], y))
        pts.append((xs[1], y))
    return pts


# ----------------------------------------------------------------------
# Pen timing
# ----------------------------------------------------------------------


def test_pen_cycle_matches_pyaxidraw_values():
    # Verified against pyaxidraw 3.x: pen_pos 60/40, rates 75/50, delay_down 125
    # -> raise 100 ms, lower 108 + 125 = 233 ms.
    raise_ms, lower_ms = pen_cycle_ms(_SETTINGS)
    assert raise_ms == 100.0
    assert lower_ms == 233.0


def test_pen_cycle_zero_when_positions_coincide():
    s = dict(_SETTINGS, pen_pos_up=50, pen_pos_down=50, pen_delay_down=0)
    assert pen_cycle_ms(s) == (0.0, 0.0)


# ----------------------------------------------------------------------
# Analytic model
# ----------------------------------------------------------------------


def test_empty_project_is_zero():
    est = estimate_plot_time([[]], _SETTINGS)
    assert est.seconds == 0.0 and est.lifts == 0 and est.draw_mm == 0.0


def test_single_line_breakdown():
    # One 100 mm line starting at home: travel out is 0, return home ~100 mm.
    est = estimate_plot_time([[[(0.0, 0.0), (100.0, 0.0)]]], _SETTINGS)
    assert est.lifts == 1
    assert est.draw_mm == pytest.approx(100.0)
    assert est.travel_mm == pytest.approx(100.0)
    # 25 % of 8.6979 in/s / 110 = 1.977 in/s = 50.2 mm/s cruise; with
    # accel/decel the 100 mm line takes a bit over 2 s.
    assert 2.0 < est.draw_seconds < 2.6
    assert est.pen_seconds == pytest.approx(0.333)
    assert est.seconds == pytest.approx(est.draw_seconds + est.travel_seconds + est.pen_seconds)
    assert est.source == "model"


def test_faster_speed_is_quicker_and_const_speed_slower():
    paths = [[_zigzag(40, 100.0, 1.0)]]
    base = estimate_plot_time(paths, _SETTINGS).seconds
    fast = estimate_plot_time(paths, dict(_SETTINGS, speed_pendown=60)).seconds
    const = estimate_plot_time(paths, dict(_SETTINGS, const_speed=True)).seconds
    assert fast < base < const


def test_sharp_corners_cost_time():
    """A zigzag and a straight line of equal length: the zigzag must take
    longer because every 180° turn forces a near stop (cornering limit)."""
    zz = _zigzag(500, 2.0, 0.4)
    length = 500 * 2.0 + 499 * 0.4
    straight = [(0.0, 0.0), (length, 0.0)]
    t_zz = estimate_plot_time([[zz]], _SETTINGS).draw_seconds
    t_st = estimate_plot_time([[straight]], _SETTINGS).draw_seconds
    assert t_zz > 1.5 * t_st


def test_pen_delay_adds_per_lift():
    paths = [[[(0.0, 0.0), (10.0, 0.0)]] * 10]
    a = estimate_plot_time(paths, dict(_SETTINGS, pen_delay_down=0)).seconds
    b = estimate_plot_time(paths, dict(_SETTINGS, pen_delay_down=500)).seconds
    assert b - a == pytest.approx(10 * 0.5)


# ----------------------------------------------------------------------
# The NumPy model against the original per-vertex loop
# ----------------------------------------------------------------------


def _loop_estimate(layers_paths, settings, home=(0.0, 0.0)):
    """The estimator as first written, one vertex at a time (reference)."""
    from plottter.export import plot_estimate as pe

    def segment(d, vi, vf, v_max, a):
        if d <= 0.0:
            return 0.0
        vi, vf = min(vi, v_max), min(vf, v_max)
        d_acc = (v_max * v_max - vi * vi) / (2.0 * a)
        d_dec = (v_max * v_max - vf * vf) / (2.0 * a)
        if d >= d_acc + d_dec:
            return (v_max - vi) / a + (v_max - vf) / a + (d - d_acc - d_dec) / v_max
        v_peak = math.sqrt(max((2.0 * a * d + vi * vi + vf * vf) / 2.0, 0.0))
        v_peak = max(v_peak, vi, vf)
        return (v_peak - vi) / a + (v_peak - vf) / a

    def path_seconds(points, v_max, a):
        dists, dirs = [], []
        for i in range(1, len(points)):
            dx = points[i][0] - points[i - 1][0]
            dy = points[i][1] - points[i - 1][1]
            d = math.hypot(dx, dy)
            if d < 1e-9:
                continue
            dists.append(d)
            dirs.append((dx / d, dy / d))
        m = len(dists)
        if m == 0:
            return 0.0, 0.0
        delta = pe.CORNERING / 5000.0
        vel = [0.0] * (m + 1)
        for i in range(1, m):
            v = min(math.sqrt(vel[i - 1] ** 2 + 2.0 * a * dists[i - 1]), v_max)
            cosine = -(dirs[i - 1][0] * dirs[i][0] + dirs[i - 1][1] * dirs[i][1])
            root = math.sqrt(max(0.0, (1.0 - cosine) / 2.0))
            denom = 1.0 - root
            rfactor = (delta * root) / denom if denom > 1e-4 else 1e5
            vel[i] = min(v, math.sqrt(a * rfactor))
        for i in range(m - 1, 0, -1):
            vel[i] = min(vel[i], math.sqrt(vel[i + 1] ** 2 + 2.0 * a * dists[i]))
        total = sum(segment(dists[i], vel[i], vel[i + 1], v_max, a) for i in range(m))
        return total, sum(dists)

    v_down, v_up = pe._speeds_in_s(settings)
    a_down, a_up = pe._accels_in_s2(settings)
    draw_s = travel_s = draw_in = travel_in = 0.0
    lifts = 0
    pos = (home[0] / 25.4, home[1] / 25.4)
    for paths in layers_paths:
        for path in paths:
            if len(path) < 2:
                continue
            pts = [(p[0] / 25.4, p[1] / 25.4) for p in path]
            hop = math.hypot(pts[0][0] - pos[0], pts[0][1] - pos[1])
            travel_in += hop
            travel_s += segment(hop, 0.0, 0.0, v_up, a_up)
            secs, length = path_seconds(pts, v_down, a_down)
            draw_in += length
            draw_s += secs
            lifts += 1
            pos = pts[-1]
    hop = math.hypot(home[0] / 25.4 - pos[0], home[1] / 25.4 - pos[1])
    travel_in += hop
    travel_s += segment(hop, 0.0, 0.0, v_up, a_up)
    return draw_s, travel_s, draw_in * 25.4, travel_in * 25.4, lifts


def _random_layers(seed: int) -> list:
    """Random layers with the awkward cases mixed in."""
    import random

    rng = random.Random(seed)
    layers = []
    for _ in range(rng.randint(1, 3)):
        paths = []
        for _ in range(rng.randint(0, 40)):
            kind = rng.random()
            if kind < 0.1:
                paths.append([])  # empty path
            elif kind < 0.2:
                paths.append([(rng.uniform(0, 300), rng.uniform(0, 300))])  # one point
            elif kind < 0.3:
                p = (rng.uniform(0, 300), rng.uniform(0, 300))
                paths.append([p, p, p])  # no length at all
            else:
                pts = []
                for _ in range(rng.randint(2, 60)):
                    if pts and rng.random() < 0.15:
                        pts.append(pts[-1])  # repeated point
                    elif pts and rng.random() < 0.3:
                        x, y = pts[-1]  # tiny step, sharp turn
                        pts.append((x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2)))
                    else:
                        pts.append((rng.uniform(0, 300), rng.uniform(0, 300)))
                paths.append(pts)
        layers.append(paths)
    return layers


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize(
    "settings",
    [_SETTINGS, dict(_SETTINGS, speed_pendown=80, speed_penup=100, const_speed=True)],
    ids=["default", "fast-const"],
)
def test_numpy_model_matches_the_vertex_loop(seed, settings):
    layers = _random_layers(seed)
    home = (5.0, 7.0) if seed % 2 else (0.0, 0.0)
    draw_s, travel_s, draw_mm, travel_mm, lifts = _loop_estimate(layers, settings, home)
    est = estimate_plot_time(layers, settings, home=home)
    assert est.draw_seconds == pytest.approx(draw_s, rel=1e-9, abs=1e-9)
    assert est.travel_seconds == pytest.approx(travel_s, rel=1e-9, abs=1e-9)
    assert est.draw_mm == pytest.approx(draw_mm, rel=1e-9, abs=1e-9)
    assert est.travel_mm == pytest.approx(travel_mm, rel=1e-9, abs=1e-9)
    assert est.lifts == lifts


def test_numpy_model_handles_layers_without_drawable_paths():
    est = estimate_plot_time([[[]], [[(3.0, 4.0)]]], _SETTINGS)
    assert (est.seconds, est.lifts, est.draw_mm, est.travel_mm) == (0.0, 0, 0.0, 0.0)
    # A path with points but no length still costs its hop and pen cycle.
    est = estimate_plot_time([[[(30.0, 40.0), (30.0, 40.0)]]], _SETTINGS)
    assert est.lifts == 1 and est.draw_mm == 0.0
    assert est.travel_mm == pytest.approx(100.0)
    assert est.pen_seconds > 0.0


def test_format_duration():
    assert format_duration(42) == "42 s"
    assert format_duration(12 * 60 + 20) == "12 min"
    assert format_duration(3600 + 5 * 60) == "1 h 05 min"
    assert format_duration(-3) == "0 s"


# ----------------------------------------------------------------------
# Model vs pyaxidraw preview simulation
# ----------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_PYAXIDRAW, reason="pyaxidraw not installed")
def test_model_tracks_pyaxidraw_simulation():
    from plottter.export.axidraw import project_to_svg_string
    from plottter.models import Canvas, Layer, Project

    import random

    rng = random.Random(3)
    paths: list = [_zigzag(60, 80.0, 0.5, 30.0, 30.0)]
    for _ in range(40):  # scattered strokes with varied angles
        x, y = rng.uniform(20, 180), rng.uniform(20, 260)
        pts = [(x, y)]
        for _ in range(rng.randint(2, 12)):
            x += rng.uniform(-15, 15)
            y += rng.uniform(-15, 15)
            pts.append((max(10.0, min(200.0, x)), max(10.0, min(280.0, y))))
        paths.append(pts)
    proj = Project("est", Canvas.from_preset("A4"))
    proj.add_layer(Layer(name="L", color="#000000", paths=paths))

    model = estimate_plot_time([paths], _SETTINGS)
    sim = simulate_plot_time(project_to_svg_string(proj, None, _SETTINGS), _SETTINGS)
    assert isinstance(sim, PlotEstimate) and sim.source == "simulation"
    assert sim.lifts == model.lifts == len(paths)
    assert sim.draw_mm == pytest.approx(model.draw_mm, rel=0.02)
    assert math.isclose(model.seconds, sim.seconds, rel_tol=0.15), (model.seconds, sim.seconds)


@pytest.mark.skipif(not _HAS_PYAXIDRAW, reason="pyaxidraw not installed")
def test_simulation_flags_clipping_for_too_small_model(capsys):
    from plottter.export.axidraw import project_to_svg_string
    from plottter.models import Canvas, Layer, Project

    proj = Project("big", Canvas.from_preset("A3"))
    proj.add_layer(Layer(name="L", color="#000000", paths=[[(10.0, 10.0), (280.0, 400.0)]]))
    svg = project_to_svg_string(proj, None, _SETTINGS)
    small = simulate_plot_time(svg, dict(_SETTINGS, model=1))  # AxiDraw V3: A4-ish bed
    large = simulate_plot_time(svg, dict(_SETTINGS, model=6))  # SE/A2
    assert small.clipped is True
    assert large.clipped is False
    # Messages are captured, not printed.
    assert "Warning (bounds)" not in capsys.readouterr().out


def test_simulate_returns_none_without_pyaxidraw(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("pyaxidraw"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert simulate_plot_time("<svg/>", _SETTINGS) is None


# ----------------------------------------------------------------------
# AxiDraw dialog wiring
# ----------------------------------------------------------------------


def _dialog_project():
    from plottter.models import Canvas, Layer, Project

    proj = Project("est", Canvas.from_preset("A4"))
    proj.add_layer(Layer(name="L0", color="#000000", paths=[_zigzag(30, 80.0, 1.0)]))
    proj.add_layer(Layer(name="L1", color="#ff0000", paths=[[(10.0, 10.0), (150.0, 200.0)]]))
    return proj


def test_dialog_shows_estimate_and_updates_with_speed(qtbot):
    from plottter.gui.dialogs.axidraw_dialog import AxiDrawDialog

    proj = _dialog_project()
    dlg = AxiDrawDialog(proj, active_layer_id=proj.layers[0].id)
    qtbot.addWidget(dlg)
    qtbot.waitUntil(lambda: "Estimated plot time" in dlg._estimate_label.text(), timeout=10000)
    first = dlg._estimate_label.text()
    assert "pen lifts" in first and "2 pen lifts" in first

    # Faster drawing speed -> a new (smaller) estimate replaces the old text.
    dlg._speed_pendown.setValue(90)
    qtbot.waitUntil(
        lambda: "Estimated plot time" in dlg._estimate_label.text()
        and dlg._estimate_label.text() != first,
        timeout=10000,
    )
    before = dlg._estimate_model
    assert before is not None and before.lifts == 2

    # Single-layer scope -> one lift.
    dlg._scope_single_radio.setChecked(True)
    qtbot.waitUntil(
        lambda: dlg._estimate_model is not None and dlg._estimate_model.lifts == 1,
        timeout=10000,
    )
    dlg.close()
    assert dlg._estimate_worker is None or not dlg._estimate_worker.isRunning()


def test_dialog_estimate_is_blank_for_empty_layers(qtbot):
    from plottter.gui.dialogs.axidraw_dialog import AxiDrawDialog
    from plottter.models import Canvas, Layer, Project

    proj = Project("empty", Canvas.from_preset("A4"))
    proj.add_layer(Layer(name="L0", color="#000000"))
    dlg = AxiDrawDialog(proj, active_layer_id=proj.layers[0].id)
    qtbot.addWidget(dlg)
    qtbot.wait(600)  # past the debounce
    assert dlg._estimate_label.text() == ""
    dlg.close()
