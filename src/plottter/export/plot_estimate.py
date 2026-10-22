"""Plot-time estimation for the AxiDraw dialog.

Two estimators, same ``settings`` dict as :func:`plottter.export.axidraw.
plot_svg_string`:

* :func:`estimate_plot_time` — an **analytic model** of pyaxidraw's motion
  planner.  Instant for any project and needs no pyaxidraw.  It reproduces
  the planner's kinematics (``axidrawinternal/motion.py``): per-vertex speed
  limits from acceleration *and* cornering, a backward pass so every slowdown
  is reachable, then trapezoidal/triangular segment profiles; pen-up moves are
  single trapezoids; pen raise/lower times use the servo formula from
  ``pen_handling.py``.  Typically within ~10 % of the simulation.  NumPy
  solves every path at once (~0.3 s per million points).
* :func:`simulate_plot_time` — pyaxidraw's own **preview mode** (no device
  needed), which runs the real planner and reports its time estimate.  Exact
  by definition, but needs pyaxidraw installed and takes ~1 s per 100k
  points.

Constants below are pyaxidraw's defaults (``axidrawinternal/axidraw_conf.py``,
v3.x) for the options Plottter does not expose.  Units: pyaxidraw plans in
inches and seconds; the public API here takes mm and returns seconds.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from plottter.models.path import Polyline

MM_PER_INCH = 25.4

# --- pyaxidraw defaults (axidraw_conf.py) ---------------------------------
#: Max XY speed in high-resolution mode (the default), inches/s.
SPEED_LIM_XY_HR = 8.6979
#: Speed options are percentages of the limit over 110, not 100.
_SPEED_DIVISOR = 110.0
#: Pen-down / pen-up acceleration, inches/s², scaled by the ``accel`` option (%).
ACCEL_RATE_PD = 40.0
ACCEL_RATE_PU = 60.0
ACCEL_PCT = 75
#: ``const_speed`` multiplies the pen-down speed by this (high-res mode).
CONST_SPEED_FACTOR_HR = 0.4
#: Cornering factor; the planner uses ``cornering / 5000`` as a rounding radius.
CORNERING = 10.0
#: Servo timing (standard, non-narrow-band servo).
SERVO_MOVE_MIN_MS = 45.0
SERVO_MOVE_SLOPE_MS = 2.69
SERVO_SWEEP_TIME_MS = 200.0
PEN_RATE_RAISE = 75
PEN_RATE_LOWER = 50


@dataclass
class PlotEstimate:
    """Breakdown of an estimated plot.  Seconds are wall-clock plotter time."""

    seconds: float
    draw_seconds: float
    travel_seconds: float
    pen_seconds: float
    draw_mm: float
    travel_mm: float
    lifts: int
    source: str  # "model" | "simulation"
    #: Simulation only: pyaxidraw reported that part of the plot lies outside
    #: the selected model's physical range and would be clipped.
    clipped: bool = False


# ----------------------------------------------------------------------
# Settings → planner parameters
# ----------------------------------------------------------------------


def _speeds_in_s(settings: dict) -> tuple[float, float]:
    """(pen-down, pen-up) speed limits in inches/s for *settings*."""
    pct_down = min(max(float(settings.get("speed_pendown", 25)), 1.0), 110.0)
    pct_up = min(max(float(settings.get("speed_penup", 75)), 1.0), 200.0)
    v_down = pct_down * SPEED_LIM_XY_HR / _SPEED_DIVISOR
    v_up = pct_up * SPEED_LIM_XY_HR / _SPEED_DIVISOR
    if settings.get("const_speed", False):
        v_down *= CONST_SPEED_FACTOR_HR
    return v_down, v_up


def _accels_in_s2(settings: dict) -> tuple[float, float]:
    pct = min(max(float(settings.get("accel", ACCEL_PCT)), 1.0), 110.0) / 100.0
    return ACCEL_RATE_PD * pct, ACCEL_RATE_PU * pct


def pen_cycle_ms(settings: dict) -> tuple[float, float]:
    """(raise, lower) servo times in ms, including the configured delays.

    Mirrors ``pen_handling.PenHeightTimes.update``: a 4th-power blend of the
    fast-sweep transit time and the rate-limited sweep time, zero when the
    up/down positions coincide, plus ``pen_delay_up`` / ``pen_delay_down``.
    """
    v_dist = abs(float(settings.get("pen_pos_up", 60)) - float(settings.get("pen_pos_down", 40)))

    def _time(rate: float) -> float:
        if v_dist < 0.9:
            return 0.0
        fast = SERVO_MOVE_SLOPE_MS * v_dist + SERVO_MOVE_MIN_MS
        slow = SERVO_SWEEP_TIME_MS * v_dist / rate
        return float(int((fast ** 4 + slow ** 4) ** 0.25))

    raise_ms = _time(PEN_RATE_RAISE) + float(settings.get("pen_delay_up", 0))
    lower_ms = _time(PEN_RATE_LOWER) + float(settings.get("pen_delay_down", 0))
    return max(0.0, raise_ms), max(0.0, lower_ms)


# ----------------------------------------------------------------------
# Kinematics
# ----------------------------------------------------------------------


def _segment_seconds(d, vi, vf, v_max: float, a: float):
    """Time to cover *d* from speed *vi* to *vf* with cruise *v_max* and accel *a*.

    Works on scalars or NumPy arrays.  Trapezoid when the distance allows
    reaching ``v_max``; otherwise a triangular profile peaking at the highest
    speed reachable within *d*.  ``vi``/``vf`` are assumed reachable (the
    caller's passes guarantee it).
    """
    d = np.asarray(d, dtype=float)
    vi = np.minimum(vi, v_max)
    vf = np.minimum(vf, v_max)
    d_acc = (v_max * v_max - vi * vi) / (2.0 * a)
    d_dec = (v_max * v_max - vf * vf) / (2.0 * a)
    trapezoid = (v_max - vi) / a + (v_max - vf) / a + (d - d_acc - d_dec) / v_max
    v_peak = np.sqrt(np.maximum((2.0 * a * d + vi * vi + vf * vf) / 2.0, 0.0))
    v_peak = np.maximum(np.maximum(v_peak, vi), vf)
    triangle = (v_peak - vi) / a + (v_peak - vf) / a
    return np.where(d <= 0.0, 0.0, np.where(d >= d_acc + d_dec, trapezoid, triangle))


def _flatten(paths: list[Polyline]) -> tuple[np.ndarray, np.ndarray]:
    """(points as an (n, 2) float array, points per path) for *paths*."""
    lens = np.fromiter((len(p) for p in paths), dtype=np.int64, count=len(paths))
    n = int(lens.sum())
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.chain.from_iterable(paths)),
        dtype=float,
        count=2 * n,
    )
    return flat.reshape(-1, 2), lens


def _draw_seconds(
    pts: np.ndarray, lens: np.ndarray, v_max: float, a: float
) -> tuple[float, float]:
    """(seconds, length) to draw every path, with the planner's speed profile.

    *pts* holds all paths' points (inches) back to back, *lens* the points per
    path (each >= 2).  Per path, the planner caps each vertex speed by
    acceleration from the previous vertex, by ``v_max`` and by the cornering
    limit (forward pass), then so the next vertex stays reachable while
    decelerating (backward pass); paths start and end at rest.

    With ``w = v²`` and ``S`` the running sum of ``2·a·d`` over the vertices,
    the forward pass ``w_i = min(w_{i-1} + 2a·d_{i-1}, cap_i)`` is
    ``minimum.accumulate(cap − S) + S``, and the backward pass is the same
    from the other end.  The zero caps at every path's start and end reset
    both passes, so all paths are solved at once.
    """
    seg = np.diff(pts, axis=0)
    keep = np.ones(len(seg), dtype=bool)
    keep[(np.cumsum(lens) - 1)[:-1]] = False  # hops between paths
    path_id = np.repeat(np.arange(len(lens)), lens - 1)
    seg = seg[keep]
    d = np.hypot(seg[:, 0], seg[:, 1])
    nonzero = d >= 1e-9  # zero-length steps don't turn a corner
    seg, d, path_id = seg[nonzero], d[nonzero], path_id[nonzero]
    m = len(d)
    if m == 0:
        return 0.0, 0.0
    unit = seg / d[:, None]
    first = np.ones(m, dtype=bool)
    first[1:] = path_id[1:] != path_id[:-1]
    last = np.ones(m, dtype=bool)
    last[:-1] = path_id[1:] != path_id[:-1]

    # Speed cap (squared) at the vertex starting each segment: cornering at
    # the turn from the previous segment, or rest at a path's start.
    cosine = np.zeros(m)
    cosine[1:] = -(unit[1:, 0] * unit[:-1, 0] + unit[1:, 1] * unit[:-1, 1])
    root = np.sqrt(np.maximum(0.0, (1.0 - cosine) / 2.0))
    denom = 1.0 - root
    with np.errstate(divide="ignore", invalid="ignore"):
        rfactor = np.where(denom > 1e-4, (CORNERING / 5000.0) * root / denom, 1e5)
    cap_start = np.minimum(v_max * v_max, a * rfactor)
    cap_start[first] = 0.0

    # Vertex list: each segment's start vertex, plus one end vertex per path.
    seg_vertex = np.arange(m) + (np.cumsum(last) - last)
    n_vertices = m + int(last.sum())
    cap = np.zeros(n_vertices)
    cap[seg_vertex] = cap_start
    step = np.zeros(n_vertices)
    step[seg_vertex] = 2.0 * a * d
    S = np.concatenate(([0.0], np.cumsum(step)[:-1]))
    w = np.minimum.accumulate(cap - S) + S
    w = np.minimum(w, np.minimum.accumulate((w + S)[::-1])[::-1] - S)
    v = np.sqrt(np.maximum(w, 0.0))
    seconds = _segment_seconds(d, v[seg_vertex], v[seg_vertex + 1], v_max, a)
    return float(seconds.sum()), float(d.sum())


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def estimate_plot_time(
    layers_paths: Iterable[Iterable[Polyline]],
    settings: dict,
    *,
    home: tuple[float, float] = (0.0, 0.0),
) -> PlotEstimate:
    """Analytic plot-time estimate for *layers_paths* (mm) under *settings*.

    Paths are plotted in the given order (Plottter never lets pyaxidraw
    reorder).  The pen starts and finishes raised at *home*; every path costs
    a pen-up move from the previous end, one lower, the drawing, one raise.
    """
    v_down, v_up = _speeds_in_s(settings)
    a_down, a_up = _accels_in_s2(settings)
    raise_ms, lower_ms = pen_cycle_ms(settings)
    pen_cycle_s = (raise_ms + lower_ms) / 1000.0
    home_in = np.array(home, dtype=float) / MM_PER_INCH

    paths = [p for layer in layers_paths for p in layer if len(p) >= 2]
    lifts = len(paths)
    if lifts:
        pts, lens = _flatten(paths)
        pts = pts / MM_PER_INCH
        starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
        ends = starts + lens - 1
        hop_from = np.vstack([home_in, pts[ends]])
        hop_to = np.vstack([pts[starts], home_in])
        draw_s, draw_in = _draw_seconds(pts, lens, v_down, a_down)
    else:
        hop_from = hop_to = home_in[None, :]
        draw_s = draw_in = 0.0
    hops = np.hypot(*(hop_to - hop_from).T)
    travel_in = float(hops.sum())
    travel_s = float(_segment_seconds(hops, 0.0, 0.0, v_up, a_up).sum())
    pen_s = lifts * pen_cycle_s
    return PlotEstimate(
        seconds=draw_s + travel_s + pen_s,
        draw_seconds=draw_s,
        travel_seconds=travel_s,
        pen_seconds=pen_s,
        draw_mm=draw_in * MM_PER_INCH,
        travel_mm=travel_in * MM_PER_INCH,
        lifts=lifts,
        source="model",
    )


def simulate_plot_time(svg_data: str, settings: dict) -> PlotEstimate | None:
    """Run pyaxidraw's preview mode on *svg_data* and return its estimate.

    Returns ``None`` when pyaxidraw is not installed.  Uses the same option
    mapping as :func:`plottter.export.axidraw.plot_svg_string`, with
    ``preview=True`` so no device is touched.  The draw/travel/pen split is
    not reported by pyaxidraw; those fields carry the distances it measured
    and zero seconds.
    """
    try:
        from pyaxidraw import axidraw as axidraw_module
    except ImportError:
        return None

    # Capture pyaxidraw's console messages (the bounds warning among them)
    # instead of letting a background estimate write to stdout.
    messages: list[str] = []
    ad = axidraw_module.AxiDraw(user_message_fun=messages.append)
    ad.plot_setup(svg_data)
    ad.options.speed_pendown = int(settings.get("speed_pendown", 25))
    ad.options.speed_penup = int(settings.get("speed_penup", 75))
    ad.options.pen_pos_down = int(settings.get("pen_pos_down", 40))
    ad.options.pen_pos_up = int(settings.get("pen_pos_up", 60))
    ad.options.pen_delay_down = int(settings.get("pen_delay_down", 0))
    ad.options.pen_delay_up = int(settings.get("pen_delay_up", 0))
    ad.options.const_speed = bool(settings.get("const_speed", False))
    ad.options.model = int(settings.get("model", 2))
    ad.options.reordering = 0
    ad.options.preview = True
    ad.options.report_time = False
    ad.plot_run()
    stats = ad.plot_status.stats
    return PlotEstimate(
        seconds=float(ad.time_estimate),
        draw_seconds=0.0,
        travel_seconds=0.0,
        pen_seconds=0.0,
        draw_mm=float(getattr(stats, "down_travel_inch", 0.0)) * MM_PER_INCH,
        travel_mm=float(getattr(stats, "up_travel_inch", 0.0)) * MM_PER_INCH,
        lifts=int(getattr(ad, "pen_lifts", 0)),
        source="simulation",
        clipped=any("(bounds)" in str(m) for m in messages),
    )


def format_duration(seconds: float) -> str:
    """Human-friendly duration: ``"42 s"``, ``"12 min"``, ``"1 h 05 min"``."""
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{int(round(seconds))} s"
    minutes = int(round(seconds / 60.0))
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"
