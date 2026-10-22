"""Per-layer drawing stats and plot-time estimates, kept up to date off the GUI thread.

:class:`LayerStatsService` watches the :class:`ProjectController` and
recomputes a layer's :class:`LayerStats` whenever its paths change, using the
speed and pen settings the AxiDraw dialog remembers.  The layer panel rows and
the status bar read the cached results, so renaming a layer, dragging its
opacity or toggling visibility never re-measures the drawing.

Each layer is estimated on its own, starting and ending at home: that is how
a layer is plotted (one layer per plot, with a pen swap in between).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6.QtCore import QCoreApplication, QObject, QThread, QTimer, pyqtSignal

from plottter.export.plot_estimate import estimate_plot_time, format_duration
from plottter.models.path import Polyline


@dataclass(frozen=True)
class LayerStats:
    """What plotting one layer involves.  Distances in mm, times in seconds."""

    paths: int
    points: int
    draw_mm: float
    travel_mm: float
    lifts: int
    seconds: float
    draw_seconds: float
    travel_seconds: float
    pen_seconds: float


def compute_layer_stats(paths: list[Polyline], settings: dict) -> LayerStats:
    """Stats for plotting *paths* alone from home under *settings*."""
    est = estimate_plot_time([paths], settings)
    return LayerStats(
        paths=len(paths),
        points=sum(len(p) for p in paths),
        draw_mm=est.draw_mm,
        travel_mm=est.travel_mm,
        lifts=est.lifts,
        seconds=est.seconds,
        draw_seconds=est.draw_seconds,
        travel_seconds=est.travel_seconds,
        pen_seconds=est.pen_seconds,
    )


# ----------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------


def format_distance(mm: float) -> str:
    """Compact distance: ``"850 mm"``, ``"4.2 m"``, ``"412 m"``, ``"1.3 km"``."""
    mm = max(0.0, float(mm))
    if mm < 1000.0:
        return f"{mm:.0f} mm"
    metres = mm / 1000.0
    if metres < 10.0:
        return f"{metres:.1f} m"
    if metres < 1000.0:
        return f"{metres:.0f} m"
    return f"{metres / 1000.0:,.1f} km"


def stats_line(path_count: int, stats: LayerStats | None) -> str:
    """The layer row's second line, e.g. ``"22,323 paths · 412 m · ~2 h 23 min"``.

    *path_count* is the layer's live count; *stats* may be ``None`` (not
    computed yet) or stale, in which case the distance and time are shown as
    ``…`` until they arrive.
    """
    if path_count == 0:
        return "Empty"
    noun = "path" if path_count == 1 else "paths"
    head = f"{path_count:,} {noun}"
    if stats is None:
        return f"{head} · …"
    return f"{head} · {format_distance(stats.draw_mm)} · ~{format_duration(stats.seconds)}"


def stats_tooltip(stats: LayerStats | None, settings: dict) -> str:
    """Full breakdown for the layer row's tooltip."""
    if stats is None:
        return "Measuring this layer…"
    if stats.paths == 0:
        return "This layer has no paths."
    speed = (
        f"drawing {settings.get('speed_pendown', '?')}% · "
        f"travel {settings.get('speed_penup', '?')}%"
    )
    if settings.get("const_speed"):
        speed += " · constant speed"
    return "\n".join([
        f"Drawing: {format_distance(stats.draw_mm)}",
        f"Travel: {format_distance(stats.travel_mm)}",
        f"Pen lifts: {stats.lifts:,}",
        f"Points: {stats.points:,}",
        "",
        f"Plot time: ~{format_duration(stats.seconds)}",
        f"   drawing {format_duration(stats.draw_seconds)}, "
        f"travel {format_duration(stats.travel_seconds)}, "
        f"pen up/down {format_duration(stats.pen_seconds)}",
        f"At the AxiDraw dialog's settings ({speed}),",
        "plotting this layer on its own from home.",
    ])


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------

#: Every stats worker that may still be running.  Holding them here means
#: Python never frees a QThread that is still running (that aborts the
#: process), even if the window that started it is gone.
_LIVE_WORKERS: set["_StatsWorker"] = set()
_QUIT_HOOKED = False


def _stop_all_workers() -> None:
    for worker in list(_LIVE_WORKERS):
        worker.cancel()
        worker.wait()
    _LIVE_WORKERS.clear()


class _StatsWorker(QThread):
    """Compute stats for a batch of ``(layer_id, version, paths)`` jobs."""

    layer_done = pyqtSignal(str, int, object)

    def __init__(self, jobs: list[tuple[str, int, list[Polyline]]], settings: dict) -> None:
        super().__init__()
        self.setObjectName("LayerStatsWorker")
        self._jobs = jobs
        self._settings = dict(settings)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        for layer_id, version, paths in self._jobs:
            if self._cancelled:
                return
            try:
                stats = compute_layer_stats(paths, self._settings)
            except Exception:  # noqa: BLE001 — a newer request follows any edit
                continue
            self.layer_done.emit(layer_id, version, stats)


# ----------------------------------------------------------------------
# Service
# ----------------------------------------------------------------------


def _default_settings_loader() -> dict:
    from plottter.gui.dialogs.axidraw_dialog import load_plot_settings

    return dict(load_plot_settings())


class LayerStatsService(QObject):
    """Cached :class:`LayerStats` per layer, recomputed in the background.

    Emits ``stats_changed(layer_id)`` when a layer's stats arrive and
    ``all_stats_changed()`` when every layer was invalidated (project load,
    new plot settings).
    """

    stats_changed = pyqtSignal(str)
    all_stats_changed = pyqtSignal()

    def __init__(
        self,
        controller,
        parent: QObject | None = None,
        *,
        debounce_ms: int = 150,
        settings_loader: Callable[[], dict] = _default_settings_loader,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._settings_loader = settings_loader
        self._settings = settings_loader()
        self._stats: dict[str, LayerStats] = {}
        self._versions: dict[str, int] = {}
        self._done: dict[str, int] = {}
        self._pending: set[str] = set()
        self._worker: _StatsWorker | None = None

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._start_batch)

        controller.paths_changed.connect(self._request)
        controller.layer_added.connect(self._request)
        controller.layer_removed.connect(self._forget)
        controller.project_loaded.connect(self._on_project_loaded)

        global _QUIT_HOOKED
        app = QCoreApplication.instance()
        if app is not None and not _QUIT_HOOKED:
            app.aboutToQuit.connect(_stop_all_workers)
            _QUIT_HOOKED = True

        self._request_all()

    # -- queries -------------------------------------------------------

    def stats(self, layer_id: str) -> LayerStats | None:
        """Last computed stats for *layer_id* (possibly stale), or ``None``."""
        return self._stats.get(layer_id)

    def is_current(self, layer_id: str) -> bool:
        """True when *layer_id*'s stats reflect its latest paths and settings."""
        version = self._versions.get(layer_id)
        return version is not None and self._done.get(layer_id) == version

    def settings(self) -> dict:
        """The plot settings the estimates use."""
        return dict(self._settings)

    # -- updates -------------------------------------------------------

    def refresh_settings(self) -> None:
        """Re-read the plot settings; re-estimate every layer if they changed."""
        new = self._settings_loader()
        if new != self._settings:
            self._settings = new
            self._request_all()
            self.all_stats_changed.emit()

    def _request(self, layer_id: str) -> None:
        self._versions[layer_id] = self._versions.get(layer_id, 0) + 1
        self._pending.add(layer_id)
        self._timer.start()

    def _request_all(self) -> None:
        for layer in self._controller.current_project.layers:
            self._request(layer.id)

    def _forget(self, layer_id: str) -> None:
        self._stats.pop(layer_id, None)
        self._versions.pop(layer_id, None)
        self._done.pop(layer_id, None)
        self._pending.discard(layer_id)

    def _on_project_loaded(self) -> None:
        self._stats.clear()
        self._done.clear()
        self._pending.clear()
        self._request_all()
        self.all_stats_changed.emit()

    def _start_batch(self) -> None:
        if self._worker is not None:
            return  # _on_batch_finished starts the next batch
        jobs = []
        for layer in self._controller.current_project.layers:
            if layer.id in self._pending:
                # A shallow copy: later edits to the layer can't race the worker.
                jobs.append((layer.id, self._versions[layer.id], list(layer.paths)))
        self._pending.clear()
        if not jobs:
            return
        worker = _StatsWorker(jobs, self._settings)
        worker.layer_done.connect(self._on_layer_done)
        worker.finished.connect(self._on_batch_finished)
        _LIVE_WORKERS.add(worker)
        self._worker = worker
        worker.start()

    def _on_layer_done(self, layer_id: str, version: int, stats: LayerStats) -> None:
        if self._versions.get(layer_id) != version:
            return  # the layer changed (or went away) since this job started
        self._stats[layer_id] = stats
        self._done[layer_id] = version
        self.stats_changed.emit(layer_id)

    def _on_batch_finished(self) -> None:
        worker = self.sender()
        if isinstance(worker, _StatsWorker):
            worker.wait()  # finished was emitted; run() is returning
            _LIVE_WORKERS.discard(worker)
        self._worker = None
        if self._pending:
            self._start_batch()

    def wait_idle(self, timeout_ms: int = 10000) -> bool:
        """Block until no work is queued or running (tests, scripts)."""
        import time

        deadline = time.monotonic() + timeout_ms / 1000.0
        while time.monotonic() < deadline:
            QCoreApplication.processEvents()
            if self._worker is None and not self._pending and not self._timer.isActive():
                return True
            if self._worker is not None:
                self._worker.wait(20)
            elif self._timer.isActive():
                self._timer.stop()
                self._start_batch()
        return False
