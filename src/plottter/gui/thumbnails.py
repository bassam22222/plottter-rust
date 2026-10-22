"""Project thumbnails for File → Recent Projects.

A small PNG of the drawing is written to ``~/.plottter/thumbnails/`` whenever
a project is saved (and when one is opened without an up-to-date thumbnail).
They live there rather than inside the ``.plottter`` file because a project
can be over 100 MB of gzipped JSON: the menu could never open it just to show
a picture.  Each file is named after a hash of the project's absolute path.

``PLOTTTER_THUMBNAIL_DIR`` overrides the folder (the test suite uses it so it
never touches the real one).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Iterable

from plottter.models import Layer, Project

#: Longest side of a thumbnail, in pixels.
THUMBNAIL_SIZE = 256


def thumbnail_dir() -> Path:
    override = os.environ.get("PLOTTTER_THUMBNAIL_DIR")
    return Path(override) if override else Path.home() / ".plottter" / "thumbnails"


def thumbnail_path(project_path: str) -> Path:
    """Where the thumbnail of the project saved at *project_path* lives."""
    key = os.path.abspath(project_path).encode("utf-8", "surrogateescape")
    return thumbnail_dir() / f"{hashlib.sha1(key).hexdigest()[:20]}.png"


def thumbnail_is_current(project_path: str) -> bool:
    """True when a thumbnail exists and is no older than the project file."""
    thumb = thumbnail_path(project_path)
    try:
        return thumb.stat().st_mtime >= os.path.getmtime(project_path)
    except OSError:
        return False


def render_thumbnail(
    project: Project,
    size: int = THUMBNAIL_SIZE,
    layer_paths: Callable[[Layer], Iterable] | None = None,
):
    """Render *project*'s visible layers on white paper into a ``QImage``.

    *layer_paths* may return ready-made ``QPainterPath``s (mm coordinates)
    for a layer, such as the canvas's cached ones; by default each layer's
    path is built from its polylines.
    """
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QColor, QImage, QPainter, QPen

    from plottter.gui.canvas_widget._render_cache import build_layer_path

    canvas = project.canvas
    longest = max(canvas.width_mm, canvas.height_mm, 1e-6)
    scale = size / longest
    width = max(1, round(canvas.width_mm * scale))
    height = max(1, round(canvas.height_mm * scale))
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor("white"))

    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(scale, scale)
        for layer in project.layers:
            if not layer.visible or not layer.paths:
                continue
            color = QColor(layer.color)
            color.setAlphaF(max(0.0, min(1.0, layer.opacity)))
            pen = QPen(color)
            pen.setCosmetic(True)  # a hairline whatever the scale
            pen.setWidthF(0.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            paths = layer_paths(layer) if layer_paths is not None else [build_layer_path(layer)]
            for path in paths:
                painter.drawPath(path)
    finally:
        painter.end()
    return image


def save_thumbnail(
    project: Project,
    project_path: str,
    layer_paths: Callable[[Layer], Iterable] | None = None,
) -> bool:
    """Write *project*'s thumbnail for *project_path*.  Never raises.

    Returns False when it could not be written; a missing thumbnail only
    means the Recent Projects entry has no picture.
    """
    try:
        thumb = thumbnail_path(project_path)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        image = render_thumbnail(project, layer_paths=layer_paths)
        tmp = thumb.with_suffix(".tmp.png")
        if not image.save(str(tmp), "PNG"):
            return False
        os.replace(tmp, thumb)
        return True
    except Exception:  # noqa: BLE001 — a thumbnail must never break a save
        return False


def prune_thumbnails(keep: Iterable[str]) -> None:
    """Delete every thumbnail except those of the project paths in *keep*."""
    folder = thumbnail_dir()
    wanted = {thumbnail_path(p).name for p in keep}
    try:
        entries = list(folder.glob("*.png"))
    except OSError:
        return
    for entry in entries:
        if entry.name not in wanted:
            try:
                entry.unlink()
            except OSError:
                pass
