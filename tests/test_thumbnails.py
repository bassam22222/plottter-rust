"""Project thumbnails (gui/thumbnails.py) and the Recent Projects menu."""

from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from plottter.gui import thumbnails  # noqa: E402
from plottter.models import Canvas, Layer, Project  # noqa: E402

_SQUARE = [(20.0, 20.0), (120.0, 20.0), (120.0, 120.0), (20.0, 120.0), (20.0, 20.0)]


@pytest.fixture
def thumb_dir(tmp_path, monkeypatch):
    folder = tmp_path / "thumbs"
    monkeypatch.setenv("PLOTTTER_THUMBNAIL_DIR", str(folder))
    return folder


def _project(**layer_kw) -> Project:
    project = Project(name="t", canvas=Canvas(width_mm=200.0, height_mm=100.0, margin_mm=5.0))
    project.add_layer(Layer(name="A", color="#ff0000", paths=[_SQUARE], **layer_kw))
    return project


def test_the_suite_never_uses_the_real_thumbnail_folder():
    from pathlib import Path

    assert thumbnails.thumbnail_dir() != Path.home() / ".plottter" / "thumbnails"


def test_thumbnail_path_is_stable_per_absolute_path(thumb_dir, tmp_path, monkeypatch):
    a = thumbnails.thumbnail_path(str(tmp_path / "x.plottter"))
    monkeypatch.chdir(tmp_path)
    assert thumbnails.thumbnail_path("x.plottter") == a  # relative → same file
    assert thumbnails.thumbnail_path(str(tmp_path / "y.plottter")) != a
    assert a.parent == thumb_dir and a.suffix == ".png"


def test_render_keeps_the_canvas_shape_and_draws_visible_layers(qapp):
    image = thumbnails.render_thumbnail(_project(), size=256)
    assert (image.width(), image.height()) == (256, 128)
    # The square's top edge (y = 20 mm → 25.6 px) is red; the paper is white.
    from PyQt6.QtGui import QColor

    def greenest_dip(img) -> int:  # an antialiased hairline straddles rows 25–26
        return min(QColor(img.pixel(64, y)).green() for y in range(23, 29))

    assert greenest_dip(image) < 200
    assert min(QColor(image.pixel(64, y)).red() for y in range(23, 29)) == 255
    assert QColor(image.pixel(220, 100)).name() == "#ffffff"

    hidden = thumbnails.render_thumbnail(_project(visible=False), size=256)
    assert greenest_dip(hidden) == 255


def test_save_writes_a_png_and_reports_current(thumb_dir, tmp_path, qapp):
    project_file = tmp_path / "p.plottter"
    project_file.write_text("{}")
    assert not thumbnails.thumbnail_is_current(str(project_file))
    assert thumbnails.save_thumbnail(_project(), str(project_file))
    thumb = thumbnails.thumbnail_path(str(project_file))
    assert thumb.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert thumbnails.thumbnail_is_current(str(project_file))

    # The project changing on disk afterwards makes it stale.
    later = time.time() + 5
    os.utime(project_file, (later, later))
    assert not thumbnails.thumbnail_is_current(str(project_file))
    assert list(thumb_dir.glob("*.tmp.png")) == []


def test_save_never_raises(thumb_dir, tmp_path, qapp):
    def broken(_layer):
        raise RuntimeError("boom")

    assert thumbnails.save_thumbnail(_project(), str(tmp_path / "p.plottter"), broken) is False


def test_prune_keeps_only_the_listed_projects(thumb_dir, tmp_path, qapp):
    keep, drop = str(tmp_path / "keep.plottter"), str(tmp_path / "drop.plottter")
    for path in (keep, drop):
        thumbnails.save_thumbnail(_project(), path)
    (thumb_dir / "notes.txt").write_text("not ours")
    thumbnails.prune_thumbnails([keep])
    assert thumbnails.thumbnail_path(keep).exists()
    assert not thumbnails.thumbnail_path(drop).exists()
    assert (thumb_dir / "notes.txt").exists()  # only PNGs are touched
    thumbnails.prune_thumbnails([])
    assert not thumbnails.thumbnail_path(keep).exists()


def test_prune_without_a_folder_is_harmless(thumb_dir):
    thumbnails.prune_thumbnails(["/nowhere.plottter"])


# ----------------------------------------------------------------------
# Main window: save, open, Recent Projects
# ----------------------------------------------------------------------


@pytest.fixture
def window(qtbot, thumb_dir):
    from PyQt6.QtCore import QSettings

    from plottter.gui.main_window import MainWindow
    from plottter.gui.project_controller import ProjectController

    QSettings("Plottter", "Plottter").remove("recent_projects")
    win = MainWindow(ProjectController(_project()))
    win._prompt_save_if_modified = lambda: True
    qtbot.addWidget(win)
    yield win
    QSettings("Plottter", "Plottter").remove("recent_projects")


def _recent_actions(win):
    return [a for a in win._recent_menu.actions() if a.data() is None and not a.isSeparator()]


def test_saving_writes_a_thumbnail_and_the_menu_shows_it(window, tmp_path):
    path = str(tmp_path / "saved.plottter")
    window._save_to(path)
    assert thumbnails.thumbnail_path(path).exists()
    entry = next(a for a in window._recent_menu.actions() if a.text() == "saved.plottter")
    assert not entry.icon().isNull()
    assert "<img" in entry.toolTip() and "saved.plottter" in entry.toolTip()
    # Icons are drawn big enough to see the drawing.
    from PyQt6.QtWidgets import QStyle

    size = window._recent_menu.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize)
    assert size >= 48


def test_opening_a_project_without_a_thumbnail_makes_one(window, tmp_path, qtbot):
    from plottter.io.project_file import save_project

    path = str(tmp_path / "old.plottter")
    save_project(_project(), path)  # saved elsewhere: no thumbnail
    assert not thumbnails.thumbnail_path(path).exists()
    window._open_recent_project(path)
    qtbot.waitUntil(lambda: thumbnails.thumbnail_path(path).exists(), timeout=3000)
    entry = next(a for a in window._recent_menu.actions() if a.text() == "old.plottter")
    assert not entry.icon().isNull()  # the menu was rebuilt with the new picture


def test_recent_list_prunes_and_clear_removes_thumbnails(window, tmp_path):
    paths = [str(tmp_path / f"p{i}.plottter") for i in range(11)]
    for path in paths:
        window._save_to(path)
    # Only the 10 most recent keep a thumbnail.
    assert not thumbnails.thumbnail_path(paths[0]).exists()
    assert all(thumbnails.thumbnail_path(p).exists() for p in paths[1:])
    window._clear_recent_projects()
    assert list(thumbnails.thumbnail_dir().glob("*.png")) == []


def test_entry_without_thumbnail_has_no_icon(window, tmp_path):
    from PyQt6.QtCore import QSettings

    QSettings("Plottter", "Plottter").setValue("recent_projects", [str(tmp_path / "gone.plottter")])
    window._rebuild_recent_menu()
    entry = next(a for a in window._recent_menu.actions() if a.text() == "gone.plottter")
    assert entry.icon().isNull()
    assert "gone.plottter" in entry.toolTip()


def test_save_still_succeeds_when_the_thumbnail_fails(window, tmp_path, monkeypatch):
    monkeypatch.setattr(thumbnails, "render_thumbnail", lambda *a, **k: 1 / 0)
    path = str(tmp_path / "ok.plottter")
    window._save_to(path)
    assert os.path.exists(path)
    assert not window._controller.modified
    assert not thumbnails.thumbnail_path(path).exists()
