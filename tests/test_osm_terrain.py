"""Terrain tiles + elevation contours for the Map generator (specs/map-elevation-contours.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from plottter.osm import terrain
from plottter.osm.geometry import FitTransform, mercator
from plottter.models import Canvas


# ----------------------------------------------------------------------
# Encoding + tile maths
# ----------------------------------------------------------------------


def test_terrarium_round_trip():
    h = np.array([[2523.266, -11.5], [0.0, 8848.0]], dtype=np.float64)
    out = terrain.decode_terrarium(terrain.encode_terrarium(h))
    assert out.shape == (2, 2)
    assert np.allclose(out, h, atol=1 / 256 + 1e-6)
    # Worked example from the format docs: 2523.266 -> rgb(137, 219, 68).
    from PIL import Image
    import io

    px = Image.open(io.BytesIO(terrain.encode_terrarium(np.array([[2523.266]])))).convert("RGB").getpixel((0, 0))
    assert px == (137, 219, 68)


def test_tile_xy_known_values():
    # Zoom 0: the whole world is one tile; (0, 0) is its centre.
    assert terrain.tile_xy(0.0, 0.0, 0) == pytest.approx((0.5, 0.5))
    # Zoom 1: London (51.5N, -0.1E) is in the north-west tile (x 0, y 0).
    x, y = terrain.tile_xy(51.5, -0.1, 1)
    assert 0 < x < 1 and 0 < y < 1
    # Tile range for a bbox around Kyoto at zoom 12 is a small block.
    x0, y0, x1, y1 = terrain.tile_range((34.98, 135.72, 35.02, 135.80), 12)
    assert x1 - x0 <= 2 and y1 - y0 <= 2


def test_choose_zoom_respects_budget():
    bbox = (34.95, 135.70, 35.05, 135.82)
    z9 = terrain.choose_zoom(bbox, max_tiles=9)
    z64 = terrain.choose_zoom(bbox, max_tiles=64)
    assert z64 >= z9
    x0, y0, x1, y1 = terrain.tile_range(bbox, z64)
    assert (x1 - x0 + 1) * (y1 - y0 + 1) <= 64
    x0, y0, x1, y1 = terrain.tile_range(bbox, z64 + 1)
    assert (x1 - x0 + 1) * (y1 - y0 + 1) > 64


def test_tile_mercator_bounds_cover_world_at_zoom_zero():
    mx0, my0, mx1, my1 = terrain.tile_mercator_bounds(0, 0, 0, 0, 0)
    assert (mx0, mx1) == pytest.approx((-math.pi, math.pi))
    assert (my0, my1) == pytest.approx((-math.pi, math.pi))


# ----------------------------------------------------------------------
# Fetch + cache (download stubbed)
# ----------------------------------------------------------------------


def _fake_download_factory(calls: list):
    def fake(url: str, user_agent: str) -> bytes:
        calls.append(url)
        z, x, y = url.rsplit("/", 3)[1:]
        y = y.split(".")[0]
        # Height encodes the tile position so the mosaic order can be checked.
        # Keep within terrarium's range (±32 km): tile indices mod 100.
        h = np.full((terrain.TILE_PX, terrain.TILE_PX), 100.0 * (int(x) % 100) + (int(y) % 100), dtype=np.float64)
        return terrain.encode_terrarium(h)

    return fake


def test_fetch_elevation_mosaics_and_caches(tmp_path):
    calls: list = []
    fake = _fake_download_factory(calls)
    bbox = (34.95, 135.70, 35.05, 135.82)
    grid = terrain.fetch_elevation(bbox, user_agent="t", max_tiles=9, download=fake, cache_dir=tmp_path)
    assert grid is not None
    x0, y0, x1, y1 = terrain.tile_range(bbox, grid.zoom)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    assert grid.heights.shape == (ny * 256, nx * 256)
    assert len(calls) == nx * ny
    # Top-left block is tile (x0, y0); bottom-right is (x1, y1).
    assert grid.heights[0, 0] == pytest.approx(100 * (x0 % 100) + (y0 % 100))
    assert grid.heights[-1, -1] == pytest.approx(100 * (x1 % 100) + (y1 % 100))
    # Mercator bounds bracket the bbox.
    mx_w, my_s = mercator(bbox[0], bbox[1])
    mx_e, my_n = mercator(bbox[2], bbox[3])
    assert grid.mx_min <= mx_w < mx_e <= grid.mx_max
    assert grid.my_min <= my_s < my_n <= grid.my_max
    # Second fetch is served from the cache: no downloads.
    calls.clear()
    grid2 = terrain.fetch_elevation(bbox, user_agent="t", max_tiles=9, download=fake, cache_dir=tmp_path)
    assert calls == [] and np.array_equal(grid.heights, grid2.heights)


def test_fetch_elevation_cancel_returns_none(tmp_path):
    fake = _fake_download_factory([])
    grid = terrain.fetch_elevation((34.95, 135.70, 35.05, 135.82), user_agent="t", max_tiles=9,
                                   download=fake, cache_dir=tmp_path, cancelled_callback=lambda: True)
    assert grid is None


# ----------------------------------------------------------------------
# Contours
# ----------------------------------------------------------------------


def _cone_grid(size: int = 128, peak: float = 100.0) -> terrain.ElevationGrid:
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(yy - size / 2, xx - size / 2) / (size / 2)
    heights = (peak * np.clip(1.0 - r, 0.0, 1.0)).astype(np.float32)
    return terrain.ElevationGrid(heights, -0.1, -0.1, 0.1, 0.1, zoom=10)


def test_contour_levels_thinning():
    assert terrain.contour_levels(0.0, 100.0, 10.0) == [10.0 * k for k in range(1, 10)]
    many = terrain.contour_levels(0.0, 100000.0, 1.0)
    assert len(many) <= terrain.MAX_LEVELS


def test_contours_of_a_cone_are_nested_rings_in_mm():
    grid = _cone_grid()
    canvas = Canvas.from_preset("A4", margin=10.0)
    left, top, right, bottom = canvas.drawing_area()
    # Map the grid's Mercator square onto the drawing area's centre square.
    scale = (right - left) / 0.2
    cx, cy = (left + right) / 2, (top + bottom) / 2
    transform = FitTransform(scale=scale, x_origin=cx, y_origin=cy)
    levels = terrain.contour_lines(grid, 20.0, transform, (left, top, right, bottom), smooth_iterations=1)
    assert [lv for lv, _ in levels] == [20.0, 40.0, 60.0, 80.0]
    radii = []
    for _, polylines in levels:
        assert len(polylines) >= 1
        pts = [p for pl in polylines for p in pl]
        assert all(left - 1e-6 <= x <= right + 1e-6 and top - 1e-6 <= y <= bottom + 1e-6 for x, y in pts)
        radii.append(np.mean([math.hypot(x - cx, y - cy) for x, y in pts]))
    assert radii == sorted(radii, reverse=True)  # higher level = smaller ring


# ----------------------------------------------------------------------
# Map generator integration (download stubbed)
# ----------------------------------------------------------------------


def _map_data():
    from plottter.osm.types import MapData, MapFeature

    road = MapFeature(tags={"highway": "primary"}, coords=[(34.99, 135.74), (35.01, 135.78)], is_area=False)
    return MapData(location="Kyoto", center=(35.0, 135.76), bbox=(34.98, 135.72, 35.02, 135.80),
                   features={"roads_major": [road]})


def _hill_download(url: str, user_agent: str) -> bytes:
    """Every tile is the same smooth hill so contours exist everywhere."""
    yy, xx = np.mgrid[0:256, 0:256]
    h = 50.0 + 60.0 * np.sin(xx / 40.0) * np.cos(yy / 40.0)
    return terrain.encode_terrarium(h)


def test_map_generator_emits_contour_layers(monkeypatch, tmp_path):
    from plottter.generators.map_generator import MapGenerator

    monkeypatch.setattr(terrain, "download_tile", _hill_download)
    monkeypatch.setattr(terrain, "terrain_cache_dir", lambda: tmp_path)
    gen = MapGenerator()
    canvas = Canvas.from_preset("A4", margin=10.0)
    base = {p.name: p.default for p in gen.get_parameters()}
    base.update(_map_data=_map_data(), include_water=False, include_parks=False, include_rail=False,
                include_waterways=False, include_coastline=False, include_attribution=True)

    off = gen.generate_layers(dict(base, include_contours=False), canvas)
    assert [s.name for s in off] == ["Roads (major)", "Attribution"]

    on = gen.generate_layers(dict(base, include_contours=True, contour_interval_m=10.0, terrain_detail="Low"), canvas)
    names = [s.name for s in on]
    assert names[:2] == ["Contours", "Contours (index)"]  # under the roads
    assert names[2] == "Roads (major)" and names[-1] == "Attribution"
    left, top, right, bottom = canvas.drawing_area()
    for spec in on[:2]:
        assert spec.paths and all(left - 1e-6 <= x <= right + 1e-6 and top - 1e-6 <= y <= bottom + 1e-6
                                  for p in spec.paths for x, y in p)
    # Terrain credit makes the attribution layer longer (two lines of text).
    attr_on = sum(len(p) for p in on[-1].paths)
    attr_off = sum(len(p) for p in off[-1].paths)
    assert attr_on > attr_off

    no_index = gen.generate_layers(dict(base, include_contours=True, contour_index_every=0, terrain_detail="Low"), canvas)
    assert "Contours (index)" not in [s.name for s in no_index]
