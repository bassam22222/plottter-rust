"""Elevation data for the Map generator — AWS / Mapzen Terrain Tiles.

Fetches "terrarium" PNG tiles (no API key; height in metres encoded as
``(R·256 + G + B/256) − 32768``), caches them on disk, mosaics them into an
:class:`ElevationGrid`, and traces contour lines in canvas mm through the
map's :class:`~plottter.osm.geometry.FitTransform` so they register with the
OSM layers.  See ``specs/map-elevation-contours.md``.
"""

from __future__ import annotations

import io
import math
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from plottter.models import Polyline

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TILE_PX = 256
MAX_ZOOM = 15
#: Tile budget per detail setting (tiles are 256 px; 25 tiles ≈ 1280 px square).
DETAIL_BUDGET = {"Low": 9, "Medium": 25, "High": 64}
#: Credit line required by the tile providers (joerd docs/attribution.md).
ATTRIBUTION = "Terrain: Mapzen Terrain Tiles (SRTM, USGS 3DEP, EU-DEM, ETOPO1 and others)"
#: Never trace more contour levels than this; the interval is thinned instead.
MAX_LEVELS = 300


# ----------------------------------------------------------------------
# Tile maths (radian-unit Mercator from osm.geometry.mercator)
# ----------------------------------------------------------------------


def tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Fractional tile coordinates of (lat, lon) at *zoom* (x east, y south)."""
    from plottter.osm.geometry import mercator

    x, y = mercator(lat, lon)
    n = 2 ** zoom
    return (x + math.pi) / (2 * math.pi) * n, (math.pi - y) / (2 * math.pi) * n


def tile_mercator_bounds(zoom: int, x0: int, y0: int, x1: int, y1: int) -> tuple[float, float, float, float]:
    """Mercator (x_min, y_min, x_max, y_max) of the tile block [x0, x1] × [y0, y1] (inclusive)."""
    n = 2 ** zoom
    mx_min = x0 / n * 2 * math.pi - math.pi
    mx_max = (x1 + 1) / n * 2 * math.pi - math.pi
    my_max = math.pi - y0 / n * 2 * math.pi
    my_min = math.pi - (y1 + 1) / n * 2 * math.pi
    return mx_min, my_min, mx_max, my_max


def tile_range(bbox: tuple[float, float, float, float], zoom: int) -> tuple[int, int, int, int]:
    """Inclusive tile index range (x0, y0, x1, y1) covering bbox = (south, west, north, east)."""
    south, west, north, east = bbox
    xw, ys = tile_xy(south, west, zoom)
    xe, yn = tile_xy(north, east, zoom)
    n = 2 ** zoom
    x0, x1 = int(math.floor(min(xw, xe))), int(math.floor(max(xw, xe)))
    y0, y1 = int(math.floor(min(ys, yn))), int(math.floor(max(ys, yn)))
    return max(0, x0), max(0, y0), min(n - 1, x1), min(n - 1, y1)


def choose_zoom(bbox: tuple[float, float, float, float], max_tiles: int, z_max: int = MAX_ZOOM) -> int:
    """Largest zoom ≤ z_max whose tile count for *bbox* stays within *max_tiles*."""
    best = 0
    for z in range(0, z_max + 1):
        x0, y0, x1, y1 = tile_range(bbox, z)
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= max_tiles:
            best = z
        else:
            break
    return best


# ----------------------------------------------------------------------
# Terrarium encoding
# ----------------------------------------------------------------------


def decode_terrarium(png_bytes: bytes) -> np.ndarray:
    """Decode a terrarium PNG to a float32 (H, W) height array in metres."""
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.float32)
    return rgb[:, :, 0] * 256.0 + rgb[:, :, 1] + rgb[:, :, 2] / 256.0 - 32768.0


def encode_terrarium(heights: np.ndarray) -> bytes:
    """Encode a height array (metres) as a terrarium PNG (used by tests and tools)."""
    from PIL import Image

    v = np.asarray(heights, dtype=np.float64) + 32768.0
    r = np.floor(v / 256.0)
    g = np.floor(v % 256.0)
    b = np.floor((v - np.floor(v)) * 256.0)
    rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------
# Download + cache
# ----------------------------------------------------------------------


def terrain_cache_dir() -> pathlib.Path:
    """``~/.plottter/maps/terrain/`` (created on demand)."""
    d = pathlib.Path.home() / ".plottter" / "maps" / "terrain"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_tile(url: str, user_agent: str, timeout: float = 30.0, retries: int = 2) -> bytes:
    """GET *url* and return the body; retries on transient errors."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — fixed https host
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Could not download elevation tile {url}: {last}")


def fetch_tile(
    zoom: int,
    x: int,
    y: int,
    *,
    user_agent: str,
    download: Callable[[str, str], bytes] = download_tile,
    cache_dir: pathlib.Path | None = None,
) -> np.ndarray:
    """Return the decoded (256, 256) height tile, using the disk cache."""
    cache = cache_dir if cache_dir is not None else terrain_cache_dir()
    path = cache / str(zoom) / f"{x}_{y}.png"
    if path.exists():
        try:
            return decode_terrarium(path.read_bytes())
        except Exception:  # noqa: BLE001 — corrupt cache entry: re-download
            pass
    data = download(TILE_URL.format(z=zoom, x=x, y=y), user_agent)
    heights = decode_terrarium(data)  # validate before caching
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".png.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError:
        pass  # best-effort cache
    return heights


@dataclass
class ElevationGrid:
    """A mosaic of height samples (metres) with its Mercator extent."""

    heights: np.ndarray  # (H, W) float32, row 0 = north
    mx_min: float
    my_min: float
    mx_max: float
    my_max: float
    zoom: int

    def to_mercator(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mercator (x, y) of fractional array positions (row, col) at cell centres."""
        h, w = self.heights.shape
        x = self.mx_min + (cols + 0.5) / w * (self.mx_max - self.mx_min)
        y = self.my_max - (rows + 0.5) / h * (self.my_max - self.my_min)
        return x, y


def fetch_elevation(
    bbox: tuple[float, float, float, float],
    *,
    user_agent: str,
    max_tiles: int = DETAIL_BUDGET["Medium"],
    zoom: int | None = None,
    download: Callable[[str, str], bytes] = download_tile,
    cache_dir: pathlib.Path | None = None,
    progress_callback: Any = None,
    cancelled_callback: Any = None,
) -> ElevationGrid | None:
    """Download (or load from cache) the tiles covering *bbox* and mosaic them.

    Returns ``None`` if cancelled.  *bbox* is (south, west, north, east).
    """
    z = int(zoom) if zoom is not None else choose_zoom(bbox, max_tiles)
    x0, y0, x1, y1 = tile_range(bbox, z)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    mosaic = np.zeros((ny * TILE_PX, nx * TILE_PX), dtype=np.float32)
    total = nx * ny
    done = 0
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            if cancelled_callback and cancelled_callback():
                return None
            tile = fetch_tile(z, tx, ty, user_agent=user_agent, download=download, cache_dir=cache_dir)
            r, c = (ty - y0) * TILE_PX, (tx - x0) * TILE_PX
            mosaic[r:r + TILE_PX, c:c + TILE_PX] = tile[:TILE_PX, :TILE_PX]
            done += 1
            if progress_callback:
                progress_callback(int(100 * done / total))
    mx_min, my_min, mx_max, my_max = tile_mercator_bounds(z, x0, y0, x1, y1)
    return ElevationGrid(mosaic, mx_min, my_min, mx_max, my_max, z)


# ----------------------------------------------------------------------
# Contours
# ----------------------------------------------------------------------


def contour_levels(lo: float, hi: float, interval_m: float) -> list[float]:
    """Multiples of *interval_m* within (lo, hi), thinned to at most MAX_LEVELS."""
    interval = max(1e-6, float(interval_m))
    first = math.ceil(lo / interval) * interval
    levels = [first + k * interval for k in range(int((hi - first) / interval) + 1)]
    levels = [lv for lv in levels if lo < lv < hi]
    if len(levels) > MAX_LEVELS:
        step = int(math.ceil(len(levels) / MAX_LEVELS))
        levels = levels[::step]
    return levels


def contour_lines(
    grid: ElevationGrid,
    interval_m: float,
    transform: Any,
    clip_rect_mm: tuple[float, float, float, float],
    *,
    min_len_mm: float = 3.0,
    simplify_mm: float = 0.1,
    smooth_iterations: int = 2,
    dem_sigma_px: float = 1.0,
    progress_callback: Any = None,
    cancelled_callback: Any = None,
) -> list[tuple[float, list[Polyline]]]:
    """Trace contour polylines (canvas mm) at every *interval_m* level.

    Returns ``[(level_m, polylines), ...]`` in ascending level order.  Each
    contour is mapped grid → Mercator → mm with *transform* (a
    ``FitTransform``), smoothed, clipped to *clip_rect_mm* and simplified.
    The height grid is first blurred by *dem_sigma_px* (Gaussian) — DEMs are
    noisy at the metre level, and a contour level grazing a near-flat area
    otherwise breaks into speckles of tiny closed loops.
    """
    from skimage import measure

    from plottter.generators.contour._smoothing import _chaikin_smooth
    from plottter.osm.geometry import clip_lines
    from plottter.processing.simplify import simplify_paths

    h = grid.heights
    if dem_sigma_px > 0.0:
        from scipy.ndimage import gaussian_filter

        h = gaussian_filter(h, dem_sigma_px)
    lo, hi = float(np.nanmin(h)), float(np.nanmax(h))
    levels = contour_levels(lo, hi, interval_m)
    out: list[tuple[float, list[Polyline]]] = []
    for i, level in enumerate(levels):
        if cancelled_callback and cancelled_callback():
            break
        polylines: list[Polyline] = []
        for contour in measure.find_contours(h, level):
            if len(contour) < 3:
                continue
            mx, my = grid.to_mercator(contour[:, 0], contour[:, 1])
            xs = transform.x_origin + mx * transform.scale
            ys = transform.y_origin - my * transform.scale
            pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
            closed = bool(np.allclose(contour[0], contour[-1]))
            if smooth_iterations > 0:
                pts = _chaikin_smooth(pts, smooth_iterations, closed=closed)
            polylines.append(pts)
        clipped = clip_lines(polylines, clip_rect_mm, min_len_mm)
        if simplify_mm > 0.0 and clipped:
            clipped = simplify_paths(clipped, simplify_mm)
        if clipped:
            out.append((level, clipped))
        if progress_callback and levels:
            progress_callback(int(100 * (i + 1) / len(levels)))
    return out
