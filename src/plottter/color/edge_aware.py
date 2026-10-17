"""Edge-aware assignment for partitioning colour separators.

Nearest-colour assignment (K-Means, Custom Palette) sends every pixel to the
closest pen colour in Lab space.  That is wrong for the *blended* pixels
along every edge: anti-aliasing, JPEG ringing and resampling produce pixels
that mix two neighbouring colours — black ink on a white page gives greys,
black on teal gives dark teals.  A mid-grey can be nearer to a dark teal pen,
or to a pale grey-green one, than to black or white, so that layer receives
a ghost of every black line in the drawing.

Colour alone can't always tell a blend from a real colour: a pale, nearly
neutral pen sits on the black→white line in Lab, exactly where the grey
fringe of a black line does.  Position can.  So:

1. :func:`soft_edge_mask` finds the blended pixels: those whose colour lies
   *between* the pixels a couple of pixels away on opposite sides (a soft
   edge).  Line cores and fill interiors are not between anything.
2. A non-edge pixel inside an *area* of its nearest pen stays there.  That
   is what keeps a pale fill whole.
3. Everything else — soft-edge pixels, the pixel next to them (where JPEG
   leaves a ringing halo), thin features — is re-assigned among the pens
   *present nearby* (several trusted non-edge pixels in a small window —
   a hairline doesn't vouch for its own wrong colour), treating
   each pair of them as a possible mix: the pixel goes to the nearest pen
   point or the nearer end of the nearest segment between two pens
   (:func:`edge_aware_labels`).  The grey fringe of a black line on white
   can only become black or white.  When no nearby pen explains the colour
   within a margin of its own nearest pen (a thin coloured stroke has no
   flat pixels of its own), the mix rule runs over all pens instead, which
   leaves pure colours on their own pen.

4. Finally, small islands are cleaned up (:func:`_remove_specks`): an
   island whose colour the surrounding pen explains about as well as its
   own (noise in a smudge halfway between two colours), or a small piece of
   a pen with no area of that pen nearby (a grey gap squeezed between black
   lines) goes to the pen that fits.  A black pupil on white fits only
   black, so it stays.

K-Means also learns its colours from non-edge pixels only (see
:func:`plottter.color.kmeans_separate`'s ``sample_mask``), so the fringe
can't claim a cluster of its own.  See specs/colorsep-local-edges.md.
"""

from __future__ import annotations

import numpy as np

#: Pixels processed per block — bounds the float32 temporaries at ~1M × 3.
_BLOCK = 1_000_000

#: Soft-edge test: compare with the pixels this far away on opposite sides.
_EDGE_STEP = 2
#: … which must differ by at least this much (ΔE) to make an edge.
_EDGE_MIN_CONTRAST = 10.0
#: … and the pixel must lie within this fraction of their distance off the
#: straight line between them.
_EDGE_MAX_OFFSET = 0.35

#: A pen is "present" around a pixel with at least this many non-edge pixels
#: in the (2·radius + 1)² window.
_PRESENT_RADIUS = 3
_PRESENT_MIN_COUNT = 4

#: Keep a pixel on its own pen if the local explanation is more than this
#: many ΔE worse than its own nearest pen.
_KEEP_MARGIN = 12.0

#: Speck cleanup: islands of one pen up to this many pixels are examined …
_SPECK_MAX_AREA = 64
#: … and handed to the pen around them when it fits their colour within
#: this many ΔE of their own pen (noise in a smudge between two colours) …
_SPECK_MARGIN = 10.0
#: … or, when no area of their own pen lies within this many pixels, to the
#: best-fitting pen that has one, if within this margin (a grey gap squeezed
#: between black lines inside a figure of another colour).
_ISOLATION_RADIUS = 6
_ISOLATION_MARGIN = 25.0
_SPECK_PASSES = 2


def lab_image(image_rgb: np.ndarray) -> np.ndarray:
    """CIELAB (L 0–100, signed a/b) as float32, so distances are ΔE."""
    import cv2

    return cv2.cvtColor(image_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _hex_to_lab(hex_color: str) -> np.ndarray:
    rgb = np.array([[[int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]]], dtype=np.uint8)
    return lab_image(rgb)[0, 0]


def soft_edge_mask(image_rgb: np.ndarray) -> np.ndarray:
    """True where a pixel is a blend on a soft edge between two colours.

    A pixel is soft when, in any of four directions, its colour lies between
    the two pixels :data:`_EDGE_STEP` away on opposite sides: those differ
    by at least :data:`_EDGE_MIN_CONTRAST` ΔE, the pixel projects onto the
    line between them strictly inside (0.1 < t < 0.9), and sits within
    :data:`_EDGE_MAX_OFFSET` of their distance off that line.  A line's core
    (darker than both sides) and a flat fill are not soft.
    """
    lab = lab_image(image_rgb)
    h, w = lab.shape[:2]
    s = _EDGE_STEP
    padded = np.pad(lab, ((s, s), (s, s), (0, 0)), mode="edge")
    out = np.zeros((h, w), dtype=bool)
    min_len2 = _EDGE_MIN_CONTRAST**2
    for dy, dx in ((0, s), (s, 0), (s, s), (s, -s)):
        a = padded[s + dy : s + dy + h, s + dx : s + dx + w]
        b = padded[s - dy : s - dy + h, s - dx : s - dx + w]
        ab = b - a
        ap = lab - a
        len2 = np.einsum("ijk,ijk->ij", ab, ab)
        dot = np.einsum("ijk,ijk->ij", ap, ab)
        edge = len2 > min_len2
        t = np.zeros_like(len2)
        np.divide(dot, len2, out=t, where=edge)
        edge &= (t > 0.1) & (t < 0.9)
        # Squared distance off the a→b line: |ap|² − (ap·ab)²/|ab|².
        off2 = np.einsum("ijk,ijk->ij", ap, ap) - t * dot
        edge &= off2 < (_EDGE_MAX_OFFSET**2) * len2
        out |= edge
    return out


def _mix_assign(
    px: np.ndarray, centres: np.ndarray, allowed: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Labels and squared distances under the two-pen-mix rule, optionally
    restricted per pixel to the ``allowed`` (N, K) pens."""
    k = len(centres)
    best_d = np.full(len(px), np.inf, dtype=np.float32)
    best_l = np.zeros(len(px), dtype=np.int32)
    # Points first so ties with a segment endpoint resolve to the point.
    for i in range(k):
        d = np.sum((px - centres[i]) ** 2, axis=1)
        if allowed is not None:
            d[~allowed[:, i]] = np.inf
        upd = d < best_d
        best_d[upd] = d[upd]
        best_l[upd] = i
    for i in range(k):
        for j in range(i + 1, k):
            a = centres[i]
            ab = centres[j] - a
            len2 = float(ab @ ab)
            if len2 == 0.0:
                continue
            t = np.clip(((px - a) @ ab) / len2, 0.0, 1.0)
            d = np.sum((px - (a + t[:, None] * ab)) ** 2, axis=1)
            if allowed is not None:
                d[~(allowed[:, i] & allowed[:, j])] = np.inf
            upd = d < best_d
            best_d[upd] = d[upd]
            best_l[upd] = np.where(t[upd] < 0.5, i, j)
    return best_l, best_d


def edge_aware_labels(pixels_lab: np.ndarray, centres_lab: np.ndarray) -> np.ndarray:
    """Assign each Lab pixel to a centre, treating pairs of centres as mixes.

    The candidates are the centres plus the straight segment between every
    pair; a pixel goes to its nearest candidate, and from a segment to the
    endpoint it is closer to.  No spatial context — :func:`edge_aware_reassign`
    applies this only to soft-edge pixels, among the pens present nearby.

    Parameters
    ----------
    pixels_lab:
        (N, 3) float32 Lab pixels.
    centres_lab:
        (K, 3) float32 Lab pen colours.

    Returns
    -------
    (N,) int32 label per pixel in ``range(K)``.
    """
    centres = np.asarray(centres_lab, dtype=np.float32)
    n = len(pixels_lab)
    out = np.zeros(n, dtype=np.int32)
    if len(centres) == 0:
        return out
    for start in range(0, n, _BLOCK):
        px = np.asarray(pixels_lab[start : start + _BLOCK], dtype=np.float32)
        out[start : start + len(px)] = _mix_assign(px, centres, None)[0]
    return out


def edge_aware_reassign(
    image_rgb: np.ndarray,
    results: list[tuple[np.ndarray, str]],
    soft_edges: np.ndarray | None = None,
) -> list[tuple[np.ndarray, str]]:
    """Re-partition *image_rgb* over the layer colours in *results*.

    *results* is the ``[(mask, hex), ...]`` list a partitioning separator
    produced; its hex colours are the pen set.  Pixels inside an area of
    their nearest pen stay on it; soft-edge pixels, their 1-px halo and thin
    features go to a pen present nearby by the two-pen-mix rule — see the
    module docstring.  *soft_edges* may pass a precomputed
    :func:`soft_edge_mask`.  Masks are returned in the same order, with the
    same hex and the same dtype (bool, or uint8 0/255 as Custom Palette
    emits).  With fewer than two layers the input is returned unchanged.
    """
    import cv2

    if len(results) < 2:
        return results
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H×W×3), got shape {image_rgb.shape}")
    lab = lab_image(image_rgb)
    centres = np.stack([_hex_to_lab(hex_color) for _, hex_color in results])
    k = len(centres)

    d_pts = np.stack([np.sum((lab - c) ** 2, axis=2) for c in centres], axis=2)
    labels = d_pts.argmin(axis=2).astype(np.int32)
    own_d = np.sqrt(d_pts.min(axis=2))
    del d_pts

    soft = soft_edge_mask(image_rgb) if soft_edges is None else soft_edges
    flat = ~soft
    win = (2 * _PRESENT_RADIUS + 1,) * 2
    ker = np.ones((3, 3), np.uint8)

    def _presence(pixels: np.ndarray, erode: bool) -> np.ndarray:
        maps = []
        for i in range(k):
            m = ((labels == i) & pixels).astype(np.uint8)
            if erode:
                m = cv2.erode(m, ker)
            maps.append(cv2.boxFilter(m.astype(np.float32), -1, win, normalize=False) >= _PRESENT_MIN_COUNT)
        return np.stack(maps, axis=2)

    # A flat pixel is settled on its nearest pen only inside an *area* of
    # that pen — flat pixels of it that survive a 1-px erosion.  The grey
    # core of a faint hairline (nearest to some dark pen) is not an area.
    own_area = np.take_along_axis(_presence(flat, erode=True), labels[..., None], axis=2)[..., 0]
    # Pens a blended pixel may go to: those with *trusted* flat pixels
    # nearby — settled ones, or thin ones (line cores) whose nearest pen the
    # global two-pen-mix rule agrees with.  A grey hairline, which that rule
    # calls a black/white blend, doesn't make its nearest dark pen "present".
    trusted = flat & own_area
    ty, tx = np.nonzero(flat & ~own_area)
    agree = _mix_assign(lab[ty, tx], centres, None)[0] == labels[ty, tx]
    trusted[ty[agree], tx[agree]] = True
    present = _presence(trusted, erode=False)
    # Everything not settled — soft edges, the 1-px halo beside them, thin
    # features — goes by the two-pen-mix rule among the pens present nearby,
    # or among all pens when that local explanation doesn't fit.
    halo = cv2.dilate(soft.astype(np.uint8), ker).astype(bool)
    ys, xs = np.nonzero(halo | ~own_area)
    for start in range(0, len(ys), _BLOCK):
        y, x = ys[start : start + _BLOCK], xs[start : start + _BLOCK]
        px = lab[y, x]
        local, d2 = _mix_assign(px, centres, present[y, x])
        fits = np.sqrt(d2) <= own_d[y, x] + _KEEP_MARGIN  # inf (no pen nearby) never fits
        new = _mix_assign(px, centres, None)[0]
        new[fits] = local[fits]
        labels[y, x] = new

    _remove_specks(lab, centres, labels)

    out: list[tuple[np.ndarray, str]] = []
    for i, (mask, hex_color) in enumerate(results):
        new_mask = labels == i
        if mask.dtype != np.bool_:
            new_mask = np.where(new_mask, np.uint8(255), np.uint8(0))
        out.append((new_mask, hex_color))
    return out


def _remove_specks(lab: np.ndarray, centres: np.ndarray, labels: np.ndarray) -> None:
    """Hand small ambiguous or isolated islands to the pen that fits (in place).

    For every 8-connected island of one pen up to :data:`_SPECK_MAX_AREA`
    pixels, with ``d(pen)`` the island's mean ΔE to a pen colour:

    - the pen most common in the 1-px ring around it takes it if
      ``d(around) ≤ d(own) + _SPECK_MARGIN``;
    - otherwise, if no *area* of its own pen (pixels surviving a 1-px
      erosion) lies within :data:`_ISOLATION_RADIUS`, the best-fitting pen
      that has an area there takes it if within :data:`_ISOLATION_MARGIN`.

    Vectorised per pen: a noisy photo has thousands of islands.
    """
    import cv2

    k = len(centres)
    ker = np.ones((3, 3), np.uint8)
    reach = np.ones((2 * _ISOLATION_RADIUS + 1,) * 2, np.uint8)
    for _ in range(_SPECK_PASSES):
        areas = np.stack(
            [cv2.dilate(cv2.erode((labels == i).astype(np.uint8), ker), reach) for i in range(k)],
            axis=2,
        ).astype(bool)
        changed = 0
        for i in range(k):
            n, cc, stats, _c = cv2.connectedComponentsWithStats(
                (labels == i).astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
            )
            small = np.zeros(n, dtype=bool)
            small[1:] = stats[1:, cv2.CC_STAT_AREA] <= _SPECK_MAX_AREA
            if not small.any():
                continue
            ids = np.where(small[cc], cc, 0)          # small islands only, 0 elsewhere
            ys, xs = np.nonzero(ids)
            comp = ids[ys, xs]
            area = np.bincount(comp, minlength=n).astype(np.float64)
            # Mean ΔE of each island to every pen, (n, k).
            px = lab[ys, xs]
            d = np.stack(
                [np.bincount(comp, np.sqrt(((px - c) ** 2).sum(axis=1)), minlength=n) for c in centres],
                axis=1,
            ) / np.maximum(area, 1.0)[:, None]
            # Pen counts in the 1-px ring: spread island ids by one pixel (ids
            # < 2**24 are exact in float32) onto neighbouring other-pen pixels.
            ring_id = cv2.dilate(ids.astype(np.float32), ker).astype(np.int64)
            ring = (ring_id > 0) & (labels != i)
            ry, rx = np.nonzero(ring)
            counts = np.bincount(
                ring_id[ry, rx] * k + labels[ry, rx], minlength=n * k
            ).reshape(n, k)
            # Which pens have an area within reach of each island, (n, k).
            near = np.stack(
                [np.bincount(comp, areas[ys, xs, q].astype(np.float64), minlength=n) > 0 for q in range(k)],
                axis=1,
            )

            cand = np.nonzero(small & (counts.sum(axis=1) > 0))[0]
            if len(cand) == 0:
                continue
            d_own = d[cand, i]
            around = counts[cand].argmax(axis=1)
            target = np.full(len(cand), -1)
            take = d[cand, around] <= d_own + _SPECK_MARGIN
            target[take] = around[take]
            iso = ~take & ~near[cand, i]
            if iso.any():
                d_near = np.where(near[cand], d[cand], np.inf)
                d_near[:, i] = np.inf
                best = d_near.argmin(axis=1)
                ok = iso & (d_near[np.arange(len(cand)), best] <= d_own + _ISOLATION_MARGIN)
                target[ok] = best[ok]
            moved = target >= 0
            if not moved.any():
                continue
            new_label = np.full(n, -1)
            new_label[cand[moved]] = target[moved]
            move_px = new_label[comp]
            sel = move_px >= 0
            labels[ys[sel], xs[sel]] = move_px[sel]
            changed += int(moved.sum())
        if not changed:
            break
