//! Outlines of joined letters: merging them, and finding the pen strokes they were drawn with.

use std::collections::{HashMap, HashSet};

use crate::contour;
use crate::model::{Point, Polyline};
use crate::raster::Raster;
use crate::signal::blur;

fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The outline around closed shapes that overlap or touch, measured in ems.
pub fn union(contours: &[Polyline]) -> Vec<Polyline> {
    // Closer than this counts as touching. Font coordinates are far coarser.
    const NEAR: f64 = 2e-6;
    // Corners that two letters share may differ in the last digits, so put them on a fine grid.
    let grid = |p: Point| p.map(|v| (v * 1048576.0).round() / 1048576.0);
    let sides: Vec<[Point; 2]> = contours.iter().flat_map(|c| c.windows(2).map(|w| [grid(w[0]), grid(w[1])])).filter(|s| distance(s[0], s[1]) > NEAR).collect();
    // Cut every side where another one meets it.
    let mut cuts: Vec<Vec<(f64, Point)>> = sides.iter().map(|s| vec![(0.0, s[0]), (1.0, s[1])]).collect();
    let along = |[a, b]: [Point; 2], p: Point| {
        let d = [b[0] - a[0], b[1] - a[1]];
        let t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]);
        (t, distance(p, [a[0] + t * d[0], a[1] + t * d[1]]))
    };
    for i in 0..sides.len() {
        for j in i + 1..sides.len() {
            let (s, o) = (sides[i], sides[j]);
            let apart = |k: usize| s[0][k].max(s[1][k]) + NEAR < o[0][k].min(o[1][k]) || o[0][k].max(o[1][k]) + NEAR < s[0][k].min(s[1][k]);
            if apart(0) || apart(1) {
                continue;
            }
            let mut touch = false;
            for (side, other, k) in [(s, o, i), (o, s, j)] {
                for p in other {
                    let (t, off) = along(side, p);
                    if off < NEAR && (0.0..=1.0).contains(&t) {
                        touch = true;
                        if distance(p, side[0]) > NEAR && distance(p, side[1]) > NEAR {
                            cuts[k].push((t, p));
                        }
                    }
                }
            }
            let (d, e) = ([s[1][0] - s[0][0], s[1][1] - s[0][1]], [o[1][0] - o[0][0], o[1][1] - o[0][1]]);
            let cross = d[0] * e[1] - d[1] * e[0];
            if touch || cross == 0.0 {
                continue;
            }
            let f = [o[0][0] - s[0][0], o[0][1] - s[0][1]];
            let (t, u) = ((f[0] * e[1] - f[1] * e[0]) / cross, (f[0] * d[1] - f[1] * d[0]) / cross);
            if (0.0..1.0).contains(&t) && (0.0..1.0).contains(&u) {
                let p = [s[0][0] + t * d[0], s[0][1] + t * d[1]];
                cuts[i].push((t, p));
                cuts[j].push((u, p));
            }
        }
    }
    let filled = |p: Point| {
        let turns = sides.iter().filter(|s| (s[0][1] > p[1]) != (s[1][1] > p[1]));
        let right = turns.filter(|[a, b]| p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]);
        right.map(|[a, b]| if b[1] > a[1] { 1 } else { -1 }).sum::<i32>() != 0
    };
    // Keep the parts with ink on one side only, turned so that the ink is always on the same side.
    let bits = |p: Point| p.map(|v| (v + 0.0).to_bits());
    let mut seen = HashSet::new();
    let mut parts: Vec<[Point; 2]> = Vec::new();
    for cut in &mut cuts {
        cut.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in cut.windows(2) {
            let (a, b) = (w[0].1, w[1].1);
            let length = distance(a, b);
            if length == 0.0 {
                continue;
            }
            let side = [(b[1] - a[1]) / length * NEAR * 2.0, (a[0] - b[0]) / length * NEAR * 2.0];
            let middle = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let (one, other) = (filled([middle[0] + side[0], middle[1] + side[1]]), filled([middle[0] - side[0], middle[1] - side[1]]));
            let part = if one { [a, b] } else { [b, a] };
            if one != other && seen.insert(part.map(bits)) {
                parts.push(part);
            }
        }
    }
    let mut from: HashMap<[u64; 2], Vec<usize>> = HashMap::new();
    parts.iter().enumerate().for_each(|(i, p)| from.entry(bits(p[0])).or_default().push(i));
    let mut used = vec![false; parts.len()];
    let mut out = Vec::new();
    for start in 0..parts.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut line = parts[start].to_vec();
        while line[line.len() - 1] != line[0] {
            let end = line[line.len() - 1];
            let exact = from.get(&bits(end)).and_then(|n| n.iter().copied().find(|i| !used[*i]));
            // A sliver too thin to judge leaves a small hole in the outline: step over it.
            let near = || {
                let free = (0..parts.len()).filter(|i| !used[*i]).map(|i| (distance(parts[i][0], end), i));
                free.min_by(|a, b| a.0.total_cmp(&b.0)).filter(|n| n.0 < 1e-3 && n.0 < distance(line[0], end)).map(|n| n.1)
            };
            let Some(i) = exact.or_else(near) else { break };
            used[i] = true;
            line.push(parts[i][1]);
        }
        if line[line.len() - 1] != line[0] {
            line.push(line[0]);
        }
        if line.len() > 3 {
            out.push(line);
        }
    }
    out
}

/// Pixels per em when looking for the middle of strokes.
const SCALE: f64 = 200.0;

/// A stretch of a thinned shape between two nodes.
struct Edge {
    line: Polyline,
    nodes: [usize; 2],
}

/// The lines in the middle of a word's strokes, and its dots with their diameters. Everything in ems.
pub fn centre_lines(contours: &[Polyline]) -> (Vec<Polyline>, Vec<(Point, f64)>) {
    let points = || contours.iter().flatten();
    let least = [0, 1].map(|k| points().map(|p| p[k]).fold(f64::MAX, f64::min) - 4.0 / SCALE);
    let most = [0, 1].map(|k| points().map(|p| p[k]).fold(f64::MIN, f64::max) + 4.0 / SCALE);
    if least[0] >= most[0] {
        return Default::default();
    }
    let [w, h] = [0, 1].map(|k| ((most[k] - least[k]) * SCALE).ceil() as usize);
    let em = |p: Point| [0, 1].map(|k| least[k] + (p[k] + 0.5) / SCALE);
    let mut mask = vec![false; w * h];
    for y in 0..h {
        let v = em([0.0, y as f64])[1];
        let sides = contours.iter().flat_map(|c| c.windows(2)).filter(|s| (s[0][1] > v) != (s[1][1] > v));
        let mut hits: Vec<f64> = sides.map(|s| s[0][0] + (v - s[0][1]) / (s[1][1] - s[0][1]) * (s[1][0] - s[0][0])).collect();
        hits.sort_unstable_by(f64::total_cmp);
        for pair in hits.chunks_exact(2) {
            let [a, b] = [pair[0], pair[1]].map(|x| ((x - least[0]) * SCALE - 0.5).ceil() as usize);
            mask[y * w + a..y * w + b].fill(true);
        }
    }
    let outside: Vec<bool> = mask.iter().map(|m| !m).collect();
    let depth = Raster::distance_to(&outside, w, h);
    let blobs = blobs(&mask, w);
    contour::thin(&mut mask, w, h);

    let mut dots = Vec::new();
    for blob in blobs {
        let radius = blob.iter().map(|i| depth.data[*i]).fold(0.0, f32::max) as usize;
        if blob.iter().filter(|i| mask[**i]).count() <= 2 * radius {
            blob.iter().for_each(|i| mask[*i] = false);
            let n = blob.len() as f64;
            let middle = [blob.iter().map(|i| (i % w) as f64).sum::<f64>() / n, blob.iter().map(|i| (i / w) as f64).sum::<f64>() / n];
            dots.push((em(middle), (n * 4.0 / std::f64::consts::PI).sqrt() / SCALE));
        }
    }
    let lines = strokes(&mask, w, h, &depth);
    (lines.into_iter().map(|l| l.into_iter().map(em).collect()).collect(), dots)
}

/// Connected groups of pixels.
fn blobs(mask: &[bool], w: usize) -> Vec<Vec<usize>> {
    let mut left = mask.to_vec();
    let mut out = Vec::new();
    for start in 0..left.len() {
        if !std::mem::take(&mut left[start]) {
            continue;
        }
        let mut blob = vec![start];
        let mut k = 0;
        while let Some(&i) = blob.get(k) {
            k += 1;
            // The picture has an empty border.
            for j in [i - w - 1, i - w, i - w + 1, i - 1, i + 1, i + w - 1, i + w, i + w + 1] {
                if std::mem::take(&mut left[j]) {
                    blob.push(j);
                }
            }
        }
        out.push(blob);
    }
    out
}

fn strokes(mask: &[bool], w: usize, h: usize, depth: &Raster) -> Vec<Polyline> {
    let mut nodes: Vec<Point> = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();
    for line in contour::walk_lines(mask, w, h) {
        let line: Polyline = line.iter().map(|p| [p.0 as f64, p.1 as f64]).collect();
        let ends = [line[0], line[line.len() - 1]].map(|p| {
            // Pixels of one junction lie next to each other.
            nodes.iter().position(|n| distance(*n, p) < 3.5).unwrap_or_else(|| {
                nodes.push(p);
                nodes.len() - 1
            })
        });
        if ends[0] != ends[1] || line.len() > 10 {
            edges.push(Edge { line, nodes: ends });
        }
    }
    let radius = |n: usize| depth.at(nodes[n][0] as usize, nodes[n][1] as usize);
    let degrees = |edges: &[Edge]| {
        let mut d = vec![0; nodes.len()];
        edges.iter().flat_map(|e| e.nodes).for_each(|n| d[n] += 1);
        d
    };
    // Thinning leaves whiskers at corners, no longer than the stroke is thick.
    loop {
        let d = degrees(&edges);
        let whisker = |e: &Edge| match e.nodes.map(|n| d[n] == 1) {
            [true, false] => (e.line.len() as f64) < 1.3 * radius(e.nodes[1]),
            [false, true] => (e.line.len() as f64) < 1.3 * radius(e.nodes[0]),
            _ => false,
        };
        let shortest = (0..edges.len()).filter(|i| whisker(&edges[*i])).min_by_key(|i| edges[*i].line.len());
        let Some(i) = shortest else { break };
        edges.swap_remove(i);
    }
    // Go straight on at junctions. End 2i is the start of edge i, 2i + 1 its end.
    let d = degrees(&edges);
    let mut ends: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    edges.iter().enumerate().for_each(|(i, e)| (0..2).for_each(|k| ends[e.nodes[k]].push(2 * i + k)));
    let leaving = |end: usize| {
        let line = &edges[end / 2].line;
        let far = ((2.0 * radius(edges[end / 2].nodes[end % 2])) as usize).clamp(6, 24).min(line.len() - 1);
        let (a, b) = if end % 2 == 0 { (line[0], line[far]) } else { (line[line.len() - 1], line[line.len() - 1 - far]) };
        let l = distance(a, b).max(1e-9);
        [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
    };
    let mut next: Vec<Option<usize>> = vec![None; 2 * edges.len()];
    for at in &ends {
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (k, a) in at.iter().enumerate() {
            for b in &at[k + 1..] {
                let (p, q) = (leaving(*a), leaving(*b));
                pairs.push((p[0] * q[0] + p[1] * q[1], *a, *b));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (turn, a, b) in pairs {
            if (turn < -0.5 || at.len() == 2) && next[a].is_none() && next[b].is_none() {
                (next[a], next[b]) = (Some(b), Some(a));
            }
        }
    }
    let mut used = vec![false; edges.len()];
    let mut out = Vec::new();
    let open = (0..next.len()).filter(|e| next[*e].is_none());
    for first in open.chain((0..next.len()).filter(|e| next[*e].is_some())) {
        if used[first / 2] {
            continue;
        }
        let mut line: Polyline = Vec::new();
        let (mut end, mut closed) = (first, false);
        let last = loop {
            used[end / 2] = true;
            let part = &edges[end / 2].line;
            if end % 2 == 0 { line.extend(part) } else { line.extend(part.iter().rev()) }
            match next[end ^ 1] {
                Some(n) if used[n / 2] => {
                    closed = n == first;
                    break end ^ 1;
                }
                Some(n) => end = n,
                None => break end ^ 1,
            }
        };
        let thick = line.iter().map(|p| depth.at(p[0] as usize, p[1] as usize)).sum::<f64>() / line.len() as f64;
        // Crumbs between the pixels of a junction.
        if (line.len() as f64) < thick {
            continue;
        }
        // Thinning also eats the ends of strokes.
        let free = [last, first].map(|e| if !closed && d[edges[e / 2].nodes[e % 2]] == 1 { 0.6 * thick } else { 0.0 });
        out.push(smooth(line, closed, thick * 0.6, free));
    }
    out
}

/// Even out the steps of a pixel line, with its end and its start made longer by `free`.
fn smooth(line: Polyline, closed: bool, sigma: f64, free: [f64; 2]) -> Polyline {
    let n = line.len();
    let pad = ((4.0 * sigma) as usize + 1).min(n - 1);
    let mut out: Vec<Vec<f64>> = Vec::new();
    for k in 0..2 {
        let v = |i: usize| line[i][k];
        let before = (1..=pad).rev().map(|i| if closed { v(n - i) } else { 2.0 * v(0) - v(i) });
        let after = (1..=pad).map(|i| if closed { v(i - 1) } else { 2.0 * v(n - 1) - v(n - 1 - i) });
        let all: Vec<f64> = before.chain((0..n).map(v)).chain(after).collect();
        out.push(blur(&all, sigma)[pad..pad + n].to_vec());
    }
    let mut line: Polyline = out[0].iter().zip(&out[1]).map(|(x, y)| [*x, *y]).collect();
    if closed {
        line.push(line[0]);
    }
    // Thinning bends the last pixels, so run straight on from just before them.
    for by in free {
        let back = 6.min((line.len() - 1) / 3);
        if by > 0.0 && back > 0 {
            let end = line[line.len() - 1];
            line.truncate(line.len() - back);
            let n = line.len();
            let (a, b) = (line[n - 1], line[n - 1 - back]);
            let (l, by) = (distance(a, b).max(1e-9), by + distance(a, end));
            line.push([a[0] + (a[0] - b[0]) / l * by, a[1] + (a[1] - b[1]) / l * by]);
        }
        line.reverse();
    }
    even(&line, 0.01 * SCALE)
}

/// The same line with points about `step` apart.
fn even(line: &[Point], step: f64) -> Polyline {
    let mut at = vec![0.0];
    line.windows(2).for_each(|w| at.push(at[at.len() - 1] + distance(w[0], w[1])));
    let total = at[at.len() - 1];
    let n = (total / step).ceil().max(1.0) as usize;
    let mut i = 0;
    let point = |k: usize| {
        let want = total * k as f64 / n as f64;
        while i + 2 < at.len() && at[i + 1] < want {
            i += 1;
        }
        let t = if at[i + 1] > at[i] { ((want - at[i]) / (at[i + 1] - at[i])).min(1.0) } else { 0.0 };
        [0, 1].map(|c| line[i][c] + t * (line[i + 1][c] - line[i][c]))
    };
    (0..=n).map(point).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxed(x1: f64, y1: f64, x2: f64, y2: f64) -> Polyline {
        vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]
    }

    fn area(p: &Polyline) -> f64 {
        p.windows(2).map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1]).sum::<f64>().abs() / 2.0
    }

    #[test]
    fn union_merges_what_overlaps_or_touches() {
        // Two that overlap, one that touches the second along a side, one apart.
        let all = [boxed(0.0, 0.0, 0.4, 0.2), boxed(0.3, 0.1, 0.6, 0.3), boxed(0.6, 0.1, 0.7, 0.3), boxed(0.8, 0.0, 0.9, 0.1)];
        let mut areas: Vec<f64> = union(&all).iter().map(area).collect();
        areas.sort_by(f64::total_cmp);
        assert_eq!(areas.len(), 2);
        assert!((areas[0] - 0.01).abs() < 1e-5 && (areas[1] - 0.15).abs() < 1e-5, "{areas:?}");
    }

    #[test]
    fn centre_lines_follow_strokes_and_tell_dots_apart() {
        let cross = union(&[boxed(0.0, 0.45, 1.0, 0.55), boxed(0.45, 0.0, 0.55, 1.0), boxed(1.2, 0.4, 1.3, 0.5)]);
        let (lines, dots) = centre_lines(&cross);
        assert_eq!((lines.len(), dots.len()), (2, 1));
        assert!(distance(dots[0].0, [1.25, 0.45]) < 0.01);
        for l in lines {
            assert!((distance(l[0], l[l.len() - 1]) - 0.95).abs() < 0.06, "{l:?}");
            assert!(l.iter().all(|p| (p[0] - 0.5).abs().min((p[1] - 0.5).abs()) < 0.015), "{l:?}");
        }
    }
}
