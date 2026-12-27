//! Joining and smoothing of finished paths, as in the Python `processing` package.

use std::collections::{BTreeSet, HashMap};

use crate::model::{Point, Polyline};

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
fn norm(v: Point) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}
fn dist(a: Point, b: Point) -> f64 {
    norm(sub(a, b))
}

/// Path ends bucketed by position. Entry `2 * path` is the start, `2 * path + 1` the end.
struct Ends {
    cell: f64,
    map: HashMap<(i64, i64), Vec<usize>>,
}

impl Ends {
    fn new(paths: &[Polyline], cell: f64) -> Self {
        let mut ends = Self { cell, map: HashMap::new() };
        for (i, p) in paths.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            ends.map.entry(ends.key(p[0])).or_default().push(2 * i);
            ends.map.entry(ends.key(p[p.len() - 1])).or_default().push(2 * i + 1);
        }
        ends
    }
    fn key(&self, p: Point) -> (i64, i64) {
        ((p[0] / self.cell).floor() as i64, (p[1] / self.cell).floor() as i64)
    }
    /// Entries in the 3x3 cells around `p`: everything within one cell size, and some more.
    fn near(&self, p: Point) -> impl Iterator<Item = usize> {
        let (x, y) = self.key(p);
        (y - 1..=y + 1).flat_map(move |y| (x - 1..=x + 1).filter_map(move |x| self.map.get(&(x, y)))).flatten().copied()
    }
}

/// Join each path with the first later one that has an end within `gap`, over and over.
pub fn close_gaps(mut paths: Vec<Polyline>, gap: f64) -> Vec<Polyline> {
    if gap <= 0.0 || paths.len() < 2 {
        return paths;
    }
    let ends = Ends::new(&paths, gap);
    let mut out = Vec::new();
    for i in 0..paths.len() {
        // A path that has been used up is left empty.
        let mut cur = std::mem::take(&mut paths[i]);
        if cur.is_empty() {
            continue;
        }
        loop {
            let (s, e) = (cur[0], cur[cur.len() - 1]);
            let sq = |a: Point, b: Point| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
            let hit = [s, e]
                .into_iter()
                .flat_map(|p| ends.near(p).map(move |k| (p, k)))
                .filter(|(p, k)| {
                    let q = &paths[k / 2];
                    k / 2 > i && !q.is_empty() && sq(*p, if k % 2 == 0 { q[0] } else { q[q.len() - 1] }) <= gap * gap
                })
                .map(|(_, k)| k / 2)
                .min();
            let Some(j) = hit else { break };
            let mut other = std::mem::take(&mut paths[j]);
            let (os, oe) = (other[0], other[other.len() - 1]);
            // On a tie the later combination wins, as in the original.
            let (mut best, mut how) = (gap * gap, 0);
            for (k, d) in [sq(e, os), sq(e, oe), sq(s, os), sq(s, oe)].into_iter().enumerate() {
                if d <= best {
                    (best, how) = (d, k);
                }
            }
            if how == 1 || how == 2 {
                other.reverse();
            }
            if how < 2 {
                cur.append(&mut other);
            } else {
                other.append(&mut cur);
                cur = other;
            }
        }
        out.push(cur);
    }
    out
}

/// Join fragments end to end, always taking the nearest free end within `gap`.
pub fn merge_fragments(mut paths: Vec<Polyline>, gap: f64) -> Vec<Polyline> {
    if gap <= 0.0 {
        return paths;
    }
    loop {
        let mut changed = false;
        // Like the original, each round searches the ends as they were when it began.
        let ends = Ends::new(&paths, gap);
        let at: Vec<Point> = paths.iter().flat_map(|p| if p.is_empty() { [[0.0; 2]; 2] } else { [p[0], p[p.len() - 1]] }).collect();
        for i in 0..paths.len() {
            if paths[i].len() < 2 {
                continue;
            }
            let nearest = |p: Point| {
                ends.near(p)
                    .filter(|k| k / 2 != i && !paths[k / 2].is_empty())
                    .map(|k| (dist(p, at[k]), k))
                    .filter(|(d, _)| *d <= gap)
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .map(|(_, k)| k)
            };
            let (s, e) = (paths[i][0], paths[i][paths[i].len() - 1]);
            let (k, append) = match (nearest(e), nearest(s)) {
                (Some(k), _) => (k, true),
                (None, Some(k)) => (k, false),
                _ => continue,
            };
            let mut other = std::mem::take(&mut paths[k / 2]);
            if (k % 2 == 1) == append {
                other.reverse();
            }
            let cur = std::mem::take(&mut paths[i]);
            let (mut a, b) = if append { (cur, other) } else { (other, cur) };
            let (u, v) = (a[a.len() - 1], b[0]);
            let shared = (u[0] - v[0]).abs() < 1e-9 && (u[1] - v[1]).abs() < 1e-9;
            a.extend(&b[shared as usize..]);
            paths[i] = a;
            changed = true;
        }
        if !changed {
            paths.retain(|p| !p.is_empty());
            return paths;
        }
    }
}

/// Replace each path by smooth Bezier curves that stay within `tol`, keeping corners over 60 degrees.
pub fn fit_curves(paths: Vec<Polyline>, tol: f64) -> Vec<Polyline> {
    if tol <= 0.0 {
        return paths;
    }
    paths.iter().map(|p| fit_path(p, tol)).filter(|p| p.len() >= 2).collect()
}

fn fit_path(path: &Polyline, tol: f64) -> Polyline {
    if path.len() < 3 {
        return path.clone();
    }
    let (a, b) = (path[0], path[path.len() - 1]);
    // `numpy.allclose` with its default relative tolerance.
    let closed = (0..2).all(|k| (a[k] - b[k]).abs() <= 1e-9 + 1e-5 * b[k].abs());
    let pts = if closed { &path[..path.len() - 1] } else { &path[..] };
    let n = pts.len();
    // Neighbour `d` places away, wrapping round closed paths and stopping at the ends of open ones.
    let step = |i: usize, d: isize| {
        let j = i as isize + d;
        if closed { j.rem_euclid(n as isize) as usize } else { j.clamp(0, n as isize - 1) as usize }
    };
    let mut cuts = BTreeSet::from([0, n - 1]);
    for i in 0..n {
        if !closed && (i == 0 || i == n - 1) {
            continue;
        }
        let (u, v) = (sub(pts[i], pts[step(i, -1)]), sub(pts[step(i, 1)], pts[i]));
        let (lu, lv) = (norm(u), norm(v));
        if lu < 1e-10 || lv < 1e-10 || (u[0] * v[0] + u[1] * v[1]) / (lu * lv) < 60f64.to_radians().cos() {
            cuts.insert(i);
        }
    }
    let tangent = |i: usize, sign: isize| {
        (1..6.min(n).max(2) as isize)
            .map(|d| sub(pts[step(i, sign * d)], pts[i]).map(|c| c * sign as f64))
            .find(|v| norm(*v) >= 1e-10)
            .map_or([1.0, 0.0], |v| v.map(|c| c / norm(v)))
    };
    let mut out = Vec::new();
    let cuts: Vec<usize> = cuts.into_iter().collect();
    for w in cuts.windows(2) {
        let part = fit_part(&pts[w[0]..=w[1]], tangent(w[0], 1), tangent(w[1], -1), tol, 0);
        out.extend(&part[!out.is_empty() as usize..]);
    }
    if out.is_empty() {
        return path.clone();
    }
    if closed && out[0] != out[out.len() - 1] {
        out.push(out[0]);
    }
    out
}

fn fit_part(seg: &[Point], d0: Point, d1: Point, tol: f64, depth: usize) -> Polyline {
    let n = seg.len();
    if n <= 2 || depth >= 8 {
        return vec![seg[0], seg[n - 1]];
    }
    let mut t = vec![0.0];
    for w in seg.windows(2) {
        t.push(t[t.len() - 1] + dist(w[0], w[1]));
    }
    let total = t[n - 1];
    if total > 0.0 {
        t.iter_mut().for_each(|v| *v /= total);
    }
    let Some(curve) = fit_cubic(seg, &t, d0, d1) else { return seg.to_vec() };
    let (mut worst, mut split) = (0.0, n / 2);
    for i in 0..n {
        let err = dist(bezier(&curve, t[i]), seg[i]);
        if err > worst {
            (worst, split) = (err, i);
        }
    }
    if worst <= tol {
        return sample_bezier(&curve, tol);
    }
    let split = split.clamp(1, n - 2);
    let v = sub(seg[split + 1], seg[split - 1]);
    let mid = if norm(v) < 1e-10 { [1.0, 0.0] } else { v.map(|c| c / norm(v)) };
    let mut out = fit_part(&seg[..=split], d0, mid, tol, depth + 1);
    out.extend(&fit_part(&seg[split..], mid, d1, tol, depth + 1)[1..]);
    out
}

fn weights(t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    [u * u * u, 3.0 * t * u * u, 3.0 * t * t * u, t * t * t]
}

fn bezier(p: &[Point; 4], t: f64) -> Point {
    let b = weights(t);
    std::array::from_fn(|k| (0..4).map(|i| b[i] * p[i][k]).sum())
}

/// Least-squares cubic with fixed ends and end directions.
fn fit_cubic(pts: &[Point], t: &[f64], d0: Point, d1: Point) -> Option<[Point; 4]> {
    let (p0, p3) = (pts[0], pts[pts.len() - 1]);
    let chord = dist(p0, p3);
    if chord < 1e-10 {
        return None;
    }
    let dot = |a: Point, b: Point| a[0] * b[0] + a[1] * b[1];
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (p, t) in pts.iter().zip(t) {
        let b = weights(*t);
        let (a0, a1) = (d0.map(|v| v * b[1]), d1.map(|v| -v * b[2]));
        let rest = std::array::from_fn(|k| p[k] - (b[0] + b[1]) * p0[k] - (b[2] + b[3]) * p3[k]);
        c00 += dot(a0, a0);
        c01 += dot(a0, a1);
        c11 += dot(a1, a1);
        x0 += dot(rest, a0);
        x1 += dot(rest, a1);
    }
    let det = c00 * c11 - c01 * c01;
    let length = |v: f64| if det.abs() >= 1e-12 && v / det > 0.0 { v / det } else { chord / 3.0 };
    let (l0, l1) = (length(x0 * c11 - c01 * x1), length(c00 * x1 - c01 * x0));
    Some([p0, [p0[0] + l0 * d0[0], p0[1] + l0 * d0[1]], [p3[0] - l1 * d1[0], p3[1] - l1 * d1[1]], p3])
}

fn sample_bezier(p: &[Point; 4], tol: f64) -> Polyline {
    let length = (dist(p[0], p[1]) + dist(p[1], p[2]) + dist(p[2], p[3]) + dist(p[0], p[3])) / 2.0;
    let n = ((length / (tol * 0.5)) as usize + 2).max(4);
    let mut out = vec![p[0]];
    let (mut prev, mut run) = (p[0], 0.0);
    for i in 1..n {
        let q = bezier(p, i as f64 / (n - 1) as f64);
        run += dist(prev, q);
        if run >= tol * 0.9 {
            out.push(q);
            run = 0.0;
        }
        prev = q;
    }
    if out[out.len() - 1] != prev {
        out.push(prev);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_need_no_particular_direction() {
        let paths = || vec![vec![[0.0, 0.0], [10.0, 0.0]], vec![[50.0, 50.0], [60.0, 50.0]], vec![[20.0, 0.0], [10.3, 0.0]]];
        for joined in [close_gaps(paths(), 1.0), merge_fragments(paths(), 1.0)] {
            assert_eq!(joined.len(), 2);
            assert_eq!(joined[0], [[0.0, 0.0], [10.0, 0.0], [10.3, 0.0], [20.0, 0.0]]);
        }
    }

    #[test]
    fn curves_stay_close_and_keep_corners() {
        let arc: Polyline = (0..=60).map(|i| (i as f64 / 20.0).sin_cos()).map(|(s, c)| [50.0 + 30.0 * c, 50.0 + 30.0 * s]).collect();
        let fitted = &fit_curves(vec![arc], 0.2)[0];
        assert!(fitted.iter().all(|p| (dist(*p, [50.0, 50.0]) - 30.0).abs() < 0.3));
        let corner = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        assert!(fit_curves(vec![corner], 0.5)[0].contains(&[10.0, 0.0]));
    }
}
