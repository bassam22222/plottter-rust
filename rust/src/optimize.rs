//! Pen-up travel minimisation: multi-start nearest neighbour, then 2-opt and Or-opt.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use rayon::prelude::*;

use crate::model::{Point, Polyline};

const NEIGHBOURS: usize = 10;
const STARTS: usize = 5;
/// How many of the longest links get a full search, and how often.
const LONG_LINKS: usize = 40;
const EPS: f64 = 1e-9;

fn dist(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Total pen-up travel, including from and back to the origin.
pub fn travel(paths: &[Polyline]) -> f64 {
    let mut at = [0.0, 0.0];
    let mut sum = 0.0;
    for p in paths.iter().filter(|p| !p.is_empty()) {
        sum += dist(at, p[0]);
        at = p[p.len() - 1];
    }
    if sum > 0.0 { sum + dist(at, [0.0, 0.0]) } else { 0.0 }
}

/// Uniform bucket grid over path endpoints. Endpoint `2k` is path k's start, `2k+1` its end.
struct Grid {
    x0: f64,
    y0: f64,
    cell: f64,
    nx: isize,
    ny: isize,
    buckets: Vec<Vec<u32>>,
}

impl Grid {
    fn new(pts: &[Point], ids: impl Iterator<Item = u32> + Clone) -> Self {
        let (mut lo, mut hi, mut n) = ([f64::MAX; 2], [f64::MIN; 2], 0usize);
        for i in ids.clone() {
            for a in 0..2 {
                lo[a] = lo[a].min(pts[i as usize][a]);
                hi[a] = hi[a].max(pts[i as usize][a]);
            }
            n += 1;
        }
        let (w, h) = ((hi[0] - lo[0]).max(1e-6), (hi[1] - lo[1]).max(1e-6));
        // About two endpoints per cell; the second bound caps the grid for thin layouts.
        let cell = (w * h * 2.0 / n as f64).sqrt().max(w.max(h) / n as f64);
        let (nx, ny) = ((w / cell) as isize + 1, (h / cell) as isize + 1);
        let mut g = Self { x0: lo[0], y0: lo[1], cell, nx, ny, buckets: vec![Vec::new(); (nx * ny) as usize] };
        for i in ids {
            let (cx, cy) = g.cell_of(pts[i as usize]);
            g.buckets[(cy * nx + cx) as usize].push(i);
        }
        g
    }

    fn cell_of(&self, p: Point) -> (isize, isize) {
        (
            (((p[0] - self.x0) / self.cell) as isize).clamp(0, self.nx - 1),
            (((p[1] - self.y0) / self.cell) as isize).clamp(0, self.ny - 1),
        )
    }

    /// Visit endpoints in growing square rings. `visit` returns the current search radius.
    fn search(&self, p: Point, mut visit: impl FnMut(u32) -> f64) {
        let (cx, cy) = self.cell_of(p);
        let mut radius = f64::MAX;
        for r in 0..self.nx.max(self.ny) {
            // Everything in ring r is at least this far away (p may lie outside the grid,
            // which only makes the true distance larger).
            if (r - 1) as f64 * self.cell > radius {
                break;
            }
            for y in (cy - r).max(0)..=(cy + r).min(self.ny - 1) {
                let edge = (y - cy).abs() == r;
                let step = if edge || r == 0 { 1 } else { 2 * r };
                let mut x = cx - r;
                while x <= cx + r {
                    if (0..self.nx).contains(&x) {
                        for &i in &self.buckets[(y * self.nx + x) as usize] {
                            radius = visit(i);
                        }
                    }
                    x += step;
                }
            }
        }
    }
}

/// A tour entry: path index shifted left once, low bit set when drawn in reverse.
type Item = u32;

fn nearest_neighbour(pts: &[Point], seed: usize, cancel: &AtomicBool) -> Vec<Item> {
    let n = pts.len() / 2;
    let mut used = vec![false; n];
    let mut order: Vec<Item> = Vec::with_capacity(n);
    let mut grid = Grid::new(pts, 0..pts.len() as u32);
    let mut rebuild_at = n / 2;
    let mut next = (seed as u32) << 1;
    loop {
        used[next as usize >> 1] = true;
        order.push(next);
        let left = n - order.len();
        if left == 0 {
            return order;
        }
        if left % 256 == 0 && cancel.load(Relaxed) {
            order.extend((0..n as u32).filter(|i| !used[*i as usize]).map(|i| i << 1));
            return order;
        }
        if left <= rebuild_at {
            grid = Grid::new(pts, (0..pts.len() as u32).filter(|i| !used[*i as usize >> 1]));
            rebuild_at = left / 2;
        }
        let at = pts[next as usize ^ 1];
        let mut best = (f64::MAX, 0);
        grid.search(at, |i| {
            if !used[i as usize >> 1] {
                let d = dist(at, pts[i as usize]);
                if d < best.0 {
                    best = (d, i);
                }
            }
            best.0
        });
        next = best.1;
    }
}

struct Tour<'a> {
    pts: &'a [Point],
    /// Entry 0 is a zero-length stand-in for the origin; the tour is cyclic through it.
    order: Vec<Item>,
    pos: Vec<u32>,
}

impl Tour<'_> {
    fn n(&self) -> usize {
        self.order.len()
    }
    /// Endpoint id where the pen lands / lifts at tour position `i` (cyclic).
    fn entry(&self, i: usize) -> u32 {
        self.order[i % self.n()]
    }
    fn exit(&self, i: usize) -> u32 {
        self.order[i % self.n()] ^ 1
    }
    fn d(&self, a: u32, b: u32) -> f64 {
        dist(self.pts[a as usize], self.pts[b as usize])
    }
    fn reindex(&mut self, a: usize, b: usize) {
        for i in a..=b {
            self.pos[self.order[i] as usize >> 1] = i as u32;
        }
    }
    fn reverse(&mut self, a: usize, b: usize) {
        self.order[a..=b].reverse();
        self.order[a..=b].iter_mut().for_each(|o| *o ^= 1);
        self.reindex(a, b);
    }

    /// Try to replace the link leaving position `i`. Returns touched endpoints.
    fn two_opt(&mut self, i: usize, near: &[Vec<u32>]) -> Option<[u32; 4]> {
        let (a, b) = (self.exit(i), self.entry(i + 1));
        let ab = self.d(a, b);
        for (from, is_exit) in [(a, true), (b, false)] {
            for &c in &near[from as usize] {
                let ac = self.d(from, c);
                if ac >= ab - EPS {
                    break;
                }
                let j = self.pos[c as usize >> 1] as usize;
                // Link j -> j+1 must have `c` at the matching side.
                let j = if is_exit {
                    if self.exit(j) != c { continue }
                    j
                } else {
                    if self.entry(j) != c { continue }
                    (j + self.n() - 1) % self.n()
                };
                if j == i {
                    continue;
                }
                let (c1, d1) = (self.exit(j), self.entry(j + 1));
                let gain = ab + self.d(c1, d1) - self.d(a, c1) - self.d(b, d1);
                if gain > EPS {
                    self.reverse(i.min(j) + 1, i.max(j));
                    return Some([a, b, c1, d1]);
                }
            }
        }
        None
    }

    /// Like `two_opt`, but tries every other link: a long link can cross ones far from both its ends.
    fn two_opt_anywhere(&mut self, i: usize) -> Option<[u32; 4]> {
        let (a, b) = (self.exit(i), self.entry(i + 1));
        let ab = self.d(a, b);
        let gain = |j: usize| {
            let (c, d) = (self.exit(j), self.entry(j + 1));
            ab + self.d(c, d) - self.d(a, c) - self.d(b, d)
        };
        let (j, best) = (0..self.n()).filter(|j| *j != i).map(|j| (j, gain(j))).max_by(|x, y| x.1.total_cmp(&y.1))?;
        if best <= EPS {
            return None;
        }
        let touched = [a, b, self.exit(j), self.entry(j + 1)];
        self.reverse(i.min(j) + 1, i.max(j));
        Some(touched)
    }

    /// Try to move the 1..=3 entries starting at `i` elsewhere, in either direction.
    fn or_opt(&mut self, i: usize, near: &[Vec<u32>]) -> Option<[u32; 6]> {
        if i == 0 {
            return None;
        }
        for len in 1..=3 {
            let last = i + len - 1;
            if last >= self.n() {
                break;
            }
            let (p, s, e, q) = (self.exit(i - 1), self.entry(i), self.exit(last), self.entry(last + 1));
            let removed = self.d(p, s) + self.d(e, q) - self.d(p, q);
            if removed <= EPS {
                continue;
            }
            for (from, other) in [(s, e), (e, s)] {
                for &c in &near[from as usize] {
                    let fc = self.d(from, c);
                    if fc >= removed - EPS {
                        break;
                    }
                    let j = self.pos[c as usize >> 1] as usize;
                    if (i..=last).contains(&j) {
                        continue;
                    }
                    // Insert into link k -> k+1, with `c` on one side of it.
                    let after = self.exit(j) == c;
                    let k = if after { j } else { (j + self.n() - 1) % self.n() };
                    if k == i - 1 || (i..=last).contains(&k) {
                        continue;
                    }
                    let (l, r) = (self.exit(k), self.entry(k + 1));
                    let far = if after { r } else { l };
                    if removed + self.d(l, r) - fc - self.d(other, far) <= EPS {
                        continue;
                    }
                    // `from` faces l when inserted after c; the segment flips if that is its end.
                    if (from == s) != after {
                        self.reverse(i, last);
                    }
                    if k < i {
                        self.order[k + 1..=last].rotate_right(len);
                        self.reindex(k + 1, last);
                    } else {
                        self.order[i..=k].rotate_left(len);
                        self.reindex(i, k);
                    }
                    return Some([p, s, e, q, l, r]);
                }
            }
        }
        None
    }
}

/// Shortest nearest-neighbour tour over several starting paths.
fn best_start(ends: &[Point], cancel: &AtomicBool) -> Vec<Item> {
    let n = ends.len() / 2;
    let origin = [0.0, 0.0];
    let closest = (0..n).min_by(|a, b| dist(origin, ends[a * 2]).total_cmp(&dist(origin, ends[b * 2]))).unwrap();
    let mut seeds = vec![closest];
    seeds.extend((1..STARTS).map(|k| k * n / STARTS));
    seeds.dedup();
    let length = |o: &[Item]| {
        let links: f64 = o.windows(2).map(|w| dist(ends[w[0] as usize ^ 1], ends[w[1] as usize])).sum();
        links + dist(origin, ends[o[0] as usize]) + dist(ends[o[n - 1] as usize ^ 1], origin)
    };
    seeds
        .par_iter()
        .map(|s| nearest_neighbour(ends, *s, cancel))
        .min_by(|a, b| length(a).total_cmp(&length(b)))
        .unwrap()
}

/// One line through all `points`, kept short; `improve` untangles it further.
pub fn join(points: &[Point], improve: bool, cancel: &AtomicBool) -> Polyline {
    if points.len() < 2 {
        return points.to_vec();
    }
    if improve {
        let single: Vec<Polyline> = points.iter().map(|p| vec![*p, *p]).collect();
        return optimize(&single, cancel, |_| ()).iter().map(|p| p[0]).collect();
    }
    let ends: Vec<Point> = points.iter().flat_map(|p| [*p, *p]).collect();
    best_start(&ends, cancel).iter().map(|i| ends[*i as usize]).collect()
}

/// One line from the first point, always on to the nearest point left.
pub fn join_from_first(points: &[Point], cancel: &AtomicBool) -> Polyline {
    if points.len() < 2 {
        return points.to_vec();
    }
    let ends: Vec<Point> = points.iter().flat_map(|p| [*p, *p]).collect();
    nearest_neighbour(&ends, 0, cancel).iter().map(|i| ends[*i as usize]).collect()
}

pub fn optimize(paths: &[Polyline], cancel: &AtomicBool, progress: impl Fn(f32)) -> Vec<Polyline> {
    let valid: Vec<&Polyline> = paths.iter().filter(|p| p.len() >= 2).collect();
    let n = valid.len();
    if n < 2 {
        return valid.into_iter().cloned().collect();
    }
    let ends: Vec<Point> = valid.iter().flat_map(|p| [p[0], p[p.len() - 1]]).collect();

    let start = best_start(&ends, cancel);
    progress(0.2);

    // Prepend the origin as path 0.
    let mut pts = vec![[0.0, 0.0]; 2];
    pts.extend(&ends);
    let grid = Grid::new(&pts, 0..pts.len() as u32);
    let near: Vec<Vec<u32>> = (0..pts.len() as u32)
        .into_par_iter()
        .map(|i| {
            let mut best: Vec<(f64, u32)> = Vec::with_capacity(NEIGHBOURS + 1);
            grid.search(pts[i as usize], |j| {
                if j >> 1 != i >> 1 {
                    let d = dist(pts[i as usize], pts[j as usize]);
                    if best.len() < NEIGHBOURS || d < best[NEIGHBOURS - 1].0 {
                        let at = best.partition_point(|b| b.0 <= d);
                        best.insert(at, (d, j));
                        best.truncate(NEIGHBOURS);
                    }
                }
                if best.len() < NEIGHBOURS { f64::MAX } else { best[NEIGHBOURS - 1].0 }
            });
            best.into_iter().map(|b| b.1).collect()
        })
        .collect();

    let mut order: Vec<Item> = vec![0];
    order.extend(start.iter().map(|o| o + 2));
    let mut t = Tour { pts: &pts, order, pos: vec![0; n + 1] };
    t.reindex(0, n);

    // Work queue instead of full rescans: only paths next to a change are revisited.
    let mut queue: VecDeque<u32> = t.order.iter().map(|o| o >> 1).collect();
    let mut queued = vec![true; n + 1];
    let mut done = 0usize;
    let mut long_links = LONG_LINKS;
    loop {
        let Some(k) = queue.pop_front() else {
            if long_links == 0 || cancel.load(Relaxed) {
                break;
            }
            long_links -= 1;
            // Settled: see whether one of the longest links can still be untangled.
            let link = |i: usize| t.d(t.exit(i), t.entry(i + 1));
            let mut longest: Vec<(f64, usize)> = (0..=n).map(|i| (link(i), i)).collect();
            longest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let Some(touched) = longest.iter().take(LONG_LINKS).find_map(|l| t.two_opt_anywhere(l.1)) else { break };
            for p in touched.map(|e| e >> 1) {
                if !queued[p as usize] {
                    queued[p as usize] = true;
                    queue.push_back(p);
                }
            }
            continue;
        };
        queued[k as usize] = false;
        done += 1;
        if done % 256 == 0 {
            if cancel.load(Relaxed) {
                break;
            }
            progress(0.2 + 0.8 * done as f32 / (done + queue.len()) as f32);
        }
        loop {
            let i = t.pos[k as usize] as usize;
            let before = (i + n) % (n + 1);
            let touched: Vec<u32> = if let Some(x) = t.two_opt(i, &near).or_else(|| t.two_opt(before, &near)) {
                x.to_vec()
            } else if let Some(x) = t.or_opt(i, &near) {
                x.to_vec()
            } else {
                break;
            };
            for e in touched {
                let p = e >> 1;
                if p != k && !queued[p as usize] {
                    queued[p as usize] = true;
                    queue.push_back(p);
                }
            }
        }
    }

    t.order[1..]
        .iter()
        .map(|o| {
            let mut p = valid[(o >> 1) as usize - 1].clone();
            if o & 1 == 1 {
                p.reverse();
            }
            p
        })
        .collect()
}

/// Cut away everything outside a rectangle; a path that leaves and comes back becomes several.
pub fn clip(paths: &[Polyline], area: [f64; 4]) -> Vec<Polyline> {
    let [x1, y1, x2, y2] = area;
    // Rounding can put a point that lies on the edge just past it.
    let same = |a: &Point, b: &Point| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6;
    let mut out = Vec::new();
    for path in paths {
        let mut line = Polyline::new();
        for w in path.windows(2) {
            let part = crate::generators::clip(w[0], w[1], area).map(|p| p.map(|[x, y]| [x.clamp(x1, x2), y.clamp(y1, y2)]));
            // A line that only touches the edge leaves nothing, but a dot is a dot.
            let Some([a, b]) = part.filter(|[a, b]| !same(a, b) || same(&w[0], &w[1])) else {
                out.push(std::mem::take(&mut line));
                continue;
            };
            if !line.last().is_some_and(|end| same(end, &a)) {
                out.push(std::mem::replace(&mut line, vec![a]));
            }
            line.push(b);
        }
        out.push(line);
    }
    out.retain(|l| !l.is_empty());
    out
}

/// Ramer-Douglas-Peucker with an explicit stack (long paths cannot overflow it).
pub fn simplify(paths: &[Polyline], tolerance: f64) -> Vec<Polyline> {
    paths
        .par_iter()
        .map(|p| {
            if p.len() < 3 {
                return p.clone();
            }
            let mut keep = vec![false; p.len()];
            keep[0] = true;
            keep[p.len() - 1] = true;
            let mut stack = vec![(0, p.len() - 1)];
            while let Some((a, b)) = stack.pop() {
                let (dx, dy) = (p[b][0] - p[a][0], p[b][1] - p[a][1]);
                let len = dx.hypot(dy);
                let mut worst = (0.0, a);
                for (i, q) in p.iter().enumerate().take(b).skip(a + 1) {
                    let (qx, qy) = (q[0] - p[a][0], q[1] - p[a][1]);
                    let d = if len == 0.0 { qx.hypot(qy) } else { (qx * dy - qy * dx).abs() / len };
                    if d > worst.0 {
                        worst = (d, i);
                    }
                }
                if worst.0 > tolerance {
                    keep[worst.1] = true;
                    stack.extend([(a, worst.1), (worst.1, b)]);
                }
            }
            p.iter().zip(&keep).filter(|(_, k)| **k).map(|(q, _)| *q).collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Pcg64;

    fn random_paths(n: usize, seed: u64) -> Vec<Polyline> {
        let mut r = Pcg64::new(seed);
        (0..n)
            .map(|_| {
                let (x, y) = (r.uniform(10.0, 200.0), r.uniform(10.0, 280.0));
                vec![[x, y], [x + 1.0, y], [x + r.uniform(-4.0, 4.0), y + r.uniform(-4.0, 4.0)]]
            })
            .collect()
    }

    fn canonical(paths: &[Polyline]) -> Vec<String> {
        let mut v: Vec<String> = paths
            .iter()
            .map(|p| {
                let mut r = p.clone();
                r.reverse();
                format!("{p:?}").min(format!("{r:?}"))
            })
            .collect();
        v.sort();
        v
    }

    #[test]
    fn joining_visits_every_dot_once() {
        let mut r = Pcg64::new(3);
        let dots: Vec<Point> = (0..500).map(|_| [r.uniform(0.0, 200.0), r.uniform(0.0, 200.0)]).collect();
        let go = AtomicBool::new(false);
        let length = |l: &[Point]| l.windows(2).map(|w| dist(w[0], w[1])).sum::<f64>();
        let sorted = |l: &[Point]| {
            let mut l = l.to_vec();
            l.sort_by(|a, b| a[0].total_cmp(&b[0]));
            l
        };
        let (rough, fine, first) = (join(&dots, false, &go), join(&dots, true, &go), join_from_first(&dots, &go));
        for l in [&rough, &fine, &first] {
            assert_eq!(sorted(l), sorted(&dots));
        }
        assert_eq!(first[0], dots[0]);
        assert!(length(&fine) < length(&rough));
        assert_eq!(join(&dots[..1], true, &go).len(), 1);
    }

    #[test]
    fn keeps_every_path_and_shortens_travel() {
        for n in [2, 3, 5, 40, 700] {
            let p = random_paths(n, n as u64);
            let o = optimize(&p, &AtomicBool::new(false), |_| ());
            assert_eq!(canonical(&o), canonical(&p), "n={n}");
            assert!(travel(&o) <= travel(&p) + 1e-6, "n={n}");
        }
    }

    #[test]
    fn survives_duplicates_lines_and_cancel() {
        let same = vec![vec![[5.0, 5.0], [5.0, 5.0]]; 60];
        assert_eq!(optimize(&same, &AtomicBool::new(false), |_| ()).len(), 60);
        let line: Vec<Polyline> = (0..300).map(|i| vec![[(i * 7 % 300) as f64, 0.0], [(i * 7 % 300) as f64 + 0.5, 0.0]]).collect();
        let o = optimize(&line, &AtomicBool::new(false), |_| ());
        assert!(travel(&o) < 600.0, "{}", travel(&o));
        let p = random_paths(900, 1);
        assert_eq!(canonical(&optimize(&p, &AtomicBool::new(true), |_| ())), canonical(&p));
    }

    /// `cargo test --release -- --ignored --nocapture optimizer_speed`
    #[test]
    #[ignore = "benchmark"]
    fn optimizer_speed() {
        for n in [1000, 5000, 50_000] {
            let p = random_paths(n, 1);
            let t = std::time::Instant::now();
            let o = optimize(&p, &AtomicBool::new(false), |_| ());
            println!("{n}: {:.0} -> {:.0} mm in {:.3}s", travel(&p), travel(&o), t.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn simplify_drops_collinear_points() {
        let p = vec![vec![[0.0, 0.0], [1.0, 0.01], [2.0, 0.0], [2.0, 5.0]]];
        assert_eq!(simplify(&p, 0.1), vec![vec![[0.0, 0.0], [2.0, 0.0], [2.0, 5.0]]]);
    }

    #[test]
    fn clip_cuts_at_the_edge() {
        let area = [0.0, 0.0, 10.0, 10.0];
        // Out through the right side and back in, a dot, a line outside, and one touching a corner.
        let paths = [
            vec![[5.0, 5.0], [15.0, 5.0], [15.0, 8.0], [5.0, 8.0]],
            vec![[3.0, 3.0], [3.0, 3.0]],
            vec![[-5.0, 1.0], [-5.0, 9.0]],
            vec![[-5.0, 5.0], [5.0, -5.0]],
        ];
        let expected = [vec![[5.0, 5.0], [10.0, 5.0]], vec![[10.0, 8.0], [5.0, 8.0]], vec![[3.0, 3.0], [3.0, 3.0]]];
        assert_eq!(clip(&paths, area), expected);
        assert_eq!(clip(&expected, area), expected);
        // A corner that rounding pushed over the edge neither splits the line nor leaves a dot.
        let corner = [vec![[5.0, 2.0], [-1e-15, 5.0], [5.0, 8.0]]];
        let kept = clip(&corner, area);
        assert_eq!((kept.len(), kept[0].len()), (1, 3));
        assert!((kept[0][1][1] - 5.0).abs() < 1e-9);
        assert!(clip(&[vec![[-5.0, 2.0], [1e-15, 5.0], [-5.0, 8.0]]], area).is_empty());
    }
}
