//! Stipple: dots packed closer where the picture is darker, optionally joined into one line.

use super::*;
use crate::optimize;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let f = ctx.frame(&grey);
    let n = ctx.int("num_points", 5000).max(1) as usize;
    let rounds = ctx.int("iterations", 30);
    let weight = ctx.num("structure_weight", 0.3);
    let edges = (ctx.flag("structure_aware", false) && weight > 0.0).then(|| edge_weights(&grey, weight));
    let pixels = Pixels::new(&grey, ctx.int("working_resolution", 400).max(0) as usize, edges.as_ref());
    let mut rng = PyRandom::new(ctx.int("seed", 42) as u32);
    let points = if ctx.text("algorithm", "Lloyd") == "LBG" {
        let start = match ctx.text("initial_distribution", "Weighted Random") {
            "Uniform Grid" => even_grid(&grey, n),
            "Few Seeds" => scatter(&grey, (n / 20).max(10), &mut rng),
            _ => scatter(&grey, n, &mut rng),
        };
        split_and_merge(ctx, start, &pixels, rounds, n, &mut rng)
    } else {
        relax(ctx, scatter(&grey, n, &mut rng), &pixels, rounds, ctx.num("convergence_threshold", 0.5))
    };
    let points = thin_out(points, ctx.num("min_dot_spacing_mm", 0.5) * f.iw / f.w);
    let dots: Polyline = points.iter().map(|p| f.mm(p[0], p[1])).collect();
    ctx.report(0.85);

    let line = if ctx.text("render_mode", "Dots") == "TSP Path" {
        optimize::join(&dots, ctx.flag("tsp_optimize", true), ctx.cancel)
    } else if ctx.flag("connect_tsp", false) {
        optimize::join_from_first(&dots, ctx.cancel)
    } else {
        let ring = |c: &Point| (0..=8).map(|k| (TAU * k as f64 / 8.0).sin_cos()).map(|(s, co)| [c[0] + 0.15 * co, c[1] + 0.15 * s]).collect();
        return Ok(ctx.offset(dots.iter().map(ring).collect()));
    };
    Ok(ctx.offset(if line.len() >= 2 { vec![line] } else { Vec::new() }))
}

/// Edge strength, `weight` at the strongest edge.
fn edge_weights(grey: &Raster, weight: f64) -> Raster {
    let (gx, gy) = grey.sobel(3);
    let strength = gx.zip(&gy, f32::hypot);
    let k = weight / (strength.max() as f64).max(f64::MIN_POSITIVE);
    strength.map(|v| (v as f64 * k) as f32)
}

/// Random starting dots, denser where the picture is darker. Same draws as the Python version.
pub fn scatter(img: &Raster, n: usize, seeds: &mut PyRandom) -> Vec<Point> {
    let mut dark: Vec<f64> = img.data.iter().map(|v| 255.0 - *v as f64).collect();
    if dark.iter().all(|v| *v <= 0.0) {
        dark.fill(1.0);
    }
    let cells = Pcg64::new(seeds.numpy_seed()).choice_repeated(&dark, n);
    let (mut down, mut across) = (Pcg64::new(seeds.numpy_seed()), Pcg64::new(seeds.numpy_seed()));
    cells
        .iter()
        .map(|i| {
            let (x, y) = ((i % img.w) as f64 + across.uniform(-0.5, 0.5), (i / img.w) as f64 + down.uniform(-0.5, 0.5));
            [x.clamp(0.0, (img.w - 1) as f64), y.clamp(0.0, (img.h - 1) as f64)]
        })
        .collect()
}

fn even_grid(img: &Raster, n: usize) -> Vec<Point> {
    let (w, h) = (img.w as f64, img.h as f64);
    let cols = ((n as f64 * (w / h)).sqrt() as usize).max(1);
    let rows = n.div_ceil(cols);
    (0..n)
        .map(|i| [((i % cols) as f64 + 0.5) * w / cols as f64, ((i / cols) as f64 + 0.5) * h / rows as f64])
        .map(|p| [p[0].min(w - 1.0), p[1].min(h - 1.0)])
        .collect()
}

/// Dots sorted into square cells for quick neighbour searches.
struct Cells {
    size: f64,
    w: usize,
    h: usize,
    dots: Vec<Vec<u32>>,
}

impl Cells {
    fn new(points: &[Point], size: f64) -> Self {
        let top = points.iter().fold([0f64; 2], |m, p| [m[0].max(p[0]), m[1].max(p[1])]);
        let (w, h) = ((top[0] / size) as usize + 1, (top[1] / size) as usize + 1);
        let mut dots = vec![Vec::new(); w * h];
        for (i, p) in points.iter().enumerate() {
            dots[(p[1] / size) as usize * w + (p[0] / size) as usize].push(i as u32);
        }
        Self { size, w, h, dots }
    }

    /// Visit the dots in the ring of cells `r` away from the one holding `p`.
    fn ring(&self, p: Point, r: isize, mut visit: impl FnMut(u32)) {
        let (cx, cy) = ((p[0] / self.size) as isize, (p[1] / self.size) as isize);
        for y in (cy - r).max(0)..=(cy + r).min(self.h as isize - 1) {
            let step = if (y - cy).abs() == r { 1 } else { 2 * r };
            let mut x = cx - r;
            while x <= cx + r {
                if x >= 0 && x < self.w as isize {
                    self.dots[y as usize * self.w + x as usize].iter().for_each(|i| visit(*i));
                }
                x += step.max(1);
            }
        }
    }

    fn nearest(&self, points: &[Point], p: Point) -> usize {
        let mut best = (f64::MAX, 0);
        for r in 0.. {
            self.ring(p, r, |i| {
                let q = points[i as usize];
                let d = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2);
                if d < best.0 {
                    best = (d, i as usize);
                }
            });
            // Anything further out is at least `r` whole cells away.
            if best.0 <= (r as f64 * self.size).powi(2) {
                break;
            }
        }
        best.1
    }
}

/// The picture as dots see it: a smaller copy holding how strongly each pixel pulls.
pub struct Pixels {
    w: usize,
    h: usize,
    pull: Vec<f64>,
    full: [f64; 2],
}

impl Pixels {
    /// `long` is the longest side of the smaller copy; 0 keeps the full size.
    pub fn new(img: &Raster, long: usize, edges: Option<&Raster>) -> Self {
        let side = img.w.max(img.h);
        let shrink = long > 0 && side > long;
        let small = |n: usize| if shrink { ((n as f64 * (long as f64 / side as f64)) as usize).max(1) } else { n };
        let (w, h) = (small(img.w), small(img.h));
        let work = if shrink { img.shrink_area(w, h) } else { img.clone() };
        let mut pull: Vec<f64> = work.data.iter().map(|v| (255.0 - *v as f64) / 255.0).collect();
        if let Some(e) = edges {
            let e = if shrink { e.shrink_area_f32(w, h) } else { e.clone() };
            pull.iter_mut().zip(&e.data).for_each(|(p, e)| *p += *e as f64);
        }
        Self { w, h, pull, full: [img.w as f64, img.h as f64] }
    }

    fn inside(&self, p: Point) -> Point {
        [p[0].clamp(0.0, (self.w - 1) as f64), p[1].clamp(0.0, (self.h - 1) as f64)]
    }

    fn shrink(&self, points: &mut [Point]) {
        let (sx, sy) = (self.w as f64 / self.full[0], self.h as f64 / self.full[1]);
        points.iter_mut().for_each(|p| *p = self.inside([p[0] * sx, p[1] * sy]));
    }

    fn enlarge(&self, points: &mut [Point]) {
        let (sx, sy) = (self.w as f64 / self.full[0], self.h as f64 / self.full[1]);
        points.iter_mut().for_each(|p| *p = [(p[0] / sx).min(self.full[0] - 1.0), (p[1] / sy).min(self.full[1] - 1.0)]);
    }

    /// For each dot, the weighted centre of the pixels nearest to it and their total pull.
    fn centres(&self, points: &[Point]) -> Vec<(Point, f64)> {
        let (w, h) = (self.w, self.h);
        let cells = Cells::new(points, ((w * h) as f64 * 2.0 / points.len() as f64).sqrt().max(1.0));
        let owner: Vec<usize> =
            (0..w * h).into_par_iter().with_min_len(1024).map(|i| cells.nearest(points, [(i % w) as f64, (i / w) as f64])).collect();
        let mut sums = vec![[0f64; 3]; points.len()];
        for (i, o) in owner.iter().enumerate() {
            let (pull, s) = (self.pull[i], &mut sums[*o]);
            *s = [s[0] + pull * (i % w) as f64, s[1] + pull * (i / w) as f64, s[2] + pull];
        }
        points.iter().zip(sums).map(|(p, s)| (if s[2] > 0.0 { [s[0] / s[2], s[1] / s[2]] } else { *p }, s[2])).collect()
    }
}

/// Lloyd relaxation: move each dot to the centre of its pixels until the average step is
/// shorter than `stop`.
pub fn relax(ctx: &Ctx, mut points: Vec<Point>, pixels: &Pixels, rounds: i64, stop: f64) -> Vec<Point> {
    pixels.shrink(&mut points);
    for _ in 0..rounds {
        if ctx.cancelled() {
            break;
        }
        let mut moved = 0.0;
        let centres = pixels.centres(&points);
        for (p, (to, _)) in points.iter_mut().zip(centres) {
            moved += (to[0] - p[0]).hypot(to[1] - p[1]);
            *p = to;
        }
        if moved / (points.len() as f64) < stop {
            break;
        }
    }
    pixels.enlarge(&mut points);
    points
}

/// Linde-Buzo-Gray: as `relax`, but dots with too much pull split in two and dots with too
/// little disappear, until every dot carries about the same share.
fn split_and_merge(ctx: &Ctx, mut points: Vec<Point>, pixels: &Pixels, rounds: i64, n: usize, rng: &mut PyRandom) -> Vec<Point> {
    let share = pixels.pull.iter().sum::<f64>() / n as f64;
    let (most, least) = (ctx.num("split_threshold", 1.5) * share, ctx.num("merge_threshold", 0.5) * share);
    let jitter = (pixels.w.max(pixels.h) as f64 * 0.005).max(0.5);
    pixels.shrink(&mut points);
    for round in 0..rounds {
        if ctx.cancelled() {
            break;
        }
        ctx.report(0.8 * round as f64 / rounds as f64);
        let before = points.len();
        let (mut kept, mut extra) = (Vec::new(), Vec::new());
        for (c, pull) in pixels.centres(&points) {
            if pull > most {
                let (dx, dy) = (rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter));
                extra.push(pixels.inside([c[0] + dx, c[1] + dy]));
            }
            if pull > most || pull >= least {
                kept.push(c);
            }
        }
        let steady = extra.is_empty() && kept.len() == before;
        kept.append(&mut extra);
        if kept.is_empty() {
            let (w, h) = ((pixels.w - 1) as f64, (pixels.h - 1) as f64);
            kept = (0..(n / 10).max(1)).map(|_| [rng.uniform(0.0, w), rng.uniform(0.0, h)]).collect();
        }
        points = kept;
        if steady {
            break;
        }
    }
    pixels.enlarge(&mut points);
    points
}

/// Drop every dot closer than `gap` to an earlier one.
pub fn thin_out(points: Vec<Point>, gap: f64) -> Vec<Point> {
    if gap <= 0.0 {
        return points;
    }
    let cells = Cells::new(&points, gap.max(1.0));
    let mut keep = vec![true; points.len()];
    for (i, p) in points.iter().enumerate() {
        if keep[i] {
            for r in 0..=1 {
                cells.ring(*p, r, |j| {
                    let q = points[j as usize];
                    if j as usize > i && (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) <= gap * gap {
                        keep[j as usize] = false;
                    }
                });
            }
        }
    }
    points.into_iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_and_thinning_agree_with_brute_force() {
        let mut rng = Pcg64::new(7);
        let points: Vec<Point> = (0..400).map(|_| [rng.uniform(0.0, 60.0), rng.uniform(0.0, 30.0)]).collect();
        let d = |a: Point, b: Point| (a[0] - b[0]).hypot(a[1] - b[1]);
        let cells = Cells::new(&points, 3.0);
        for _ in 0..200 {
            let p = [rng.uniform(0.0, 90.0), rng.uniform(0.0, 40.0)];
            let best = points.iter().map(|q| d(*q, p)).fold(f64::MAX, f64::min);
            assert_eq!(d(points[cells.nearest(&points, p)], p), best);
        }
        let mut kept: Vec<Point> = Vec::new();
        for p in &points {
            if kept.iter().all(|q| d(*p, *q) > 2.0) {
                kept.push(*p);
            }
        }
        assert_eq!(thin_out(points, 2.0), kept);
    }
}
