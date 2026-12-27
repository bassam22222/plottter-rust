//! Sketch: chains of pen strokes that repeatedly head for the darkest nearby line,
//! lightening the picture as they go. Follows the Python generator as it behaves with numba
//! installed; its fallback without numba judges brightness differently and stops far too early.

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use super::*;

const MIN_DARK: f64 = 0.02;
const MAX_FAILURES: usize = 1000;
const STRAIGHT: &[f64] = &[-14.0, -7.0, 0.0, 7.0, 14.0];
const CURVE: &[f64] = &[-80.0, -45.0, -20.0, 0.0, 20.0, 45.0, 80.0];
const AXIAL: &[f64] = &[0.0, 90.0, 180.0, 270.0];

type Px = (i32, i32);

struct Pass {
    fraction: f64,
    length: f64,
    dark_power: f64,
    lighten: f64,
    straight: f64,
}

struct Stroke {
    end: Px,
    brightness: f64,
    score: f64,
}

/// The settings that stay fixed during a run.
struct Opts {
    angle_tests: i64,
    max_deviation: f64,
    long_bias: f64,
    straight_bias: f64,
    min_segments: usize,
    chain_max: usize,
    continuous: bool,
    max_cover: f32,
    max_overlap: f64,
    cover_radius: i32,
    edge_bias: f64,
    erase: (f64, f64),
    erase_radius: (f64, f64),
    tone: f64,
}

struct Sketch<'a> {
    ctx: &'a Ctx<'a>,
    o: Opts,
    f: Frame,
    w: i32,
    h: i32,
    /// Working copy of the picture; strokes brighten it.
    light: Vec<u8>,
    original_dark: Raster,
    dark: Raster,
    edge: Raster,
    gx: Raster,
    gy: Raster,
    cover: Raster,
    rng: Pcg64,
    /// Seed pixels drawn in batches.
    seeds: std::vec::IntoIter<Px>,
    circles: HashMap<i32, Vec<Px>>,
    pixels: Vec<u32>,
    out: Vec<Polyline>,
    limit: usize,
    segments: usize,
    pass_segments: usize,
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let mut img = ctx.image.ok_or("Load a source image first.")?.adjusted(
        ctx.num("brightness", 0.0),
        ctx.num("contrast", 0.0),
        ctx.num("blur_radius", 1.0),
        false,
    );
    let unsharp = ctx.int("unsharp_amount", 2) as f32;
    if unsharp > 0.0 {
        let soft = img.adjusted(0.0, 0.0, 2.0, false);
        img = img.zip(&soft, |v, s| {
            let (v, s) = (v / 255.0, s / 255.0);
            ((v + (v - s) * unsharp).clamp(0.0, 1.0) * 255.0).trunc()
        });
    }
    if ctx.flag("invert", false) {
        img = img.map(|v| 255.0 - v);
    }
    let (gx, gy) = img.sobel(3);
    let mag = gx.zip(&gy, |a, b| (a * a + b * b).sqrt());
    let peak = mag.max() + 1e-8;
    let dark = img.map(|v| 1.0 - v / 255.0);
    let max_cover = ctx.int("max_pixel_coverage", 2).max(1);
    let limit = ctx.int("line_max_limit", 10000).max(0) as usize;
    let mut s = Sketch {
        ctx,
        o: Opts {
            angle_tests: ctx.int("angle_tests", 36),
            max_deviation: ctx.num("squiggle_max_deviation", 25.0),
            long_bias: ctx.num("long_line_bias", 0.5),
            straight_bias: ctx.num("straight_bias", 0.7),
            min_segments: ctx.int("squiggle_min_length", 3).max(0) as usize,
            chain_max: ctx.int("chain_max", 18).max(1) as usize,
            continuous: ctx.flag("continuous", true),
            max_cover: max_cover as f32,
            max_overlap: ctx.num("max_overlap_ratio", 0.55),
            cover_radius: ctx.int("coverage_radius", 1) as i32,
            edge_bias: ctx.num("edge_power", 0.0) / 100.0,
            erase: (ctx.num("erase_min", 1.0), ctx.num("erase_max", 100.0)),
            erase_radius: (ctx.num("erase_radius_min", 1.0), ctx.num("erase_radius_max", 4.0)),
            tone: ctx.num("tone", 0.5),
        },
        f: ctx.frame(&img),
        w: img.w as i32,
        h: img.h as i32,
        light: img.data.iter().map(|v| *v as u8).collect(),
        original_dark: dark.clone(),
        dark,
        edge: mag.map(|m| m / peak),
        gx,
        gy,
        cover: img.map(|_| 0.0),
        rng: Pcg64::new(ctx.int("seed", 42).max(0) as u64),
        seeds: Vec::new().into_iter(),
        circles: HashMap::new(),
        pixels: Vec::new(),
        out: Vec::new(),
        limit,
        segments: 0,
        pass_segments: 0,
    };

    let passes = if ctx.flag("multi_pass", true) {
        vec![
            Pass { fraction: 0.52, length: 1.9, dark_power: 1.22, lighten: 0.068, straight: 0.78 },
            Pass { fraction: 0.33, length: 1.15, dark_power: 1.42, lighten: 0.048, straight: 0.62 },
            Pass { fraction: 0.15, length: 0.62, dark_power: 1.7, lighten: 0.034, straight: 0.36 },
        ]
    } else {
        vec![Pass { fraction: 1.0, length: 1.0, dark_power: 1.0, lighten: 1.0 / max_cover as f64, straight: 1.0 }]
    };
    let hybrid = ctx.text("mark_mode", "Squiggle Only") == "Hybrid";
    let mut left = limit;
    for (i, pass) in passes.iter().enumerate() {
        let target = if i + 1 == passes.len() { left } else { (limit as f64 * pass.fraction) as usize };
        left -= target;
        s.pass_segments = 0;
        s.seeds = Vec::new().into_iter();
        if hybrid { s.hybrid_pass(pass, target) } else { s.squiggle_pass(pass, target) }
    }
    Ok(ctx.offset(s.out))
}

fn round(v: f64) -> i32 {
    v.round_ties_even() as i32
}

fn int_point((x, y): Px) -> Point {
    [x as f64, y as f64]
}

/// Bresenham's line, both ends included.
fn line_pixels((x0, y0): Px, (x1, y1): Px) -> Vec<Point> {
    let (dx, dy) = ((x1 - x0).abs(), (y1 - y0).abs());
    let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
    let (mut x, mut y, mut err) = (x0, y0, dx - dy);
    let mut out = vec![int_point((x, y))];
    while (x, y) != (x1, y1) {
        let e2 = 2 * err;
        if e2 > -dy {
            err -= dy;
            x += sx;
        }
        if e2 < dx {
            err += dx;
            y += sy;
        }
        out.push(int_point((x, y)));
    }
    out
}

/// Every pixel offset on a circle of radius `r` (midpoint algorithm).
fn circle(r: i32) -> Vec<Px> {
    let (mut x, mut y, mut err) = (r, 0, 0);
    let mut out = Vec::new();
    while x >= y {
        out.extend([(x, y), (-x, y), (x, -y), (-x, -y), (y, x), (-y, x), (y, -x), (-y, -x)]);
        if err <= 0 {
            y += 1;
            err += 2 * y + 1;
        }
        if err > 0 {
            x -= 1;
            err -= 2 * x + 1;
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

impl Sketch<'_> {
    fn idx(&self, (x, y): Px) -> usize {
        (y * self.w + x) as usize
    }

    fn ceiling(pass: &Pass) -> u8 {
        ((250.0 / pass.dark_power) as i32).max(10) as u8
    }

    fn max_squiggle(&self, pass: &Pass) -> usize {
        ((self.ctx.int("squiggle_max_length", 50) as f64 * pass.straight) as usize).max(self.o.min_segments + 1)
    }

    fn base_length(&self, pass: &Pass) -> f64 {
        (self.ctx.int("line_length_px", 20) as f64 * pass.length).trunc().max(1.0)
    }

    /// Next seed pixel, favouring dark, sharp and still uncovered areas.
    fn next_seed(&mut self, pass: &Pass, target: usize) -> Px {
        if let Some(p) = self.seeds.next() {
            return p;
        }
        const CELL: usize = 4;
        let (dw, dh) = ((self.w as usize / CELL).max(1), (self.h as usize / CELL).max(1));
        let [dark, edge, cover] = [&self.dark, &self.edge, &self.cover].map(|r| r.shrink_area_f32(dw, dh));
        let weights: Vec<f64> = (0..dw * dh)
            .map(|i| {
                let d = (dark.data[i] as f64 - MIN_DARK).clamp(0.0, 1.0);
                let ink = (1.0 - (cover.data[i] / self.o.max_cover) as f64).clamp(0.05, 1.0);
                d.powf(pass.dark_power) * (0.85 + self.o.edge_bias * (edge.data[i] as f64).powf(1.2)) * ink + 1e-9
            })
            .collect();
        let size = (target.saturating_sub(self.pass_segments).max(1) * 2).clamp(2000, 5000);
        let cells = self.rng.choice_repeated(&weights, size);
        let mut batch = Vec::with_capacity(size);
        for c in cells {
            let mut inner = || (self.rng.random() * CELL as f64) as usize;
            let (x, y) = (c % dw * CELL + inner(), c / dw * CELL + inner());
            batch.push(((x as i32).min(self.w - 1), (y as i32).min(self.h - 1)));
        }
        self.seeds = batch.into_iter();
        self.seeds.next().expect("a batch is never empty")
    }

    /// Stroke length here: longer in the dark, now and then much longer.
    fn stroke_length(&mut self, base: f64, p: Px) -> i32 {
        let dark = self.original_dark.data[self.idx(p)] as f64;
        let mut len = (base * (0.85 + dark * 1.15)).round_ties_even();
        if self.o.long_bias > 0.0 && self.rng.random() < self.o.long_bias * (0.3 + 0.7 * dark) {
            len = (len * self.rng.uniform(1.8, 3.8)).round_ties_even();
        }
        (len as i32).min((self.w.min(self.h) / 3 - 1).max(1)).max(1)
    }

    /// Best straight stroke of length `r` from `p`; `aim` limits it to angles around a heading.
    fn darkest_line(&mut self, p: Px, r: i32, aim: Option<(f64, &[f64])>) -> Option<Stroke> {
        let polar = |a: f64| (round(a.cos() * r as f64), round(a.sin() * r as f64));
        let few: Vec<Px>;
        let ends: &[Px] = if let Some((base, offsets)) = aim {
            few = offsets.iter().map(|o| polar(base + o.to_radians())).collect();
            &few
        } else if self.o.angle_tests >= 36 {
            self.circles.entry(r).or_insert_with(|| circle(r))
        } else {
            few = (0..self.o.angle_tests).map(|i| polar(i as f64 * TAU / self.o.angle_tests as f64)).collect();
            &few
        };
        let sample = |(ex, ey): Px, k: i32| {
            let t = k as f64 / 7.0;
            let (x, y) = (round(p.0 as f64 + (ex - p.0) as f64 * t), round(p.1 as f64 + (ey - p.1) as f64 * t));
            (y * self.w + x) as usize
        };
        let mut best: Option<Stroke> = None;
        for d in ends {
            let end = (p.0 + d.0, p.1 + d.1);
            if end.0 < 0 || end.1 < 0 || end.0 >= self.w || end.1 >= self.h {
                continue;
            }
            let (mut dark, mut peak, mut edge, mut cover) = (0f32, 0f32, 0f32, 0f32);
            for k in 0..8 {
                let i = sample(end, k);
                let v = self.dark.data[i];
                dark += v;
                peak = peak.max(v);
                edge += self.edge.data[i];
                cover += self.cover.data[i];
            }
            let score = dark as f64 / 8.0 * 1.45 + peak as f64 * 0.45 + edge as f64 / 8.0 * 0.24
                - (cover / self.o.max_cover) as f64 / 8.0 * 1.08;
            if best.as_ref().is_none_or(|b| score > b.score) {
                best = Some(Stroke { end, brightness: (1.0 - dark as f64 / 8.0) * 255.0, score });
            }
        }
        best
    }

    fn too_bright(&self, s: &Stroke) -> bool {
        s.brightness * 100.0 / 255.0 > self.o.max_deviation
    }

    /// Brighten a square around each point; bright spots are erased harder and wider.
    /// `undo` records the old values so a trial stroke can be taken back.
    fn erase(&mut self, path: &[Point], mut undo: Option<&mut Vec<(usize, u8)>>) {
        let (o, tone) = (&self.o, self.o.tone);
        for p in path {
            let (cx, cy) = (round(p[0]), round(p[1]));
            if cx < 0 || cy < 0 || cx >= self.w || cy >= self.h {
                continue;
            }
            let t = self.light[(cy * self.w + cx) as usize] as f64 / 255.0;
            let eased = t.powi(3) * tone + t * (1.0 - tone);
            let amount = round(o.erase.0 + eased * (o.erase.1 - o.erase.0)).clamp(0, 255) as u8;
            let r = round(o.erase_radius.0 + eased * (o.erase_radius.1 - o.erase_radius.0));
            let (x0, x1) = ((cx - r).max(0), (cx + r + 1).min(self.w));
            for y in (cy - r).max(0)..(cy + r + 1).min(self.h) {
                for i in (y * self.w + x0) as usize..(y * self.w + x1.max(x0)) as usize {
                    if let Some(log) = undo.as_deref_mut() {
                        log.push((i, self.light[i]));
                    }
                    self.light[i] = self.light[i].saturating_add(amount);
                }
            }
        }
    }

    /// Collect the distinct pixels under a path into `self.pixels`.
    fn rasterize(&mut self, path: &[Point]) {
        self.pixels.clear();
        for s in path.windows(2) {
            let (d, n) = ([s[1][0] - s[0][0], s[1][1] - s[0][1]], (s[1][0] - s[0][0]).abs().max((s[1][1] - s[0][1]).abs()));
            let steps = (n as i32).max(1);
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (x, y) = (round(s[0][0] + d[0] * t), round(s[0][1] + d[1] * t));
                if x >= 0 && y >= 0 && x < self.w && y < self.h {
                    self.pixels.push((y * self.w + x) as u32);
                }
            }
        }
        self.pixels.sort_unstable();
        self.pixels.dedup();
    }

    fn path_score(&mut self, path: &[Point]) -> f64 {
        self.rasterize(path);
        if self.pixels.is_empty() {
            return -1e9;
        }
        let (mut dark, mut peak, mut edge, mut cover) = (0.0, 0f32, 0.0, 0.0);
        for &i in &self.pixels {
            let v = self.dark.data[i as usize];
            dark += v as f64;
            peak = peak.max(v);
            edge += self.edge.data[i as usize] as f64;
            cover += (self.cover.data[i as usize] / self.o.max_cover) as f64;
        }
        let n = self.pixels.len() as f64;
        dark / n * 1.42 + peak as f64 * 0.4 + edge / n * 0.22 - cover / n * 1.05
    }

    /// Ink a path, unless too much of it lies on pixels that are already full.
    fn ink(&mut self, path: &[Point], lighten: f64) -> bool {
        self.rasterize(path);
        let full = self.pixels.iter().filter(|i| self.cover.data[**i as usize] >= self.o.max_cover).count();
        if full as f64 > self.o.max_overlap * self.pixels.len() as f64 {
            return false;
        }
        let r = self.o.cover_radius;
        if r > 0 {
            let line = std::mem::take(&mut self.pixels);
            for i in line {
                let (x, y) = (i as i32 % self.w, i as i32 / self.w);
                for ny in (y - r).max(0)..=(y + r).min(self.h - 1) {
                    self.pixels.extend(((x - r).max(0)..=(x + r).min(self.w - 1)).map(|nx| (ny * self.w + nx) as u32));
                }
            }
            self.pixels.sort_unstable();
            self.pixels.dedup();
        }
        for &i in &self.pixels {
            let (c, d) = (&mut self.cover.data[i as usize], &mut self.dark.data[i as usize]);
            *c = (*c + 1.0).min(255.0);
            *d = (*d - lighten as f32).max(0.0);
        }
        true
    }

    fn emit(&mut self, path: &[Point], min_segments: usize) {
        let n = path.len().saturating_sub(1);
        if n >= min_segments.max(1) {
            let f = self.f;
            self.out.push(path.iter().map(|p| [f.x1 + p[0] * f.w / f.iw, f.y1 + p[1] * f.h / f.ih]).collect());
            self.segments += n;
            self.pass_segments += n;
            self.ctx.report(self.segments as f64 / self.limit as f64);
        }
    }

    fn squiggle_pass(&mut self, pass: &Pass, target: usize) {
        let (ceiling, max_squiggle, base) = (Self::ceiling(pass), self.max_squiggle(pass), self.base_length(pass));
        let min = self.o.min_segments;
        let mut failures = 0;
        while self.pass_segments < target && failures < MAX_FAILURES && !self.ctx.cancelled() {
            let seed = self.next_seed(pass, target);
            if self.light[self.idx(seed)] > ceiling {
                failures += 1;
                continue;
            }
            let mut chain = vec![int_point(seed)];
            let (mut cur, mut heading) = (seed, None);
            loop {
                let from = chain.len();
                let budget = if self.o.continuous { max_squiggle.min(self.o.chain_max.saturating_sub(from - 1).max(1)) } else { max_squiggle };
                for _ in 0..budget {
                    let len = self.stroke_length(base, cur);
                    let Some(s) = self.next_stroke(cur, len, heading) else { break };
                    if self.too_bright(&s) || (self.o.continuous && s.score < 0.01) {
                        break;
                    }
                    heading = Some(((s.end.1 - cur.1) as f64).atan2((s.end.0 - cur.0) as f64));
                    chain.push(int_point(s.end));
                    self.erase(&line_pixels(cur, s.end), None);
                    cur = s.end;
                }
                let drawn = chain.len() - from;
                if drawn == 0 {
                    if from == 1 {
                        self.erase(&[int_point(seed)], None);
                    }
                    failures += 1;
                } else if !self.o.continuous {
                    failures = 0;
                    if drawn < min {
                        break;
                    }
                    if !self.ink(&chain, pass.lighten) {
                        failures = 1;
                        break;
                    }
                } else if self.ink(&chain[from - 1..], pass.lighten) {
                    failures = 0;
                    let i = self.idx(cur);
                    if chain.len() - 1 < self.o.chain_max
                        && self.dark.data[i] as f64 > MIN_DARK
                        && self.cover.data[i] < self.o.max_cover
                        && self.pass_segments < target
                        && !self.ctx.cancelled()
                    {
                        continue;
                    }
                } else {
                    failures = 1;
                    chain.truncate(from);
                }
                self.emit(&chain, min);
                break;
            }
        }
    }

    /// Choose a stroke that usually carries on in the current direction.
    fn next_stroke(&mut self, cur: Px, len: i32, heading: Option<f64>) -> Option<Stroke> {
        let Some(prev) = heading else { return self.darkest_line(cur, len, None) };
        let i = self.idx(cur);
        let edge = self.edge.data[i] as f64;
        let gradient = (-self.gx.data[i] as f64).atan2(self.gy.data[i] as f64);
        let toward = |k: f64| k * prev + (1.0 - k) * gradient;
        let aim = if self.rng.random() < self.o.straight_bias * (0.35 + 0.65 * edge) {
            (toward(0.88), STRAIGHT)
        } else if edge > 0.08 && self.rng.random() < 0.3 + 0.5 * edge {
            (toward(0.7), CURVE)
        } else if edge < 0.22 && self.rng.random() < 0.2 + 0.35 * (1.0 - edge) {
            (toward(0.64), AXIAL)
        } else {
            return self.darkest_line(cur, len, None);
        };
        match self.darkest_line(cur, len, Some(aim)) {
            Some(s) if s.score >= 0.01 && !self.too_bright(&s) => Some(s),
            _ => self.darkest_line(cur, len, None),
        }
    }

    /// Hybrid marks: at each seed try a squiggle, long lines, hatches and a circle; keep the best.
    fn hybrid_pass(&mut self, pass: &Pass, target: usize) {
        let (ceiling, max_squiggle, base) = (Self::ceiling(pass), self.max_squiggle(pass), self.base_length(pass));
        let mut failures = 0;
        while self.pass_segments < target && failures < MAX_FAILURES && !self.ctx.cancelled() {
            let seed = self.next_seed(pass, target);
            let i = self.idx(seed);
            if self.light[i] > ceiling {
                failures += 1;
                continue;
            }
            let (dark, edge) = (self.dark.data[i] as f64, self.edge.data[i] as f64);
            let gradient = (-self.gx.data[i] as f64).atan2(self.gy.data[i] as f64);
            let normal = gradient - FRAC_PI_2;
            let [sx, sy] = int_point(seed);
            let (mx, my) = (self.w as f64 - 1.0, self.h as f64 - 1.0);
            let at = |a: f64, d: f64| [(sx + a.cos() * d).clamp(0.0, mx), (sy + a.sin() * d).clamp(0.0, my)];
            let reach = base * (1.4 + dark * 2.2);

            let mut best = (f64::MIN, Vec::new());
            let squiggle = self.trial_squiggle(seed, base, max_squiggle);
            if squiggle.len() >= 2 {
                best = (self.path_score(&squiggle) + 0.03, squiggle);
            }
            let mut marks: Vec<(f64, Polyline)> = Vec::new();
            for a in [gradient, normal, 0.0, FRAC_PI_2] {
                for k in [2.3, 3.6] {
                    marks.push((0.12 * edge, vec![[sx, sy], at(a, reach * k).map(f64::round_ties_even)]));
                }
            }
            for a in [normal + FRAC_PI_4, normal - FRAC_PI_4] {
                marks.push((0.08 * edge, vec![at(a, -reach * 0.9), at(a, reach * 0.9)]));
            }
            if edge < 0.38 {
                let r = base * (0.7 + dark * 1.3);
                marks.push((0.1 * (1.0 - edge), (0..=10).map(|k| at(TAU * k as f64 / 10.0, r)).collect()));
            }
            for (bonus, path) in marks {
                let score = self.path_score(&path) + bonus;
                if score > best.0 {
                    best = (score, path);
                }
            }
            if self.ink(&best.1, pass.lighten) {
                failures = 0;
                self.erase(&best.1, None);
                self.emit(&best.1, 1);
            } else {
                self.erase(&[[sx, sy]], None);
                failures += 1;
            }
        }
    }

    /// Draw a squiggle on the working picture, then put the picture back.
    fn trial_squiggle(&mut self, seed: Px, base: f64, max: usize) -> Polyline {
        let mut undo = Vec::new();
        let mut path = vec![int_point(seed)];
        let mut cur = seed;
        for _ in 0..max {
            let len = self.stroke_length(base, cur);
            let Some(s) = self.darkest_line(cur, len, None) else { break };
            if self.too_bright(&s) || s.score < 0.01 {
                break;
            }
            path.push(int_point(s.end));
            self.erase(&line_pixels(cur, s.end), Some(&mut undo));
            cur = s.end;
        }
        for (i, v) in undo.into_iter().rev() {
            self.light[i] = v;
        }
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_circle_has_every_pixel_once_at_the_right_distance() {
        let c = circle(20);
        assert!(c.len() > 100);
        assert!(c.iter().all(|(x, y)| ((x * x + y * y) as f64).sqrt() - 20.0 < 1.0));
        assert!(c.windows(2).all(|w| w[0] != w[1]));
    }

    #[test]
    fn a_line_joins_both_ends() {
        let l = line_pixels((3, 9), (-4, 2));
        assert_eq!((l[0], l[l.len() - 1], l.len()), ([3.0, 9.0], [-4.0, 2.0], 8));
    }
}
