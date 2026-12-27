//! Circular Scribble: one continuous looping line whose loop size follows the image tone.
//! Port of the Python `plottter.circular_scribble` engine.

use std::f64::consts::TAU;

use super::*;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.image.ok_or("Load a source image first.")?.adjusted(
        ctx.num("brightness", 0.0),
        ctx.num("contrast", 0.0),
        ctx.num("blur_radius", 0.0),
        ctx.flag("invert", false),
    );
    let f = ctx.frame(&grey);
    if f.w <= 0.0 || f.h <= 0.0 {
        return Ok(Vec::new());
    }
    let px_per_mm = (f.iw / f.w + f.ih / f.h) / 2.0;
    // A min/max pair in pixels; swapped limits are put back in order.
    let range = |lo: &str, hi: &str, d: (f64, f64), floor_mm: f64, floor_px: f64| {
        let (a, b) = (ctx.num(lo, d.0), ctx.num(hi, d.1));
        let min = (a.min(b).max(floor_mm) * px_per_mm).max(floor_px);
        (min, (a.max(b) * px_per_mm).max(min + floor_px))
    };
    let gamma = ctx.num("tone_gamma", 1.5);
    let tone = Tone {
        grey: &grey,
        spacing: range("min_sample_spacing_mm", "max_sample_spacing_mm", (1.0, 8.0), 0.1, 1.0),
        radius: range("min_radius_mm", "max_radius_mm", (0.5, 5.0), f64::MIN, 0.05),
        speed: range("min_speed", "max_speed", (0.5, 8.0), f64::MIN, 0.05),
        density_gamma: gamma.max(0.05),
        radius_gamma: (gamma * 0.72).max(0.05),
    };
    let sensitivity = ctx.num("edge_sensitivity", 0.7).clamp(0.0, 1.0);
    let seed = ctx.int("seed", 42) as u32;

    let features = Features::new(&grey, ctx.int("edge_low", 50) as f64, ctx.int("edge_high", 150) as f64);
    ctx.report(0.2);
    let flow = features.flow(sensitivity);
    ctx.report(0.5);
    let target = (f.iw * f.ih / (tone.spacing.0.powi(2) * 1.7).max(1.0)).clamp(80.0, 9000.0) as usize;
    let samples = place_samples(ctx, &tone, &features.edge, target, sensitivity, seed);
    if samples.len() < 2 || ctx.cancelled() {
        return Ok(Vec::new());
    }
    ctx.report(0.7);
    let mut centers = nearest_neighbour(&samples, f.iw, f.ih);
    if centers.len() <= 6500 {
        two_opt(&mut centers);
    }
    ctx.report(0.8);
    let mut line = scribble(ctx, &tone, &flow, &centers, seed);
    for _ in 0..2 {
        line = chaikin(&line);
    }
    line.iter_mut().for_each(|p| *p = [f.x1 + p[0] * f.w / f.iw, f.y1 + p[1] * f.h / f.ih]);
    // Same 100k-point pieces as the Python app.
    Ok(ctx.offset(line.chunks(100_000).filter(|c| c.len() >= 2).map(<[Point]>::to_vec).collect()))
}

struct Tone<'a> {
    grey: &'a Raster,
    spacing: (f64, f64),
    radius: (f64, f64),
    speed: (f64, f64),
    density_gamma: f64,
    radius_gamma: f64,
}

impl Tone<'_> {
    fn luminance(&self, x: f64, y: f64) -> f64 {
        let ix = x.round_ties_even().clamp(0.0, self.grey.w as f64 - 1.0) as usize;
        let iy = y.round_ties_even().clamp(0.0, self.grey.h as f64 - 1.0) as usize;
        self.grey.at(ix, iy) / 255.0
    }
}

fn lerp_pow((lo, hi): (f64, f64), lum: f64, gamma: f64) -> f64 {
    lo + lum.clamp(0.0, 1.0).powf(gamma) * (hi - lo)
}

struct Features {
    gx: Raster,
    gy: Raster,
    magnitude: Raster,
    /// Unit vectors along the smoothed structure-tensor orientation.
    tensor: (Raster, Raster),
    edge: Raster,
}

/// Normalise to unit length; pixels with no direction take `fallback`, or stay as they are.
fn normalise(x: &Raster, y: &Raster, fallback: Option<(f32, f32)>) -> (Raster, Raster) {
    let mag = x.zip(y, |a, b| (a * a + b * b).sqrt());
    let unit = |v: &Raster, d: Option<f32>| v.zip(&mag, |v, m| if m > 1e-8 { v / (m + 1e-8) } else { d.unwrap_or(v) });
    (unit(x, fallback.map(|f| f.0)), unit(y, fallback.map(|f| f.1)))
}

impl Features {
    fn new(grey: &Raster, low: f64, high: f64) -> Self {
        let (gx, gy) = grey.map(|v| v / 255.0).sobel(5);
        let mut magnitude = gx.zip(&gy, |a, b| (a * a + b * b).sqrt());
        let peak = magnitude.max();
        if peak > 1e-8 {
            magnitude = magnitude.map(|m| m / peak);
        }
        let (sx, sy) = (gx.blur(2.0), gy.blur(2.0));
        let product = |a: &Raster, b: &Raster| a.zip(b, |a, b| a * b).blur(6.0);
        let (jxx, jxy, jyy) = (product(&sx, &sx), product(&sx, &sy), product(&sy, &sy));
        let angle = jxy.zip(&jxx.zip(&jyy, |a, b| a - b), |xy, d| 0.5 * (2.0 * xy).atan2(d) + std::f32::consts::FRAC_PI_2);
        let edge = grey.canny(low, high).zip(&magnitude, |e, m| (e / 255.0).max(m)).blur(1.1).map(|v| v.clamp(0.0, 1.0));
        Self { gx, gy, magnitude, tensor: (angle.map(f32::cos), angle.map(f32::sin)), edge }
    }

    /// Unit direction field that follows edges where they are strong.
    fn flow(&self, feature_weight: f64) -> (Raster, Raster) {
        const SIGMA: f64 = 5.0;
        let len = self.gx.zip(&self.gy, |a, b| (a * a + b * b).sqrt() + 1e-8);
        let (mut ex, mut ey) = (self.gy.zip(&len, |g, l| -g / l), self.gx.zip(&len, |g, l| g / l));
        let weight = self.magnitude.blur(SIGMA).map(|v| v + 1e-6);
        for _ in 0..5 {
            let smooth = |v: &Raster| v.zip(&self.magnitude, |v, m| v * m).blur(SIGMA).zip(&weight, |v, w| v / w);
            (ex, ey) = normalise(&smooth(&ex), &smooth(&ey), None);
        }
        let (tx, ty) = normalise(&self.tensor.0.blur(SIGMA), &self.tensor.1.blur(SIGMA), Some((1.0, 0.0)));

        let fw = feature_weight as f32;
        let mix = self.edge.map(|e| (fw * e + (1.0 - e) * 0.35).clamp(0.0, 1.0));
        let blend = |a: &Raster, b: &Raster, w: &Raster| {
            a.zip(w, |a, w| w * a).zip(&b.zip(w, |b, w| (1.0 - w) * b), |a, b| a + b)
        };
        let (mut vx, mut vy) = (blend(&ex, &tx, &mix), blend(&ey, &ty, &mix));
        let keep = self.edge.map(|e| 1.0 - (0.25 + 0.65 * (1.0 - e)).clamp(0.0, 1.0));
        for _ in 0..4 {
            let (bx, by) = (blend(&vx, &vx.blur(1.2), &keep), blend(&vy, &vy.blur(1.2), &keep));
            (vx, vy) = normalise(&bx, &by, None);
        }
        normalise(&vx, &vy, Some((1.0, 0.0)))
    }
}

/// Dart throwing weighted by darkness and edges, with tone-dependent spacing.
fn place_samples(ctx: &Ctx, tone: &Tone, edge: &Raster, target: usize, rejection: f64, seed: u32) -> Vec<Point> {
    let (w, h) = (tone.grey.w, tone.grey.h);
    let gamma = tone.density_gamma as f32;
    let importance = tone.grey.zip(edge, |g, e| (0.82 * (1.0 - g / 255.0).powf(gamma).clamp(0.0, 1.0) + 0.18 * e).clamp(0.0, 1.0));
    let total: f64 = importance.data.iter().map(|v| *v as f64).sum();
    if total <= 1e-8 {
        return Vec::new();
    }
    let total = total as f32;
    let mut acc = 0.0;
    let cdf: Vec<f64> = importance.data.iter().map(|v| { acc += (v / total) as f64; acc }).collect();

    let cell = tone.spacing.0 / 2f64.sqrt();
    let (cols, rows) = ((w as f64 / cell) as usize + 1, (h as f64 / cell) as usize + 1);
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); cols * rows];
    let mut rng = PyRandom::new(seed);
    let (mut points, mut radii): (Vec<Point>, Vec<f64>) = Default::default();
    for attempt in 0..target * 55 {
        if points.len() >= target || (attempt % 1024 == 0 && ctx.cancelled()) {
            break;
        }
        let r = rng.uniform(0.0, 1.0);
        let i = cdf.partition_point(|c| *c <= r).min(w * h - 1);
        let x = ((i % w) as f64 + rng.uniform(0.0, 1.0) - 0.5).clamp(0.0, w as f64 - 1.0);
        let y = ((i / w) as f64 + rng.uniform(0.0, 1.0) - 0.5).clamp(0.0, h as f64 - 1.0);
        let lum = tone.luminance(x, y);
        let spacing = lerp_pow(tone.spacing, lum, tone.density_gamma);
        let radius = lerp_pow(tone.radius, lum, tone.radius_gamma) * 0.35;
        if edge.at(x as usize, y as usize) > 0.92 && rng.uniform(0.0, 1.0) < rejection {
            continue;
        }
        let reach = ((spacing.max(radius) + cell) / cell).ceil() as usize;
        let (cx, cy) = ((x / cell) as usize, (y / cell) as usize);
        let collides = (cy.saturating_sub(reach)..=(cy + reach).min(rows - 1)).any(|gy| {
            (cx.saturating_sub(reach)..=(cx + reach).min(cols - 1)).any(|gx| {
                grid[gy * cols + gx].iter().any(|&j| {
                    let q = points[j as usize];
                    let min = spacing.max(radius + radii[j as usize]);
                    (x - q[0]).powi(2) + (y - q[1]).powi(2) < min * min
                })
            })
        });
        if !collides {
            grid[cy * cols + cx].push(points.len() as u32);
            points.push([x, y]);
            radii.push(radius);
        }
    }
    points
}

/// Greedy tour from the first point, searching a grid in growing rings.
fn nearest_neighbour(points: &[Point], w: f64, h: f64) -> Vec<Point> {
    let cell = (w * h / points.len() as f64).sqrt().max(1.0) * 1.5;
    let (cols, rows) = ((w / cell) as isize + 1, (h / cell) as isize + 1);
    let mut grid: Vec<Vec<Point>> = vec![Vec::new(); (cols * rows) as usize];
    let at = |p: Point| ((p[0] / cell) as isize, (p[1] / cell) as isize);
    for p in &points[1..] {
        let (x, y) = at(*p);
        grid[(y * cols + x) as usize].push(*p);
    }
    let mut out = vec![points[0]];
    let mut cur = points[0];
    while out.len() < points.len() {
        let (cx, cy) = at(cur);
        let mut best = (f64::MAX, 0, 0);
        for ring in 0..cols.max(rows) {
            // Anything in this ring or beyond is at least (ring - 1) whole cells away.
            if best.0 <= ((ring - 1).max(0) as f64 * cell).powi(2) {
                break;
            }
            for y in (cy - ring).max(0)..=(cy + ring).min(rows - 1) {
                let step = if (y - cy).abs() == ring { 1 } else { (2 * ring).max(1) };
                for x in (cx - ring..=cx + ring).step_by(step as usize).filter(|x| (0..cols).contains(x)) {
                    let c = (y * cols + x) as usize;
                    for (k, p) in grid[c].iter().enumerate() {
                        let d = (p[0] - cur[0]).powi(2) + (p[1] - cur[1]).powi(2);
                        if d < best.0 {
                            best = (d, c, k);
                        }
                    }
                }
            }
        }
        cur = grid[best.1].swap_remove(best.2);
        out.push(cur);
    }
    out
}

/// The Python app's strided, windowed 2-opt with a small penalty for sharp turns.
fn two_opt(path: &mut [Point]) {
    let n = path.len();
    if n < 5 {
        return;
    }
    let dist = |a: Point, b: Point| (a[0] - b[0]).hypot(a[1] - b[1]);
    let turn = |a: Point, b: Point, c: Point| {
        let (nu, nv) = (dist(a, b), dist(b, c));
        if nu < 1e-8 || nv < 1e-8 {
            return 0.0;
        }
        let dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]);
        0.12 * (1.0 - (dot / (nu * nv)).clamp(-1.0, 1.0))
    };
    let stride = (n / 900).max(1);
    for _ in 0..3 {
        let mut improved = false;
        for i in (1..n - 3).step_by(stride) {
            // `b` is deliberately not refreshed after a swap: the original works that way.
            let (a, b) = (path[i - 1], path[i]);
            for j in (i + 2..(n - 1).min(i + 220)).step_by(stride) {
                let (c, d) = (path[j], path[j + 1]);
                if dist(a, c) + dist(b, d) + turn(a, c, d) < dist(a, b) + dist(c, d) {
                    path[i..=j].reverse();
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// Walk the tour drawing ellipses that lean along the flow field.
fn scribble(ctx: &Ctx, tone: &Tone, flow: &(Raster, Raster), centers: &[Point], seed: u32) -> Polyline {
    let strength = ctx.num("orientation_strength", 0.3).clamp(0.0, 1.0);
    let (noise, jitter) = (0.08 + 0.12 * strength, 0.08 + 0.08 * strength);
    let skip = ctx.flag("skip_background", false);
    let step = ctx.num("angle_step_deg", 20.0).max(1.0).to_radians();
    let mut rng = PyRandom::new(seed ^ 1544665886);
    let mut theta = rng.uniform(0.0, 1.0) * TAU;
    let mut out = Vec::new();
    for leg in centers.windows(2) {
        let ([x0, y0], [x1, y1]) = (leg[0], leg[1]);
        let (dx, dy) = (x1 - x0, y1 - y0);
        let len = dx.hypot(dy);
        if len <= 1e-8 || ctx.cancelled() {
            continue;
        }
        let mut t = 0.0;
        while t < 1.0 {
            let (cx, cy) = (x0 + dx * t, y0 + dy * t);
            let lum = tone.luminance(cx, cy);
            if skip && lum >= 0.985 {
                t += (tone.speed.1 * 2.0).max(1.0) / len;
                continue;
            }
            let radius = lerp_pow(tone.radius, lum, tone.radius_gamma);
            let speed = lerp_pow(tone.speed, lum, tone.density_gamma);
            let (fx, fy) = (flow.0.sample(cx, cy), flow.1.sample(cx, cy));
            let m = fx.hypot(fy);
            let (fx, fy) = if m <= 1e-8 { (1.0, 0.0) } else { (fx / m, fy / m) };
            let ox = (1.0 - strength) * dx / len + strength * fx;
            let oy = (1.0 - strength) * dy / len + strength * fy;
            let m = ox.hypot(oy);
            let (ox, oy) = if m <= 1e-8 { (1.0, 0.0) } else { (ox / m, oy / m) };
            let wobble = 1.0 + rng.uniform(-jitter, jitter);
            let major = radius * wobble;
            let minor = radius * (1.0 - 0.22 * strength) * (2.0 - wobble);
            let (s, c) = (theta + rng.uniform(-1.0, 1.0) * noise).sin_cos();
            out.push([cx + ox * major * c - oy * minor * s, cy + oy * major * c + ox * minor * s]);
            theta += step * (0.82 + 0.36 * (1.0 - lum));
            t += speed.max(0.05) / len;
        }
    }
    out
}

/// Corner cutting that keeps both end points.
pub fn chaikin(line: &Polyline) -> Polyline {
    if line.len() < 3 {
        return line.clone();
    }
    let mut out = Vec::with_capacity(line.len() * 2);
    out.push(line[0]);
    for w in line.windows(2) {
        let mix = |k: f64| std::array::from_fn(|i| (1.0 - k) * w[0][i] + k * w[1][i]);
        out.extend([mix(0.25), mix(0.75)]);
    }
    out.push(line[line.len() - 1]);
    out
}
