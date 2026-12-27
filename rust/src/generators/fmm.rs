//! Travel-time drawings: a wave spreads from one point, faster through bright pixels.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::contour_lines::{closed_path, pixel_tolerance};
use super::*;
use crate::contour;

/// Travel time per pixel, and the pixel it starts from.
struct Field {
    t: Vec<f64>,
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
    min: f64,
    max: f64,
}

pub fn run(ctx: &Ctx, img: &Raster, f: &Frame) -> Vec<Polyline> {
    let field = Field::new(ctx, img);
    ctx.report(0.4);
    if ctx.cancelled() || field.max <= field.min {
        return Vec::new();
    }
    match ctx.text("fmm_render_mode", "Contours") {
        "Displacement" => displacement(ctx, &field, f),
        "Wave" => wave(ctx, &field, f),
        "Radial" => radial(ctx, &field, f),
        _ => contours(ctx, &field, f),
    }
}

impl Field {
    fn new(ctx: &Ctx, img: &Raster) -> Self {
        let (w, h) = (img.w, img.h);
        let (gamma, floor) = (ctx.num("fmm_gamma", 1.0), ctx.num("fmm_speed_floor", 0.01));
        let speed: Vec<f64> = img.data.iter().map(|v| (*v as f64 / 255.0).powf(gamma).max(floor)).collect();
        let (sx, sy) = if ctx.text("fmm_source_point", "Center") == "Center" {
            (w / 2, h / 2)
        } else {
            let place = |k, n: usize| (ctx.num(k, 50.0) / 100.0 * (n - 1) as f64).clamp(0.0, (n - 1) as f64) as usize;
            (place("fmm_source_x_pct", w), place("fmm_source_y_pct", h))
        };
        let mut t = travel_time(&speed, w, h, sx, sy);
        // The last hundredth of a percent is cut off, so one slow pocket cannot stretch the range.
        let mut sorted = t.clone();
        let at = 0.9999 * (t.len() - 1) as f64;
        let (_, a, rest) = sorted.select_nth_unstable_by(at as usize, f64::total_cmp);
        let b = rest.iter().copied().fold(f64::MAX, f64::min);
        let max = if rest.is_empty() { *a } else { *a + (b - *a) * at.fract() };
        t.iter_mut().for_each(|v| *v = v.min(max));
        let min = t.iter().copied().fold(f64::MAX, f64::min);
        Self { t, w, h, sx, sy, min, max }
    }

    fn gradient(&self) -> (Vec<f64>, Vec<f64>) {
        let slope = |i: usize, k: usize, n: usize, step: usize| match k {
            _ if n < 2 => 0.0,
            0 => self.t[i + step] - self.t[i],
            _ if k == n - 1 => self.t[i] - self.t[i - step],
            _ => (self.t[i + step] - self.t[i - step]) / 2.0,
        };
        let w = self.w;
        let n = self.t.len();
        ((0..n).map(|i| slope(i, i % w, w, 1)).collect(), (0..n).map(|i| slope(i, i / w, self.h, w)).collect())
    }

    /// Bilinear value of `data` at a position inside the image.
    fn sample(&self, data: &[f64], x: f64, y: f64) -> f64 {
        let (x0, y0) = ((x as usize).min(self.w - 1), (y as usize).min(self.h - 1));
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x.fract(), y.fract());
        let at = |x: usize, y: usize| data[y * self.w + x];
        at(x0, y0) * (1.0 - fx) * (1.0 - fy) + at(x1, y0) * fx * (1.0 - fy) + at(x0, y1) * (1.0 - fx) * fy + at(x1, y1) * fx * fy
    }
}

/// Second-order fast marching, step for step like the `skfmm` package the Python app uses.
fn travel_time(speed: &[f64], w: usize, h: usize, sx: usize, sy: usize) -> Vec<f64> {
    #[derive(PartialEq, PartialOrd)]
    struct Time(f64);
    impl Eq for Time {}
    impl Ord for Time {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&o.0)
        }
    }

    let source = sy * w + sx;
    let mut t = vec![f64::INFINITY; w * h];
    let mut done = vec![false; w * h];
    let step = |i: usize, (dx, dy): (isize, isize)| {
        let (x, y) = ((i % w) as isize + dx, (i / w) as isize + dy);
        (x >= 0 && y >= 0 && x < w as isize && y < h as isize).then(|| y as usize * w + x as usize)
    };
    const SIDES: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];

    let arrival = |t: &[f64], done: &[bool], i: usize| {
        // Per axis: the earlier neighbour, as the terms of a quadratic equation.
        let mut terms: Vec<(f64, [f64; 3])> = Vec::with_capacity(2);
        for axis in SIDES.chunks(2) {
            let (mut first, mut second) = (f64::INFINITY, f64::INFINITY);
            for &(dx, dy) in axis {
                let Some(n) = step(i, (dx, dy)).filter(|n| done[*n] && t[*n] < first) else { continue };
                first = t[n];
                if let Some(n2) = step(i, (2 * dx, 2 * dy)).filter(|n2| done[*n2] && t[*n2] <= first) {
                    // skfmm treats the source as lying on the far side of the starting line.
                    second = if n == source || n2 == source { -t[n2] } else { t[n2] };
                }
            }
            if second.is_finite() {
                let v = (4.0 * first - second) / 3.0;
                terms.push((first, [2.25, -4.5 * v, 2.25 * v * v]));
            } else if first.is_finite() {
                terms.push((first, [1.0, -2.0 * first, first * first]));
            }
        }
        loop {
            let [a, b, c] = std::array::from_fn(|k| terms.iter().map(|v| v.1[k]).sum::<f64>());
            let d = b * b - 4.0 * a * (c - 1.0 / (speed[i] * speed[i]));
            if d >= 0.0 {
                return (-b + d.sqrt()) / (2.0 * a);
            }
            // No solution from both axes together: use the earlier one alone.
            terms.sort_by(|a, b| a.0.total_cmp(&b.0));
            terms.pop();
        }
    };

    t[source] = 0.125f64.sqrt() / speed[source];
    done[source] = true;
    for i in SIDES.iter().filter_map(|s| step(source, *s)) {
        t[i] = 0.5 / speed[i];
        done[i] = true;
    }
    let mut heap = BinaryHeap::new();
    for i in 0..w * h {
        if !done[i] && SIDES.iter().any(|s| step(i, *s).is_some_and(|n| done[n])) {
            t[i] = arrival(&t, &done, i);
            heap.push(Reverse((Time(t[i]), i)));
        }
    }
    while let Some(Reverse((Time(v), i))) = heap.pop() {
        if done[i] || v != t[i] {
            continue;
        }
        done[i] = true;
        for (dx, dy) in SIDES {
            let Some(n) = step(i, (dx, dy)) else { continue };
            let target = if done[n] { step(i, (2 * dx, 2 * dy)).filter(|n| !done[*n] && t[*n].is_finite()) } else { Some(n) };
            if let Some(n) = target {
                t[n] = arrival(&t, &done, n);
                heap.push(Reverse((Time(t[n]), n)));
            }
        }
    }
    t
}

fn contours(ctx: &Ctx, field: &Field, f: &Frame) -> Vec<Polyline> {
    let (min, range) = (field.min, field.max - field.min);
    let n = ctx.int("fmm_num_contours", 20).max(2) as usize;
    let levels: Vec<f64> = match ctx.text("fmm_contour_spacing", "Linear") {
        "Logarithmic" => linspace((min + range * 0.001).max(1e-9).log10(), field.max.log10(), n).map(|v| 10f64.powf(v)).collect(),
        "Quadratic" => linspace(0.0, 1.0, n).map(|t| min + range * t * t).collect(),
        _ => linspace(min, field.max, n + 2).skip(1).take(n).collect(),
    };
    // The field is traced as an 8-bit picture, so levels closer than one grey step coincide.
    let grey = |v: f64| ((v - min) / range * 253.0 + 1.0).clamp(1.0, 254.0) as u8;
    let picture: Vec<u8> = field.t.iter().map(|v| grey(*v)).collect();
    let mut levels: Vec<u8> = levels.iter().map(|v| grey(*v).min(253)).collect();
    levels.dedup();
    let px_per_mm = (f.iw / f.w + f.ih / f.h) / 2.0;
    let min_mm = ctx.num("fmm_min_contour_length_mm", 2.0);
    let min_len = ((min_mm * px_per_mm) as usize).max(3);
    let tolerance = pixel_tolerance(ctx.num("simplify_mm", 0.3), px_per_mm, 1.0);
    let smooth = ctx.int("smooth_iterations", 0);
    levels
        .par_iter()
        .flat_map(|level| {
            let mask: Vec<bool> = picture.iter().map(|v| v > level).collect();
            let found = if ctx.cancelled() { Vec::new() } else { contour::find_contours(&mask, field.w, field.h) };
            let long = |c: &&Vec<contour::Pixel>| {
                // Measured without the closing side, before smoothing.
                let p = closed_path(c, f, tolerance, 0);
                p.len() > 2 && p[..p.len() - 1].windows(2).map(|s| (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1])).sum::<f64>() >= min_mm
            };
            found.iter().filter(|c| c.len() >= min_len).filter(long).map(|c| closed_path(c, f, tolerance, smooth)).collect::<Vec<_>>()
        })
        .collect()
}

/// Parallel lines pushed sideways by the travel time.
fn displacement(ctx: &Ctx, field: &Field, f: &Frame) -> Vec<Polyline> {
    let n = ctx.int("fmm_num_lines", 100).max(1) as usize;
    let push = ctx.num("fmm_displacement_mm", 5.0);
    let (sin, cos) = ctx.num("fmm_line_angle", 0.0).to_radians().sin_cos();
    let (cx, cy) = ((f.x1 + f.x2) / 2.0, (f.y1 + f.y2) / 2.0);
    let along = (f.w * cos.abs() + f.h * sin.abs()) / 2.0;
    let across = (f.w * sin.abs() + f.h * cos.abs()) / 2.0;
    let samples = (field.w * 2).max(100);
    (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.5 };
            let q = -across + t * 2.0 * across;
            let (bx, by) = (cx - q * sin, cy + q * cos);
            let mut lines = vec![Vec::new()];
            for j in 0..if ctx.cancelled() { 0 } else { samples } {
                let s = -along + j as f64 / (samples - 1) as f64 * 2.0 * along;
                let (x, y) = (bx + s * cos, by + s * sin);
                let (px, py) = ((x - f.x1) / f.w * f.iw, (y - f.y1) / f.h * f.ih);
                if px < 0.0 || px >= f.iw || py < 0.0 || py >= f.ih {
                    lines.push(Vec::new());
                    continue;
                }
                let d = (field.sample(&field.t, px, py) - field.min) / (field.max - field.min) * push;
                lines.last_mut().expect("never empty").push([x - d * sin, y + d * cos]);
            }
            lines.retain(|l| l.len() >= 2);
            lines
        })
        .collect()
}

/// Horizontal sine waves, taller where the travel time changes quickly.
fn wave(ctx: &Ctx, field: &Field, f: &Frame) -> Vec<Polyline> {
    let (gx, gy) = field.gradient();
    let mut steep: Vec<f64> = gx.iter().zip(&gy).map(|(x, y)| (x * x + y * y).sqrt()).collect();
    let top = steep.iter().copied().fold(0.0, f64::max);
    if top > 0.0 {
        steep.iter_mut().for_each(|v| *v /= top);
    }
    let (amplitude, frequency) = (ctx.num("fmm_amplitude_mm", 3.0), ctx.num("fmm_frequency", 10.0));
    let variation = ctx.num("fmm_displacement_variation", 0.0);
    let mut rng = Pcg64::new(ctx.int("seed", 0) as u64);
    let rows: Vec<(f64, f64)> = wave_rows(ctx, &steep, field.w, f)
        .into_iter()
        .map(|y| (y, if variation > 0.0 { (1.0 + variation * rng.uniform(-1.0, 1.0)).clamp(0.1, 2.0) } else { 1.0 }))
        .collect();
    let samples = (field.w * 2).max(100);
    rows.par_iter()
        .filter(|_| !ctx.cancelled())
        .map(|(y, scale)| {
            let py = ((y - f.y1) / f.h).clamp(0.0, 1.0) * f.ih;
            (0..samples)
                .map(|j| {
                    let s = j as f64 / (samples - 1) as f64;
                    let tall = amplitude * field.sample(&steep, s * f.iw, py) * scale;
                    [f.x1 + s * f.w, y + tall * (TAU * frequency * s).sin()]
                })
                .collect()
        })
        .collect()
}

fn wave_rows(ctx: &Ctx, steep: &[f64], w: usize, f: &Frame) -> Vec<f64> {
    let mode = ctx.text("fmm_line_spacing", "Uniform");
    if mode == "Uniform" {
        let n = ctx.int("fmm_num_lines", 100).max(1);
        return (0..n).map(|i| f.y1 + (i as f64 + 0.5) / n as f64 * f.h).collect();
    }
    let profile: Vec<f64> = steep.chunks(w).map(|r| r.iter().sum::<f64>() / w as f64).collect();
    let (lo, hi) = (ctx.num("fmm_min_spacing_mm", 0.5).max(0.05), ctx.num("fmm_max_spacing_mm", 5.0));
    let gap = |y: f64| {
        let p = ((y - f.y1) / f.h * f.ih).clamp(0.0, f.ih - 1.0);
        let (a, b) = (p as usize, (p as usize + 1).min(profile.len() - 1));
        let v = profile[a] * (1.0 - p.fract()) + profile[b] * p.fract();
        (lo + (1.0 - v).clamp(0.0, 1.0) * (hi - lo)).max(lo)
    };
    let (size, inner) = if mode == "Adaptive" { (1, 0.0) } else { (ctx.int("fmm_group_size", 3).max(1), ctx.num("fmm_group_intra_spacing_mm", 0.5)) };
    let mut rows = Vec::new();
    let mut y = f.y1;
    while y <= f.y2 {
        rows.extend((0..size).map(|j| y + j as f64 * inner).filter(|y| *y <= f.y2));
        y += (size - 1) as f64 * inner + if mode == "Grouped" { ctx.num("fmm_group_gap_mm", 4.0).max(0.05) } else { gap(y) };
    }
    rows
}

/// Rays from the source that always climb towards later arrival times.
fn radial(ctx: &Ctx, field: &Field, f: &Frame) -> Vec<Polyline> {
    let (gx, gy) = field.gradient();
    let n = ctx.int("fmm_num_radials", 120).max(1) as usize;
    let step = (ctx.num("fmm_step_size_mm", 0.5) * f.iw / f.w).max(0.1);
    let (ox, oy) = if ctx.text("fmm_source_point", "Center") == "Custom" {
        // A custom source may lie outside the picture; the rays still start there.
        (ctx.num("fmm_source_x_pct", 50.0) / 100.0 * (f.iw - 1.0), ctx.num("fmm_source_y_pct", 50.0) / 100.0 * (f.ih - 1.0))
    } else {
        (field.sx as f64, field.sy as f64)
    };
    let far = [(0.0, 0.0), (f.iw, 0.0), (0.0, f.ih), (f.iw, f.ih)].iter().fold(0f64, |m, (x, y)| m.max((ox - x).hypot(oy - y)));
    let max_steps = (((far + f.iw.hypot(f.ih)) / step) as usize + 10).min(20000);
    (0..n)
        .into_par_iter()
        .map(|i| {
            let (mut uy, mut ux) = (TAU * i as f64 / n as f64).sin_cos();
            let (mut x, mut y) = (ox + 0.5 * ux, oy + 0.5 * uy);
            let mut line = Vec::new();
            for _ in 0..if ctx.cancelled() { 0 } else { max_steps } {
                if x >= 0.0 && x < f.iw && y >= 0.0 && y < f.ih {
                    line.push(f.mm(x, y));
                    let (vx, vy) = (field.sample(&gx, x, y), field.sample(&gy, x, y));
                    let len = (vx * vx + vy * vy).sqrt();
                    if len < 1e-6 || vx * ux + vy * uy < 0.0 {
                        // Flat or turning back: head straight away from the source.
                        let (dx, dy) = (x - ox, y - oy);
                        let d = (dx * dx + dy * dy).sqrt();
                        if d < 1e-6 {
                            break;
                        }
                        (ux, uy) = (dx / d, dy / d);
                    } else {
                        (ux, uy) = (vx / len, vy / len);
                    }
                } else if !line.is_empty() {
                    break;
                }
                x += ux * step;
                y += uy * step;
            }
            line
        })
        .filter(|l| l.len() >= 2)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_speed_gives_plain_distance() {
        let t = travel_time(&[0.5; 61 * 61], 61, 61, 30, 30);
        for (x, y) in [(60, 30), (30, 2), (55, 55), (10, 40)] {
            let d = (x as f64 - 30.0).hypot(y as f64 - 30.0) * 2.0;
            assert!((t[y * 61 + x] - d).abs() < 0.02 * d + 0.5, "{x},{y}: {} {d}", t[y * 61 + x]);
        }
    }
}
