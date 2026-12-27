//! Calligraphy: parallel lines along a path, spread as wide as a broad nib would draw it.

use std::f64::consts::{FRAC_PI_2, TAU};

use super::{Ctx, linspace, text};
use crate::model::{Point, Polyline};

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (w, h, cx, cy) = (x2 - x1, y2 - y1, (x1 + x2) / 2.0, (y1 + y2) / 2.0);
    let round = |r: f64, a: f64| [cx + r * a.cos(), cy + r * a.sin()];
    let turn = |n: usize| (0..=n).map(move |k| TAU * k as f64 / n as f64);
    let lines: Vec<Polyline> = match ctx.text("path_source", "Circle") {
        "Text" => {
            let mut lines = {
                // Across the nib, where it draws its widest.
                let nib = ctx.num("pen_angle_deg", 45.0).to_radians();
                text::stroked(ctx, ctx.num("font_size_mm", 30.0), text::Dots::Strokes(nib + FRAC_PI_2))
            };
            let (dx, dy) = (cx + ctx.num("x_offset_mm", 0.0), cy + ctx.num("y_offset_mm", 0.0));
            lines.iter_mut().flatten().for_each(|p| *p = [p[0] + dx, p[1] + dy]);
            lines
        }
        "Circle" => vec![turn(256).map(|a| round(w.min(h) * 0.35, a)).collect()],
        "Spiral" => {
            let (inner, outer) = (w.min(h) * 0.04, w.min(h) * 0.38);
            vec![linspace(0.0, 1.0, 512).map(|t| round(inner + (outer - inner) * t, 4.0 * TAU * t)).collect()]
        }
        "Wave" => vec![linspace(0.0, 1.0, 300).map(|t| [x1 + w * t, cy + h * 0.15 * (TAU * 3.0 * t).sin()]).collect()],
        _ => {
            let eight = |a: f64| {
                let (s, c) = a.sin_cos();
                [cx + w * 0.25 * c / (1.0 + s * s), cy + h * 0.2 * s * c / (1.0 + s * s)]
            };
            vec![turn(256).map(eight).collect()]
        }
    };
    let n = ctx.int("num_parallel_lines", 6).clamp(1, 20);
    let mut out = Vec::new();
    for line in &lines {
        let widths = widths(ctx, line);
        let across = normals(line);
        for i in 0..n {
            let t = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 - 0.5 };
            let moved = line.iter().zip(&across).zip(&widths).map(|((p, d), w)| [p[0] + d[0] * t * w, p[1] + d[1] * t * w]);
            out.extend(unbroken(moved.collect()));
        }
    }
    Ok(out)
}

/// Direction of the path at each point, from its neighbours.
fn directions(line: &[Point]) -> impl Iterator<Item = Point> {
    (0..line.len()).map(|i| {
        let (a, b) = (line[i.saturating_sub(1)], line[(i + 1).min(line.len() - 1)]);
        [b[0] - a[0], b[1] - a[1]]
    })
}

fn normals(line: &[Point]) -> Vec<Point> {
    let mut last = [0.0, -1.0];
    let normal = |[dx, dy]: Point| {
        let length = dx.hypot(dy);
        if length >= 1e-10 {
            last = [dy / length, -dx / length];
        }
        last
    };
    directions(line).map(normal).collect()
}

fn widths(ctx: &Ctx, line: &[Point]) -> Vec<f64> {
    if ctx.text("width_mode", "Calligraphic") == "Constant" {
        return vec![ctx.num("stroke_width_mm", 4.0); line.len()];
    }
    let least = ctx.num("min_width_mm", 0.5);
    let most = ctx.num("max_width_mm", 5.0).max(least);
    let nib = ctx.num("pen_angle_deg", 45.0).to_radians();
    let mut last = least;
    let raw = directions(line).map(|[dx, dy]| {
        if dx.hypot(dy) >= 1e-10 {
            last = least + (most - least) * (dy.atan2(dx) - nib).sin().abs();
        }
        last
    });
    let mut widths = smooth(raw.collect());
    widths.iter_mut().for_each(|w| *w = w.clamp(least, most));

    let speed = ctx.num("speed_influence", 0.0).clamp(0.0, 1.0);
    if speed > 0.0 {
        let steps: Vec<f64> = line.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).collect();
        let speeds: Vec<f64> = (0..line.len()).map(|i| (steps[i.saturating_sub(1)] + steps[i.min(steps.len() - 1)]) / 2.0).collect();
        let top = speeds.iter().copied().fold(0.0, f64::max);
        for (w, s) in widths.iter_mut().zip(speeds) {
            let slow = if top < 1e-10 { 0.0 } else { 1.0 - s / top };
            *w = *w * (1.0 - speed) + (least + (most - least) * slow) * speed;
        }
    }
    widths
}

/// Gaussian of 3 points, mirrored at the ends without repeating the end point.
fn smooth(v: Vec<f64>) -> Vec<f64> {
    let n = v.len() as isize;
    if n < 3 {
        return v;
    }
    let radius = 9.min(n - 1);
    let kernel: Vec<f64> = (-radius..=radius).map(|x| (-0.5 * (x as f64 / 3.0).powi(2)).exp()).collect();
    let total: f64 = kernel.iter().sum();
    let at = |i: isize| v[(if i < 0 { -i } else if i >= n { 2 * (n - 1) - i } else { i }) as usize];
    (0..n).map(|i| kernel.iter().zip(i - radius..).map(|(k, j)| k * at(j)).sum::<f64>() / total).collect()
}

/// Cut a line where it jumps, which offset lines do in tight bends.
fn unbroken(line: Polyline) -> Vec<Polyline> {
    let steps: Vec<f64> = line.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).collect();
    let mut sorted = steps.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let limit = if median > 1e-10 { 3.0 * median } else { f64::INFINITY };
    let mut out = vec![vec![line[0]]];
    for (p, step) in line[1..].iter().zip(steps) {
        if step > limit {
            out.push(Vec::new());
        }
        out.last_mut().expect("never empty").push(*p);
    }
    out.retain(|l| l.len() >= 2);
    if out.is_empty() { vec![line] } else { out }
}
