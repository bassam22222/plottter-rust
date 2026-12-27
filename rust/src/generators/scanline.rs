//! Scanline Halftone: parallel lines that thicken, stroke by stroke, where the picture is dark.

use super::*;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let f = ctx.frame(&grey);
    let page = [f.x1, f.y1, f.x2, f.y2];
    let positive = |k: &str, default: f64, least: f64| Some(ctx.num(k, default)).filter(|v| *v > 0.0).unwrap_or(least);
    let spacing = positive("line_spacing_mm", 2.0, 0.1);
    let pen = positive("pen_width_mm", 0.3, 0.05);
    let interval = positive("sample_interval_mm", 1.0, 0.1);
    let gamma = positive("tone_gamma", 1.5, 0.1);
    let strokes = ctx.int("max_thickness", 4);
    let white = ctx.flag("skip_white", true).then(|| ctx.int("white_threshold", 240) as f64);
    let edge_care = ctx.num("edge_sensitivity", 0.0);
    let to_edge = (edge_care > 0.0).then(|| {
        let edges: Vec<bool> = grey.canny(50.0, 150.0).data.iter().map(|v| *v != 0.0).collect();
        Raster::distance_to(&edges, grey.w, grey.h)
    });

    let (sin, cos) = ctx.num("angle_deg", 0.0).to_radians().sin_cos();
    let (mx, my) = ((f.x1 + f.x2) / 2.0, (f.y1 + f.y2) / 2.0);
    let corners = [(f.x1, f.y1), (f.x2, f.y1), (f.x1, f.y2), (f.x2, f.y2)].map(|(x, y)| (x - mx, y - my));
    let across = corners.map(|(x, y)| -x * sin + y * cos);
    let along = corners.map(|(x, y)| x * cos + y * sin);
    let least = |v: [f64; 4]| v.into_iter().fold(f64::MAX, f64::min);
    let most = |v: [f64; 4]| v.into_iter().fold(f64::MIN, f64::max);
    let (from, to) = (least(along) - spacing, most(along) + spacing);
    let (kx, ky) = (f.iw / f.w, f.ih / f.h);
    let pen_px = pen * (kx + ky) / 2.0;

    let first = (least(across) / spacing).ceil() * spacing;
    let lines: Vec<f64> = std::iter::successors(Some(first), |p| Some(p + spacing)).take_while(|p| *p <= most(across)).collect();
    let draw = |at: &f64| -> Vec<Polyline> {
        let mut out = Vec::new();
        let o = [mx - at * sin, my + at * cos];
        let ends = [from, to].map(|t| [o[0] + t * cos, o[1] + t * sin]);
        let Some([a, b]) = clip(ends[0], ends[1], page).filter(|_| !ctx.cancelled()) else { return out };
        let [start, end] = [a, b].map(|p| (p[0] - o[0]) * cos + (p[1] - o[1]) * sin);
        if (b[0] - a[0]).hypot(b[1] - a[1]) < 1e-4 || end <= start {
            return out;
        }
        let n = (((end - start) / interval).ceil() as usize + 1).max(2);
        let points: Polyline = linspace(start, end, n).map(|t| [o[0] + t * cos, o[1] + t * sin]).collect();
        let samples: Vec<(f64, f64)> = points
            .iter()
            .map(|p| {
                let x = (((p[0] - f.x1) * kx) as usize).min(grey.w - 1);
                let y = (((p[1] - f.y1) * ky) as usize).min(grey.h - 1);
                let light = grey.at(x, y);
                let mut thick = strokes as f64 * (1.0 - (light / 255.0).powf(gamma));
                if let Some(d) = &to_edge {
                    thick += edge_care * (thick.min(d.at(x, y) / pen_px) - thick);
                }
                (light, thick)
            })
            .collect();

        match white {
            None => out.push(vec![a, b]),
            Some(limit) => out.extend(
                points
                    .iter()
                    .zip(&samples)
                    .collect::<Vec<_>>()
                    .split(|(_, s)| s.0 > limit)
                    .filter(|run| run.len() >= 2)
                    .map(|run| run.iter().map(|(p, _)| **p).collect()),
            ),
        }
        for k in 1..=strokes {
            for side in [-1.0, 1.0] {
                let shift = k as f64 * pen * side;
                extra_stroke(&points, &samples, k as f64, [-sin * shift, cos * shift], page, &mut out);
            }
        }
        out
    };
    Ok(ctx.offset(lines.par_iter().flat_map_iter(draw).collect()))
}

/// The stretches of a line that are at least `k` strokes thick, moved sideways by `shift`.
fn extra_stroke(points: &[Point], samples: &[(f64, f64)], k: f64, shift: Point, page: [f64; 4], out: &mut Vec<Polyline>) {
    let mut line: Polyline = Vec::new();
    let mut finish = |line: &mut Polyline| {
        if !line.is_empty() {
            out.push(std::mem::take(line));
        }
    };
    for (p, s) in points.windows(2).zip(samples.windows(2)) {
        let (before, now) = (s[0].1, s[1].1);
        if before < k && now < k {
            continue;
        }
        // Where the thickness passes `k` between the two samples.
        let cross = || if (now - before).abs() > 1e-10 { ((k - before) / (now - before)).clamp(0.0, 1.0) } else { (before >= k) as u8 as f64 };
        let (t0, t1) = (if before < k { cross() } else { 0.0 }, if now < k { cross() } else { 1.0 });
        let at = |t: f64| [0, 1].map(|i| p[0][i] + t * (p[1][i] - p[0][i]) + shift[i]);
        match clip(at(t0), at(t1), page) {
            None => finish(&mut line),
            Some([a, b]) => {
                if line.last().is_none_or(|l| (l[0] - a[0]).abs() >= 1e-4 || (l[1] - a[1]).abs() >= 1e-4) {
                    finish(&mut line);
                    line.push(a);
                }
                line.push(b);
            }
        }
        if now < k {
            finish(&mut line);
        }
    }
    finish(&mut line);
}
