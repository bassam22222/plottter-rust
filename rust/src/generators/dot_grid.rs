//! Dot Grid: rows of small shapes whose size, turn and place follow Perlin noise.

use super::*;
use crate::noise::perlin;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let (cols, rows) = (ctx.int("grid_cols", 20), ctx.int("grid_rows", 20));
    let shape = ctx.text("dot_shape", "Circle");
    let (base, spacing) = (ctx.num("base_size_mm", 3.0), ctx.num("spacing_mm", 5.0));
    let (scale, strength) = (ctx.num("noise_scale", 0.1), ctx.num("noise_strength", 0.5));
    let (min, max) = (ctx.num("min_size_mm", 0.5), ctx.num("max_size_mm", 8.0));
    let (turn, jitter) = (ctx.num("rotation_noise", 0.0).to_radians(), ctx.num("jitter_mm", 0.0));
    let pen = Some(ctx.num("pen_width_mm", 0.3)).filter(|p| ctx.flag("filled", false) && *p > 0.0);
    let seed = ctx.int("noise_seed", 42) as usize;
    let pull = ctx.num("convergence", 0.0);
    let slopes = ctx.image.filter(|_| pull > 0.0).map(|img| (img, img.sobel(3)));

    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let left = x1 + (x2 - x1 - (cols - 1) as f64 * spacing) / 2.0;
    let top = y1 + (y2 - y1 - (rows - 1) as f64 * spacing) / 2.0;
    let mut out = Vec::new();
    for (row, col) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r as f64, c as f64))) {
        let noise = |shift: f64| perlin(col * scale + shift, row * scale + shift, seed);
        let r = if strength > 0.0 { base * (1.0 + noise(0.0) * strength) } else { base };
        if r < min {
            continue;
        }
        let mut r = r.min(max);
        let (sin, cos) = if turn > 0.0 { (noise(100.0) * turn).sin_cos() } else { (0.0, 1.0) };
        let mut c = [left + col * spacing, top + row * spacing];
        if jitter > 0.0 {
            c = [c[0] + noise(200.0) * jitter, c[1] + noise(300.0) * jitter];
        }
        if let Some((img, (gx, gy))) = &slopes {
            let pixel = |t: f64, n: usize| (t * n as f64).round_ties_even().clamp(0.0, (n - 1) as f64) as usize;
            let (px, py) = (pixel((c[0] - x1) / (x2 - x1), img.w), pixel((c[1] - y1) / (y2 - y1), img.h));
            let (gx, gy) = (gx.at(px, py), gy.at(px, py));
            let steep = gx.hypot(gy);
            if steep > 1e-6 {
                let step = pull * spacing * (1.0 - img.at(px, py) / 255.0);
                c = [c[0] - gx / steep * step, c[1] - gy / steep * step];
            }
            c = [c[0].clamp(x1, x2), c[1].clamp(y1, y2)];
        }
        while r > 0.0 {
            let place = |p: Point| [p[0] * cos - p[1] * sin + c[0], p[0] * sin + p[1] * cos + c[1]];
            out.extend(outline(shape, r).into_iter().map(|l| l.into_iter().map(place).collect::<Polyline>()));
            let Some(pen) = pen else { break };
            r -= pen;
        }
    }
    Ok(ctx.offset(out))
}

/// A shape of radius `r` around the origin.
fn outline(shape: &str, r: f64) -> Vec<Polyline> {
    let ring = |n: usize, turn: f64, inner: f64| -> Polyline {
        (0..=n)
            .map(|i| {
                let (s, c) = (TAU * i as f64 / n as f64 - turn).sin_cos();
                let r = if i % 2 == 0 { r } else { inner };
                [r * c, r * s]
            })
            .collect()
    };
    match shape {
        "Square" => vec![vec![[-r, -r], [r, -r], [r, r], [-r, r], [-r, -r]]],
        "Diamond" => vec![vec![[0.0, -r], [r, 0.0], [0.0, r], [-r, 0.0], [0.0, -r]]],
        "Cross" => vec![vec![[-r, 0.0], [r, 0.0]], vec![[0.0, -r], [0.0, r]]],
        "Star" => vec![ring(10, PI / 2.0, r * 0.4)],
        "Hexagon" => vec![ring(6, PI / 6.0, r)],
        _ => vec![ring(16, 0.0, r)],
    }
}
