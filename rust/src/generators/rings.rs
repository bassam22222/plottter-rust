//! Concentric Rings: circles or polygons around one centre, bent by Perlin noise.

use super::*;
use crate::noise::perlin;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let count = ctx.int("ring_count", 30);
    let gap = ctx.num("ring_spacing_mm", 2.0);
    let sides = match ctx.text("ring_shape", "Circle") {
        "Triangle" => Some(3),
        "Square" => Some(4),
        "Pentagon" => Some(5),
        "Hexagon" => Some(6),
        "Octagon" => Some(8),
        _ => None,
    };
    let points = sides.unwrap_or(ctx.int("points_per_ring", 64).max(1));
    let first = if sides.is_some() { -PI / 2.0 } else { 0.0 };
    let seed = ctx.int("noise_seed", 42).rem_euclid(256) as usize;
    let (scale, drift) = (ctx.num("noise_scale", 0.05), ctx.num("noise_evolution", 0.1));
    let (bend, growth) = (ctx.num("noise_amplitude_mm", 0.0), ctx.text("amplitude_growth", "Linear"));
    let uneven = ctx.num("thickness_noise", 0.0);
    let holes = ctx.num("ring_gap_chance", 0.0);
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let centre = [(x1 + x2) / 2.0 + ctx.num("center_x_mm", 0.0), (y1 + y2) / 2.0 + ctx.num("center_y_mm", 0.0)];
    let at = |r: f64, angle: f64| [centre[0] + r * angle.cos(), centre[1] + r * angle.sin()];

    // Ring number and radius before bending.
    let rings: Vec<(f64, f64)> = (1..=count)
        .map(|i| i as f64)
        .map(|i| (i, i * gap + if uneven > 0.0 { perlin(i * 0.3, 0.0, seed + 1) * gap * uneven } else { 0.0 }))
        .filter(|(_, r)| *r > 0.0)
        .collect();
    // Radius of a ring at `turn`, the fraction of the way around.
    let bent = |(i, r): (f64, f64), turn: f64| {
        let part = i / count as f64;
        let bend = match growth {
            "Constant" => bend,
            "Exponential" => bend * part * part,
            _ => bend * part,
        };
        if bend > 0.0 { (r + perlin(turn * scale * 10.0, i * drift, seed) * bend).max(0.0) } else { r }
    };

    let mut out = Vec::new();
    for ring in &rings {
        let line: Polyline = (0..=points)
            .map(|k| first + TAU * k as f64 / points as f64)
            .map(|angle| at(bent(*ring, (angle - first) / TAU), angle))
            .collect();
        if holes <= 0.0 {
            out.push(line);
            continue;
        }
        let mut arc: Polyline = Vec::new();
        for (k, ends) in line.windows(2).enumerate() {
            let middle = TAU * (k as f64 + 0.5) / points as f64;
            if perlin(middle * 5.0, ring.0 * 0.5, seed + 2) > 1.0 - holes * 2.0 {
                out.push(std::mem::take(&mut arc));
            } else {
                if arc.is_empty() {
                    arc.push(ends[0]);
                }
                arc.push(ends[1]);
            }
        }
        out.push(arc);
    }
    if ctx.flag("radial_lines", false) {
        let spokes = ctx.int("radial_line_count", 8);
        for angle in (0..spokes).map(|k| TAU * k as f64 / spokes as f64) {
            let line = rings.iter().map(|ring| at(bent(*ring, angle / TAU), angle));
            out.push(std::iter::once(centre).chain(line).collect());
        }
    }
    out.retain(|l| l.len() >= 2);
    Ok(ctx.offset(out))
}
