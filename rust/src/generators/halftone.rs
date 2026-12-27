//! Dot Grid Halftone: a regular grid of shapes, larger where the picture is darker.

use super::*;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let f = ctx.frame(&grey);
    let (big, small) = (ctx.num("max_dot_radius_mm", 1.4), ctx.num("min_dot_radius_mm", 0.1));
    let (curve, gamma) = (ctx.text("size_curve", "Area-Proportional"), ctx.num("size_gamma", 1.5));
    let shape = ctx.text("dot_shape", "Circle");
    let sides = ctx.int("circle_segments", 16).max(1) as usize;
    let gap = ctx.num("fill_line_spacing_mm", 0.3).max(1e-3);

    let draw = |[x, y]: Point| -> Vec<Polyline> {
        if !f.contains(x, y) || ctx.cancelled() {
            return Vec::new();
        }
        let light = grey.sample((x - f.x1) / f.w * f.iw, (y - f.y1) / f.h * f.ih);
        let light = (light / 255.0).clamp(0.0, 1.0).powf(gamma);
        let size = match curve {
            "Area-Proportional" => (1.0 - light).sqrt(),
            "Logarithmic" => (1.0 - (light * (E - 1.0)).ln_1p()).max(0.0),
            _ => 1.0 - light,
        };
        let r = (big * size).min(big).max(small);
        if r < 1e-6 {
            return Vec::new();
        }
        let ring = |r: f64| -> Polyline {
            (0..=sides).map(|i| (TAU * (i % sides) as f64 / sides as f64).sin_cos()).map(|(s, c)| [x + r * c, y + r * s]).collect()
        };
        match shape {
            "Filled Circle" => (0..(r / gap).ceil() as usize).map(|i| r - i as f64 * gap).take_while(|r| *r > 0.0).map(ring).collect(),
            "Spiral Fill" => {
                let turns = r / gap;
                let n = ((turns * sides as f64) as usize).max(1);
                let at = |i: usize| {
                    let t = i as f64 / n as f64;
                    let (s, c) = (TAU * turns * t).sin_cos();
                    [x + r * (1.0 - t) * c, y + r * (1.0 - t) * s]
                };
                vec![(0..=n).map(at).collect()]
            }
            "Square" => vec![vec![[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r], [x - r, y - r]]],
            "Diamond" => vec![vec![[x, y - r], [x + r, y], [x, y + r], [x - r, y], [x, y - r]]],
            "Cross" => vec![vec![[x - r, y], [x + r, y]], vec![[x, y - r], [x, y + r]]],
            _ => vec![ring(r)],
        }
    };
    Ok(grid(ctx).into_par_iter().flat_map_iter(draw).collect())
}

/// Dot centres: a turned grid around the middle of the drawing area, cut to its size.
fn grid(ctx: &Ctx) -> Vec<Point> {
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (w, h) = (x2 - x1, y2 - y1);
    let spacing = ctx.num("grid_spacing_mm", 3.0).max(0.1);
    let kind = ctx.text("grid_type", "Square");
    let hexagonal = kind == "Hexagonal";
    let row_gap = if hexagonal { spacing * 3f64.sqrt() / 2.0 } else { spacing };
    let angle = if kind == "Diagonal" { 45.0 } else { ctx.num("grid_angle_deg", 0.0) };
    let (s, c) = angle.to_radians().sin_cos();
    // The offset moves the grid over the picture, not the picture itself.
    let (dx, dy) = (x1 + ctx.num("x_offset_mm", 0.0), y1 + ctx.num("y_offset_mm", 0.0));
    let count = |gap: f64| (w.hypot(h) / gap).ceil() as i64 + 2;
    let (cols, rows) = (count(spacing), count(row_gap));
    let mut out = Vec::new();
    for row in -rows..=rows {
        let shift = if hexagonal && row % 2 != 0 { spacing / 2.0 } else { 0.0 };
        for col in -cols..=cols {
            let (x, y) = (col as f64 * spacing + shift, row as f64 * row_gap);
            let (x, y) = (x * c - y * s + w / 2.0, x * s + y * c + h / 2.0);
            if (0.0..=w).contains(&x) && (0.0..=h).contains(&y) {
                out.push([x + dx, y + dy]);
            }
        }
    }
    out
}
