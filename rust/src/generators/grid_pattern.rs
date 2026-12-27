//! Grid Pattern: sine lines, Truchet tiles, nested shapes, star tilings and Celtic knots.

use super::*;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    Ok(ctx.offset(match ctx.text("mode", "Sine Grid") {
        "Sine Grid" => waves(ctx),
        "Truchet Tiles" => truchet(ctx),
        "Concentric Shapes" => nested(ctx),
        "Islamic Tiling" => stars(ctx),
        "Celtic Knot" => knot(ctx),
        _ => Vec::new(),
    }))
}

/// Part of a circle, or a polygon when `n` is small.
fn arc([x, y]: Point, r: f64, from: f64, sweep: f64, n: usize) -> Polyline {
    (0..=n).map(|i| from + sweep * i as f64 / n as f64).map(|a| [x + r * a.cos(), y + r * a.sin()]).collect()
}

fn waves(ctx: &Ctx) -> Vec<Polyline> {
    let (count, gap) = (ctx.int("line_count", 20), ctx.num("line_spacing_mm", 10.0).max(0.1));
    let (height, waves, phase) = (ctx.num("amplitude_mm", 5.0), ctx.num("frequency", 1.0), ctx.num("phase", 0.0));
    let direction = ctx.text("direction", "Horizontal");
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (w, h) = (x2 - x1, y2 - y1);
    let mut out = Vec::new();
    for (name, across) in [("Horizontal", h), ("Vertical", w)] {
        if direction != name && direction != "Both" {
            continue;
        }
        for i in 0..count.min(((across / gap) as i64).max(1)) {
            let line = (0..=200).map(|j| j as f64 / 200.0).map(|t| {
                let off = (i as f64 + 0.5) * gap + height * (waves * TAU * t + phase).sin();
                if name == "Horizontal" { [x1 + t * w, y1 + off] } else { [x1 + off, y1 + t * h] }
            });
            out.push(line.collect());
        }
    }
    out
}

fn truchet(ctx: &Ctx) -> Vec<Polyline> {
    let size = ctx.num("tile_size_mm", 10.0).max(0.1);
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let count = |side: f64| ((side / size) as i64).max(1);
    let mut rng = PyRandom::new(ctx.int("seed", 42) as u32);
    let mut out = Vec::new();
    for (row, col) in (0..count(y2 - y1)).flat_map(|r| (0..count(x2 - x1)).map(move |c| (r, c))) {
        let (x, y) = (x1 + col as f64 * size, y1 + row as f64 * size);
        let (a, b, from) = if rng.below(2) == 0 {
            ([x, y], [x + size, y + size], 0.0)
        } else {
            ([x + size, y], [x, y + size], PI / 2.0)
        };
        out.push(arc(a, size / 2.0, from, PI / 2.0, 20));
        out.push(arc(b, size / 2.0, from + PI, PI / 2.0, 20));
    }
    out
}

fn nested(ctx: &Ctx) -> Vec<Polyline> {
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let [x, y] = [(x1 + x2) / 2.0, (y1 + y2) / 2.0];
    let gap = ctx.num("spacing_mm", 10.0);
    let shape = ctx.text("shape", "Circle");
    let sides = ctx.int("sides", 6).max(3) as usize;
    (1..=ctx.int("count", 10))
        .map(|i| i as f64 * gap)
        .map(|r| match shape {
            "Square" => vec![[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r], [x - r, y - r]],
            "Polygon" => arc([x, y], r, -PI / 2.0, TAU, sides),
            _ => arc([x, y], r, 0.0, TAU, ((r * 4.0) as usize).max(64)),
        })
        .collect()
}

/// Every star is two polygons, one turned to put its corners between the other's.
fn stars(ctx: &Ctx) -> Vec<Polyline> {
    let size = ctx.num("tile_size_mm", 10.0).max(0.1);
    let inset = ctx.num("star_inset", 0.15);
    let small = size * (0.5 - inset * 0.5);
    // Corners of one polygon, where each of the two starts, radius, and whether rows are staggered.
    let (sides, starts, r, staggered) = match ctx.text("islamic_type", "8-Point Stars") {
        "6-Point Stars" => (3, [-PI / 2.0, PI / 2.0], size * (1.0 - inset), true),
        "12-Point Stars" => (6, [0.0, -PI / 6.0], small, true),
        _ => (4, [0.0, -PI / 4.0], small, false),
    };
    let (dx, dy) = if staggered { (size * 3f64.sqrt(), size * 1.5) } else { (size, size) };
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let range = |lo: f64, hi: f64, step: f64| ((lo - size) / step) as i64 - 1..((hi + size) / step) as i64 + 2;
    let mut out = Vec::new();
    for (row, col) in range(y1, y2, dy).flat_map(|r| range(x1, x2, dx).map(move |c| (r, c))) {
        let (mut x, mut y) = (x1 + col as f64 * dx, y1 + row as f64 * dy);
        if !staggered {
            (x, y) = (x + size / 2.0, y + size / 2.0);
        } else if row % 2 != 0 {
            x += dx / 2.0;
        }
        // Drawn anticlockwise like the original.
        out.extend(starts.map(|start| arc([x, y], r, start, -TAU, sides)));
    }
    out
}

/// Diagonal strands that take turns passing over and under; the lower one gets a gap.
fn knot(ctx: &Ctx) -> Vec<Polyline> {
    let (cols, rows) = (ctx.int("knot_cols", 6).max(1), ctx.int("knot_rows", 6).max(1));
    let size = ctx.num("tile_size_mm", 10.0);
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (left, top) = ((x1 + x2 - cols as f64 * size) / 2.0, (y1 + y2 - rows as f64 * size) / 2.0);
    let (half, gap) = (size / 2.0, ctx.num("gap_mm", 0.8) / 2.0 / 2f64.sqrt());
    let mut out = Vec::new();
    // Strands going up to the right, then those going down to the right.
    for (up, over) in [(1.0, 0), (-1.0, 1)] {
        for k in 0..cols + rows - 1 {
            // The row where this strand is in column `c`.
            let row = |c: i64| if up > 0.0 { k - c } else { c - k + rows - 1 };
            let mut line = Polyline::new();
            for c in (0..cols).filter(|c| (0..rows).contains(&row(*c))) {
                let (x, y) = (left + (c as f64 + 0.5) * size, top + (row(c) as f64 + 0.5) * size);
                let at = |d: f64| [x + d, y - up * d];
                if line.is_empty() {
                    line.push(at(-half));
                }
                if c % 2 != over {
                    line.push(at(-gap));
                    out.push(std::mem::replace(&mut line, vec![at(gap)]));
                }
                line.push(at(half));
            }
            out.push(line);
        }
    }
    out
}
