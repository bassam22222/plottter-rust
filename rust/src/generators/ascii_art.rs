//! ASCII Art: a letter in every cell of a grid, heavier where the picture is darker.

use super::*;
use crate::font::READABILITY;

/// From light to dark.
const LETTERS: &[u8] = b". :-=+*#%@";

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let f = ctx.frame(&grey);
    let cell = ctx.num("cell_size_mm", 6.0).max(0.1);
    let faintest = ctx.num("min_darkness", 0.1);
    // Capitals are 1 unit high.
    let size = ctx.num("char_scale", 0.75) * cell;
    let mode = ctx.text("rotation_mode", "Fixed");
    let fixed = ctx.num("fixed_angle_deg", 0.0);
    let slope = (mode == "Gradient").then(|| grey.sobel(3));
    let mut rng = Pcg64::new(ctx.int("seed", 42) as u64);
    let (cols, rows) = (((f.w / cell) as usize).max(1), ((f.h / cell) as usize).max(1));
    // Pixels from `i` cells in, along a side of `n` cells and `len` pixels.
    let edge = |i: usize, n: usize, len: usize| ((i as f64 * (len as f64 / n as f64)) as usize).min(len);

    let mut out = Vec::new();
    for (row, col) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))) {
        if ctx.cancelled() {
            break;
        }
        let (px, py) = (edge(col, cols, grey.w)..edge(col + 1, cols, grey.w), edge(row, rows, grey.h)..edge(row + 1, rows, grey.h));
        if px.is_empty() || py.is_empty() {
            continue;
        }
        let count = px.len() * py.len();
        let total: f64 = py.flat_map(|y| px.clone().map(move |x| (x, y))).map(|(x, y)| grey.at(x, y)).sum();
        let dark = 1.0 - total / count as f64 / 255.0;
        if dark < faintest {
            continue;
        }
        let letter = LETTERS[((dark * (LETTERS.len() - 1) as f64) as usize).min(LETTERS.len() - 1)];
        let [x, y] = [f.x1 + (col as f64 + 0.5) * cell, f.y1 + (row as f64 + 0.5) * cell];
        let angle = match (mode, &slope) {
            ("Random", _) => rng.uniform(0.0, 360.0),
            (_, Some((dx, dy))) => {
                let at = |v: f64, start: f64, side: f64, len: usize| (((v - start) / side * len as f64) as usize).min(len - 1);
                let (i, j) = (at(x, f.x1, f.w, grey.w), at(y, f.y1, f.h, grey.h));
                (dy.at(i, j) as f32).atan2(dx.at(i, j) as f32).to_degrees() as f64 + 90.0
            }
            _ => fixed,
        };
        let (s, c) = angle.to_radians().sin_cos();
        out.extend(READABILITY.letter(letter as char).into_iter().map(|stroke| -> Polyline {
            let turned = stroke.iter().map(|p| (p[0] * size, (0.5 - p[1]) * size));
            turned.map(|(dx, dy)| [x + dx * c - dy * s, y + dx * s + dy * c]).collect()
        }));
    }
    Ok(out)
}
