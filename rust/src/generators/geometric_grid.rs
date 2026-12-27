//! Geometric Grid: square, hexagonal or triangular cells that noise can remove, turn and split.

use super::*;
use crate::noise::perlin;

struct Style<'a> {
    kind: &'a str,
    shape: &'a str,
    turn: f64,
    turn_noise: f64,
    scale: f64,
    seed: usize,
    splits: i64,
}

/// A cell; `size` is what the panel calls cell size, `corners` is only used by triangles.
#[derive(Clone, Copy)]
struct Cell {
    centre: Point,
    size: f64,
    corners: [Point; 3],
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let style = Style {
        kind: ctx.text("grid_type", "Square"),
        shape: ctx.text("cell_shape", "Outline"),
        turn: ctx.num("cell_rotation", 0.0).to_radians(),
        turn_noise: ctx.num("rotation_noise", 0.0).to_radians(),
        scale: ctx.num("noise_scale", 0.1),
        seed: ctx.int("noise_seed", 42) as usize,
        splits: ctx.int("subdivisions", 0),
    };
    let size = ctx.num("cell_size_mm", 10.0).max(0.1);
    let missing = ctx.num("density_variation", 0.5);
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    // Cell spacing, and how many more rows and columns than fit.
    let (dx, dy, more) = match style.kind {
        "Hexagonal" => (size * 3f64.sqrt(), size * 1.5, 1),
        "Triangular" => (size, size * 3f64.sqrt() / 2.0, 1),
        _ => (size, size, 0),
    };
    let (cols, rows) = (((x2 - x1) / dx).ceil() as i64 + more, ((y2 - y1) / dy).ceil() as i64 + more);
    let left = x1 + (x2 - x1 - cols as f64 * dx) / 2.0;
    let top = y1 + (y2 - y1 - rows as f64 * dy) / 2.0;

    let mut rng = PyRandom::new(ctx.int("noise_seed", 42) as u32);
    let mut out = Vec::new();
    for (row, col) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))) {
        if ctx.cancelled() {
            break;
        }
        let (x, y) = (left + col as f64 * dx, top + row as f64 * dy);
        // Each cell with its column in the density noise and in the rotation noise.
        let cells = match style.kind {
            "Hexagonal" => {
                let shift = if row % 2 == 1 { dx / 2.0 } else { 0.0 };
                vec![(Cell { centre: [x + shift + dx / 2.0, y + size], size, corners: [[0.0; 2]; 3] }, col as f64, col)]
            }
            "Triangular" => vec![
                (triangle([[x, y + dy], [x + size, y + dy], [x + size / 2.0, y]], size), col as f64, col * 2),
                (triangle([[x + size, y], [x, y], [x + size / 2.0, y + dy]], size), col as f64 + 0.5 / style.scale, col * 2 + 1),
            ],
            _ => vec![(Cell { centre: [x + size / 2.0, y + size / 2.0], size, corners: [[0.0; 2]; 3] }, col as f64, col)],
        };
        for (cell, column, turn_column) in cells {
            if missing > 0.0 && perlin(column * style.scale, row as f64 * style.scale, style.seed) < missing - 1.0 {
                continue;
            }
            if style.splits > 0 {
                split(&cell, &style, style.splits, &mut rng, &mut out);
            } else {
                draw(&cell, &style, [turn_column as f64, row as f64], &mut rng, &mut out);
            }
        }
    }
    Ok(ctx.offset(out))
}

fn triangle(corners: [Point; 3], size: f64) -> Cell {
    let mean = |k: usize| (corners[0][k] + corners[1][k] + corners[2][k]) / 3.0;
    Cell { centre: [mean(0), mean(1)], size, corners }
}

/// Draw a cell, or up to `depth` times the smaller cells inside it where the noise is high.
fn split(cell: &Cell, style: &Style, depth: i64, rng: &mut PyRandom, out: &mut Vec<Polyline>) {
    let [x, y] = cell.centre;
    if depth == 0 || perlin(x * style.scale + 100.0, y * style.scale + 100.0, style.seed) <= 0.3 {
        return draw(cell, style, cell.centre, rng, out);
    }
    let parts: Vec<Cell> = match style.kind {
        "Hexagonal" => {
            let size = cell.size * 0.35;
            let away = size * 3f64.sqrt();
            let around = (0..6).map(|k| TAU * k as f64 / 6.0 - PI / 6.0).map(|a| [x + away * a.cos(), y + away * a.sin()]);
            std::iter::once(cell.centre).chain(around).map(|centre| Cell { centre, size, ..*cell }).collect()
        }
        "Triangular" => {
            let [a, b, c] = cell.corners;
            let mid = |p: Point, q: Point| [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
            let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
            [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].map(|t| triangle(t, cell.size / 2.0)).to_vec()
        }
        _ => {
            let q = cell.size / 4.0;
            let centres = [[x - q, y - q], [x + q, y - q], [x - q, y + q], [x + q, y + q]];
            centres.map(|centre| Cell { centre, size: cell.size / 2.0, ..*cell }).to_vec()
        }
    };
    for part in &parts {
        split(part, style, depth - 1, rng, out);
    }
}

/// `place` is where to read the rotation noise.
fn draw(cell: &Cell, style: &Style, place: Point, rng: &mut PyRandom, out: &mut Vec<Polyline>) {
    let [x, y] = cell.centre;
    // Half the width of the shape drawn inside the cell.
    let s = match style.kind {
        "Hexagonal" => cell.size * 3f64.sqrt() / 2.0,
        "Triangular" => cell.size * 3f64.sqrt() / 6.0,
        _ => cell.size / 2.0,
    };
    let ring = |n: usize, r: f64, first: f64| -> Polyline {
        (0..=n).map(|k| (TAU * k as f64 / n as f64 - first).sin_cos()).map(|(s, c)| [x + r * c, y + r * s]).collect()
    };
    let square = vec![[x - s, y - s], [x + s, y - s], [x + s, y + s], [x - s, y + s], [x - s, y - s]];
    let shape = match style.shape {
        "Random Fill" => ["Square", "Diagonal", "Cross", "Circle Inscribed", "Diamond Inscribed"][rng.below(5)],
        other => other,
    };
    let mut lines = match shape {
        "Diagonal" => vec![vec![square[0], square[2]]],
        "Cross" => vec![vec![square[0], square[2]], vec![square[1], square[3]]],
        "Circle Inscribed" => vec![ring(16, s, 0.0)],
        "Diamond Inscribed" => vec![vec![[x, y - s], [x + s, y], [x, y + s], [x - s, y], [x, y - s]]],
        "Outline" if style.kind == "Hexagonal" => vec![ring(6, cell.size, PI / 6.0)],
        "Outline" if style.kind == "Triangular" => vec![[&cell.corners[..], &cell.corners[..1]].concat()],
        _ => vec![square],
    };
    let mut turn = style.turn;
    if style.turn_noise > 0.0 {
        turn += perlin(place[0] * style.scale + 500.0, place[1] * style.scale + 500.0, style.seed) * style.turn_noise;
    }
    if turn != 0.0 {
        let (sin, cos) = turn.sin_cos();
        for p in lines.iter_mut().flatten() {
            let (dx, dy) = (p[0] - x, p[1] - y);
            *p = [x + dx * cos - dy * sin, y + dx * sin + dy * cos];
        }
    }
    out.append(&mut lines);
}
