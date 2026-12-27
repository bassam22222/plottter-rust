//! Pixel Art: a coarse grid in the colours of an old console, one layer per colour.

use std::collections::{BTreeMap, HashMap};

use super::*;

type Rgb = [f32; 3];

static PALETTES: LazyLock<HashMap<String, Vec<String>>> =
    LazyLock::new(|| serde_json::from_str(include_str!("../../assets/palettes.json")).expect("bundled palettes are valid"));

pub fn layers(ctx: &Ctx) -> Result<Vec<Layer>, String> {
    let picture = ctx.colour.ok_or("Load a source image first.")?;
    let names = PALETTES.get(ctx.text("palette", "grayscale_4")).ok_or("Unknown palette")?;
    let palette: Vec<Rgb> = names.iter().map(|n| [1, 3, 5].map(|i| u8::from_str_radix(&n[i..i + 2], 16).unwrap_or(0) as f32)).collect();
    let across = ctx.int("grid_width", 32).max(1) as usize;
    let gap = ctx.num("cell_gap_mm", 0.0);
    let border = ctx.flag("cell_border", false);
    let shape = ctx.text("cell_shape", "square");
    let fill = Fill { style: ctx.text("cell_fill_style", "solid_hatch"), density: ctx.num("fill_density", 0.7) };
    // Darker colours are filled more densely.
    let light: Vec<f64> = palette.iter().map(|c| (0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64) / 255.0).collect();
    let grey = ctx.flag("force_grayscale", false);
    let pixel = |x: usize, y: usize| if grey { [picture.grey_at(x, y); 3] } else { picture.at(x, y).map(f32::from) };
    let f = ctx.frame(ctx.image.ok_or("Load a source image first.")?);

    let mut by_colour: BTreeMap<usize, Vec<Polyline>> = BTreeMap::new();
    if shape == "hex" {
        let size = f.w / (0.5 + 1.5 * across as f64);
        let tall = size * 3f64.sqrt();
        let inner = (size - gap / 2.0).max(0.01);
        for col in 0..across {
            let x = f.x1 + size + col as f64 * 1.5 * size;
            let top = f.y1 + tall / 2.0 + if col % 2 == 1 { tall / 2.0 } else { 0.0 };
            for y in (0..).map(|row| top + row as f64 * tall).take_while(|y| *y <= f.y2 + tall / 2.0) {
                if ctx.cancelled() {
                    break;
                }
                let at = |v: f64, side: f64, len: usize| ((v / side * len as f64) as usize).min(len - 1);
                let colour = nearest(&palette, pixel(at(x - f.x1, f.w, picture.w), at(y - f.y1, f.h, picture.h)));
                let outline = ring([x, y], inner, 6);
                let paths = by_colour.entry(colour).or_default();
                if border {
                    paths.push([&outline[..], &outline[..1]].concat());
                }
                fill.draw([x - inner, y - inner * 3f64.sqrt() / 2.0], 2.0 * inner, light[colour], Some(&outline), paths);
            }
        }
    } else {
        let rows = ((across as f64 * picture.h as f64 / picture.w as f64).round_ties_even() as usize).max(1);
        let cells = shrink(picture.w, picture.h, across, rows).map(|(x, y)| pixel(x, y)).collect();
        let cells = match_colours(cells, across, &palette, ctx.text("dithering", "none"), ctx.text("color_space", "rgb") == "lab");
        // Cells are square, so a tall picture runs past the page unless it is asked to fit.
        let (mut size, mut left, mut top) = (f.w / across as f64, f.x1, f.y1);
        if ctx.text("image_fit_mode", "fill") == "fit" {
            size = size.min(f.h / rows as f64);
            left += (f.w - size * across as f64) / 2.0;
            top += (f.h - size * rows as f64) / 2.0;
        }
        let inner = (size - gap).max(0.01);
        for (i, colour) in cells.into_iter().enumerate() {
            if ctx.cancelled() {
                break;
            }
            let (x, y) = (left + (i % across) as f64 * size + gap / 2.0, top + (i / across) as f64 * size + gap / 2.0);
            let paths = by_colour.entry(colour).or_default();
            if border {
                let (r, b) = (x + inner, y + inner);
                paths.push(vec![[x, y], [r, y], [r, b], [x, b], [x, y]]);
            }
            fill.draw([x, y], inner, light[colour], outline(shape, [x, y], inner).as_deref(), paths);
        }
    }
    let layer = |(i, paths): (usize, Vec<Polyline>)| Layer { paths: Arc::new(paths), ..Layer::new(format!("Pixel {i}"), names[i].clone()) };
    Ok(by_colour.into_iter().filter(|(_, paths)| !paths.is_empty()).map(layer).collect())
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    Ok(layers(ctx)?.iter().flat_map(|l| l.paths.iter().cloned()).collect())
}

/// The picture's pixel for every cell, picked like Pillow's nearest-neighbour resize.
fn shrink(w: usize, h: usize, cols: usize, rows: usize) -> impl Iterator<Item = (usize, usize)> {
    // Pillow adds up the steps instead of multiplying, which matters at exact halves.
    let picks = |len: usize, n: usize| -> Vec<usize> {
        let step = len as f64 / n as f64;
        std::iter::successors(Some(step * 0.5), |v| Some(v + step)).take(n).map(|v| (v as usize).min(len - 1)).collect()
    };
    let (xs, ys) = (picks(w, cols), picks(h, rows));
    ys.into_iter().flat_map(move |y| xs.clone().into_iter().map(move |x| (x, y)))
}

fn nearest(palette: &[Rgb], c: Rgb) -> usize {
    let far = |p: &Rgb| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
    // The first of equals wins.
    (0..palette.len()).min_by(|a, b| far(&palette[*a]).total_cmp(&far(&palette[*b]))).unwrap_or(0)
}

/// Palette index of every cell. All the quantisation methods of the original come down to the
/// nearest colour, so only the dithering and colour space matter.
fn match_colours(mut cells: Vec<Rgb>, cols: usize, palette: &[Rgb], dithering: &str, lab: bool) -> Vec<usize> {
    const BAYER: [[f32; 4]; 4] = [[0.0, 8.0, 2.0, 10.0], [12.0, 4.0, 14.0, 6.0], [3.0, 11.0, 1.0, 9.0], [15.0, 7.0, 13.0, 5.0]];
    // Where the error goes, as steps ahead, rows down and share.
    let spread: &[(i64, i64, f32)] = match dithering {
        "floyd_steinberg" => &[(1, 0, 7.0 / 16.0), (-1, 1, 3.0 / 16.0), (0, 1, 5.0 / 16.0), (1, 1, 1.0 / 16.0)],
        "atkinson" => &[(1, 0, 0.125), (2, 0, 0.125), (-1, 1, 0.125), (0, 1, 0.125), (1, 1, 0.125), (0, 2, 0.125)],
        "ordered" => {
            let offset = |i: usize| (BAYER[i / cols % 4][i % cols % 4] / 16.0 - 0.5) * 64.0;
            return cells.iter().enumerate().map(|(i, c)| nearest(palette, c.map(|v| v + offset(i)))).collect();
        }
        _ if lab => {
            let palette: Vec<Rgb> = palette.iter().map(|c| to_lab(*c)).collect();
            return cells.iter().map(|c| nearest(&palette, to_lab(*c))).collect();
        }
        _ => return cells.iter().map(|c| nearest(palette, *c)).collect(),
    };
    let rows = cells.len() / cols;
    let mut out = vec![0; cells.len()];
    for y in 0..rows {
        // Every other row runs backwards.
        let ahead = if y % 2 == 0 { 1 } else { -1 };
        for k in 0..cols {
            let x = if ahead == 1 { k } else { cols - 1 - k };
            let old = cells[y * cols + x];
            let pick = nearest(palette, old);
            out[y * cols + x] = pick;
            for (dx, dy, share) in spread {
                let (nx, ny) = (x as i64 + dx * ahead, y as i64 + dy);
                if (0..cols as i64).contains(&nx) && ny < rows as i64 {
                    let to = &mut cells[ny as usize * cols + nx as usize];
                    (0..3).for_each(|i| to[i] += (old[i] - palette[pick][i]) * share);
                }
            }
        }
    }
    out
}

fn to_lab(c: Rgb) -> Rgb {
    let [r, g, b] = c.map(|v| v as f64 / 255.0).map(|v| if v > 0.04045 { ((v + 0.055) / 1.055).powf(2.4) } else { v / 12.92 });
    let bend = |t: f64| if t > (6f64 / 29.0).powi(3) { t.cbrt() } else { t / (3.0 * (6f64 / 29.0).powi(2)) + 4.0 / 29.0 };
    let x = bend((r * 41.24564 + g * 35.75761 + b * 18.04375) / 95.047);
    let y = bend((r * 21.26729 + g * 71.51522 + b * 7.2175) / 100.0);
    let z = bend((r * 1.93339 + g * 11.9192 + b * 95.03041) / 108.883);
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)].map(|v| v as f32)
}

// All outlines run clockwise on the page and are convex.

fn ring([x, y]: Point, r: f64, n: usize) -> Polyline {
    (0..n).map(|i| TAU * i as f64 / n as f64).map(|a| [x + r * a.cos(), y + r * a.sin()]).collect()
}

/// `None` for plain squares, which need no cutting.
fn outline(shape: &str, [x, y]: Point, size: f64) -> Option<Polyline> {
    let (r, b, half) = (x + size, y + size, size / 2.0);
    let c = size * 0.2;
    Some(match shape {
        "diamond" => vec![[x + half, y], [r, y + half], [x + half, b], [x, y + half]],
        "octagonal" => vec![[x + c, y], [r - c, y], [r, y + c], [r, b - c], [r - c, b], [x + c, b], [x, b - c], [x, y + c]],
        "circle" => ring([x + half, y + half], half, 24),
        "rounded_square" => [([r - c, y + c], 3.0), ([r - c, b - c], 0.0), ([x + c, b - c], 1.0), ([x + c, y + c], 2.0)]
            .iter()
            .flat_map(|(at, quarter)| (0..7).map(move |i| (at, (quarter + i as f64 / 6.0) * PI / 2.0)))
            .map(|(at, a)| [at[0] + c * a.cos(), at[1] + c * a.sin()])
            .collect(),
        _ => return None,
    })
}

struct Fill<'a> {
    style: &'a str,
    density: f64,
}

impl Fill<'_> {
    fn draw(&self, [x, y]: Point, size: f64, light: f64, outline: Option<&[Point]>, out: &mut Vec<Polyline>) {
        let gap = 0.6 - 0.45 * (self.density * (1.0 - light)).clamp(0.0, 1.0);
        let steps = |from: f64| std::iter::successors(Some(from + gap / 2.0), move |v| Some(v + gap)).take_while(move |v| *v < from + size);
        let mut lines: Vec<Polyline> = Vec::new();
        if self.style == "dithered_dots" {
            const R: f64 = 0.15;
            let dot = |x: f64, y: f64| vec![[x, y - R], [x + R, y], [x, y + R], [x - R, y], [x, y - R]];
            lines.extend(steps(x).flat_map(|x| steps(y).map(move |y| dot(x, y))));
        }
        if self.style == "solid_hatch" || self.style == "cross_hatch" {
            lines.extend(steps(y).map(|v| vec![[x, v], [x + size, v]]));
        }
        if self.style == "cross_hatch" {
            lines.extend(steps(x).map(|v| vec![[v, y], [v, y + size]]));
        }
        match outline {
            Some(o) => lines.iter().for_each(|l| cut(l, o, out)),
            None => out.append(&mut lines),
        }
    }
}

/// The parts of a line inside a convex outline, without crumbs shorter than half a millimetre.
fn cut(line: &[Point], outline: &[Point], out: &mut Vec<Polyline>) {
    let long = |l: &Polyline| l.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f64>() >= 0.5;
    let mut part = Polyline::new();
    for w in line.windows(2) {
        let (a, d) = (w[0], [w[1][0] - w[0][0], w[1][1] - w[0][1]]);
        let (mut t0, mut t1) = (0f64, 1f64);
        for (i, p) in outline.iter().enumerate() {
            let q = outline[(i + 1) % outline.len()];
            let e = [q[0] - p[0], q[1] - p[1]];
            // Positive is inside.
            let depth = e[0] * (a[1] - p[1]) - e[1] * (a[0] - p[0]);
            let change = e[0] * d[1] - e[1] * d[0];
            if change > 0.0 {
                t0 = t0.max(-depth / change);
            } else if change < 0.0 {
                t1 = t1.min(-depth / change);
            } else if depth < 0.0 {
                t1 = -1.0;
            }
        }
        let at = |t: f64| [a[0] + d[0] * t, a[1] + d[1] * t];
        if t0 > 0.0 || t0 >= t1 {
            out.extend(Some(std::mem::take(&mut part)).filter(long));
        }
        if t0 < t1 {
            if part.is_empty() {
                part.push(at(t0));
            }
            part.push(at(t1));
        }
    }
    out.extend(Some(part).filter(long));
}
