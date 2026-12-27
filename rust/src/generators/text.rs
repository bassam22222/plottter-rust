//! Text in single-stroke or installed fonts.

use std::f64::consts::TAU;
use std::path::Path;

use rayon::prelude::*;

use super::contour_lines::shrink;
use super::mosaic::{area, hatch};
use super::Ctx;
use crate::font::{self, OutlineFont, Piece};
use crate::model::{Point, Polyline};
use crate::strokes::centre_lines;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let text = ctx.text("text", "");
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let size = ctx.num("font_size_mm", 10.0).max(0.5);
    let mut paths = if ctx.text("font_type", "Hershey") == "System Font" { outlined(ctx, size)? } else { stroked(ctx, size, Dots::Rings) };
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (sin, cos) = ctx.num("rotation_deg", 0.0).to_radians().sin_cos();
    let (cx, cy) = ((x1 + x2) / 2.0 + ctx.num("x_offset_mm", 0.0), (y1 + y2) / 2.0 + ctx.num("y_offset_mm", 0.0));
    paths.iter_mut().flatten().for_each(|p| *p = [cx + p[0] * cos - p[1] * sin, cy + p[0] * sin + p[1] * cos]);
    // Leave out what lies wholly off the page.
    let near = |p: &Point| x1 - 5.0 <= p[0] && p[0] <= x2 + 5.0 && y1 - 5.0 <= p[1] && p[1] <= y2 + 5.0;
    paths.retain(|p| p.iter().any(near));
    Ok(paths)
}

fn lines<'a>(ctx: &'a Ctx) -> impl Iterator<Item = &'a str> {
    ctx.text("text", "").split('\n').map(|l| l.trim_end_matches('\r'))
}

/// Where the baseline of each line starts, for a block of text centred on 0, 0.
fn starts(ctx: &Ctx, size: f64, ascent: f64, widths: &[f64]) -> Vec<Point> {
    let leading = size * ctx.num("line_spacing", 1.2).max(0.1);
    let widest = widths.iter().copied().fold(f64::MIN, f64::max);
    let top = -(ascent + (widths.len() - 1) as f64 * leading) / 2.0;
    let left = |w: f64| match ctx.text("text_align", "Center") {
        "Center" => -w / 2.0,
        "Right" => -w,
        _ => -widest / 2.0,
    };
    widths.iter().enumerate().map(|(i, w)| [left(*w), top + ascent + i as f64 * leading]).collect()
}

/// How dots of Arabic letters are drawn.
#[derive(Clone, Copy)]
pub enum Dots {
    Rings,
    /// Short strokes in this direction (radians).
    Strokes(f64),
}

/// The strokes of the text around 0, 0 in a bundled font. Arabic uses a font of its own.
pub fn stroked(ctx: &Ctx, size: f64, dots: Dots) -> Vec<Polyline> {
    let font = font::stroke_font(ctx.text("hershey_font", "EMSReadability"));
    let gap = ctx.num("letter_spacing_mm", 0.0) / size;
    let line = |line: &str| line_strokes(font, line, gap, dots);
    let lines: Vec<_> = lines(ctx).collect::<Vec<_>>().into_par_iter().map(line).collect();
    let widths: Vec<f64> = lines.iter().map(|l| l.0 * size).collect();
    let repeat = ctx.int("stroke_repeat", 1).max(1) as usize;
    let mut out = Vec::new();
    for ([x, y], (_, strokes)) in starts(ctx, size, size, &widths).into_iter().zip(lines) {
        for stroke in strokes {
            let stroke: Polyline = stroke.iter().map(|p| [x + p[0] * size, y + p[1] * size]).collect();
            out.extend(std::iter::repeat_n(stroke, repeat));
        }
    }
    out
}

/// Width and strokes of a line of text for capitals 1 high, starting at 0, 0; y points down.
pub fn line_strokes(font: &font::Font, line: &str, gap: f64, dots: Dots) -> (f64, Vec<Polyline>) {
    // Arabic letters as tall as the capitals next to them.
    const ARABIC: f64 = 1.4;
    if !line.chars().any(font::cursive) {
        return latin(font, line.chars(), gap);
    }
    let (mut x, mut out) = (0.0, Vec::new());
    // Arabic digits run from left to right, like Latin letters.
    let parts = font::runs(line).into_iter().flat_map(|run| match run.rtl {
        true => vec![(run.text, true)],
        false => run.text.char_indices().map(|(i, c)| &run.text[i..][..c.len_utf8()]).map(|c| (c, c.chars().any(font::cursive))).collect(),
    });
    for (text, arabic) in parts {
        let (width, mut strokes) = if arabic {
            let (width, words) = font::NASKH.line(text, gap / ARABIC, 0.02);
            let mut strokes = Vec::new();
            for word in words {
                let (lines, blobs) = centre_lines(&word.contours);
                strokes.extend(lines);
                strokes.extend(blobs.into_iter().map(|(p, d)| dot(p, d, dots)));
            }
            strokes.iter_mut().flatten().for_each(|p| *p = p.map(|v| v * ARABIC));
            (width * ARABIC, strokes)
        } else {
            latin(font, text.chars(), gap)
        };
        strokes.iter_mut().flatten().for_each(|p| p[0] += x);
        out.extend(strokes);
        x += width + gap;
    }
    (x - gap, out)
}

/// Width and strokes of letters side by side, for capitals 1 high; y points down.
fn latin(font: &font::Font, letters: impl Iterator<Item = char>, gap: f64) -> (f64, Vec<Polyline>) {
    let (mut x, mut out) = (0.0, Vec::new());
    for c in letters {
        let (width, strokes) = font.glyph(c);
        out.extend(strokes.into_iter().map(|s| -> Polyline { s.iter().map(|p| [x + p[0], -p[1]]).collect() }));
        x += width + gap;
    }
    ((x - gap).max(0.0), out)
}

fn dot([x, y]: Point, size: f64, dots: Dots) -> Polyline {
    match dots {
        Dots::Rings => (0..=12).map(|k| (TAU * k as f64 / 12.0).sin_cos()).map(|(s, c)| [x + c * size * 0.3, y + s * size * 0.3]).collect(),
        Dots::Strokes(angle) => {
            let (s, c) = angle.sin_cos();
            (-4..=4).map(|k| k as f64 / 8.0 * size).map(|t| [x + c * t, y + s * t]).collect()
        }
    }
}

fn outlined(ctx: &Ctx, size: f64) -> Result<Vec<Polyline>, String> {
    let (file, family) = (Path::new(ctx.text("system_font_path", "")), ctx.text("font_family", ""));
    let face = font::find_face(family, ctx.text("font_style", "Regular"));
    let font = if file.is_file() {
        OutlineFont::open(file, face.filter(|f| f.path == file))?
    } else if let Some(face) = face {
        OutlineFont::open(&face.path, Some(face))?
    } else if family.is_empty() {
        return Err("Choose a font first.".into());
    } else {
        return Err(format!("The font {family} is not installed. Install it or choose another one."));
    };
    let tolerance = ctx.num("curve_tolerance_mm", 0.5) / size;
    let gap = ctx.num("letter_spacing_mm", 0.0) / size;
    let lines: Vec<_> = lines(ctx).map(|l| font.line(l, gap, tolerance)).collect();
    let widths: Vec<f64> = lines.iter().map(|l| l.0 * size).collect();
    let starts = starts(ctx, size, font.ascent() * size, &widths);
    let pieces: Vec<(Point, Piece)> = starts.into_iter().zip(lines).flat_map(|(at, l)| l.1.into_iter().map(move |p| (at, p))).collect();
    let mode = ctx.text("render_mode", "Outline");
    let spacing = ctx.num("fill_spacing_mm", 0.3).max(0.05);
    let angle = ctx.num("fill_angle", 45.0);
    let drawn = pieces.into_par_iter().map(|(at, piece)| {
        if ctx.cancelled() {
            return Vec::new();
        }
        let mut contours = piece.contours;
        contours.iter_mut().flatten().for_each(|p| *p = [at[0] + p[0] * size, at[1] + p[1] * size]);
        let mut fill = Vec::new();
        if mode != "Outline" {
            for shape in shapes(&contours) {
                match ctx.text("fill_type", "Hatching") {
                    "Concentric" => fill.extend(shrink(&shape, spacing)),
                    kind => {
                        hatch(&shape, spacing, -angle, &mut fill);
                        if kind == "Cross-hatch" {
                            hatch(&shape, spacing, -angle - 90.0, &mut fill);
                        }
                    }
                }
            }
        }
        if mode == "Filled" {
            return fill;
        }
        contours.extend(fill);
        contours
    });
    let drawn = drawn.collect::<Vec<_>>().concat();
    if drawn.is_empty() && !ctx.cancelled() {
        return Err("This font has none of these letters. Choose another one.".into());
    }
    Ok(drawn)
}

/// Outlines grouped into shapes, each followed by its holes.
fn shapes(contours: &[Polyline]) -> Vec<Vec<&[Point]>> {
    let rings: Vec<&[Point]> = contours.iter().filter(|c| c.len() >= 3).map(Vec::as_slice).collect();
    let middles: Vec<Point> = rings.iter().map(|r| [0, 1].map(|k| r.iter().map(|p| p[k]).sum::<f64>() / r.len() as f64)).collect();
    let areas: Vec<f64> = rings.iter().map(|r| area(r).abs()).collect();
    let around = |i: usize, j: usize| areas[j] > areas[i] && inside(middles[i], rings[j]);
    let depth: Vec<usize> = (0..rings.len()).map(|i| (0..rings.len()).filter(|j| around(i, *j)).count()).collect();
    let shape = |o: usize| {
        let holes = (0..rings.len()).filter(|h| depth[*h] == depth[o] + 1 && around(*h, o));
        std::iter::once(o).chain(holes).map(|i| rings[i]).collect()
    };
    (0..rings.len()).filter(|i| depth[*i] % 2 == 0).map(shape).collect()
}

fn inside(p: Point, ring: &[Point]) -> bool {
    let sides = ring.iter().zip(ring.iter().cycle().skip(1));
    sides.filter(|(a, b)| (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]).count() % 2 == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arabic_joins_up_and_runs_from_right_to_left() {
        let words = |t: &str| font::NASKH.line(t, 0.0, 0.02);
        let left = |p: &Piece| p.contours.iter().flatten().map(|p| p[0]).fold(f64::MAX, f64::min);
        // One outline: all four letters join. Alone they would be wider.
        let (width, pieces) = words("\u{628}\u{633}\u{645}");
        assert_eq!(pieces.iter().map(|p| p.contours.len()).sum::<usize>(), 3, "body, eye and dot");
        assert!(width < words("\u{628} \u{633} \u{645}").0 * 0.8);
        // The first letter, an alef, is on the right of the word it starts.
        let (width, pieces) = words("\u{627}\u{628}");
        let right = pieces.iter().flat_map(|p| p.contours.iter().flatten()).map(|p| p[0]).fold(f64::MIN, f64::max);
        assert!(right > width * 0.8 && left(&pieces[0]) < width * 0.5);
        // Latin words and numbers keep their direction inside an Arabic line.
        let runs: Vec<&str> = font::runs("\u{633}\u{646}\u{629} 2026").iter().map(|r| r.text).collect();
        assert_eq!(runs, ["2026", "\u{633}\u{646}\u{629} "]);
    }

    #[test]
    fn holes_go_with_the_shape_around_them() {
        let square = |x: f64, r: f64| -> Polyline { vec![[x - r, -r], [x + r, -r], [x + r, r], [x - r, r], [x - r, -r]] };
        // A ring with a dot in its hole, and a separate square.
        let all = [square(0.0, 5.0), square(0.0, 3.0), square(0.0, 1.0), square(20.0, 2.0)];
        let sizes: Vec<usize> = shapes(&all).iter().map(Vec::len).collect();
        assert_eq!(sizes, [2, 1, 1]);
    }
}
