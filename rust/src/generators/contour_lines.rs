//! Edge Detect and Contour Lines: bitmap outlines, centre lines and travel-time contours.

use std::collections::HashMap;

use super::circular_scribble::chaikin;
use super::mosaic::hatch;
use super::*;
use crate::contour::{self, Pixel};
use crate::{optimize, paths};

pub fn edge_detect(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let img = ctx.source()?;
    let f = ctx.frame(&img);
    let edges: Vec<bool> = img.canny(ctx.num("low_threshold", 50.0), ctx.num("high_threshold", 150.0)).data.iter().map(|v| *v > 0.0).collect();
    ctx.report(0.4);
    let min_len = ctx.int("min_contour_length", 10).max(0) as usize;
    let tolerance = ctx.num("simplify_tolerance_mm", 0.5) * f.iw / f.w;
    let lines: Vec<Polyline> = contour::find_contours(&edges, img.w, img.h)
        .par_iter()
        .filter(|c| c.len() >= min_len)
        .map(|c| to_mm(&contour::approx_poly(c, tolerance, false), &f))
        .filter(|c| c.len() >= 2)
        .collect();
    ctx.report(0.7);
    Ok(finish(ctx, paths::close_gaps(lines, ctx.num("close_gaps_mm", 2.0))))
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let img = ctx.source()?;
    let f = ctx.frame(&img);
    let out = match ctx.text("mode", "Contour Levels") {
        "Line Art Trace" => line_art(ctx, &img, &f),
        "Skeleton" => skeleton(ctx, &img, &f),
        "FMM Topographic" => fmm::run(ctx, &img, &f),
        _ => levels(ctx, &img, &f),
    };
    Ok(finish(ctx, out))
}

fn finish(ctx: &Ctx, mut out: Vec<Polyline>) -> Vec<Polyline> {
    if ctx.flag("smooth_curves", false) {
        out = paths::fit_curves(out, ctx.num("curve_tolerance_mm", 0.5));
    }
    ctx.offset(out)
}

fn to_mm(c: &[Pixel], f: &Frame) -> Polyline {
    c.iter().map(|(x, y)| f.mm(*x as f64, *y as f64)).collect()
}

/// A traced border as a closed path on the page; `tolerance` is in pixels, 0 keeps every pixel.
pub fn closed_path(c: &[Pixel], f: &Frame, tolerance: f64, smooth: i64) -> Polyline {
    let mut p = if tolerance > 0.0 { to_mm(&contour::approx_poly(c, tolerance, true), f) } else { to_mm(c, f) };
    for _ in 0..smooth {
        p = chaikin(&p);
    }
    if p[0] != p[p.len() - 1] {
        p.push(p[0]);
    }
    p
}

/// Simplify tolerance in pixels, at least `least` unless switched off.
pub fn pixel_tolerance(mm: f64, px_per_mm: f64, least: f64) -> f64 {
    if mm > 0.0 { (mm * px_per_mm).max(least) } else { 0.0 }
}

fn levels(ctx: &Ctx, img: &Raster, f: &Frame) -> Vec<Polyline> {
    let n = ctx.int("num_levels", 8).max(2) as usize;
    let thresholds: Vec<f32> = match ctx.text("spacing", "linear") {
        "logarithmic" => linspace(0.0, 254f64.log10(), n + 2).map(|v| 10f64.powf(v)).collect::<Vec<_>>(),
        "quadratic" => linspace(0.0, 1.0, n + 2).map(|t| 1.0 + 253.0 * t * t).collect(),
        _ => linspace(1.0, 254.0, n + 2).collect(),
    }[1..=n]
        .iter()
        .map(|v| v.trunc() as f32)
        .collect();
    let min_len = ctx.int("min_contour_px", 10).max(0) as usize;
    let smooth = ctx.int("smooth_iterations", 0);
    let tolerance = pixel_tolerance(ctx.num("simplify_mm", 0.3), f.iw / f.w, 1.0);
    thresholds
        .par_iter()
        .flat_map(|t| {
            let mask: Vec<bool> = img.data.iter().map(|v| v > t).collect();
            let found = if ctx.cancelled() { Vec::new() } else { contour::find_contours(&mask, img.w, img.h) };
            found.iter().filter(|c| c.len() >= min_len).map(|c| closed_path(c, f, tolerance, smooth)).filter(|p| p.len() >= 2).collect::<Vec<_>>()
        })
        .collect()
}

/// True where the picture counts as ink.
fn ink(ctx: &Ctx, img: &Raster) -> Vec<bool> {
    if ctx.flag("adaptive_threshold", false) {
        let block = ((img.w.min(img.h) as f64 * 0.02) as usize | 1).max(3);
        return img.above_local_mean(block, ctx.num("adaptive_c", 5.0)).iter().map(|v| !v).collect();
    }
    let t = ctx.int("trace_threshold", 128) as f32;
    img.data.iter().map(|v| *v <= t).collect()
}

fn line_art(ctx: &Ctx, img: &Raster, f: &Frame) -> Vec<Polyline> {
    let min_len = ctx.int("min_contour_px", 10).max(0) as usize;
    let smooth = ctx.int("smooth_iterations", 0);
    let tolerance = pixel_tolerance(ctx.num("simplify_mm", 0.3), f.iw / f.w, 0.5);
    let trace = |c: &Vec<Pixel>| {
        let p = if c.len() < min_len { Vec::new() } else { closed_path(c, f, tolerance, smooth) };
        (p.len() >= 2).then_some(p)
    };
    let shapes: Vec<(Option<Polyline>, Vec<Polyline>)> = contour::find_shapes(&ink(ctx, img), img.w, img.h)
        .par_iter()
        .map(|(outer, holes)| (trace(outer), holes.iter().filter_map(trace).collect()))
        .collect();
    ctx.report(0.4);
    let fill = ctx.text("fill", "None");
    if fill == "None" {
        return shapes.into_iter().flat_map(|(outer, holes)| outer.into_iter().chain(holes)).collect();
    }
    // As in the original, filled shapes draw their outline but not the outlines of their holes.
    let shapes: Vec<(Polyline, Vec<Polyline>)> = shapes.into_iter().filter_map(|(outer, holes)| Some((outer?, holes))).collect();
    let spacing = ctx.num("fill_spacing_mm", 0.3).max(0.05);
    let angle = ctx.num("fill_angle", 45.0);
    let angles = match fill {
        "Solid" => vec![0.0],
        "Hatching" => vec![angle],
        "Cross-hatch" => vec![angle, angle + 90.0],
        _ => Vec::new(),
    };
    let fills: Vec<Polyline> = shapes
        .par_iter()
        .flat_map(|(outer, holes)| {
            let rings: Vec<&[Point]> = std::iter::once(outer).chain(holes).filter(|r| r.len() >= 3).map(Vec::as_slice).collect();
            let mut lines = Vec::new();
            if ctx.cancelled() || outer.len() < 3 {
                return lines;
            }
            for a in &angles {
                hatch(&rings, spacing, -a, &mut lines);
            }
            if fill == "Concentric" {
                lines = shrink(&rings, spacing);
            }
            lines
        })
        .collect();
    shapes.into_iter().map(|s| s.0).chain(fills).collect()
}

/// Outer edges of a shape shrunk by 1, 2, 3... times `spacing`: the lines that lie exactly
/// that far from its nearest side.
pub fn shrink(rings: &[&[Point]], spacing: f64) -> Vec<Polyline> {
    let cell = (spacing / 3.0).clamp(0.05, 0.2);
    let (lo, hi) = rings[0].iter().fold(([f64::MAX; 2], [f64::MIN; 2]), |(a, b), p| {
        ([a[0].min(p[0]), a[1].min(p[1])], [b[0].max(p[0]), b[1].max(p[1])])
    });
    if (hi[0] - lo[0]).min(hi[1] - lo[1]) <= 2.0 * spacing {
        return Vec::new();
    }
    let (x0, y0) = (lo[0] - 1.5 * cell, lo[1] - 1.5 * cell);
    let (w, h) = (((hi[0] - x0) / cell) as usize + 3, ((hi[1] - y0) / cell) as usize + 3);
    let at = |x: usize, y: usize| [x0 + x as f64 * cell, y0 + y as f64 * cell];

    // Distance from every inside node to the nearest side, spreading each side's number outwards.
    let sides: Vec<(Point, Point)> = rings.iter().flat_map(|r| r.iter().copied().zip(r.iter().copied().cycle().skip(1))).collect();
    let far = |p: Point, side: u32| {
        let (a, b) = sides[side as usize];
        let (dx, dy, px, py) = (b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]);
        let len = dx * dx + dy * dy;
        let t = if len > 0.0 { ((px * dx + py * dy) / len).clamp(0.0, 1.0) } else { 0.0 };
        (px - t * dx).hypot(py - t * dy) as f32
    };
    let mut near = vec![(f32::MAX, u32::MAX); w * h];
    let mut crossings: Vec<Vec<f64>> = vec![Vec::new(); h];
    for (s, (a, b)) in sides.iter().enumerate() {
        let span = |k: usize, start: f64, n: usize| {
            let i = |v: f64| ((v - start) / cell) as usize;
            i(a[k].min(b[k]))..=(i(a[k].max(b[k])) + 1).min(n - 1)
        };
        for y in span(1, y0, h) {
            let v = at(0, y)[1];
            if (a[1] <= v) != (b[1] <= v) {
                crossings[y].push(a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
            }
            for x in span(0, x0, w) {
                let d = far(at(x, y), s as u32);
                if d < near[y * w + x].0 {
                    near[y * w + x] = (d, s as u32);
                }
            }
        }
    }
    let mut visit = |x: usize, y: usize, from: &[(isize, isize)]| {
        for (dx, dy) in from {
            let (nx, ny) = (x as isize + dx, y as isize + dy);
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let (side, i) = (near[ny as usize * w + nx as usize].1, y * w + x);
            if side != u32::MAX && side != near[i].1 {
                let d = far(at(x, y), side);
                if d < near[i].0 {
                    near[i] = (d, side);
                }
            }
        }
    };
    for y in 0..h {
        (0..w).for_each(|x| visit(x, y, &[(-1, 0), (-1, -1), (0, -1), (1, -1)]));
        (0..w).rev().for_each(|x| visit(x, y, &[(1, 0)]));
    }
    for y in (0..h).rev() {
        (0..w).rev().for_each(|x| visit(x, y, &[(1, 0), (1, 1), (0, 1), (-1, 1)]));
        (0..w).for_each(|x| visit(x, y, &[(-1, 0)]));
    }
    let mut depth = vec![0f32; w * h];
    for (y, row) in crossings.iter_mut().enumerate() {
        row.sort_unstable_by(f64::total_cmp);
        for (x, d) in depth[y * w..][..w].iter_mut().enumerate() {
            if row.partition_point(|c| *c < at(x, y)[0]) % 2 == 1 {
                *d = near[y * w + x].0;
            }
        }
    }

    // Marching squares. A cell is smaller than `spacing`, so each grid edge crosses one level at
    // most, and going round a cell every stretch above the level enters and leaves by one edge.
    let mut next: HashMap<usize, usize> = HashMap::new();
    let mut starts = Vec::new();
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = y * w + x;
            let corner = [i, i + 1, i + w + 1, i + w];
            let top = corner.iter().fold(0f32, |m, c| m.max(depth[*c]));
            let level = (top as f64 / spacing).floor();
            let inside = corner.map(|c| depth[c] as f64 >= level * spacing);
            if level < 1.0 || inside == [true; 4] {
                continue;
            }
            let edge = [2 * i, 2 * (i + 1) + 1, 2 * (i + w), 2 * i + 1];
            for k in (0..4).filter(|k| !inside[*k] && inside[(k + 1) % 4]) {
                let leave = (1..4).map(|d| (k + d) % 4).find(|k| !inside[(k + 1) % 4]).expect("some corner is outside");
                next.insert(edge[k], edge[leave]);
                starts.push((level as usize, edge[k]));
            }
        }
    }
    starts.sort_by_key(|s| s.0);
    let mut out = Vec::new();
    for (level, first) in starts {
        let mut p: Polyline = Vec::new();
        let mut e = first;
        while let Some(to) = next.remove(&e) {
            let (i, j) = (e / 2, e / 2 + if e % 2 == 0 { 1 } else { w });
            let (a, b) = (depth[i] as f64, depth[j] as f64);
            let t = (level as f64 * spacing - a) / (b - a);
            let (p0, p1) = (at(i % w, i / w), at(j % w, j / w));
            p.push([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])]);
            e = to;
        }
        // Edges of holes run the other way round.
        let area: f64 = p.iter().zip(p.iter().cycle().skip(1)).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum();
        if p.len() >= 3 && area < 0.0 {
            p.push(p[0]);
            out.push(p);
        }
    }
    let mut out = optimize::simplify(&out, 0.01);
    out.retain(|p| p.len() > 3);
    out
}

fn skeleton(ctx: &Ctx, img: &Raster, f: &Frame) -> Vec<Polyline> {
    let mut mask = ink(ctx, img);
    let k = ctx.int("cleanup_kernel", 0);
    if k >= 1 {
        mask = contour::clean_up(&mask, img.w, img.h, k as usize);
    }
    contour::thin(&mut mask, img.w, img.h);
    ctx.report(0.6);
    let min_len = ctx.int("min_contour_px", 10).max(2) as usize;
    let tolerance = pixel_tolerance(ctx.num("simplify_mm", 0.3), f.iw / f.w, 0.5);
    let lines = contour::walk_lines(&mask, img.w, img.h)
        .iter()
        .filter(|c| c.len() >= min_len)
        .map(|c| if tolerance > 0.0 { to_mm(&contour::approx_poly(c, tolerance, false), f) } else { to_mm(c, f) })
        .filter(|p| p.len() >= 2)
        .collect();
    let mut lines = paths::merge_fragments(lines, ctx.num("merge_gap_mm", 0.5));
    for _ in 0..ctx.int("smooth_iterations", 0) {
        lines = lines.iter().map(chaikin).collect();
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinking_a_frame_follows_its_sides() {
        let square = |a: f64, b: f64| vec![[a, a], [b, a], [b, b], [a, b]];
        let (outer, hole) = (square(0.0, 20.0), square(8.0, 12.0));
        let rings = shrink(&[&outer, &hole], 1.5);
        // The frame is 8 wide, so two steps fit all round; the third only fits in its four corners.
        assert_eq!(rings.len(), 6);
        for (k, r) in rings.iter().take(2).enumerate() {
            let d = 1.5 * (k + 1) as f64;
            assert!(r.iter().all(|p| (p[0].min(p[1]).min(20.0 - p[0]).min(20.0 - p[1]) - d).abs() < 0.15), "{r:?}");
        }
        assert_eq!(shrink(&[&outer], 1.5).len(), 6);
    }
}
