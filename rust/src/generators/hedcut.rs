//! Hedcut: newspaper-style portraits from outlines, stippled midtones and hatched shadows.

use super::contour_lines::{closed_path, pixel_tolerance};
use super::stipple::{Pixels, relax, scatter, thin_out};
use super::*;
use crate::contour;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let f = ctx.frame(&grey);
    let shadow = ctx.int("shadow_threshold", 80).clamp(0, 127) as f32;
    let highlight = (ctx.int("highlight_threshold", 200) as f32).clamp(shadow + 1.0, 255.0);
    let mut out = outlines(ctx, &grey, &f);
    ctx.report(0.4);
    let midtones = grey.map(|v| if v > highlight || v < shadow { 255.0 } else { v });
    out.extend(stipple(ctx, &grey, &midtones, &f));
    ctx.report(0.8);

    let spacing = ctx.num("hatch_spacing_mm", 0.5);
    let angle = ctx.num("hatch_angle", 45.0);
    let below = |limit: f32| grey.map(|v| if v >= limit { 255.0 } else { v });
    out.extend(parallel_hatch(ctx, &below(shadow), f, angle, spacing, spacing * 4.0));
    if ctx.flag("cross_hatch_shadows", false) {
        out.extend(parallel_hatch(ctx, &below((shadow / 2.0).floor()), f, (angle + 45.0) % 180.0, spacing, spacing * 3.0));
    }
    Ok(ctx.offset(out))
}

fn outlines(ctx: &Ctx, grey: &Raster, f: &Frame) -> Vec<Polyline> {
    let sigma = ctx.num("edge_sigma", 1.0);
    let paper: Vec<bool> = match ctx.text("edge_method", "XDoG") {
        "Canny" => {
            let s = sigma.max(0.1);
            grey.canny((50.0 / s).trunc().max(10.0), (150.0 / s).trunc().max(20.0)).data.iter().map(|v| *v == 0.0).collect()
        }
        method => {
            let unit = grey.map(|v| v / 255.0);
            let ink = if method == "FDoG" {
                dog::flow_dog(ctx, unit, sigma, 1.6, (sigma * 2.0).max(0.5), 3, 1)
            } else {
                Some(dog::soft_dog(&unit, sigma, sigma * 1.6, 100.0, 0.01))
            };
            let Some(ink) = ink else { return Vec::new() };
            ink.data.iter().map(|v| *v >= 0.5).collect()
        }
    };
    let min_len = ctx.int("edge_min_len", 10).max(1) as usize;
    let tolerance = pixel_tolerance(ctx.num("edge_simplify_mm", 0.3), f.iw / f.w, 1.0);
    contour::find_contours(&paper, grey.w, grey.h)
        .par_iter()
        .filter(|c| c.len() >= min_len)
        // Here the shortest length counts the points left after simplifying.
        .filter(|c| tolerance == 0.0 || contour::approx_poly(c, tolerance, true).len() >= min_len)
        .map(|c| closed_path(c, f, tolerance, 1))
        .collect()
}

fn stipple(ctx: &Ctx, grey: &Raster, midtones: &Raster, f: &Frame) -> Vec<Polyline> {
    let n = ctx.int("stipple_points", 5000).max(0) as usize;
    if n == 0 || midtones.data.iter().all(|v| *v >= 255.0) {
        return Vec::new();
    }
    // Projects from older versions store one size for all dots.
    let (a, big) = (ctx.num("dot_size_mm", ctx.num("min_dot_size_mm", 0.2)), ctx.num("dot_size_mm", ctx.num("max_dot_size_mm", 0.8)));
    let small = a.min(big);
    let gamma = ctx.num("dot_size_gamma", 1.0);
    let filled = ctx.text("dot_style", "Outline") == "Filled";
    let pen = Some(ctx.num("pen_width_mm", 0.3)).filter(|p| *p > 0.0).unwrap_or(0.3);
    let pixels = Pixels::new(midtones, 400, None);
    let points = relax(ctx, scatter(midtones, n, &mut PyRandom::new(42)), &pixels, ctx.int("stipple_iterations", 20), 0.5);
    let mut out = Vec::new();
    for [x, y] in thin_out(points, big * 2.0 * f.iw / f.w) {
        let light = (grey.at(x as usize, y as usize) / 255.0).powf(gamma);
        let r = big - light * (big - small);
        let c = [f.x1 + x / f.iw * f.w, f.y1 + y / f.ih * f.h];
        let ring = |r: f64| -> Polyline {
            (0..=8).map(|k| (TAU * (k % 8) as f64 / 8.0).sin_cos()).map(|(s, co)| [c[0] + r * co, c[1] + r * s]).collect()
        };
        out.push(ring(r));
        let mut inner = r - pen;
        while filled && inner > pen / 2.0 {
            out.push(ring(inner));
            inner -= pen;
        }
    }
    out
}
