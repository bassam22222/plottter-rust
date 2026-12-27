//! XDoG and Coherent Lines (FDoG): difference-of-Gaussians edge images traced into paths.

use super::circular_scribble::chaikin;
use super::*;
use crate::{contour, paths};

pub fn xdog(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?.map(|v| v / 255.0);
    let sigma = ctx.num("sigma", 1.0);
    let ink = soft_dog(&grey, sigma, sigma * ctx.num("k", 1.6), ctx.num("phi", 100.0), ctx.num("epsilon", 0.01));
    Ok(trace_ink(ctx, &ink))
}

pub fn fdog(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?.map(|v| v / 255.0);
    let (etf, rounds) = (ctx.int("etf_iterations", 3).max(1), ctx.int("fdog_iterations", 1).max(1));
    let ink = flow_dog(ctx, grey, ctx.num("sigma_c", 1.0), ctx.num("rho", 3.0), ctx.num("sigma_m", 3.0), etf as usize, rounds);
    Ok(ink.map_or(Vec::new(), |ink| trace_ink(ctx, &ink)))
}

/// Difference of Gaussians on an image smoothed along its edges. None when cancelled.
pub fn flow_dog(ctx: &Ctx, mut img: Raster, sigma_c: f64, rho: f64, sigma_m: f64, etf: usize, rounds: i64) -> Option<Raster> {
    let (tx, ty) = compute_etf(&img, sigma_m, etf);
    ctx.report(0.2);
    for _ in 0..rounds {
        if ctx.cancelled() {
            return None;
        }
        img = soft_dog(&smooth_along(&img, &tx, &ty, sigma_m), sigma_c, sigma_c * rho, 200.0, -0.01);
    }
    Some(img)
}

/// Difference of two blurs through a soft threshold: 1 is paper, towards 0 is ink.
pub fn soft_dog(img: &Raster, narrow: f64, wide: f64, phi: f64, epsilon: f64) -> Raster {
    let (phi, epsilon) = (phi as f32, epsilon as f32);
    img.blur(narrow).zip(&img.blur(wide), |a, b| {
        let d = a - b;
        if d >= epsilon { 1.0 } else { 1.0 + (phi * (d - epsilon)).tanh() }
    })
}

/// Gaussian average along the local edge direction.
fn smooth_along(img: &Raster, tx: &Raster, ty: &Raster, sigma: f64) -> Raster {
    let reach = ((2.5 * sigma).ceil() as i32).max(2);
    let kernel: Vec<(f32, f32)> = (-reach..=reach).map(|d| (d as f32, (-0.5 * (d as f32 / sigma as f32).powi(2)).exp())).collect();
    let total: f32 = kernel.iter().map(|k| k.1).sum();
    let (w, h) = (img.w, img.h);
    let at = |x: usize, y: usize| img.data[y * w + x];
    let data = (0..w * h)
        .into_par_iter()
        .with_min_len(w)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let mut sum = 0f32;
            for (d, k) in &kernel {
                let sx = (x + d * tx.data[i]).clamp(0.0, (w - 1) as f32);
                let sy = (y + d * ty.data[i]).clamp(0.0, (h - 1) as f32);
                let (x0, y0) = (sx as usize, sy as usize);
                let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
                sum += k
                    * (at(x0, y0) * (1.0 - fx) * (1.0 - fy) + at(x1, y0) * fx * (1.0 - fy) + at(x0, y1) * (1.0 - fx) * fy + at(x1, y1) * fx * fy);
            }
            sum / total
        })
        .collect();
    Raster { w, h, data }
}

/// Turn an ink image into simplified, joined and optionally smoothed paths.
fn trace_ink(ctx: &Ctx, ink: &Raster) -> Vec<Polyline> {
    let (w, h, f) = (ink.w, ink.h, ctx.frame(ink));
    ctx.report(0.4);
    let mut paper: Vec<bool> = if ctx.flag("adaptive_threshold", false) {
        let block = ((w.min(h) as f64 * 0.02) as usize | 1).max(3);
        ink.map(|v| (v * 255.0).clamp(0.0, 255.0).trunc()).above_local_mean(block, ctx.num("adaptive_c", 5.0))
    } else {
        ink.data.iter().map(|v| *v >= 0.5).collect()
    };
    let centerline = ctx.flag("centerline", false);
    if centerline {
        paper.iter_mut().for_each(|p| *p = !*p);
        contour::thin(&mut paper, w, h);
        paper.iter_mut().for_each(|p| *p = !*p);
    }
    ctx.report(0.6);
    let min_len = ctx.int("min_contour_length", 10).max(0) as usize;
    let tolerance = ctx.num("simplify_tolerance_mm", 0.5) * f.iw / f.w;
    let smooth = ctx.int("smooth_iterations", 0);
    let mut out: Vec<Polyline> = contour::find_contours(&paper, w, h)
        .par_iter()
        .filter(|c| c.len() >= min_len)
        .map(|c| contour::approx_poly(c, tolerance, false))
        .filter(|c| c.len() >= 2)
        .map(|c| {
            let mut p: Polyline = c.iter().map(|(x, y)| f.mm(*x as f64, *y as f64)).collect();
            for _ in 0..smooth {
                p = chaikin(&p);
            }
            p
        })
        .collect();
    ctx.report(0.9);
    if ctx.cancelled() {
        return Vec::new();
    }
    if centerline {
        out = paths::merge_fragments(out, ctx.num("merge_gap_mm", 0.5));
    }
    out = paths::close_gaps(out, ctx.num("close_gaps_mm", 2.0));
    if ctx.flag("smooth_curves", false) {
        out = paths::fit_curves(out, ctx.num("curve_tolerance_mm", 0.5));
    }
    ctx.offset(out)
}
