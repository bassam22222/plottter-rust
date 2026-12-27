//! Tonal Art Maps: short strokes placed once at random; darker tones reveal more of them.

use std::f64::consts::FRAC_PI_2;

use super::*;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?.map(|v| v / 255.0);
    let f = ctx.frame(&grey);
    if f.w <= 0.0 || f.h <= 0.0 {
        return Ok(Vec::new());
    }
    let fixed = ctx.num("stroke_angle", 45.0).to_radians();
    let field = match ctx.text("orientation_mode", "fixed") {
        "gradient" => {
            let (gx, gy) = grey.sobel(5);
            Some(gy.zip(&gx, f32::atan2))
        }
        "etf" => {
            let (tx, ty) = compute_etf(&grey, ctx.num("etf_kernel_radius", 5.0), ctx.int("etf_iterations", 3).max(1) as usize);
            Some(ty.zip(&tx, f32::atan2))
        }
        _ => None,
    };
    ctx.report(0.3);
    let levels = ctx.int("num_tone_levels", 6).max(1) as usize;
    let mut out = strokes(ctx, &grey, f, &|x, y| angle_at(&field, f, x, y).unwrap_or(fixed), levels, 0, 42);
    ctx.report(0.6);
    if ctx.flag("cross_hatch", false) && !ctx.cancelled() {
        let from = (ctx.num("cross_hatch_threshold", 0.5) * levels as f64).clamp(0.0, levels as f64 - 1.0) as usize;
        let across = |x: f64, y: f64| angle_at(&field, f, x, y).unwrap_or(fixed) + FRAC_PI_2;
        out.extend(strokes(ctx, &grey, f, &across, levels, from, 123));
    }
    Ok(ctx.offset(out))
}

/// Orientation field at a position in mm from the image corner.
fn angle_at(field: &Option<Raster>, f: Frame, x: f64, y: f64) -> Option<f64> {
    let field = field.as_ref()?;
    let (mx, my) = (f.iw - 1.0, f.ih - 1.0);
    Some(field.sample((x / f.w * mx).clamp(0.0, mx), (y / f.h * my).clamp(0.0, my)))
}

/// One layer of strokes. Those belonging to tone levels below `from` are left out.
fn strokes(ctx: &Ctx, grey: &Raster, f: Frame, angle: &(dyn Fn(f64, f64) -> f64 + Sync), levels: usize, from: usize, seed: u64) -> Vec<Polyline> {
    // One jittered candidate per grid cell, then shuffled.
    let wanted = ((f.w * f.h * ctx.num("stroke_density", 1.5).max(1e-9)).ceil() as usize).max(levels);
    let cell = (f.w * f.h / wanted as f64).sqrt().max(0.001);
    let (nx, ny) = (((f.w / cell).ceil() as usize).max(1), ((f.h / cell).ceil() as usize).max(1));
    let mut rng = Pcg64::new(seed);
    let mut spots = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            let x = rng.uniform(ix as f64 * f.w / nx as f64, (ix + 1) as f64 * f.w / nx as f64);
            let y = rng.uniform(iy as f64 * f.h / ny as f64, (iy + 1) as f64 * f.h / ny as f64);
            spots.push([x.clamp(0.0, f.w), y.clamp(0.0, f.h)]);
        }
    }
    let order = rng.permutation(spots.len());

    // How many of the shuffled strokes each tone level shows.
    let n = spots.len();
    let mut sizes: Vec<usize> = Vec::with_capacity(levels);
    for k in 0..levels {
        let share = (n as f64 * (k + 1) as f64 / levels as f64).round_ties_even() as usize;
        let prev = sizes.last().copied().unwrap_or(0);
        sizes.push(if k == levels - 1 { n } else { share.max(prev + 1).min(n - (levels - 1 - k)) });
    }
    let skip = if from > 0 { sizes[from - 1] } else { 0 };

    let curve = ctx.text("density_curve", "linear");
    let length = ctx.num("stroke_length_mm", 5.0).max(0.0);
    let bend = ctx.num("curvature", 0.0).clamp(0.0, 1.0);
    let place = |[x, y]: Point| [x + f.x1, y + f.y1];
    order[skip..]
        .par_iter()
        .enumerate()
        .filter_map(|(i, &spot)| {
            let [x, y] = spots[spot];
            let px = (x / f.w * (f.iw - 1.0)).clamp(0.0, f.iw - 1.0).round_ties_even() as usize;
            let py = (y / f.h * (f.ih - 1.0)).clamp(0.0, f.ih - 1.0).round_ties_even() as usize;
            let dark = 1.0 - grey.at(px, py);
            let tone = match curve {
                "quadratic" => dark.sqrt(),
                "logarithmic" => (dark * (E - 1.0)).ln_1p(),
                _ => dark,
            };
            let born = sizes.partition_point(|s| *s < skip + i + 1);
            if tone * levels as f64 <= born as f64 {
                return None;
            }
            let a = angle(x, y);
            let (s, c) = a.sin_cos();
            let half = length / 2.0;
            let start = [x - c * half, y - s * half];
            if bend <= 0.0 {
                return Some(vec![place(start), place([x + c * half, y + s * half])]);
            }
            let mut p = start;
            let mut line = vec![place(p)];
            for _ in 0..6 {
                let (s, c) = (a * (1.0 - bend) + angle(p[0], p[1]) * bend).sin_cos();
                p = [p[0] + c * length / 6.0, p[1] + s * length / 6.0];
                line.push(place(p));
            }
            Some(line)
        })
        .collect()
}
