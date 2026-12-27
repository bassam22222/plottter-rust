//! Spiral: one line winding out from the centre that swings wider where the picture is dark.

use super::*;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let f = ctx.frame(&grey);
    let centre = [f.x1 + ctx.num("center_x_pct", 50.0) / 100.0 * f.w, f.y1 + ctx.num("center_y_pct", 50.0) / 100.0 * f.h];
    let corners = [(f.x1, f.y1), (f.x2, f.y1), (f.x1, f.y2), (f.x2, f.y2)];
    let reach = corners.iter().map(|c| ((c.0 - centre[0]).powi(2) + (c.1 - centre[1]).powi(2)).sqrt()).fold(0.0, f64::max);
    let (gap, step) = (ctx.num("ring_spacing_mm", 3.0), ctx.num("step_size_mm", 0.5));
    if gap <= 0.0 || step <= 0.0 {
        return Ok(Vec::new());
    }
    let swing = ctx.num("amplitude", 0.8) * gap / 2.0;
    let wave = ctx.text("oscillation_mode", "Sawtooth");
    let speed = ctx.flag("variable_velocity", true).then(|| (ctx.num("min_velocity", 0.8), ctx.num("max_velocity", 3.0)));
    let white = ctx.flag("skip_white", true).then(|| ctx.int("white_threshold", 240) as f64);
    let joined = ctx.flag("connected_lines", true);

    let mut out = Vec::new();
    let mut line: Polyline = Vec::new();
    let mut angle = step * TAU / gap;
    let (mut travelled, mut last) = (0.0, None);
    for i in 0u64.. {
        let r = gap * angle / TAU;
        if r > reach || (i % 1024 == 0 && ctx.cancelled()) {
            break;
        }
        let (s, c) = angle.sin_cos();
        let [x, y] = [centre[0] + r * c, centre[1] + r * s];
        let here = light(&grey, (x - f.x1) / f.w * (f.iw - 1.0), (y - f.y1) / f.h * (f.ih - 1.0));
        let tone = (here + last.unwrap_or(here)) / 2.0;
        last = Some(here);
        let blank = white.is_some_and(|limit| tone > limit);
        if blank && !joined {
            out.push(std::mem::take(&mut line));
        } else {
            let side = match wave {
                _ if blank => 0.0,
                "Sine" => (TAU * travelled / gap).sin(),
                "Square" if travelled / gap % 1.0 < 0.5 => 1.0,
                "Square" => -1.0,
                _ if i % 2 == 0 => 1.0,
                _ => -1.0,
            };
            let d = swing * (1.0 - tone / 255.0) * side;
            line.push([x + c * d, y + s * d]);
        }
        // Take longer steps through light areas.
        let pace = speed.map_or(1.0, |(slow, fast)| slow + (1.0 - (tone / 255.0 * PI / 2.0).cos()) * (fast - slow));
        travelled += step * pace;
        angle += step * pace / r;
    }
    out.push(line);
    out.retain(|l| l.len() >= 2);
    Ok(ctx.offset(out))
}

/// Bilinear brightness that, like the original, runs on in a straight line past the left and
/// top sides of the picture.
fn light(img: &Raster, px: f64, py: f64) -> f64 {
    let (x0, y0) = ((px.max(0.0) as usize).min(img.w - 1), (py.max(0.0) as usize).min(img.h - 1));
    let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
    let (fx, fy) = (px.fract(), py.fract());
    img.at(x0, y0) * (1.0 - fx) * (1.0 - fy) + img.at(x1, y0) * fx * (1.0 - fy) + img.at(x0, y1) * (1.0 - fx) * fy + img.at(x1, y1) * fx * fy
}
