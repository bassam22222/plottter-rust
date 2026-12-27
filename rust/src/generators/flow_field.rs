//! Flow Field: particles dropped at random that follow a field of directions.

use super::*;
use crate::noise;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let n = ctx.int("num_particles", 1000).max(0) as usize;
    let steps = ctx.int("max_steps", 100);
    let step = ctx.num("step_size_mm", 1.0);
    let (seed, layers) = (ctx.int("seed", 42), ctx.int("noise_octaves", 4) as i32);
    let (scale, range) = (ctx.num("noise_scale", 0.01), ctx.num("angle_range", TAU));
    let directions = ctx.int("quantize_directions", 0);
    let turn = ctx.num("quantize_offset_deg", 0.0).to_radians();
    let shape = ["sf_m", "sf_n1", "sf_n2", "sf_n3"].map(|k| ctx.num(k, if k == "sf_m" { 6.0 } else { 1.0 }));
    let superformula = ctx.text("field_mode", "Perlin Noise") == "Superformula";
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let centre = [x1 + (x2 - x1) * ctx.num("sf_center_x", 50.0) / 100.0, y1 + (y2 - y1) * ctx.num("sf_center_y", 50.0) / 100.0];
    let inside = |[x, y]: Point| x1 <= x && x <= x2 && y1 <= y && y <= y2;

    let direction = |[x, y]: Point| {
        let angle = if superformula {
            let a = (y - centre[1]).atan2(x - centre[0]);
            let r = radius(a, shape);
            a + PI / 2.0 + (radius(a + 0.01, shape) - r).atan2(r * 0.01)
        } else {
            noise::layered(x * scale, y * scale, layers, seed.rem_euclid(256) as usize) * range
        };
        if directions > 0 {
            let part = TAU / directions as f64;
            return ((angle - turn) / part).round_ties_even() * part + turn;
        }
        angle
    };
    let trail = |start: Point, next: &mut dyn FnMut(Point) -> Point| -> Polyline {
        let mut at = start;
        let mut line = vec![at];
        for _ in 0..steps {
            at = next(at);
            if !inside(at) {
                break;
            }
            line.push(at);
        }
        line
    };

    let mut rng = PyRandom::new(seed as u32);
    let start = |rng: &mut PyRandom| [rng.uniform(x1, x2), rng.uniform(y1, y2)];
    let mut trails: Vec<Polyline> = if ctx.flag("rectilinear", false) {
        // Every step draws random numbers, so these trails have to be made in order.
        let mut walk = |_| {
            let (from, mut last) = (start(&mut rng), None);
            trail(from, &mut |p| ragged_step(p, direction(p), step, &mut last, &mut rng))
        };
        (0..n).take_while(|_| !ctx.cancelled()).map(&mut walk).collect()
    } else {
        let starts: Vec<Point> = (0..n).map(|_| start(&mut rng)).collect();
        let follow = |p: Point| {
            let a = direction(p);
            [p[0] + step * a.cos(), p[1] + step * a.sin()]
        };
        starts.par_iter().filter(|_| !ctx.cancelled()).map(|p| trail(*p, &mut |p| follow(p))).collect()
    };
    trails.retain(|t| t.len() > 1);
    Ok(ctx.offset(trails))
}

/// A roughly horizontal or vertical step that mostly alternates between the two.
fn ragged_step(p: Point, angle: f64, step: f64, last: &mut Option<bool>, rng: &mut PyRandom) -> Point {
    let (sin, cos) = angle.sin_cos();
    let mut flat = cos.abs() >= sin.abs();
    if let Some(was_flat) = *last
        && rng.uniform(0.0, 1.0) < 0.72
    {
        flat = !was_flat;
    }
    *last = Some(flat);
    let mut along = if (if flat { cos } else { sin }) >= 0.0 { step } else { -step };
    if rng.uniform(0.0, 1.0) < 0.25 {
        along = -along;
    }
    let side = rng.uniform(-0.35, 0.35) * step;
    let (dx, dy) = if flat { (along, side) } else { (side, along) };
    [p[0] + (dx + rng.uniform(-0.5, 0.5)), p[1] + (dy + rng.uniform(-0.5, 0.5))]
}

/// Gielis' superformula: the outline's distance from the centre at an angle.
fn radius(angle: f64, [m, n1, n2, n3]: [f64; 4]) -> f64 {
    let (s, c) = (m * angle / 4.0).sin_cos();
    let base = c.abs().powf(n2) + s.abs().powf(n3);
    if base == 0.0 { 0.0 } else { base.powf(-1.0 / n1) }
}
