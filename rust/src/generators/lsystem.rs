//! L-System / Fractal: rewrite a string with rules, then let a turtle draw it.

use std::collections::HashMap;

use super::*;

/// The original cuts longer strings here and stops rewriting.
const LONGEST: usize = 2_000_000;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let rules = parse(ctx.text("rules", "F=F+F-F+F"));
    let text = expand(ctx.text("axiom", "F"), &rules, ctx.int("iterations", 4), ctx.cancel);
    let mut out = turtle(&text, ctx.num("angle_deg", 90.0).to_radians(), ctx.num("step_length_mm", 5.0));
    if out.is_empty() || ctx.cancelled() {
        return Ok(Vec::new());
    }
    let (middle, _) = extent(&out);
    let (s, c) = ctx.num("rotation_deg", 0.0).to_radians().sin_cos();
    for p in out.iter_mut().flatten() {
        let (x, y) = (p[0] - middle[0], p[1] - middle[1]);
        *p = [x * c - y * s, x * s + y * c];
    }
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let scale = match ctx.num("scale", 0.0) {
        0.0 => {
            let [w, h] = extent(&out).1.map(|v| if v == 0.0 { 1.0 } else { v });
            ((x2 - x1) / w).min((y2 - y1) / h) * 0.9
        }
        fixed => fixed,
    };
    for p in out.iter_mut().flatten() {
        *p = [p[0] * scale + (x1 + x2) / 2.0, p[1] * scale + (y1 + y2) / 2.0];
    }
    Ok(ctx.offset(out))
}

/// Middle and size of the box around the lines.
fn extent(lines: &[Polyline]) -> ([f64; 2], [f64; 2]) {
    let sides = [0, 1].map(|a| lines.iter().flatten().fold((f64::MAX, f64::MIN), |(lo, hi), p| (lo.min(p[a]), hi.max(p[a]))));
    (sides.map(|(lo, hi)| (lo + hi) / 2.0), sides.map(|(lo, hi)| hi - lo))
}

/// `F=F+G;G=F-G`
fn parse(rules: &str) -> HashMap<char, Vec<char>> {
    let rule = |part: &str| {
        let (from, to) = part.split_once('=')?;
        let mut from = from.trim().chars();
        // Only single letters can ever match.
        Some((from.next().filter(|_| from.next().is_none())?, to.trim().chars().collect()))
    };
    rules.split(';').filter_map(rule).collect()
}

fn expand(axiom: &str, rules: &HashMap<char, Vec<char>>, times: i64, cancel: &AtomicBool) -> Vec<char> {
    let mut text: Vec<char> = axiom.chars().collect();
    for _ in 0..times {
        let mut next = Vec::new();
        for c in &text {
            match rules.get(c) {
                Some(to) => next.extend(to),
                None => next.push(*c),
            }
            if next.len() > LONGEST {
                next.truncate(LONGEST);
                return next;
            }
        }
        text = next;
        if cancel.load(Relaxed) {
            break;
        }
    }
    text
}

fn turtle(text: &[char], turn: f64, step: f64) -> Vec<Polyline> {
    let (mut at, mut heading) = ([0.0, 0.0], -PI / 2.0);
    let (mut saved, mut out, mut line) = (Vec::new(), Vec::new(), Polyline::new());
    for c in text {
        match c {
            'F' | 'G' | 'f' | 'g' => {
                let next = [at[0] + step * heading.cos(), at[1] + step * heading.sin()];
                if c.is_ascii_lowercase() {
                    out.push(std::mem::take(&mut line));
                } else {
                    if line.is_empty() {
                        line.push(at);
                    }
                    line.push(next);
                }
                at = next;
            }
            '+' => heading += turn,
            '-' => heading -= turn,
            '[' => saved.push((at, heading)),
            ']' => {
                if let Some(back) = saved.pop() {
                    out.push(std::mem::take(&mut line));
                    (at, heading) = back;
                }
            }
            _ => {}
        }
    }
    out.push(line);
    out.retain(|l| !l.is_empty());
    out
}
