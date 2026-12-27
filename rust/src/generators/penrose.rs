//! Penrose Tiling (P3): split golden triangles again and again, then pair them into rhombs.

use std::collections::{HashMap, HashSet};

use super::*;

const GOLDEN: f64 = 1.618033988749895;

#[derive(Clone, Copy)]
struct Triangle {
    thick: bool,
    at: [Point; 3],
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let mut triangles = start(ctx.text("initial_config", "Sun"));
    for _ in 0..ctx.int("subdivisions", 5).max(1) {
        if ctx.cancelled() {
            return Ok(Vec::new());
        }
        triangles = triangles.iter().rev().flat_map(split).collect();
    }
    let area @ [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let middle = [(x1 + x2) / 2.0 + ctx.num("x_offset_mm", 0.0), (y1 + y2) / 2.0 + ctx.num("y_offset_mm", 0.0)];
    let scale = (x2 - x1).min(y2 - y1) / 2.0;
    let (s, c) = ctx.num("rotation_deg", 0.0).to_radians().sin_cos();

    // Two triangles of one kind that share a long side make a rhomb.
    let mut index = HashMap::new();
    let mut sides: Vec<(Side, Vec<usize>)> = Vec::new();
    for (i, t) in triangles.iter().enumerate() {
        let [a, b, c] = t.at;
        for (p, q) in if t.thick { vec![(a, b), (a, c)] } else { vec![(b, c)] } {
            let k = *index.entry(side(p, q)).or_insert(sides.len());
            if k == sides.len() {
                sides.push((side(p, q), Vec::new()));
            }
            sides[k].1.push(i);
        }
    }
    sides.retain(|(_, t)| t.len() == 2 && triangles[t[0]].thick == triangles[t[1]].thick);

    let mode = ctx.text("render_mode", "Edges Only");
    let mut lines: Vec<Polyline> = Vec::new();
    if mode != "Arcs Only" {
        // Every outer side of a rhomb once, and never the diagonal between its halves.
        let mut done: HashSet<Side> = sides.iter().map(|s| s.0).collect();
        let mut paired: Vec<usize> = sides.iter().flat_map(|s| s.1.clone()).collect();
        paired.sort_unstable();
        paired.dedup();
        for i in paired {
            let [a, b, c] = triangles[i].at;
            lines.extend([(a, b), (b, c), (c, a)].into_iter().filter(|(p, q)| done.insert(side(*p, *q))).map(|(p, q)| vec![p, q]));
        }
    }
    if mode != "Edges Only" {
        for (shared, pair) in &sides {
            // The corners off the shared side, and the ends of that side.
            let [one, two] = [pair[0], pair[1]].map(|i| {
                let [a, b, c] = triangles[i].at;
                match (triangles[i].thick, side(a, b) == *shared) {
                    (false, _) => (a, [b, c]),
                    (true, true) => (c, [a, b]),
                    (true, false) => (b, [a, c]),
                }
            });
            let inside = [0, 1].map(|k| (one.0[k] + two.0[k] + one.1[0][k] + one.1[1][k]) / 4.0);
            lines.extend(one.1.map(|centre| arc(centre, one.0, two.0, inside)));
        }
    }
    for p in lines.iter_mut().flatten() {
        *p = [middle[0] + (p[0] * c - p[1] * s) * scale, middle[1] - (p[0] * s + p[1] * c) * scale];
    }
    Ok(crate::optimize::clip(&lines, area))
}

fn start(name: &str) -> Vec<Triangle> {
    let on = |angle: f64| [angle.cos(), angle.sin()];
    let (count, thick) = if name == "Dart" { (4, false) } else { (10, name == "Sun") };
    let corner = |i: i32| match name {
        "Dart" => [i as f64 * PI / 2.0, i as f64 * PI / 2.0 + PI / 5.0],
        _ => [(2 * i - 1) as f64 * PI / 10.0, (2 * i + 1) as f64 * PI / 10.0],
    };
    // Neighbours are mirror images.
    let turned = |i: i32, [b, c]: [Point; 2]| if i % 2 == 0 { [[0.0; 2], b, c] } else { [[0.0; 2], c, b] };
    (0..count).map(|i| Triangle { thick, at: turned(i, corner(i).map(on)) }).collect()
}

fn split(t: &Triangle) -> Vec<Triangle> {
    let [a, b, c] = t.at;
    let toward = |from: Point, to: Point| [0, 1].map(|k| from[k] + (to[k] - from[k]) / GOLDEN);
    let make = |thick, at| Triangle { thick, at };
    if t.thick {
        let (q, r) = (toward(b, a), toward(b, c));
        vec![make(true, [r, c, a]), make(true, [q, r, b]), make(false, [r, q, a])]
    } else {
        let p = toward(a, b);
        vec![make(false, [c, p, b]), make(true, [p, c, a])]
    }
}

type Side = [[i64; 2]; 2];

/// The same for a side whichever end comes first, and however its corners were rounded.
fn side(p: Point, q: Point) -> Side {
    let mut ends = [p, q].map(|e| e.map(|v| (v * 1e6).round_ties_even() as i64));
    ends.sort_unstable();
    ends
}

/// From `p` to `q` around `centre`, on the side where `inside` lies.
fn arc(centre: Point, p: Point, q: Point, inside: Point) -> Polyline {
    let polar = |e: Point| ((e[0] - centre[0]).hypot(e[1] - centre[1]), (e[1] - centre[1]).atan2(e[0] - centre[0]));
    let ((r1, from), (r2, to)) = (polar(p), polar(q));
    let r = (r1 + r2) / 2.0;
    let on = |angle: f64| [centre[0] + r * angle.cos(), centre[1] + r * angle.sin()];
    let away = |sweep: f64| {
        let m = on(from + sweep / 2.0);
        (m[0] - inside[0]).hypot(m[1] - inside[1])
    };
    let (left, right) = ((to - from).rem_euclid(TAU), -(from - to).rem_euclid(TAU));
    let sweep = if away(left) <= away(right) { left } else { right };
    (0..=12).map(|k| on(from + sweep * k as f64 / 12.0)).collect()
}
