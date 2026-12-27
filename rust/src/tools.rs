//! Tools that rework the finished paths of a layer.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::LazyLock;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::generators::{Param, Values};
use crate::model::{Canvas, Point, Polyline};
use crate::noise::perlin;
use crate::paths;
use crate::raster::Colour;
use crate::rng::PyRandom;

pub struct Tool {
    pub name: &'static str,
    pub about: &'static str,
    pub params: Vec<Param>,
    run: fn(&[Polyline], &Settings) -> Vec<Polyline>,
}

struct Settings<'a>(&'a Tool, &'a Values);

impl Settings<'_> {
    fn value(&self, name: &str) -> &Value {
        let default = || &self.0.params.iter().find(|p| p.name == name).expect("a setting of this tool").default;
        self.1.get(name).unwrap_or_else(default)
    }
    /// Kept within the range of the slider: a spacing of nothing would never end.
    fn num(&self, name: &str) -> f64 {
        let p = self.0.params.iter().find(|p| p.name == name).expect("a setting of this tool");
        self.value(name).as_f64().or(p.default.as_f64()).unwrap_or(p.min).clamp(p.min, p.max)
    }
    fn is(&self, name: &str, choice: &str) -> bool {
        self.value(name) == choice
    }
}

impl Tool {
    pub fn defaults(&self) -> Values {
        self.params.iter().map(|p| (p.name.clone(), p.default.clone())).collect()
    }
    pub fn run(&self, paths: &[Polyline], values: &Values) -> Vec<Polyline> {
        (self.run)(paths, &Settings(self, values))
    }
}

pub fn find(name: &str) -> Option<&'static Tool> {
    TOOLS.iter().find(|t| t.name.eq_ignore_ascii_case(name))
}

pub static TOOLS: LazyLock<Vec<Tool>> = LazyLock::new(|| {
    let number = |name: &str, label: &str, range: [f64; 3], default: f64, about: &str| Param {
        name: name.into(),
        label: label.into(),
        kind: "FloatParam".into(),
        default: default.into(),
        description: about.into(),
        min: range[0],
        max: range[1],
        step: range[2],
        ..Param::blank()
    };
    let whole = |name: &str, label: &str, max: f64, default: i64| Param { kind: "IntParam".into(), default: default.into(), ..number(name, label, [1.0, max, 1.0], 0.0, "") };
    let choice = |name: &str, label: &str, choices: &[&str], about: &str| Param {
        kind: "ChoiceParam".into(),
        default: choices[0].into(),
        choices: choices.iter().map(|c| c.to_string()).collect(),
        ..number(name, label, [0.0; 3], 0.0, about)
    };
    vec![
        Tool {
            name: "Merge",
            about: "Joins lines whose ends are close, so the pen lifts less often.",
            params: vec![number("threshold_mm", "Largest gap (mm)", [0.1, 10.0, 0.1], 0.5, "Ends no further apart than this are joined")],
            run: |p, s| paths::merge_fragments(p.to_vec(), s.num("threshold_mm")),
        },
        Tool {
            name: "Weld",
            about: "Removes lines that would be drawn twice in the same place.",
            params: vec![number("tolerance_mm", "Tolerance (mm)", [0.01, 2.0, 0.01], 0.1, "Lines closer than this at both ends count as the same")],
            run: |p, s| weld(p, s.num("tolerance_mm"), false),
        },
        Tool {
            name: "Remove short",
            about: "Removes lines that are too short to matter.",
            params: vec![number("min_length_mm", "Shortest to keep (mm)", [0.1, 20.0, 0.1], 0.5, "")],
            run: |p, s| p.iter().filter(|l| length(l) >= s.num("min_length_mm")).cloned().collect(),
        },
        Tool {
            name: "Smooth",
            about: "Replaces rough lines by curves and keeps sharp corners.",
            params: vec![number("tolerance_mm", "Tolerance (mm)", [0.02, 5.0, 0.01], 0.2, "How far the curve may stray from the line")],
            run: |p, s| p.par_iter().flat_map_iter(|l| paths::fit_curves(vec![l.clone()], s.num("tolerance_mm"))).collect(),
        },
        Tool {
            name: "Offset",
            about: "Draws lines beside the lines, at an even distance.",
            params: vec![
                number("distance_mm", "Distance (mm)", [0.1, 10.0, 0.1], 0.5, ""),
                choice("sides", "Sides", &["Both", "Left / outside", "Right / inside"], "Left and right as the line runs; outside and inside for closed shapes"),
                whole("count", "Lines per side", 10.0, 1),
                choice("join_style", "Corners", &["Round", "Mitre", "Bevel"], ""),
                Param { kind: "BoolParam".into(), default: true.into(), ..number("include_original", "Keep the original lines", [0.0; 3], 0.0, "") },
            ],
            run: offset,
        },
        Tool {
            name: "Taper",
            about: "Makes lines thick in the middle and thin at the ends.",
            params: vec![
                number("max_width_mm", "Largest width (mm)", [0.1, 5.0, 0.1], 1.0, ""),
                number("fade_fraction", "Length of the ends", [0.0, 0.5, 0.01], 0.15, "Part of the line that each end takes to grow thick"),
                choice("fill_mode", "Style", &["Outline", "Filled"], ""),
                Param { visible_when: json!({"fill_mode": ["Filled"]}).as_object().cloned(), ..number("fill_spacing_mm", "Fill spacing (mm)", [0.1, 2.0, 0.05], 0.3, "") },
            ],
            run: |p, s| p.par_iter().flat_map_iter(|l| taper(l, s)).collect(),
        },
        Tool {
            name: "Dots",
            about: "Draws lines as rows of small circles.",
            params: vec![
                number("stipple_spacing_mm", "Spacing (mm)", [0.1, 50.0, 0.1], 1.0, ""),
                number("stipple_size_mm", "Radius (mm)", [0.05, 5.0, 0.05], 0.3, ""),
                number("stipple_randomness", "Randomness", [0.0, 1.0, 0.05], 0.2, "Varies the place and size of the dots"),
            ],
            run: |p, s| p.par_iter().enumerate().flat_map_iter(|(i, l)| dots(l, s, i)).collect(),
        },
        Tool {
            name: "Several strokes",
            about: "Draws every line a few times with a loose hand.",
            params: vec![
                whole("stroke_count", "Strokes", 20.0, 3),
                number("stroke_spread_mm", "Spread (mm)", [0.0, 10.0, 0.1], 0.5, ""),
                number("stroke_noise", "Wobble", [0.0, 1.0, 0.05], 0.3, ""),
            ],
            run: |p, s| p.par_iter().enumerate().flat_map_iter(|(i, l)| strokes(l, s, i)).collect(),
        },
        Tool {
            name: "Broad nib",
            about: "Draws the edges of a line written with a flat pen.",
            params: vec![
                number("nib_angle", "Nib angle", [0.0, 180.0, 5.0], 45.0, "Lines in this direction stay thin"),
                number("nib_width_mm", "Largest width (mm)", [0.1, 20.0, 0.1], 1.5, ""),
                number("min_width_mm", "Smallest width (mm)", [0.01, 10.0, 0.05], 0.2, ""),
            ],
            run: |p, s| p.par_iter().flat_map_iter(|l| nib(l, s)).collect(),
        },
    ]
});

fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

pub fn length(line: &[Point]) -> f64 {
    line.windows(2).map(|w| distance(w[0], w[1])).sum()
}

/// Drop every segment that an earlier path, or with `own` also the same one, has already drawn.
fn weld(paths: &[Polyline], tolerance: f64, own: bool) -> Vec<Polyline> {
    if paths.len() < 2 && !own {
        return paths.to_vec();
    }
    let near = |a: Point, b: Point| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) <= tolerance * tolerance;
    let cell = |s: &[Point]| [0, 1].map(|k| ((s[0][k] + s[1][k]) * 0.5 / tolerance).floor() as i64);
    // By the middle of the segment.
    let mut drawn: HashMap<[i64; 2], Vec<[Point; 2]>> = HashMap::new();
    let mut out = Vec::new();
    for path in paths {
        let twice = |s: &[Point], drawn: &HashMap<[i64; 2], Vec<[Point; 2]>>| {
            let [x, y] = cell(s);
            let around = (-1..=1).flat_map(|i| (-1..=1).map(move |j| [x + i, y + j])).filter_map(|c| drawn.get(&c)).flatten();
            around.into_iter().any(|[a, b]| near(s[0], *a) && near(s[1], *b) || near(s[0], *b) && near(s[1], *a))
        };
        let keep: Vec<bool> = path.windows(2).map(|s| own || !twice(s, &drawn)).collect();
        let mut line = Polyline::new();
        for (s, keep) in path.windows(2).zip(keep) {
            if !keep || own && twice(s, &drawn) {
                out.push(std::mem::take(&mut line));
                continue;
            }
            drawn.entry(cell(s)).or_default().push([s[0], s[1]]);
            if line.is_empty() {
                line.push(s[0]);
            }
            line.push(s[1]);
        }
        out.push(line);
    }
    out.retain(|l| !l.is_empty());
    out
}

/// Drop the parts of lines that lie on parts before them, even where their points differ.
fn once(lines: &[Polyline]) -> Vec<Polyline> {
    const SAME: f64 = 0.02;
    // Parts of one line this near each other are its corners.
    const APART: f64 = 1.0;
    let step = (lines.iter().map(|l| length(l)).sum::<f64>() / 5e5).max(0.1);
    let mut kept: HashMap<[i64; 2], Vec<([Point; 2], f64)>> = HashMap::new();
    let cell = |p: Point| p.map(|v| (v / (step + SAME)).floor() as i64);
    let (mut out, mut run) = (Vec::new(), 0.0);
    for l in lines {
        let mut line = Polyline::new();
        for w in l.windows(2) {
            let n = (distance(w[0], w[1]) / step).ceil().max(1.0);
            let at = |k: f64| [0, 1].map(|i| w[0][i] + k / n * (w[1][i] - w[0][i]));
            for k in 0..n as usize {
                let (a, m, b) = (at(k as f64), at(k as f64 + 0.5), at(k as f64 + 1.0));
                run += distance(a, b);
                let [x, y] = cell(m);
                let mut near = (-1..=1).flat_map(|i| (-1..=1).map(move |j| [x + i, y + j])).filter_map(|c| kept.get(&c)).flatten();
                let covered = near.any(|([p, q], then)| {
                    let d = [q[0] - p[0], q[1] - p[1]];
                    let t = (((m[0] - p[0]) * d[0] + (m[1] - p[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-18)).clamp(0.0, 1.0);
                    run - then > APART && distance(m, [p[0] + t * d[0], p[1] + t * d[1]]) < SAME
                });
                if covered {
                    out.push(std::mem::take(&mut line));
                    continue;
                }
                kept.entry([x, y]).or_default().push(([a, b], run));
                if line.is_empty() {
                    line.push(a);
                }
                line.push(b);
            }
        }
        out.push(line);
        run += 2.0 * APART;
    }
    out.retain(|l| length(l) > SAME);
    crate::optimize::simplify(&out, 0.002)
}

// --- lines beside lines ------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
pub enum Join {
    Round,
    Mitre,
    Bevel,
}

fn is_closed(line: &[Point]) -> bool {
    line.len() > 3 && distance(line[0], line[line.len() - 1]) < 1e-9
}

fn offset(paths: &[Polyline], s: &Settings) -> Vec<Polyline> {
    let join = if s.is("join_style", "Mitre") { Join::Mitre } else if s.is("join_style", "Bevel") { Join::Bevel } else { Join::Round };
    let first = !s.is("sides", "Right / inside");
    let second = !s.is("sides", "Left / outside");
    let around = |line: &Polyline| {
        let mut out = Vec::new();
        // `beside` counts to the right as seen on the page, which is into a shape that runs clockwise.
        let area: f64 = line.windows(2).map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1]).sum();
        let right = if is_closed(line) && area < 0.0 { -1.0 } else { 1.0 };
        for (_, side) in [(first, -right), (second, right)].into_iter().filter(|(on, _)| *on) {
            for i in 1..=s.num("count") as usize {
                out.extend(beside(line, side * i as f64 * s.num("distance_mm"), join));
            }
        }
        // A line that runs over itself has the same lines beside it each time.
        let again = length(line) - weld(std::slice::from_ref(line), 1e-3, true).iter().map(|l| length(l)).sum::<f64>();
        let mut out = if again > 0.01 { once(&out) } else { out };
        if s.value("include_original").as_bool().unwrap_or(true) {
            out.insert(0, line.clone());
        }
        out
    };
    paths.par_iter().filter(|l| l.len() > 1).flat_map_iter(around).collect()
}

/// Which segments pass near a place.
struct Near {
    cell: f64,
    map: HashMap<[i64; 2], Vec<usize>>,
}

impl Near {
    /// Finds everything within `reach`.
    fn new(segments: &[[Point; 2]], reach: f64) -> Self {
        // Not much smaller than the segments, or they would fill the memory.
        let average = segments.iter().map(|s| distance(s[0], s[1])).sum::<f64>() / segments.len().max(1) as f64;
        let mut near = Self { cell: (2.0 * reach).max(average).max(1e-6), map: HashMap::new() };
        for (i, s) in segments.iter().enumerate() {
            for p in near.along(s) {
                let list = near.map.entry(near.key(p)).or_default();
                if list.last() != Some(&i) {
                    list.push(i);
                }
            }
        }
        near
    }
    fn key(&self, p: Point) -> [i64; 2] {
        p.map(|v| (v / self.cell).floor() as i64)
    }
    fn along(&self, s: &[Point; 2]) -> Vec<Point> {
        let n = (distance(s[0], s[1]) / self.cell * 2.0).ceil().max(1.0);
        (0..=n as usize).map(|k| k as f64 / n).map(|t| [s[0][0] + t * (s[1][0] - s[0][0]), s[0][1] + t * (s[1][1] - s[0][1])]).collect()
    }
    fn at(&self, p: Point) -> impl Iterator<Item = usize> {
        let [x, y] = self.key(p);
        (-1..=1).flat_map(move |i| (-1..=1).filter_map(move |j| self.map.get(&[x + i, y + j]))).flatten().copied()
    }
}

/// A line that runs `by` mm beside another; on its right as seen on the page when positive.
pub fn beside(line: &[Point], by: f64, join: Join) -> Vec<Polyline> {
    let closed = is_closed(line);
    let sides: Vec<[Point; 2]> = line.windows(2).map(|w| [w[0], w[1]]).filter(|w| w[0] != w[1]).collect();
    let normal = |s: &[Point; 2]| {
        let (dx, dy) = (s[1][0] - s[0][0], s[1][1] - s[0][1]);
        let l = dx.hypot(dy);
        [-dy / l * by, dx / l * by]
    };
    // With the corner that a piece belongs to, if it cuts it short.
    let mut raw: Vec<(Point, Option<usize>)> = Vec::new();
    let mut corner = None;
    for (i, s) in sides.iter().enumerate() {
        let n = normal(s);
        raw.push(([s[0][0] + n[0], s[0][1] + n[1]], corner.take()));
        raw.push(([s[1][0] + n[0], s[1][1] + n[1]], None));
        let Some(next) = sides.get(i + 1).or(sides.first().filter(|_| closed)) else { break };
        // Around the outside of a bend.
        let m = normal(next);
        let bend = (n[0] * m[1] - n[1] * m[0]).atan2(n[0] * m[0] + n[1] * m[1]);
        if bend * by >= 0.0 {
            continue;
        }
        corner = (join != Join::Round).then_some(i);
        let turned = |angle: f64, far: f64| {
            let (sin, cos) = angle.sin_cos();
            [s[1][0] + (n[0] * cos - n[1] * sin) * far, s[1][1] + (n[0] * sin + n[1] * cos) * far]
        };
        match join {
            Join::Round => {
                let steps = (bend.abs() / 0.2).ceil() as usize;
                raw.extend((1..steps).map(|k| (turned(bend * k as f64 / steps as f64, 1.0), None)));
            }
            // A sharp corner would reach too far.
            Join::Mitre if (bend / 2.0).cos() > 0.2 => raw.push((turned(bend / 2.0, 1.0 / (bend / 2.0).cos()), Some(i))),
            _ => {}
        }
    }
    if closed && !raw.is_empty() {
        raw.push((raw[0].0, corner));
    }
    let pieces: Vec<[Point; 2]> = raw.windows(2).map(|w| [w[0].0, w[1].0]).collect();
    // Inside a bend the line crosses itself; what lies too close to the first line goes.
    let (by_side, by_piece) = (Near::new(&sides, by.abs()), Near::new(&pieces, 0.0));
    let close = |p: Point, corner: Option<usize>| by_side.at(p).any(|i| {
        if corner.is_some_and(|c| i == c || i == (c + 1) % sides.len()) {
            return false;
        }
        let [a, b] = sides[i];
        let d = [b[0] - a[0], b[1] - a[1]];
        let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
        (p[0] - a[0] - t * d[0]).hypot(p[1] - a[1] - t * d[1]) < by.abs() - 1e-3 - by.abs() * 0.006
    });
    let mut out: Vec<Polyline> = vec![Vec::new()];
    for (i, piece) in pieces.iter().enumerate() {
        let [a, b] = *piece;
        let d = [b[0] - a[0], b[1] - a[1]];
        let mut cuts = vec![0.0, 1.0];
        let mut others: Vec<usize> = by_piece.along(piece).into_iter().flat_map(|p| by_piece.at(p)).collect();
        others.sort_unstable();
        others.dedup();
        for w in others.into_iter().map(|k| pieces[k]) {
            let e = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
            let cross = d[0] * e[1] - d[1] * e[0];
            let f = [w[0][0] - a[0], w[0][1] - a[1]];
            let (t, u) = ((f[0] * e[1] - f[1] * e[0]) / cross, (f[0] * d[1] - f[1] * d[0]) / cross);
            if t > 0.0 && t < 1.0 && (0.0..=1.0).contains(&u) {
                cuts.push(t);
            }
        }
        cuts.sort_by(f64::total_cmp);
        for c in cuts.windows(2) {
            let at = |t: f64| [a[0] + t * d[0], a[1] + t * d[1]];
            let (p, q) = (at(c[0]), at(c[1]));
            if close(at((c[0] + c[1]) / 2.0), raw[i + 1].1) {
                continue;
            }
            let line = out.last_mut().unwrap();
            if line.last().is_none_or(|e| distance(*e, p) > 1e-6) {
                out.push(vec![p]);
            }
            out.last_mut().unwrap().push(q);
        }
    }
    out.retain(|l| l.len() > 1);
    // A ring may have been opened in the middle of a side that is still whole.
    if closed && out.len() > 1 && distance(out[0][0], *out.last().unwrap().last().unwrap()) < 1e-6 {
        let first = out.remove(0);
        out.last_mut().unwrap().extend(&first[1..]);
    }
    out
}

// --- brushes -----------------------------------------------------------------

/// The direction across the line at every point.
fn normals(line: &[Point], still: Point) -> Vec<Point> {
    let mut out: Vec<Point> = Vec::with_capacity(line.len());
    for i in 0..line.len() {
        let (a, b) = (line[i.saturating_sub(1)], line[(i + 1).min(line.len() - 1)]);
        let l = distance(a, b);
        out.push(if l > 1e-9 { [-(b[1] - a[1]) / l, (b[0] - a[0]) / l] } else { out.last().copied().unwrap_or(still) });
    }
    out
}

fn shifted(line: &[Point], across: &[Point], by: impl Fn(usize) -> f64) -> Polyline {
    line.iter().zip(across).enumerate().map(|(i, (p, n))| [p[0] + n[0] * by(i), p[1] + n[1] * by(i)]).collect()
}

fn taper(line: &Polyline, s: &Settings) -> Vec<Polyline> {
    let total = length(line);
    if line.len() < 2 || total < 1e-9 {
        return Vec::new();
    }
    // The original leaves straight lines alone, as they have no points to widen between.
    let filled: Polyline;
    let line = if line.len() == 2 {
        let n = (total / 0.5).ceil().clamp(16.0, 400.0) as usize;
        filled = (0..=n).map(|k| k as f64 / n as f64).map(|t| [0, 1].map(|i| line[0][i] + t * (line[1][i] - line[0][i]))).collect();
        &filled
    } else {
        line
    };
    let fade = s.num("fade_fraction");
    let ease = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let mut run = 0.0;
    let mut thick = vec![0.0];
    thick.extend(line.windows(2).map(|w| {
        run += distance(w[0], w[1]);
        run
    }));
    for t in &mut thick {
        let x = *t / total;
        *t = if fade > 0.0 { ease(x / fade) * ease((1.0 - x) / fade) } else { 1.0 };
    }
    let across = normals(line, [0.0, 1.0]);
    let half = s.num("max_width_mm") / 2.0;
    if s.is("fill_mode", "Outline") {
        let mut other = shifted(line, &across, |i| -half * thick[i]);
        other.reverse();
        return vec![shifted(line, &across, |i| half * thick[i]), other];
    }
    let mut out = Vec::new();
    let mut at = -half;
    while at <= half + 1e-9 {
        out.push(shifted(line, &across, |i| at * thick[i]));
        at += s.num("fill_spacing_mm");
    }
    out
}

fn dots(line: &Polyline, s: &Settings, seed: usize) -> Vec<Polyline> {
    let (spacing, size, random) = (s.num("stipple_spacing_mm"), s.num("stipple_size_mm"), s.num("stipple_randomness"));
    let total = length(line);
    let mut rng = PyRandom::new(seed as u32);
    let mut out = Vec::new();
    let (mut at, mut i, mut before) = (spacing * 0.5, 0, 0.0);
    while total > 0.0 && at <= total {
        // The segment that this distance falls in.
        while i + 2 < line.len() && before + distance(line[i], line[i + 1]) < at {
            before += distance(line[i], line[i + 1]);
            i += 1;
        }
        let l = distance(line[i], line[i + 1]);
        let t = if l > 0.0 { ((at - before) / l).min(1.0) } else { 0.0 };
        let mut c = [0, 1].map(|k| line[i][k] + t * (line[i + 1][k] - line[i][k]));
        let mut r = size;
        if random > 0.0 {
            let far = random * spacing;
            c = c.map(|v| v + rng.uniform(-far, far));
            r = (size * (1.0 + rng.uniform(-random, random))).max(0.05);
        }
        out.push((0..=8).map(|k| (TAU * (k % 8) as f64 / 8.0).sin_cos()).map(|(sin, cos)| [c[0] + r * cos, c[1] + r * sin]).collect());
        at += spacing;
    }
    out
}

fn strokes(line: &Polyline, s: &Settings, seed: usize) -> Vec<Polyline> {
    if line.len() < 2 {
        return Vec::new();
    }
    let (count, spread, wobble) = (s.num("stroke_count") as usize, s.num("stroke_spread_mm"), s.num("stroke_noise"));
    // Across the segment that starts here.
    let across: Vec<Point> = (0..line.len()).map(|i| {
        let i = i.min(line.len() - 2);
        let (a, b) = (line[i], line[i + 1]);
        let l = distance(a, b);
        if l > 1e-9 { [-(b[1] - a[1]) / l, (b[0] - a[0]) / l] } else { [0.0; 2] }
    }).collect();
    (0..count).map(|k| {
        let middle = if count > 1 { spread * (2.0 * k as f64 / (count - 1) as f64 - 1.0) } else { 0.0 };
        shifted(line, &across, |i| middle + perlin(i as f64 * 0.1, k as f64, seed % 256) * wobble * spread)
    }).collect()
}

fn nib(line: &Polyline, s: &Settings) -> Vec<Polyline> {
    if line.len() < 2 {
        return vec![line.clone()];
    }
    let (angle, most) = (s.num("nib_angle").to_radians(), s.num("nib_width_mm"));
    let least = s.num("min_width_mm").min(most);
    let across = normals(line, [0.0; 2]);
    let half = |i: usize| {
        let i = i.min(line.len() - 2);
        let way = (line[i + 1][1] - line[i][1]).atan2(line[i + 1][0] - line[i][0]);
        (least + (most - least) * (way - angle).sin().abs()) / 2.0
    };
    vec![line.clone(), shifted(line, &across, half), shifted(line, &across, |i| -half(i))]
}

// --- pages and pictures --------------------------------------------------------

/// How to carry drawings over to another page: scale across and down, and where to.
pub fn page_change(old: &Canvas, new: &Canvas, stretch: bool) -> Option<[f64; 4]> {
    let (a, b) = (old.drawing_area(), new.drawing_area());
    let size = |r: [f64; 4]| [r[2] - r[0], r[3] - r[1]];
    let ([ow, oh], [nw, nh]) = (size(a), size(b));
    if [ow, oh, nw, nh].iter().any(|v| *v <= 0.0) {
        return None;
    }
    let (sx, sy) = (nw / ow, nh / oh);
    let (sx, sy) = if stretch { (sx, sy) } else { (sx.min(sy), sx.min(sy)) };
    Some([sx, sy, b[0] + (nw - sx * ow) / 2.0 - a[0] * sx, b[1] + (nh - sy * oh) / 2.0 - a[1] * sy])
}

pub fn moved(paths: &[Polyline], [sx, sy, dx, dy]: [f64; 4]) -> Vec<Polyline> {
    paths.par_iter().map(|l| l.iter().map(|p| [p[0] * sx + dx, p[1] * sy + dy]).collect()).collect()
}

/// The lines as a picture of the area inside the margins, to draw from again.
pub fn picture(paths: &[Polyline], canvas: &Canvas) -> Option<Colour> {
    const PEN_MM: f64 = 0.3;
    let [x1, y1, x2, y2] = canvas.drawing_area();
    let (w, h) = (x2 - x1, y2 - y1);
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    // 300 dots per inch, fewer on large paper.
    let scale = (300.0 / 25.4f64).min((2e7 / (w * h)).sqrt());
    let (w, h) = (((w * scale).round() as usize).max(1), ((h * scale).round() as usize).max(1));
    let radius = (PEN_MM * scale / 2.0).max(0.71);
    let mut data = vec![[255u8; 3]; w * h];
    for line in paths {
        let points: Vec<Point> = line.iter().map(|p| [(p[0] - x1) * scale, (p[1] - y1) * scale]).collect();
        let dot = [points.first().copied().unwrap_or([-9.0; 2]); 2];
        let segments = if points.len() == 1 { vec![dot] } else { points.windows(2).map(|s| [s[0], s[1]]).collect() };
        for [a, b] in segments {
            let d = [b[0] - a[0], b[1] - a[1]];
            let l = (d[0] * d[0] + d[1] * d[1]).max(1e-12);
            let span = |k: usize, n: usize| ((a[k].min(b[k]) - radius).max(0.0) as usize)..((a[k].max(b[k]) + radius + 1.0).max(0.0) as usize).min(n);
            for y in span(1, h) {
                let py = y as f64 + 0.5;
                // Only the part of the row that the line can touch.
                let xs = if d[1].abs() > 1e-9 {
                    let t = [py - radius, py + radius].map(|v| ((v - a[1]) / d[1]).clamp(0.0, 1.0));
                    let reach = radius * (1.0 + (d[0] / d[1]).abs().min(1.0)) + 1.0;
                    let x = t.map(|t| a[0] + t * d[0]);
                    ((x[0].min(x[1]) - reach).max(0.0) as usize)..((x[0].max(x[1]) + reach).max(0.0) as usize).min(w)
                } else {
                    span(0, w)
                };
                for x in xs {
                    let p = [x as f64 + 0.5 - a[0], py - a[1]];
                    let t = ((p[0] * d[0] + p[1] * d[1]) / l).clamp(0.0, 1.0);
                    if (p[0] - t * d[0]).powi(2) + (p[1] - t * d[1]).powi(2) <= radius * radius {
                        data[y * w + x] = [0; 3];
                    }
                }
            }
        }
    }
    Some(Colour { w, h, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(name: &str, paths: &[Polyline], values: Value) -> Vec<Polyline> {
        find(name).unwrap().run(paths, values.as_object().unwrap())
    }
    fn total(paths: &[Polyline]) -> f64 {
        paths.iter().map(|l| length(l)).sum()
    }
    fn square(size: f64) -> Polyline {
        vec![[50.0, 50.0], [50.0 + size, 50.0], [50.0 + size, 50.0 + size], [50.0, 50.0 + size], [50.0, 50.0]]
    }

    #[test]
    fn every_tool_copes_with_odd_paths() {
        let odd = [vec![], vec![[5.0, 5.0]], vec![[5.0, 5.0]; 2], vec![[5.0, 5.0]; 6], vec![[0.0, 0.0], [9.0, 9.0]], square(20.0),
            vec![[0.0, 0.0], [9.0, 0.0], [0.0, 0.0], [9.0, 0.0]]];
        for t in TOOLS.iter() {
            for extreme in [0.0, 1e9, f64::NAN] {
                let mut values = t.defaults();
                for p in t.params.iter().filter(|p| p.kind.starts_with(['F', 'I'])) {
                    values.insert(p.name.clone(), if extreme.is_nan() { "nonsense".into() } else { extreme.into() });
                }
                assert!(t.run(&odd, &values).iter().flatten().flatten().all(|v| v.is_finite()), "{}", t.name);
            }
            assert!(!t.run(&odd, &t.defaults()).is_empty(), "{}", t.name);
        }
    }

    #[test]
    fn weld_draws_nothing_twice() {
        let twice = [square(20.0), square(20.0).into_iter().rev().collect(), vec![[50.0, 50.03], [70.0, 50.0], [70.0, 40.0]]];
        assert_eq!(run("Weld", &twice, json!({})), [square(20.0), vec![[70.0, 50.0], [70.0, 40.0]]]);
    }

    #[test]
    fn offsets_keep_to_their_side() {
        for ring in [square(20.0), square(20.0).into_iter().rev().collect()] {
            let get = |sides: &str, join: &str| run("Offset", &[ring.clone()], json!({"distance_mm": 2.0, "sides": sides, "join_style": join, "include_original": false}));
            for (join, outside) in [("Mitre", 96.0), ("Bevel", 80.0 + 4.0 * 8f64.sqrt()), ("Round", 80.0 + TAU * 2.0)] {
                let (out, inn) = (get("Left / outside", join), get("Right / inside", join));
                assert_eq!((out.len(), inn.len(), get("Both", join).len()), (1, 1, 2), "{join}");
                assert!((total(&out) - outside).abs() < 0.05, "{join}: {}", total(&out));
                assert!((total(&inn) - 64.0).abs() < 0.01, "{join}: {}", total(&inn));
                assert!(is_closed(&out[0]) && distance(inn[0][0], *inn[0].last().unwrap()) < 1e-6);
            }
        }
        // To the left of a line that runs to the right is up, which is smaller on the page.
        let left = run("Offset", &[vec![[0.0, 50.0], [9.0, 50.0]]], json!({"distance_mm": 2.0, "sides": "Left / outside", "include_original": false}));
        assert_eq!(left, [vec![[0.0, 48.0], [9.0, 48.0]]]);
        // There and back again.
        let back = run("Offset", &[vec![[0.0, 50.0], [9.0, 50.0], [0.0, 50.0], [9.0, 50.0]]], json!({"distance_mm": 2.0, "sides": "Left / outside", "join_style": "Bevel", "include_original": false}));
        assert!(total(&back) < 9.0 + 9.0 + 4.0 + 4.0 + 0.1, "{back:?}");
        assert!(run("Offset", &[square(3.0)], json!({"distance_mm": 2.0, "sides": "Right / inside", "include_original": false})).is_empty());
    }

    #[test]
    fn straight_lines_taper_too() {
        let out = run("Taper", &[vec![[0.0, 50.0], [100.0, 50.0]]], json!({"max_width_mm": 2.0}));
        let widest = out[0].iter().map(|p| p[1]).fold(0.0, f64::max);
        assert!(out.len() == 2 && (widest - 51.0).abs() < 1e-9 && out[0][0] == [0.0, 50.0]);
    }

    #[test]
    fn a_page_change_keeps_drawings_inside() {
        let (old, new) = (Canvas::from_preset("A4", 10.0).unwrap(), Canvas { width_mm: 297.0, height_mm: 210.0, margin_mm: 10.0, paper_preset: "A4".into() });
        let [x1, y1, x2, y2] = old.drawing_area();
        for (stretch, corner) in [(true, [10.0, 10.0]), (false, [148.5 - 95.0 * 190.0 / 277.0, 10.0])] {
            let to = moved(&[vec![[x1, y1], [x2, y2]]], page_change(&old, &new, stretch).unwrap());
            assert!(distance(to[0][0], corner) < 1e-9, "{to:?}");
        }
        assert!(page_change(&old, &Canvas { margin_mm: 200.0, ..new }, false).is_none());
    }

    #[test]
    fn a_picture_shows_the_lines() {
        let canvas = Canvas::from_preset("A4", 10.0).unwrap();
        let img = picture(&[vec![[10.0, 100.0], [200.0, 100.0]], vec![[50.0, 20.0], [50.0, 280.0]], vec![[20.0, 20.0], [180.0, 180.0]], vec![[150.0, 30.0]]], &canvas).unwrap();
        assert_eq!((img.w, img.h), (2244, 3272));
        let dark = img.data.iter().filter(|p| p[0] == 0).count() as f64 / (300.0f64 / 25.4).powi(2);
        let lines = 0.3 * (190.0 + 260.0 + 160.0 * 2f64.sqrt());
        assert!((dark - lines).abs() < lines * 0.04, "{dark} {lines}");
    }
}
