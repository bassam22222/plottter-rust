//! Solids in space, seen through a camera, with the hidden lines left out.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use rayon::prelude::*;

use crate::mesh::{EPSILON, Mesh, Triangles, Vec3, add, bounds, box_range, cross, dot, inverse, length, mul, sub, unit};
use crate::model::{Point, Polyline};

pub type Line3 = Vec<Vec3>;

pub enum Solid {
    /// Radius, around the origin like all the others.
    Sphere(f64),
    /// Half the length of an edge.
    Cube(f64),
    /// Radius and height; the tip points up.
    Cone(f64, f64),
    Cylinder(f64, f64),
    /// Half the length of an edge; flat, facing up.
    Plane(f64),
    Surface(Triangles),
    Mesh(Arc<Mesh>),
}

/// Scaled, then turned, then moved.
#[derive(Clone, Copy)]
pub struct Place {
    pub scale: f64,
    pub turn: [Vec3; 3],
    pub shift: Vec3,
}

/// Rotation about X, then Y, then Z, in degrees. Rows are where the axes go.
pub fn turn(degrees: Vec3) -> [Vec3; 3] {
    let [(sx, cx), (sy, cy), (sz, cz)] = degrees.map(|d| d.to_radians().sin_cos());
    let about_x = [[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]];
    let about_y = [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]];
    let about_z = [[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]];
    about_x.map(|r| turned(turned(r, &about_y), &about_z))
}

pub fn turned(p: Vec3, by: &[Vec3; 3]) -> Vec3 {
    [0, 1, 2].map(|k| p[0] * by[0][k] + p[1] * by[1][k] + p[2] * by[2][k])
}

impl Place {
    pub fn put(&self, p: Vec3) -> Vec3 {
        add(turned(mul(p, self.scale), &self.turn), self.shift)
    }
}

pub struct Shape {
    pub solid: Solid,
    /// What to draw, before placing.
    pub lines: Vec<Line3>,
    pub place: Place,
}

impl Shape {
    pub fn world_lines(&self) -> Vec<Line3> {
        self.lines.iter().map(|l| l.iter().map(|p| self.place.put(*p)).collect()).collect()
    }

    /// Whether the solid lies on the ray before `most`. `dir` has length 1.
    fn blocks(&self, from: Vec3, dir: Vec3, most: f64) -> bool {
        let Place { scale, turn, shift } = &self.place;
        let back = |v: Vec3| turn.map(|row| dot(v, row));
        let (from, dir, most) = (mul(back(sub(from, *shift)), 1.0 / scale), back(dir), most / scale);
        let hit = |t: f64| t > EPSILON && t < most;
        let y = |t: f64| from[1] + dir[1] * t;
        // Hits on a round side: roots of a t^2 + b t + c = 0.
        let round = |a: f64, b: f64, c: f64, on: &dyn Fn(f64) -> bool| {
            if a.abs() < 1e-12 {
                return b != 0.0 && hit(-c / b) && on(-c / b);
            }
            let d = b * b - 4.0 * a * c;
            d >= 0.0 && [-d.sqrt(), d.sqrt()].iter().map(|r| (-b + r) / (2.0 * a)).any(|t| hit(t) && on(t))
        };
        let disc = |r: f64, at: f64| {
            let t = (at - from[1]) / dir[1];
            hit(t) && (from[0] + dir[0] * t).hypot(from[2] + dir[2] * t) <= r
        };
        match &self.solid {
            Solid::Sphere(r) => round(dot(dir, dir), 2.0 * dot(from, dir), dot(from, from) - r * r, &|_| true),
            Solid::Cube(h) => {
                let range = box_range([[-h; 3], [*h; 3]], from, dir.map(inverse));
                range.is_some_and(|[enter, leave]| hit(if enter >= EPSILON { enter } else { leave }))
            }
            Solid::Cone(r, h) => {
                // The radius shrinks to 0 at the tip.
                let k = (r / h).powi(2);
                let below = h / 2.0 - from[1];
                let a = dir[0] * dir[0] + dir[2] * dir[2] - k * dir[1] * dir[1];
                let b = 2.0 * (from[0] * dir[0] + from[2] * dir[2] + k * below * dir[1]);
                let c = from[0] * from[0] + from[2] * from[2] - k * below * below;
                round(a, b, c, &|t| y(t).abs() <= h / 2.0) || disc(*r, -h / 2.0)
            }
            Solid::Cylinder(r, h) => {
                let a = dir[0] * dir[0] + dir[2] * dir[2];
                let b = 2.0 * (from[0] * dir[0] + from[2] * dir[2]);
                let c = from[0] * from[0] + from[2] * from[2] - r * r;
                round(a, b, c, &|t| y(t).abs() <= h / 2.0) || disc(*r, -h / 2.0) || disc(*r, h / 2.0)
            }
            Solid::Plane(h) => {
                let t = -from[1] / dir[1];
                hit(t) && (from[0] + dir[0] * t).abs() <= *h && (from[2] + dir[2] * t).abs() <= *h
            }
            Solid::Surface(t) => t.block(from, dir, most),
            Solid::Mesh(m) => m.triangles.block(from, dir, most),
        }
    }

    /// Triangles over the surface, seen from outside, for hatching.
    fn faces(&self) -> Vec<[Vec3; 3]> {
        let mut out: Vec<[Vec3; 3]> = Vec::new();
        let around = |r: f64, y: f64, k: usize| {
            let (s, c) = (std::f64::consts::TAU * k as f64 / 24.0).sin_cos();
            [-r * s, y, -r * c]
        };
        match &self.solid {
            Solid::Sphere(r) => {
                let at = |i: usize, j: usize| {
                    let (sp, cp) = (std::f64::consts::PI * i as f64 / 16.0).sin_cos();
                    let (st, ct) = (std::f64::consts::TAU * (j % 16) as f64 / 16.0).sin_cos();
                    [r * sp * ct, r * cp, r * sp * st]
                };
                for (i, j) in (0..256).map(|k| (k / 16, k % 16)) {
                    out.push([at(i, j), at(i + 1, j + 1), at(i + 1, j)]);
                    out.push([at(i, j), at(i, j + 1), at(i + 1, j + 1)]);
                }
            }
            Solid::Cube(h) => {
                for (axis, side) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)] {
                    let corner = |u: f64, v: f64| {
                        let mut p = [0.0; 3];
                        (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (side * h, u * h, v * side * h);
                        p
                    };
                    let [a, b, c, d] = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
                    out.extend([[a, b, c], [a, c, d]]);
                }
            }
            Solid::Cone(r, h) => {
                for k in 0..24 {
                    let (a, b) = (around(*r, -h / 2.0, k), around(*r, -h / 2.0, k + 1));
                    out.extend([[[0.0, h / 2.0, 0.0], a, b], [[0.0, -h / 2.0, 0.0], b, a]]);
                }
            }
            Solid::Cylinder(r, h) => {
                for k in 0..24 {
                    let [a, b] = [k, k + 1].map(|k| around(*r, -h / 2.0, k));
                    let [c, d] = [k, k + 1].map(|k| around(*r, h / 2.0, k));
                    out.extend([[a, b, d], [a, d, c], [[0.0, h / 2.0, 0.0], c, d], [[0.0, -h / 2.0, 0.0], b, a]]);
                }
            }
            Solid::Plane(h) => {
                let [a, b, c, d] = [[-h, 0.0, -h], [-h, 0.0, *h], [*h, 0.0, *h], [*h, 0.0, -h]];
                out.extend([[a, b, c], [a, c, d]]);
            }
            Solid::Surface(t) => out.extend(t.faces()),
            Solid::Mesh(m) => out.extend(m.triangles.faces()),
        }
        out.iter_mut().flatten().for_each(|p| *p = self.place.put(*p));
        out
    }

    /// Whether one part can hide another that faces the same way.
    fn folded(&self) -> bool {
        matches!(self.solid, Solid::Surface(_) | Solid::Mesh(_))
    }
}

pub struct Camera {
    pub eye: Vec3,
    /// Right, up and forward.
    axes: [Vec3; 3],
    /// Scale of x and y, for perspective or not.
    zoom: [f64; 2],
    perspective: bool,
    page: [f64; 2],
    shift: Point,
}

const NEAR: f64 = 0.1;
const FAR: f64 = 1000.0;

impl Camera {
    /// Looking at `centre` from `distance` away, drawing on a page with everything moved by `shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn orbit(azimuth: f64, elevation: f64, distance: f64, centre: Vec3, fov: Option<f64>, page: [f64; 2], shift: Point) -> Self {
        let ((sa, ca), (se, ce)) = (azimuth.to_radians().sin_cos(), elevation.to_radians().sin_cos());
        let eye = add(centre, mul([ce * sa, se, ce * ca], distance));
        let up = if elevation.abs() < 89.9 { [0.0, 1.0, 0.0] } else { mul([ca, 0.0, sa], elevation.signum()) };
        let forward = unit(sub(centre, eye));
        let right = unit(cross(forward, up));
        let aspect = page[0] / page[1];
        // Without perspective the page is 6 units high.
        let zoom = fov.map_or(1.0 / 3.0, |f| 1.0 / (f.to_radians() / 2.0).tan());
        Self { eye, axes: [right, cross(right, forward), forward], zoom: [zoom / aspect, zoom], perspective: fov.is_some(), page, shift }
    }

    /// Position before the division by the last number, which is how deep it is.
    fn clip_space(&self, p: Vec3) -> [f64; 4] {
        let p = sub(p, self.eye);
        let [x, y, z] = self.axes.map(|a| dot(a, p));
        let (x, y) = (x * self.zoom[0], y * self.zoom[1]);
        if self.perspective {
            [x, y, (z * (FAR + NEAR) - 2.0 * FAR * NEAR) / (FAR - NEAR), z]
        } else {
            [x, y, (2.0 * z - FAR - NEAR) / (FAR - NEAR), 1.0]
        }
    }

    fn on_page(&self, p: [f64; 4]) -> Point {
        let x = (p[0] / p[3] + 1.0) * 0.5 * self.page[0] + self.shift[0];
        let y = (1.0 - p[1] / p[3]) * 0.5 * self.page[1] + self.shift[1];
        [x, y]
    }

    /// Distance to each side of the visible space; negative is outside.
    fn inside(&self, p: [f64; 4]) -> [f64; 6] {
        let [dx, dy] = [2.0 * self.shift[0] / self.page[0], 2.0 * self.shift[1] / self.page[1]];
        let [x, y, z, w] = p;
        [x + (1.0 + dx) * w, (1.0 - dx) * w - x, y + (1.0 - dy) * w, (1.0 + dy) * w - y, z + w, w - z]
    }

    /// Whether every point is beyond the same side of the page.
    fn misses(&self, line: &[Vec3]) -> bool {
        let sides: Vec<[f64; 6]> = line.iter().map(|p| self.inside(self.clip_space(*p))).collect();
        (0..5).any(|k| sides.iter().all(|s| s[k] < 0.0))
    }

    /// The parts of a line that land on the page.
    fn project(&self, line: &[Vec3], out: &mut Vec<Polyline>) {
        let points: Vec<[f64; 4]> = line.iter().map(|p| self.clip_space(*p)).collect();
        let mut part: Polyline = Vec::new();
        for w in points.windows(2) {
            let (a, b) = (self.inside(w[0]), self.inside(w[1]));
            let (mut from, mut to) = (0f64, 1f64);
            for k in 0..6 {
                let t = a[k] / (a[k] - b[k]);
                match (a[k] < 0.0, b[k] < 0.0) {
                    (true, true) => to = -1.0,
                    (true, false) => from = from.max(t),
                    (false, true) => to = to.min(t),
                    _ => {}
                }
            }
            let at = |t: f64| self.on_page([0, 1, 2, 3].map(|k| w[0][k] + t * (w[1][k] - w[0][k])));
            if from > 0.0 || from > to {
                out.extend((part.len() > 1).then(|| std::mem::take(&mut part)));
                part.clear();
            }
            if from <= to {
                if part.is_empty() {
                    part.push(at(from));
                }
                part.push(at(to));
            }
        }
        out.extend((part.len() > 1).then_some(part));
    }

    /// Where lines in this direction meet on the page.
    pub fn vanishing_point(&self, dir: Vec3) -> Option<Point> {
        let (near, far) = (self.clip_space(self.eye), self.clip_space(add(self.eye, dir)));
        let far = [0, 1, 2, 3].map(|k| far[k] - near[k]);
        (self.perspective && far[3].abs() >= 1e-9).then(|| self.on_page(far))
    }
}

/// More pieces than this take gigabytes; longer pieces are used instead.
const MAX_PIECES: f64 = 5e6;

pub struct Scene<'a> {
    pub shapes: Vec<&'a Shape>,
    pub camera: &'a Camera,
    /// `None` draws hidden lines as well; otherwise test every n-th piece first.
    pub hide: Option<usize>,
    /// How long the pieces are that show or hide as a whole.
    pub step: f64,
    pub cancel: &'a AtomicBool,
}

/// The line in pieces about `step` long.
fn cut(line: &[Vec3], step: f64) -> Vec<[Vec3; 2]> {
    let mut out = Vec::new();
    for w in line.windows(2) {
        let d = sub(w[1], w[0]);
        let l = length(d);
        if l < 1e-10 {
            continue;
        }
        let n = ((l / step) as usize).max(1);
        let part = mul(d, 1.0 / n as f64);
        out.extend((0..n).map(|k| [k, k + 1].map(|k| add(w[0], mul(part, k as f64)))));
    }
    out
}

/// A piece of a line and what became of it.
type Piece = ([Vec3; 2], Look);

#[derive(Clone, Copy, PartialEq)]
enum Look {
    Hidden,
    Lit,
    Shaded,
}

impl Scene<'_> {
    fn blocked(&self, from: Vec3, dir: Vec3, most: f64) -> bool {
        self.shapes.iter().any(|s| s.blocks(from, dir, most))
    }

    /// The lines as drawn on the page: those in the light, then those in shadow.
    /// `lift` moves the points that are tested off the surface they lie on.
    pub fn draw(&self, lines: &[Line3], lift: Vec3, light: Option<Vec3>) -> [Vec<Polyline>; 2] {
        let mut out = [Vec::new(), Vec::new()];
        let Some(stride) = self.hide else {
            lines.iter().for_each(|l| self.camera.project(l, &mut out[0]));
            return out;
        };
        let lines: Vec<&Line3> = lines.par_iter().filter(|l| !self.camera.misses(l)).collect();
        let total = lines.iter().flat_map(|l| l.windows(2)).map(|w| length(sub(w[1], w[0]))).sum::<f64>();
        let step = self.step.max(total / MAX_PIECES);
        let cut: Vec<Vec<[Vec3; 2]>> = lines.par_iter().map(|l| cut(l, step)).collect();
        let stride = if cut.iter().map(Vec::len).sum::<usize>() > 200 { stride } else { 1 };
        let seen: Vec<Vec<Piece>> = cut.into_par_iter().map(|pieces| {
            if self.cancel.load(Relaxed) {
                return Vec::new();
            }
            let visible = |i: usize| {
                let middle = mul(add(pieces[i][0], pieces[i][1]), 0.5);
                let to = sub(add(middle, mul(lift, step * 0.1)), self.camera.eye);
                let far = length(to);
                far >= EPSILON && !self.blocked(self.camera.eye, mul(to, 1.0 / far), (far - step * 0.5).max(EPSILON))
            };
            let mut shown = vec![false; pieces.len()];
            let mut tested: Vec<usize> = (0..pieces.len()).step_by(stride).collect();
            tested.extend((tested.last() != Some(&(pieces.len() - 1))).then(|| pieces.len() - 1));
            tested.iter().for_each(|i| shown[*i] = visible(*i));
            for w in tested.windows(2) {
                for i in w[0] + 1..w[1] {
                    shown[i] = if shown[w[0]] == shown[w[1]] { shown[w[0]] } else { visible(i) };
                }
            }
            let look = |(p, shown): ([Vec3; 2], bool)| {
                let dark = |l: Vec3| self.blocked(add(mul(add(p[0], p[1]), 0.5), mul(l, step * 0.5)), l, 1e9);
                (p, if !shown { Look::Hidden } else if light.is_some_and(dark) { Look::Shaded } else { Look::Lit })
            };
            pieces.iter().copied().zip(shown).map(look).collect()
        }).collect();
        for (out, look) in out.iter_mut().zip([Look::Lit, Look::Shaded]) {
            // Pieces that follow each other become lines again, also from one path to the next.
            let mut line: Line3 = Vec::new();
            let mut finish = |line: &mut Line3| {
                if line.len() > 1 {
                    self.camera.project(&simplify(line, 0.001), out);
                }
                line.clear();
            };
            for (p, _) in seen.iter().flatten().filter(|p| p.1 == look) {
                if line.last().is_none_or(|e| length(sub(p[0], *e)) >= step * 0.01) {
                    finish(&mut line);
                    line.push(p[0]);
                }
                line.push(p[1]);
            }
            finish(&mut line);
        }
        out
    }

    /// Triangles of a shape that can be seen, on the page, with how bright the light makes them.
    pub fn faces(&self, shape: &Shape, light: Vec3) -> Vec<([Point; 3], f64)> {
        const LIFT: f64 = 0.01;
        shape.faces().into_par_iter().filter_map(|f| {
            let normal = cross(sub(f[1], f[0]), sub(f[2], f[0]));
            let size = length(normal);
            if size < EPSILON || self.cancel.load(Relaxed) {
                return None;
            }
            let normal = mul(normal, 1.0 / size);
            let middle = mul(add(add(f[0], f[1]), f[2]), 1.0 / 3.0);
            let to_eye = sub(self.camera.eye, middle);
            let far = length(to_eye);
            let dir = mul(to_eye, 1.0 / far);
            if far < EPSILON || dot(normal, dir) <= 0.0 {
                return None;
            }
            let from = add(middle, mul(normal, LIFT));
            let hides = |s: &&Shape| (!std::ptr::eq(*s, shape) || shape.folded()) && s.blocks(from, dir, far - LIFT);
            if self.shapes.iter().any(hides) {
                return None;
            }
            let corners = f.map(|p| self.camera.clip_space(p));
            (corners.iter().all(|c| c[3] > EPSILON)).then(|| (corners.map(|c| self.camera.on_page(c)), dot(normal, light).max(0.0)))
        }).collect()
    }
}

/// Leave out points closer than `tolerance` to the line between their neighbours (Douglas-Peucker).
fn simplify(line: &[Vec3], tolerance: f64) -> Line3 {
    let mut keep = vec![false; line.len()];
    (keep[0], keep[line.len() - 1]) = (true, true);
    let mut stack = vec![(0, line.len() - 1)];
    while let Some((a, b)) = stack.pop() {
        let d = sub(line[b], line[a]);
        let dir = if length(d) < 1e-12 { [0.0; 3] } else { unit(d) };
        let off = |i: usize| {
            let v = sub(line[i], line[a]);
            length(sub(v, mul(dir, dot(v, dir))))
        };
        let (at, far) = (a..=b).map(|i| (i, off(i))).fold((a, 0.0), |m, c| if c.1 > m.1 { c } else { m });
        if far > tolerance {
            keep[at] = true;
            stack.extend([(a, at), (at, b)]);
        }
    }
    line.iter().zip(keep).filter(|p| p.1).map(|p| *p.0).collect()
}

/// The part of the line through `at` along `dir` that is inside a convex outline.
pub fn chord(outline: &[Point], at: Point, dir: Point) -> Option<[Point; 2]> {
    let side = |p: Point| (p[0] - at[0]) * dir[1] - (p[1] - at[1]) * dir[0];
    let along = |p: Point| (p[0] - at[0]) * dir[0] + (p[1] - at[1]) * dir[1];
    let (mut low, mut high) = (f64::MAX, f64::MIN);
    for (i, a) in outline.iter().enumerate() {
        let b = outline[(i + 1) % outline.len()];
        let (sa, sb) = (side(*a), side(b));
        if (sa > 0.0) != (sb > 0.0) {
            let t = sa / (sa - sb);
            let p = along([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            (low, high) = (low.min(p), high.max(p));
        }
    }
    (high - low > 1e-9).then(|| [low, high].map(|t| [at[0] + dir[0] * t, at[1] + dir[1] * t]))
}

/// The smallest outline around points.
pub fn hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points.dedup();
    if points.len() < 3 {
        return Vec::new();
    }
    let half = |points: &mut dyn Iterator<Item = &Point>| {
        let mut out: Vec<Point> = Vec::new();
        for p in points {
            while let [.., a, b] = out[..]
                && (b[0] - a[0]) * (p[1] - a[1]) <= (b[1] - a[1]) * (p[0] - a[0])
            {
                out.pop();
            }
            out.push(*p);
        }
        out.pop();
        out
    };
    let mut out = half(&mut points.iter());
    out.extend(half(&mut points.iter().rev()));
    if out.len() < 3 { Vec::new() } else { out }
}

/// Size of an outline.
pub fn area(outline: &[Point]) -> f64 {
    let next = |i: usize| outline[(i + 1) % outline.len()];
    outline.iter().enumerate().map(|(i, a)| a[0] * next(i)[1] - next(i)[0] * a[1]).sum::<f64>().abs() / 2.0
}

/// Middle and size of what is in the scene.
pub fn extent(shapes: &[Shape]) -> Option<(Vec3, f64)> {
    let [low, high] = bounds(shapes.iter().flat_map(Shape::world_lines).flatten());
    (low[0] <= high[0]).then(|| (mul(add(low, high), 0.5), length(sub(high, low))))
}
