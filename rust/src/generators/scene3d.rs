//! 3D Scene: one solid per layer, seen through the camera all 3D layers share.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use super::{Ctx, Values};
use crate::mesh::{EPSILON, Mesh, Triangles, Vec3, add, bounds, cross, length, mul, sub, unit};
use crate::model::{Canvas, Point, Polyline};
use crate::scene3d::{Camera, Line3, Place, Scene, Shape, Solid, area, chord, extent, hull, turn, turned};

/// Values handed over for the run only: the camera, and the settings of the other 3D layers.
pub const CAMERA: &str = "_camera";
pub const OTHERS: &str = "_others";

/// Camera settings with their defaults and ranges, named as in project files.
pub const VIEW: [(&str, &str, f64, f64, f64); 7] = [
    ("azimuth", "Azimuth (\u{b0})", 30.0, 0.0, 360.0),
    ("elevation", "Elevation (\u{b0})", 20.0, -90.0, 90.0),
    ("distance", "Distance", 8.0, 0.1, 50.0),
    ("look_at_x", "Look At X", 0.0, -20.0, 20.0),
    ("look_at_y", "Look At Y", 0.0, -20.0, 20.0),
    ("look_at_z", "Look At Z", 0.0, -20.0, 20.0),
    ("fov", "Field of View (\u{b0})", 45.0, 5.0, 120.0),
];

pub fn default_camera() -> Values {
    let mut c: Values = VIEW.iter().map(|v| (v.0.into(), v.2.into())).collect();
    c.insert("projection".into(), "perspective".into());
    c
}

/// Whether a generator with these settings looks through the camera.
pub fn uses_camera(generator: &str, values: &Values) -> bool {
    generator == "3D Scene" || generator == "Mesh Slicer" && values.get("view_mode").is_some_and(|v| v == "Camera")
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let light = ctx.flag("shadow_enabled", false).then(|| {
        let [(sa, ca), (se, ce)] = [ctx.num("light_azimuth", 45.0), ctx.num("light_elevation", 45.0)].map(|a| a.to_radians().sin_cos());
        [ce * ca, ce * sa, se]
    });
    let shape = shape(ctx, light)?;
    let others = others(ctx);
    let camera = camera(ctx, [ctx.num("x_offset_mm", 0.0), ctx.num("y_offset_mm", 0.0)]);
    let scene = Scene {
        shapes: others.iter().chain([&shape]).collect(),
        camera: &camera,
        hide: hide(ctx),
        step: ctx.num("chop_step", 0.05).max(0.001),
        cancel: ctx.cancel,
    };
    ctx.report(0.1);
    let style = ctx.text("render_style", "Wireframe");
    let mut out = Vec::new();
    if style != "Hatched" {
        let [lit, shaded] = scene.draw(&shape.world_lines(), [0.0; 3], light);
        let mode = ctx.text("shadow_render_mode", "Combined");
        if light.is_none() || mode != "Shadow Only" {
            out.extend(lit);
        }
        if light.is_some() && mode != "Lit Only" {
            let marks = shadow_marks(ctx, &shaded);
            out.extend(shaded);
            out.extend(marks);
            if let Some(l) = light.filter(|_| ctx.flag("shadow_ground_plane", false)) {
                // Always tested piece by piece: these are long lines behind small things.
                let fine = Scene { shapes: scene.shapes.clone(), hide: scene.hide.map(|_| 1), ..scene };
                let [ground, _] = fine.draw(&ground_shadow(ctx, &shape, l), [0.0; 3], None);
                out.extend(ground);
            }
        }
    }
    ctx.report(0.7);
    if style != "Wireframe" {
        let light = unit(light.unwrap_or([1.0, 1.0, -1.0]));
        let angle = ctx.num("hatch_angle_deg", 45.0);
        let (s, c) = angle.to_radians().sin_cos();
        let meeting = ctx.flag("perspective_hatching", false).then(|| camera.vanishing_point([c, 0.0, s])).flatten();
        let (low, high) = (ctx.num("hatch_density_min", 0.5), ctx.num("hatch_density_max", 4.0));
        let mut hatched = Hatch::default();
        for (corners, bright) in scene.faces(&shape, light) {
            let density = low + (1.0 - bright.min(1.0)) * (high - low);
            if density <= 0.0 || area(&corners) < 1e-6 {
                continue;
            }
            // Lines that meet in a point have no second direction to cross in.
            let crossed = ctx.flag("hatch_cross", false) && bright < 0.3 && meeting.is_none();
            for angle in [angle, angle + 90.0].iter().take(1 + crossed as usize) {
                match meeting {
                    Some(at) => fan(&corners, 1.0 / density, at, &mut out),
                    None => hatched.add(&corners, 1.0 / density, *angle),
                }
            }
        }
        hatched.finish(&mut out);
    }
    if ctx.cancelled() { Ok(Vec::new()) } else { Ok(out) }
}

pub fn camera(ctx: &Ctx, shift: Point) -> Camera {
    let view = ctx.values.get(CAMERA).and_then(Value::as_object);
    let [azimuth, elevation, distance, x, y, z, fov] =
        VIEW.map(|(k, _, default, ..)| view.and_then(|v| v.get(k)).and_then(Value::as_f64).unwrap_or(default));
    let flat = view.is_some_and(|v| v.get("projection").is_some_and(|p| p == "orthographic"));
    let page = [ctx.canvas.width_mm, ctx.canvas.height_mm];
    Camera::orbit(azimuth, elevation, distance, [x, y, z], (!flat).then_some(fov), page, shift)
}

pub fn hide(ctx: &Ctx) -> Option<usize> {
    ctx.flag("hlr_enabled", true).then(|| match ctx.text("hlr_quality", "Normal") {
        "Fast" => 8,
        "Normal" => 4,
        _ => 1,
    })
}

/// The solids of the other 3D Scene layers. One that can't be read just hides nothing.
pub fn others(ctx: &Ctx) -> Vec<Shape> {
    let all = ctx.values.get(OTHERS).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_object);
    all.filter_map(|values| shape(&Ctx { values, ..*ctx }, None).ok()).collect()
}

fn circle(steps: usize, at: impl Fn(f64) -> Vec3) -> Line3 {
    (0..=steps).map(|i| at(std::f64::consts::TAU * i as f64 / steps as f64)).collect()
}

fn shape(ctx: &Ctx, light: Option<Vec3>) -> Result<Shape, String> {
    let count = |k: &str, default: i64| ctx.int(k, default).max(1) as usize;
    let (pi, tau) = (std::f64::consts::PI, std::f64::consts::TAU);
    // Around an upright axis, starting at the back.
    let ring = |r: f64, y: f64| move |a: f64| [-r * a.sin(), y, -r * a.cos()];
    let mut lines: Vec<Line3> = Vec::new();
    let solid = match ctx.text("shape_type", "Sphere") {
        "Shaded Sphere" => {
            let r = ctx.num("sphere_radius", 1.0);
            let given = [("shaded_light_x", 1.0), ("shaded_light_y", 1.0), ("shaded_light_z", -1.0)].map(|(k, d)| ctx.num(k, d));
            let light = unit(light.unwrap_or(if length(given) > 1e-9 { given } else { [1.0, 1.0, -1.0] }));
            let up = if light[1].abs() > 0.99 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let a = unit(cross(light, up));
            let b = unit(cross(light, a));
            let total = count("shaded_max_lines", 30);
            for i in 0..=total {
                let t = i as f64 / total as f64;
                let (s, c) = (pi * t - pi / 2.0).sin_cos();
                if r * c < 1e-6 || t > 0.95 {
                    continue;
                }
                let steps = ((32.0 + 32.0 * (1.0 - t)) as usize).max(16);
                lines.push(circle(steps, |v| add(mul(light, r * s), mul(add(mul(a, v.cos()), mul(b, v.sin())), r * c))));
            }
            Solid::Sphere(r)
        }
        kind @ ("Cube" | "Striped Cube") => {
            let h = ctx.num("cube_size", 1.5) / 2.0;
            let line = |axis: usize, u: f64, v: f64| {
                // The other two axes in order.
                let (a, b) = [(1, 2), (0, 2), (0, 1)][axis];
                let mut p = [[0.0; 3]; 2];
                for (p, end) in p.iter_mut().zip([-h, h]) {
                    (p[axis], p[a], p[b]) = (end, u, v);
                }
                p.to_vec()
            };
            for axis in 0..3 {
                lines.extend([(-h, -h), (-h, h), (h, -h), (h, h)].map(|(u, v)| line(axis, u, v)));
            }
            let stripes = if kind == "Cube" { 1 } else { count("cube_stripes", 5) };
            for (normal, side) in [(0, h), (0, -h), (1, h), (1, -h), (2, h), (2, -h)] {
                for i in 1..stripes {
                    let v = 2.0 * h * i as f64 / stripes as f64 - h;
                    lines.push(match normal {
                        0 => line(1, side, v),
                        1 => line(0, side, v),
                        _ => line(0, v, side),
                    });
                }
            }
            Solid::Cube(h)
        }
        "Cone" => {
            let (r, h, n) = (ctx.num("cone_radius", 1.0), ctx.num("cone_height", 2.0), count("cone_lines", 12));
            let base = ring(r, -h / 2.0);
            lines.push(circle((n * 4).max(32), base));
            lines.extend((0..n).map(|i| vec![[0.0, h / 2.0, 0.0], base(tau * i as f64 / n as f64)]));
            Solid::Cone(r, h)
        }
        "Cylinder" => {
            let (r, h, n) = (ctx.num("cyl_radius", 1.0), ctx.num("cyl_height", 2.0), count("cyl_lines", 12));
            let ends = [ring(r, -h / 2.0), ring(r, h / 2.0)];
            lines.extend(ends.iter().map(|e| circle(48, e)));
            lines.extend((0..n).map(|i| ends.iter().map(|e| e(tau * i as f64 / n as f64)).collect()));
            Solid::Cylinder(r, h)
        }
        kind @ ("Plane" | "Terrain") => {
            let (h, n) = (ctx.num("plane_size", 4.0) / 2.0, count("plane_steps", 10));
            let at = |i: usize| 2.0 * h * i as f64 / n as f64 - h;
            if kind == "Plane" {
                lines.extend((0..=n).map(|i| vec![[-h, 0.0, at(i)], [h, 0.0, at(i)]]));
                lines.extend((0..=n).map(|i| vec![[at(i), 0.0, -h], [at(i), 0.0, h]]));
                Solid::Plane(h)
            } else {
                let point = |i: usize, j: usize| {
                    let (x, z) = (at(i), at(j));
                    [x, 0.5 * ((x * 1.2).sin() * (z * 0.9).cos() + (x * 2.3 + 0.5).sin() * (z * 2.1).sin()), z]
                };
                lines.extend((0..=n).map(|j| (0..=n).map(|i| point(i, j)).collect()));
                lines.extend((0..=n).map(|i| (0..=n).map(|j| point(i, j)).collect()));
                let cells = (0..n * n).map(|k| (k / n, k % n));
                Solid::Surface(Triangles::new(cells.flat_map(|(i, j)| {
                    let [a, b, c, d] = [point(i, j), point(i, j + 1), point(i + 1, j + 1), point(i + 1, j)];
                    [[a, b, c], [a, c, d]]
                }), false))
            }
        }
        "Shard" => {
            let (r, h, n) = (ctx.num("shard_radius", 1.0), ctx.num("shard_height", 2.0) / 2.0, count("shard_sides", 6).max(3));
            let around = circle(n, |a| [r * a.cos(), 0.0, r * a.sin()]);
            lines.push(around.clone());
            for tip in [h, -h] {
                lines.extend(around[..n].iter().map(|p| vec![[0.0, tip, 0.0], *p]));
            }
            let sides = around.windows(2).flat_map(|w| [[[0.0, h, 0.0], w[1], w[0]], [[0.0, -h, 0.0], w[0], w[1]]]);
            Solid::Surface(Triangles::new(sides, false))
        }
        "Mesh Import" => {
            let mesh = mesh(ctx, ctx.num("mesh_decimate", 1.0))?;
            let crease = ctx.num("mesh_crease_angle", 30.0);
            lines = mesh.edges(ctx.flag("mesh_all_edges", false) || crease == 0.0, crease);
            Solid::Mesh(mesh)
        }
        _ => {
            let (r, lat, lng) = (ctx.num("sphere_radius", 1.0), count("sphere_lat_lines", 8), count("sphere_lng_lines", 8));
            let at = |down: f64, a: f64| [r * down.sin() * a.cos(), r * down.sin() * a.sin(), r * down.cos()];
            lines.extend((1..lat).map(|i| circle((lng * 4).max(32), |a| at(pi * i as f64 / lat as f64, a))));
            let steps = (lat * 4).max(32);
            lines.extend((0..lng).map(|j| (0..=steps).map(|i| at(pi * i as f64 / steps as f64, tau * j as f64 / lng as f64)).collect()));
            Solid::Sphere(r)
        }
    };
    let place = Place {
        scale: ctx.num("uniform_scale", 1.0).max(1e-6),
        turn: turn(["rot_x", "rot_y", "rot_z"].map(|k| ctx.num(k, 0.0))),
        shift: ["pos_x", "pos_y", "pos_z"].map(|k| ctx.num(k, 0.0)),
    };
    Ok(Shape { solid, lines, place })
}

pub fn mesh(ctx: &Ctx, keep: f64) -> Result<std::sync::Arc<Mesh>, String> {
    match ctx.text("mesh_file", "").trim() {
        "" => Err("Load an STL or OBJ file first.".into()),
        file => Mesh::load(Path::new(file), keep),
    }
}

/// Size and place a mesh that was just chosen so that it fills the view or the page.
/// Files come in all units, so few of them fit as they are.
pub fn fit(generator: &str, values: &mut Values, canvas: &Canvas) {
    let text = |k: &str| values.get(k).and_then(Value::as_str).unwrap_or_default();
    let num = |k: &str| values.get(k).and_then(Value::as_f64).unwrap_or_default();
    if generator == "3D Scene" && text("shape_type") != "Mesh Import" {
        return;
    }
    let Ok(mesh) = Mesh::load(Path::new(text("mesh_file")), 1.0) else { return };
    let turn = turn(["rot_x", "rot_y", "rot_z"].map(num));
    let [low, high] = bounds(mesh.points.iter().map(|p| turned(*p, &turn)));
    let (size, middle) = (sub(high, low), mul(add(low, high), 0.5));
    let nice = |v: f64| {
        let digits = 10f64.powf(2.0 - v.log10().floor());
        (v * digits).floor() / digits
    };
    // Four units fill the default view.
    let in_view = 4.0 / length(size).max(EPSILON);
    if generator == "3D Scene" {
        let scale = nice(in_view).clamp(0.01, 20.0);
        values.insert("uniform_scale".into(), scale.into());
        for (k, v) in ["pos_x", "pos_y", "pos_z"].iter().zip(middle) {
            values.insert(k.to_string(), ((-v * scale * 1000.0).round() / 1000.0 + 0.0).clamp(-20.0, 20.0).into());
        }
        return;
    }
    let mut scale = in_view;
    if text("view_mode") != "Camera" {
        let axis = super::mesh_slicer::axis(text("slice_axis"));
        let [w, h] = match axis {
            0 => [size[1], size[2]],
            1 => [size[0], size[2]],
            _ => [size[0], size[1]],
        };
        let spread = if text("view_mode") == "Stacked" { num("slice_spacing_mm") * (num("num_slices") - 1.0) } else { 0.0 };
        let [x1, y1, x2, y2] = canvas.drawing_area();
        let (room_w, room_h) = (x2 - x1, y2 - y1);
        // With slices spread over the whole page something still has to show.
        scale = (room_w / w.max(EPSILON)).min((room_h - spread).max(room_h * 0.1) / h.max(EPSILON)) * 0.95;
    }
    values.insert("scale".into(), nice(scale).clamp(0.001, 100.0).into());
}

/// Point the camera at everything in the scene, from far enough to see it all.
pub fn frame(ctx: &Ctx, camera: &mut Values) {
    let mut shapes = others(ctx);
    if ctx.values.contains_key("shape_type") {
        shapes.extend(shape(ctx, None).ok());
    }
    let Some((middle, size)) = extent(&shapes) else { return };
    let fov = camera.get("fov").and_then(Value::as_f64).unwrap_or(45.0).to_radians() / 2.0;
    // The page may be narrower than it is high.
    let narrow = (fov.tan() * (ctx.canvas.width_mm / ctx.canvas.height_mm).min(1.0)).atan();
    let round = |v: f64| (v * 100.0).round() / 100.0 + 0.0;
    camera.insert("distance".into(), round(size / 2.0 / narrow.sin() * 1.05).clamp(0.1, 50.0).into());
    for (k, v) in ["look_at_x", "look_at_y", "look_at_z"].iter().zip(middle) {
        camera.insert(k.to_string(), round(v).clamp(-20.0, 20.0).into());
    }
}

/// Lines that darken the parts in shadow.
fn shadow_marks(ctx: &Ctx, dark: &[Polyline]) -> Vec<Polyline> {
    let density = ctx.num("shadow_density", 1.0);
    let spacing = (1.0 / density.max(1e-6)).max(0.05);
    let mut out = Vec::new();
    let style = ctx.text("shadow_style", "Thicken");
    if style == "Thicken" {
        for line in dark {
            for k in 1..=(density.round_ties_even() as i64).max(1) {
                out.extend([1.0, -1.0].map(|side| beside(line, side * k as f64 * spacing)));
            }
        }
        return out;
    }
    let angle = ctx.num("shadow_hatch_angle", 45.0);
    for angle in [angle, angle + 90.0].iter().take(if style == "Cross-Hatch" { 2 } else { 1 }) {
        let (s, c) = angle.to_radians().sin_cos();
        let (s, c) = (s * spacing * 0.75, c * spacing * 0.75);
        for line in dark {
            let (mut done, mut next) = (0.0, 0.0);
            for w in line.windows(2) {
                let (dx, dy) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
                let l = dx.hypot(dy);
                while l >= 1e-10 && next <= done + l {
                    let t = ((next - done) / l).clamp(0.0, 1.0);
                    let (x, y) = (w[0][0] + t * dx, w[0][1] + t * dy);
                    out.push(vec![[x - c, y - s], [x + c, y + s]]);
                    next += spacing;
                }
                done += l;
            }
        }
    }
    out
}

fn beside(line: &[Point], by: f64) -> Polyline {
    let normal = |a: Point, b: Point| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        if l > 1e-10 { [-dy / l, dx / l] } else { [0.0; 2] }
    };
    (0..line.len()).map(|i| {
        let a = if i > 0 { normal(line[i - 1], line[i]) } else { [0.0; 2] };
        let b = if i + 1 < line.len() { normal(line[i], line[i + 1]) } else { [0.0; 2] };
        let n = [a[0] + b[0], a[1] + b[1]];
        let l = n[0].hypot(n[1]).max(1e-10);
        [line[i][0] + n[0] / l * by, line[i][1] + n[1] / l * by]
    }).collect()
}

/// Outline and hatching of the shadow on the plane at `ground_plane_z`.
fn ground_shadow(ctx: &Ctx, shape: &Shape, light: Vec3) -> Vec<Line3> {
    let z = ctx.num("ground_plane_z", -2.0);
    if light[2] < 1e-6 {
        return Vec::new();
    }
    let above = shape.world_lines().into_iter().flatten().filter(|p| p[2] >= z);
    let outline = hull(above.map(|p| add(p, mul(light, (z - p[2]) / light[2]))).map(|p| [p[0], p[1]]).collect());
    if area(&outline) < 1e-6 {
        return Vec::new();
    }
    let mut lines = vec![outline.iter().chain([&outline[0]]).copied().collect::<Polyline>()];
    let (s, c) = ctx.num("shadow_hatch_angle", 45.0).to_radians().sin_cos();
    let spacing = (1.0 / ctx.num("shadow_density", 1.0).max(1e-6)).max(0.01);
    let [low, high] = bounds(outline.iter().map(|p| [p[0], p[1], 0.0]));
    let across = [low, high].iter().flat_map(|a| [low, high].map(|b| b[1] * c - a[0] * s)).collect::<Vec<_>>();
    let (mut t, end) = across.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v)));
    // A step too small for the size would never arrive.
    let spacing = spacing.max((end - t) / 20_000.0);
    while t <= end {
        lines.extend(chord(&outline, [-s * t, c * t], [c, s]).map(|l| l.to_vec()));
        t += spacing;
    }
    lines.into_iter().map(|l| l.into_iter().map(|p| [p[0], p[1], z]).collect()).collect()
}

/// Parallel lines over triangles. Those with the same angle (degrees) and spacing (both in
/// millionths) share their lines, so that a flat side made of many triangles has no seams.
#[derive(Default)]
struct Hatch(BTreeMap<(i64, i64, i64), Vec<[f64; 2]>>);

impl Hatch {
    fn add(&mut self, corners: &[Point; 3], spacing: f64, angle: f64) {
        let [angle, spacing] = [angle, spacing].map(|v| (v * 1e6).round().max(1.0) as i64);
        let (gap, (s, c)) = (spacing as f64 / 1e6, (angle as f64 / 1e6).to_radians().sin_cos());
        let across = corners.map(|p| p[1] * c - p[0] * s);
        let (low, high) = across.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v)));
        // No page reaches further.
        let (low, high) = (low.max(-20_000.0), high.min(20_000.0));
        for i in (low / gap).ceil() as i64..=(high / gap).floor() as i64 {
            let t = i as f64 * gap;
            if let Some(l) = chord(corners, [-s * t, c * t], [c, s]) {
                self.0.entry((angle, spacing, i)).or_default().push(l.map(|p| p[0] * c + p[1] * s));
            }
        }
    }

    fn finish(self, out: &mut Vec<Polyline>) {
        for ((angle, spacing, i), mut parts) in self.0 {
            let (t, (s, c)) = (i as f64 * spacing as f64 / 1e6, (angle as f64 / 1e6).to_radians().sin_cos());
            parts.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
            let mut whole: Vec<[f64; 2]> = Vec::new();
            for p in parts {
                match whole.last_mut() {
                    Some(l) if p[0] <= l[1] + 1e-6 => l[1] = l[1].max(p[1]),
                    _ => whole.push(p),
                }
            }
            out.extend(whole.iter().map(|l| l.iter().map(|a| [a * c - s * t, a * s + c * t]).collect::<Polyline>()));
        }
    }
}

/// Lines over a triangle that would all meet at `at`.
fn fan(corners: &[Point; 3], spacing: f64, at: Point, out: &mut Vec<Polyline>) {
    let (pi, tau) = (std::f64::consts::PI, std::f64::consts::TAU);
    let middle = [0, 1].map(|k| corners.iter().map(|p| p[k]).sum::<f64>() / 3.0 - at[k]);
    let far = middle[0].hypot(middle[1]);
    if far < 1e-6 {
        return;
    }
    let step = spacing / far;
    let start = middle[1].atan2(middle[0]);
    let angles = corners.map(|p| ((p[1] - at[1]).atan2(p[0] - at[0]) - start + pi).rem_euclid(tau) - pi);
    let (mut low, mut high) = angles.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v)));
    if high - low >= pi {
        // The meeting point is inside.
        (low, high) = (-pi, pi - step);
    }
    low -= step;
    while low <= high + step {
        let (s, c) = (start + low).sin_cos();
        out.extend(chord(corners, at, [c, s]).map(|l| l.to_vec()));
        low += step;
    }
}

