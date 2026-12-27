//! Mesh Slicer: a 3D model as the outlines of its cross sections.

use rayon::prelude::*;

use super::{Ctx, scene3d};
use crate::mesh::{Triangles, Vec3, bounds, length, mul, slice, sub};
use crate::model::{Point, Polyline};
use crate::scene3d::{Place, Scene, Shape, Solid, turn, turned};

pub fn axis(name: &str) -> usize {
    ["X", "Y"].iter().position(|a| *a == name).unwrap_or(2)
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let mesh = scene3d::mesh(ctx, 1.0)?;
    let by = turn(["rot_x", "rot_y", "rot_z"].map(|k| ctx.num(k, 0.0)));
    let mut points: Vec<Vec3> = mesh.points.iter().map(|p| turned(*p, &by)).collect();
    let axis = axis(ctx.text("slice_axis", "Z"));
    let (scale, view) = (ctx.num("scale", 10.0), ctx.text("view_mode", "Stacked"));
    let through_camera = view == "Camera";
    if through_camera {
        points.iter_mut().for_each(|p| *p = mul(*p, scale));
        let middle = [0, 1, 2].map(|k| points.iter().map(|p| p[k]).sum::<f64>() / points.len() as f64);
        points.iter_mut().for_each(|p| *p = sub(*p, middle));
    }
    let [low, high] = bounds(points.iter().copied());
    if high[axis] <= low[axis] {
        return Err("The mesh is flat along this axis. Slice it along another one.".into());
    }
    let count = ctx.int("num_slices", 40).max(1) as usize;
    let at = |i: usize| low[axis] + (high[axis] - low[axis]) * (i + 1) as f64 / (count + 1) as f64;
    let slices: Vec<_> = (0..count).into_par_iter().map(|i| {
        if ctx.cancelled() { Vec::new() } else { slice(&points, &mesh.faces, axis, at(i)) }
    }).collect();
    ctx.report(0.3);

    if through_camera {
        let place = Place { scale: 1.0, turn: turn([0.0; 3]), shift: [0.0; 3] };
        let faces = mesh.faces.iter().map(|f| f.map(|i| points[i]));
        let model = Shape { solid: Solid::Surface(Triangles::new(faces, true)), lines: Vec::new(), place };
        let others = scene3d::others(ctx);
        let scene = Scene {
            shapes: others.iter().chain([&model]).collect(),
            camera: &scene3d::camera(ctx, [0.0; 2]),
            hide: scene3d::hide(ctx),
            step: ctx.num("chop_step", 0.05).max(length(sub(high, low)) * 0.005),
            cancel: ctx.cancel,
        };
        let mut up = [0.0; 3];
        up[axis] = 1.0;
        let [lines, _] = scene.draw(&slices.concat(), up, None);
        return Ok(lines);
    }

    let (u, v) = [(1, 2), (0, 2), (0, 1)][axis];
    let spacing = if view == "Plan View" { 0.0 } else { ctx.num("slice_spacing_mm", 2.0) };
    let flat = |(i, slice): (usize, Vec<Vec<Vec3>>)| {
        slice.into_iter().map(move |l| l.iter().map(|p| [p[u] * scale, p[v] * scale + i as f64 * spacing]).collect::<Polyline>())
    };
    let mut out: Vec<Polyline> = slices.into_iter().enumerate().flat_map(flat).collect();
    let [low, high] = bounds(out.iter().flatten().map(|p: &Point| [p[0], p[1], 0.0]));
    let turn_over = if ctx.flag("flip_vertical", false) { -1.0 } else { 1.0 };
    out.iter_mut().flatten().for_each(|p| {
        p[0] += ctx.canvas.width_mm / 2.0 - (low[0] + high[0]) / 2.0;
        p[1] = ctx.canvas.height_mm / 2.0 + (p[1] - (low[1] + high[1]) / 2.0) * turn_over;
    });
    Ok(out)
}
