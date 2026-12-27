//! Generator catalogue (parameters and presets come from the Python app's schema)
//! and the generators ported so far.

use std::f64::consts::{E, PI, TAU};
use std::sync::{Arc, LazyLock, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::expr::Expr;
use crate::model::{Canvas, Layer, Point, Polyline};
use crate::raster::{Colour, Raster, compute_etf};
use crate::rng::{Pcg64, PyRandom};

mod ascii_art;
mod audio;
mod calligraphy;
mod circular_scribble;
mod contour_lines;
mod dog;
mod dot_grid;
mod flow_field;
mod fmm;
mod geometric_grid;
mod grid_pattern;
mod halftone;
mod hedcut;
mod lsystem;
pub mod map;
mod mesh_slicer;
mod mosaic;
mod penrose;
mod pixel_art;
mod rings;
mod scanline;
pub mod scene3d;
mod sketch;
mod spiral;
mod stipple;
mod tam;
mod text;
pub mod turtletoy;
mod voronoi;

pub type Values = Map<String, Value>;

#[derive(Deserialize)]
pub struct Param {
    #[serde(rename = "type")]
    pub kind: String,
    pub name: String,
    pub label: String,
    pub default: Value,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub randomizable: bool,
    #[serde(default)]
    pub visible_when: Option<Map<String, Value>>,
    #[serde(default)]
    pub min: f64,
    #[serde(default)]
    pub max: f64,
    #[serde(default)]
    pub step: f64,
    #[serde(default)]
    pub choices: Vec<String>,
    #[serde(default)]
    pub multiline: bool,
}

#[derive(Deserialize)]
pub struct Preset {
    pub name: String,
    pub params: Values,
}

type Run = fn(&Ctx) -> Result<Vec<Polyline>, String>;

#[derive(Deserialize)]
pub struct Generator {
    pub name: String,
    pub category: String,
    uses_image: bool,
    pub params: Vec<Param>,
    pub presets: Vec<Preset>,
    #[serde(skip)]
    pub run: Option<Run>,
    /// For generators that draw in several colours.
    #[serde(skip)]
    pub layers: Option<fn(&Ctx) -> Result<Vec<Layer>, String>>,
}

/// Every generator of the Python app; `run` is `None` until it has been ported.
pub static CATALOGUE: LazyLock<Vec<Generator>> = LazyLock::new(|| {
    let mut all: Vec<Generator> =
        serde_json::from_str(include_str!("../assets/generators.json")).expect("bundled schema is valid");
    for g in &mut all {
        g.run = match g.name.as_str() {
            "Parametric Curves" => Some(parametric),
            "Polar Curves" => Some(polar),
            "Modular Multiplication" => Some(modular),
            "Hatching" => Some(hatching),
            "Flow Image" => Some(flow_image),
            "Line Integral Convolution" => Some(lic),
            "Circular Scribble" => Some(circular_scribble::run),
            "Mosaic Hatching" => Some(mosaic::run),
            "Sketch" => Some(sketch::run),
            "XDoG" => Some(dog::xdog),
            "Coherent Lines (FDoG)" => Some(dog::fdog),
            "Edge Detect" => Some(contour_lines::edge_detect),
            "Contour Lines" => Some(contour_lines::run),
            "Hedcut" => Some(hedcut::run),
            "Stipple" => Some(stipple::run),
            "Scanline Halftone" => Some(scanline::run),
            "Dot Grid" => Some(dot_grid::run),
            "Dot Grid Halftone" => Some(halftone::run),
            "Voronoi / Delaunay" => Some(voronoi::run),
            "Flow Field" => Some(flow_field::run),
            "Spiral" => Some(spiral::run),
            "Concentric Rings" => Some(rings::run),
            "Geometric Grid" => Some(geometric_grid::run),
            "L-System / Fractal" => Some(lsystem::run),
            "Grid Pattern" => Some(grid_pattern::run),
            "Penrose Tiling" => Some(penrose::run),
            "Pixel Art" => Some(pixel_art::run),
            "ASCII Art" => Some(ascii_art::run),
            "Text" => Some(text::run),
            "Calligraphy" => Some(calligraphy::run),
            "Audio Waveform" => Some(audio::run),
            "Tonal Art Maps (TAM)" => Some(tam::run),
            "3D Scene" => Some(scene3d::run),
            "Mesh Slicer" => Some(mesh_slicer::run),
            "Map" => Some(map::run),
            "TurtleToy" => Some(turtletoy::run),
            _ => None,
        };
        g.layers = match g.name.as_str() {
            "Pixel Art" => Some(pixel_art::layers),
            "Map" => Some(map::layers),
            _ => None,
        };
        if g.name == "Map" {
            // Outside its parameters in the original.
            let new = |kind: &str, name: &str, label: &str, default: &str, description: &str, choices: &[&str]| Param {
                kind: kind.into(),
                name: name.into(),
                label: label.into(),
                default: default.into(),
                description: description.into(),
                choices: choices.iter().map(|c| c.to_string()).collect(),
                randomizable: false,
                ..seed("", None)
            };
            g.params.insert(0, new("StringParam", "location", "Location", "", "A city, a street or a landmark, like \"Petra, Jordan\"", &[]));
            let frame = "Requested area: what you asked for fills the page. All data: as in the Python app, long roads that leave the area shrink it";
            g.params.insert(3, new("ChoiceParam", "frame", "Frame", "Requested area", frame, &["Requested area", "All data"]));
        }
        if g.name == "Spiral" {
            // The Python app shows a blur of 1 or 2 but never applies it. Here the slider works,
            // so it has to start at 0 for the same drawing.
            g.params.iter_mut().filter(|p| p.name == "blur_radius").for_each(|p| p.default = 0.0.into());
            g.presets.iter_mut().for_each(|p| drop(p.params.insert("blur_radius".into(), 0.0.into())));
        }
        if g.name == "Sketch" {
            // The Python app draws a different sketch on every run. A seed keeps the live
            // preview steady and lets a drawing be repeated.
            g.params.push(seed("Change it to get a different sketch with the same settings", None));
        }
        if g.name == "3D Scene" {
            // So that it gets a button instead of a box to type a path in.
            g.params.iter_mut().filter(|p| p.name == "mesh_file").for_each(|p| p.kind = "FileParam".into());
        }
        if g.name == "Calligraphy" {
            g.params.iter_mut().filter(|p| p.name == "text").for_each(|p| p.multiline = true);
        }
        if g.name == "ASCII Art" {
            // Same reason: the original turns the letters differently every time.
            let random = serde_json::json!({"rotation_mode": ["Random"]});
            g.params.push(seed("Change it to turn the letters differently", random.as_object().cloned()));
        }
    }
    all
});

fn seed(description: &str, visible_when: Option<Values>) -> Param {
    Param {
        kind: "IntParam".into(),
        name: "seed".into(),
        label: "Random Seed".into(),
        default: 42.into(),
        description: description.into(),
        randomizable: true,
        visible_when,
        min: 0.0,
        max: 9999.0,
        step: 1.0,
        choices: Vec::new(),
        multiline: false,
    }
}

/// Bring numbers from a project back into the range of their controls. One absurd count would
/// use up all the memory as soon as the layer is drawn again.
pub fn tame(layer: &mut Layer) {
    let Some(info) = &mut layer.generator_info else { return };
    let info = if info.get("_generator_settings").is_some() { &mut info["_generator_settings"] } else { info };
    let Some(g) = info["generator_name"].as_str().and_then(find) else { return };
    let Some(values) = info.get_mut("params").and_then(Value::as_object_mut) else { return };
    for p in g.params.iter().filter(|p| ["IntParam", "FloatParam"].contains(&p.kind.as_str())) {
        let Some(v) = values.get(&p.name).and_then(Value::as_f64) else { continue };
        // Some presets go past the end of the slider.
        let known = g.presets.iter().filter_map(|q| q.params.get(&p.name)?.as_f64());
        let (min, max) = known.fold((p.min, p.max), |(a, b), v| (a.min(v), b.max(v)));
        if v < min || v > max {
            let v = v.clamp(min, max);
            values.insert(p.name.clone(), if p.kind == "IntParam" { (v as i64).into() } else { v.into() });
        }
    }
}

pub fn find(name: &str) -> Option<&'static Generator> {
    CATALOGUE.iter().find(|g| g.name.eq_ignore_ascii_case(name))
}

impl Generator {
    /// Record on the layers what drew them, the way the Python app does.
    pub fn sign(&self, layers: &mut [Layer], values: &Values) {
        let mode = match self.category.as_str() {
            "image" => "Image to Lines",
            "3d" => "3D Scene",
            "map" => "Map",
            _ => "Math Art",
        };
        let mut info = serde_json::json!({"generator_name": self.name, "mode": mode, "params": values});
        if let Some(place) = values.get("location") {
            info["location"] = place.clone();
        }
        if let Some(changed) = values.get(turtletoy::OVERRIDES) {
            info[turtletoy::OVERRIDES] = changed.clone();
        }
        if self.layers.is_some() {
            let run = uuid::Uuid::new_v4().to_string();
            info = serde_json::json!({"_generator_name": self.name, "_generator_run_id": run, "_generator_settings": info});
        }
        layers.iter_mut().for_each(|l| l.generator_info = Some(info.clone()));
    }

    pub fn defaults(&self) -> Values {
        self.params.iter().map(|p| (p.name.clone(), p.default.clone())).collect()
    }
    pub fn needs_image(&self) -> bool {
        self.category == "image"
    }
    /// The setting that names the file to draw from, if these settings need one.
    pub fn file_param(&self, values: &Values) -> Option<&Param> {
        self.params.iter().find(|p| p.kind == "FileParam" && p.visible(values))
    }
    /// Whether a picture has any effect, needed or not.
    pub fn takes_image(&self) -> bool {
        self.needs_image() || self.uses_image
    }
}

impl Param {
    /// To fill in with `..`.
    pub fn blank() -> Self {
        Self { default: Value::Null, randomizable: false, max: 0.0, ..seed("", None) }
    }
    pub fn visible(&self, values: &Values) -> bool {
        self.visible_when.iter().flatten().all(|(k, allowed)| {
            allowed.as_array().is_none_or(|a| values.get(k).is_some_and(|v| a.contains(v)))
        })
    }
}

/// Everything a generator run needs, shared with the UI for progress and cancelling.
pub struct Ctx<'a> {
    pub values: &'a Values,
    pub canvas: &'a Canvas,
    pub image: Option<&'a Raster>,
    pub colour: Option<&'a Colour>,
    pub cancel: &'a AtomicBool,
    pub progress: &'a AtomicU32,
    /// Something to tell the user about a drawing that did succeed.
    pub note: &'a Mutex<String>,
}

impl Ctx<'_> {
    fn num(&self, k: &str, default: f64) -> f64 {
        self.values.get(k).and_then(Value::as_f64).unwrap_or(default)
    }
    fn int(&self, k: &str, default: i64) -> i64 {
        self.num(k, default as f64) as i64
    }
    fn flag(&self, k: &str, default: bool) -> bool {
        self.values.get(k).and_then(Value::as_bool).unwrap_or(default)
    }
    fn text(&self, k: &str, default: &'static str) -> &str {
        self.values.get(k).and_then(Value::as_str).unwrap_or(default)
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Relaxed)
    }
    fn report(&self, fraction: f64) {
        self.progress.store((fraction * 1000.0) as u32, Relaxed);
    }

    /// The source image after this generator's own brightness/contrast/blur/invert controls.
    fn source(&self) -> Result<Raster, String> {
        let img = self.image.ok_or("Load a source image first.")?;
        Ok(img.adjusted(
            self.num("brightness", 0.0),
            self.num("contrast", 0.0),
            self.num("blur_radius", 1.0),
            self.flag("invert", false),
        ))
    }

    fn frame(&self, img: &Raster) -> Frame {
        let area = self.canvas.drawing_area();
        let fit = self.text("image_fit_mode", "fill");
        let mut r = image_rect(fit, img, area);
        if fit == "custom" {
            let (x, y) = ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0);
            let (w, h) = (self.num("image_width_mm", r[2] - r[0]) / 2.0, self.num("image_height_mm", r[3] - r[1]) / 2.0);
            r = [x - w, y - h, x + w, y + h];
        }
        if fit != "fill" {
            let (dx, dy) = (self.num("image_offset_x_mm", 0.0), self.num("image_offset_y_mm", 0.0));
            r = [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy];
        }
        Frame { x1: r[0], y1: r[1], x2: r[2], y2: r[3], w: r[2] - r[0], h: r[3] - r[1], iw: img.w as f64, ih: img.h as f64 }
    }

    fn offset(&self, mut paths: Vec<Polyline>) -> Vec<Polyline> {
        let (dx, dy) = (self.num("x_offset_mm", 0.0), self.num("y_offset_mm", 0.0));
        if dx != 0.0 || dy != 0.0 {
            paths.iter_mut().flatten().for_each(|p| *p = [p[0] + dx, p[1] + dy]);
        }
        paths
    }
}

pub fn image_rect(fit: &str, img: &Raster, [x1, y1, x2, y2]: [f64; 4]) -> [f64; 4] {
    if fit != "fit" {
        return [x1, y1, x2, y2];
    }
    let (dw, dh) = (x2 - x1, y2 - y1);
    let aspect = img.w as f64 / img.h as f64;
    let (w, h) = if aspect > dw / dh { (dw, dw / aspect) } else { (dh * aspect, dh) };
    let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
}

/// Where the image sits on the page, in mm.
#[derive(Clone, Copy)]
struct Frame {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    w: f64,
    h: f64,
    iw: f64,
    ih: f64,
}

impl Frame {
    fn px(&self, x: f64, y: f64) -> (f64, f64) {
        (
            ((x - self.x1) / self.w * self.iw).min(self.iw - 1.0).max(0.0),
            ((y - self.y1) / self.h * self.ih).min(self.ih - 1.0).max(0.0),
        )
    }
    fn mm(&self, px: f64, py: f64) -> Point {
        [self.x1 + px * self.w / self.iw, self.y1 + py * self.h / self.ih]
    }
    fn contains(&self, x: f64, y: f64) -> bool {
        self.x1 <= x && x <= self.x2 && self.y1 <= y && y <= self.y2
    }
}

/// The part of `a`-`b` inside a rectangle (Liang-Barsky).
pub fn clip(a: Point, b: Point, [x1, y1, x2, y2]: [f64; 4]) -> Option<[Point; 2]> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (mut t0, mut t1) = (0f64, 1f64);
    for (p, q) in [(-dx, a[0] - x1), (dx, x2 - a[0]), (-dy, a[1] - y1), (dy, y2 - a[1])] {
        if p == 0.0 && q < 0.0 {
            return None;
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else if p > 0.0 {
            t1 = t1.min(q / p);
        }
    }
    (t0 <= t1).then(|| [t0, t1].map(|t| [a[0] + t * dx, a[1] + t * dy]))
}

// ---------------------------------------------------------------------------
// Math curves
// ---------------------------------------------------------------------------

fn linspace(a: f64, b: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = (b - a) / (n.max(2) - 1) as f64;
    (0..n).map(move |i| if i + 1 == n && n > 1 { b } else { a + i as f64 * step })
}

/// Centre, rotate, scale and place a raw curve on the page.
fn place(ctx: &Ctx, mut pts: Polyline) -> Vec<Polyline> {
    pts.retain(|p| p[0].is_finite() && p[1].is_finite());
    if pts.is_empty() {
        return Vec::new();
    }
    let bounds = |pts: &[Point], a: usize| {
        pts.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| (lo.min(p[a]), hi.max(p[a])))
    };
    let ((xa, xb), (ya, yb)) = (bounds(&pts, 0), bounds(&pts, 1));
    let (cx, cy) = ((xa + xb) / 2.0, (ya + yb) / 2.0);
    let (s, c) = ctx.num("rotation_deg", 0.0).to_radians().sin_cos();
    for p in &mut pts {
        let (x, y) = (p[0] - cx, p[1] - cy);
        *p = [x * c - y * s, x * s + y * c];
    }
    let span = |(a, b): (f64, f64)| if b - a == 0.0 { 1.0 } else { b - a };
    let (sx, sy) = (span(bounds(&pts, 0)), span(bounds(&pts, 1)));
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let mut k = ctx.num("scale", 0.0);
    if k == 0.0 {
        k = ((x2 - x1) / sx).min((y2 - y1) / sy) * 0.9;
    }
    let (ox, oy) = ((x1 + x2) / 2.0 + ctx.num("x_offset_mm", 0.0), (y1 + y2) / 2.0 + ctx.num("y_offset_mm", 0.0));
    pts.iter_mut().for_each(|p| *p = [p[0] * k + ox, p[1] * k + oy]);
    vec![pts]
}

fn parametric(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let (xs, ys) = (ctx.text("x_expr", "sin(3*t)"), ctx.text("y_expr", "sin(4*t)"));
    let n = ctx.int("num_points", 5000).max(1) as usize;
    if xs == "__lorenz__" || ys == "__lorenz__" {
        return Ok(place(ctx, lorenz(ctx, n)));
    }
    let fx = Expr::parse(xs, "t").map_err(|e| format!("x(t): {e}"))?;
    let fy = Expr::parse(ys, "t").map_err(|e| format!("y(t): {e}"))?;
    let pts = linspace(ctx.num("t_start", 0.0), ctx.num("t_end", TAU), n)
        .map(|t| {
            let at = |e| format!("At t={t:.4}: {e}");
            Ok([fx.eval(t).map_err(at)?, fy.eval(t).map_err(at)?])
        })
        .collect::<Result<Polyline, String>>()?;
    Ok(place(ctx, pts))
}

/// Lorenz attractor, integrated with small fixed RK4 sub-steps.
fn lorenz(ctx: &Ctx, n: usize) -> Polyline {
    let (s, r, b) = (ctx.num("lorenz_sigma", 10.0), ctx.num("lorenz_rho", 28.0), ctx.num("lorenz_beta", 8.0 / 3.0));
    let f = |[x, y, z]: [f64; 3]| [s * (y - x), x * (r - z) - y, x * y - b * z];
    let add = |a: [f64; 3], d: [f64; 3], h: f64| std::array::from_fn(|i| a[i] + d[i] * h);
    let dt = ctx.num("t_end", 50.0) / (n.max(2) - 1) as f64;
    let sub = ((dt.abs() / 0.001).ceil() as usize).max(1);
    let h = dt / sub as f64;
    let mut p = [0.1; 3];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push([p[0], p[1]]);
        for _ in 0..sub {
            let k1 = f(p);
            let k2 = f(add(p, k1, h / 2.0));
            let k3 = f(add(p, k2, h / 2.0));
            let k4 = f(add(p, k3, h));
            p = std::array::from_fn(|i| p[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        }
        if ctx.cancelled() {
            break;
        }
    }
    out
}

fn polar(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let f = Expr::parse(ctx.text("r_expr", "sin(4*theta)"), "theta").map_err(|e| format!("r(theta): {e}"))?;
    let n = ctx.int("num_points", 5000).max(1) as usize;
    let pts = linspace(ctx.num("theta_start", 0.0), ctx.num("theta_end", TAU), n)
        .map(|t| {
            let r = f.eval(t).map_err(|e| format!("At theta={t:.4}: {e}"))?;
            Ok([r * t.cos(), r * t.sin()])
        })
        .collect::<Result<Polyline, String>>()?;
    Ok(place(ctx, pts))
}

fn modular(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let n = ctx.int("num_points", 200).max(1);
    let m = ctx.num("multiplier", 2.0);
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    let mut radius = ctx.num("radius_mm", 0.0);
    if radius == 0.0 {
        radius = (x2 - x1).min(y2 - y1) * 0.45;
    }
    let at = |i: i64| {
        let a = TAU * i as f64 / n as f64;
        [cx + radius * a.cos(), cy + radius * a.sin()]
    };
    let lines = (0..n)
        .map(|p| (p, ((p as f64 * m).round_ties_even() as i64).rem_euclid(n)))
        .filter(|(p, t)| p != t)
        .map(|(p, t)| vec![at(p), at(t)])
        .collect();
    Ok(ctx.offset(lines))
}

// ---------------------------------------------------------------------------
// Hatching
// ---------------------------------------------------------------------------

fn hatching(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let img = ctx.source()?;
    let f = ctx.frame(&img);
    let (a, b) = (ctx.num("min_spacing_mm", 0.5), ctx.num("max_spacing_mm", 5.0));
    let (mut lo, hi) = (a.min(b), a.max(b));
    if lo <= 0.0 {
        lo = 0.1;
    }
    let (a1, a2) = (ctx.num("angle_deg", 45.0), ctx.num("angle2_deg", 135.0));
    let mut out = match ctx.text("mode", "parallel") {
        "contour" => contour_hatch(ctx, &img, f, lo, hi),
        "cross" => {
            let mut lines = parallel_hatch(ctx, &img, f, a1, lo, hi);
            ctx.report(0.5);
            lines.extend(parallel_hatch(ctx, &img, f, a2, lo, hi));
            lines
        }
        _ => parallel_hatch(ctx, &img, f, a1, lo, hi),
    };
    let max_len = ctx.num("line_length_mm", 0.0);
    if max_len > 0.0 {
        out = out.iter().flat_map(|p| split_by_length(p, max_len)).collect();
    }
    Ok(ctx.offset(out))
}

fn parallel_hatch(ctx: &Ctx, img: &Raster, f: Frame, angle: f64, lo: f64, hi: f64) -> Vec<Polyline> {
    let (sin, cos) = angle.to_radians().sin_cos();
    let (cx, cy) = ((f.x1 + f.x2) / 2.0, (f.y1 + f.y2) / 2.0);
    let corners = [(f.x1, f.y1), (f.x2, f.y1), (f.x1, f.y2), (f.x2, f.y2)];
    let range = |g: &dyn Fn(f64, f64) -> f64| {
        corners.iter().fold((f64::MAX, f64::MIN), |(a, b), &(x, y)| {
            let v = g(x - cx, y - cy);
            (a.min(v), b.max(v))
        })
    };
    let (qa, qb) = range(&|x, y| -x * sin + y * cos);
    let (ta, tb) = range(&|x, y| x * cos + y * sin);
    let (qa, qb, ta, tb) = (qa - hi, qb + hi, ta - hi, tb + hi);
    let curve = ctx.text("density_curve", "linear");
    let max_iter = ((qb - qa) / lo) as usize + 1;

    // Line positions depend on each other, so find them first; then trace in parallel.
    let mut starts = Vec::new();
    let mut q = qa;
    let mut iter = 0;
    while q <= qb && iter <= max_iter {
        iter += 1;
        let sx = (cx - q * sin).clamp(f.x1, f.x2);
        let sy = (cy + q * cos).clamp(f.y1, f.y2);
        let (mut sum, mut n) = (0.0, 0);
        for k in 0..5 {
            let t = (k as f64 - 2.0) / 2.0 * (tb - ta) * 0.2;
            let (x, y) = (sx + t * cos, sy + t * sin);
            if f.contains(x, y) {
                sum += img.sample((x - f.x1) / f.w * f.iw, (y - f.y1) / f.h * f.ih);
                n += 1;
            }
        }
        if n == 0 {
            q += lo;
            continue;
        }
        let mean = sum / n as f64;
        let t = (mean / 255.0).clamp(0.0, 1.0);
        let t = match curve {
            "quadratic" => t * t,
            "logarithmic" => (t * (E - 1.0)).ln_1p(),
            _ => t,
        };
        if mean <= 240.0 {
            starts.push((sx, sy));
        }
        q += lo + t * (hi - lo);
    }

    let steps = ((tb - ta) / (lo * 0.5).max(0.5)) as usize;
    let steps = steps.max(2);
    let wave = ctx.flag("oscillation", false).then(|| Wave {
        amp: ctx.num("osc_amplitude", 1.0),
        len: ctx.num("osc_wavelength_mm", 2.0),
        saw: ctx.text("osc_mode", "Sine") == "Sawtooth",
    });
    starts
        .par_iter()
        .flat_map_iter(|&(sx, sy)| {
            let mut segs: Vec<Polyline> = Vec::new();
            let mut cur: Polyline = Vec::new();
            if !ctx.cancelled() {
                for k in 0..=steps {
                    let t = ta + k as f64 / steps as f64 * (tb - ta);
                    let (x, y) = (sx + t * cos, sy + t * sin);
                    let inside = f.x1 - 0.01 <= x && x <= f.x2 + 0.01 && f.y1 - 0.01 <= y && y <= f.y2 + 0.01;
                    let (px, py) = f.px(x, y);
                    if inside && img.sample(px, py) < 240.0 {
                        cur.push([x, y]);
                    } else {
                        segs.push(std::mem::take(&mut cur));
                    }
                }
                segs.push(cur);
            }
            segs.retain(|s| s.len() >= 2);
            if let Some(w) = &wave {
                segs.iter_mut().for_each(|s| w.apply(s, sin, cos, img, f));
            }
            segs
        })
        .collect()
}

struct Wave {
    amp: f64,
    len: f64,
    saw: bool,
}

impl Wave {
    fn apply(&self, line: &mut Polyline, sin: f64, cos: f64, img: &Raster, f: Frame) {
        if self.amp == 0.0 || self.len <= 0.0 {
            return;
        }
        let mut arc = 0.0;
        let mut prev = line[0];
        for p in line {
            let [x, y] = *p;
            arc += ((x - prev[0]).powi(2) + (y - prev[1]).powi(2)).sqrt();
            prev = [x, y];
            let (px, py) = f.px(x, y);
            let amp = self.amp * (1.0 - img.sample(px, py) / 255.0).max(0.0);
            let t = arc / self.len;
            let o = amp * if self.saw { 2.0 * t.fract() - 1.0 } else { (TAU * t).sin() };
            *p = [x - o * sin, y + o * cos];
        }
    }
}

fn contour_hatch(ctx: &Ctx, img: &Raster, f: Frame, lo: f64, hi: f64) -> Vec<Polyline> {
    let (gx, gy) = img.sobel(3);
    let step = lo * 0.5;
    let (nx, ny) = (((f.w / hi) as usize).max(2), ((f.h / hi) as usize).max(2));
    let max_steps = ((f.w + f.h) / step / 4.0) as usize;
    let cell = |x: f64, y: f64| {
        let (px, py) = f.px(x, y);
        (px as usize, py as usize)
    };
    (0..nx * ny)
        .into_par_iter()
        .filter_map(|i| {
            let mut x = f.x1 + ((i % nx) as f64 + 0.5) / nx as f64 * f.w;
            let mut y = f.y1 + ((i / nx) as f64 + 0.5) / ny as f64 * f.h;
            let (px, py) = cell(x, y);
            if img.at(px, py) > 220.0 || ctx.cancelled() {
                return None;
            }
            let mut trail = vec![[x, y]];
            for _ in 0..max_steps {
                let (px, py) = cell(x, y);
                let (a, b) = (gx.at(px, py), gy.at(px, py));
                let m = (a * a + b * b).sqrt();
                if m < 1.0 {
                    break;
                }
                x += -b / m * step;
                y += a / m * step;
                if !f.contains(x, y) {
                    break;
                }
                trail.push([x, y]);
            }
            (trail.len() >= 2).then_some(trail)
        })
        .collect()
}

fn split_by_length(p: &Polyline, max: f64) -> Vec<Polyline> {
    let mut out = Vec::new();
    let mut cur = vec![p[0]];
    let mut used = 0.0;
    for w in p.windows(2) {
        let (mut a, b) = (w[0], w[1]);
        loop {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            if len <= max - used {
                cur.push(b);
                used += len;
                break;
            }
            let t = (max - used) / len;
            a = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            cur.push(a);
            out.push(std::mem::replace(&mut cur, vec![a]));
            used = 0.0;
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    out
}

// ---------------------------------------------------------------------------
// Streamlines (Flow Image and LIC)
// ---------------------------------------------------------------------------

/// Trace both ways from a seed along a unit field; `sample` gives the field, or None to stop.
fn trace(seed: Point, step: f64, half: f64, sample: impl Fn(f64, f64) -> Option<(f64, f64)>, inside: impl Fn(f64, f64) -> bool) -> Polyline {
    let run = |sign: f64| {
        let [mut x, mut y] = seed;
        let mut len = 0.0;
        let mut pts = Vec::new();
        while len < half {
            let Some((vx, vy)) = sample(x, y) else { break };
            let m = (vx * vx + vy * vy).sqrt();
            if m < 0.01 {
                break;
            }
            x += sign * step * (vx / m);
            y += sign * step * (vy / m);
            len += step;
            if !inside(x, y) {
                break;
            }
            pts.push([x, y]);
        }
        pts
    };
    let mut line = run(-1.0);
    line.reverse();
    line.push(seed);
    line.extend(run(1.0));
    line
}

/// Drop lines whose midpoint is within `sep` of a darker line's midpoint.
fn separate(lines: Vec<(Polyline, f64)>, sep: f64) -> Vec<Polyline> {
    if sep <= 0.0 {
        return lines.into_iter().map(|l| l.0).collect();
    }
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|a, b| lines[*a].1.total_cmp(&lines[*b].1));
    let mut grid: std::collections::HashMap<(i64, i64), Vec<Point>> = Default::default();
    let mut keep = vec![false; lines.len()];
    for i in order {
        let l = &lines[i].0;
        let [x, y] = l[l.len() / 2];
        let (cx, cy) = ((x / sep).floor() as i64, (y / sep).floor() as i64);
        let clash = (-1..=1).flat_map(|dx| (-1..=1).map(move |dy| (cx + dx, cy + dy))).any(|c| {
            grid.get(&c).is_some_and(|b| b.iter().any(|p| (x - p[0]).powi(2) + (y - p[1]).powi(2) < sep * sep))
        });
        if !clash {
            grid.entry((cx, cy)).or_default().push([x, y]);
            keep[i] = true;
        }
    }
    lines.into_iter().zip(keep).filter(|(_, k)| *k).map(|(l, _)| l.0).collect()
}

/// Jittered seed grid over a `w` x `h` area, drawing random numbers in NumPy's order.
fn seed_grid(w: f64, h: f64, spacing: f64, jitter: f64, rng: &mut Pcg64) -> Vec<Point> {
    let nx = ((w / spacing).ceil() as usize).max(1);
    let ny = ((h / spacing).ceil() as usize).max(1);
    let mut out = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            let x = (ix as f64 + 0.5) * w / nx as f64 + rng.uniform(-jitter, jitter);
            let y = (iy as f64 + 0.5) * h / ny as f64 + rng.uniform(-jitter, jitter);
            out.push([x.clamp(0.0, w), y.clamp(0.0, h)]);
        }
    }
    out
}

/// Run `f` over all seeds in parallel, reporting progress and honouring cancel.
fn trace_all<T: Sync>(ctx: &Ctx, seeds: &[T], f: impl Fn(&T) -> Option<(Polyline, f64)> + Sync) -> Vec<(Polyline, f64)> {
    let done = AtomicU32::new(0);
    seeds
        .par_iter()
        .filter_map(|s| {
            if ctx.cancelled() {
                return None;
            }
            let d = done.fetch_add(1, Relaxed);
            if d % 256 == 0 {
                ctx.report(0.2 + 0.7 * d as f64 / seeds.len() as f64);
            }
            f(s)
        })
        .collect()
}

fn unit_field(gx: &Raster, gy: &Raster, along_edges: bool) -> (Raster, Raster) {
    let m = gx.zip(gy, |a, b| (a * a + b * b).sqrt() + 1e-8);
    let (ux, uy) = (gx.zip(&m, |v, m| v / m), gy.zip(&m, |v, m| v / m));
    if along_edges { (uy.map(|v| -v), ux) } else { (ux, uy) }
}

fn flow_image(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let img = ctx.source()?;
    let f = ctx.frame(&img);
    let out = if ctx.text("mode", "flow") == "squiggle" { squiggle(ctx, &img, f) } else { streamlines(ctx, &img, f) };
    Ok(ctx.offset(out))
}

fn streamlines(ctx: &Ctx, img: &Raster, f: Frame) -> Vec<Polyline> {
    let spacing = ctx.num("seed_spacing_mm", 2.0);
    let step = ctx.num("step_size_mm", 0.5).max(1e-3);
    let half = ctx.num("max_length_mm", 20.0) / 2.0;
    let skip_bg = ctx.flag("skip_background", true);
    let bg = ctx.num("bg_threshold", 240.0);
    let dense = ctx.flag("density_modulation", true);

    let sigma = (f.iw.min(f.ih) * 0.02).max(1.0);
    let smooth = img.gaussian_u8((sigma * 6.0 + 1.0).round_ties_even() as usize | 1, sigma);
    let (tx, ty) = match ctx.text("vector_field", "Edge Flow (ETF)") {
        "Edge Flow (ETF)" => compute_etf(
            &smooth.map(|v| v / 255.0),
            ctx.num("etf_kernel_radius", 5.0),
            ctx.int("etf_iterations", 3).max(1) as usize,
        ),
        kind => {
            let (gx, gy) = smooth.sobel(3);
            unit_field(&gx, &gy, kind == "Perpendicular Gradient")
        }
    };
    ctx.report(0.2);

    let mut rng = Pcg64::new(ctx.int("seed", 42).max(0) as u64);
    let base = (if dense { spacing * 0.3 } else { spacing }).max(0.1);
    let weighted = ctx.text("seed_mode", "Grid") == "Weighted Random";
    let candidates: Vec<Point> = if weighted {
        weighted_seeds(img, f, spacing, ctx.num("dark_bias", 1.8), &mut rng)
    } else {
        seed_grid(f.w, f.h, base, spacing * 0.3, &mut rng)
    };
    let limit = ctx.int("brightness_threshold", 230) as f64;
    let mut seeds: Vec<(Point, f64)> = Vec::new();
    for [x, y] in candidates {
        let p = [f.x1 + x, f.y1 + y];
        let (px, py) = f.px(p[0], p[1]);
        let b = img.sample(px, py);
        if b >= limit {
            continue;
        }
        if dense {
            // In weighted mode the Python app thins by the same grid spacing.
            let effective = spacing * (0.3 + 0.7 * b / 255.0);
            if rng.random() > (base / effective.max(1e-6)).powi(2) {
                continue;
            }
        }
        seeds.push((p, b));
    }

    let lines = trace_all(ctx, &seeds, |&(seed, b)| {
        if skip_bg && b >= bg {
            return None;
        }
        let line = trace(
            seed,
            step,
            half,
            |x, y| {
                let (px, py) = f.px(x, y);
                if skip_bg && img.sample(px, py) >= bg {
                    return None;
                }
                Some((tx.sample(px, py), ty.sample(px, py)))
            },
            |x, y| f.contains(x, y),
        );
        (line.len() >= 2).then_some((line, b))
    });
    separate(lines, ctx.num("separation_distance_mm", 0.8))
}

/// Seeds drawn with probability proportional to darkness.
fn weighted_seeds(img: &Raster, f: Frame, spacing: f64, bias: f64, rng: &mut Pcg64) -> Vec<Point> {
    let n = ((f.w * f.h / (spacing * spacing) * 1.5) as usize).max(1);
    let big = img.w.max(img.h);
    let map = if big > 512 {
        let s = 512.0 / big as f64;
        img.shrink_area(((img.w as f64 * s) as usize).max(1), ((img.h as f64 * s) as usize).max(1))
    } else {
        img.clone()
    };
    let mut p: Vec<f64> = map.data.iter().map(|v| (1.0 - v / 255.0).powf(bias as f32) as f64).collect();
    let sum: f64 = p.iter().sum();
    if sum > 0.0 {
        p.iter_mut().for_each(|v| *v /= sum);
    } else {
        p.fill(1.0 / map.data.len() as f64);
    }
    rng.choice_weighted(&p, n.min(p.len()))
        .into_iter()
        .map(|i| {
            [((i % map.w) as f64 + 0.5) / map.w as f64 * f.w, ((i / map.w) as f64 + 0.5) / map.h as f64 * f.h]
        })
        .collect()
}

fn squiggle(ctx: &Ctx, img: &Raster, f: Frame) -> Vec<Polyline> {
    let amplitude = ctx.num("amplitude_mm", 3.0) as f32;
    let frequency = ctx.num("frequency", 5.0);
    let spread = ctx.int("wave_spread", 0).max(0) as usize;
    let (skip_bg, bg) = (ctx.flag("skip_background", true), ctx.num("bg_threshold", 240.0));
    let mut amp = img.map(|v| amplitude * (1.0 - v / 255.0));
    if spread > 0 {
        amp = amp.gaussian(1, spread * 2 + 1, spread as f64 * 0.5);
    }
    let variation = ctx.num("displacement_variation", 0.0);
    let mut rng = PyRandom::new(ctx.int("seed", 42).unsigned_abs() as u32);
    let rows: Vec<(f64, f64)> = squiggle_rows(ctx, img, f)
        .into_iter()
        .map(|y| (y, if variation > 0.0 { (1.0 + variation * rng.uniform(-1.0, 1.0)).clamp(0.1, 2.0) } else { 1.0 }))
        .collect();
    let steps = (img.w * 2).max(100);
    rows.par_iter()
        .flat_map_iter(|&(y0, scale)| {
            let mut segs = Vec::new();
            let mut cur: Polyline = Vec::new();
            if !ctx.cancelled() {
                for k in 0..=steps {
                    let s = k as f64 / steps as f64;
                    let x = f.x1 + s * f.w;
                    let (px, py) = f.px(x, y0);
                    if skip_bg && img.sample(px, py) >= bg {
                        segs.push(std::mem::take(&mut cur));
                        continue;
                    }
                    let y = y0 + amp.sample(px, py) * scale * (2.0 * PI * frequency * s).sin();
                    cur.push([x, y.clamp(f.y1, f.y2)]);
                }
                segs.push(cur);
            }
            segs.retain(|s| s.len() >= 2);
            segs
        })
        .collect()
}

fn squiggle_rows(ctx: &Ctx, img: &Raster, f: Frame) -> Vec<f64> {
    let (lo, hi) = (ctx.num("min_spacing_mm", 0.5).max(1e-3), ctx.num("max_spacing_mm", 5.0));
    let mode = ctx.text("line_spacing", "Uniform");
    let profile: Vec<f64> =
        img.data.chunks(img.w).map(|r| r.iter().map(|v| *v as f64).sum::<f64>() / img.w as f64).collect();
    let adaptive = |y: f64| {
        let (_, py) = f.px(f.x1, y);
        let r = py as usize;
        let b = profile[r] * (1.0 - py.fract()) + profile[(r + 1).min(img.h - 1)] * py.fract();
        (lo + (b / 255.0).clamp(0.0, 1.0) * (hi - lo)).max(lo)
    };
    let count = if mode.contains("Grouped") { ctx.int("group_size", 3).max(1) } else { 1 };
    let intra = ctx.num("group_intra_spacing_mm", 0.5);
    let mut out = Vec::new();
    let mut y = f.y1;
    while y <= f.y2 {
        out.extend((0..count).map(|j| y + j as f64 * intra).filter(|v| *v <= f.y2));
        let gap = match mode {
            "Uniform" => lo,
            "Grouped" => ctx.num("group_gap_mm", 4.0).max(1e-3),
            _ => adaptive(y),
        };
        y += (count - 1) as f64 * intra + gap;
    }
    out
}

fn lic(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let img = ctx.source()?.map(|v| v / 255.0);
    let f = ctx.frame(&img);
    let (vx, vy) = match ctx.text("vector_field", "etf") {
        "etf" => compute_etf(&img, ctx.num("etf_kernel_radius", 5.0), ctx.int("etf_iterations", 3).max(1) as usize),
        kind => {
            let (gx, gy) = img.sobel(5);
            unit_field(&gx, &gy, kind != "gradient")
        }
    };
    ctx.report(0.2);
    let mut rng = Pcg64::new(42);
    let spacing = ctx.num("seed_spacing_mm", 2.0).max(0.001);
    let limit = ctx.int("brightness_threshold", 220) as f64 / 255.0;
    let dense = ctx.flag("density_modulation", true);
    let to_px = |x: f64, y: f64| (x / f.w * f.iw, y / f.h * f.ih);
    let mut seeds: Vec<(Point, f64)> = Vec::new();
    for [x, y] in seed_grid(f.w, f.h, spacing, spacing * 0.3, &mut rng) {
        let (px, py) = to_px(x, y);
        let b = img.sample_centered(px, py);
        if dense && (b >= limit || rng.random() > 1.0 - b / limit) {
            continue;
        }
        seeds.push(([x, y], b));
    }
    let step = ctx.num("step_size_mm", 0.5).max(1e-3);
    let half = ctx.num("kernel_length_mm", 15.0) / 2.0;
    let lines = trace_all(ctx, &seeds, |&(seed, b)| {
        let line = trace(
            seed,
            step,
            half,
            |x, y| {
                let (px, py) = to_px(x, y);
                Some((vx.sample_centered(px, py), vy.sample_centered(px, py)))
            },
            |x, y| (0.0..=f.w).contains(&x) && (0.0..=f.h).contains(&y),
        );
        Some((line, b))
    });
    let mut out = separate(lines, ctx.num("separation_distance_mm", 0.8));
    out.retain(|l| l.len() >= 2);
    out.iter_mut().flatten().for_each(|p| *p = [p[0] + f.x1, p[1] + f.y1]);
    Ok(ctx.offset(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> Raster {
        let (w, h) = (120, 160);
        let data = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - 60.0, (i / w) as f32 - 80.0);
                if x < -40.0 && y < -40.0 {
                    return 0.0; // a hard edge for the edge detectors
                }
                ((x * x + y * y).sqrt() * 3.0).min(255.0).trunc()
            })
            .collect();
        Raster { w, h, data }
    }

    /// Every preset of every ported generator must run and stay finite.
    #[test]
    fn every_preset_of_every_ported_generator_draws() {
        let (img, canvas) = (picture(), Canvas::from_preset("A4", 10.0).unwrap());
        let colour = Colour { w: img.w, h: img.h, data: img.data.iter().map(|v| [*v as u8, 255 - *v as u8, 90]).collect() };
        let mut runs = 0;
        for g in CATALOGUE.iter() {
            let Some(run) = g.run else { continue };
            let empty = Values::new();
            if g.name == "Map" {
                let all = [("include_buildings", true), ("include_place_labels", true)].map(|(k, v)| (k.to_string(), v.into()));
                crate::osm::tests::sample(map::request(&all.into_iter().chain([("location".to_string(), "Test".into())]).collect()));
            }
            // Two seconds of a rising tone for the one that draws sound, a box for the 3D ones.
            let solid = g.category == "3d";
            let sound = std::env::temp_dir().join(format!("plottter-test-{}.{}", std::process::id(), if solid { "obj" } else { "wav" }));
            if solid {
                std::fs::write(&sound, crate::mesh::tests::BOX).unwrap();
            } else if g.name == "Audio Waveform" {
                let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x00\x7d\0\0".to_vec();
                wav.extend((0..16000).flat_map(|i| ((((i * i) as f64 / 9000.0).sin() * 2e4) as i16).to_le_bytes()));
                std::fs::write(&sound, wav).unwrap();
            }
            for (name, preset) in g.presets.iter().map(|p| (p.name.as_str(), &p.params)).chain([("defaults", &empty)]) {
                let mut values = g.defaults();
                values.extend(preset.clone());
                if g.name == "Map" {
                    values.insert("location".into(), "Test".into());
                    for k in g.params.iter().filter(|p| p.name.ends_with("_labels")) {
                        values.insert(k.name.clone(), true.into());
                    }
                }
                if let Some(p) = g.file_param(&values) {
                    values.insert(p.name.clone(), sound.to_string_lossy().into());
                    scene3d::fit(&g.name, &mut values, &canvas);
                }
                let ctx = Ctx {
                    values: &values,
                    canvas: &canvas,
                    image: Some(&img),
                    colour: Some(&colour),
                    cancel: &AtomicBool::new(false),
                    progress: &AtomicU32::new(0),
                    note: &Mutex::default(),
                };
                let paths = match run(&ctx) {
                    // Depends on the computer.
                    Err(e) if e.contains("is not installed") => continue,
                    r => r.unwrap_or_else(|e| panic!("{} / {name}: {e}", g.name)),
                };
                assert!(!paths.is_empty(), "{} / {name} drew nothing", g.name);
                assert!(paths.iter().flatten().flatten().all(|v| v.is_finite()), "{} / {name}", g.name);
                runs += 1;
            }
            let _ = std::fs::remove_file(sound);
        }
        assert!(runs > 40, "{runs}");
    }

    #[test]
    fn image_generators_ask_for_an_image() {
        let g = find("hatching").unwrap();
        let ctx = Ctx {
            values: &g.defaults(),
            canvas: &Canvas::from_preset("A4", 10.0).unwrap(),
            image: None,
            colour: None,
            cancel: &AtomicBool::new(false),
            progress: &AtomicU32::new(0),
            note: &Mutex::default(),
        };
        assert!(g.run.unwrap()(&ctx).is_err());
    }
}
