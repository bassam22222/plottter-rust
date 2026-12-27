//! The desktop application.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui::{self, Align, Color32, Key, KeyboardShortcut, Layout, Modifiers, RichText, Sense, Stroke, Ui, pos2, vec2};
use serde_json::Value;

use crate::export::{self, Format};
use crate::font::{self, Face, INSTALLED};
use crate::generators::{CATALOGUE, Ctx, Generator, Param, Values, find, image_rect, map, scene3d, tame, turtletoy};
use crate::gl_canvas::{Draw, GlCanvas, View};
use crate::model::{Canvas, Layer, PAPER_PRESETS, Polyline, Project};
use crate::raster::{Colour, Raster};
use crate::mask::{self, Brush, Mask};
use crate::tools::{self, TOOLS, Tool as Rework};
use crate::{optimize, separate, theme};

const UNDO_LIMIT: usize = 100;
const UNDO_MASK_BYTES: usize = 256 << 20;
const SEPARATE: &str = "Separate colours";
const LAYER_COLORS: [&str; 8] = ["#000000", "#1d4ed8", "#b91c1c", "#15803d", "#a16207", "#7e22ce", "#0e7490", "#be185d"];
const PEN_MM: f32 = 0.3;
/// Settings some generators repeat; the Fit / Stretch switch above them is the one that counts.
const PLACEMENT: [&str; 5] = ["image_fit_mode", "image_width_mm", "image_height_mm", "image_offset_x_mm", "image_offset_y_mm"];

const NEW: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::N);
const OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);
const SAVE: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::S);
const EXPORT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::E);
const UNDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
const REDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z);
const GENERATE: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Enter);

#[derive(Clone, Copy, PartialEq)]
enum Pending {
    New,
    Open,
    Quit,
}

enum Picked {
    Open(PathBuf),
    Save(PathBuf, Option<Pending>),
    Export(PathBuf),
    Image(PathBuf),
    /// A file for the generator that draws from one.
    Source(&'static Generator, PathBuf),
}

/// What a job made.
enum Drawn {
    /// New paths for existing layers.
    Paths(Vec<(String, Vec<Polyline>)>),
    /// The same, with something the user should know about it.
    Noted(Vec<(String, Vec<Polyline>)>, String),
    /// A whole set of layers, one per colour.
    Layers(Vec<Layer>),
}

struct Job {
    layer: String,
    /// What drew this; `None` for processing jobs, which keep the layer's settings.
    by: Option<(&'static Generator, Values)>,
    live: bool,
    cancel: Arc<AtomicBool>,
    progress: Arc<AtomicU32>,
    result: Receiver<Result<Drawn, String>>,
    started: Instant,
    label: String,
    /// Where the camera or the map was, under its name in the project.
    view: Option<(&'static str, Value)>,
}

/// What the left panel is for.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Draw,
    Separate,
    Mask,
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Brush,
    Rectangle,
    Ellipse,
    Polygon,
    Lasso,
}

struct MaskTools {
    tool: Tool,
    brush: Brush,
    /// The stroke or shape under way, on the page.
    points: Vec<[f64; 2]>,
    /// The button went down on the canvas and is still down.
    down: bool,
    grow: f64,
    feather: f64,
    name: String,
    /// The saved mask that was loaded or saved last.
    loaded: Option<String>,
    texture: Option<egui::TextureHandle>,
    /// The mask changed since the texture was made.
    stale: bool,
}

/// The window with the tools. What they do shows on the page until it is kept or cancelled.
struct Workshop {
    tool: &'static Rework,
    values: HashMap<&'static str, Values>,
    /// The layers as they were when the window opened. `None` while it is closed.
    before: Option<Vec<(String, Arc<Vec<Polyline>>)>>,
    /// The page shows an older setting.
    due: bool,
    applied: bool,
}

/// What happens to drawings when the page changes.
#[derive(Clone, Copy, PartialEq)]
enum Resize {
    Keep,
    Fit,
    Stretch,
}

struct Source {
    name: String,
    raw: Arc<Colour>,
    colour: Arc<Colour>,
    ready: Arc<Raster>,
    texture: egui::TextureHandle,
}

struct Status {
    text: String,
    error: bool,
}

#[derive(Default, Clone, Copy)]
struct Stats {
    paths: usize,
    points: usize,
    segments: usize,
    draw_mm: f64,
    travel_mm: f64,
}

pub struct App {
    project: Project,
    file: Option<PathBuf>,
    dirty: bool,
    undo: Vec<Project>,
    redo: Vec<Project>,
    /// Layer whose latest undo step came from live preview; further live runs reuse it.
    live_step: Option<String>,
    selected: usize,

    generator: &'static Generator,
    values: HashMap<&'static str, Values>,
    /// Shared by all 3D layers. The project holds the one its layers were drawn with.
    camera: Values,
    /// Where the map was moved to; null shows all of it.
    map_view: Value,
    /// Dragging on the canvas turns the camera or moves the map instead of the page.
    orbit: bool,
    preset: Option<&'static str>,
    mode: Mode,
    separation: separate::Settings,
    masks: MaskTools,
    workshop: Workshop,
    resize: Resize,
    live: bool,
    live_due: bool,
    source: Option<Source>,
    auto_contrast: bool,
    fit: &'static str,

    job: Option<Job>,
    dialog: Option<Receiver<Option<Picked>>>,
    status: Status,
    confirm: Option<Pending>,
    quitting: bool,

    export_open: bool,
    format: Format,
    export_settings: export::Settings,
    simplify_mm: f64,

    zoom: f32,
    pan: egui::Vec2,
    /// Top left corner of the canvas in the window.
    canvas_at: egui::Pos2,
    fitted: bool,
    show_travel: bool,
    show_image: bool,
    reveal: f32,
    playing: bool,
    gl: Arc<Mutex<GlCanvas>>,
    travel: Option<(Vec<Arc<Vec<Polyline>>>, Arc<Vec<Polyline>>)>,
    stats: HashMap<String, (Arc<Vec<Polyline>>, Stats)>,
    title: String,
}

/// The generator settings behind a layer.
fn settings(l: &Layer) -> Option<&Value> {
    let info = l.generator_info.as_ref()?;
    Some(info.get("_generator_settings").unwrap_or(info))
}

impl App {
    pub fn new(ctx: &egui::Context, open: Option<&Path>) -> Self {
        theme::apply(ctx);
        let generator = find("Parametric Curves").expect("ported generator");
        let mut app = Self {
            project: Project::default(),
            file: None,
            dirty: false,
            undo: Vec::new(),
            redo: Vec::new(),
            live_step: None,
            selected: 0,
            generator,
            values: HashMap::new(),
            camera: scene3d::default_camera(),
            map_view: Value::Null,
            orbit: true,
            preset: None,
            mode: Mode::Draw,
            separation: separate::Settings::default(),
            masks: MaskTools {
                tool: Tool::Brush,
                brush: Brush { size_mm: 5.0, erase: false },
                points: Vec::new(),
                down: false,
                grow: 0.0,
                feather: 0.0,
                name: String::new(),
                loaded: None,
                texture: None,
                stale: true,
            },
            workshop: Workshop { tool: &TOOLS[0], values: HashMap::new(), before: None, due: false, applied: false },
            resize: Resize::Keep,
            live: true,
            live_due: false,
            source: None,
            auto_contrast: true,
            fit: "fit",
            job: None,
            dialog: None,
            status: Status { text: "Pick a generator, then press Generate.".into(), error: false },
            confirm: None,
            quitting: false,
            export_open: false,
            format: Format::Svg,
            export_settings: export::Settings::default(),
            simplify_mm: 0.05,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            canvas_at: egui::Pos2::ZERO,
            fitted: true,
            show_travel: false,
            show_image: true,
            reveal: 1.0,
            playing: false,
            gl: Arc::default(),
            travel: None,
            stats: HashMap::new(),
            title: String::new(),
        };
        app.select_generator(generator);
        if let Some(p) = open {
            app.open(p);
        }
        app
    }

    // --- state changes ----------------------------------------------------

    fn info(&mut self, text: impl Into<String>) {
        self.status = Status { text: text.into(), error: false };
    }
    fn error(&mut self, text: impl Into<String>) {
        self.status = Status { text: text.into(), error: true };
    }

    /// Record the current project before changing it.
    fn checkpoint(&mut self) {
        self.undo.push(self.project.clone());
        if self.undo.len() > UNDO_LIMIT {
            self.undo.remove(0);
        }
        // Every step can hold a mask of its own, megabytes each on large paper.
        let mut size = 0;
        let mut seen = std::ptr::null();
        let keep = self.undo.iter().rev().take_while(|p| {
            if let Some(m) = p.mask.as_ref().filter(|m| Arc::as_ptr(m) != seen) {
                seen = Arc::as_ptr(m);
                size += m.data.len();
            }
            size <= UNDO_MASK_BYTES
        });
        let drop = self.undo.len() - keep.count().max(1);
        self.undo.drain(..drop);
        self.redo.clear();
        self.live_step = None;
        self.dirty = true;
    }

    fn step_history(&mut self, back: bool) {
        self.cancel_job();
        let (from, to) = if back { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
        if let Some(p) = from.pop() {
            to.push(std::mem::replace(&mut self.project, p));
            self.live_step = None;
            self.dirty = true;
            self.masks.stale = true;
            self.masks.points.clear();
            self.masks.down = false;
            self.select_layer(self.selected);
        }
    }

    fn replace_project(&mut self, mut project: Project, file: Option<PathBuf>) {
        self.cancel_job();
        project.layers.iter_mut().for_each(tame);
        self.project = project;
        self.file = file;
        self.dirty = false;
        self.undo.clear();
        self.redo.clear();
        self.live_step = None;
        self.fitted = true;
        self.masks.stale = true;
        self.masks.points.clear();
        (self.masks.loaded, self.masks.name) = (None, String::new());
        self.select_layer(0);
    }

    fn open(&mut self, path: &Path) {
        match Project::load(path) {
            Ok(p) => {
                self.info(format!("Opened {}", path.display()));
                self.replace_project(p, Some(path.into()));
            }
            Err(e) => self.error(format!("Could not open {}: {e}", path.display())),
        }
    }

    fn save_to(&mut self, path: PathBuf) -> bool {
        let path = if path.extension().is_none() { path.with_extension("plottter") } else { path };
        self.project.name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        match self.project.save(&path) {
            Ok(()) => {
                self.info(format!("Saved {}", path.display()));
                self.file = Some(path);
                self.dirty = false;
                true
            }
            Err(e) => {
                self.error(format!("Could not save: {e}"));
                false
            }
        }
    }

    fn save(&mut self, ctx: &egui::Context, then: Option<Pending>) {
        match self.file.clone() {
            Some(p) => {
                if self.save_to(p) {
                    self.proceed(ctx, then);
                }
            }
            None => {
                let name = format!("{}.plottter", export::file_stem(&self.project.name));
                self.pick(ctx, move || {
                    let d = rfd::FileDialog::new().add_filter("Plottter project", &["plottter"]).set_file_name(name);
                    d.save_file().map(|p| Picked::Save(p, then))
                });
            }
        }
    }

    /// Do something that discards the project, asking first when there is unsaved work.
    fn guarded(&mut self, ctx: &egui::Context, what: Pending) {
        if self.dirty {
            self.confirm = Some(what);
        } else {
            self.proceed(ctx, Some(what));
        }
    }

    fn proceed(&mut self, ctx: &egui::Context, what: Option<Pending>) {
        match what {
            Some(Pending::New) => self.replace_project(Project::default(), None),
            Some(Pending::Open) => self.pick(ctx, || {
                rfd::FileDialog::new().add_filter("Plottter project", &["plottter"]).pick_file().map(Picked::Open)
            }),
            Some(Pending::Quit) => {
                self.quitting = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            None => {}
        }
    }

    /// Run a native file dialog without freezing the window.
    fn pick(&mut self, ctx: &egui::Context, dialog: impl FnOnce() -> Option<Picked> + Send + 'static) {
        if self.dialog.is_some() {
            return;
        }
        let (tx, rx) = channel();
        self.dialog = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(dialog());
            ctx.request_repaint();
        });
    }

    fn select_generator(&mut self, g: &'static Generator) {
        self.generator = g;
        self.preset = None;
        self.values.entry(&g.name).or_insert_with(|| g.defaults());
    }

    /// Back to the defaults with these changes, keeping the file to draw from.
    fn restart(&mut self, changes: Values) {
        let g = self.generator;
        let mut v = g.defaults();
        v.extend(changes);
        let place = ["location", "radius_km", "extent_mode"].iter().filter(|_| g.name == "Map").map(|k| k.to_string());
        for k in g.params.iter().filter(|p| p.kind == "FileParam").map(|p| p.name.clone()).chain(place) {
            if let Some(kept) = self.values[g.name.as_str()].get(&k) {
                v.insert(k, kept.clone());
            }
        }
        scene3d::fit(&g.name, &mut v, &self.project.canvas);
        self.values.insert(&g.name, v);
    }

    fn set_file(&mut self, g: &'static Generator, path: &Path) {
        let values = self.values.entry(&g.name).or_insert_with(|| g.defaults());
        let Some(p) = g.file_param(values) else { return };
        values.insert(p.name.clone(), path.to_string_lossy().into());
        scene3d::fit(&g.name, values, &self.project.canvas);
        self.live_due = true;
    }

    /// Select a layer and bring back the settings that produced it.
    fn select_layer(&mut self, i: usize) {
        self.selected = i.min(self.project.layers.len().saturating_sub(1));
        self.camera = scene3d::default_camera();
        self.camera.extend(self.project.metadata.get("scene3d_camera").and_then(Value::as_object).cloned().unwrap_or_default());
        self.map_view = self.project.metadata.get("map_view").cloned().unwrap_or_default();
        if let Some(s) = self.layer().and_then(separate::Settings::of) {
            self.separation = s;
            return;
        }
        let Some(info) = self.project.layers.get(self.selected).and_then(settings) else { return };
        let Some(g) = info["generator_name"].as_str().and_then(find).filter(|g| g.run.is_some()) else { return };
        let mut values = g.defaults();
        for (k, v) in info["params"].as_object().into_iter().flatten() {
            // Fonts are also stored by name, next to their setting.
            if values.contains_key(k) || k.starts_with("font_") {
                values.insert(k.clone(), v.clone());
            }
        }
        // The Python app keeps the place next to the settings.
        if let Some(place) = info.get("location").filter(|_| values.contains_key("location")) {
            values.insert("location".into(), place.clone());
        }
        if let Some(changed) = info.get(turtletoy::OVERRIDES).filter(|_| g.name == "TurtleToy") {
            values.insert(turtletoy::OVERRIDES.into(), changed.clone());
        }
        self.select_generator(g);
        self.values.insert(&g.name, values);
    }

    fn layer(&self) -> Option<&Layer> {
        self.project.layers.get(self.selected)
    }

    fn add_layer(&mut self) {
        self.checkpoint();
        let n = self.project.layers.len();
        self.project.layers.push(Layer::new(format!("Layer {}", n + 1), LAYER_COLORS[n % LAYER_COLORS.len()]));
        self.selected = n;
    }

    // --- background work --------------------------------------------------

    fn cancel_job(&mut self) {
        if let Some(j) = self.job.take() {
            j.cancel.store(true, Relaxed);
        }
    }

    fn start(
        &mut self,
        ctx: &egui::Context,
        label: String,
        by: Option<(&'static Generator, Values)>,
        live: bool,
        work: impl FnOnce(&AtomicBool, &AtomicU32) -> Result<Drawn, String> + Send + 'static,
    ) {
        let Some(layer) = self.layer() else { return self.error("Add a layer first.") };
        if layer.locked {
            return self.error(format!("\"{}\" is locked. Unlock it or pick another layer.", layer.name));
        }
        let layer = layer.id.clone();
        self.cancel_job();
        let (tx, result) = channel();
        let (cancel, progress) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU32::new(0)));
        let (c, p, ctx) = (cancel.clone(), progress.clone(), ctx.clone());
        std::thread::spawn(move || {
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&c, &p)));
            let _ = tx.send(out.unwrap_or_else(|_| Err("The operation failed unexpectedly.".into())));
            ctx.request_repaint();
        });
        self.job = Some(Job { layer, by, live, cancel, progress, result, started: Instant::now(), label, view: None });
    }

    fn generate(&mut self, ctx: &egui::Context, live: bool) {
        let g = self.generator;
        let Some(run) = g.run else { return };
        if g.needs_image() && self.source.is_none() {
            return self.error("This generator draws from a picture. Load an image first.");
        }
        let mut values = self.values[g.name.as_str()].clone();
        let by = Some((g, values.clone()));
        let Some(layer) = self.layer().map(|l| l.id.clone()) else { return self.error("Add a layer first.") };
        if g.layers.is_some() && self.set(self.selected).iter().any(|i| self.project.layers[*i].locked) {
            return self.error("One of these colour layers is locked. Unlock it to draw them again.");
        }
        values.insert("image_fit_mode".into(), self.fit.into());
        if g.category == "3d" {
            return self.generate_3d(ctx, by, live, layer, values);
        }
        if g.name == "Map" {
            values.insert(map::VIEW.into(), self.map_view.clone());
        }
        let canvas = self.project.canvas.clone();
        let (image, colour) = self.source.as_ref().map(|s| (s.ready.clone(), s.colour.clone())).unzip();
        self.start(ctx, g.name.clone(), by, live, move |cancel, progress| {
            let note = Mutex::default();
            let ctx = Ctx { values: &values, canvas: &canvas, image: image.as_deref(), colour: colour.as_deref(), cancel, progress, note: &note };
            match g.layers {
                Some(layers) => layers(&ctx).map(Drawn::Layers),
                None => {
                    let paths = vec![(layer, run(&ctx)?)];
                    let note = note.into_inner().unwrap();
                    Ok(if note.is_empty() { Drawn::Paths(paths) } else { Drawn::Noted(paths, note) })
                }
            }
        });
        if let Some(j) = self.job.as_mut().filter(|_| g.name == "Map") {
            j.view = Some(("map_view", self.map_view.clone()));
        }
    }

    /// Draw a 3D layer, and again the others that hide behind it or share its camera.
    fn generate_3d(&mut self, ctx: &egui::Context, by: Option<(&'static Generator, Values)>, live: bool, layer: String, mut values: Values) {
        let g = self.generator;
        let through_camera = scene3d::uses_camera(&g.name, &values);
        // Every 3D layer with its settings; the solid ones hide what is behind them.
        let mut all: Vec<(String, &'static Generator, Values)> = Vec::new();
        for l in &self.project.layers {
            if l.id == layer {
                values.remove("image_fit_mode");
                all.push((layer.clone(), g, std::mem::take(&mut values)));
            } else if let Some(info) = settings(l)
                && let Some(g) = info["generator_name"].as_str().and_then(find)
                && let Some(v) = info["params"].as_object().filter(|v| scene3d::uses_camera(&g.name, v))
            {
                all.push((l.id.clone(), g, v.clone()));
            }
        }
        let canvas = self.project.canvas.clone();
        let locked: Vec<String> = self.project.layers.iter().filter(|l| l.locked).map(|l| l.id.clone()).collect();
        let view = Value::from(self.camera.clone());
        let used = through_camera.then(|| ("scene3d_camera", view.clone()));
        self.start(ctx, g.name.clone(), by, live, move |cancel, progress| {
            let mut drawn = Vec::new();
            for (id, g, values) in &all {
                if *id != layer && (!through_camera || locked.contains(id)) {
                    continue;
                }
                let others = all.iter().filter(|o| o.0 != *id && o.1.name == "3D Scene").map(|o| Value::from(o.2.clone()));
                let mut values = values.clone();
                values.insert(scene3d::OTHERS.into(), others.collect());
                values.insert(scene3d::CAMERA.into(), view.clone());
                let ctx = Ctx { values: &values, canvas: &canvas, image: None, colour: None, cancel, progress, note: &Mutex::default() };
                match g.run.map(|run| run(&ctx)) {
                    Some(Ok(paths)) => drawn.push((id.clone(), paths)),
                    // A file missing for another layer must not stop this one.
                    Some(Err(e)) if *id == layer => return Err(e),
                    _ => {}
                }
            }
            Ok(Drawn::Paths(drawn))
        });
        if let Some(j) = &mut self.job {
            j.view = used;
        }
    }

    /// Layers that were drawn together with layer `i`, itself included.
    fn set(&self, i: usize) -> Vec<usize> {
        let run = |l: &Layer| l.generator_info.as_ref().and_then(|v| v["_generator_run_id"].as_str().map(str::to_owned));
        let ours = self.project.layers.get(i).and_then(run);
        (0..self.project.layers.len()).filter(|k| *k == i || ours.is_some() && run(&self.project.layers[*k]) == ours).collect()
    }

    /// Run a tool on the selected layer's paths, and on the other colours drawn with it.
    fn process(
        &mut self,
        ctx: &egui::Context,
        label: &str,
        work: impl Fn(&[Polyline], &AtomicBool, &AtomicU32) -> Vec<Polyline> + Send + 'static,
    ) {
        let layers = self.set(self.selected).into_iter().map(|i| &self.project.layers[i]);
        // The credit on a map belongs in the margin that Clip clears.
        let credit = |l: &Layer| ["Clip", "Mask"].contains(&label) && l.name == map::CREDIT_LAYER;
        let todo: Vec<_> = layers.filter(|l| !l.locked && !l.paths.is_empty() && !credit(l)).map(|l| (l.id.clone(), l.paths.clone())).collect();
        if todo.is_empty() && self.layer().is_some_and(|l| !l.locked) {
            return self.error("This layer is empty. Generate something first.");
        }
        self.start(ctx, label.into(), None, false, move |cancel, progress| {
            Ok(Drawn::Paths(todo.into_iter().map(|(id, paths)| (id, work(&paths, cancel, progress))).collect()))
        });
    }

    fn open_workshop(&mut self) {
        let layers = self.set(self.selected).into_iter().map(|i| &self.project.layers[i]);
        let before: Vec<_> = layers.filter(|l| !l.locked && !l.paths.is_empty() && l.name != map::CREDIT_LAYER).map(|l| (l.id.clone(), l.paths.clone())).collect();
        if self.layer().is_some_and(|l| l.locked) {
            return self.error("This layer is locked. Unlock it or pick another layer.");
        }
        if before.is_empty() {
            return self.error("This layer is empty. Generate something first.");
        }
        self.cancel_job();
        self.live_step = None;
        self.workshop.before = Some(before);
        (self.workshop.due, self.workshop.applied) = (true, false);
    }

    fn close_workshop(&mut self, keep: bool) {
        self.cancel_job();
        if !keep && self.workshop.applied {
            self.step_history(true);
            self.redo.pop();
        }
        self.live_step = None;
        self.workshop.before = None;
    }

    fn workshop_window(&mut self, ctx: &egui::Context) {
        let Some(before) = self.workshop.before.clone() else { return };
        // Always from the lines as they were, so that a setting can go back.
        let nearly = self.job.as_ref().is_some_and(|j| j.started.elapsed().as_millis() < 300);
        if self.workshop.due && !nearly {
            self.workshop.due = false;
            let tool = self.workshop.tool;
            let values = self.workshop.values.entry(tool.name).or_insert_with(|| tool.defaults()).clone();
            let lines = before.clone();
            self.start(ctx, tool.name.into(), None, true, move |cancel, _| {
                let mut out = Vec::new();
                for (id, paths) in lines {
                    if cancel.load(Relaxed) {
                        break;
                    }
                    out.push((id, tool.run(&paths, &values)));
                }
                Ok(Drawn::Paths(out))
            });
        }
        let (mut keep, mut cancel) = (false, false);
        let at = self.canvas_at + vec2(16.0, 16.0);
        egui::Window::new("Tools").collapsible(false).resizable(false).default_pos(at).default_width(280.0).show(ctx, |ui| {
            ui.set_width(280.0);
            ui.horizontal_wrapped(|ui| {
                for t in TOOLS.iter() {
                    if ui.selectable_label(self.workshop.tool.name == t.name, t.name).on_hover_text(t.about).clicked() {
                        self.workshop.tool = t;
                        self.workshop.due = true;
                    }
                }
            });
            ui.separator();
            let tool = self.workshop.tool;
            ui.label(RichText::new(tool.about).small().color(theme::MUTED));
            let values = self.workshop.values.entry(tool.name).or_insert_with(|| tool.defaults());
            for p in tool.params.iter() {
                if p.visible(values) && ui.push_id(tool.name, |ui| param_widget(ui, p, values)).inner {
                    self.workshop.due = true;
                }
            }
            ui.add_space(6.0);
            let count = |all: &mut dyn Iterator<Item = &Arc<Vec<Polyline>>>| {
                let (mut n, mut mm) = (0, 0.0);
                for l in all.flat_map(|p| p.iter()) {
                    (n, mm) = (n + 1, mm + tools::length(l));
                }
                format!("{} paths, {}", group(n), metres(mm))
            };
            let busy = self.job.is_some() || self.workshop.due;
            let text = if self.workshop.applied && !busy {
                let now = self.project.layers.iter().filter(|l| before.iter().any(|b| b.0 == l.id)).map(|l| &l.paths);
                format!("Before: {}\nNow: {}", count(&mut before.iter().map(|b| &b.1)), count(&mut now.into_iter()))
            } else {
                "Working...\n".into()
            };
            ui.label(RichText::new(text).small().color(theme::MUTED));
            ui.horizontal(|ui| {
                keep = ui.add_enabled(!busy, egui::Button::new(RichText::new("Keep").color(theme::ON_ACCENT)).fill(theme::ACCENT)).clicked();
                cancel = ui.button("Cancel changes").on_hover_text("Esc").clicked() || ui.input(|i| i.key_pressed(Key::Escape));
            });
        });
        if keep || cancel {
            self.close_workshop(keep);
        }
    }

    /// Split the picture into layers and draw them, or draw only the selected one again.
    fn separate(&mut self, ctx: &egui::Context, only: bool) {
        let Some(s) = &self.source else { return self.error("Load an image first.") };
        let (raw, ready, grey) = (s.raw.clone(), s.colour.clone(), s.ready.clone());
        let new = self.separation.clone();
        let set = self.set(self.selected);
        let before = self.layer().and_then(separate::Settings::of);
        let only = match before {
            _ if !only => None,
            Some(old) if old.same_split(&new) => {
                let at = set.iter().position(|i| *i == self.selected).unwrap_or(0);
                Some((at, set.iter().map(|i| self.project.layers[*i].clone()).collect()))
            }
            Some(_) => return self.error("The colours are split differently now. Draw all the layers again."),
            None => return self.error("Select one of the separated layers first."),
        };
        if set.iter().any(|i| self.project.layers[*i].locked) {
            return self.error("One of these colour layers is locked. Unlock it to draw them again.");
        }
        let canvas = self.project.canvas.clone();
        let values = Values::from_iter([("image_fit_mode".to_string(), self.fit.into())]);
        self.start(ctx, SEPARATE.into(), None, false, move |cancel, progress| {
            let note = Mutex::default();
            let ctx = Ctx { values: &values, canvas: &canvas, image: Some(&grey), colour: Some(&ready), cancel, progress, note: &note };
            separate::layers(&ctx, &raw, &new, only).map(Drawn::Layers)
        });
    }

    fn load_image(&mut self, ctx: &egui::Context, path: &Path) {
        match Colour::load(path) {
            Ok(raw) => {
                let raw = Arc::new(raw);
                let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                self.info(format!("Loaded {name} ({} x {} px)", raw.w, raw.h));
                self.set_source(ctx, name, raw);
                self.live_due = true;
            }
            Err(e) => self.error(format!("Could not load {}: {e}", path.display())),
        }
    }

    fn set_source(&mut self, ctx: &egui::Context, name: String, raw: Arc<Colour>) {
        let colour = if self.auto_contrast { Arc::new(raw.auto_contrast()) } else { raw.clone() };
        let ready = Arc::new(colour.grey());
        // GPUs cap texture size, so preview a reduced copy of large photos.
        let k = raw.w.max(raw.h).div_ceil(1024);
        let (w, h) = ((raw.w / k).max(1), (raw.h / k).max(1));
        let grey: Vec<u8> = (0..w * h).map(|i| ready.at(i % w * k, i / w * k) as u8).collect();
        let texture = ctx.load_texture("source", egui::ColorImage::from_gray([w, h], &grey), Default::default());
        self.source = Some(Source { name, raw, colour, ready, texture });
    }

    /// Collect finished jobs and dialogs.
    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(r) = self.job.as_ref().and_then(|j| j.result.try_recv().ok()) {
            let job = self.job.take().unwrap();
            match r {
                Err(e) => self.error(e),
                Ok(Drawn::Paths(paths)) => self.finish(job, paths),
                Ok(Drawn::Noted(paths, note)) => {
                    self.finish(job, paths);
                    self.error(note);
                }
                Ok(Drawn::Layers(layers)) => self.finish_layers(job, layers),
            }
        }
        if let Some(picked) = self.dialog.as_ref().and_then(|d| d.try_recv().ok()) {
            self.dialog = None;
            match picked {
                Some(Picked::Open(p)) => self.open(&p),
                Some(Picked::Save(p, then)) => {
                    if self.save_to(p) {
                        self.proceed(ctx, then);
                    }
                }
                Some(Picked::Export(p)) => match export::export(&self.project, self.format, &p, &self.export_settings) {
                    Ok(files) if files.len() == 1 => self.info(format!("Exported {}", files[0].display())),
                    Ok(files) => self.info(format!("Exported {} files, one per layer, next to {}", files.len(), p.display())),
                    Err(e) => self.error(format!("Export failed: {e}")),
                },
                Some(Picked::Image(p)) => self.load_image(ctx, &p),
                Some(Picked::Source(g, p)) => self.set_file(g, &p),
                None => {}
            }
        }
        // Let a quick preview finish, or a steady drag would restart it forever and show nothing.
        let nearly = self.job.as_ref().is_some_and(|j| j.live && j.started.elapsed().as_millis() < 300);
        // The preview belongs to the Draw panel.
        self.live_due &= self.mode == Mode::Draw && self.workshop.before.is_none();
        if self.live_due && self.live && !nearly {
            self.live_due = false;
            // Never let a preview overwrite art made some other way; that takes a Generate click.
            let ours = |l: &Layer| {
                let by = settings(l).and_then(|i| i["generator_name"].as_str());
                !l.locked && (l.paths.is_empty() || by == Some(&self.generator.name))
            };
            let g = self.generator;
            let values = &self.values[g.name.as_str()];
            let file = |p: &Param| values.get(&p.name).and_then(Value::as_str).is_some_and(|f| !f.is_empty());
            let ready = (!g.needs_image() || self.source.is_some()) && g.file_param(values).is_none_or(file);
            // Going online is for a click to decide, not for a slider.
            let here = g.name != "Map" || crate::osm::at_hand(&map::request(values)).is_some();
            if !here && !values["location"].as_str().unwrap_or_default().trim().is_empty() {
                self.info("Press Generate to download this map from OpenStreetMap.");
            }
            let ready = ready && here;
            if ready && self.layer().is_some_and(ours) {
                self.generate(ctx, true);
            }
        }
        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    fn finish(&mut self, job: Job, drawn: Vec<(String, Vec<Polyline>)>) {
        let find = |id: &str| self.project.layers.iter().position(|l| l.id == id);
        let drawn: Vec<_> = drawn.into_iter().filter_map(|(id, paths)| Some((find(&id)?, paths))).collect();
        if drawn.is_empty() {
            return;
        }
        let secs = job.started.elapsed().as_secs_f64();
        // Measure all the layers before and after.
        let both = |f: &dyn Fn(&[Polyline]) -> f64| {
            let before = drawn.iter().map(|(i, _)| f(&self.project.layers[*i].paths)).sum::<f64>();
            (before, drawn.iter().map(|(_, paths)| f(paths)).sum::<f64>())
        };
        let count = drawn.iter().map(|(_, paths)| paths.len()).sum::<usize>();
        let text = match job.label.as_str() {
            "Optimize" => {
                let (before, after) = both(&optimize::travel);
                format!("Pen-up travel {before:.0} mm to {after:.0} mm in {secs:.2} s")
            }
            l @ ("Clip" | "Mask") => {
                let (before, after) = both(&|p| p.iter().flat_map(|l| l.windows(2)).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum());
                format!("Cut {:.2} m of line outside the {}", (before - after) / 1000.0, if l == "Clip" { "margins" } else { "mask" })
            }
            "Simplify" => {
                let (before, after) = both(&|p| p.iter().map(Vec::len).sum::<usize>() as f64);
                format!("{} points to {} in {secs:.2} s", group(before as usize), group(after as usize))
            }
            l if tools::find(l).is_some() => {
                let (before, after) = both(&|p| p.len() as f64);
                format!("{l}: {} paths to {}", group(before as usize), group(after as usize))
            }
            l if count == 0 => format!("{l} drew nothing with these settings."),
            l => format!("{l}: {} paths in {secs:.2} s", group(count)),
        };
        if !(job.live && self.live_step.as_ref() == Some(&job.layer)) {
            self.checkpoint();
        }
        self.live_step = job.live.then(|| job.layer.clone());
        self.workshop.applied = self.workshop.before.is_some();
        self.dirty = true;
        self.keep_view(job.view);
        for (i, paths) in drawn {
            let l = &mut self.project.layers[i];
            l.paths = Arc::new(paths);
            // Other 3D layers drawn along with this one keep their own settings.
            if let Some((g, values)) = job.by.as_ref().filter(|_| l.id == job.layer) {
                g.sign(std::slice::from_mut(l), values);
            }
        }
        self.info(text);
    }

    fn keep_view(&mut self, view: Option<(&'static str, Value)>) {
        if let Some((name, view)) = view {
            self.project.metadata.remove(name);
            if !view.is_null() {
                self.project.metadata.insert(name.into(), view);
            }
        }
    }

    /// Put a set of colour layers where the selected layer, or the set it belongs to, was.
    fn finish_layers(&mut self, job: Job, mut layers: Vec<Layer>) {
        let Some(at) = self.project.layers.iter().position(|l| l.id == job.layer) else { return };
        if layers.is_empty() {
            return self.info(format!("{} drew nothing with these settings.", job.label));
        }
        // Colours split from a picture go below a drawing that was made some other way.
        let beside = job.label == SEPARATE && separate::Settings::of(&self.project.layers[at]).is_none() && !self.project.layers[at].paths.is_empty();
        let old = if beside { Vec::new() } else { self.set(at) };
        if !(job.live && self.live_step.as_ref() == Some(&job.layer)) {
            self.checkpoint();
        }
        if job.view.is_some() {
            self.project.metadata.insert("map_attribution".into(), crate::osm::CREDIT.into());
        }
        self.keep_view(job.view);
        let shown = self.layer().filter(|_| !beside).map(|l| l.id.clone());
        // A colour that was there before keeps its identity, and stays hidden if it was.
        for new in &mut layers {
            if let Some(l) = old.iter().map(|i| &self.project.layers[*i]).find(|l| l.name == new.name && l.color == new.color) {
                (new.id, new.visible, new.opacity) = (l.id.clone(), l.visible, l.opacity);
            }
        }
        if let Some((g, values)) = &job.by {
            g.sign(&mut layers, values);
        }
        let (first, count) = (layers[0].id.clone(), layers.len());
        let paths = layers.iter().map(|l| l.paths.len()).sum::<usize>();
        let start = old.first().map_or(at + 1, |i| *i);
        let mut i = 0;
        self.project.layers.retain(|_| {
            i += 1;
            !old.contains(&(i - 1))
        });
        self.project.layers.splice(start..start, layers);
        let find = |id: &str| self.project.layers.iter().position(|l| l.id == id);
        self.selected = shown.and_then(|id| find(&id)).or_else(|| find(&first)).unwrap_or(0);
        self.live_step = self.layer().filter(|_| job.live).map(|l| l.id.clone());
        self.dirty = true;
        let secs = job.started.elapsed().as_secs_f64();
        self.info(format!("{}: {} paths on {count} colour layers in {secs:.2} s", job.label, group(paths)));
    }

    // --- user interface ---------------------------------------------------

    pub fn show(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        self.shortcuts(&ctx);
        if ctx.input(|i| i.viewport().close_requested()) && self.dirty && !self.quitting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.confirm = Some(Pending::Quit);
        }
        let bar = egui::Frame::new().fill(theme::PANEL).inner_margin(8);
        // The layers must stay as they are while a tool shows its work.
        let free = self.workshop.before.is_none();
        let off = move |ui: &mut Ui| if !free { ui.disable() };
        egui::Panel::top("toolbar").frame(bar).show(ui, |ui| {
            off(ui);
            self.toolbar(ui)
        });
        egui::Panel::bottom("status").frame(bar).show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("generate").frame(bar.inner_margin(12)).default_size(320.0).size_range(290.0..=440.0).show(ui, |ui| {
            off(ui);
            self.left_panel(ui)
        });
        egui::Panel::right("layers").frame(bar.inner_margin(12)).default_size(270.0).size_range(250.0..=380.0).show(ui, |ui| {
            off(ui);
            self.layer_panel(ui)
        });
        egui::CentralPanel::default().frame(egui::Frame::new().fill(theme::BG)).show(ui, |ui| self.canvas(ui));
        self.dialogs(&ctx);
        self.workshop_window(&ctx);

        let title = format!("{}{} - Plottter", self.project.name, if self.dirty { " *" } else { "" });
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if self.confirm.is_some() || self.export_open || self.workshop.before.is_some() {
            return;
        }
        let hit = |s: KeyboardShortcut| ctx.input_mut(|i| i.consume_shortcut(&s));
        // While typing, undo belongs to the text field.
        let typing = ctx.egui_wants_keyboard_input();
        if !typing {
            // Redo first: its shortcut contains undo's.
            if hit(REDO) {
                self.step_history(false);
            }
            if hit(UNDO) {
                self.step_history(true);
            }
            if hit(KeyboardShortcut::new(Modifiers::NONE, Key::F)) {
                self.fitted = true;
            }
        }
        if hit(NEW) {
            self.guarded(ctx, Pending::New);
        }
        if hit(OPEN) {
            self.guarded(ctx, Pending::Open);
        }
        if hit(SAVE) {
            self.save(ctx, None);
        }
        if hit(EXPORT) {
            self.export_open = true;
        }
        if hit(GENERATE) {
            match self.mode {
                Mode::Draw => self.generate(ctx, false),
                Mode::Separate => self.separate(ctx, false),
                Mode::Mask => {}
            }
        }
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let tip = |s: KeyboardShortcut| ctx.format_shortcut(&s);
        ui.horizontal(|ui| {
            if ui.button("New").on_hover_text(tip(NEW)).clicked() {
                self.guarded(&ctx, Pending::New);
            }
            if ui.button("Open").on_hover_text(tip(OPEN)).clicked() {
                self.guarded(&ctx, Pending::Open);
            }
            if ui.button("Save").on_hover_text(tip(SAVE)).clicked() {
                self.save(&ctx, None);
            }
            if ui.button("Export").on_hover_text(tip(EXPORT)).clicked() {
                self.export_open = true;
            }
            ui.separator();
            if ui.add_enabled(!self.undo.is_empty(), egui::Button::new("Undo")).on_hover_text(tip(UNDO)).clicked() {
                self.step_history(true);
            }
            if ui.add_enabled(!self.redo.is_empty(), egui::Button::new("Redo")).on_hover_text(tip(REDO)).clicked() {
                self.step_history(false);
            }
            ui.separator();
            let busy = self.job.is_some();
            if ui
                .add_enabled(!busy, egui::Button::new("Clip"))
                .on_hover_text("Cut off everything on this layer that is outside the page margins")
                .clicked()
            {
                let area = self.project.canvas.drawing_area();
                self.process(&ctx, "Clip", move |paths, _, _| optimize::clip(paths, area));
            }
            if ui
                .add_enabled(!busy, egui::Button::new("Optimize"))
                .on_hover_text("Reorder this layer's paths to shorten pen-up travel")
                .clicked()
            {
                self.process(&ctx, "Optimize", |paths, cancel, progress| {
                    optimize::optimize(paths, cancel, |f| progress.store((f * 1000.0) as u32, Relaxed))
                });
            }
            if ui
                .add_enabled(!busy, egui::Button::new("Simplify"))
                .on_hover_text("Remove points that change the line by less than the tolerance")
                .clicked()
            {
                let tolerance = self.simplify_mm;
                self.process(&ctx, "Simplify", move |paths, _, _| optimize::simplify(paths, tolerance));
            }
            ui.add(egui::DragValue::new(&mut self.simplify_mm).range(0.01..=2.0).speed(0.01).suffix(" mm"))
                .on_hover_text("Simplify tolerance");
            if ui.add_enabled(!busy, egui::Button::new("Tools")).on_hover_text("Merge, weld, smooth, offset, taper and brushes").clicked() {
                self.open_workshop();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Fit page").on_hover_text("F, or double-click the canvas").clicked() {
                    self.fitted = true;
                }
                ui.checkbox(&mut self.show_travel, "Pen-up moves");
                if self.source.is_some() {
                    ui.checkbox(&mut self.show_image, "Image");
                }
            });
        });
    }

    fn left_panel(&mut self, ui: &mut Ui) {
        ui.columns(3, |columns| {
            let tabs = [
                (Mode::Draw, "Draw", "Draw a layer with a generator"),
                (Mode::Separate, "Separate", "Split a picture into one layer per pen colour"),
                (Mode::Mask, "Mask", "Paint the area that a layer should keep"),
            ];
            for (ui, (mode, label, tip)) in columns.iter_mut().zip(tabs) {
                let tab = egui::Button::selectable(self.mode == mode, label);
                if ui.add_sized([ui.available_width(), 28.0], tab).on_hover_text(tip).clicked() {
                    self.mode = mode;
                    self.masks.points.clear();
                    self.masks.down = false;
                }
            }
        });
        ui.separator();
        match self.mode {
            Mode::Draw => self.generate_panel(ui),
            Mode::Separate => self.separate_panel(ui),
            Mode::Mask => self.mask_panel(ui),
        }
        // Dropped anywhere in the window.
        if self.mode != Mode::Draw {
            let ctx = ui.ctx().clone();
            if let Some(p) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
                self.load_image(&ctx, &p);
            }
        }
    }

    fn separate_panel(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::bottom("separate_actions")
            .frame(egui::Frame::new().inner_margin(egui::Margin { top: 10, ..Default::default() }))
            .show(ui, |ui| {
                self.job_progress(ui);
                if primary_button(ui, true, "Separate and draw").on_hover_text(ctx.format_shortcut(&GENERATE)).clicked() {
                    self.separate(&ctx, false);
                }
                let ours = self.layer().and_then(separate::Settings::of).is_some();
                let again = ui.add_enabled(ours, egui::Button::new("Redraw selected layer only"));
                if again.on_hover_text("Give one colour a generator or preset of its own").clicked() {
                    self.separate(&ctx, true);
                }
            });
        self.image_section(ui);
        ui.separator();
        let s = &mut self.separation;
        let choose = |ui: &mut Ui, label: &str, shown: &str, choices: &mut dyn Iterator<Item = &str>| {
            let id = ui.label(RichText::new(label).color(theme::MUTED)).id;
            let mut picked = None;
            let width = ui.available_width();
            let combo = egui::ComboBox::from_id_salt(label).width(width).height(480.0).selected_text(shown).show_ui(ui, |ui| {
                for c in choices {
                    if ui.selectable_label(c == shown, c).clicked() {
                        picked = Some(c.to_string());
                    }
                }
            });
            combo.response.labelled_by(id);
            picked
        };
        if let Some(m) = choose(ui, "Split by", &s.method, &mut separate::METHODS.into_iter()) {
            s.method = m;
            s.count = s.count.min(s.most());
            s.channels = [true; 4];
        }
        let help = match s.method.as_str() {
            "K-Means" => "Groups similar colours. Each layer takes the average colour of its group.",
            "Luminance" => "Splits the picture into bands from dark to light.",
            "RGB" => "One layer per channel, drawn where that channel is dark.",
            _ => "One layer per printing ink, drawn where the ink is strong.",
        };
        ui.label(RichText::new(help).small().color(theme::MUTED));
        let channels = separate::channels(&s.method);
        if channels.is_empty() {
            let label = ui.label(if s.method == "Luminance" { "Bands" } else { "Colors" }).id;
            let most = s.most();
            ui.spacing_mut().slider_width = (ui.available_width() - 84.0).max(80.0);
            ui.add(egui::Slider::new(&mut s.count, 2..=most)).labelled_by(label);
        } else {
            ui.horizontal_wrapped(|ui| {
                for (on, name) in s.channels.iter_mut().zip(channels) {
                    ui.checkbox(on, *name);
                }
            });
        }
        ui.separator();
        if let Some(g) = choose(ui, "Draw with", &s.generator, &mut separate::generators().map(|g| g.name.as_str())) {
            s.generator = g;
            s.preset = None;
        }
        let presets = find(&s.generator).map_or(&[][..], |g| &g.presets[..]);
        // "Defaults" stands for no preset, and some generators have a preset called "Default".
        let shown = s.preset.clone().unwrap_or("Defaults".into());
        if let Some(p) = choose(ui, "Preset", &shown, &mut std::iter::once("Defaults").chain(presets.iter().map(|p| p.name.as_str()))) {
            s.preset = Some(p).filter(|p| p != "Defaults");
        }
    }

    /// Change the mask as one undo step.
    fn edit_mask(&mut self, change: impl FnOnce(&mut Mask)) {
        self.checkpoint();
        self.touch_mask(change);
    }

    fn touch_mask(&mut self, change: impl FnOnce(&mut Mask)) {
        let canvas = self.project.canvas.clone();
        let mask = self.project.mask.get_or_insert_with(|| Arc::new(Mask::blank(&canvas)));
        let mask = Arc::make_mut(mask);
        *mask = std::mem::replace(mask, Mask { w: 0, h: 0, data: Vec::new() }).fitted(&canvas);
        change(mask);
        self.masks.stale = true;
    }

    fn mask_panel(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let covered = self.project.mask.as_ref().map_or(0.0, |m| m.coverage());
        let painted = covered > 0.0;
        egui::Panel::bottom("mask_actions")
            .frame(egui::Frame::new().inner_margin(egui::Margin { top: 10, ..Default::default() }))
            .show(ui, |ui| {
                self.job_progress(ui);
                let r = primary_button(ui, painted && self.job.is_none(), "Cut layer to mask");
                if r.on_hover_text("Keep only what lies inside the red area, on the selected layer").clicked() {
                    if let Some(mask) = self.project.mask.clone() {
                        self.process(&ctx, "Mask", move |paths, _, _| mask.cut(paths));
                    }
                }
            });
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let tools = [
                    (Tool::Brush, "Brush", "Drag to paint"),
                    (Tool::Rectangle, "Rectangle", "Drag from corner to corner"),
                    (Tool::Ellipse, "Ellipse", "Drag from corner to corner"),
                    (Tool::Polygon, "Polygon", "Click the corners. Double-click or Enter closes it, Esc cancels."),
                    (Tool::Lasso, "Lasso", "Drag around an area"),
                ];
                for (tool, label, tip) in tools {
                    if ui.selectable_label(self.masks.tool == tool, label).on_hover_text(tip).clicked() {
                        self.masks.tool = tool;
                        self.masks.points.clear();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.masks.brush.erase, false, "Add");
                ui.selectable_value(&mut self.masks.brush.erase, true, "Erase");
            });
            ui.spacing_mut().slider_width = (ui.available_width() - 84.0).max(80.0);
            let m = &mut self.masks;
            if m.tool == Tool::Brush {
                let label = ui.label("Brush size").id;
                ui.add(egui::Slider::new(&mut m.brush.size_mm, 0.5..=50.0).step_by(0.5).suffix(" mm")).labelled_by(label);
            }
            if m.tool == Tool::Polygon {
                ui.label(RichText::new("Double-click or press Enter to close the shape, Esc to cancel.").small().color(theme::MUTED));
            }
            ui.horizontal(|ui| {
                if ui.button("Invert").on_hover_text("Swap inside and outside").clicked() {
                    self.edit_mask(Mask::invert);
                }
                if ui.add_enabled(self.project.mask.is_some(), egui::Button::new("Clear")).clicked() {
                    self.checkpoint();
                    self.project.mask = None;
                    self.masks.stale = true;
                }
            });

            let text = if painted { format!("The red area covers {:.1}% of the page.", covered * 100.0) } else { "Paint on the page to mark what to keep.".into() };
            ui.label(RichText::new(text).small().color(theme::MUTED));

            ui.separator();
            ui.label(RichText::new("Edge").color(theme::MUTED));
            let m = &mut self.masks;
            let label = ui.label("Grow or shrink").id;
            ui.add(egui::Slider::new(&mut m.grow, -5.0..=5.0).step_by(0.1).suffix(" mm")).labelled_by(label);
            let label = ui.label("Feather").on_hover_text("Rounds off corners and small bumps").id;
            ui.add(egui::Slider::new(&mut m.feather, 0.0..=5.0).step_by(0.1).suffix(" mm")).labelled_by(label);
            let (grow, feather) = (m.grow, m.feather);
            if ui.add_enabled(painted && (grow != 0.0 || feather != 0.0), egui::Button::new("Refine edge")).clicked() {
                self.edit_mask(|m| m.refine(grow, feather));
            }

            ui.separator();
            ui.label(RichText::new("Saved in this project").color(theme::MUTED));
            let names = mask::names(&self.project.masks);
            let (mut load, mut delete) = (None, None);
            for name in &names {
                ui.horizontal(|ui| {
                    let b = egui::Button::selectable(self.masks.loaded.as_ref() == Some(name), name).truncate();
                    if ui.add_sized([ui.available_width() - 72.0, 28.0], b).on_hover_text("Load this mask").clicked() {
                        load = Some(name.clone());
                    }
                    let r = ui.button("Delete");
                    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Delete mask {name}")));
                    if r.clicked() {
                        delete = Some(name.clone());
                    }
                });
            }
            ui.add(egui::TextEdit::singleline(&mut self.masks.name).hint_text("Name of the mask").desired_width(f32::INFINITY));
            let name = self.masks.name.trim().to_string();
            ui.horizontal(|ui| {
                let over = names.contains(&name);
                let label = if over { "Replace" } else { "Save mask" };
                if ui.add_enabled(painted && !name.is_empty(), egui::Button::new(label)).clicked() {
                    self.checkpoint();
                    let mask = self.project.mask.clone().expect("painted");
                    match mask::save(&mut self.project.masks, &name, &mask) {
                        Ok(()) => self.info(format!("Saved mask \"{name}\". It is kept when you save the project.")),
                        Err(e) => self.error(format!("Could not save the mask: {e}")),
                    }
                    self.masks.loaded = Some(name.clone());
                }
                let old = self.masks.loaded.clone().filter(|o| names.contains(o) && !over && !name.is_empty());
                if ui.add_enabled(old.is_some(), egui::Button::new("Rename")).on_hover_text("Give the loaded mask this name").clicked() {
                    if let Some(old) = old {
                        self.checkpoint();
                        mask::rename(&mut self.project.masks, &old, &name);
                        self.masks.loaded = Some(name.clone());
                    }
                }
            });
            if let Some(name) = load {
                match mask::load(&self.project.masks, &name) {
                    Ok(new) => {
                        let canvas = self.project.canvas.clone();
                        self.edit_mask(|m| *m = new.fitted(&canvas));
                        (self.masks.loaded, self.masks.name) = (Some(name.clone()), name);
                    }
                    Err(e) => self.error(format!("Could not load the mask: {e}")),
                }
            }
            if let Some(name) = delete {
                self.checkpoint();
                mask::delete(&mut self.project.masks, &name);
                self.info(format!("Deleted mask \"{name}\". Undo brings it back."));
            }
        });
    }

    /// Paint on the mask. Every pointer event counts: a quick stroke can start and end in one frame.
    fn paint_mask(&mut self, ui: &Ui, resp: &egui::Response, to_page: impl Fn(egui::Pos2) -> [f64; 2]) {
        let brush = self.masks.brush;
        let tool = self.masks.tool;
        for e in ui.input(|i| i.events.clone()) {
            match e {
                egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, .. } => {
                    // Not through a dialog or a menu that covers the canvas.
                    if !resp.rect.contains(pos) || ui.ctx().layer_id_at(pos) != Some(ui.layer_id()) {
                        continue;
                    }
                    let at = to_page(pos);
                    self.masks.down = true;
                    match tool {
                        Tool::Brush => {
                            self.edit_mask(|m| m.dab(at, brush));
                            self.masks.points = vec![at];
                        }
                        Tool::Polygon => self.masks.points.push(at),
                        Tool::Rectangle | Tool::Ellipse => self.masks.points = vec![at, at],
                        Tool::Lasso => self.masks.points = vec![at],
                    }
                }
                egui::Event::PointerMoved(pos) if self.masks.down && !self.masks.points.is_empty() => {
                    let at = to_page(pos);
                    match tool {
                        Tool::Brush => {
                            let from = std::mem::replace(&mut self.masks.points[0], at);
                            self.touch_mask(|m| m.drag(from, at, brush));
                        }
                        Tool::Rectangle | Tool::Ellipse => self.masks.points[1] = at,
                        Tool::Lasso => self.masks.points.push(at),
                        Tool::Polygon => {}
                    }
                }
                egui::Event::PointerButton { button: egui::PointerButton::Primary, pressed: false, .. } if self.masks.down => {
                    self.masks.down = false;
                    if tool == Tool::Polygon {
                        continue;
                    }
                    let points = std::mem::take(&mut self.masks.points);
                    match (tool, &points[..]) {
                        (Tool::Rectangle, [a, b]) if a != b => self.edit_mask(|m| m.rectangle(*a, *b, brush.erase)),
                        (Tool::Ellipse, [a, b]) if a != b => self.edit_mask(|m| m.ellipse(*a, *b, brush.erase)),
                        (Tool::Lasso, [_, _, _, ..]) => self.edit_mask(|m| m.polygon(&points, brush.erase)),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        if tool == Tool::Polygon {
            let typing = ui.ctx().egui_wants_keyboard_input();
            let (enter, escape) = ui.input(|i| (i.key_pressed(Key::Enter), i.key_pressed(Key::Escape)));
            if escape || resp.secondary_clicked() {
                self.masks.points.clear();
            } else if resp.double_clicked() || enter && !typing {
                let points = std::mem::take(&mut self.masks.points);
                if points.len() > 2 {
                    self.edit_mask(|m| m.polygon(&points, brush.erase));
                }
            }
        }
    }

    /// The mask over the drawing, and the shape under way.
    fn show_mask(&mut self, p: &egui::Painter, hover: Option<egui::Pos2>, to_screen: impl Fn(f64, f64) -> egui::Pos2) {
        if std::mem::take(&mut self.masks.stale) {
            self.masks.texture = self.project.mask.as_ref().filter(|m| !m.data.is_empty()).map(|m| {
                // Large paper is shown at a lower resolution.
                let k = m.w.max(m.h).div_ceil(2048);
                let (w, h) = (m.w / k, m.h / k);
                let tint: Vec<Color32> = (0..=255u8).map(|v| Color32::from_rgba_unmultiplied(0xDC, 0x26, 0x26, (v as f32 * 0.4) as u8)).collect();
                let pixels = (0..w * h).map(|i| tint[m.data[i / w * k * m.w + i % w * k] as usize]).collect();
                p.ctx().load_texture("mask", egui::ColorImage::new([w, h], pixels), Default::default())
            });
        }
        if let (Some(t), Some(m)) = (&self.masks.texture, &self.project.mask) {
            let [w, h] = m.size_mm();
            let uv = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            p.image(t.id(), egui::Rect::from_min_max(to_screen(0.0, 0.0), to_screen(w, h)), uv, Color32::WHITE);
        }
        let line = Stroke::new(1.5, Color32::from_rgb(0xDC, 0x26, 0x26));
        let mut points: Vec<_> = self.masks.points.iter().map(|q| to_screen(q[0], q[1])).collect();
        match self.masks.tool {
            Tool::Brush => {
                if let Some(at) = hover {
                    let r = (to_screen(self.masks.brush.size_mm / 2.0, 0.0) - to_screen(0.0, 0.0)).x;
                    p.circle_stroke(at, r, Stroke::new(1.5, Color32::from_gray(90)));
                }
            }
            Tool::Rectangle | Tool::Ellipse => {
                if let [a, b] = points[..] {
                    let r = egui::Rect::from_two_pos(a, b);
                    if self.masks.tool == Tool::Rectangle {
                        p.rect_stroke(r, 0.0, line, egui::StrokeKind::Middle);
                    } else {
                        p.add(egui::epaint::EllipseShape::stroke(r.center(), r.size() / 2.0, line));
                    }
                }
            }
            Tool::Polygon | Tool::Lasso => {
                if self.masks.tool == Tool::Polygon {
                    for q in &points {
                        p.circle_filled(*q, 3.0, line.color);
                    }
                }
                if !points.is_empty() {
                    points.extend(hover);
                    p.add(egui::Shape::line(points, line));
                }
            }
        }
    }

    fn generate_panel(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::bottom("generate_actions")
            .frame(egui::Frame::new().inner_margin(egui::Margin { top: 10, ..Default::default() }))
            .show(ui, |ui| self.generate_actions(ui));

        let label = ui.label(RichText::new("Generator").color(theme::MUTED)).id;
        let width = ui.available_width();
        let mut chosen = None;
        let combo = egui::ComboBox::from_id_salt("generator").width(width).height(480.0).selected_text(&self.generator.name).show_ui(ui, |ui| {
            for (category, title) in [("math", "Math art"), ("image", "Image to lines"), ("3d", "3D"), ("map", "Maps")] {
                ui.label(RichText::new(title).small().color(theme::MUTED));
                for g in CATALOGUE.iter().filter(|g| g.run.is_some() && g.category == category) {
                    if ui.selectable_label(self.generator.name == g.name, &g.name).clicked() {
                        chosen = Some(g);
                    }
                }
            }
        });
        combo.response.labelled_by(label);
        if let Some(g) = chosen {
            self.select_generator(g);
            self.live_due = true;
        }

        let g = self.generator;
        let label = ui.label(RichText::new("Preset").color(theme::MUTED)).id;
        let mut picked = None;
        let combo = egui::ComboBox::from_id_salt("preset").width(width).selected_text(self.preset.unwrap_or("Custom")).show_ui(ui, |ui| {
            for p in &g.presets {
                if ui.selectable_label(self.preset == Some(&p.name), &p.name).clicked() {
                    picked = Some(p);
                }
            }
        });
        combo.response.labelled_by(label);
        if let Some(p) = picked {
            self.restart(p.params.clone());
            self.preset = Some(&p.name);
            self.live_due = true;
        }
        if g.takes_image() {
            self.image_section(ui);
        }
        ui.separator();

        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            if scene3d::uses_camera(&g.name, &self.values[g.name.as_str()]) {
                self.camera_section(ui);
            }
            if g.name == "Map" {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.orbit, "Drag to move the map").on_hover_text("Drag the canvas to move the map and scroll to zoom into it. Off: move the page.");
                    if ui.add_enabled(!self.map_view.is_null(), egui::Button::new("Show all")).clicked() {
                        self.map_view = Value::Null;
                        self.live_due = true;
                    }
                });
                ui.separator();
            }
            let values = self.values.get_mut(g.name.as_str()).expect("set when selected");
            let mut changed = false;
            let mut browse = false;
            for p in &g.params {
                if !p.visible(values) || PLACEMENT.contains(&p.name.as_str()) {
                    continue;
                }
                if p.kind == "FileParam" {
                    browse |= file_widget(ui, p, values, g.category == "3d");
                } else if param_widget(ui, p, values) {
                    changed = true;
                    if ["location", "radius_km", "extent_mode", "frame"].contains(&p.name.as_str()) {
                        self.map_view = Value::Null;
                    }
                    // Sizes on the page and in front of the camera have nothing in common.
                    if ["view_mode", "shape_type"].contains(&p.name.as_str()) {
                        scene3d::fit(&g.name, values, &self.project.canvas);
                    }
                }
                if g.name == "TurtleToy" && p.name == "code" {
                    changed |= sketch_variables(ui, values);
                }
            }
            if browse {
                self.pick(&ctx, move || {
                    let d = rfd::FileDialog::new();
                    let d = match g.category.as_str() {
                        "3d" => d.add_filter("3D models", &["stl", "STL", "obj", "OBJ"]),
                        _ => d.add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"]),
                    };
                    d.add_filter("All files", &["*"]).pick_file().map(|p| Picked::Source(g, p))
                });
            }
            if changed {
                self.preset = None;
                self.live_due = true;
            }
        });
        if let Some(p) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
            if g.file_param(&self.values[g.name.as_str()]).is_some() { self.set_file(g, &p) } else { self.load_image(&ctx, &p) }
        }
    }

    fn camera_section(&mut self, ui: &mut Ui) {
        let before = self.camera.clone();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.orbit, "Drag to orbit").on_hover_text("Drag the canvas to turn the camera and scroll to move it closer. Off: move the page.");
            if ui.button("Frame all").on_hover_text("Point the camera at all 3D layers and step back to see them whole").clicked() {
                self.frame_all();
            }
            if ui.button("Reset view").clicked() {
                self.camera = scene3d::default_camera();
            }
        });
        egui::CollapsingHeader::new("Camera, shared by all 3D layers").show(ui, |ui| {
            let flat = self.camera["projection"] == "orthographic";
            for (name, label, _, min, max) in scene3d::VIEW {
                // Neither changes anything without perspective.
                if flat && ["distance", "fov"].contains(&name) {
                    continue;
                }
                let mut x = self.camera[name].as_f64().unwrap_or_default();
                let l = ui.label(label);
                ui.spacing_mut().slider_width = (ui.available_width() - 84.0).max(80.0);
                let slider = egui::Slider::new(&mut x, min..=max).clamping(egui::SliderClamping::Edits).max_decimals(2);
                if ui.add(slider).labelled_by(l.id).changed() {
                    self.camera.insert(name.into(), x.into());
                }
            }
            let mut on = !flat;
            if ui.checkbox(&mut on, "Perspective").on_hover_text("Off: parallel lines stay parallel").changed() {
                self.camera.insert("projection".into(), if on { "perspective" } else { "orthographic" }.into());
            }
        });
        ui.separator();
        self.live_due |= self.camera != before;
    }

    fn frame_all(&mut self) {
        let mut values = self.values[self.generator.name.as_str()].clone();
        let layers = self.project.layers.iter().enumerate().filter(|(i, _)| *i != self.selected).filter_map(|(_, l)| settings(l));
        let others = layers.filter(|i| i["generator_name"] == "3D Scene").map(|i| i["params"].clone());
        values.insert(scene3d::OTHERS.into(), others.collect());
        let ctx = Ctx {
            values: &values,
            canvas: &self.project.canvas,
            image: None,
            colour: None,
            cancel: &AtomicBool::new(false),
            progress: &AtomicU32::new(0),
            note: &Mutex::default(),
        };
        scene3d::frame(&ctx, &mut self.camera);
    }

    fn image_section(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Load image").on_hover_text("PNG, JPEG, WebP or BMP. You can also drop a file here.").clicked() {
                self.pick(&ctx, || {
                    let d = rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"]);
                    d.pick_file().map(Picked::Image)
                });
            }
            let drawn: Vec<_> = self.project.layers.iter().filter(|l| !l.paths.is_empty()).map(|l| (l.name.clone(), l.paths.clone())).collect();
            ui.add_enabled_ui(!drawn.is_empty(), |ui| {
                let menu = ui.menu_button("From layer", |ui| {
                    for (name, paths) in drawn {
                        if ui.button(&name).clicked() {
                            match tools::picture(&paths, &self.project.canvas) {
                                Some(img) => {
                                    self.set_source(&ctx, name, Arc::new(img));
                                    self.live_due = true;
                                }
                                None => self.error("The margins leave no room for a picture."),
                            }
                            ui.close();
                        }
                    }
                });
                menu.response.on_hover_text("Use a drawing as the picture to draw from");
            });
            match &self.source {
                Some(s) => ui.add(egui::Label::new(&s.name).truncate()),
                None => ui.label(RichText::new("No image loaded").color(theme::MUTED)),
            };
        });
        ui.horizontal(|ui| {
            let mut changed = false;
            // The others always stretch the picture over the drawing area.
            if self.generator.needs_image() || self.mode == Mode::Separate {
                for (value, label) in [("fit", "Fit"), ("fill", "Stretch")] {
                    changed |= ui.selectable_value(&mut self.fit, value, label).changed();
                }
            }
            if ui.checkbox(&mut self.auto_contrast, "Auto contrast").changed() {
                if let Some(s) = self.source.take() {
                    self.set_source(&ctx, s.name, s.raw);
                }
                changed = true;
            }
            self.live_due |= changed;
        });
    }

    fn job_progress(&mut self, ui: &mut Ui) {
        if let Some(j) = &self.job {
            let f = j.progress.load(Relaxed) as f32 / 1000.0;
            // Quick runs finish before a progress bar would be readable.
            if j.started.elapsed().as_millis() > 200 {
                let label = format!("{} {:.0}%", j.label, f * 100.0);
                let stop = ui
                    .horizontal(|ui| {
                        let w = ui.available_width() - 80.0;
                        ui.add(egui::ProgressBar::new(f).desired_width(w).text(label).fill(theme::HOVER));
                        ui.button("Cancel").clicked()
                    })
                    .inner;
                if stop {
                    self.cancel_job();
                    self.info("Cancelled.");
                }
            }
        }
    }

    fn generate_actions(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.job_progress(ui);
        if primary_button(ui, true, "Generate").on_hover_text(ctx.format_shortcut(&GENERATE)).clicked() {
            self.generate(&ctx, false);
        }
        ui.horizontal(|ui| {
            if ui.button("Randomize").on_hover_text("Random values for the numeric and choice settings").clicked() {
                self.randomize();
            }
            if ui.button("Reset").on_hover_text("Back to this generator's defaults").clicked() {
                self.restart(Values::new());
                self.preset = None;
                self.live_due = true;
            }
            ui.checkbox(&mut self.live, "Live").on_hover_text("Redraw while you change settings");
        });
    }

    fn randomize(&mut self) {
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let mut rng = crate::rng::Pcg64::new(seed);
        let values = self.values.get_mut(self.generator.name.as_str()).expect("set when selected");
        for p in self.generator.params.iter().filter(|p| p.randomizable && !p.name.ends_with("offset_mm")) {
            if let Some(v) = random_value(p, &mut rng) {
                values.insert(p.name.clone(), v);
            }
        }
        if self.generator.name == "TurtleToy" {
            let variables = turtletoy::variables(values["code"].as_str().unwrap_or_default()).0;
            let new: Values = variables.iter().filter_map(|p| Some((p.name.clone(), random_value(p, &mut rng)?))).collect();
            values.insert(turtletoy::OVERRIDES.into(), new.into());
        }
        self.preset = None;
        self.live_due = true;
    }

    fn layer_panel(&mut self, ui: &mut Ui) {
        let label = ui.heading("Page").id;
        ui.horizontal(|ui| self.page_controls(ui, label));
        if self.project.layers.iter().any(|l| !l.paths.is_empty()) {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Drawings").color(theme::MUTED)).on_hover_text("What happens to them when you change the page");
                for (value, label, tip) in [
                    (Resize::Keep, "Keep size", "They stay where they are"),
                    (Resize::Fit, "Fit", "They grow or shrink with the page"),
                    (Resize::Stretch, "Stretch", "They fill the new page, out of proportion if need be"),
                ] {
                    ui.selectable_value(&mut self.resize, value, label).on_hover_text(tip);
                }
            });
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.heading("Layers");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Add layer").clicked() {
                    self.add_layer();
                }
            });
        });

        let mut select = None;
        let mut recolor = None;
        let mut toggle = None;
        egui::ScrollArea::vertical().max_height((ui.available_height() - 290.0).max(90.0)).auto_shrink([false, true]).show(ui, |ui| {
            for (i, l) in self.project.layers.iter().enumerate() {
                ui.push_id(&l.id, |ui| {
                    ui.horizontal(|ui| {
                        let mut on = l.visible;
                        let label = format!("Show {}", l.name);
                        let r = ui.checkbox(&mut on, "").on_hover_text(if on { "Hide layer" } else { "Show layer" });
                        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, on, &label));
                        if r.changed() {
                            toggle = Some(i);
                        }
                        let mut rgb = parse_color(&l.color).to_array();
                        let mut c = [rgb[0], rgb[1], rgb[2]];
                        if ui.color_edit_button_srgb(&mut c).on_hover_text("Pen colour").changed() {
                            rgb[..3].copy_from_slice(&c);
                            recolor = Some((i, format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])));
                        }
                        let name = format!("{}{}", l.name, if l.locked { "  (locked)" } else { "" });
                        let b = egui::Button::selectable(i == self.selected, name).truncate();
                        if ui.add_sized([ui.available_width(), 28.0], b).clicked() {
                            select = Some(i);
                        }
                    });
                });
            }
        });
        if let Some(i) = select {
            self.select_layer(i);
            // Show the panel that made this layer.
            let l = &self.project.layers[self.selected];
            if self.mode != Mode::Mask && l.generator_info.is_some() {
                self.mode = if separate::Settings::of(l).is_some() { Mode::Separate } else { Mode::Draw };
            }
        }
        if let Some(i) = toggle {
            self.checkpoint();
            self.project.layers[i].visible ^= true;
        }
        if let Some((i, c)) = recolor {
            // A drag in the colour picker should be one undo step, not hundreds.
            if self.live_step.as_deref() != Some("color") {
                self.checkpoint();
                self.live_step = Some("color".into());
            }
            self.project.layers[i].color = c;
            self.dirty = true;
        }
        ui.separator();
        self.selected_layer(ui);
    }

    fn page_controls(&mut self, ui: &mut Ui, label: egui::Id) {
        let c = &self.project.canvas;
        let mut new: Option<Canvas> = None;
        let landscape = c.width_mm > c.height_mm;
        let combo = egui::ComboBox::from_id_salt("paper").width(80.0).selected_text(&c.paper_preset).show_ui(ui, |ui| {
            for (name, w, h) in PAPER_PRESETS {
                if ui.selectable_label(c.paper_preset == name, format!("{name}  ({w} x {h} mm)")).clicked() {
                    let mut p = Canvas::from_preset(name, c.margin_mm).expect("listed preset");
                    if landscape {
                        std::mem::swap(&mut p.width_mm, &mut p.height_mm);
                    }
                    new = Some(p);
                }
            }
        });
        combo.response.labelled_by(label);
        if ui.button(if landscape { "Landscape" } else { "Portrait" }).on_hover_text("Rotate the page").clicked() {
            new = Some(Canvas { width_mm: c.height_mm, height_mm: c.width_mm, ..c.clone() });
        }
        let mut margin = c.margin_mm;
        let max = c.width_mm.min(c.height_mm) * 0.4;
        let r = ui.add(egui::DragValue::new(&mut margin).range(0.0..=max).speed(0.5).suffix(" mm")).on_hover_text("Page margin");
        if r.changed() {
            new = Some(Canvas { margin_mm: margin, ..c.clone() });
        }
        if let Some(n) = new.filter(|n| n != c) {
            let resized = n.width_mm != c.width_mm;
            let change = (self.resize != Resize::Keep).then(|| tools::page_change(c, &n, self.resize == Resize::Stretch)).flatten();
            if self.live_step.as_deref() != Some("page") {
                self.checkpoint();
                self.live_step = Some("page".into());
            }
            self.project.canvas = n;
            for l in self.project.layers.iter_mut().filter(|_| change.is_some()) {
                let to = change.expect("just checked");
                l.paths = Arc::new(tools::moved(&l.paths, to));
                // So that drawing it again puts it in the same place.
                let params = l.generator_info.as_mut().and_then(|i| i.get_mut("params")).and_then(Value::as_object_mut);
                if let Some(params) = params {
                    for (k, by) in [("x_offset_mm", to[0]), ("y_offset_mm", to[1])] {
                        if let Some(v) = params.get(k).and_then(Value::as_f64).filter(|v| *v != 0.0) {
                            params.insert(k.into(), (v * by).into());
                        }
                    }
                }
            }
            self.dirty = true;
            self.fitted |= resized;
        }
    }

    fn selected_layer(&mut self, ui: &mut Ui) {
        let i = self.selected;
        let Some(l) = self.project.layers.get(i) else {
            ui.label(RichText::new("No layers. Add one to start drawing.").color(theme::MUTED));
            return;
        };
        let (mut name, mut opacity, mut locked) = (l.name.clone(), l.opacity, l.locked);
        let old = l.clone();
        let count = self.project.layers.len();
        ui.horizontal(|ui| {
            let label = ui.label("Name").id;
            ui.add(egui::TextEdit::singleline(&mut name).desired_width(f32::INFINITY)).labelled_by(label);
        });
        ui.horizontal(|ui| {
            let label = ui.label("Opacity").id;
            ui.add(egui::Slider::new(&mut opacity, 0.05..=1.0).show_value(false)).labelled_by(label);
        });
        ui.checkbox(&mut locked, "Locked").on_hover_text("Protect this layer from being redrawn");
        let mut action = "";
        ui.horizontal_wrapped(|ui| {
            for (label, enabled) in [("Up", i > 0), ("Down", i + 1 < count), ("Duplicate", true), ("Delete", !old.locked)] {
                if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                    action = label;
                }
            }
        });
        if name != old.name || opacity != old.opacity || locked != old.locked {
            if self.live_step.as_deref() != Some("edit") {
                self.checkpoint();
                self.live_step = Some("edit".into());
            }
            let l = &mut self.project.layers[i];
            (l.name, l.opacity, l.locked) = (name, opacity, locked);
            self.dirty = true;
        }
        if !action.is_empty() {
            self.checkpoint();
            let layers = &mut self.project.layers;
            match action {
                "Up" => {
                    layers.swap(i, i - 1);
                    self.selected = i - 1;
                }
                "Down" => {
                    layers.swap(i, i + 1);
                    self.selected = i + 1;
                }
                "Duplicate" => {
                    let copy = layers[i].duplicate();
                    layers.insert(i + 1, copy);
                    self.selected = i + 1;
                }
                _ => {
                    layers.remove(i);
                    self.select_layer(i);
                }
            }
        }
        ui.add_space(4.0);
        let s = self.layer_stats(self.selected);
        egui::Grid::new("stats").num_columns(2).spacing([16.0, 2.0]).show(ui, |ui| {
            for (k, v) in [
                ("Paths", group(s.paths)),
                ("Points", group(s.points)),
                ("Drawn length", metres(s.draw_mm)),
                ("Pen-up travel", metres(s.travel_mm)),
            ] {
                ui.label(RichText::new(k).color(theme::MUTED));
                ui.monospace(v);
                ui.end_row();
            }
        });
    }

    fn layer_stats(&mut self, i: usize) -> Stats {
        let Some(l) = self.project.layers.get(i) else { return Stats::default() };
        if let Some((p, s)) = self.stats.get(&l.id) {
            if Arc::ptr_eq(p, &l.paths) {
                return *s;
            }
        }
        let p = &l.paths;
        let s = Stats {
            paths: p.len(),
            points: p.iter().map(Vec::len).sum(),
            segments: p.iter().map(|q| q.len().saturating_sub(1)).sum(),
            draw_mm: p.iter().flat_map(|q| q.windows(2)).map(|w| (w[0][0] - w[1][0]).hypot(w[0][1] - w[1][1])).sum(),
            travel_mm: optimize::travel(p),
        };
        self.stats.insert(l.id.clone(), (p.clone(), s));
        s
    }

    fn status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if ui.button(if self.playing { "Pause" } else { "Play" }).on_hover_text("Watch the drawing order").clicked() {
                self.playing ^= true;
                if self.playing && self.reveal >= 1.0 {
                    self.reveal = 0.0;
                }
            }
            let r = ui.add(egui::Slider::new(&mut self.reveal, 0.0..=1.0).show_value(false)).on_hover_text("Drawing progress");
            if r.dragged() {
                self.playing = false;
            }
            ui.monospace(format!("{:3.0}%", self.reveal * 100.0));
            ui.separator();
            let color = if self.status.error { theme::DANGER } else { theme::MUTED };
            let text = if self.status.error { format!("Error: {}", self.status.text) } else { self.status.text.clone() };
            ui.add(egui::Label::new(RichText::new(text).color(color)).truncate());
        });
        if self.playing {
            // The whole drawing plays in about 12 seconds.
            self.reveal = (self.reveal + ui.input(|i| i.stable_dt).min(0.1) / 12.0).min(1.0);
            self.playing = self.reveal < 1.0;
            ui.ctx().request_repaint();
        }
    }

    fn canvas(&mut self, ui: &mut Ui) {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let (w, h) = (self.project.canvas.width_mm as f32, self.project.canvas.height_mm as f32);
        self.canvas_at = rect.min;
        let masking = self.mode == Mode::Mask;
        let orbit = self.mode == Mode::Draw && self.orbit && scene3d::uses_camera(&self.generator.name, &self.values[self.generator.name.as_str()]);
        let moving = self.mode == Mode::Draw && self.orbit && self.generator.name == "Map";
        let turning = orbit && resp.dragged_by(egui::PointerButton::Primary);
        if turning {
            let get = |k: &str| self.camera[k].as_f64().unwrap_or_default();
            let d = resp.drag_delta() * 0.4;
            let azimuth = (get("azimuth") - d.x as f64).rem_euclid(360.0);
            let elevation = (get("elevation") + d.y as f64).clamp(-89.0, 89.0);
            self.camera.insert("azimuth".into(), azimuth.into());
            self.camera.insert("elevation".into(), elevation.into());
            self.live_due |= d != egui::Vec2::ZERO;
        } else if moving && resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta() / self.zoom;
            self.move_map([d.x as f64, d.y as f64], 1.0, [0.0; 2]);
        } else if resp.dragged() && !(masking && resp.dragged_by(egui::PointerButton::Primary)) {
            self.pan += resp.drag_delta();
            self.fitted = false;
        }
        if let Some(at) = resp.hover_pos() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
            let k = (scroll * 0.004).exp() * pinch;
            if k != 1.0 && orbit && self.camera["projection"] != "orthographic" {
                let distance = self.camera["distance"].as_f64().unwrap_or(8.0) / k as f64;
                self.camera.insert("distance".into(), distance.clamp(0.1, 50.0).into());
                self.live_due = true;
            } else if k != 1.0 && moving {
                let p = (at - rect.min - self.pan) / self.zoom;
                self.move_map([0.0; 2], k as f64, [p.x as f64, p.y as f64]);
            } else if k != 1.0 {
                let zoom = (self.zoom * k).clamp(0.05, 200.0);
                let rel = at - rect.min - self.pan;
                self.pan += rel * (1.0 - zoom / self.zoom);
                self.zoom = zoom;
                self.fitted = false;
            }
        }
        if resp.double_clicked() && !masking {
            self.fitted = true;
        }
        if self.fitted {
            self.zoom = ((rect.width() - 48.0) / w).min((rect.height() - 48.0) / h).max(0.05);
            self.pan = (rect.size() - vec2(w, h) * self.zoom) / 2.0;
        }
        let (zoom, origin) = (self.zoom, rect.min + self.pan);
        let to_screen = |x: f64, y: f64| pos2(origin.x + x as f32 * zoom, origin.y + y as f32 * zoom);

        let p = ui.painter_at(rect);
        let paper = egui::Rect::from_min_size(origin, vec2(w, h) * zoom);
        p.rect_filled(paper.translate(vec2(0.0, 3.0)).expand(1.0), 2.0, Color32::from_black_alpha(110));
        p.rect_filled(paper, 0.0, Color32::WHITE);
        let area = self.project.canvas.drawing_area();
        if let Some(s) = self.source.as_ref().filter(|_| self.show_image && (self.mode != Mode::Draw || self.generator.takes_image())) {
            let r = image_rect(if self.mode != Mode::Draw || self.generator.needs_image() { self.fit } else { "fill" }, &s.ready, area);
            let r = egui::Rect::from_min_max(to_screen(r[0], r[1]), to_screen(r[2], r[3]));
            let uv = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            p.image(s.texture.id(), r, uv, Color32::from_white_alpha(56));
        }
        let margin = egui::Rect::from_min_max(to_screen(area[0], area[1]), to_screen(area[2], area[3]));
        p.rect_stroke(margin, 0.0, Stroke::new(1.0, Color32::from_rgb(0xCB, 0xD5, 0xE1)), egui::StrokeKind::Middle);

        let shown: Vec<usize> = (0..self.project.layers.len()).filter(|i| self.project.layers[*i].visible).collect();
        let segments: Vec<usize> = shown.iter().map(|i| self.layer_stats(*i).segments).collect();
        let mut left = if self.reveal >= 1.0 {
            usize::MAX
        } else {
            (segments.iter().sum::<usize>() as f64 * self.reveal as f64) as usize
        };
        let ppp = ui.ctx().pixels_per_point();
        let mut draws = Vec::new();
        for (i, n) in shown.iter().zip(&segments) {
            let l = &self.project.layers[*i];
            draws.push(Draw {
                key: l.id.clone(),
                paths: l.paths.clone(),
                color: parse_color(&l.color),
                opacity: l.opacity as f32,
                width_px: PEN_MM * zoom * ppp,
                limit: left,
            });
            left = left.saturating_sub(*n);
        }
        if self.show_travel {
            let paths = self.travel_lines(&shown);
            draws.push(Draw { key: "travel".into(), paths, color: Color32::from_rgb(0xDC, 0x26, 0x26), opacity: 0.45, width_px: 1.0, limit: usize::MAX });
        }
        let view = View { scale: zoom * ppp, offset: [self.pan.x * ppp, self.pan.y * ppp] };
        let gl = self.gl.clone();
        let callback = eframe::egui_glow::CallbackFn::new(move |info, painter| {
            let v = info.viewport_in_pixels();
            gl.lock().unwrap().paint(painter, [v.width_px as f32, v.height_px as f32], view, &draws);
        });
        p.add(egui::PaintCallback { rect, callback: Arc::new(callback) });
        if masking {
            self.paint_mask(ui, &resp, |q| [((q.x - origin.x) / zoom) as f64, ((q.y - origin.y) / zoom) as f64]);
            self.show_mask(&p, resp.hover_pos(), to_screen);
        }
    }

    fn move_map(&mut self, by: [f64; 2], zoom: f64, at: [f64; 2]) {
        let mut values = self.values["Map"].clone();
        values.insert(map::VIEW.into(), self.map_view.clone());
        if by == [0.0; 2] && zoom == 1.0 {
            return;
        }
        if let Some(view) = map::moved(&values, &self.project.canvas, by, zoom, at) {
            self.map_view = view;
            self.live_due = true;
        }
    }

    /// Pen-up moves between consecutive paths, rebuilt only when a visible layer changes.
    fn travel_lines(&mut self, shown: &[usize]) -> Arc<Vec<Polyline>> {
        let key: Vec<_> = shown.iter().map(|i| self.project.layers[*i].paths.clone()).collect();
        if let Some((k, lines)) = &self.travel {
            if k.len() == key.len() && k.iter().zip(&key).all(|(a, b)| Arc::ptr_eq(a, b)) {
                return lines.clone();
            }
        }
        let mut lines = Vec::new();
        for paths in &key {
            let mut at = [0.0, 0.0];
            for p in paths.iter().filter(|p| !p.is_empty()) {
                lines.push(vec![at, p[0]]);
                at = p[p.len() - 1];
            }
        }
        let lines = Arc::new(lines);
        self.travel = Some((key, lines.clone()));
        lines
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some(what) = self.confirm {
            let mut choice = 0;
            let r = egui::Modal::new(egui::Id::unique("unsaved")).show(ctx, |ui| {
                ui.set_width(360.0);
                ui.heading("Save changes first?");
                ui.label(format!("\"{}\" has changes that are not saved.", self.project.name));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    for (i, label) in ["Save", "Don't save", "Cancel"].into_iter().enumerate() {
                        if ui.button(label).clicked() {
                            choice = i + 1;
                        }
                    }
                });
            });
            if r.should_close() {
                choice = 3;
            }
            if choice > 0 {
                self.confirm = None;
            }
            match choice {
                1 => self.save(ctx, Some(what)),
                2 => self.proceed(ctx, Some(what)),
                _ => {}
            }
        }
        if self.export_open {
            let mut go = false;
            let mut close = false;
            let r = egui::Modal::new(egui::Id::unique("export")).show(ctx, |ui| {
                ui.set_width(360.0);
                ui.heading("Export visible layers");
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    for f in Format::ALL {
                        ui.selectable_value(&mut self.format, f, f.label());
                    }
                });
                let s = &mut self.export_settings;
                egui::Grid::new("export_grid").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| match self.format {
                    Format::Svg => {
                        ui.label("Stroke width");
                        ui.add(egui::DragValue::new(&mut s.stroke_width).range(0.05..=5.0).speed(0.01).suffix(" mm"));
                        ui.end_row();
                        ui.label("Registration marks");
                        ui.checkbox(&mut self.project.registration_marks, "Include");
                        ui.end_row();
                    }
                    Format::Hpgl => {
                        ui.label("Pens");
                        ui.label("One file and pen number per layer");
                        ui.end_row();
                    }
                    Format::Mural => {
                        ui.label("Between the pins");
                        ui.add(egui::DragValue::new(&mut s.pin_distance).range(100.0..=5000.0).speed(5.0).suffix(" mm"));
                        ui.end_row();
                        ui.label("Drawing width");
                        ui.label(format!("{:.0} mm", export::mural_width(s)));
                        ui.end_row();
                        ui.label("Layers");
                        ui.label("One file per layer");
                        ui.end_row();
                    }
                    Format::Gcode => {
                        for (label, v, max, unit) in [
                            ("Travel speed", &mut s.travel_speed, 30000, " mm/min"),
                            ("Draw speed", &mut s.draw_speed, 30000, " mm/min"),
                            ("Pen-up angle", &mut s.pen_up_angle, 180, " deg"),
                            ("Pen-down angle", &mut s.pen_down_angle, 180, " deg"),
                        ] {
                            ui.label(label);
                            ui.add(egui::DragValue::new(v).range(0..=max).suffix(unit));
                            ui.end_row();
                        }
                    }
                });
                if let Some(trouble) = export::mural_trouble(&self.project, &self.export_settings).filter(|_| self.format == Format::Mural) {
                    ui.label(RichText::new(trouble).color(theme::DANGER));
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    go = ui.add(egui::Button::new(RichText::new("Choose file").color(theme::ON_ACCENT)).fill(theme::ACCENT)).clicked();
                    close = ui.button("Cancel").clicked();
                });
            });
            if go {
                let (f, name) = (self.format, format!("{}.{}", export::file_stem(&self.project.name), self.format.ext()));
                self.pick(ctx, move || {
                    let d = rfd::FileDialog::new().add_filter(f.label(), &[f.ext()]).set_file_name(name);
                    d.save_file().map(Picked::Export)
                });
            }
            if go || close || r.should_close() {
                self.export_open = false;
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.show(ui);
    }
}

/// Button and name of the file a generator draws from. True when another file is wanted.
fn file_widget(ui: &mut Ui, p: &Param, values: &Values, model: bool) -> bool {
    let (button, tip, none) = if model {
        ("Load model", "STL or OBJ. You can also drop a file here. It is scaled to fit.", "No model loaded")
    } else {
        ("Load audio", "WAV, MP3, FLAC, OGG or M4A. You can also drop a file here.", "No audio loaded")
    };
    let file = Path::new(values.get(&p.name).and_then(Value::as_str).unwrap_or_default());
    let row = ui.horizontal(|ui| {
        let clicked = ui.button(button).on_hover_text(tip).clicked();
        match file.file_name() {
            Some(name) => ui.add(egui::Label::new(name.to_string_lossy()).truncate()),
            None => ui.label(RichText::new(none).color(theme::MUTED)),
        };
        clicked
    });
    row.inner
}

/// Family and style of an installed font.
fn font_widget(ui: &mut Ui, p: &Param, values: &mut Values) -> bool {
    let text = |k: &str| values.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    let (mut family, mut style) = (text("font_family"), text("font_style"));
    let file = text(&p.name);
    // Projects may hold just the file.
    if let Some(f) = INSTALLED.iter().find(|f| family.is_empty() && f.path == Path::new(&file)) {
        (family, style) = (f.family.clone(), f.style.clone());
    }
    let current = font::find_face(&family, &style);
    let mut chosen: Option<&Face> = None;
    let width = ui.available_width();
    let l = ui.label(&p.label).on_hover_text("Fonts installed on this computer");
    let shown = if family.is_empty() { "Choose a font" } else { &family };
    let r = egui::ComboBox::from_id_salt(&p.name)
        .width(width)
        .selected_text(shown)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show_ui(ui, |ui| {
            let id = ui.scope_id().with("search");
            let mut search: String = ui.data_mut(|d| d.get_temp(id).unwrap_or_default());
            if ui.add(egui::TextEdit::singleline(&mut search).hint_text("Search").desired_width(f32::INFINITY)).changed() {
                ui.data_mut(|d| d.insert_temp(id, search.clone()));
            }
            let search = search.to_lowercase();
            let mut last = "";
            for f in INSTALLED.iter().filter(|f| f.family.to_lowercase().contains(&search)) {
                if f.family != last && ui.selectable_label(f.family == family, &f.family).clicked() {
                    chosen = font::find_face(&f.family, "Regular");
                    ui.close();
                }
                last = &f.family;
            }
        });
    r.response.labelled_by(l.id);
    let Some(current) = chosen.or(current) else {
        if !family.is_empty() {
            ui.label(RichText::new("Not installed. Choose another font.").color(theme::MUTED));
        }
        return false;
    };
    let l = ui.label("Style");
    let r = egui::ComboBox::from_id_salt("font_style").width(width).selected_text(&current.style).show_ui(ui, |ui| {
        for f in INSTALLED.iter().filter(|f| f.family == current.family) {
            if ui.selectable_label(f.style == current.style, &f.style).clicked() {
                chosen = Some(f);
            }
        }
    });
    r.response.labelled_by(l.id);
    let Some(f) = chosen else { return false };
    values.insert("font_family".into(), f.family.clone().into());
    values.insert("font_style".into(), f.style.clone().into());
    values.insert(p.name.clone(), f.path.to_string_lossy().into());
    true
}

fn primary_button(ui: &mut Ui, enabled: bool, text: &str) -> egui::Response {
    let button = egui::Button::new(RichText::new(text).color(theme::ON_ACCENT).strong().size(15.0)).fill(theme::ACCENT);
    ui.add_enabled_ui(enabled, |ui| ui.add_sized([ui.available_width(), 36.0], button)).inner
}

fn random_value(p: &Param, rng: &mut crate::rng::Pcg64) -> Option<Value> {
    Some(match p.kind.as_str() {
        "FloatParam" => {
            let step = if p.step > 0.0 { p.step } else { 0.01 };
            ((rng.uniform(p.min, p.max) / step).round() * step).clamp(p.min, p.max).into()
        }
        "IntParam" => (rng.uniform(p.min, p.max + 1.0).floor().min(p.max) as i64).into(),
        "BoolParam" => (rng.random() < 0.5).into(),
        "ChoiceParam" => p.choices[(rng.random() * p.choices.len() as f64) as usize].clone().into(),
        _ => return None,
    })
}

/// The controls that a TurtleToy sketch asks for in its comments.
fn sketch_variables(ui: &mut Ui, values: &mut Values) -> bool {
    let (params, bad) = turtletoy::variables(values.get("code").and_then(Value::as_str).unwrap_or_default());
    if params.is_empty() && bad.is_empty() {
        return false;
    }
    ui.separator();
    ui.label(RichText::new("From the code").color(theme::MUTED));
    if !bad.is_empty() {
        let lines: Vec<_> = bad.iter().map(usize::to_string).collect();
        ui.label(RichText::new(format!("Cannot read the variable on line {}", lines.join(", "))).color(theme::DANGER));
    }
    let mut changed = false;
    for p in &params {
        let overrides = values.get(turtletoy::OVERRIDES).and_then(Value::as_object);
        let mut shown = Values::from_iter([(p.name.clone(), turtletoy::value(p, overrides))]);
        if ui.push_id("sketch", |ui| param_widget(ui, p, &mut shown)).inner {
            let all = values.entry(turtletoy::OVERRIDES).or_insert_with(|| Values::new().into());
            if let Some(all) = all.as_object_mut() {
                all.extend(shown);
            }
            changed = true;
        }
    }
    ui.separator();
    changed
}

fn param_widget(ui: &mut Ui, p: &Param, values: &mut Values) -> bool {
    if p.kind == "FontParam" {
        return font_widget(ui, p, values);
    }
    let v = values.entry(p.name.clone()).or_insert_with(|| p.default.clone());
    let label = |ui: &mut Ui| ui.label(&p.label).on_hover_text(&p.description);
    let mut changed = false;
    match p.kind.as_str() {
        "BoolParam" => {
            let mut b = v.as_bool().unwrap_or_default();
            if ui.checkbox(&mut b, &p.label).on_hover_text(&p.description).changed() {
                *v = b.into();
                changed = true;
            }
        }
        "ChoiceParam" => {
            let l = label(ui);
            let current = v.as_str().unwrap_or_default().to_string();
            let width = ui.available_width();
            let r = egui::ComboBox::from_id_salt(&p.name).width(width).selected_text(&current).show_ui(ui, |ui| {
                for c in &p.choices {
                    if ui.selectable_label(*c == current, c).clicked() && *c != current {
                        *v = c.clone().into();
                        changed = true;
                    }
                }
            });
            r.response.labelled_by(l.id);
        }
        "FloatParam" | "IntParam" => {
            let l = label(ui);
            let int = p.kind == "IntParam";
            let mut x = v.as_f64().unwrap_or(p.min);
            // Only edits may change a value: no step or clamp applied just by drawing it.
            let mut s = egui::Slider::new(&mut x, p.min..=p.max).clamping(egui::SliderClamping::Edits);
            s = if int { s.integer() } else { s.max_decimals(4) };
            // Wide positive ranges are unusable on a linear track.
            if p.min > 0.0 && p.max / p.min >= 500.0 {
                s = s.logarithmic(true);
            }
            ui.spacing_mut().slider_width = (ui.available_width() - 84.0).max(80.0);
            let r = ui.add(s).labelled_by(l.id);
            if r.changed() {
                if r.dragged() && p.step > 0.0 && !int {
                    x = ((x / p.step).round() * p.step).clamp(p.min, p.max);
                }
                *v = if int { (x as i64).into() } else { x.into() };
                changed = true;
            }
        }
        _ => {
            let l = label(ui);
            let mut s = v.as_str().unwrap_or_default().to_string();
            let edit = if p.multiline { egui::TextEdit::multiline(&mut s).desired_rows(3) } else { egui::TextEdit::singleline(&mut s) };
            let edit = edit.font(egui::TextStyle::Monospace).desired_width(f32::INFINITY);
            let edited = if p.name == "code" {
                // Sketches are long, and the settings below them should stay within reach.
                let area = egui::ScrollArea::vertical().id_salt(&p.name).max_height(280.0);
                area.show(ui, |ui| ui.add(edit.desired_rows(16).lock_focus(true)).labelled_by(l.id)).inner
            } else {
                ui.add(edit).labelled_by(l.id)
            };
            if edited.changed() {
                *v = s.into();
                changed = true;
            }
        }
    }
    changed
}

fn parse_color(hex: &str) -> Color32 {
    Color32::from_hex(hex).unwrap_or(Color32::BLACK)
}

/// 1234567 -> "1,234,567"
fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn metres(mm: f64) -> String {
    if mm >= 1000.0 { format!("{:.2} m", mm / 1000.0) } else { format!("{mm:.0} mm") }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use egui_kittest::{Harness, kittest::Queryable as _};

    fn harness() -> Harness<'static, App> {
        let ctx = egui::Context::default();
        let app = App::new(&ctx, None);
        let mut h = Harness::builder().with_size(vec2(1360.0, 860.0)).build_ui_state(|ui, app: &mut App| app.show(ui), app);
        theme::apply(&h.ctx);
        h.step();
        h
    }

    /// Open a project and look at every layer and mask.
    pub fn look_at(p: Project, file: &Path) {
        let mut h = harness();
        h.state_mut().live = false;
        h.state_mut().replace_project(p, Some(file.into()));
        for i in 0..h.state().project.layers.len().min(5) {
            h.state_mut().select_layer(i);
            h.step();
        }
        h.state_mut().mode = Mode::Mask;
        h.step();
        for name in mask::names(&h.state().project.masks) {
            if let Ok(m) = mask::load(&h.state().project.masks, &name) {
                let canvas = h.state().project.canvas.clone();
                h.state_mut().edit_mask(|to| *to = m.fitted(&canvas));
            }
        }
        h.step();
    }

    fn settle(h: &mut Harness<'static, App>) {
        for _ in 0..400 {
            h.step();
            if h.state().job.is_none() && !h.state().live_due {
                h.step();
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("job never finished");
    }

    fn click(h: &mut Harness<'static, App>, label: &str) {
        h.get_by_label(label).click();
        // Press and release land on separate frames.
        h.run_steps(3);
    }

    #[test]
    fn generate_undo_redo() {
        let mut h = harness();
        click(&mut h, "Generate");
        settle(&mut h);
        assert_eq!(h.state().project.layers[0].paths.len(), 1);
        assert_eq!(h.state().project.layers[0].generator_info.as_ref().unwrap()["generator_name"], "Parametric Curves");
        click(&mut h, "Undo");
        assert!(h.state().project.layers[0].paths.is_empty());
        click(&mut h, "Redo");
        assert_eq!(h.state().project.layers[0].paths.len(), 1);
    }

    #[test]
    fn sound_waits_for_a_file_and_fonts_keep_their_name() {
        let mut h = harness();
        let app = h.state_mut();
        app.select_generator(find("Audio Waveform").unwrap());
        app.live_due = true;
        settle(&mut h);
        assert!(h.state().project.layers[0].paths.is_empty());
        assert!(h.query_by_label("No audio loaded").is_some());

        let app = h.state_mut();
        let params = serde_json::json!({"font_type": "System Font", "font_family": "No Such Font", "font_style": "regular"});
        app.project.layers[0].generator_info = Some(serde_json::json!({"generator_name": "Text", "params": params}));
        app.select_layer(0);
        assert_eq!(app.values["Text"]["font_family"], "No Such Font");
        h.run_steps(2);
        assert!(h.query_by_label("Not installed. Choose another font.").is_some());
    }

    #[test]
    fn solids_share_a_camera_and_hide_each_other() {
        let mut h = harness();
        let app = h.state_mut();
        app.select_generator(find("3D Scene").unwrap());
        click(&mut h, "Generate");
        settle(&mut h);
        let alone = h.state().project.layers[0].paths.clone();
        // A cube around the sphere hides it and leaves its settings alone.
        click(&mut h, "Add layer");
        let app = h.state_mut();
        let values = app.values.get_mut("3D Scene").unwrap();
        values.insert("shape_type".into(), "Cube".into());
        values.insert("cube_size".into(), 3.0.into());
        app.camera.insert("azimuth".into(), 60.0.into());
        click(&mut h, "Generate");
        settle(&mut h);
        let p = &h.state().project;
        assert!(!alone.is_empty() && p.layers[0].paths.is_empty() && !p.layers[1].paths.is_empty());
        assert_eq!(settings(&p.layers[0]).unwrap()["params"]["shape_type"], "Sphere");
        assert_eq!(p.metadata["scene3d_camera"]["azimuth"], 60.0);
        click(&mut h, "Undo");
        assert_eq!(h.state().project.layers[0].paths, alone);
        assert_eq!(h.state().camera["azimuth"], 30.0);

        // A preset keeps the model, sized for the way it is shown.
        let file = std::env::temp_dir().join(format!("plottter-app-{}.obj", std::process::id()));
        std::fs::write(&file, crate::mesh::tests::BOX).unwrap();
        let app = h.state_mut();
        let g = find("Mesh Slicer").unwrap();
        app.select_generator(g);
        app.set_file(g, &file);
        let on_page = app.values["Mesh Slicer"]["scale"].as_f64().unwrap();
        app.restart(g.presets.iter().find(|p| p.name == "Camera View").unwrap().params.clone());
        let v = &app.values["Mesh Slicer"];
        assert_eq!(v["mesh_file"], file.to_string_lossy().as_ref());
        assert!(v["scale"].as_f64().unwrap() < on_page / 10.0);
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn dragging_the_canvas_turns_the_camera() {
        let mut h = harness();
        h.state_mut().select_generator(find("3D Scene").unwrap());
        click(&mut h, "Generate");
        settle(&mut h);
        let (before, pan) = (h.state().project.layers[0].paths.clone(), h.state().pan);
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
        let at = pos2(700.0, 400.0);
        h.event(egui::Event::PointerMoved(at));
        h.event(button(at, true));
        h.step();
        for i in 1..=10 {
            h.event(egui::Event::PointerMoved(at + vec2(10.0, 5.0) * i as f32));
            h.step();
        }
        h.event(button(at + vec2(100.0, 50.0), false));
        settle(&mut h);
        let app = h.state();
        assert!(app.camera["azimuth"].as_f64().unwrap() > 300.0 && app.camera["elevation"].as_f64().unwrap() > 30.0, "{:?}", app.camera);
        assert_eq!(app.pan, pan);
        assert_ne!(app.project.layers[0].paths, before);
        assert_eq!(Value::from(app.camera.clone()), app.project.metadata["scene3d_camera"]);
    }

    #[test]
    fn a_map_moves_and_waits_for_a_click_before_going_online() {
        let mut h = harness();
        h.state_mut().select_generator(find("Map").unwrap());
        let set = |h: &mut Harness<'static, App>, place: &str| {
            h.state_mut().values.get_mut("Map").unwrap().insert("location".into(), place.into());
            h.state_mut().live_due = true;
            settle(h);
        };
        set(&mut h, "Nowhere that was ever downloaded");
        assert!(h.state().project.layers[0].paths.is_empty() && h.state().status.text.contains("Press Generate"));

        let mut sample = map::request(&h.state().values["Map"]);
        sample.location = "App test".into();
        sample.kinds.extend(["buildings", "places"]);
        crate::osm::tests::sample(sample);
        set(&mut h, "App test");
        let names: Vec<&str> = h.state().project.layers.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(names, ["Water", "Parks", "Waterways", "Roads (minor)", "Roads (major)", "Rail", "Coastline", "Attribution"]);
        assert_eq!(settings(&h.state().project.layers[0]).unwrap()["mode"], "Map");
        // Closer in, the map can be moved, but not past its edge.
        let before = h.state().project.layers[0].paths.clone();
        let app = h.state_mut();
        app.move_map([0.0; 2], 2.0, [105.0, 148.5]);
        app.move_map([10.0, 0.0], 1.0, [0.0; 2]);
        let one = app.map_view["center_lon"].as_f64().unwrap();
        app.move_map([1e6, 0.0], 1.0, [0.0; 2]);
        let far = app.map_view["center_lon"].as_f64().unwrap();
        assert!(far < one && one < 0.0 && far > -0.013, "{one} {far}");
        settle(&mut h);
        assert_ne!(h.state().project.layers[0].paths, before);
        assert_eq!(h.state().project.metadata["map_view"], h.state().map_view);
        let credit = h.state().project.layers.last().unwrap().paths.clone();
        click(&mut h, "Clip");
        settle(&mut h);
        assert_eq!(h.state().project.layers.last().unwrap().paths, credit);
    }

    #[test]
    fn colour_layers_replace_their_last_run() {
        let mut h = harness();
        let app = h.state_mut();
        app.live = false;
        app.select_generator(find("Pixel Art").unwrap());
        let picture = std::env::temp_dir().join(format!("plottter-{}.png", std::process::id()));
        image::RgbImage::from_fn(60, 80, |x, y| image::Rgb([x as u8 * 4, y as u8 * 3, 90])).save(&picture).unwrap();
        let ctx = egui::Context::default();
        app.load_image(&ctx, &picture);
        std::fs::remove_file(picture).unwrap();
        app.live_due = false;
        app.add_layer();
        app.project.layers[1].paths = Arc::new(vec![vec![[1.0, 1.0], [2.0, 2.0]]]);
        app.selected = 0;
        click(&mut h, "Generate");
        settle(&mut h);
        let names = |h: &Harness<'static, App>| h.state().project.layers.iter().map(|l| l.name.clone()).collect::<Vec<_>>();
        let first = names(&h);
        assert!(first.len() > 2 && first[0].starts_with("Pixel "), "{first:?}");
        assert_eq!(first.last().unwrap(), "Layer 2");
        // Again from another colour of the set, with one hidden: same layers, nothing doubled.
        h.state_mut().project.layers[0].visible = false;
        h.state_mut().select_layer(1);
        assert_eq!(h.state().generator.name, "Pixel Art");
        click(&mut h, "Generate");
        settle(&mut h);
        assert_eq!(names(&h), first);
        assert_eq!((h.state().selected, h.state().project.layers[0].visible), (1, false));
        click(&mut h, "Clip");
        settle(&mut h);
        assert!(!h.state().status.error);
        for _ in 0..3 {
            click(&mut h, "Undo");
        }
        assert_eq!(names(&h), ["Layer 1", "Layer 2"]);
    }

    #[test]
    fn clip_button_keeps_the_drawing_on_the_page() {
        let mut h = harness();
        h.state_mut().live = false;
        h.state_mut().project.layers[0].paths = Arc::new(vec![vec![[50.0, 50.0], [500.0, 50.0]]]);
        click(&mut h, "Clip");
        settle(&mut h);
        assert_eq!(*h.state().project.layers[0].paths, [vec![[50.0, 50.0], [200.0, 50.0]]]);
        click(&mut h, "Undo");
        assert_eq!(h.state().project.layers[0].paths[0][1], [500.0, 50.0]);
    }

    #[test]
    fn a_sketch_brings_its_own_controls() {
        let mut h = harness();
        let g = find("TurtleToy").unwrap();
        h.state_mut().select_generator(g);
        h.state_mut().restart(g.presets.iter().find(|p| p.name == "Adjustable Polygon").unwrap().params.clone());
        h.step();
        h.get_by_label("From the code");
        assert!(h.query_all_by_label("size").next().is_some());
        let changed = serde_json::json!({"sides": 4, "size": 20});
        h.state_mut().values.get_mut("TurtleToy").unwrap().insert(turtletoy::OVERRIDES.into(), changed.clone());
        h.state_mut().live_due = true;
        settle(&mut h);
        let layer = &h.state().project.layers[0];
        assert_eq!(layer.paths[0].len(), 5);
        assert_eq!(layer.generator_info.as_ref().unwrap()[turtletoy::OVERRIDES], changed);
        // Back from the project, also from one the Python app saved.
        h.state_mut().project.layers[0].generator_info.as_mut().unwrap()["params"].as_object_mut().unwrap().remove(turtletoy::OVERRIDES);
        h.state_mut().values.remove("TurtleToy");
        h.state_mut().select_layer(0);
        assert_eq!(h.state().values["TurtleToy"][turtletoy::OVERRIDES], changed);
        // A mistake in the code is reported and leaves the drawing alone.
        h.state_mut().values.get_mut("TurtleToy").unwrap().insert("code".into(), "let a = ;".into());
        h.state_mut().live_due = true;
        settle(&mut h);
        assert!(h.state().status.error && h.state().status.text.contains("line 1"));
        assert_eq!(h.state().project.layers[0].paths[0].len(), 5);
        h.state_mut().randomize();
        h.step();
    }

    fn pointer(h: &mut Harness<'static, App>, at: [f64; 2], down: Option<bool>) {
        let a = h.state();
        let rect = h.ctx.content_rect();
        // The canvas starts below the toolbar and right of the left panel.
        let origin = a.canvas_at + a.pan;
        let pos = origin + vec2(at[0] as f32, at[1] as f32) * a.zoom;
        assert!(rect.contains(pos));
        h.event(egui::Event::PointerMoved(pos));
        if let Some(pressed) = down {
            h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        }
        h.step();
    }

    #[test]
    fn a_mask_is_painted_applied_saved_and_undone() {
        let mut h = harness();
        click(&mut h, "Generate");
        settle(&mut h);
        click(&mut h, "Mask");
        let before = h.state().project.layers[0].paths.clone();
        h.state_mut().masks.tool = Tool::Rectangle;
        h.step();
        pointer(&mut h, [60.0, 100.0], Some(true));
        pointer(&mut h, [100.0, 140.0], None);
        pointer(&mut h, [120.0, 160.0], Some(false));
        let covered = h.state().project.mask.as_ref().unwrap().coverage();
        assert!((covered - 3600.0 / (210.0 * 297.0)).abs() < 0.001, "{covered}");

        // A brush stroke is one undo step, however many moves it has.
        h.state_mut().masks.tool = Tool::Brush;
        let steps = h.state().undo.len();
        pointer(&mut h, [30.0, 200.0], Some(true));
        for x in [40.0, 50.0, 60.0] {
            pointer(&mut h, [x, 200.0], None);
        }
        pointer(&mut h, [60.0, 200.0], Some(false));
        assert_eq!(h.state().undo.len(), steps + 1);
        assert!(h.state().project.mask.as_ref().unwrap().coverage() > covered + 0.001);
        h.state_mut().step_history(true);
        assert_eq!(h.state().project.mask.as_ref().unwrap().coverage(), covered);

        // Press, move and release within one frame.
        let to = |a: &App, x: f32| a.canvas_at + a.pan + vec2(x, 200.0) * a.zoom;
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
        let (from, end) = (to(h.state(), 30.0), to(h.state(), 60.0));
        for e in [egui::Event::PointerMoved(from), button(from, true), egui::Event::PointerMoved(end), button(end, false)] {
            h.event(e);
        }
        h.step();
        assert!(h.state().project.mask.as_ref().unwrap().coverage() > covered + 0.001);
        h.state_mut().step_history(true);

        h.state_mut().masks.tool = Tool::Polygon;
        for at in [[20.0, 200.0], [60.0, 200.0], [60.0, 240.0]] {
            pointer(&mut h, at, Some(true));
            pointer(&mut h, at, Some(false));
        }
        h.key_press(Key::Enter);
        h.step();
        let more = h.state().project.mask.as_ref().unwrap().coverage() - covered;
        assert!((more - 800.0 / (210.0 * 297.0)).abs() < 0.001, "{more}");
        h.state_mut().step_history(true);

        h.state_mut().masks.name = "middle".into();
        h.step();
        click(&mut h, "Save mask");
        click(&mut h, "Clear");
        assert!(h.state().project.mask.is_none());
        click(&mut h, "middle");
        assert_eq!(h.state().project.mask.as_ref().unwrap().coverage(), covered);
        click(&mut h, "Cut layer to mask");
        settle(&mut h);
        let paths = h.state().project.layers[0].paths.clone();
        assert!(!paths.is_empty());
        assert!(paths.iter().flatten().all(|p| p[0] > 59.7 && p[0] < 120.3 && p[1] > 99.7 && p[1] < 160.3));
        h.state_mut().step_history(true);
        assert_eq!(h.state().project.layers[0].paths, before);
    }

    #[test]
    fn tools_show_their_work_until_kept_or_cancelled() {
        let mut h = harness();
        click(&mut h, "Generate");
        settle(&mut h);
        let before = h.state().project.layers[0].paths.clone();
        let steps = h.state().undo.len();
        click(&mut h, "Tools");
        click(&mut h, "Offset");
        settle(&mut h);
        assert!(h.state().project.layers[0].paths.len() > before.len());
        // Another setting starts from the first lines again.
        h.state_mut().workshop.values.get_mut("Offset").unwrap().insert("include_original".into(), false.into());
        h.state_mut().workshop.due = true;
        h.step();
        settle(&mut h);
        assert!(!h.state().project.layers[0].paths.contains(&before[0]));
        assert_eq!(h.state().undo.len(), steps + 1);
        click(&mut h, "Cancel changes");
        assert_eq!((&h.state().project.layers[0].paths, h.state().undo.len(), h.state().redo.len()), (&before, steps, 0));

        click(&mut h, "Tools");
        click(&mut h, "Dots");
        settle(&mut h);
        click(&mut h, "Keep");
        assert!(h.state().workshop.before.is_none());
        assert_ne!(h.state().project.layers[0].paths, before);
        h.state_mut().step_history(true);
        assert_eq!(h.state().project.layers[0].paths, before);
    }

    #[test]
    fn drawings_follow_the_page() {
        let mut h = harness();
        click(&mut h, "Generate");
        settle(&mut h);
        click(&mut h, "Fit");
        click(&mut h, "Portrait");
        let a = h.state().project.canvas.drawing_area();
        assert_eq!(h.state().project.canvas.width_mm, 297.0);
        let all = h.state().project.layers[0].paths.clone();
        assert!(all.iter().flatten().all(|p| p[0] >= a[0] - 1e-6 && p[1] >= a[1] - 1e-6 && p[0] <= a[2] + 1e-6 && p[1] <= a[3] + 1e-6));
    }

    #[test]
    fn a_picture_is_separated_into_pens() {
        let mut h = harness();
        click(&mut h, "Generate");
        settle(&mut h);
        let drawing = h.state().project.layers[0].clone();
        let ctx = h.ctx.clone();
        let picture = Colour { w: 60, h: 60, data: (0..3600).map(|i| [[200, 30, 30], [20, 40, 160], [250, 250, 250]][i % 60 / 20]).collect() };
        h.state_mut().set_source(&ctx, "test".into(), Arc::new(picture));
        click(&mut h, "Separate");
        click(&mut h, "Separate and draw");
        settle(&mut h);
        let layers = h.state().project.layers.clone();
        assert_eq!(layers.len(), 4, "{}", h.state().status.text);
        assert_eq!((&layers[0].id, &layers[0].paths), (&drawing.id, &drawing.paths));

        // Again, with another generator for one colour only.
        h.state_mut().select_layer(2);
        h.state_mut().separation.generator = "Stipple".into();
        h.step();
        click(&mut h, "Redraw selected layer only");
        settle(&mut h);
        let new = &h.state().project.layers;
        assert_eq!(new.len(), 4, "{}", h.state().status.text);
        assert_eq!((&new[1].paths, &new[3].paths), (&layers[1].paths, &layers[3].paths));
        assert_ne!(new[2].paths, layers[2].paths);
        assert_eq!(new.iter().map(|l| &l.id).collect::<Vec<_>>(), layers.iter().map(|l| &l.id).collect::<Vec<_>>());

        // A copy is a layer of its own and survives drawing the colours again.
        let copy = h.state().project.layers[2].duplicate();
        h.state_mut().project.layers.push(copy);
        h.state_mut().select_layer(1);
        h.state_mut().separation.method = "CMYK".into();
        h.step();
        click(&mut h, "Separate and draw");
        settle(&mut h);
        assert_eq!(h.state().project.layers.len(), 1 + 4 + 1);
        h.state_mut().step_history(true);
        assert_eq!(h.state().project.layers.len(), 5);
    }

    /// Showing settings must not alter them, or opening a file would redraw it.
    #[test]
    fn drawing_the_panel_never_changes_values() {
        let mut h = harness();
        h.state_mut().live = false;
        for g in CATALOGUE.iter().filter(|g| g.run.is_some()) {
            for p in &g.presets {
                let mut v = g.defaults();
                v.extend(p.params.clone());
                h.state_mut().select_generator(g);
                h.state_mut().values.insert(&g.name, v.clone());
                h.run_steps(2);
                assert_eq!(h.state().values[g.name.as_str()], v, "{} / {}", g.name, p.name);
                assert!(!h.state().live_due, "{} / {}", g.name, p.name);
            }
        }
        assert!(!h.state().dirty);
    }

    #[test]
    fn live_preview_is_one_undo_step_and_spares_foreign_art() {
        let mut h = harness();
        for v in [1000, 2000, 3000] {
            h.state_mut().values.get_mut("Parametric Curves").unwrap().insert("num_points".into(), v.into());
            h.state_mut().live_due = true;
            settle(&mut h);
            assert_eq!(h.state().project.layers[0].paths[0].len(), v);
        }
        assert_eq!(h.state().undo.len(), 1);

        h.state_mut().select_generator(find("Polar Curves").unwrap());
        h.state_mut().live_due = true;
        settle(&mut h);
        assert_eq!(h.state().project.layers[0].paths[0].len(), 3000, "preview replaced another generator's drawing");
    }

    #[test]
    fn locked_layers_and_missing_images_are_refused() {
        let mut h = harness();
        h.state_mut().select_generator(find("Hatching").unwrap());
        click(&mut h, "Generate");
        assert!(h.state().status.error && h.state().job.is_none());
        h.state_mut().select_generator(find("Polar Curves").unwrap());
        h.state_mut().project.layers[0].locked = true;
        h.step();
        click(&mut h, "Generate");
        assert!(h.state().status.text.contains("locked"));
    }

    #[test]
    fn unsaved_work_is_not_discarded_silently() {
        let mut h = harness();
        click(&mut h, "Add layer");
        click(&mut h, "New");
        h.step();
        assert_eq!(h.state().project.layers.len(), 2);
        click(&mut h, "Don't save");
        h.step();
        assert_eq!(h.state().project.layers.len(), 1);
        assert!(!h.state().dirty);
    }

    #[test]
    fn selecting_a_layer_restores_its_settings() {
        let mut h = harness();
        click(&mut h, "Generate");
        settle(&mut h);
        click(&mut h, "Add layer");
        h.state_mut().select_generator(find("Polar Curves").unwrap());
        click(&mut h, "Generate");
        settle(&mut h);
        h.state_mut().select_layer(0);
        assert_eq!(h.state().generator.name, "Parametric Curves");
    }

    #[test]
    fn numbers_are_grouped() {
        assert_eq!([group(7), group(1234), group(1234567)], ["7", "1,234", "1,234,567"]);
    }
}
