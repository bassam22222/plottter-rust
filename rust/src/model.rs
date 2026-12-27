//! Canvas, layers and the `.plottter` project format (compatible with the Python app).

use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::mask::Mask;

pub type Point = [f64; 2];
pub type Polyline = Vec<Point>;

pub const PAPER_PRESETS: [(&str, f64, f64); 7] = [
    ("A4", 210.0, 297.0),
    ("A3", 297.0, 420.0),
    ("A2", 420.0, 594.0),
    ("A1", 594.0, 841.0),
    ("A0", 841.0, 1189.0),
    ("Letter", 215.9, 279.4),
    ("Legal", 215.9, 355.6),
];

const GZIP_THRESHOLD_BYTES: usize = 1_000_000;
/// Far above any real project, below what would fill the memory.
const MAX_BYTES: u64 = 1 << 30;
/// Ten times the longest paper there is a preset for.
const MAX_PAGE_MM: f64 = 12_000.0;

/// Run another program, without a console window popping up on Windows.
pub fn program(name: &str) -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new(name);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(&mut c, CREATE_NO_WINDOW);
    }
    c
}

/// Open a file to read. Devices and pipes never end, so a path in a project must not lead to one.
pub fn open_file(path: &Path) -> Result<std::fs::File, String> {
    if path.metadata().map_err(|e| e.to_string())?.is_file() {
        std::fs::File::open(path).map_err(|e| e.to_string())
    } else {
        Err("this is not a file".into())
    }
}

fn yes() -> bool {
    true
}
fn one() -> f64 {
    1.0
}
fn default_margin() -> f64 {
    10.0
}
fn custom() -> String {
    "Custom".into()
}
fn corners() -> String {
    "corners".into()
}
fn new_id() -> String {
    uuid::Uuid::new_v4().to_string()
}
fn black() -> String {
    "#000000".into()
}
fn untitled() -> String {
    "Untitled".into()
}
fn layer_name() -> String {
    "Layer".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Canvas {
    pub width_mm: f64,
    pub height_mm: f64,
    #[serde(default = "default_margin")]
    pub margin_mm: f64,
    #[serde(default = "custom")]
    pub paper_preset: String,
}

impl Canvas {
    pub fn from_preset(name: &str, margin_mm: f64) -> Option<Self> {
        let (n, w, h) = PAPER_PRESETS.iter().find(|p| p.0 == name)?;
        Some(Self { width_mm: *w, height_mm: *h, margin_mm, paper_preset: n.to_string() })
    }

    /// (left, top, right, bottom) of the drawable area in mm.
    pub fn drawing_area(&self) -> [f64; 4] {
        let m = self.margin_mm;
        [m, m, self.width_mm - m, self.height_mm - m]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer {
    #[serde(default = "new_id")]
    pub id: String,
    #[serde(default = "layer_name")]
    pub name: String,
    #[serde(default = "black")]
    pub color: String,
    /// Shared so that undo snapshots and background jobs never copy geometry.
    #[serde(default, with = "arc_paths")]
    pub paths: Arc<Vec<Polyline>>,
    #[serde(default = "yes")]
    pub visible: bool,
    #[serde(default)]
    pub locked: bool,
    #[serde(default = "one")]
    pub opacity: f64,
    #[serde(default)]
    pub generator_info: Option<Value>,
}

mod arc_paths {
    use super::*;
    use serde::{Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &Arc<Vec<Polyline>>, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<Vec<Polyline>>, D::Error> {
        Vec::deserialize(d).map(Arc::new)
    }
}

impl Layer {
    pub fn new(name: impl Into<String>, color: impl Into<String>) -> Self {
        Self {
            id: new_id(),
            name: name.into(),
            color: color.into(),
            paths: Arc::default(),
            visible: true,
            locked: false,
            opacity: 1.0,
            generator_info: None,
        }
    }

    pub fn duplicate(&self) -> Self {
        let mut copy = Self { id: new_id(), name: format!("{} copy", self.name), ..self.clone() };
        // Not one of the colours drawn together any more, or drawing those again would delete it.
        if let Some(Value::Object(info)) = &mut copy.generator_info {
            info.remove("_generator_run_id");
        }
        copy
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    #[serde(default)]
    pub version: u32,
    #[serde(default = "untitled")]
    pub name: String,
    pub canvas: Canvas,
    #[serde(default)]
    pub layers: Vec<Layer>,
    #[serde(default = "yes")]
    pub registration_marks: bool,
    #[serde(default = "corners")]
    pub reg_mark_style: String,
    #[serde(default)]
    pub metadata: Map<String, Value>,
    /// Saved masks: `[{"name", "data": base64 PNG}]`, see `mask`.
    #[serde(default = "no_masks")]
    pub masks: Value,
    /// The mask being painted. Here so that undo covers it; only saved ones go into the file.
    #[serde(skip)]
    pub mask: Option<Arc<Mask>>,
}

fn no_masks() -> Value {
    json!([])
}

impl Default for Project {
    fn default() -> Self {
        Self {
            version: 1,
            name: untitled(),
            canvas: Canvas::from_preset("A4", 10.0).unwrap(),
            layers: vec![Layer::new("Layer 1", "#000000")],
            registration_marks: true,
            reg_mark_style: corners(),
            metadata: Map::new(),
            masks: no_masks(),
            mask: None,
        }
    }
}

impl Project {
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let payload = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        let bytes = if payload.len() > GZIP_THRESHOLD_BYTES {
            let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            gz.write_all(&payload).and_then(|_| gz.finish()).map_err(|e| e.to_string())?
        } else {
            payload
        };
        // Write beside the target first: a failed save must not destroy the old file.
        let tmp = path.with_extension("plottter.tmp");
        std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, path)).map_err(|e| e.to_string())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let limited = |from: &mut dyn Read| {
            let mut out = Vec::new();
            from.take(MAX_BYTES + 1).read_to_end(&mut out).map_err(|e| e.to_string())?;
            if out.len() as u64 > MAX_BYTES { Err("the project is too large".to_string()) } else { Ok(out) }
        };
        let raw = limited(&mut open_file(path)?)?;
        // A small file can unpack to a thousand times its size.
        let raw = if raw.starts_with(&[0x1f, 0x8b]) { limited(&mut flate2::read::GzDecoder::new(&raw[..]))? } else { raw };
        let mut project: Self = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        project.version = 1;
        let c = &project.canvas;
        let size = 1.0..=MAX_PAGE_MM;
        if !size.contains(&c.width_mm) || !size.contains(&c.height_mm) || !(0.0..=MAX_PAGE_MM).contains(&c.margin_mm) {
            return Err(format!("a page of {} x {} mm with a margin of {} mm makes no sense", c.width_mm, c.height_mm, c.margin_mm));
        }
        Ok(project)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_round_trips_plain_and_gzipped() {
        for points in [3usize, 60_000] {
            let mut p = Project::default();
            p.masks = json!([{"name": "m", "data": "AAAA"}]);
            p.layers[0].paths = Arc::new(vec![(0..points).map(|i| [i as f64 * 0.1, 1.5]).collect()]);
            let file = std::env::temp_dir().join(format!("plottter-{}-{points}.plottter", new_id()));
            p.save(&file).unwrap();
            let is_gz = std::fs::read(&file).unwrap().starts_with(&[0x1f, 0x8b]);
            let q = Project::load(&file).unwrap();
            std::fs::remove_file(&file).unwrap();
            assert_eq!(is_gz, points > 3);
            assert_eq!(q.layers[0].paths, p.layers[0].paths);
            assert_eq!(q.masks, p.masks);
        }
    }
}
