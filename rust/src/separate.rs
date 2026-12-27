//! Colour separation: split a picture into layers, one per pen, and draw each with an image generator.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::generators::{CATALOGUE, Ctx, Generator, Values, find};
use crate::model::Layer;
use crate::raster::{Colour, Raster};
use crate::rng::Pcg64;

pub const METHODS: [&str; 4] = ["K-Means", "Luminance", "RGB", "CMYK"];
/// Marks these layers, as in the Python app.
const KIND: &str = "color_separation";

#[derive(Clone, PartialEq, Debug)]
pub struct Settings {
    pub method: String,
    /// Colours or brightness bands.
    pub count: usize,
    /// The RGB or CMYK channels to draw.
    pub channels: [bool; 4],
    pub generator: String,
    pub preset: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self { method: "K-Means".into(), count: 3, channels: [true; 4], generator: "Hatching".into(), preset: None }
    }
}

/// The image generators that draw in one colour.
pub fn generators() -> impl Iterator<Item = &'static Generator> {
    CATALOGUE.iter().filter(|g| g.needs_image() && g.run.is_some() && g.layers.is_none())
}

pub fn channels(method: &str) -> &'static [&'static str] {
    match method {
        "RGB" => &["Red", "Green", "Blue"],
        "CMYK" => &["Cyan", "Magenta", "Yellow", "Key (Black)"],
        _ => &[],
    }
}

impl Settings {
    /// Whether both split the picture the same way.
    pub fn same_split(&self, o: &Self) -> bool {
        (&self.method, self.count, self.channels) == (&o.method, o.count, o.channels)
    }

    pub fn most(&self) -> usize {
        if self.method == "Luminance" { 5 } else { 8 }
    }

    /// The settings behind a layer that came from a separation.
    pub fn of(layer: &Layer) -> Option<Self> {
        let info = layer.generator_info.as_ref().filter(|i| i["type"] == KIND)?;
        let mut s = Self::default();
        let text = |k: &str| info[k].as_str().map(str::to_owned);
        s.method = text("method").filter(|m| METHODS.contains(&m.as_str())).unwrap_or(s.method);
        s.count = info["count"].as_u64().map_or(s.count, |n| (n as usize).clamp(2, 8));
        for (on, v) in s.channels.iter_mut().zip(info["channels"].as_array().into_iter().flatten()) {
            *on = v.as_bool().unwrap_or(true);
        }
        s.generator = text("generator").filter(|n| generators().any(|g| g.name == *n)).unwrap_or(s.generator);
        s.preset = text("preset");
        Some(s)
    }

    fn values(&self, g: &Generator) -> Values {
        let mut values = g.defaults();
        if let Some(p) = g.presets.iter().find(|p| Some(&p.name) == self.preset.as_ref()) {
            values.extend(p.params.clone());
        }
        values
    }
}

pub struct Part {
    pub name: String,
    pub colour: String,
    /// What to draw, darker for more ink.
    pub image: Raster,
}

/// Split the picture. `raw` is as loaded, `ready` after auto contrast.
pub fn split(s: &Settings, raw: &Colour, ready: &Colour) -> Vec<Part> {
    let count = s.count.clamp(2, s.most());
    let grey = ready.grey();
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02X}{g:02X}{b:02X}");
    // The grey picture where a pixel belongs to the part, blank paper elsewhere.
    let part = |name: String, colour: String, inside: &(dyn Fn(usize) -> bool + Sync)| {
        let data = grey.data.par_iter().enumerate().map(|(i, v)| if inside(i) { *v } else { 255.0 }).collect();
        Part { name, colour, image: Raster { w: grey.w, h: grey.h, data } }
    };
    let named = channels(&s.method);
    match s.method.as_str() {
        "Luminance" => {
            const NAMES: [&str; 5] = ["Shadows", "Midtones", "Highlights", "Highlights 2", "Highlights 3"];
            const COLOURS: [&str; 5] = ["#000000", "#444444", "#888888", "#BBBBBB", "#FFFFFF"];
            let step = 256.0 / count as f32;
            let band = |i: usize| ((grey.data[i] / step) as usize).min(count - 1);
            (0..count).map(|k| part(NAMES[k].into(), COLOURS[k].into(), &|i| band(i) == k)).collect()
        }
        "RGB" | "CMYK" => (0..named.len())
            .filter(|k| s.channels[*k])
            .map(|k| {
                let rgb = s.method == "RGB";
                let colour = if rgb { ["#FF0000", "#00FF00", "#0000FF"][k] } else { ["#00FFFF", "#FF00FF", "#FFFF00", "#000000"][k] };
                let data = raw.data.par_iter().map(|p| if rgb { p[k] as f32 } else { 255.0 - ink(*p)[k] as f32 }).collect();
                Part { name: format!("{} Channel", named[k]), colour: colour.into(), image: Raster { w: raw.w, h: raw.h, data } }
            })
            .collect(),
        _ => {
            let (labels, centres) = kmeans(ready, count);
            centres.iter().enumerate().map(|(k, c)| part(format!("Cluster {}", k + 1), hex(lab_to_rgb(*c)), &|i| labels[i] as usize == k)).collect()
        }
    }
}

/// How much cyan, magenta, yellow and black makes this colour.
fn ink(p: [u8; 3]) -> [u8; 4] {
    let c = p.map(|v| v as f32 / 255.0);
    let k = 1.0 - c[0].max(c[1]).max(c[2]);
    let part = |v: f32| if k == 1.0 { 0 } else { ((1.0 - v - k) / (1.0 - k) * 255.0).clamp(0.0, 255.0) as u8 };
    [part(c[0]), part(c[1]), part(c[2]), (k * 255.0).clamp(0.0, 255.0) as u8]
}

/// Draw the parts, one layer each. With `only`, the others stay as they are in `old`.
pub fn layers(ctx: &Ctx, raw: &Colour, s: &Settings, only: Option<(usize, Vec<Layer>)>) -> Result<Vec<Layer>, String> {
    let g = find(&s.generator).filter(|g| g.needs_image() && g.layers.is_none()).ok_or("Choose an image generator that draws in one colour")?;
    let run = g.run.ok_or("This generator has not been ported yet")?;
    let mut values = s.values(g);
    if let Some(fit) = ctx.values.get("image_fit_mode") {
        values.insert("image_fit_mode".into(), fit.clone());
    }
    let parts = split(s, raw, ctx.colour.ok_or("Load a source image first.")?);
    let run_id = uuid::Uuid::new_v4().to_string();
    let mut out = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        ctx.progress.store((i * 1000 / parts.len()) as u32, Relaxed);
        if ctx.cancel.load(Relaxed) {
            break;
        }
        let kept = only.as_ref().filter(|(k, _)| *k != i).and_then(|(_, old)| old.get(i).cloned());
        out.push(if let Some(mut layer) = kept {
            if let Some(Value::Object(info)) = &mut layer.generator_info {
                info.insert("_generator_run_id".into(), run_id.clone().into());
            }
            layer
        } else {
            let image = &part.image;
            let grey = Colour { w: image.w, h: image.h, data: image.data.iter().map(|v| [*v as u8; 3]).collect() };
            let paths = run(&Ctx { values: &values, image: Some(image), colour: Some(&grey), progress: &AtomicU32::new(0), ..*ctx })?;
            let info = json!({
                "type": KIND, "method": s.method, "count": s.count, "channels": s.channels,
                "generator": s.generator, "preset": s.preset, "_generator_run_id": run_id,
            });
            Layer { paths: Arc::new(paths), generator_info: Some(info), ..Layer::new(format!("{} — {}", part.name, part.colour), part.colour.clone()) }
        });
    }
    Ok(out)
}

// --- K-means in Lab, as the Python app does it with NumPy and OpenCV --------

fn kmeans(img: &Colour, count: usize) -> (Vec<u8>, Vec<[f32; 3]>) {
    const SAMPLE: usize = 10_000;
    let lab = rgb_to_lab(img);
    let n = lab.len();
    let sample: Vec<[f32; 3]> = if n > SAMPLE { Pcg64::new(42).sample(n, SAMPLE).into_iter().map(|i| lab[i]).collect() } else { lab.clone() };
    let far = |a: &[f32; 3], b: &[f32; 3]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
    let nearest = |p: &[f32; 3], centres: &[[f32; 3]]| {
        let mut best = (0, f32::INFINITY);
        for (k, c) in centres.iter().enumerate() {
            let d = far(p, c);
            if d < best.1 {
                best = (k, d);
            }
        }
        best
    };

    // Start from colours that lie far apart.
    let mut rng = Pcg64::new(42);
    let mut centres = vec![sample[rng.below(sample.len() as u32)]];
    while centres.len() < count {
        let d: Vec<f64> = sample.iter().map(|p| nearest(p, &centres).1 as f64).collect();
        let total: f64 = d.iter().sum();
        let p: Vec<f64> = d.iter().map(|v| if total > 0.0 { (*v as f32 / total as f32) as f64 } else { 1.0 }).collect();
        centres.push(sample[rng.choice_repeated(&p, 1)[0]]);
    }
    for _ in 0..20 {
        let mut sums = vec![([0f64; 3], 0usize); count];
        for p in &sample {
            let s = &mut sums[nearest(p, &centres).0];
            (0..3).for_each(|i| s.0[i] += p[i] as f64);
            s.1 += 1;
        }
        let new: Vec<[f32; 3]> = sums.iter().zip(&centres).map(|((s, n), old)| if *n > 0 { s.map(|v| (v / *n as f64) as f32) } else { *old }).collect();
        let settled = centres.iter().flatten().zip(new.iter().flatten()).all(|(a, b)| (a - b).abs() <= 1e-6 + 1e-5 * b.abs());
        if settled {
            break;
        }
        centres = new;
    }
    (lab.par_iter().map(|p| nearest(p, &centres).0 as u8).collect(), centres)
}

const TO_XYZ: [[f64; 3]; 3] = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
const WHITE: [f64; 3] = [0.950456, 1.0, 1.088754];

/// OpenCV's 8-bit Lab, which works in whole numbers.
fn rgb_to_lab(img: &Colour) -> Vec<[f32; 3]> {
    let linear: Vec<i32> = (0..256)
        .map(|v| v as f64 / 255.0)
        .map(|x| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) })
        .map(|x| (x * 2040.0).round_ties_even() as i32)
        .collect();
    let root: Vec<i32> = (0..3072)
        .map(|i| i as f64 / 2040.0)
        .map(|x| if x < 0.008856 { x * 7.787 + 16.0 / 116.0 } else { x.cbrt() })
        .map(|x| (x * 32768.0).round_ties_even() as i32)
        .collect();
    let m: Vec<[i32; 3]> = TO_XYZ.iter().zip(WHITE).map(|(row, w)| row.map(|c| (c / w * 4096.0).round_ties_even() as i32)).collect();
    img.data
        .par_iter()
        .map(|p| {
            let c = p.map(|v| linear[v as usize]);
            let f = [0, 1, 2].map(|i| root[((c[0] * m[i][0] + c[1] * m[i][1] + c[2] * m[i][2] + 2048) >> 12) as usize]);
            let half = 1 << 14;
            let l = (296 * f[1] - 1_336_935 + half) >> 15;
            let a = (500 * (f[0] - f[1]) + (128 << 15) + half) >> 15;
            let b = (200 * (f[1] - f[2]) + (128 << 15) + half) >> 15;
            [l, a, b].map(|v| v.clamp(0, 255) as f32)
        })
        .collect()
}

fn lab_to_rgb(c: [f32; 3]) -> [u8; 3] {
    let c = c.map(|v| v.trunc() as f64);
    let (l, a, b) = (c[0] * 100.0 / 255.0, c[1] - 128.0, c[2] - 128.0);
    let fy = if l <= 8.0 { 7.787 * l / 903.3 + 16.0 / 116.0 } else { (l + 16.0) / 116.0 };
    let xyz = [fy + a / 500.0, fy, fy - b / 200.0].map(|f| if f <= 0.206893 { (f - 16.0 / 116.0) / 7.787 } else { f.powi(3) });
    let [x, y, z] = [0, 1, 2].map(|i| xyz[i] * WHITE[i]);
    // The inverse of TO_XYZ.
    [
        3.240479 * x - 1.53715 * y - 0.498535 * z,
        -0.969256 * x + 1.875991 * y + 0.041556 * z,
        0.055648 * x - 0.204043 * y + 1.057311 * z,
    ]
    .map(|v| v.clamp(0.0, 1.0))
    .map(|v| if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 })
    .map(|v| (v * 255.0).round_ties_even() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stripes() -> Colour {
        Colour { w: 60, h: 40, data: (0..2400).map(|i| [[0, 0, 0], [255, 0, 0], [255, 255, 255]][i % 60 / 20]).collect() }
    }

    fn parts(method: &str, count: usize) -> Vec<Part> {
        split(&Settings { method: method.into(), count, ..Default::default() }, &stripes(), &stripes())
    }

    #[test]
    fn every_pixel_belongs_to_one_part() {
        for (method, count) in [("K-Means", 3), ("Luminance", 2), ("Luminance", 5)] {
            let parts = parts(method, count);
            assert_eq!(parts.len(), count);
            let grey = stripes().grey();
            for i in 0..2400 {
                let shown = parts.iter().filter(|p| p.image.data[i] != 255.0).count();
                assert_eq!(shown, (grey.data[i] != 255.0) as usize, "{method} {i}");
            }
        }
        let mut colours: Vec<_> = parts("K-Means", 3).into_iter().map(|p| p.colour).collect();
        colours.sort();
        assert_eq!((colours[0].as_str(), colours[2].as_str()), ("#000000", "#FFFFFF"));
        // More groups than there are colours.
        assert_eq!(parts("K-Means", 8).len(), 8);
    }

    #[test]
    fn ink_goes_where_the_colour_is() {
        // The stripes are black, red and white.
        let dark: Vec<Vec<bool>> = parts("CMYK", 3).iter().map(|p| [10, 30, 50].map(|x| p.image.data[x] < 128.0).to_vec()).collect();
        assert_eq!(dark, [[false, false, false], [false, true, false], [false, true, false], [true, false, false]]);
        let s = Settings { method: "CMYK".into(), channels: [false, true, false, true], ..Default::default() };
        let names: Vec<_> = split(&s, &stripes(), &stripes()).into_iter().map(|p| p.name).collect();
        assert_eq!(names, ["Magenta Channel", "Key (Black) Channel"]);
    }
}
