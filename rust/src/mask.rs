//! Painted masks: which parts of the page a layer keeps.

use std::io::Cursor;

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::model::{Canvas, Point, Polyline};
use crate::raster::Raster;

/// As in the Python app, whose projects store masks at this size.
const PER_MM: f64 = 5.0;
/// Pixels from here up are inside.
const INSIDE: u8 = 128;

#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    /// 0 outside to 255 inside; feathering leaves values in between.
    pub data: Vec<u8>,
}

#[derive(Clone, Copy)]
pub struct Brush {
    pub size_mm: f64,
    pub erase: bool,
}

/// More than half stays more than half.
fn level(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 - 0.5).ceil() as u8
}

impl Mask {
    pub fn blank(canvas: &Canvas) -> Self {
        let (w, h) = ((canvas.width_mm * PER_MM) as usize, (canvas.height_mm * PER_MM) as usize);
        Self { w, h, data: vec![0; w * h] }
    }

    /// The same mask on a page of another size: cut off, or empty where it is larger.
    pub fn fitted(self, canvas: &Canvas) -> Self {
        let mut new = Self::blank(canvas);
        if (new.w, new.h) == (self.w, self.h) {
            return self;
        }
        let w = new.w.min(self.w);
        for (to, from) in new.data.chunks_mut(new.w.max(1)).zip(self.data.chunks(self.w.max(1))) {
            to[..w].copy_from_slice(&from[..w]);
        }
        new
    }

    /// Size on the page.
    pub fn size_mm(&self) -> [f64; 2] {
        [self.w as f64 / PER_MM, self.h as f64 / PER_MM]
    }

    /// How much of the page is inside, 0 to 1.
    pub fn coverage(&self) -> f64 {
        self.data.iter().filter(|v| **v >= INSIDE).count() as f64 / self.data.len().max(1) as f64
    }

    /// The original's soft brush marks only a sixth of the circle it shows; this marks all of it.
    pub fn dab(&mut self, at: Point, b: Brush) {
        let radius = (b.size_mm * PER_MM / 2.0).max(0.5);
        let [cx, cy] = at.map(|v| v * PER_MM);
        self.fill(b.erase, |row| {
            let k = radius * radius - (row - cy).powi(2);
            if k > 0.0 { vec![cx - k.sqrt(), cx + k.sqrt()] } else { vec![] }
        });
    }

    /// Drag the brush on from one point to the next.
    pub fn drag(&mut self, from: Point, to: Point, b: Brush) {
        let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
        let steps = (dx.hypot(dy) / (b.size_mm / 4.0).max(0.1)).floor().max(1.0);
        for i in 1..=steps as usize {
            let t = i as f64 / steps;
            self.dab([from[0] + t * dx, from[1] + t * dy], b);
        }
    }

    /// Set every pixel whose centre lies in the spans, in pixels, that `spans` gives for its row.
    fn fill(&mut self, erase: bool, spans: impl Fn(f64) -> Vec<f64>) {
        let w = self.w;
        for (y, row) in self.data.chunks_mut(w.max(1)).enumerate() {
            let first = |x: f64| ((x - 0.5).ceil().max(0.0) as usize).min(w);
            for s in spans(y as f64 + 0.5).chunks_exact(2) {
                let (a, b) = (first(s[0]), first(s[1]));
                row[a..b.max(a)].fill(if erase { 0 } else { 255 });
            }
        }
    }

    pub fn rectangle(&mut self, a: Point, b: Point, erase: bool) {
        let (x, y) = ([a[0].min(b[0]), a[0].max(b[0])], [a[1].min(b[1]) * PER_MM, a[1].max(b[1]) * PER_MM]);
        self.fill(erase, |row| if row >= y[0] && row < y[1] { x.map(|v| v * PER_MM).to_vec() } else { vec![] });
    }

    /// The ellipse that fits between two corners.
    pub fn ellipse(&mut self, a: Point, b: Point, erase: bool) {
        let [cx, cy] = [0, 1].map(|i| (a[i] + b[i]) / 2.0 * PER_MM);
        let [rx, ry] = [0, 1].map(|i| (a[i] - b[i]).abs() / 2.0 * PER_MM);
        self.fill(erase, |row| {
            let k = 1.0 - ((row - cy) / ry).powi(2);
            if k > 0.0 { vec![cx - rx * k.sqrt(), cx + rx * k.sqrt()] } else { vec![] }
        });
    }

    pub fn polygon(&mut self, points: &[Point], erase: bool) {
        self.fill(erase, |row| {
            let edges = points.iter().zip(points.iter().cycle().skip(1)).map(|(a, b)| (a.map(|v| v * PER_MM), b.map(|v| v * PER_MM)));
            let crossed = edges.filter(|(a, b)| (a[1] <= row) != (b[1] <= row));
            let mut xs: Vec<f64> = crossed.map(|(a, b)| a[0] + (row - a[1]) / (b[1] - a[1]) * (b[0] - a[0])).collect();
            xs.sort_by(f64::total_cmp);
            xs
        });
    }

    pub fn invert(&mut self) {
        self.data.iter_mut().for_each(|v| *v = 255 - *v);
    }

    /// Move the edge out (or in, below zero), then soften it.
    pub fn refine(&mut self, grow_mm: f64, feather_mm: f64) {
        if grow_mm != 0.0 {
            let growing = grow_mm > 0.0;
            let marked: Vec<bool> = self.data.iter().map(|v| (*v >= INSIDE) == growing).collect();
            if marked.contains(&true) {
                let reach = (grow_mm.abs() * PER_MM) as f32;
                let far = Raster::distance_to(&marked, self.w, self.h);
                self.data = far.data.iter().map(|d| if (*d <= reach) == growing { 255 } else { 0 }).collect();
            }
        }
        if feather_mm > 0.0 {
            let soft = Raster { w: self.w, h: self.h, data: self.data.iter().map(|v| *v as f32 / 255.0).collect() }.blur(feather_mm * PER_MM);
            self.data = soft.data.iter().map(|v| level(*v as f64)).collect();
        }
    }

    fn inside(&self, [x, y]: Point) -> bool {
        let (x, y) = (x * PER_MM, y * PER_MM);
        x >= 0.0 && y >= 0.0 && (x as usize) < self.w && (y as usize) < self.h && self.data[y as usize * self.w + x as usize] >= INSIDE
    }

    /// The parts of the paths that are inside, cut where they cross the edge.
    pub fn cut(&self, paths: &[Polyline]) -> Vec<Polyline> {
        paths.par_iter().flat_map_iter(|p| self.cut_path(p)).collect()
    }

    fn cut_path(&self, path: &[Point]) -> Vec<Polyline> {
        let (mut out, mut line, mut stops) = (Vec::new(), Polyline::new(), Vec::new());
        let mut whole = true;
        for w in path.windows(2) {
            let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
            // Where the line enters another pixel.
            stops.clear();
            for i in 0..2 {
                let (a, b) = (w[0][i] * PER_MM, w[1][i] * PER_MM);
                // Nothing to look at far off the page.
                let size = [self.w, self.h][i] as f64;
                let (lo, hi) = (a.min(b).clamp(-1.0, size + 1.0), a.max(b).clamp(-1.0, size + 1.0));
                stops.extend(((lo.floor() as i64 + 1)..=(hi.ceil() as i64 - 1)).map(|k| (k as f64 - a) / (b - a)).filter(|t| *t > 0.0 && *t < 1.0));
            }
            stops.push(1.0);
            stops.sort_by(f64::total_cmp);
            let at = |t: f64| if t == 1.0 { w[1] } else { [w[0][0] + t * d[0], w[0][1] + t * d[1]] };
            // From here on the line is as before; runs of equal pixels leave no extra points.
            let mut from = 0.0;
            for &t in &stops {
                if self.inside(at((from + t) / 2.0)) {
                    if line.is_empty() {
                        line.push(at(from));
                    }
                } else {
                    whole = false;
                    if !line.is_empty() {
                        if from > 0.0 {
                            line.push(at(from));
                        }
                        out.push(std::mem::take(&mut line));
                    }
                }
                from = t;
            }
            if !line.is_empty() {
                line.push(w[1]);
            }
        }
        if !line.is_empty() {
            out.push(line);
        }
        if !whole {
            // A line along the edge would leave crumbs smaller than a pixel.
            let long = |l: &Polyline| l.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f64>() >= 1.0 / PER_MM;
            out.retain(long);
        }
        out
    }

    fn encode(&self) -> Result<String, String> {
        let mut png = Cursor::new(Vec::new());
        image::write_buffer_with_format(&mut png, &self.data, self.w as u32, self.h as u32, image::ExtendedColorType::L8, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
        Ok(BASE64.encode(png.into_inner()))
    }

    fn decode(data: &str) -> Result<Self, String> {
        let png = BASE64.decode(data).map_err(|e| e.to_string())?;
        let img = image::load_from_memory(&png).map_err(|e| e.to_string())?.into_luma8();
        Ok(Self { w: img.width() as usize, h: img.height() as usize, data: img.into_raw() })
    }
}

// --- the masks saved in a project ------------------------------------------

pub fn names(saved: &Value) -> Vec<String> {
    let mut all: Vec<String> = saved.as_array().into_iter().flatten().filter_map(|m| m["name"].as_str().map(str::to_owned)).collect();
    all.sort();
    all
}

pub fn load(saved: &Value, name: &str) -> Result<Mask, String> {
    let found = saved.as_array().into_iter().flatten().find(|m| m["name"] == name).ok_or("There is no such mask")?;
    Mask::decode(found["data"].as_str().unwrap_or_default())
}

/// Save under this name, over the one that had it.
pub fn save(saved: &mut Value, name: &str, mask: &Mask) -> Result<(), String> {
    let new = json!({"name": name, "data": mask.encode()?});
    delete(saved, name);
    saved.as_array_mut().expect("made a list by delete").push(new);
    Ok(())
}

pub fn delete(saved: &mut Value, name: &str) {
    if !saved.is_array() {
        *saved = json!([]);
    }
    saved.as_array_mut().expect("just made sure").retain(|m| m["name"] != name);
}

pub fn rename(saved: &mut Value, old: &str, new: &str) {
    if old != new && names(saved).iter().any(|n| n == old) {
        delete(saved, new);
        saved.as_array_mut().into_iter().flatten().filter(|m| m["name"] == old).for_each(|m| m["name"] = new.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page() -> Canvas {
        Canvas::from_preset("A4", 10.0).unwrap()
    }

    #[test]
    fn lines_are_cut_at_the_edge() {
        let mut m = Mask::blank(&page());
        m.rectangle([50.0, 50.0], [100.0, 100.0], false);
        // Two far points: the original keeps or drops such a line whole.
        assert_eq!(m.cut(&[vec![[0.0, 70.0], [200.0, 70.0]]]), [[[50.0, 70.0], [100.0, 70.0]]]);
        assert_eq!(m.cut(&[vec![[-1e7, 70.0], [1e7, 70.0]]]).len(), 1);
        // Untouched inside, gone outside.
        let inside = vec![vec![[60.0, 60.0], [70.0, 61.0], [70.0, 61.0]], vec![[80.0, 80.0], [80.0, 80.0]]];
        assert_eq!(m.cut(&inside), inside);
        assert!(m.cut(&[vec![[10.0, 10.0], [20.0, 10.0]], vec![[60.0, 60.0]]]).is_empty());
        // In, out and in again.
        let hole = vec![[60.0, 60.0], [60.0, 120.0], [70.0, 120.0], [70.0, 60.0]];
        assert_eq!(m.cut(&[hole]), [vec![[60.0, 60.0], [60.0, 100.0]], vec![[70.0, 100.0], [70.0, 60.0]]]);
        m.invert();
        assert_eq!(m.cut(&[vec![[0.0, 70.0], [200.0, 70.0]]]).len(), 2);
    }

    #[test]
    fn shapes_cover_their_area() {
        let share = |f: &dyn Fn(&mut Mask)| {
            let mut m = Mask::blank(&page());
            f(&mut m);
            m.coverage() * 210.0 * 297.0
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < b * 0.01, "{a} {b}");
        near(share(&|m| m.ellipse([90.0, 90.0], [50.0, 70.0], false)), std::f64::consts::PI * 200.0);
        near(share(&|m| m.polygon(&[[10.0, 10.0], [110.0, 10.0], [10.0, 110.0]], false)), 5000.0);
        near(share(&|m| m.dab([50.0, 50.0], Brush { size_mm: 40.0, erase: false })), std::f64::consts::PI * 400.0);
        let square = |m: &mut Mask| m.rectangle([50.0, 50.0], [90.0, 90.0], false);
        near(share(&|m| { square(m); m.refine(2.0, 0.0) }), 44.0 * 44.0);
        near(share(&|m| { square(m); m.refine(-2.0, 0.0) }), 36.0 * 36.0);
        near(share(&|m| { square(m); m.refine(0.0, 1.0) }), 1600.0);
        // Off the page and without any size.
        assert_eq!(share(&|m| m.rectangle([-50.0, -50.0], [-9.0, -9.0], false)), 0.0);
        assert_eq!(share(&|m| m.ellipse([50.0, 50.0], [50.0, 90.0], false)), 0.0);
        assert_eq!(share(&|m| m.dab([-90.0, 500.0], Brush { size_mm: 5.0, erase: false })), 0.0);
    }

    #[test]
    fn saved_masks_come_back() {
        let mut m = Mask::blank(&page());
        m.dab([50.0, 50.0], Brush { size_mm: 40.0, erase: false });
        m.refine(0.0, 2.0);
        let mut all = Value::Null;
        save(&mut all, "b", &m).unwrap();
        save(&mut all, "a", &Mask::blank(&page())).unwrap();
        save(&mut all, "a", &m).unwrap();
        assert_eq!((names(&all), load(&all, "a").unwrap()), (vec!["a".to_string(), "b".into()], m.clone()));
        rename(&mut all, "a", "b");
        assert_eq!(names(&all), ["b"]);
        delete(&mut all, "b");
        assert!(load(&all, "b").is_err());
        // Another page size.
        let big = m.clone().fitted(&Canvas::from_preset("A3", 0.0).unwrap());
        assert_eq!(big.fitted(&page()), m);
    }

    /// For tools outside: writes masks to $MASK_OUT as a project that the Python app can read.
    #[test]
    #[ignore = "makes files for the comparison with the Python app"]
    fn dump() {
        let mut p = crate::model::Project::default();
        let mut add = |name: &str, f: &dyn Fn(&mut Mask)| {
            let mut m = Mask::blank(&page());
            f(&mut m);
            save(&mut p.masks, name, &m).unwrap();
        };
        let b = |size_mm, erase| Brush { size_mm, erase };
        add("hard", &|m| { m.dab([40.3, 50.7], b(9.0, false)); m.drag([40.3, 50.7], [120.0, 90.0], b(9.0, false)) });
        add("erase", &|m| { m.rectangle([20.0, 20.0], [150.0, 150.0], false); m.dab([40.3, 50.7], b(20.0, true)) });
        add("rect", &|m| m.rectangle([33.33, 44.44], [111.11, 99.9], false));
        add("ellipse", &|m| m.ellipse([33.33, 44.44], [111.11, 99.9], false));
        add("star", &|m| m.polygon(&[[100.0, 40.0], [130.0, 140.0], [45.0, 75.0], [155.0, 75.0], [70.0, 140.0]], false));
        add("grow", &|m| { m.ellipse([33.33, 44.44], [111.11, 99.9], false); m.refine(3.0, 0.0) });
        add("shrink", &|m| { m.ellipse([33.33, 44.44], [111.11, 99.9], false); m.refine(-3.0, 0.0) });
        add("feather", &|m| { m.rectangle([33.33, 44.44], [111.11, 99.9], false); m.refine(0.0, 4.0) });
        // Lines with a point every 0.05 mm, before and after cutting them to the star.
        let lines: Vec<Polyline> = (0..100).map(|i| (0..4000).map(|k| [k as f64 * 0.05, 40.0 + i as f64 + k as f64 * 0.003]).collect()).collect();
        let cut = load(&p.masks, "star").unwrap().cut(&lines);
        p.layers[0].paths = std::sync::Arc::new(lines);
        p.layers.push(crate::model::Layer { paths: std::sync::Arc::new(cut), ..crate::model::Layer::new("cut", "#000000") });
        p.save(std::path::Path::new(&std::env::var("MASK_OUT").unwrap())).unwrap();
    }
}
