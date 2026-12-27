//! SVG, HPGL and G-code writers.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::model::{Canvas, Layer, Project};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Svg,
    Hpgl,
    Gcode,
    Mural,
}

impl Format {
    pub const ALL: [Self; 4] = [Self::Svg, Self::Hpgl, Self::Gcode, Self::Mural];
    pub fn label(self) -> &'static str {
        ["SVG", "HPGL", "G-code", "Mural"][self as usize]
    }
    pub fn ext(self) -> &'static str {
        ["svg", "plt", "gcode", "mural"][self as usize]
    }
}

#[derive(Clone)]
pub struct Settings {
    pub stroke_width: f64,
    pub travel_speed: u32,
    pub draw_speed: u32,
    pub pen_up_angle: u32,
    pub pen_down_angle: u32,
    /// Between the two pins that a wall plotter hangs from.
    pub pin_distance: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { stroke_width: 0.3, travel_speed: 3000, draw_speed: 1000, pen_up_angle: 0, pen_down_angle: 90, pin_distance: 1025.0 }
    }
}

fn xml_id(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        let c = if c.is_ascii_alphanumeric() || "_.-".contains(c) { c } else { '_' };
        if !(c == '_' && out.ends_with('_')) {
            out.push(c);
        }
    }
    out.trim_matches('_').to_string()
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;")
}

pub fn file_stem(name: &str) -> String {
    let clean: String = name.chars().map(|c| if "\\/:*?\"<>|".contains(c) { '_' } else { c }).collect();
    clean.split_whitespace().collect::<Vec<_>>().join("_")
}

pub fn svg(layers: &[&Layer], canvas: &Canvas, marks: Option<&str>, s: &Settings) -> String {
    let (w, h) = (canvas.width_mm, canvas.height_mm);
    let mut o = format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" \
         xmlns:inkscape=\"http://www.inkscape.org/namespaces/inkscape\" \
         width=\"{w}mm\" height=\"{h}mm\" viewBox=\"0 0 {w} {h}\">\n"
    );
    if let Some(style) = marks {
        let [x0, y0, x1, y1] = canvas.drawing_area();
        let mut at = Vec::new();
        if style != "center" {
            at.extend([(x0, y0), (x1, y0), (x0, y1), (x1, y1)]);
        }
        if style != "corners" {
            at.push((w / 2.0, h / 2.0));
        }
        o.push_str("  <g id=\"registration\" stroke=\"#000000\" stroke-width=\"0.1\">\n");
        for (x, y) in at {
            for (dx, dy) in [(3.0, 0.0), (0.0, 3.0)] {
                let (a, b, c, d) = (x - dx, y - dy, x + dx, y + dy);
                let _ = writeln!(o, "    <line x1=\"{a:.3}\" y1=\"{b:.3}\" x2=\"{c:.3}\" y2=\"{d:.3}\"/>");
            }
        }
        o.push_str("  </g>\n");
    }
    for l in layers {
        // User units are mm (see viewBox), so the stroke width needs no unit suffix.
        let _ = writeln!(
            o,
            "  <g id=\"layer_{}\" inkscape:groupmode=\"layer\" inkscape:label=\"{}\" stroke=\"{}\" fill=\"none\" stroke-width=\"{:.3}\">",
            xml_id(&l.name),
            xml_escape(&l.name),
            xml_escape(&l.color),
            s.stroke_width
        );
        for p in l.paths.iter().filter(|p| p.len() >= 2) {
            o.push_str("    <polyline points=\"");
            for (i, [x, y]) in p.iter().enumerate() {
                let _ = write!(o, "{}{x:.3},{y:.3}", if i > 0 { " " } else { "" });
            }
            o.push_str("\"/>\n");
        }
        o.push_str("  </g>\n");
    }
    o.push_str("</svg>\n");
    o
}

pub fn hpgl(layer: &Layer, canvas: &Canvas, pen: usize) -> String {
    let xy = |p: &[f64; 2]| ((p[0] * 40.0) as i64, ((canvas.height_mm - p[1]) * 40.0) as i64);
    let mut o = format!("IN;\nSP{pen};\n");
    for p in layer.paths.iter().filter(|p| p.len() >= 2) {
        let (x, y) = xy(&p[0]);
        let _ = write!(o, "PU{x},{y};\nPD");
        for (i, q) in p[1..].iter().enumerate() {
            let (x, y) = xy(q);
            let _ = write!(o, "{}{x},{y}", if i > 0 { "," } else { "" });
        }
        o.push_str(";\n");
    }
    o.push_str("PU;\n");
    o
}

pub fn gcode(layer: &Layer, s: &Settings) -> String {
    let (up, down, ft, fd) = (s.pen_up_angle, s.pen_down_angle, s.travel_speed, s.draw_speed);
    let mut o = format!("G90\nG21\nG28\nM3 S{up}\n");
    for p in layer.paths.iter().filter(|p| p.len() >= 2) {
        let _ = writeln!(o, "G0 X{:.3} Y{:.3} F{ft}\nM3 S{down}", p[0][0], p[0][1]);
        for [x, y] in &p[1..] {
            let _ = writeln!(o, "G1 X{x:.3} Y{y:.3} F{fd}");
        }
        let _ = writeln!(o, "M3 S{up}");
    }
    o.push_str("G28\nM5\n");
    o
}

/// Where a wall plotter starts, below the pins; the middle of the page goes here.
const MURAL_HOME_MM: f64 = 350.0;

/// How wide it can draw.
pub fn mural_width(s: &Settings) -> f64 {
    s.pin_distance * 0.6
}

fn on_wall(canvas: &Canvas, s: &Settings) -> impl Fn(&[f64; 2]) -> [f64; 2] {
    let (dx, dy) = ((mural_width(s) - canvas.width_mm) / 2.0, MURAL_HOME_MM - canvas.height_mm / 2.0);
    move |p| [p[0] + dx, p[1] + dy]
}

/// What is wrong if the drawing doesn't fit on the wall.
pub fn mural_trouble(project: &Project, s: &Settings) -> Option<String> {
    let place = on_wall(&project.canvas, s);
    let width = mural_width(s);
    let layers = project.layers.iter().filter(|l| l.visible);
    let outside = layers.flat_map(|l| l.paths.iter().filter(|p| p.len() > 1).flatten()).map(place).filter(|[x, y]| *x < 0.0 || *x > width || *y < 0.0).count();
    (outside > 0).then(|| format!("{outside} points are out of the plotter's reach. It draws up to {width:.0} mm wide and {:.0} mm high; use smaller paper or move the pins apart.", 2.0 * MURAL_HOME_MM))
}

pub fn mural(layer: &Layer, canvas: &Canvas, s: &Settings) -> String {
    let place = on_wall(canvas, s);
    let (mut at, mut run) = ([mural_width(s) / 2.0, MURAL_HOME_MM], 0.0);
    let mut o = String::new();
    for p in layer.paths.iter().filter(|p| p.len() >= 2) {
        for (i, q) in p.iter().map(&place).enumerate() {
            if i < 2 {
                let _ = writeln!(o, "p{i}");
            }
            run += ((q[0] - at[0]).powi(2) + (q[1] - at[1]).powi(2)).sqrt();
            at = q;
            let _ = writeln!(o, "{:.1} {:.1}", q[0], q[1]);
        }
    }
    format!("d{run:.1}\nh{:.1}\n{o}p0\n", canvas.height_mm)
}

/// Write every visible layer. SVG holds them all in one file; the others get
/// one file per layer (so pens can be swapped) unless there is only one.
pub fn export(project: &Project, format: Format, path: &Path, s: &Settings) -> Result<Vec<PathBuf>, String> {
    let layers: Vec<&Layer> = project.layers.iter().filter(|l| l.visible && !l.paths.is_empty()).collect();
    if layers.is_empty() {
        return Err("No visible layer has any paths to export.".into());
    }
    let write = |p: PathBuf, body: String| {
        std::fs::write(&p, body).map_err(|e| format!("{}: {e}", p.display()))?;
        Ok::<_, String>(p)
    };
    if format == Format::Svg {
        let marks = project.registration_marks.then_some(project.reg_mark_style.as_str());
        return Ok(vec![write(path.into(), svg(&layers, &project.canvas, marks, s))?]);
    }
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let target = match layers.len() {
                1 => path.to_path_buf(),
                _ => path.with_file_name(format!("{stem}_{:02}_{}.{}", i + 1, file_stem(&l.name), format.ext())),
            };
            let body = match format {
                Format::Hpgl => hpgl(l, &project.canvas, i + 1),
                Format::Mural => mural(l, &project.canvas, s),
                _ => gcode(l, s),
            };
            write(target, body)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn layer() -> Layer {
        let mut l = Layer::new("Roads (minor) & \"x\"", "#ff0000");
        l.paths = Arc::new(vec![vec![[0.0, 0.0], [10.0, 20.0], [11.0, 21.0]], vec![[1.0, 1.0]]]);
        l
    }

    #[test]
    fn hpgl_flips_y_and_skips_single_points() {
        let c = Canvas::from_preset("A4", 10.0).unwrap();
        assert_eq!(hpgl(&layer(), &c, 2), "IN;\nSP2;\nPU0,11880;\nPD400,11080,440,11040;\nPU;\n");
    }

    #[test]
    fn gcode_lifts_pen_between_paths() {
        let g = gcode(&layer(), &Settings::default());
        assert_eq!(
            g,
            "G90\nG21\nG28\nM3 S0\nG0 X0.000 Y0.000 F3000\nM3 S90\nG1 X10.000 Y20.000 F1000\nG1 X11.000 Y21.000 F1000\nM3 S0\nG28\nM5\n"
        );
    }

    #[test]
    fn mural_hangs_the_page_in_the_middle() {
        let mut p = Project::default();
        p.layers = vec![layer()];
        let s = Settings::default();
        // A4 between pins 1025 mm apart: 615 mm wide.
        assert_eq!(mural(&p.layers[0], &p.canvas, &s), "d205.6\nh297.0\np0\n202.5 201.5\np1\n212.5 221.5\n213.5 222.5\np0\n");
        assert!(mural_trouble(&p, &s).is_none());
        p.canvas = Canvas::from_preset("A1", 10.0).unwrap();
        assert!(mural_trouble(&p, &s).unwrap().starts_with("3 points"));
    }

    #[test]
    fn svg_escapes_layer_names() {
        let c = Canvas::from_preset("A4", 10.0).unwrap();
        let s = svg(&[&layer()], &c, Some("both"), &Settings::default());
        assert!(s.contains("id=\"layer_Roads_minor_x\""));
        assert!(s.contains("inkscape:label=\"Roads (minor) &amp; &quot;x&quot;\""));
        assert!(s.contains("points=\"0.000,0.000 10.000,20.000 11.000,21.000\""));
        assert_eq!(s.matches("<line ").count(), 10);
    }
}
