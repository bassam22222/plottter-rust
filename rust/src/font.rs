//! Fonts: the bundled single-stroke ones and those installed on this computer.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use memmap2::Mmap;
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen, pen::PathStyle};
use skrifa::raw::{FileRef, TableProvider};
use skrifa::string::StringId;
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::model::{Point, Polyline};
use crate::strokes::union;

pub struct Font {
    cap_height: f64,
    /// Width and strokes of each letter, y pointing up.
    glyphs: HashMap<char, (f64, Vec<Polyline>)>,
}

macro_rules! bundled {
    ($($name:literal)*) => { &[$(($name, include_str!(concat!("../assets/fonts/", $name, ".svg")))),*] };
}
#[rustfmt::skip]
const BUNDLED: &[(&str, &str)] = bundled! {
    "CustomScript" "CustomSquareItalic" "CustomSquareNormal" "EMSAllure"
    "EMSElfin" "EMSFelix" "EMSNixish" "EMSNixishItalic"
    "EMSOsmotron" "EMSReadability" "EMSReadabilityItalic" "EMSTech"
    "HersheyAstrology" "HersheyCyrillic" "HersheyGothEnglish" "HersheyGreek1"
    "HersheyGreekMed" "HersheyJapanese" "HersheyMarkers" "HersheyMathLower"
    "HersheyMathUpper" "HersheyMeteorology" "HersheyMusic" "HersheySans1"
    "HersheySansMed" "HersheyScript1" "HersheyScriptMed" "HersheySerifBold"
    "HersheySerifBoldItalic" "HersheySerifMed" "HersheySerifMedItalic" "HersheySymbolic"
};

/// The font the Python app falls back to.
pub static READABILITY: LazyLock<&Font> = LazyLock::new(|| stroke_font("EMSReadability"));

/// A bundled font, read on first use. Projects may hold the names of older versions.
pub fn stroke_font(name: &str) -> &'static Font {
    static READ: Mutex<Option<HashMap<&str, &Font>>> = Mutex::new(None);
    let name = match name {
        "Simplex" => "HersheySans1",
        "Duplex" => "HersheySansMed",
        "Script" => "HersheyScript1",
        "Gothic" => "HersheyGothEnglish",
        _ => name,
    };
    let (name, svg) = BUNDLED.iter().find(|f| f.0 == name).unwrap_or_else(|| {
        BUNDLED.iter().find(|f| f.0 == "EMSReadability").expect("bundled")
    });
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    read.get_or_insert_default().entry(name).or_insert_with(|| Box::leak(Box::new(Font::parse(svg))))
}

impl Font {
    fn parse(svg: &str) -> Self {
        let number = |tag: &str, name: &str| attribute(tag, name).and_then(|v| v.parse::<f64>().ok());
        let face = svg.split("<font-face").nth(1).unwrap_or_default();
        let em = number(face, "units-per-em").unwrap_or(1000.0);
        let width = svg.split("<font ").nth(1).and_then(|t| number(t, "horiz-adv-x")).unwrap_or(em / 2.0);
        let cap_height = number(face, "cap-height").unwrap_or(em / 2.0);
        let glyphs = svg.split("<glyph").skip(1).filter_map(|tag| {
            let name = unescape(attribute(tag, "unicode")?);
            let mut letters = name.chars();
            let letter = letters.next().filter(|_| letters.next().is_none())?;
            let strokes = attribute(tag, "d").map(|d| strokes(d, cap_height / 300.0)).unwrap_or_default();
            Some((letter, (number(tag, "horiz-adv-x").unwrap_or(width), strokes)))
        });
        let mut glyphs: HashMap<_, _> = glyphs.collect();
        glyphs.entry(' ').or_insert((width, Vec::new()));
        Self { cap_height, glyphs }
    }

    /// Width and strokes of a letter for capitals 1 unit high, y up from the baseline.
    pub fn glyph(&self, c: char) -> (f64, Vec<Polyline>) {
        let Some((width, strokes)) = self.glyphs.get(&c).or_else(|| self.glyphs.get(&'?')) else {
            return (6.0 / 21.0, Vec::new());
        };
        let place = |s: &Polyline| s.iter().map(|p| p.map(|v| v / self.cap_height)).collect();
        (width / self.cap_height, strokes.iter().map(place).collect())
    }

    pub fn has(&self, c: char) -> bool {
        self.glyphs.contains_key(&c)
    }

    /// Strokes of a letter with x centred on 0.
    pub fn letter(&self, c: char) -> Vec<Polyline> {
        let (width, mut strokes) = self.glyph(c);
        strokes.iter_mut().flatten().for_each(|p| p[0] -= width / 2.0);
        strokes
    }
}

/// A font file on this computer.
pub struct Face {
    pub family: String,
    pub style: String,
    pub path: PathBuf,
    /// Position inside a collection file.
    index: u32,
}

/// Every installed font, sorted by family.
pub static INSTALLED: LazyLock<Vec<Face>> = LazyLock::new(|| {
    let home = std::env::home_dir().unwrap_or_default();
    let mut folders: Vec<PathBuf> = if cfg!(windows) {
        let windows = std::env::var_os("WINDIR").unwrap_or("C:\\Windows".into());
        vec![Path::new(&windows).join("Fonts"), home.join("AppData/Local/Microsoft/Windows/Fonts")]
    } else if cfg!(target_os = "macos") {
        vec!["/Library/Fonts".into(), "/System/Library/Fonts".into(), home.join("Library/Fonts")]
    } else {
        vec!["/usr/share/fonts".into(), "/usr/local/share/fonts".into(), home.join(".local/share/fonts"), home.join(".fonts")]
    };
    // Fonts the Python app has downloaded.
    folders.push(home.join(".plottter/fonts/google"));
    let mut faces = Vec::new();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            // Not following links to folders, which could go round in circles.
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                folders.push(path);
            } else if path.extension().is_some_and(|e| ["ttf", "otf", "ttc"].iter().any(|x| e.eq_ignore_ascii_case(x))) {
                faces.extend(read_names(&path));
            }
        }
    }
    faces.sort_by_cached_key(|f| (f.family.to_lowercase(), f.style.to_lowercase(), f.path.clone()));
    faces
});

fn map(path: &Path) -> Option<Mmap> {
    // SAFETY: a font file changed by another program while mapped would be misread; installers
    // replace font files instead of rewriting them.
    unsafe { Mmap::map(&File::open(path).ok()?) }.ok()
}

fn read_names(path: &Path) -> Vec<Face> {
    let Some(data) = map(path) else { return Vec::new() };
    let Ok(file) = FileRef::new(&data) else { return Vec::new() };
    let name = |f: &FontRef, id| f.localized_strings(id).english_or_first().map(|s| s.to_string().trim().to_string()).filter(|s| !s.is_empty());
    let faces = file.fonts().enumerate().filter_map(|(i, f)| {
        let f = f.ok()?;
        Some(Face {
            family: name(&f, StringId::FAMILY_NAME)?,
            style: name(&f, StringId::SUBFAMILY_NAME).unwrap_or("Regular".into()),
            path: path.into(),
            index: i as u32,
        })
    });
    faces.collect()
}

/// The installed font of that family, in that style if there is one.
pub fn find_face(family: &str, style: &str) -> Option<&'static Face> {
    let faces = || INSTALLED.iter().filter(|f| f.family.eq_ignore_ascii_case(family));
    let styled = |style: &str| faces().find(|f| f.style.eq_ignore_ascii_case(style));
    styled(style).or_else(|| styled("Regular")).or_else(|| faces().next())
}

/// An opened outline font. Sizes are in ems, y points down.
pub struct OutlineFont {
    data: Data,
    index: u32,
    shaper: harfrust::Font,
}

type Data = Arc<dyn AsRef<[u8]> + Send + Sync>;

pub const NASKH_DATA: &[u8] = include_bytes!("../assets/fonts/NotoNaskhArabic-Regular.ttf");

/// The font that Arabic single strokes are taken from.
pub static NASKH: LazyLock<OutlineFont> = LazyLock::new(|| {
    OutlineFont::read(Arc::new(NASKH_DATA), 0).expect("bundled")
});

/// Outlines that belong together: one letter, or a word of joined letters.
pub struct Piece {
    pub contours: Vec<Polyline>,
    pub joined: bool,
}

/// A stretch of text that runs one way.
pub struct Run<'a> {
    pub text: &'a str,
    pub rtl: bool,
}

/// The runs of a line of text from left to right.
pub fn runs(line: &str) -> Vec<Run<'_>> {
    let info = unicode_bidi::BidiInfo::new(line, None);
    let paragraphs = info.paragraphs.iter().flat_map(|p| {
        let (levels, runs) = info.visual_runs(p, p.range.clone());
        runs.into_iter().map(move |r| Run { rtl: levels[r.start].is_rtl(), text: &line[r] })
    });
    paragraphs.collect()
}

/// Letters of the scripts that join them up, like Arabic.
pub fn cursive(c: char) -> bool {
    matches!(c, '\u{600}'..='\u{7ff}' | '\u{840}'..='\u{8ff}' | '\u{fb50}'..='\u{fdff}' | '\u{fe70}'..='\u{fefc}' | '\u{200d}')
}

impl OutlineFont {
    pub fn open(path: &Path, face: Option<&Face>) -> Result<Self, String> {
        let font = map(path).and_then(|data| Self::read(Arc::new(data), face.map_or(0, |f| f.index)));
        font.ok_or_else(|| format!("{} can't be read as a font.", path.display()))
    }

    fn read(data: Data, index: u32) -> Option<Self> {
        FontRef::from_index((*data).as_ref(), index).ok()?;
        let shaper = harfrust::Font::new(harfrust::font::Blob::from(data.clone()), index)?;
        Some(Self { data, index, shaper })
    }

    fn font(&self) -> FontRef<'_> {
        FontRef::from_index((*self.data).as_ref(), self.index).expect("checked when opened")
    }

    fn em(&self) -> f64 {
        self.font().head().map_or(1000.0, |h| h.units_per_em().max(1) as f64)
    }

    pub fn ascent(&self) -> f64 {
        self.font().os2().map_or(0.8, |t| t.s_typo_ascender() as f64 / self.em())
    }

    /// Width and outlines of a line that starts at 0, 0, with `gap` between letters that don't join.
    /// Curves are split until their pieces are shorter than `tolerance`.
    pub fn line(&self, line: &str, gap: f64, tolerance: f64) -> (f64, Vec<Piece>) {
        let (mut x, mut last_gap) = (0.0, 0.0);
        let mut pieces = Vec::new();
        for run in runs(line) {
            pieces.extend(self.run(&run, gap, tolerance, &mut x, &mut last_gap));
        }
        (x - last_gap, pieces)
    }

    fn run(&self, run: &Run, gap: f64, tolerance: f64, x: &mut f64, last_gap: &mut f64) -> Vec<Piece> {
        let em = self.em();
        let mut buffer = harfrust::Buffer::new();
        buffer.push_str(run.text);
        buffer.set_direction(if run.rtl { harfrust::Direction::RightToLeft } else { harfrust::Direction::LeftToRight });
        buffer.guess_segment_properties();
        // The original places letters one by one, so leave out what draws them closer or together.
        let plain = [b"kern", b"liga", b"clig", b"calt"].map(|t| harfrust::Feature::new(harfrust::Tag::new(t), 0, ..));
        let options = harfrust::ShapeOptions::new().features(if run.rtl || run.text.contains(cursive) { &[] } else { &plain });
        if harfrust::shape(&harfrust::ShaperFont::new(&self.shaper), &mut buffer, options).is_err() {
            return Vec::new();
        }
        let mut pieces: Vec<Piece> = Vec::new();
        let glyphs = buffer.glyph_infos();
        for (i, (glyph, place)) in glyphs.iter().zip(buffer.glyph_positions()).enumerate() {
            let joined = run.text[glyph.cluster as usize..].chars().next().is_some_and(cursive);
            if glyph.glyph_id == 0 {
                *x += 0.5;
            } else {
                let (dx, dy) = (*x + place.x_offset as f64 / em, place.y_offset as f64 / em);
                let mut contours = self.outline(glyph.glyph_id.into(), tolerance);
                contours.iter_mut().flatten().for_each(|p| *p = [p[0] + dx, p[1] - dy]);
                match pieces.last_mut() {
                    Some(word) if joined && word.joined => word.contours.extend(contours),
                    _ => pieces.push(Piece { contours, joined }),
                }
                *x += place.x_advance as f64 / em;
            }
            // Marks share the cluster of their letter; the gap comes after them all.
            if glyphs.get(i + 1).is_none_or(|next| next.cluster != glyph.cluster) {
                *last_gap = if joined { 0.0 } else { gap };
                *x += *last_gap;
            }
        }
        pieces.retain(|p| !p.contours.is_empty());
        for word in pieces.iter_mut().filter(|p| p.joined) {
            word.contours = union(&word.contours);
        }
        pieces
    }

    fn outline(&self, id: GlyphId, tolerance: f64) -> Vec<Polyline> {
        let mut pen = Pen { em: self.em(), tolerance, contours: Vec::new() };
        if let Some(glyph) = self.font().outline_glyphs().get(id) {
            let settings = DrawSettings::unhinted(Size::unscaled(), LocationRef::default()).with_path_style(PathStyle::HarfBuzz);
            if glyph.draw(settings, &mut pen).is_err() {
                pen.contours.clear();
            }
        }
        pen.contours.retain(|c| c.len() >= 2);
        pen.contours
    }
}

struct Pen {
    em: f64,
    tolerance: f64,
    contours: Vec<Polyline>,
}

impl Pen {
    fn at(&self, x: f32, y: f32) -> Point {
        [x as f64 / self.em, -y as f64 / self.em]
    }

    fn curve(&mut self, points: &[Point]) {
        let Some(line) = self.contours.last_mut() else { return };
        let Some(start) = line.last().copied() else { return };
        let all: Vec<Point> = std::iter::once(start).chain(points.iter().copied()).collect();
        split(&all, [0.0, 1.0], [start, all[all.len() - 1]], self.tolerance, 0, line);
    }
}

impl OutlinePen for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.contours.push(vec![self.at(x, y)]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.at(x, y);
        self.contours.last_mut().into_iter().for_each(|c| c.push(p));
    }
    fn quad_to(&mut self, ax: f32, ay: f32, x: f32, y: f32) {
        self.curve(&[self.at(ax, ay), self.at(x, y)]);
    }
    fn curve_to(&mut self, ax: f32, ay: f32, bx: f32, by: f32, x: f32, y: f32) {
        self.curve(&[self.at(ax, ay), self.at(bx, by), self.at(x, y)]);
    }
    fn close(&mut self) {
        if let Some(c) = self.contours.last_mut().filter(|c| c.first() != c.last()) {
            c.push(c[0]);
        }
    }
}

/// Append the curve between `ends` (at the times `t`) without its first point.
fn split(curve: &[Point], t: [f64; 2], ends: [Point; 2], tolerance: f64, depth: u32, out: &mut Polyline) {
    let middle = (t[0] + t[1]) / 2.0;
    let p = bezier(curve, middle);
    if (ends[1][0] - ends[0][0]).hypot(ends[1][1] - ends[0][1]) < tolerance || depth > 6 {
        out.extend([p, ends[1]]);
        return;
    }
    split(curve, [t[0], middle], [ends[0], p], tolerance, depth + 1, out);
    split(curve, [middle, t[1]], [p, ends[1]], tolerance, depth + 1, out);
}

/// Point of a quadratic or cubic curve.
fn bezier(p: &[Point], t: f64) -> Point {
    let u = 1.0 - t;
    std::array::from_fn(|k| match p {
        [a, b, c] => u * u * a[k] + 2.0 * u * t * b[k] + t * t * c[k],
        [a, b, c, d] => u * u * u * a[k] + 3.0 * u * u * t * b[k] + 3.0 * u * t * t * c[k] + t * t * t * d[k],
        _ => unreachable!("curves have 3 or 4 points"),
    })
}

/// Value of `name="..."` in the first tag of `tag`.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = tag;
    loop {
        // Quoted values may contain any character but the quote.
        let (key, after) = rest.split_once("=\"")?;
        let (value, next) = after.split_once('"')?;
        if key.contains('>') {
            return None;
        }
        if key.trim() == name {
            return Some(value);
        }
        rest = next;
    }
}

fn unescape(text: &str) -> String {
    let Some(code) = text.strip_prefix('&').and_then(|t| t.strip_suffix(';')) else { return text.into() };
    let number = match code.strip_prefix('#') {
        Some(n) => n.strip_prefix('x').map_or_else(|| n.parse().ok(), |hex| u32::from_str_radix(hex, 16).ok()),
        None => [("amp", '&'), ("lt", '<'), ("gt", '>'), ("quot", '"'), ("apos", '\'')].iter().find(|e| e.0 == code).map(|e| e.1 as u32),
    };
    number.and_then(char::from_u32).map(String::from).unwrap_or_default()
}

/// Absolute `M`, `L`, `C` and `Z` commands; the bundled fonts use nothing else.
fn strokes(path: &str, tolerance: f64) -> Vec<Polyline> {
    let mut out: Vec<Polyline> = Vec::new();
    let starts: Vec<usize> = path.match_indices(['M', 'L', 'C', 'Z']).map(|m| m.0).chain([path.len()]).collect();
    for w in starts.windows(2) {
        let (command, rest) = path[w[0]..w[1]].split_at(1);
        let n: Vec<f64> = rest.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|v| v.parse().ok()).collect();
        let points: Polyline = n.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        if command == "M" {
            out.push(points);
            continue;
        }
        let Some(line) = out.last_mut().filter(|l| !l.is_empty()) else { continue };
        match command {
            "L" => line.extend(points),
            "C" => points.chunks_exact(3).for_each(|c| {
                let curve = [line[line.len() - 1], c[0], c[1], c[2]];
                let bend = |a: Point, b: Point, c: Point| (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1]);
                let most = bend(curve[0], curve[1], curve[2]).max(bend(curve[1], curve[2], curve[3]));
                let n = (0.75 * most / tolerance).sqrt().ceil().max(1.0) as usize;
                line.extend((1..=n).map(|i| bezier(&curve, i as f64 / n as f64)));
            }),
            _ => line.push(line[0]),
        }
    }
    out.retain(|s| s.len() >= 2);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_letters_and_escaped_names() {
        assert_eq!(READABILITY.glyphs.len(), 216);
        assert_eq!(READABILITY.glyphs[&'"'].0, 381.0);
        assert_eq!(READABILITY.glyphs[&'"'].1, [[[117.0, 693.0], [120.0, 491.0]], [[255.0, 693.0], [261.0, 491.0]]]);
        assert!(READABILITY.letter(' ').is_empty());
    }

    #[test]
    fn every_bundled_font_reads_and_curves_stay_smooth() {
        for (name, _) in BUNDLED {
            assert!(stroke_font(name).glyphs.values().any(|g| !g.1.is_empty()), "{name}");
        }
        // A quarter circle of radius 300: every point must lie on it.
        let arc = strokes("M300 0C300 165.7 165.7 300 0 300Z", 1.0);
        assert_eq!((arc.len(), arc[0].last()), (1, Some(&[300.0, 0.0])));
        assert!(arc[0].len() > 6 && arc[0].iter().all(|p| (p[0].hypot(p[1]) - 300.0).abs() < 0.2), "{arc:?}");
        // Old names still work.
        assert!(std::ptr::eq(stroke_font("Gothic"), stroke_font("HersheyGothEnglish")));
    }
}
