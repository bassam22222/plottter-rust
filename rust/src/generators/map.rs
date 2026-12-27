//! Map: a place from OpenStreetMap, one layer per kind of feature.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock, Mutex};

use rayon::prelude::*;
use serde_json::Value;

use super::text::{Dots, line_strokes};
use super::{Ctx, Values};
use crate::font::{self, stroke_font};
use crate::model::{Canvas, Layer, Point, Polyline};
use crate::optimize;
use crate::osm::{self, CREDIT, Data, Feature, Request, within};

/// Handed over for the run only: where the map was moved to.
pub const VIEW: &str = "_map_view";
pub const CREDIT_LAYER: &str = "Attribution";

/// Kind, the setting that turns it on, layer name, colour.
const AREAS: [(&str, &str, &str, &str); 3] = [
    ("water", "include_water", "Water", "#1E6FD0"),
    ("parks", "include_parks", "Parks", "#2E8B3D"),
    ("buildings", "include_buildings", "Buildings", "#8A6D3B"),
];
const LINES: [(&str, &str, &str, &str); 5] = [
    ("waterways", "include_waterways", "Waterways", "#1E6FD0"),
    ("roads_minor", "include_roads", "Roads (minor)", "#444444"),
    ("roads_major", "include_roads", "Roads (major)", "#000000"),
    ("rail", "include_rail", "Rail", "#7A4A2B"),
    ("coastline", "include_coastline", "Coastline", "#1E6FD0"),
];

fn flag(values: &Values, k: &str) -> bool {
    values.get(k).and_then(Value::as_bool).unwrap_or(k != "include_buildings" && !k.ends_with("_labels"))
}

/// The data these settings need.
pub fn request(values: &Values) -> Request {
    let text = |k: &str, default: &str| values.get(k).and_then(Value::as_str).unwrap_or(default).trim().to_string();
    let detail = text("road_detail", "standard");
    let on = LINES.iter().chain(&AREAS).chain(&[("places", "include_place_labels", "", "")]);
    let kinds = on.filter(|k| flag(values, k.1) && !(k.0 == "roads_minor" && detail == "major_only")).map(|k| k.0).collect();
    Request {
        location: text("location", ""),
        radius_km: values.get("radius_km").and_then(Value::as_f64).unwrap_or(1.5),
        extent: text("extent_mode", "radius"),
        detail,
        kinds,
    }
}

/// Web Mercator, for a sphere of radius 1.
fn mercator([lat, lon]: Point) -> Point {
    let lat = lat.clamp(-85.051_128_779_806_59, 85.051_128_779_806_59);
    [lon.to_radians(), (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0).tan().ln()]
}

/// Where the map sits on the page.
struct View {
    /// Mercator coordinates of the middle of the drawing area, and mm per unit.
    middle: Point,
    scale: f64,
    page: Point,
    /// What part of the page to draw on.
    area: [f64; 4],
}

impl View {
    fn put(&self, p: Point) -> Point {
        let [x, y] = mercator(p);
        [self.page[0] + (x - self.middle[0]) * self.scale, self.page[1] - (y - self.middle[1]) * self.scale]
    }

    fn line(&self, l: &[Point]) -> Polyline {
        l.iter().map(|p| self.put(*p)).collect()
    }
}

fn view(values: &Values, canvas: &Canvas, data: &Data) -> Option<View> {
    let kinds = request(values).kinds;
    let whole = values.get("frame").is_some_and(|f| f == "All data");
    let [s, w, n, e] = data.bbox;
    let square = [[s, w], [n, e]];
    let all = || kinds.iter().filter(|k| **k != "places").filter_map(|k| data.features.get(*k)).flatten().flat_map(|f| &f.coords);
    all().next()?;
    let edges = |points: &mut dyn Iterator<Item = &Point>| {
        points.map(|p| mercator(*p)).fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
    };
    let b = if whole { edges(&mut all()) } else { edges(&mut square.iter()) };
    let [x1, y1, x2, y2] = canvas.drawing_area();
    let (w, h) = (x2 - x1, y2 - y1);
    let mut scale = (w / (b[2] - b[0]).max(1e-12)).min(h / (b[3] - b[1]).max(1e-12));
    let mut middle = [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
    let given = |k: &str| values.get(VIEW).and_then(|v| v[k].as_f64());
    if let (Some(lat), Some(lon), Some(zoom)) = (given("center_lat"), given("center_lon"), given("scale")) {
        scale = scale.max(zoom);
        // The page never leaves the data.
        for (k, (size, at)) in [w, h].iter().zip(mercator([lat, lon])).enumerate() {
            let (low, high) = (b[k] + size / 2.0 / scale, b[k + 2] - size / 2.0 / scale);
            if low < high {
                middle[k] = at.clamp(low, high);
            }
        }
    }
    let page = [(x1 + x2) / 2.0, (y1 + y2) / 2.0];
    let mut view = View { middle, scale, page, area: [x1, y1, x2, y2] };
    if !whole {
        // Outside the requested square only some long roads are known.
        let ([l, b], [r, t]) = (view.put(square[0]), view.put(square[1]));
        view.area = [x1.max(l), y1.max(t), x2.min(r), y2.min(b)];
    }
    Some(view)
}

/// The view after moving the map by `by` mm and zooming around a point of the page.
pub fn moved(values: &Values, canvas: &Canvas, by: Point, zoom: f64, at: Point) -> Option<Value> {
    let data = osm::at_hand(&request(values))?;
    let old = view(values, canvas, &data)?;
    let as_value = |middle: Point, scale: f64| {
        let lat = (2.0 * middle[1].exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees();
        serde_json::json!({"center_lat": lat, "center_lon": middle[0].to_degrees(), "scale": scale})
    };
    let scale = old.scale * zoom;
    let held = [0, 1].map(|k| (at[k] - old.page[k]) * (1.0 / old.scale - 1.0 / scale) - by[k] / scale);
    let mut values = values.clone();
    values.insert(VIEW.into(), as_value([old.middle[0] + held[0], old.middle[1] - held[1]], scale));
    // Once more for the limits.
    let new = view(&values, canvas, &data)?;
    Some(as_value(new.middle, new.scale))
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    Ok(layers(ctx)?.into_iter().flat_map(|l| l.paths.to_vec()).collect())
}

pub fn layers(ctx: &Ctx) -> Result<Vec<Layer>, String> {
    let wanted = request(ctx.values);
    let data = osm::get(&wanted, ctx.cancel, |f| ctx.report(f))?;
    let view = view(ctx.values, ctx.canvas, &data).ok_or("There is nothing of the chosen kinds here. Turn on more of them or use a larger radius.")?;
    let (least, tolerance) = (ctx.num("min_feature_mm", 0.8), ctx.num("simplify_mm", 0.15));
    let mut out: Vec<Layer> = Vec::new();
    let mut add = |name: &str, colour: &str, paths: Vec<Polyline>| {
        if !paths.is_empty() {
            out.push(Layer { paths: Arc::new(paths), ..Layer::new(name, colour) });
        }
    };
    let simple = |paths: Vec<Polyline>| if tolerance > 0.0 { optimize::simplify(&paths, tolerance) } else { paths };
    let fill = ctx.text("area_fill", "none");
    let angle = ctx.num("fill_angle_deg", 45.0);
    let angles = [angle, (angle + 90.0) % 180.0];
    let angles = &angles[..["none", "hatch", "cross_hatch"].iter().position(|f| *f == fill).unwrap_or(0)];
    let spacing = ctx.num("fill_spacing_mm", 2.0).max(0.05);
    let on = |kind: &str| wanted.kinds.contains(&kind);
    for (kind, _, name, colour) in AREAS.iter().filter(|k| on(k.0)) {
        if ctx.cancelled() {
            return Ok(Vec::new());
        }
        let shapes: Vec<Area> = data.features.get(*kind).into_iter().flatten().collect::<Vec<_>>().into_par_iter().flat_map_iter(|f| areas(f, &view)).collect();
        let mut paths: Vec<Polyline> = shapes.iter().flatten().filter(|r| length(r) >= least).cloned().collect();
        paths.extend(shapes.par_iter().flat_map_iter(|s| angles.iter().flat_map(|a| hatch(s, *a, spacing))).collect::<Vec<_>>());
        add(name, colour, simple(paths));
    }
    ctx.report(0.7);
    for (kind, _, name, colour) in LINES.iter().filter(|k| on(k.0)) {
        let lines: Vec<Polyline> = data.features.get(*kind).into_iter().flatten().map(|f| view.line(&f.coords)).collect();
        let mut paths = optimize::clip(&lines, view.area);
        paths.retain(|l| l.len() > 1 && length(l) >= least);
        paths = simple(paths);
        if *kind == "roads_major" {
            let extra = ctx.int("major_road_strokes", 1).clamp(1, 20) - 1;
            let sides = (1..=extra / 2).chain((1..=extra - extra / 2).map(|k| -k));
            let copies: Vec<Polyline> = sides.collect::<Vec<_>>().into_iter().flat_map(|k| paths.par_iter().flat_map_iter(move |l| beside(l, 0.5 * k as f64)).collect::<Vec<_>>()).collect();
            paths.extend(copies);
        }
        add(name, colour, paths);
    }
    ctx.report(0.9);
    add("Labels", "#000000", labels(ctx, &data, &view));
    if ctx.flag("include_attribution", true) {
        let (width, strokes) = line_strokes(stroke_font("HersheySans1"), CREDIT, 0.0, Dots::Rings);
        // In the middle of the bottom margin, 3 mm high.
        let (paper, margin) = (ctx.canvas, ctx.canvas.margin_mm);
        let at = [paper.width_mm / 2.0 - width * 1.5, paper.height_mm - (margin / 2.0 - 1.5).max(1.0)];
        add(CREDIT_LAYER, "#000000", put(&strokes, at, 3.0));
    }
    Ok(out)
}

fn put(strokes: &[Polyline], at: Point, size: f64) -> Vec<Polyline> {
    strokes.iter().filter(|s| s.len() > 1).map(|s| s.iter().map(|p| [at[0] + p[0] * size, at[1] + p[1] * size]).collect()).collect()
}

fn length(l: &[Point]) -> f64 {
    l.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
}

/// Twice the size of a closed ring, negative when it runs the other way round.
fn turning(ring: &[Point]) -> f64 {
    ring.windows(2).map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1]).sum()
}

/// Closed rings: the outline, then its holes.
type Area = Vec<Polyline>;

/// The parts of a feature that show in the view.
fn areas(f: &Feature, view: &View) -> Vec<Area> {
    let [x1, y1, x2, y2] = view.area;
    let (w, h) = (x2 - x1, y2 - y1);
    let mut rings: Vec<Polyline> = std::iter::once(&f.coords).chain(&f.inner_coords).map(|r| view.line(r)).collect();
    rings.iter_mut().for_each(|r| r.extend((r.first() != r.last()).then(|| r[0])));
    if rings[0].len() < 4 {
        return Vec::new();
    }
    rings.retain(|r| r.len() >= 4);
    // Outline one way round, holes the other: what is filled is always on the same side.
    rings.iter_mut().enumerate().filter(|(i, r)| (turning(r) > 0.0) != (*i == 0)).for_each(|(_, r)| r.reverse());
    let (mut whole, mut parts): (Vec<Polyline>, Vec<Polyline>) = Default::default();
    let mut around = within([x1, y1], &rings[0]);
    for (i, r) in rings.into_iter().enumerate() {
        if r.iter().all(|p| p[0] >= x1 && p[0] <= x2 && p[1] >= y1 && p[1] <= y2) {
            whole.push(r);
            continue;
        }
        let mut cut = optimize::clip(std::slice::from_ref(&r), view.area);
        // Where the ring starts is no place to cut it.
        if cut.len() > 1 && cut[0][0] == cut[cut.len() - 1][cut[cut.len() - 1].len() - 1] {
            let first = cut.remove(0);
            cut.last_mut().unwrap().extend(&first[1..]);
        }
        if cut.is_empty() && i > 0 && within([x1, y1], &r) {
            around = false;
        }
        parts.extend(cut);
    }
    // Close the parts along the edge of the page.
    let place = |p: Point| match p {
        [x, y] if y <= y1 => x - x1,
        [x, y] if x >= x2 => w + y - y1,
        [x, y] if y >= y2 => w + h + x2 - x,
        [_, y] => 2.0 * w + h + y2 - y,
    };
    let corners = [(w, [x2, y1]), (w + h, [x2, y2]), (2.0 * w + h, [x1, y2]), (2.0 * (w + h), [x1, y1])];
    let round = 2.0 * (w + h);
    let mut out: Vec<Area> = Vec::new();
    if parts.is_empty() && around {
        out.push(vec![vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]]);
    }
    while let Some(mut ring) = parts.pop() {
        loop {
            let from = place(ring[ring.len() - 1]);
            let ahead = |p: Point| (place(p) - from).rem_euclid(round);
            let next = (0..parts.len()).min_by(|a, b| ahead(parts[*a][0]).total_cmp(&ahead(parts[*b][0])));
            let next = next.filter(|i| ahead(parts[*i][0]) < ahead(ring[0]));
            let to = ahead(next.map_or(ring[0], |i| parts[i][0]));
            let passed = corners.iter().map(|c| ((c.0 - from).rem_euclid(round), c.1)).filter(|c| c.0 > 0.0 && c.0 < to);
            let mut passed: Vec<(f64, Point)> = passed.collect();
            passed.sort_by(|a, b| a.0.total_cmp(&b.0));
            ring.extend(passed.iter().map(|c| c.1));
            let Some(i) = next else { break };
            ring.extend(parts.swap_remove(i));
        }
        ring.push(ring[0]);
        ring.dedup();
        out.push(vec![ring]);
    }
    let mut whole = whole.into_iter();
    for r in whole.by_ref() {
        if turning(&r) > 0.0 {
            out.push(vec![r]);
        } else if let Some(a) = out.iter_mut().find(|a| within(r[0], &a[0])) {
            a.push(r);
        }
    }
    out
}

/// Parallel lines inside rings, starting at a corner of the box around them.
fn hatch(rings: &[Polyline], angle: f64, spacing: f64) -> Vec<Polyline> {
    let (s, c) = angle.to_radians().sin_cos();
    let b = rings[0].iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])]);
    let middle = [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
    // Along the lines and across them.
    let turned = |p: &Point| [(p[0] - middle[0]) * c + (p[1] - middle[1]) * s, (p[1] - middle[1]) * c - (p[0] - middle[0]) * s];
    let far = ((b[2] - b[0]) * s.abs() + (b[3] - b[1]) * c.abs()) / 2.0;
    let mut at: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    for w in rings.iter().flat_map(|r| r.windows(2)) {
        let (p, q) = (turned(&w[0]), turned(&w[1]));
        let (low, high) = (p[1].min(q[1]), p[1].max(q[1]));
        for i in ((low + far) / spacing).floor() as i64..=((high + far) / spacing).ceil() as i64 {
            let v = i as f64 * spacing - far;
            if (p[1] > v) != (q[1] > v) {
                at.entry(i).or_default().push(p[0] + (v - p[1]) / (q[1] - p[1]) * (q[0] - p[0]));
            }
        }
    }
    let mut out = Vec::new();
    for (i, mut hits) in at {
        let v = i as f64 * spacing - far;
        hits.sort_by(f64::total_cmp);
        out.extend(hits.chunks_exact(2).map(|l| l.iter().map(|u| [middle[0] + u * c - v * s, middle[1] + u * s + v * c]).collect::<Polyline>()));
    }
    out
}

/// A line that runs `by` mm beside another; left of it (seen with y up) when positive.
fn beside(line: &[Point], by: f64) -> Vec<Polyline> {
    let closed = line.len() > 3 && line[0] == line[line.len() - 1];
    let sides: Vec<[Point; 2]> = line.windows(2).map(|w| [w[0], w[1]]).filter(|w| w[0] != w[1]).collect();
    let normal = |s: &[Point; 2]| {
        let (dx, dy) = (s[1][0] - s[0][0], s[1][1] - s[0][1]);
        let l = dx.hypot(dy);
        [-dy / l * by, dx / l * by]
    };
    let mut raw: Polyline = Vec::new();
    for (i, s) in sides.iter().enumerate() {
        let n = normal(s);
        raw.extend(s.map(|p| [p[0] + n[0], p[1] + n[1]]));
        let Some(next) = sides.get(i + 1).or(sides.first().filter(|_| closed)) else { break };
        // Around the outside of a bend.
        let m = normal(next);
        let bend = (n[0] * m[1] - n[1] * m[0]).atan2(n[0] * m[0] + n[1] * m[1]);
        if bend * by < 0.0 {
            let steps = (bend.abs() / 0.2).ceil() as usize;
            raw.extend((1..steps).map(|k| {
                let (sin, cos) = (bend * k as f64 / steps as f64).sin_cos();
                [s[1][0] + n[0] * cos - n[1] * sin, s[1][1] + n[0] * sin + n[1] * cos]
            }));
        }
    }
    if closed && !raw.is_empty() {
        raw.push(raw[0]);
    }
    // Inside a bend the line crosses itself; what lies too close to the first line goes.
    let near = |p: Point| sides.iter().any(|[a, b]| {
        let d = [b[0] - a[0], b[1] - a[1]];
        let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
        (p[0] - a[0] - t * d[0]).hypot(p[1] - a[1] - t * d[1]) < by.abs() - 1e-3 - by.abs() * 0.006
    });
    let mut out: Vec<Polyline> = vec![Vec::new()];
    for i in 1..raw.len() {
        let (a, b) = (raw[i - 1], raw[i]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let mut cuts = vec![0.0, 1.0];
        for w in raw.windows(2) {
            let e = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
            let cross = d[0] * e[1] - d[1] * e[0];
            let f = [w[0][0] - a[0], w[0][1] - a[1]];
            let (t, u) = ((f[0] * e[1] - f[1] * e[0]) / cross, (f[0] * d[1] - f[1] * d[0]) / cross);
            if t > 0.0 && t < 1.0 && (0.0..=1.0).contains(&u) {
                cuts.push(t);
            }
        }
        cuts.sort_by(f64::total_cmp);
        for c in cuts.windows(2) {
            let at = |t: f64| [a[0] + t * d[0], a[1] + t * d[1]];
            let (p, q) = (at(c[0]), at(c[1]));
            if near(at((c[0] + c[1]) / 2.0)) {
                continue;
            }
            let line = out.last_mut().unwrap();
            if line.last().is_none_or(|e| (e[0] - p[0]).hypot(e[1] - p[1]) > 1e-6) {
                out.push(vec![p]);
            }
            out.last_mut().unwrap().push(q);
        }
    }
    out.retain(|l| l.len() > 1);
    out
}

struct Label {
    text: String,
    at: Point,
    rank: i32,
    kind: &'static str,
    size: f64,
}

fn labels(ctx: &Ctx, data: &Data, view: &View) -> Vec<Polyline> {
    let font = stroke_font("EMSReadability");
    let language = format!("name:{}", ctx.text("label_language", "").trim());
    let least = ctx.num("label_min_feature_mm", 8.0);
    let size = ctx.num("label_font_size_mm", 3.5);
    // The first name that there are letters for.
    let name = |f: &Feature| {
        let drawn = |n: &&str| !n.is_empty() && n.chars().all(|c| font.has(c) || font::cursive(c));
        [&language, "name", "name:en", "int_name"].iter().filter_map(|k| f.tags.get(*k)).map(|n| n.trim()).find(drawn).map(str::to_string)
    };
    let features = |kind: &str| data.features.get(kind).map(Vec::as_slice).unwrap_or_default();
    let clip = |f: &Feature| optimize::clip(&[view.line(&f.coords)], view.area);
    let mut all: Vec<Label> = Vec::new();
    for (kind, setting, rank) in [("water", "include_water_labels", 100), ("parks", "include_park_labels", 70), ("places", "include_place_labels", 80)] {
        for f in features(kind).iter().filter(|_| ctx.flag(setting, false)) {
            let Some(text) = name(f) else { continue };
            let island = f.tags.get("place").is_some_and(|p| p.starts_with("isl"));
            let rank = if island { 90 } else { rank };
            if kind == "places" && f.coords.len() == 1 {
                let [x, y] = view.put(f.coords[0]);
                if x > view.area[0] && x < view.area[2] && y > view.area[1] && y < view.area[3] {
                    all.push(Label { text, at: [x, y], rank, kind, size: 0.0 });
                }
                continue;
            }
            if !f.is_area {
                continue;
            }
            let area = |a: &Area| a.iter().map(|r| turning(r)).sum::<f64>().abs() / 2.0;
            let Some(best) = areas(f, view).into_iter().max_by(|a, b| area(a).total_cmp(&area(b))) else { continue };
            let size = area(&best).sqrt();
            if size >= least {
                all.extend(inside(&best).map(|at| Label { text, at, rank, kind, size }));
            }
        }
    }
    let along = |text: String, lines: Vec<Polyline>, rank: i32, kind: &'static str| {
        let l = lines.into_iter().max_by(|a, b| length(a).total_cmp(&length(b)))?;
        let mut left = length(&l) / 2.0;
        let w = l.windows(2).find(|w| {
            let part = length(w);
            let here = part >= left && part > 0.0;
            left -= if here { 0.0 } else { part };
            here
        })?;
        let t = left / length(w);
        Some(Label { text, at: [0, 1].map(|k| w[0][k] + t * (w[1][k] - w[0][k])), rank, kind, size: length(&l) })
    };
    if ctx.flag("include_waterway_labels", false) {
        all.extend(features("waterways").iter().filter(|f| !f.is_area).filter_map(|f| along(name(f)?, clip(f), 60, "waterways")));
    }
    if ctx.flag("include_road_labels", false) {
        let mut roads: BTreeMap<&str, Vec<&Feature>> = BTreeMap::new();
        for f in features("roads_major") {
            if let Some(n) = f.tags.get("name") {
                roads.entry(n.trim()).or_default().push(f);
            }
        }
        all.extend(roads.values().filter_map(|r| along(name(r[0])?, join(r.iter().flat_map(|f| clip(f)).collect()), 50, "roads")));
    }
    all.sort_by(|a, b| b.rank.cmp(&a.rank).then(b.size.total_cmp(&a.size)).then(a.text.cmp(&b.text)));
    // Tracing Arabic takes a while, so names are kept for the next time the map moves.
    type Written = Arc<(f64, Vec<Polyline>)>;
    static WRITTEN: LazyLock<Mutex<HashMap<String, Written>>> = LazyLock::new(Default::default);
    let mut written = WRITTEN.lock().unwrap();
    let mut new: Vec<&String> = all.iter().map(|l| &l.text).filter(|t| !written.contains_key(*t)).collect();
    new.sort();
    new.dedup();
    let new: Vec<_> = new.into_par_iter().map(|t| (t.clone(), Arc::new(line_strokes(font, t, 0.0, Dots::Rings)))).collect();
    written.extend(new);
    let pad = size * 0.25;
    let mut placed: Vec<([f64; 4], Label, Written)> = Vec::new();
    for l in all {
        let text = written[&l.text].clone();
        let width = text.0;
        let (w, h) = (width * size / 2.0 + pad, size / 2.0 + pad);
        let b = [l.at[0] - w, l.at[1] - h, l.at[0] + w, l.at[1] + h];
        let fits = b[0] >= view.area[0] && b[1] >= view.area[1] && b[2] <= view.area[2] && b[3] <= view.area[3];
        if fits && !placed.iter().any(|(o, ..)| b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]) {
            placed.push((b, l, text));
        }
    }
    placed.sort_by(|a, b| (a.1.kind, &a.1.text).cmp(&(b.1.kind, &b.1.text)));
    placed.iter().flat_map(|(_, l, text)| put(&text.1, [l.at[0] - text.0 * size / 2.0, l.at[1] + size / 2.0], size)).collect()
}

/// A point well inside: the middle of the widest part of a line half way up.
fn inside(rings: &Area) -> Option<Point> {
    let ys = || rings.iter().flatten().map(|p| p[1]);
    let (low, high) = (ys().fold(f64::MAX, f64::min), ys().fold(f64::MIN, f64::max));
    let half = (low + high) / 2.0;
    // Between corners, not through one.
    let y = (ys().filter(|y| *y <= half).fold(low, f64::max) + ys().filter(|y| *y > half).fold(high, f64::min)) / 2.0;
    let sides = rings.iter().flat_map(|r| r.windows(2)).filter(|w| (w[0][1] > y) != (w[1][1] > y));
    let mut hits: Vec<f64> = sides.map(|w| w[0][0] + (y - w[0][1]) / (w[1][1] - w[0][1]) * (w[1][0] - w[0][0])).collect();
    hits.sort_by(f64::total_cmp);
    let widest = hits.chunks_exact(2).max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))?;
    Some([(widest[0] + widest[1]) / 2.0, y])
}

/// Join lines where exactly two of them end.
fn join(mut lines: Vec<Polyline>) -> Vec<Polyline> {
    let ends = |l: &Polyline| [l[0], l[l.len() - 1]];
    let all: Vec<Point> = lines.iter().flat_map(ends).collect();
    let single = |p: Point| all.iter().filter(|q| **q == p).count() == 2;
    let mut out = Vec::new();
    while let Some(mut line) = lines.pop() {
        for _ in 0..2 {
            loop {
                let end = line[line.len() - 1];
                let Some(i) = lines.iter().position(|l| ends(l).contains(&end)).filter(|_| single(end)) else { break };
                let mut next = lines.swap_remove(i);
                if next[0] != end {
                    next.reverse();
                }
                line.extend(&next[1..]);
            }
            line.reverse();
        }
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn areas_are_cut_at_the_page_with_their_holes() {
        let view = View { middle: [0.0; 2], scale: 1.0, page: [0.0; 2], area: [0.0, 0.0, 10.0, 10.0] };
        // `put` undone, so that the numbers below are millimetres.
        let feature = |rings: &[&[Point]]| {
            let back = |p: &Point| [(2.0 * (-p[1]).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees(), p[0].to_degrees()];
            let mut rings: Vec<Vec<Point>> = rings.iter().map(|r| r.iter().map(back).collect()).collect();
            Feature { tags: BTreeMap::new(), coords: rings.remove(0), is_area: true, inner_coords: rings }
        };
        let size = |a: &[Area]| a.iter().flatten().map(|r| turning(r)).sum::<f64>().abs() / 2.0;
        let square = |a: f64, b: f64, c: f64, d: f64| [[a, b], [c, b], [c, d], [a, d], [a, b]];
        // A comb over the top edge leaves two teeth. One hole is inside, one on the left edge.
        let comb = [[1.0, -1.0], [9.0, -1.0], [9.0, 2.9], [6.0, 2.9], [6.0, -0.5], [4.0, -0.5], [4.0, 2.9], [1.0, 2.9], [1.0, -1.0]];
        let a = areas(&feature(&[&comb]), &view);
        assert_eq!(a.len(), 2);
        assert!((size(&a) - 17.4).abs() < 1e-3, "{a:?}");
        let around = areas(&feature(&[&square(-1.0, -1.0, 2.9, 2.9), &square(1.0, 1.0, 2.0, 2.0)]), &view);
        assert_eq!((around.len(), around[0].len()), (1, 2));
        assert!((size(&around) - 7.41).abs() < 1e-3);
        let small = View { area: [0.0, 0.0, 2.0, 2.0], ..view };
        let bitten = areas(&feature(&[&square(-1.0, -1.0, 2.9, 2.9), &square(-0.5, 0.5, 1.0, 1.0)]), &small);
        assert!(bitten.len() == 1 && (size(&bitten) - 3.5).abs() < 1e-3, "{bitten:?}");
        assert!(areas(&feature(&[&square(-1.0, -1.0, 2.9, 2.9), &square(-0.5, -0.5, 2.5, 2.5)]), &small).is_empty());
        assert_eq!(size(&areas(&feature(&[&square(-1.0, -1.0, 2.9, 2.9)]), &small)), 4.0);
        assert_eq!(inside(&bitten[0]).unwrap()[0], if inside(&bitten[0]).unwrap()[1] < 0.5 || inside(&bitten[0]).unwrap()[1] > 1.0 { 1.0 } else { 1.5 });
    }

    #[test]
    fn a_line_beside_keeps_its_distance() {
        let bend = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        for by in [1.0, -1.0] {
            let l = beside(&bend, by);
            assert_eq!(l.len(), 1, "{l:?}");
            let straight = length(&l[0]);
            // Shorter by two inside the bend; a quarter circle longer outside.
            assert!((straight - 18.0).abs() < 0.02 || (straight - 21.57).abs() < 0.02, "{straight}");
        }
    }
}
