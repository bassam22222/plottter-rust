//! Mosaic Hatching: split the image into cells and hatch each one by its brightness.

use std::collections::{HashMap, HashSet, VecDeque};

use super::*;

struct Cell {
    verts: Polyline,
    brightness: f64,
}

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let grey = ctx.source()?;
    let view = View { grey: &grey, f: ctx.frame(&grey) };
    let size = ctx.num("cell_size_mm", 5.0).max(0.1);
    let cells = match ctx.text("mesh_type", "Triangles") {
        "Rectangles" => rectangles(&view, size),
        "Hexagons" => hexagons(&view, size),
        "Quadtree" => {
            let mut out = Vec::new();
            let f = view.f;
            quadtree(&view, [f.x1, f.y1, f.x2, f.y2], ctx.int("quadtree_depth", 4), &mut out);
            out
        }
        "Superpixels" => superpixels(ctx, &view),
        mesh => {
            let seeds = seeds(ctx, &view);
            if mesh == "Voronoi" { voronoi(&view, &seeds) } else { triangles(&view, &seeds) }
        }
    };
    ctx.report(0.5);

    let (min, max) = (ctx.num("min_density", 0.0), ctx.num("max_density", 6.0));
    let fixed = ctx.num("fixed_angle_deg", 45.0);
    let turn = match ctx.text("angle_mode", "Edge Flow") {
        "Fixed" => None,
        "Edge Flow" => Some(90.0),
        _ => Some(0.0),
    };
    let gradient = turn.map(|_| grey.sobel(5));
    let cross = ctx.flag("cross_hatch", false).then(|| ctx.num("cross_hatch_threshold", 0.3));
    let mut out: Vec<Polyline> = cells
        .par_iter()
        .flat_map_iter(|cell| {
            let level = cell.brightness.round_ties_even().clamp(0.0, 255.0) / 255.0;
            let density = min + (1.0 - level) * (max - min);
            let mut lines = Vec::new();
            if density <= 0.0 || area(&cell.verts).abs() < 1e-6 || ctx.cancelled() {
                return lines;
            }
            let angle = match (&gradient, turn) {
                (Some((gx, gy)), Some(turn)) => {
                    let n = cell.verts.len() as f64;
                    let sum = cell.verts.iter().fold([0.0; 2], |s, p| [s[0] + p[0], s[1] + p[1]]);
                    let (px, py) = view.pixel(sum[0] / n, sum[1] / n);
                    let (px, py) = (px.clamp(0.0, view.f.iw - 1.0) as usize, py.clamp(0.0, view.f.ih - 1.0) as usize);
                    gy.at(px, py).atan2(gx.at(px, py)).to_degrees() + turn
                }
                _ => fixed,
            };
            hatch(&[&cell.verts], 1.0 / density, angle, &mut lines);
            if cross.is_some_and(|limit| level < limit) {
                hatch(&[&cell.verts], 1.0 / density, angle + 90.0, &mut lines);
            }
            lines
        })
        .collect();

    if ctx.flag("draw_edges", false) {
        let key = |p: Point| p.map(|v| (v * 1e4).round_ties_even() as i64);
        let mut seen = HashSet::new();
        for c in &cells {
            for (i, &a) in c.verts.iter().enumerate() {
                let b = c.verts[(i + 1) % c.verts.len()];
                let (ka, kb) = (key(a), key(b));
                if seen.insert((ka.min(kb), ka.max(kb))) {
                    out.push(vec![a, b]);
                }
            }
        }
    }
    Ok(ctx.offset(out))
}

struct View<'a> {
    grey: &'a Raster,
    f: Frame,
}

impl View<'_> {
    /// This generator maps the page onto pixel centres (0..=size-1).
    fn pixel(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.f.x1) / self.f.w * (self.f.iw - 1.0), (y - self.f.y1) / self.f.h * (self.f.ih - 1.0))
    }
    fn sample(&self, x: f64, y: f64) -> f64 {
        let (px, py) = self.pixel(x, y);
        self.grey.sample(px, py)
    }
}

/// Signed area (positive when x→y is the turning direction).
pub fn area(p: &[Point]) -> f64 {
    (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum::<f64>() / 2.0
}

fn centroid(p: &[Point]) -> Point {
    // Relative to the first vertex, to stay accurate for small cells far from the origin.
    let o = p[0];
    let (mut a, mut c) = (0.0, [0.0; 2]);
    for i in 1..p.len() - 1 {
        let (u, v) = ([p[i][0] - o[0], p[i][1] - o[1]], [p[i + 1][0] - o[0], p[i + 1][1] - o[1]]);
        let k = u[0] * v[1] - v[0] * u[1];
        a += k;
        c = [c[0] + k * (u[0] + v[0]), c[1] + k * (u[1] + v[1])];
    }
    [o[0] + c[0] / (3.0 * a), o[1] + c[1] / (3.0 * a)]
}

/// Keep the part of a convex polygon where `side(p) >= 0` (`side` must be linear).
fn clip(poly: &[Point], side: impl Fn(Point) -> f64) -> Polyline {
    let mut out = Vec::with_capacity(poly.len() + 1);
    for (i, &a) in poly.iter().enumerate() {
        let b = poly[(i + 1) % poly.len()];
        let (da, db) = (side(a), side(b));
        if da >= 0.0 {
            out.push(a);
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let t = da / (da - db);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
    }
    out
}

/// Parallel lines `spacing` apart clipped to a polygon, starting at its lowest side.
/// Further rings cut holes.
pub fn hatch(rings: &[&[Point]], spacing: f64, angle: f64, out: &mut Vec<Polyline>) {
    let (sin, cos) = angle.to_radians().sin_cos();
    // Rotated frame: `u` runs along the lines, `v` across them.
    let turn = |p: &Point| [p[0] * cos + p[1] * sin, p[1] * cos - p[0] * sin];
    let sides: Vec<(Point, Point)> =
        rings.iter().flat_map(|r| r.iter().zip(r.iter().cycle().skip(1))).map(|(a, b)| (turn(a), turn(b))).collect();
    let (lo, hi) = sides.iter().map(|s| s.0).fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p[1]), b.max(p[1])));
    let mut hits = Vec::new();
    let mut v = lo;
    while v <= hi {
        hits.clear();
        for (a, b) in &sides {
            if (a[1] <= v) != (b[1] <= v) {
                hits.push(a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
            } else if v == hi && a[1] == v && b[1] == v {
                hits.extend([a[0], b[0]]);
            }
        }
        hits.sort_unstable_by(f64::total_cmp);
        for h in hits.chunks_exact(2).filter(|h| h[1] - h[0] > 1e-9) {
            out.push(h.iter().map(|u| [u * cos - v * sin, u * sin + v * cos]).collect());
        }
        v += spacing;
    }
}

/// Image corners plus random points that crowd around edges.
fn seeds(ctx: &Ctx, view: &View) -> Vec<Point> {
    let f = view.f;
    let count = ctx.int("num_points", 1000).max(0) as usize;
    let edge_weight = ctx.num("edge_weight", 0.7) as f32;
    let mut weights = view.grey.canny(50.0, 150.0).blur(3.0).map(|e| 1.0 - edge_weight + edge_weight * (e / 255.0));
    if weights.max() <= 0.0 {
        // Edges only, but the image has none: spread evenly (the original never returns here).
        weights = weights.map(|_| 1.0);
    }
    let mut rng = Pcg64::new(ctx.int("random_seed", 42) as u64);
    let mut out = vec![[f.x1, f.y1], [f.x2, f.y1], [f.x1, f.y2], [f.x2, f.y2]];
    let batch = (count * 4).max(1000);
    while out.len() < count + 4 && !ctx.cancelled() {
        let mut draw = |lo, hi| -> Vec<f64> { (0..batch).map(|_| rng.uniform(lo, hi)).collect() };
        let (xs, ys, us) = (draw(f.x1, f.x2), draw(f.y1, f.y2), draw(0.0, 1.0));
        let hits = (0..batch).filter(|&i| {
            let (px, py) = view.pixel(xs[i], ys[i]);
            us[i] <= weights.at(px as usize, py as usize)
        });
        let room = count + 4 - out.len();
        out.extend(hits.take(room).map(|i| [xs[i], ys[i]]));
    }
    out
}

fn delaunay(seeds: &[Point]) -> Vec<usize> {
    let pts: Vec<_> = seeds.iter().map(|p| delaunator::Point { x: p[0], y: p[1] }).collect();
    delaunator::triangulate(&pts).triangles
}

fn triangles(view: &View, seeds: &[Point]) -> Vec<Cell> {
    delaunay(seeds)
        .chunks_exact(3)
        .map(|t| {
            let v = [seeds[t[0]], seeds[t[1]], seeds[t[2]]];
            let brightness = view.sample((v[0][0] + v[1][0] + v[2][0]) / 3.0, (v[0][1] + v[1][1] + v[2][1]) / 3.0);
            Cell { verts: v.to_vec(), brightness }
        })
        .collect()
}

/// Cut the page rectangle by the bisector with each Delaunay neighbour.
fn voronoi(view: &View, seeds: &[Point]) -> Vec<Cell> {
    let mut near = vec![Vec::new(); seeds.len()];
    for t in delaunay(seeds).chunks_exact(3) {
        for k in 0..3 {
            near[t[k]].extend([t[(k + 1) % 3], t[(k + 2) % 3]]);
        }
    }
    let f = view.f;
    seeds
        .par_iter()
        .zip(near)
        .filter_map(|(&s, mut near)| {
            near.sort_unstable();
            near.dedup();
            let mut verts = vec![[f.x1, f.y1], [f.x2, f.y1], [f.x2, f.y2], [f.x1, f.y2]];
            for q in near.into_iter().map(|i| seeds[i]) {
                let (mid, d) = ([(s[0] + q[0]) / 2.0, (s[1] + q[1]) / 2.0], [s[0] - q[0], s[1] - q[1]]);
                verts = clip(&verts, |p| (p[0] - mid[0]) * d[0] + (p[1] - mid[1]) * d[1]);
            }
            if verts.len() < 3 || area(&verts).abs() < 1e-9 {
                return None;
            }
            let c = centroid(&verts);
            Some(Cell { brightness: view.sample(c[0], c[1]), verts })
        })
        .collect()
}

fn rect_cell(view: &View, [x1, y1, x2, y2]: [f64; 4]) -> Cell {
    let brightness = view.sample((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    Cell { verts: vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2]], brightness }
}

fn rectangles(view: &View, size: f64) -> Vec<Cell> {
    let f = view.f;
    let mut out = Vec::new();
    let mut y = f.y1;
    while y < f.y2 {
        let mut x = f.x1;
        while x < f.x2 {
            out.push(rect_cell(view, [x, y, (x + size).min(f.x2), (y + size).min(f.y2)]));
            x += size;
        }
        y += size;
    }
    out
}

fn hexagons(view: &View, size: f64) -> Vec<Cell> {
    let f = view.f;
    let r = size / 2.0;
    let (dx, dy) = (3f64.sqrt() * r, 1.5 * r);
    let (cols, rows) = ((f.w / dx).ceil() as i64 + 3, (f.h / dy).ceil() as i64 + 3);
    let mut out = Vec::new();
    for row in -1..=rows {
        for col in -1..=cols {
            let cx = f.x1 + col as f64 * dx + if row % 2 != 0 { dx / 2.0 } else { 0.0 };
            let cy = f.y1 + row as f64 * dy;
            let mut verts: Polyline = (0..6)
                .map(|i| (30.0 + 60.0 * i as f64).to_radians().sin_cos())
                .map(|(s, c)| [cx + r * c, cy + r * s])
                .collect();
            verts = clip(&verts, |p| p[0] - f.x1);
            verts = clip(&verts, |p| f.x2 - p[0]);
            verts = clip(&verts, |p| p[1] - f.y1);
            verts = clip(&verts, |p| f.y2 - p[1]);
            if verts.len() >= 3 && area(&verts).abs() >= 1e-6 {
                out.push(Cell { verts, brightness: view.sample(cx.clamp(f.x1, f.x2), cy.clamp(f.y1, f.y2)) });
            }
        }
    }
    out
}

/// Split while the nine sample points of a square differ by more than 30 grey levels.
fn quadtree(view: &View, r: [f64; 4], depth: i64, out: &mut Vec<Cell>) {
    let [x1, y1, x2, y2] = r;
    let (xm, ym) = ((x1 + x2) * 0.5, (y1 + y2) * 0.5);
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for y in [y1, ym, y2] {
        for x in [x1, xm, x2] {
            let v = view.sample(x, y);
            (lo, hi) = (lo.min(v), hi.max(v));
        }
    }
    if hi - lo > 30.0 && depth > 0 {
        for q in [[x1, y1, xm, ym], [xm, y1, x2, ym], [x1, ym, xm, y2], [xm, ym, x2, y2]] {
            quadtree(view, q, depth - 1, out);
        }
    } else {
        out.push(rect_cell(view, r));
    }
}

// ---------------------------------------------------------------------------
// Superpixels
// ---------------------------------------------------------------------------

fn superpixels(ctx: &Ctx, view: &View) -> Vec<Cell> {
    let (w, h, f) = (view.grey.w, view.grey.h, view.f);
    let labels = slic(ctx, view.grey, ctx.int("num_segments", 200).max(1) as usize, ctx.num("compactness", 10.0).max(1e-3));
    // Per label: first pixel in reading order, pixel count, coordinate sums.
    let mut stats: HashMap<u32, (usize, f64, f64, f64)> = HashMap::new();
    for (i, l) in labels.iter().enumerate() {
        let s = stats.entry(*l).or_insert((i, 0.0, 0.0, 0.0));
        *s = (s.0, s.1 + 1.0, s.2 + (i % w) as f64, s.3 + (i / w) as f64);
    }
    let mut stats: Vec<_> = stats.into_iter().collect();
    stats.sort_unstable_by_key(|s| s.0);
    stats
        .into_iter()
        .filter_map(|(label, (first, n, sx, sy))| {
            let outline = outline(&labels, w, h, label, first);
            if outline.len() < 3 || area(&outline).abs() < 1.0 {
                return None;
            }
            let (kx, ky) = (f.w / (f.iw - 1.0), f.h / (f.ih - 1.0));
            Some(Cell {
                verts: outline.iter().map(|p| [f.x1 + p[0] * kx, f.y1 + p[1] * ky]).collect(),
                brightness: view.grey.sample(sx / n, sy / n),
            })
        })
        .collect()
}

/// SLIC as in scikit-image: k-means on (position, tone) around a regular grid of centres.
fn slic(ctx: &Ctx, grey: &Raster, segments: usize, compactness: f64) -> Vec<u32> {
    let (w, h) = (grey.w, grey.h);
    let (lo, hi) = grey.data.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let tone = grey.map(|v| ((v - lo) / (hi - lo).max(1.0)) / compactness as f32);
    let raw = ((w * h) as f64 / segments as f64).sqrt().max(1.0);
    let step = raw.round_ties_even() as usize;
    let grid = |n: usize| ((raw / 2.0) as usize..n).step_by(step);
    let mut centres: Vec<[f64; 3]> = grid(h).flat_map(|y| grid(w).map(move |x| [x as f64, y as f64, 0.0])).collect();
    if centres.is_empty() {
        centres.push([w as f64 / 2.0, h as f64 / 2.0, 0.0]);
    }
    centres.iter_mut().for_each(|c| c[2] = tone.at(c[0] as usize, c[1] as usize));
    let near = 1.0 / (step * step) as f64;
    let reach = 2.0 * step as f64;
    let mut labels = vec![0u32; w * h];
    for _ in 0..10 {
        let mut by_row = vec![Vec::new(); h];
        for (k, c) in centres.iter().enumerate() {
            let rows = (c[1] - reach).max(0.0) as usize..((c[1] + reach + 1.0) as usize).min(h);
            rows.for_each(|y| by_row[y].push(k));
        }
        let changed = labels
            .par_chunks_mut(w)
            .zip(by_row)
            .enumerate()
            .map_init(Vec::new, |best, (y, (row, ks))| {
                best.clear();
                best.resize(w, (f64::MAX, u32::MAX));
                for k in ks {
                    let c = centres[k];
                    let dy = (c[1] - y as f64).powi(2);
                    for x in (c[0] - reach).max(0.0) as usize..((c[0] + reach + 1.0) as usize).min(w) {
                        let d = (dy + (c[0] - x as f64).powi(2)) * near + (tone.at(x, y) - c[2]).powi(2);
                        if d < best[x].0 {
                            best[x] = (d, k as u32);
                        }
                    }
                }
                let mut changed = false;
                for (l, (_, k)) in row.iter_mut().zip(best) {
                    if *k != u32::MAX && *l != *k {
                        *l = *k;
                        changed = true;
                    }
                }
                changed
            })
            .reduce(|| false, |a, b| a | b);
        if !changed || ctx.cancelled() {
            break;
        }
        let mut sums = vec![[0.0; 4]; centres.len()];
        for (i, l) in labels.iter().enumerate() {
            let s = &mut sums[*l as usize];
            let add = [(i % w) as f64, (i / w) as f64, tone.data[i] as f64, 1.0];
            (0..4).for_each(|k| s[k] += add[k]);
        }
        for (c, s) in centres.iter_mut().zip(sums).filter(|(_, s)| s[3] > 0.0) {
            *c = [s[0] / s[3], s[1] / s[3], s[2] / s[3]];
        }
    }
    connect(&labels, w, h, w * h / centres.len())
}

/// Give every connected piece its own label; pieces under half the usual size join a neighbour.
fn connect(labels: &[u32], w: usize, h: usize, size: usize) -> Vec<u32> {
    let mut out = vec![u32::MAX; labels.len()];
    let mut next = 0;
    let mut queue = VecDeque::new();
    let mut piece = Vec::new();
    for start in 0..labels.len() {
        if out[start] != u32::MAX {
            continue;
        }
        let mut neighbour = None;
        out[start] = next;
        queue.push_back(start);
        piece.clear();
        while let Some(i) = queue.pop_front() {
            piece.push(i);
            let (x, y) = (i % w, i / w);
            let around = [(x + 1 < w).then(|| i + 1), (x > 0).then(|| i.wrapping_sub(1)), (y + 1 < h).then(|| i + w), (y > 0).then(|| i.wrapping_sub(w))];
            for j in around.into_iter().flatten() {
                if out[j] == u32::MAX && labels[j] == labels[start] {
                    out[j] = next;
                    queue.push_back(j);
                } else if out[j] != u32::MAX && out[j] != next {
                    neighbour = Some(out[j]);
                }
            }
        }
        match neighbour {
            Some(n) if piece.len() < size / 2 => piece.iter().for_each(|i| out[*i] = n),
            _ => next += 1,
        }
    }
    out
}

/// Outer boundary through pixel centres with straight runs merged (`cv2.findContours`).
fn outline(labels: &[u32], w: usize, h: usize, label: u32, first: usize) -> Polyline {
    // Clockwise on screen, starting east.
    const DIR: [(isize, isize); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
    let start = ((first % w) as isize, (first / w) as isize);
    let inside = |(x, y): (isize, isize)| x >= 0 && y >= 0 && x < w as isize && y < h as isize && labels[y as usize * w + x as usize] == label;
    let walk = |p: (isize, isize), from: usize| {
        (0..8).map(|k| (from + k) % 8).map(|d| (d, (p.0 + DIR[d].0, p.1 + DIR[d].1))).find(|(_, q)| inside(*q))
    };
    let Some(first_move) = walk(start, 0) else { return Vec::new() };
    let mut out = Vec::new();
    let (mut p, mut mv, mut last) = (start, first_move, usize::MAX);
    loop {
        if mv.0 != last {
            out.push([p.0 as f64, p.1 as f64]);
        }
        last = mv.0;
        p = mv.1;
        // Resume the clockwise search just past the pixel we came from.
        mv = walk(p, (last + 7 - last % 2) % 8).expect("the previous pixel is inside");
        if p == start && mv == first_move {
            return out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hatched(poly: &[Point], angle: f64) -> Vec<Polyline> {
        let mut out = Vec::new();
        hatch(&[poly], 1.0, angle, &mut out);
        out
    }

    #[test]
    fn hatch_covers_a_square_including_both_edges() {
        let square = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
        let lines = hatched(&square, 0.0);
        assert_eq!(lines.len(), 5);
        assert!(lines.iter().enumerate().all(|(i, l)| *l == vec![[0.0, i as f64], [4.0, i as f64]]));
    }

    #[test]
    fn hatch_skips_the_notch_of_a_concave_cell() {
        let u = [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [4.0, 4.0], [4.0, 1.5], [2.0, 1.5], [2.0, 4.0], [0.0, 4.0]];
        let lines = hatched(&u, 0.0);
        assert_eq!(lines.iter().filter(|l| l[0][1] == 2.0).count(), 2);
    }

    #[test]
    fn outline_traces_a_block_and_a_thin_tail() {
        let (w, h) = (7, 5);
        let on = |x: usize, y: usize| (1..4).contains(&x) && (1..4).contains(&y) || y == 2 && x == 4;
        let labels: Vec<u32> = (0..w * h).map(|i| on(i % w, i / w) as u32).collect();
        let o = outline(&labels, w, h, 1, w + 1);
        assert_eq!(o, vec![[1.0, 1.0], [3.0, 1.0], [4.0, 2.0], [3.0, 3.0], [1.0, 3.0]]);
    }
}
