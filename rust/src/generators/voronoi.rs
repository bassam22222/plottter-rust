//! Voronoi / Delaunay: scattered points drawn as cells, triangles or a tree.

use super::*;

type Rect = [f64; 4];

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let page = ctx.canvas.drawing_area();
    let (w, h) = (page[2] - page[0], page[3] - page[1]);
    let mut rng = Pcg64::new(ctx.int("random_seed", 42) as u64);
    let (dx, dy) = (page[0] + ctx.num("x_offset_mm", 0.0), page[1] + ctx.num("y_offset_mm", 0.0));
    let mut points: Vec<Point> = scatter(ctx, w, h, &mut rng).iter().map(|p| [p[0] + dx, p[1] + dy]).collect();
    ctx.report(0.1);

    let rounds = if points.len() < 4 { 0 } else { ctx.int("lloyd_iterations", 0) };
    for i in 0..rounds {
        if ctx.cancelled() {
            break;
        }
        ctx.report(0.1 + 0.8 * i as f64 / rounds as f64);
        points = even_out(&points, page);
    }

    let mode = ctx.text("render_mode", "Voronoi Edges");
    let mut out = Vec::new();
    if matches!(mode, "Voronoi Edges" | "Both" | "Voronoi + Centroids") && points.len() >= 4 {
        out.extend(cell_edges(&points, page).into_iter().filter_map(|e| on_page(e.line, page)));
    }
    if matches!(mode, "Delaunay Edges" | "Both") {
        out.extend(links(&points).into_iter().filter_map(|[a, b]| on_page([points[a], points[b]], page)));
    }
    if mode == "MST (Tree)" {
        out.extend(tree(&points).into_iter().filter_map(|[a, b]| on_page([points[a], points[b]], page)));
    }
    if mode == "Voronoi + Centroids" {
        let r = ctx.num("centroid_radius_mm", 0.5);
        let ring = |c: &Point| (0..=12).map(|k| (TAU * (k % 12) as f64 / 12.0).sin_cos()).map(|(s, co)| [c[0] + r * co, c[1] + r * s]).collect();
        out.extend(points.iter().map(ring));
    }
    Ok(out)
}

fn on_page([a, b]: [Point; 2], page: Rect) -> Option<Polyline> {
    clip(a, b, page).filter(|[a, b]| (a[0] - b[0]).hypot(a[1] - b[1]) > 1e-9).map(|l| l.to_vec())
}

// ---------------------------------------------------------------------------
// Scattering points over a `w` by `h` area, with the original's random draws
// ---------------------------------------------------------------------------

fn scatter(ctx: &Ctx, w: f64, h: f64, rng: &mut Pcg64) -> Vec<Point> {
    let n = ctx.int("num_points", 500).max(1) as usize;
    let method = ctx.text("seed_method", "Random");
    let gap = ctx.num("poisson_spacing_mm", 3.0).max(0.1);
    let grid = ctx.num("grid_spacing_mm", 5.0).max(0.1);
    let shake = ctx.num("grid_jitter", 0.5) * grid;
    let steps = |len: f64| (0..((len - grid / 2.0) / grid).ceil() as usize).map(move |i| grid / 2.0 + i as f64 * grid);
    let nodes: Vec<Point> = steps(h).flat_map(|y| steps(w).map(move |x| [x, y])).collect();

    if let Some(img) = ctx.image.filter(|_| ctx.flag("image_density", false)) {
        let img = img.adjusted(ctx.num("brightness", 0.0), ctx.num("contrast", 0.0), 0.0, ctx.flag("invert", false));
        let (iw, ih) = if w >= h { (512, ((512.0 / (w / h)) as usize).max(1)) } else { (((512.0 * (w / h)) as usize).max(1), 512) };
        let img = img.lanczos(iw, ih);
        let light = |[x, y]: Point| img.at(((x / w * iw as f64) as usize).min(iw - 1), ((y / h * ih as f64) as usize).min(ih - 1)) / 255.0;
        return match method {
            "Poisson Disk" => spaced_by_light(ctx, gap, w, h, rng, light),
            "Grid Jitter" => nodes
                .iter()
                .map(|p| [p[0] + rng.uniform(-shake, shake), p[1] + rng.uniform(-shake, shake)])
                .map(|p| [p[0].clamp(0.0, w), p[1].clamp(0.0, h)])
                .filter(|p| light(*p) * 255.0 <= 128.0)
                .collect(),
            _ => {
                let tries = (0..n * 20).map(|_| ([rng.uniform(0.0, w), rng.uniform(0.0, h)], rng.random()));
                tries.filter(|(p, chance)| *chance < 1.0 - light(*p)).map(|(p, _)| p).take(n).collect()
            }
        };
    }
    match method {
        "Poisson Disk" => spaced(ctx, gap, w, h, rng),
        "Grid Jitter" => {
            let [dx, dy] = [0; 2].map(|_| nodes.iter().map(|_| rng.uniform(-shake, shake)).collect::<Vec<f64>>());
            let moved = nodes.iter().zip(dx.iter().zip(&dy)).map(|(p, (dx, dy))| [p[0] + dx, p[1] + dy]);
            moved.filter(|p| (0.0..=w).contains(&p[0]) && (0.0..=h).contains(&p[1])).collect()
        }
        "Phyllotaxis" => {
            let golden = PI * (3.0 - 5f64.sqrt());
            let at = |i: usize| {
                let r = w.min(h) / 2.0 * (i as f64 / n as f64).sqrt();
                let (s, c) = (i as f64 * golden).sin_cos();
                [w / 2.0 + r * c, h / 2.0 + r * s]
            };
            (0..n).map(at).collect()
        }
        _ => (0..n).map(|_| [rng.random() * w, rng.random() * h]).collect(),
    }
}

/// SciPy's `PoissonDisk` on the unit square, stretched to the page.
fn spaced(ctx: &Ctx, gap: f64, w: f64, h: f64, rng: &mut Pcg64) -> Vec<Point> {
    let radius = gap / w.max(h);
    let mut rng = Pcg64::new(rng.below(1 << 31) as u64);
    let most = ((w * h / (PI * gap * gap)) as usize * 4).max(10);
    let cell = radius / 2f64.sqrt();
    let n = (1.0 / cell).ceil() as usize;
    // The original keeps earlier points in single precision.
    let mut taken = vec![[f32::NAN; 2]; n * n];
    let index = |p: Point| p.map(|v| ((v / cell) as usize).min(n - 1));
    let first = [rng.random(), rng.random()];
    let [i, j] = index(first);
    taken[i * n + j] = first.map(|v| v as f32);
    let (mut pool, mut out) = (vec![first], vec![first]);
    while !pool.is_empty() && out.len() < most && !ctx.cancelled() {
        let centre = pool.remove(rng.below(pool.len() as u32));
        let around: Vec<Point> = (0..30)
            .map(|_| {
                let v = [rng.normal(), rng.normal()];
                let sq = v[0] * v[0] + v[1] * v[1];
                let k = radius * 2.0 * (-(-sq / 2.0).exp_m1()).sqrt() / sq.sqrt();
                [centre[0] + v[0] * k, centre[1] + v[1] * k]
            })
            .collect();
        for p in around.into_iter().filter(|p| p.iter().all(|v| (0.0..=1.0).contains(v))) {
            let [i, j] = index(p);
            let near = (i.saturating_sub(2)..(i + 3).min(n)).flat_map(|a| (j.saturating_sub(2)..(j + 3).min(n)).map(move |b| a * n + b));
            let close = |q: [f32; 2]| (p[0] - q[0] as f64).powi(2) + (p[1] - q[1] as f64).powi(2) < radius * radius;
            if taken[i * n + j][0].is_nan() && !near.into_iter().any(|k| close(taken[k])) {
                taken[i * n + j] = p.map(|v| v as f32);
                pool.push(p);
                out.push(p);
                if out.len() >= most {
                    break;
                }
            }
        }
    }
    out.iter().map(|p| [p[0] * w, p[1] * h]).collect()
}

/// Bridson's method with a gap that shrinks to 30% where the picture is black.
fn spaced_by_light(ctx: &Ctx, gap: f64, w: f64, h: f64, rng: &mut Pcg64, light: impl Fn(Point) -> f64) -> Vec<Point> {
    let cell = gap * 0.3 / 2f64.sqrt();
    let (cols, rows) = ((w / cell).ceil() as usize, (h / cell).ceil() as usize);
    let mut taken: Vec<Option<Point>> = vec![None; cols * rows];
    let index = |p: Point| (((p[0] / cell) as usize).min(cols - 1), ((p[1] / cell) as usize).min(rows - 1));
    let room = |p: Point| gap * (0.3 + 0.7 * light(p));
    let first = [rng.uniform(0.0, w), rng.uniform(0.0, h)];
    let (x, y) = index(first);
    taken[y * cols + x] = Some(first);
    let (mut pool, mut out) = (vec![first], vec![first]);
    while !pool.is_empty() && !ctx.cancelled() {
        let at = rng.below(pool.len() as u32);
        let centre = pool[at];
        let reach = room(centre);
        let found = (0..30).find_map(|_| {
            let (s, c) = rng.uniform(0.0, TAU).sin_cos();
            let r = rng.uniform(reach, 2.0 * reach);
            let p = [centre[0] + r * c, centre[1] + r * s];
            if !(0.0..=w).contains(&p[0]) || !(0.0..=h).contains(&p[1]) {
                return None;
            }
            let (x, y) = index(p);
            let limit = room(p).powi(2);
            let near = (y.saturating_sub(2)..(y + 3).min(rows)).flat_map(|b| (x.saturating_sub(2)..(x + 3).min(cols)).map(move |a| b * cols + a));
            let close = |q: Point| (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) < limit;
            (!near.into_iter().any(|k| taken[k].is_some_and(close))).then_some(p)
        });
        match found {
            Some(p) => {
                let (x, y) = index(p);
                taken[y * cols + x] = Some(p);
                pool.push(p);
                out.push(p);
            }
            None => {
                pool.remove(at);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

fn triangulate(points: &[Point]) -> delaunator::Triangulation {
    delaunator::triangulate(&points.iter().map(|p| delaunator::Point { x: p[0], y: p[1] }).collect::<Vec<_>>())
}

/// The border between the cells of points `a` and `b`; indices past the end are mirror images.
struct Edge {
    line: [Point; 2],
    a: usize,
    b: usize,
}

/// Cell borders. The points are mirrored at all four sides of the page, so that the cells of
/// the real ones end exactly there.
fn cell_edges(points: &[Point], [x1, y1, x2, y2]: Rect) -> Vec<Edge> {
    let n = points.len();
    let mut all = points.to_vec();
    all.extend(points.iter().map(|p| [2.0 * x1 - p[0], p[1]]));
    all.extend(points.iter().map(|p| [2.0 * x2 - p[0], p[1]]));
    all.extend(points.iter().map(|p| [p[0], 2.0 * y1 - p[1]]));
    all.extend(points.iter().map(|p| [p[0], 2.0 * y2 - p[1]]));
    let t = triangulate(&all);
    // Rounding must not push the page border itself off the page.
    let snap = |v: f64, sides: [f64; 2]| sides.into_iter().find(|s| (v - s).abs() < 1e-7).unwrap_or(v);
    let centres: Vec<Point> = t
        .triangles
        .par_chunks_exact(3)
        .map(|c| {
            let (a, b, c) = (all[c[0]], all[c[1]], all[c[2]]);
            let (bx, by, cx, cy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
            let (bb, cc, d) = (bx * bx + by * by, cx * cx + cy * cy, 2.0 * (bx * cy - by * cx));
            [snap(a[0] + (cy * bb - by * cc) / d, [x1, x2]), snap(a[1] + (bx * cc - cx * bb) / d, [y1, y2])]
        })
        .collect();
    let edge = |(e, &twin): (usize, &usize)| {
        if twin == delaunator::EMPTY || twin < e {
            return None;
        }
        let (a, b) = (t.triangles[e], t.triangles[twin]);
        (a < n || b < n).then(|| Edge { line: [centres[e / 3], centres[twin / 3]], a, b })
    };
    t.halfedges.iter().enumerate().filter_map(edge).collect()
}

/// One round of Lloyd relaxation: every point moves to the middle of its cell.
fn even_out(points: &[Point], page: Rect) -> Vec<Point> {
    let mut sums = vec![[0f64; 3]; points.len()];
    for e in cell_edges(points, page) {
        for i in [e.a, e.b].into_iter().filter(|i| *i < points.len()) {
            // The cell is a fan of triangles from its point to each border.
            let (p, [a, b]) = (points[i], e.line);
            let area = ((a[0] - p[0]) * (b[1] - p[1]) - (b[0] - p[0]) * (a[1] - p[1])).abs();
            let s = &mut sums[i];
            *s = [s[0] + area * (p[0] + a[0] + b[0]) / 3.0, s[1] + area * (p[1] + a[1] + b[1]) / 3.0, s[2] + area];
        }
    }
    let middle = |(p, s): (&Point, [f64; 3])| {
        if s[2] < 1e-12 { *p } else { [(s[0] / s[2]).clamp(page[0], page[2]), (s[1] / s[2]).clamp(page[1], page[3])] }
    };
    points.iter().zip(sums).map(middle).collect()
}

/// Delaunay edges as pairs of point indices.
fn links(points: &[Point]) -> Vec<[usize; 2]> {
    let t = triangulate(points);
    let next = |e: usize| if e % 3 == 2 { e - 2 } else { e + 1 };
    let once = t.halfedges.iter().enumerate().filter(|(e, twin)| **twin == delaunator::EMPTY || e < twin);
    once.map(|(e, _)| [t.triangles[e], t.triangles[next(e)]]).collect()
}

/// The shortest set of links that joins every point (Kruskal).
fn tree(points: &[Point]) -> Vec<[usize; 2]> {
    let length = |l: &[usize; 2]| (points[l[0]][0] - points[l[1]][0]).hypot(points[l[0]][1] - points[l[1]][1]);
    let mut links = if points.len() == 2 { vec![[0, 1]] } else { links(points) };
    links.sort_by(|a, b| length(a).total_cmp(&length(b)));
    let mut group: Vec<usize> = (0..points.len()).collect();
    let root = |group: &mut [usize], mut i: usize| {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    };
    links.retain(|l| {
        let (a, b) = (root(&mut group, l[0]), root(&mut group, l[1]));
        group[a] = b;
        a != b
    });
    links
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_fill_the_page_and_the_tree_joins_everything() {
        let mut rng = Pcg64::new(1);
        let page = [10.0, 10.0, 200.0, 287.0];
        let points: Vec<Point> = (0..300).map(|_| [rng.uniform(10.0, 200.0), rng.uniform(10.0, 287.0)]).collect();
        let edges = cell_edges(&points, page);
        let border: f64 = edges
            .iter()
            .filter(|e| (0..2).any(|k| e.line[0][k] == e.line[1][k] && [page[k], page[k + 2]].contains(&e.line[0][k])))
            .map(|e| (e.line[0][0] - e.line[1][0]).hypot(e.line[0][1] - e.line[1][1]))
            .sum();
        assert!((border - 934.0).abs() < 1e-6, "{border}");
        assert_eq!(tree(&points).len(), 299);
        assert!(even_out(&points, page).iter().all(|p| p[0] > 10.0 && p[0] < 200.0 && p[1] > 10.0 && p[1] < 287.0));
    }
}
