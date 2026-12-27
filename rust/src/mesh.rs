//! Triangle meshes: reading STL and OBJ files, slicing them, and finding what a ray hits.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub type Vec3 = [f64; 3];

/// Nearer than this a hit is the ray's own start.
pub const EPSILON: f64 = 1e-8;

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: Vec3, k: f64) -> Vec3 {
    a.map(|v| v * k)
}
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn length(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}
/// The same direction with length 1; zero stays zero.
pub fn unit(a: Vec3) -> Vec3 {
    let l = length(a);
    if l == 0.0 { a } else { a.map(|v| v / l) }
}
/// Smallest and largest coordinates.
pub fn bounds(points: impl IntoIterator<Item = Vec3>) -> [Vec3; 2] {
    points.into_iter().fold([[f64::MAX; 3], [f64::MIN; 3]], |[a, b], p| {
        [[0, 1, 2].map(|k| a[k].min(p[k])), [0, 1, 2].map(|k| b[k].max(p[k]))]
    })
}

/// Triangles arranged so that a ray tests only the few near it.
pub struct Triangles {
    /// First corner, two edges from there, and the normal.
    all: Vec<[Vec3; 4]>,
    nodes: Vec<Node>,
    /// Only the front of each triangle hides things.
    front_only: bool,
}

struct Node {
    bounds: [Vec3; 2],
    /// Where the triangles start and how many; for a branch, the second child and 0.
    at: usize,
    count: usize,
}

impl Triangles {
    pub fn new(faces: impl IntoIterator<Item = [Vec3; 3]>, front_only: bool) -> Self {
        let make = |[a, b, c]: [Vec3; 3]| {
            let (e1, e2) = (sub(b, a), sub(c, a));
            let n = cross(e1, e2);
            let l = length(n);
            [a, e1, e2, if l < EPSILON { n } else { mul(n, 1.0 / l) }]
        };
        let mut t = Self { all: faces.into_iter().map(make).collect(), nodes: Vec::new(), front_only };
        if !t.all.is_empty() {
            t.split(0, t.all.len());
        }
        t
    }

    pub fn faces(&self) -> impl Iterator<Item = [Vec3; 3]> {
        self.all.iter().map(|t| [t[0], add(t[0], t[1]), add(t[0], t[2])])
    }

    fn split(&mut self, from: usize, to: usize) {
        let part = &mut self.all[from..to];
        let bounds = bounds(part.iter().flat_map(|t| [t[0], add(t[0], t[1]), add(t[0], t[2])]));
        let id = self.nodes.len();
        if part.len() <= 8 {
            self.nodes.push(Node { bounds, at: from, count: part.len() });
            return;
        }
        let size = sub(bounds[1], bounds[0]);
        let axis = (0..3).fold(0, |m, k| if size[k] > size[m] { k } else { m });
        let middle = |t: &[Vec3; 4]| 3.0 * t[0][axis] + t[1][axis] + t[2][axis];
        let half = part.len() / 2;
        part.select_nth_unstable_by(half, |a, b| middle(a).total_cmp(&middle(b)));
        self.nodes.push(Node { bounds, at: 0, count: 0 });
        self.split(from, from + half);
        self.nodes[id].at = self.nodes.len();
        self.split(from + half, to);
    }

    /// Whether anything lies on the ray before `most`.
    pub fn block(&self, from: Vec3, dir: Vec3, most: f64) -> bool {
        let inverse = dir.map(inverse);
        let mut stack = vec![0];
        while let Some(i) = stack.pop() {
            let Some(node) = self.nodes.get(i) else { continue };
            if box_range(node.bounds, from, inverse).is_none_or(|r| r[0] >= most) {
                continue;
            }
            if node.count == 0 {
                stack.extend([node.at, i + 1]);
                continue;
            }
            for [a, e1, e2, n] in &self.all[node.at..node.at + node.count] {
                if self.front_only && dot(*n, dir) > 0.0 {
                    continue;
                }
                // Moeller-Trumbore.
                let h = cross(dir, *e2);
                let det = dot(*e1, h);
                if det.abs() < EPSILON {
                    continue;
                }
                let s = sub(from, *a);
                let u = dot(s, h) / det;
                let q = cross(s, *e1);
                let v = dot(dir, q) / det;
                let t = dot(*e2, q) / det;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > EPSILON && t < most {
                    return true;
                }
            }
        }
        false
    }
}

/// 1 / d that stays finite, for `box_range`.
pub fn inverse(d: f64) -> f64 {
    if d.abs() < EPSILON { 1e300 } else { 1.0 / d }
}

/// Where a ray enters and leaves a box, if it does.
pub fn box_range([low, high]: [Vec3; 2], from: Vec3, inverse: Vec3) -> Option<[f64; 2]> {
    let (mut enter, mut leave) = (f64::MIN, f64::MAX);
    for k in 0..3 {
        let (a, b) = ((low[k] - from[k]) * inverse[k], (high[k] - from[k]) * inverse[k]);
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
    }
    (leave >= enter && leave >= 0.0).then_some([enter, leave])
}

pub struct Mesh {
    pub points: Vec<Vec3>,
    pub faces: Vec<[usize; 3]>,
    pub triangles: Triangles,
}

impl Mesh {
    /// Read a mesh, thinned out to about `keep` of its faces. The last few are remembered.
    pub fn load(path: &Path, keep: f64) -> Result<Arc<Self>, String> {
        type Key = (PathBuf, Option<SystemTime>, u64);
        static RECENT: Mutex<Vec<(Key, Arc<Mesh>)>> = Mutex::new(Vec::new());
        let key = (path.to_path_buf(), path.metadata().and_then(|m| m.modified()).ok(), keep.to_bits());
        if let Some((_, mesh)) = RECENT.lock().unwrap().iter().find(|r| r.0 == key) {
            return Ok(mesh.clone());
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let mut bytes = Vec::new();
        crate::model::open_file(path)
            .and_then(|mut f| f.read_to_end(&mut bytes).map_err(|e| e.to_string()))
            .map_err(|e| format!("Could not open {name}: {e}"))?;
        let parsed = match path.extension().unwrap_or_default().to_ascii_lowercase().to_str() {
            Some("stl") => read_stl(&bytes),
            Some("obj") => read_obj(&String::from_utf8_lossy(&bytes)),
            _ => Err("only STL and OBJ files work here".into()),
        };
        let (points, faces) = parsed.map_err(|e| format!("Could not read {name}: {e}"))?;
        if points.iter().flatten().any(|v| v.abs() > 1e9) {
            return Err(format!("Could not read {name}: it is too large to be a real model"));
        }
        let (mut points, mut faces) = weld(&points, &faces);
        if keep < 1.0 {
            (points, faces) = thin_out(points, faces, keep);
        }
        if faces.is_empty() {
            return Err(format!("{name} has no triangles."));
        }
        let triangles = Triangles::new(faces.iter().map(|f| f.map(|i| points[i])), true);
        let mesh = Arc::new(Self { points, faces, triangles });
        let mut recent = RECENT.lock().unwrap();
        recent.insert(0, (key, mesh.clone()));
        recent.truncate(4);
        Ok(mesh)
    }

    /// The edges to draw, joined into lines: all of them, or those that border one face or
    /// lie between faces that turn by more than `crease` degrees.
    pub fn edges(&self, all: bool, crease: f64) -> Vec<Vec<Vec3>> {
        let normals: Vec<Vec3> = self.faces.iter().map(|f| {
            let [a, b, c] = f.map(|i| self.points[i]);
            unit(cross(sub(b, a), sub(c, a)))
        }).collect();
        let mut index = HashMap::new();
        let mut edges: Vec<([usize; 2], Vec<usize>)> = Vec::new();
        for (i, f) in self.faces.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                let key = [a.min(b), a.max(b)];
                let at = *index.entry(key).or_insert_with(|| {
                    edges.push((key, Vec::new()));
                    edges.len() - 1
                });
                edges[at].1.push(i);
            }
        }
        let limit = crease.to_radians().cos();
        let drawn = |sides: &[usize]| match sides {
            [a, b] => dot(normals[*a], normals[*b]).clamp(-1.0, 1.0) < limit,
            _ => true,
        };
        let edges: Vec<[usize; 2]> = edges.into_iter().filter(|(_, sides)| all || drawn(sides)).map(|e| e.0).collect();
        chain(&edges).into_iter().map(|l| l.into_iter().map(|i| self.points[i]).collect()).collect()
    }
}

/// Join edges into lines that end where other than two edges meet. Rings end where they start.
fn chain(edges: &[[usize; 2]]) -> Vec<Vec<usize>> {
    let mut place: HashMap<usize, usize> = HashMap::new();
    let mut near: Vec<(usize, Vec<usize>)> = Vec::new();
    for &[a, b] in edges {
        for (a, b) in [(a, b), (b, a)] {
            let at = *place.entry(a).or_insert_with(|| {
                near.push((a, Vec::new()));
                near.len() - 1
            });
            near[at].1.push(b);
        }
    }
    let key = |a: usize, b: usize| [a.min(b), a.max(b)];
    let mut left: HashSet<[usize; 2]> = edges.iter().map(|e| key(e[0], e[1])).collect();
    let mut out = Vec::new();
    let mut walk = |a: usize, b: usize| {
        if !left.remove(&key(a, b)) {
            return;
        }
        let mut line = vec![a, b];
        loop {
            let (last, at) = (line[line.len() - 2], line[line.len() - 1]);
            let next = &near[place[&at]].1;
            if next.len() != 2 {
                break;
            }
            let Some(&n) = next.iter().find(|n| **n != last && left.contains(&key(at, **n))) else { break };
            left.remove(&key(at, n));
            line.push(n);
        }
        out.push(line);
    };
    for (a, next) in near.iter().filter(|n| n.1.len() != 2) {
        next.iter().for_each(|b| walk(*a, *b));
    }
    edges.iter().for_each(|e| walk(e[0].min(e[1]), e[0].max(e[1])));
    out
}

/// Where the plane at `height` across `axis` cuts the mesh.
pub fn slice(points: &[Vec3], faces: &[[usize; 3]], axis: usize, height: f64) -> Vec<Vec<Vec3>> {
    let mut index = HashMap::new();
    let mut found: Vec<Vec3> = Vec::new();
    let mut edges = Vec::new();
    for f in faces {
        let above = f.map(|i| points[i][axis] - height > 0.0);
        if above[0] == above[1] && above[1] == above[2] {
            continue;
        }
        let mut ends = Vec::with_capacity(2);
        for k in 0..3 {
            if above[k] == above[(k + 1) % 3] {
                continue;
            }
            // The same way round for both faces of an edge, so that they agree to the last digit.
            let (a, b) = (f[k].min(f[(k + 1) % 3]), f[k].max(f[(k + 1) % 3]));
            let (a, b) = (points[a], points[b]);
            let (da, db) = (a[axis] - height, b[axis] - height);
            let p = add(a, mul(sub(b, a), da / (da - db)));
            ends.push(*index.entry(p.map(|v| (v * 1e6).round_ties_even() as i64)).or_insert_with(|| {
                found.push(p);
                found.len() - 1
            }));
        }
        if let [a, b] = ends[..] && a != b {
            edges.push([a, b]);
        }
    }
    chain(&edges).into_iter().map(|l| l.into_iter().map(|i| found[i]).collect()).collect()
}

type Parts = (Vec<Vec3>, Vec<[usize; 3]>);

fn read_stl(bytes: &[u8]) -> Result<Parts, String> {
    let count = bytes.get(80..84).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    let size = count.map(|n| 84 + n * 50);
    let mut points: Vec<Vec3> = Vec::new();
    // Some binary files start with "solid" too, so the size decides first.
    let solid = bytes.get(..5).is_some_and(|b| b.eq_ignore_ascii_case(b"solid"));
    if solid && size != Some(bytes.len()) && bytes.windows(5).any(|w| w == b"facet") {
        let text = String::from_utf8_lossy(bytes);
        for facet in text.split("endfacet") {
            let start = points.len();
            for (i, line) in facet.lines().map(str::trim).filter(|l| l.starts_with("vertex")).enumerate() {
                let v: Vec<f64> = line.split_whitespace().skip(1).filter_map(|v| v.parse().ok()).collect();
                let v = v.get(..3).ok_or(format!("bad vertex \"{line}\""))?;
                if i < 3 {
                    points.push([v[0], v[1], v[2]]);
                }
            }
            if points.len() - start != 3 {
                points.truncate(start);
            }
        }
    } else {
        let body = size.and_then(|s| bytes.get(84..s)).ok_or("the file is cut short")?;
        for t in body.chunks_exact(50) {
            let v = |k: usize| f32::from_le_bytes(t[k..k + 4].try_into().unwrap()) as f64;
            points.extend([12, 24, 36].map(|k| [v(k), v(k + 4), v(k + 8)]));
        }
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("it holds numbers that are not finite".into());
    }
    let faces = (0..points.len() / 3).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    Ok((points, faces))
}

fn read_obj(text: &str) -> Result<Parts, String> {
    let (mut points, mut faces): Parts = Default::default();
    for (i, line) in text.lines().enumerate() {
        let mut words = line.split_whitespace();
        let bad = || format!("line {} makes no sense: \"{}\"", i + 1, line.trim());
        match words.next() {
            Some("v") => {
                let v: Vec<f64> = words.take(3).filter_map(|w| w.parse().ok()).filter(|v: &f64| v.is_finite()).collect();
                points.push(v.try_into().map_err(|_| bad())?);
            }
            Some("f") => {
                let corner = |w: &str| {
                    let n: i64 = w.split('/').next()?.parse().ok()?;
                    let n = if n < 0 { points.len() as i64 + n } else { n - 1 };
                    (n >= 0 && n < points.len() as i64).then_some(n as usize)
                };
                let ring = words.map(corner).collect::<Option<Vec<usize>>>().filter(|r| r.len() >= 3).ok_or_else(bad)?;
                faces.extend(ring[1..].windows(2).map(|w| [ring[0], w[0], w[1]]));
            }
            _ => {}
        }
    }
    Ok((points, faces))
}

/// Give corners in the same place the same number.
fn weld(points: &[Vec3], faces: &[[usize; 3]]) -> Parts {
    let mut index = HashMap::new();
    let mut out = Vec::new();
    let to: Vec<usize> = points.iter().map(|p| {
        *index.entry(p.map(|v| (v * 1e6).round_ties_even() as i64)).or_insert_with(|| {
            out.push(*p);
            out.len() - 1
        })
    }).collect();
    (out, renumber(faces, &to))
}

fn renumber(faces: &[[usize; 3]], to: &[usize]) -> Vec<[usize; 3]> {
    faces.iter().map(|f| f.map(|i| to[i])).filter(|[a, b, c]| a != b && b != c && a != c).collect()
}

/// Merge the corners that share a cell of a grid.
fn thin_out(points: Vec<Vec3>, faces: Vec<[usize; 3]>, keep: f64) -> Parts {
    let target = ((faces.len() as f64 * keep.max(0.0)) as usize).max(100);
    if target >= faces.len() {
        return (points, faces);
    }
    let grid = (points.len() as f64 * (target as f64 / faces.len() as f64)).powf(1.0 / 3.0).round_ties_even().max(2.0);
    let [low, high] = bounds(points.iter().copied());
    let cell = |p: &Vec3| [0, 1, 2].map(|k| {
        let size = high[k] - low[k];
        ((p[k] - low[k]) / if size < 1e-12 { 1.0 } else { size } * grid).clamp(0.0, grid - 1.0) as usize
    });
    let mut index = HashMap::new();
    let mut sums: Vec<(Vec3, f64)> = Vec::new();
    let to: Vec<usize> = points.iter().map(|p| {
        let at = *index.entry(cell(p)).or_insert_with(|| {
            sums.push(([0.0; 3], 0.0));
            sums.len() - 1
        });
        sums[at] = (add(sums[at].0, *p), sums[at].1 + 1.0);
        at
    }).collect();
    (sums.into_iter().map(|(p, n)| p.map(|v| v / n)).collect(), renumber(&faces, &to))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A box as an OBJ file.
    pub const BOX: &str = "v 0 0 0\nv 20 0 0\nv 20 30 0\nv 0 30 0\nv 0 0 40\nv 20 0 40\nv 20 30 40\nv 0 30 40\n\
        f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n";

    #[test]
    fn stl_and_obj_describe_the_same_box() {
        let (points, faces) = read_obj(BOX).unwrap();
        assert_eq!((points.len(), faces.len()), (8, 12));
        let mut binary = b"solid but binary".to_vec();
        binary.resize(80, 0);
        binary.extend(12u32.to_le_bytes());
        let mut text = "solid box\n".to_string();
        for f in &faces {
            binary.extend([0; 12]);
            text += "facet normal 0 0 0\nouter loop\n";
            for p in f.map(|i| points[i]) {
                binary.extend(p.iter().flat_map(|v| (*v as f32).to_le_bytes()));
                text += &format!("vertex {} {} {}\n", p[0], p[1], p[2]);
            }
            binary.extend([0; 2]);
            text += "endloop\nendfacet\n";
        }
        for bytes in [&binary[..], text.as_bytes()] {
            let (p, f) = read_stl(bytes).unwrap();
            let (p, f) = weld(&p, &f);
            assert_eq!((p.len(), f.len()), (8, 12));
        }
        assert!(read_stl(&binary[..500]).is_err());
        assert!(read_obj("v 0 0 0\nf 1 2 3").is_err());

        // Half way up, the cut is one closed rectangle.
        let cut = slice(&points, &faces, 2, 20.0);
        assert_eq!(cut.len(), 1);
        assert_eq!(cut[0][0], cut[0][cut[0].len() - 1]);
        let around: f64 = cut[0].windows(2).map(|w| length(sub(w[1], w[0]))).sum();
        assert!((around - 100.0).abs() < 1e-9);

        let mesh = Mesh { triangles: Triangles::new(faces.iter().map(|f| f.map(|i| points[i])), true), points, faces };
        // 12 edges between corners where three meet; the diagonals stay out.
        assert_eq!(mesh.edges(false, 30.0).len(), 12);
        assert!(mesh.edges(true, 30.0).len() > 12);
        assert!(mesh.triangles.block([10.0, 10.0, 90.0], [0.0, 0.0, -1.0], 60.0));
        assert!(!mesh.triangles.block([10.0, 10.0, 90.0], [0.0, 0.0, -1.0], 40.0));
        assert!(!mesh.triangles.block([10.0, 10.0, 20.0], [0.0, 0.0, 1.0], 99.0), "backs don't hide");
    }
}
