//! Bitmap outlines: ports of the OpenCV and Zhang-Suen routines the line generators rely on.
//! Order, start pixels and direction match OpenCV, because later steps join paths greedily.

use std::collections::HashSet;

use rayon::prelude::*;

pub type Pixel = (i32, i32);

/// Counter-clockwise on screen, starting east.
const DIR: [Pixel; 8] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];

/// `cv2.findContours(mask, RETR_LIST, CHAIN_APPROX_NONE)`: every outer and hole border.
pub fn find_contours(mask: &[bool], w: usize, h: usize) -> Vec<Vec<Pixel>> {
    borders(mask, w, h).into_iter().rev().map(|(_, path)| path).collect()
}

/// `cv2.findContours(mask, RETR_CCOMP, CHAIN_APPROX_NONE)`: each shape's outline with its holes.
pub fn find_shapes(mask: &[bool], w: usize, h: usize) -> Vec<(Vec<Pixel>, Vec<Vec<Pixel>>)> {
    let mut shape_at = vec![u32::MAX; w * h];
    let mut out: Vec<(Vec<Pixel>, Vec<Vec<Pixel>>)> = Vec::new();
    for (hole, path) in borders(mask, w, h) {
        let first = path[0].1 as usize * w + path[0].0 as usize;
        if hole {
            // A hole border runs over pixels of the shape around it.
            out[shape_at[first] as usize].1.push(path);
            continue;
        }
        let id = out.len() as u32;
        out.push((path, Vec::new()));
        shape_at[first] = id;
        let mut todo = vec![first];
        while let Some(i) = todo.pop() {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            for (dx, dy) in DIR {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if mask[j] && shape_at[j] == u32::MAX {
                    shape_at[j] = id;
                    todo.push(j);
                }
            }
        }
    }
    out.iter_mut().for_each(|s| s.1.reverse());
    out.reverse();
    out
}

/// Border following in scan order; the flag marks borders of holes.
fn borders(mask: &[bool], w: usize, h: usize) -> Vec<(bool, Vec<Pixel>)> {
    // One pixel of background all round. 1 = untouched, 2 = on a border, -2 = border with background to its right.
    let pw = w + 2;
    let mut img = vec![0i8; pw * (h + 2)];
    for (y, row) in mask.chunks(w).enumerate() {
        for (x, on) in row.iter().enumerate() {
            img[(y + 1) * pw + x + 1] = *on as i8;
        }
    }
    let step = DIR.map(|(dx, dy)| dy as isize * pw as isize + dx as isize);
    let go = |i: usize, s: usize| (i as isize + step[s]) as usize;
    let mut out = Vec::new();
    for y in 1..=h {
        for x in 1..=w + 1 {
            let i = y * pw + x;
            let (prev, cur) = (img[i - 1], img[i]);
            let hole = cur == 0 && prev >= 1;
            if !(hole || prev == 0 && cur == 1) {
                continue;
            }
            let start = i - hole as usize;
            let pixel = |i: usize| ((i % pw) as i32 - 1, (i / pw) as i32 - 1);
            let first = if hole { 0 } else { 4 };
            let Some(mut s) = (1..8).map(|k| (first + 8 - k) % 8).find(|s| img[go(start, *s)] != 0) else {
                img[start] = -2;
                out.push((hole, vec![pixel(start)]));
                continue;
            };
            let last = go(start, s);
            let mut at = start;
            let mut path = Vec::new();
            loop {
                let from = s;
                let turn = (1..=8).find(|k| img[go(at, (from + k) % 8)] != 0).expect("the previous pixel is set");
                s = (from + turn) % 8;
                // Did the search pass east, i.e. is the right-hand neighbour background?
                if s > 0 && s - 1 < from {
                    img[at] = -2;
                } else if img[at] == 1 {
                    img[at] = 2;
                }
                path.push(pixel(at));
                let next = go(at, s);
                if next == start && at == last {
                    break;
                }
                at = next;
                s = (s + 4) % 8;
            }
            out.push((hole, path));
        }
    }
    out
}

/// `cv2.approxPolyDP(points, eps, closed)`.
pub fn approx_poly(src: &[Pixel], eps: f64, closed: bool) -> Vec<Pixel> {
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }
    let eps = eps * eps;
    let diff = |a: Pixel, b: Pixel| ((a.0 - b.0) as f64, (a.1 - b.1) as f64);
    let mut out = Vec::new();
    let mut stack = Vec::new();
    let open = !closed && src[0] != src[n - 1];
    if open {
        stack.push((0, n - 1));
    } else {
        // Hop to the farthest point a few times to find two points far apart.
        let (mut from, mut hop, mut max) = (0, 0, 0.0);
        for _ in 0..if closed { 3 } else { 1 } {
            from = (from + hop) % n;
            max = 0.0;
            for j in 1..n {
                let (x, y) = diff(src[(from + j) % n], src[from]);
                if x * x + y * y > max {
                    (max, hop) = (x * x + y * y, j);
                }
            }
        }
        if max <= eps {
            out.push(src[from]);
        } else {
            let far = (from + hop) % n;
            stack.extend([(far, from), (from, far)]);
        }
    }
    while let Some((a, b)) = stack.pop() {
        let (start, (dx, dy)) = (src[a], diff(src[b], src[a]));
        let len = dx * dx + dy * dy;
        let (mut max, mut split) = (0.0, a);
        let mut i = (a + 1) % n;
        while a != b && i != b {
            let (px, py) = diff(src[i], start);
            // Squared distance to the segment (not the endless line), times `len`.
            let along = px * dx + py * dy;
            let d = if len == 0.0 {
                px * px + py * py
            } else if along < 0.0 {
                (px * px + py * py) * len
            } else if along > len {
                ((px - dx).powi(2) + (py - dy).powi(2)) * len
            } else {
                (py * dx - px * dy).powi(2)
            };
            if d > max {
                (max, split) = (d, i);
            }
            i = (i + 1) % n;
        }
        if max <= eps * if len == 0.0 { 1.0 } else { len } {
            out.push(start);
        } else {
            stack.extend([(split, b), (a, split)]);
        }
    }
    if open {
        out.push(src[n - 1]);
    }

    // OpenCV's final clean-up of nearly straight corners. It works in place, reading ahead of its writes.
    let count = out.len();
    let ends = !closed as usize;
    let mut left = count;
    let mut pos = if closed { count - 1 } else { 0 };
    let read = |out: &[Pixel], pos: &mut usize| {
        let p = out[*pos];
        *pos = (*pos + 1) % count;
        p
    };
    let mut start = read(&out, &mut pos);
    let mut write = pos;
    let mut pt = read(&out, &mut pos);
    let mut i = ends;
    while i < count - ends && left > 2 {
        let end = read(&out, &mut pos);
        let ((dx, dy), (px, py), (ex, ey)) = (diff(end, start), diff(pt, start), diff(end, pt));
        let d = (px * dy - py * dx).abs();
        if d * d <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0.0 && dy != 0.0 && px * ex + py * ey >= 0.0 {
            left -= 1;
            start = end;
            pt = read(&out, &mut pos);
            i += 1;
        } else {
            start = pt;
            pt = end;
        }
        out[write] = start;
        write = (write + 1) % count;
        i += 1;
    }
    if !closed {
        out[write] = pt;
    }
    out.truncate(left);
    out
}

/// Zhang-Suen thinning to one-pixel lines. Like the Python version it leaves the image border alone.
pub fn thin(mask: &mut [bool], w: usize, h: usize) {
    let mut live: Vec<usize> = (0..w * h)
        .filter(|i| mask[*i] && (1..w.saturating_sub(1)).contains(&(i % w)) && (1..h.saturating_sub(1)).contains(&(i / w)))
        .collect();
    loop {
        let mut changed = false;
        for first in [true, false] {
            let img = &*mask;
            let gone: Vec<bool> = live
                .par_iter()
                .with_min_len(4096)
                .map(|&i| {
                    // P2..P9: clockwise from north.
                    let p = [i - w, i - w + 1, i + 1, i + w + 1, i + w, i + w - 1, i - 1, i - w - 1].map(|j| img[j]);
                    let set = p.iter().filter(|v| **v).count();
                    let rises = (0..8).filter(|k| !p[*k] && p[(k + 1) % 8]).count();
                    let (n, e, s, west) = (p[0], p[2], p[4], p[6]);
                    let keep = if first { n && e && s || e && s && west } else { n && e && west || n && s && west };
                    (2..=6).contains(&set) && rises == 1 && !keep
                })
                .collect();
            let mut k = 0;
            live.retain(|&i| {
                k += 1;
                if gone[k - 1] {
                    mask[i] = false;
                    changed = true;
                }
                !gone[k - 1]
            });
        }
        if !changed {
            return;
        }
    }
}

/// Split a thinned bitmap into lines between end points and junctions, then closed loops.
pub fn walk_lines(mask: &[bool], w: usize, h: usize) -> Vec<Vec<Pixel>> {
    let near = |i: usize| {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        (-1..=1)
            .flat_map(move |dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
            .filter(move |p| *p != (x, y) && p.0 >= 0 && p.1 >= 0 && p.0 < w as i32 && p.1 < h as i32)
            .map(|p| p.1 as usize * w + p.0 as usize)
            .filter(|j| mask[*j])
    };
    let on: Vec<usize> = (0..w * h).filter(|i| mask[*i]).collect();
    let mut stop = vec![false; w * h];
    for &i in &on {
        let n = near(i).count();
        stop[i] = n == 1 || n >= 3;
    }
    let mut walked = HashSet::new();
    let mut seen = vec![false; w * h];
    let mut out: Vec<Vec<usize>> = Vec::new();
    for &from in on.iter().filter(|i| stop[**i]) {
        for first in near(from) {
            if walked.contains(&(from.min(first), from.max(first))) {
                continue;
            }
            let mut path = vec![from, first];
            let (mut prev, mut cur) = (from, first);
            while !stop[cur] {
                let Some(next) = near(cur).find(|j| *j != prev) else { break };
                (prev, cur) = (cur, next);
                path.push(cur);
            }
            walked.extend(path.windows(2).map(|p| (p[0].min(p[1]), p[0].max(p[1]))));
            path.iter().for_each(|i| seen[*i] = true);
            out.push(path);
        }
    }
    for &from in &on {
        if seen[from] {
            continue;
        }
        seen[from] = true;
        let mut path = vec![from];
        let mut cur = from;
        while let Some(next) = near(cur).find(|j| !seen[*j]) {
            seen[next] = true;
            path.push(next);
            cur = next;
        }
        if path.len() > 2 && near(cur).any(|j| j == from) {
            path.push(from);
        }
        out.push(path);
    }
    out.into_iter().map(|p| p.into_iter().map(|i| ((i % w) as i32, (i / w) as i32)).collect()).collect()
}

/// Close small gaps, then drop small specks, with OpenCV's `k` x `k` ellipse.
pub fn clean_up(mask: &[bool], w: usize, h: usize, k: usize) -> Vec<bool> {
    let r = (k / 2) as i32;
    let reach = |dy: i32| if r == 0 { 0 } else { (r as f64 * ((r * r - dy * dy) as f64 / (r * r) as f64).sqrt()).round_ties_even() as i32 };
    let ellipse: Vec<Pixel> = (0..k as i32)
        .flat_map(|y| (0..k as i32).map(move |x| (x - r, y - r)))
        .filter(|(dx, dy)| dx.abs() <= reach(*dy))
        .collect();
    // True where any pixel under the ellipse equals `value`; pixels off the image never do.
    let any = |m: &[bool], value: bool| -> Vec<bool> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                ellipse.iter().any(|(dx, dy)| {
                    let (x, y) = ((i % w) as i32 + dx, (i / w) as i32 + dy);
                    x >= 0 && y >= 0 && x < w as i32 && y < h as i32 && m[y as usize * w + x as usize] == value
                })
            })
            .collect()
    };
    let grow = |m: &[bool]| any(m, true);
    let shrink = |m: &[bool]| -> Vec<bool> { any(m, false).iter().map(|v| !v).collect() };
    grow(&shrink(&shrink(&grow(mask))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected output printed by OpenCV 4.13 for the same bitmap.
    #[test]
    fn contours_match_opencv() {
        let art = ["............", ".#####......", ".#####..##..", ".##.##..##..", ".#####......", ".#####..###.", "............"];
        let mask: Vec<bool> = art.iter().flat_map(|r| r.bytes().map(|b| b == b'#')).collect();
        let c = find_contours(&mask, 12, 7);
        assert_eq!(c.len(), 4);
        assert_eq!(c[0], [(8, 5), (9, 5), (10, 5), (9, 5)]);
        assert_eq!(c[1], [(2, 3), (3, 2), (4, 3), (3, 4)]);
        assert_eq!(c[2], [(8, 2), (8, 3), (9, 3), (9, 2)]);
        assert_eq!((c[3].len(), c[3][0], c[3][1], c[3][15]), (16, (1, 1), (1, 2), (2, 1)));
    }

    #[test]
    fn holes_belong_to_the_shape_around_them() {
        let art = ["#######.", "#.....#.", "#.###.#.", "#.#.#.#.", "#.###.#.", "#.....#.", "#######."];
        let mask: Vec<bool> = art.iter().flat_map(|r| r.bytes().map(|b| b == b'#')).collect();
        let shapes = find_shapes(&mask, 8, 7);
        assert_eq!(shapes.iter().map(|(o, h)| (o.len(), h.len())).collect::<Vec<_>>(), [(8, 1), (24, 1)]);
    }

    #[test]
    fn thinning_leaves_a_line() {
        let (w, h) = (30, 11);
        let mut m: Vec<bool> = (0..w * h).map(|i| (3..27).contains(&(i % w)) && (3..8).contains(&(i / w))).collect();
        thin(&mut m, w, h);
        assert!((8..22).all(|x| (0..h).filter(|y| m[y * w + x]).count() == 1));
    }

    #[test]
    fn lines_split_at_junctions_and_loops_close() {
        let art = ["#...#....", ".#.#.....", "..#...##.", "..#..#..#", "..#...##."];
        let mask: Vec<bool> = art.iter().flat_map(|r| r.bytes().map(|b| b == b'#')).collect();
        let lines = walk_lines(&mask, 9, 5);
        assert_eq!(lines.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3, 3, 7]);
        assert_eq!(lines[3][0], lines[3][6]);
    }

    #[test]
    fn simplifying_keeps_the_corner() {
        let l: Vec<Pixel> = (0..20).map(|x| (x, 0)).chain((1..20).map(|y| (19, y))).collect();
        assert_eq!(approx_poly(&l, 1.0, false), [(0, 0), (19, 0), (19, 19)]);
    }
}
