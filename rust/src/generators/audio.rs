//! Audio Waveform: six ways to draw a sound.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use super::{Ctx, linspace};
use crate::model::{Point, Polyline};
use crate::signal::{self, Band, Grid, Sound, blur, envelope};

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let file = ctx.text("audio_file", "");
    if file.is_empty() {
        return Err("Load an audio file first.".into());
    }
    if !Path::new(file).is_file() {
        return Err(format!("{file} was not found. Load it again."));
    }
    let sound = signal::load(Path::new(file), ctx.num("start_sec", 0.0).max(0.0), ctx.num("duration_sec", 10.0).max(0.0))?;
    ctx.report(0.2);
    Ok(match ctx.text("mode", "Ridgeline") {
        "Circular" => circular(ctx, &sound),
        "Spiral" => spiral(ctx, &sound),
        "Contour" => contour(ctx, &sound),
        "Frequency Bands" => bands(ctx, &sound),
        "Lissajous" => lissajous(ctx, sound),
        _ => ridgeline(ctx, &sound),
    })
}

/// `n` values evenly spread over a signal, reading between its samples.
fn resample(v: &[f64], n: usize) -> Vec<f64> {
    let read = |x: f64| {
        let i = x as usize;
        match v.get(i + 1) {
            Some(next) => (next - v[i]) * (x - i as f64) + v[i],
            None => v[v.len() - 1],
        }
    };
    linspace(0.0, (v.len() - 1) as f64, n).map(read).collect()
}

/// Divide by the largest value.
fn normalise(mut v: Vec<f64>) -> Vec<f64> {
    let top = v.iter().fold(1e-10, |m: f64, x| m.max(x.abs()));
    v.iter_mut().for_each(|x| *x /= top);
    v
}

/// Scale a drawing to the page with 5 mm to spare.
fn fit(ctx: &Ctx, mut paths: Vec<Polyline>) -> Vec<Polyline> {
    let area = ctx.canvas.drawing_area();
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in paths.iter().flatten() {
        lo = [lo[0].min(p[0]), lo[1].min(p[1])];
        hi = [hi[0].max(p[0]), hi[1].max(p[1])];
    }
    if paths.is_empty() || lo[0] >= hi[0] || lo[1] >= hi[1] {
        return Vec::new();
    }
    let scale = (0..2).map(|k| (area[k + 2] - area[k] - 10.0) / (hi[k] - lo[k])).fold(f64::MAX, f64::min);
    let middle = [0, 1].map(|k| (area[k] + area[k + 2]) / 2.0);
    let place = |p: Point| [0, 1].map(|k| middle[k] + (p[k] - (lo[k] + hi[k]) / 2.0) * scale);
    paths.iter_mut().flatten().for_each(|p| *p = place(*p));
    paths
}

/// The stretches of a line that can be seen.
fn visible_parts(line: &[Point], seen: impl Fn(usize) -> bool) -> Vec<Polyline> {
    let mut out = vec![Vec::new()];
    for (i, p) in line.iter().enumerate() {
        if seen(i) {
            out.last_mut().expect("never empty").push(*p);
        } else if !out[out.len() - 1].is_empty() {
            out.push(Vec::new());
        }
    }
    out.retain(|l| l.len() >= 2);
    out
}

fn ridgeline(ctx: &Ctx, sound: &Sound) -> Vec<Polyline> {
    let window = ctx.int("fft_size", 2048).max(2) as usize;
    let all = signal::spectrogram(&sound.mono(), sound.rate, window, ctx.num("freq_max", 8000.0));
    ctx.report(0.6);
    // Evenly spread frequencies, from silence at 0 to the loudest at 1.
    let count = ctx.int("num_rows", 60).max(1) as usize;
    let whole = |v: f64| if all.h >= count { v as usize } else { v.round_ties_even() as usize };
    let rows: Vec<usize> = linspace(0.0, (all.h - 1) as f64, count).map(whole).collect();
    let mut grid = Grid { w: all.w, h: count, data: rows.iter().flat_map(|y| all.row(*y)).copied().collect() };
    let (lo, hi) = grid.range();
    grid.data.iter_mut().for_each(|v| *v = if hi > lo { (*v - lo) / (hi - lo) } else { 0.0 });
    // The quietest tenth counts as silence.
    let mut sorted = grid.data.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let at = (sorted.len() - 1) as f64 * 0.1;
    let floor = sorted[at as usize] + (sorted[at.ceil() as usize] - sorted[at as usize]) * at.fract();
    grid.data.iter_mut().filter(|v| **v < floor).for_each(|v| *v = 0.0);

    let [x1, _, x2, _] = ctx.canvas.drawing_area();
    let xs: Vec<f64> = linspace(0.0, x2 - x1, grid.w).collect();
    let (height, gap) = (ctx.num("amplitude", 1.5), ctx.num("row_spacing", 1.5));
    let (hide, mirror) = (ctx.flag("hlr_enabled", true), ctx.flag("mirror", false));
    let mut out = Vec::new();
    // `side` is 1 for lines above their base and -1 for their mirror images.
    let mut horizon = [vec![f64::MIN; grid.w], vec![f64::MIN; grid.w]];
    for i in 0..grid.h {
        let base = i as f64 * gap;
        let row = blur(grid.row(i), ctx.num("smoothing", 2.0));
        for (side, horizon) in [1.0, -1.0].into_iter().zip(&mut horizon).take(1 + mirror as usize) {
            // Upside down: higher rows belong further up the page.
            let line: Polyline = xs.iter().zip(&row).map(|(x, v)| [*x, -(base + side * v * height)]).collect();
            out.extend(visible_parts(&line, |j| !hide || -line[j][1] * side > horizon[j]));
            horizon.iter_mut().zip(&line).for_each(|(h, p)| *h = h.max(-p[1] * side).max(base * side));
        }
    }
    fit(ctx, out)
}

fn round_page(ctx: &Ctx) -> (Point, f64) {
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    ([(x1 + x2) / 2.0, (y1 + y2) / 2.0], (x2 - x1).min(y2 - y1) / 2.0 - 5.0)
}

fn circular(ctx: &Ctx, sound: &Sound) -> Vec<Polyline> {
    let data = sound.mono();
    let n = ctx.int("circle_points", 3600).max(2) as usize;
    let source = match ctx.text("circle_source", "Waveform") {
        "Waveform" => data,
        "Envelope" => envelope(&data)[..data.len()].to_vec(),
        _ => signal::Fourier::new(data.len()).power(data.into_iter()).into_iter().map(f64::sqrt).collect(),
    };
    let signal = normalise(blur(&resample(&source, n), ctx.num("circle_smoothing", 5.0)));
    let ([cx, cy], most) = round_page(ctx);
    let amplitude = ctx.num("circle_amplitude", 0.2);
    let base = most / (1.0 + amplitude);
    if base <= 0.0 {
        return Vec::new();
    }
    let point = |(i, s): (usize, &f64)| {
        let (sin, cos) = (i as f64 * (TAU / n as f64)).sin_cos();
        let r = base + amplitude * base * s;
        [r * cos + cx, r * sin + cy]
    };
    let mut line: Polyline = signal.iter().enumerate().map(point).collect();
    if ctx.flag("circle_closed", true) {
        line.push(line[0]);
    }
    vec![line]
}

fn spiral(ctx: &Ctx, sound: &Sound) -> Vec<Polyline> {
    let data = sound.mono();
    let n = ctx.int("spiral_points", 7200).max(2) as usize;
    let turns = ctx.int("spiral_turns", 8).max(1) as usize;
    let source = if ctx.text("spiral_source", "Waveform") == "Envelope" { envelope(&data)[..data.len()].to_vec() } else { data };
    let signal = normalise(blur(&resample(&source, n), ctx.num("spiral_smoothing", 8.0)));
    let ([cx, cy], outer) = round_page(ctx);
    if outer <= 0.0 {
        return Vec::new();
    }
    let inward = ctx.text("spiral_direction", "Outward") == "Inward";
    let mut base: Vec<f64> = linspace(outer * 0.1, outer, n).collect();
    if inward {
        base.reverse();
    }
    let amplitude = ctx.num("spiral_amplitude", 0.05) * outer;
    let r: Vec<f64> = base.iter().zip(&signal).map(|(b, s)| b + amplitude * s).collect();
    let point = |(a, r): (f64, &f64)| [r * a.cos() + cx, r * a.sin() + cy];
    let line: Polyline = linspace(0.0, TAU * turns as f64, n).zip(&r).map(point).collect();
    if !ctx.flag("spiral_hlr", true) || turns < 2 {
        return vec![line];
    }
    // Along each direction from the centre, hide what lies behind a turn further out.
    let mut seen = vec![true; n];
    let per_turn = n as f64 / turns as f64;
    for offset in 0..per_turn.ceil() as usize {
        let index = |k: usize| (offset as f64 + k as f64 * per_turn).round_ties_even() as usize;
        let mut along: Vec<usize> = (0..).map(index).take_while(|i| *i < n).collect();
        if !inward {
            along.reverse();
        }
        let mut horizon = f64::INFINITY;
        for i in along {
            seen[i] &= r[i] < horizon;
            horizon = horizon.min(r[i]);
        }
    }
    visible_parts(&line, |i| seen[i])
}

fn contour(ctx: &Ctx, sound: &Sound) -> Vec<Polyline> {
    let window = ctx.int("contour_fft_size", 2048).max(2) as usize;
    let mut grid = signal::spectrogram(&sound.mono(), sound.rate, window, ctx.num("contour_freq_max", 8000.0));
    let (lo, hi) = grid.range();
    if hi <= lo {
        return Vec::new();
    }
    grid.data.iter_mut().for_each(|v| *v = (*v - lo) / (hi - lo));
    ctx.report(0.5);
    let grid = signal::blur_grid(&grid, ctx.num("contour_smoothing", 1.5));
    let (lo, hi) = grid.range();
    let n = ctx.int("contour_levels", 10).max(1) as usize;
    let levels: Vec<f64> = linspace(lo, hi, n + 2).skip(1).take(n).collect();
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (sx, sy) = ((x2 - x1) / (grid.w.max(2) - 1) as f64, (y2 - y1) / (grid.h.max(2) - 1) as f64);
    let least = ctx.num("contour_min_length", 2.0);
    let lines = levels.par_iter().flat_map_iter(|level| level_lines(&grid, *level)).map(|mut line| {
        line.iter_mut().for_each(|p| *p = [p[0] * sx, p[1] * sy]);
        line
    });
    let long = |l: &Polyline| l.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f64>() >= least;
    fit(ctx, lines.filter(long).collect())
}

/// Lines along which a grid has the value `level` (marching squares).
fn level_lines(g: &Grid, level: f64) -> Vec<Polyline> {
    // Grid edges are numbered 2i from node i to the right and 2i + 1 downwards.
    let mut next: HashMap<usize, usize> = HashMap::new();
    let mut starts = Vec::new();
    for y in 0..g.h.saturating_sub(1) {
        for x in 0..g.w - 1 {
            let i = y * g.w + x;
            let inside = [i, i + 1, i + g.w + 1, i + g.w].map(|c| g.data[c] > level);
            let edge = [2 * i, 2 * (i + 1) + 1, 2 * (i + g.w), 2 * i + 1];
            for k in (0..4).filter(|k| !inside[*k] && inside[(k + 1) % 4]) {
                let leave = (1..4).map(|d| (k + d) % 4).find(|k| !inside[(k + 1) % 4]).expect("some corner is outside");
                next.insert(edge[k], edge[leave]);
                starts.push(edge[k]);
            }
        }
    }
    let on_edge = |e: usize| {
        let (i, j) = (e / 2, e / 2 + if e % 2 == 0 { 1 } else { g.w });
        let t = (level - g.data[i]) / (g.data[j] - g.data[i]);
        let [a, b] = [i, j].map(|i| [(i % g.w) as f64, (i / g.w) as f64]);
        [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
    };
    // Lines that begin at the border first; what is left goes round.
    let ends: std::collections::HashSet<usize> = next.values().copied().collect();
    let (rings, open): (Vec<usize>, Vec<usize>) = starts.into_iter().partition(|s| ends.contains(s));
    let mut out = Vec::new();
    for start in open.into_iter().chain(rings) {
        let mut line = vec![on_edge(start)];
        let mut e = start;
        while let Some(to) = next.remove(&e) {
            line.push(on_edge(to));
            e = to;
        }
        if line.len() >= 2 {
            out.push(line);
        }
    }
    out
}

fn bands(ctx: &Ctx, sound: &Sound) -> Vec<Polyline> {
    let edges: &[f64] = match ctx.text("band_count", "3") {
        "4" => &[150.0, 500.0, 4000.0],
        "5" => &[100.0, 300.0, 1000.0, 4000.0],
        _ => &[250.0, 4000.0],
    };
    let mut parts = vec![Band::Below(edges[0])];
    parts.extend(edges.windows(2).map(|e| Band::Between(e[0], e[1])));
    parts.push(Band::Above(edges[edges.len() - 1]));
    let data = sound.mono();
    let n = ctx.int("band_points", 3000).max(2) as usize;
    let style = ctx.text("band_style", "Stacked Waveforms");
    let count = parts.len() as f64;
    let signals: Vec<Vec<f64>> = parts
        .into_par_iter()
        .map(|band| {
            let v = blur(&resample(&signal::filter(&data, sound.rate, band), n), ctx.num("band_smoothing", 3.0));
            normalise(if style == "Stacked Envelopes" { envelope(&v) } else { v })
        })
        .collect();
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (w, h) = (x2 - x1, y2 - y1);
    let height = 0.45 * ctx.num("band_amplitude", 1.5);
    let line = |(i, v): (usize, &Vec<f64>)| {
        let i = i as f64;
        let (from, to, base, tall) = if style == "Side by Side" {
            (i * w / count, (i + 1.0) * w / count, h / 2.0, h)
        } else {
            (0.0, w, (i + 0.5) * h / count, h / count)
        };
        linspace(from, to, n).zip(v).map(|(x, v)| [x, base + v * tall * height]).collect()
    };
    fit(ctx, signals.iter().enumerate().map(line).collect())
}

fn lissajous(ctx: &Ctx, sound: Arc<Sound>) -> Vec<Polyline> {
    let left = &sound.channels[0];
    let shifted;
    // Sound with one channel is drawn against itself a quarter later.
    let right = if let Some(right) = sound.channels.get(1) {
        right
    } else {
        let mut v = left.clone();
        v.rotate_right(left.len() / 4);
        shifted = v;
        &shifted
    };
    let length = (ctx.num("liss_segment_sec", 0.05) * sound.rate) as usize;
    let start = if ctx.flag("liss_auto_segment", true) {
        // The loudest of 20 places.
        let last = left.len() - length.clamp(1, left.len());
        let energy = |s: usize| {
            let end = (s + length.max(1)).min(left.len());
            sound.channels.iter().chain((sound.channels.len() == 1).then_some(right)).flat_map(|c| &c[s..end]).map(|v| v * v).sum::<f64>()
        };
        let mut best = (0, -1.0);
        for s in linspace(0.0, last as f64, 20).map(|s| s as usize) {
            let e = energy(s);
            if e > best.1 {
                best = (s, e);
            }
        }
        best.0
    } else {
        (ctx.num("liss_segment_start", 0.0) * sound.rate) as usize
    };
    let end = (start + length).min(left.len());
    let start = start.min(end.saturating_sub(1));
    if end - start < 2 {
        return Vec::new();
    }
    let n = ctx.int("liss_points", 5000).max(2) as usize;
    let [x, y] = [left, right].map(|c| blur(&resample(&c[start..end], n), ctx.num("liss_smoothing", 3.0)));
    let top = x.iter().chain(&y).fold(1e-10, |m: f64, v| m.max(v.abs()));
    let ([cx, cy], half) = round_page(ctx);
    if half <= 0.0 {
        return Vec::new();
    }
    vec![x.iter().zip(&y).map(|(x, y)| [x / top * half + cx, y / top * half + cy]).collect()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_lines_close_or_end_at_the_border() {
        // A cone standing in the corner region and one in the middle.
        let height = |x: f64, y: f64| (6.0 - (x - 12.0).hypot(y - 12.0)).max(4.0 - x.hypot(y));
        let g = Grid { w: 24, h: 24, data: (0..24 * 24).map(|i| height((i % 24) as f64, (i / 24) as f64)).collect() };
        let lines = level_lines(&g, 1.5);
        assert_eq!(lines.len(), 2);
        for l in &lines {
            let closed = l[0] == l[l.len() - 1];
            assert_eq!(closed, l[0][0] > 5.0);
            let (c, r) = if closed { (12.0, 4.5) } else { (0.0, 2.5) };
            assert!(l.iter().all(|p| ((p[0] - c).hypot(p[1] - c) - r).abs() < 0.1), "{l:?}");
        }
    }
}
