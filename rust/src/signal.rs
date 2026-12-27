//! Sound files and the signal processing the audio generator needs.

use std::f64::consts::{PI, TAU};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use rayon::prelude::*;

/// Samples of a stretch of sound, one list per channel, all equally long.
pub struct Sound {
    pub rate: f64,
    pub channels: Vec<Vec<f64>>,
}

impl Sound {
    pub fn mono(&self) -> Vec<f64> {
        let n = self.channels.len() as f64;
        (0..self.channels[0].len()).map(|i| self.channels.iter().map(|c| c[i]).sum::<f64>() / n).collect()
    }
}

/// `seconds` of a sound file from `start`. The last one is kept, so that changing other
/// settings doesn't decode it again.
pub fn load(path: &Path, start: f64, seconds: f64) -> Result<Arc<Sound>, String> {
    type Key = (std::path::PathBuf, Option<SystemTime>, f64, f64);
    static LAST: Mutex<Option<(Key, Arc<Sound>)>> = Mutex::new(None);
    let changed = path.metadata().and_then(|m| m.modified()).ok();
    let key: Key = (path.into(), changed, start, seconds);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, sound)) = last.as_ref().filter(|l| l.0 == key) {
        return Ok(sound.clone());
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let sound = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
        let file = File::open(path).map_err(|e| format!("{name}: {e}"))?;
        read_wav(file, |rate, _| ((start * rate) as u64, (seconds * rate) as u64))
    } else {
        decode(path, start, seconds)
    };
    let sound = Arc::new(sound.map_err(|e| format!("{name}: {e}"))?);
    if sound.channels[0].len() < 2 {
        return Err(format!("{name} ends before {start} seconds. Lower Start."));
    }
    *last = Some((key, sound.clone()));
    Ok(sound)
}

/// Anything but WAV goes through ffmpeg, as in the Python app.
fn decode(path: &Path, start: f64, seconds: f64) -> Result<Sound, String> {
    let mut file = std::ffi::OsString::from("file:");
    file.push(path);
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(file)
        .args(["-vn", "-t", &(start + seconds + 1.0).to_string(), "-c:a", "pcm_f32le", "-f", "wav", "-"])
        .output()
        .map_err(|_| "this format needs ffmpeg. Install ffmpeg, or use a WAV file.")?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(format!("can't be decoded. {}", why.lines().last().unwrap_or_default()));
    }
    // Whole milliseconds, like the library the Python app uses.
    let (from, to) = ((start * 1000.0) as u64, (start * 1000.0) as u64 + (seconds * 1000.0) as u64);
    read_wav(std::io::Cursor::new(out.stdout), |rate, frames| {
        let end = (frames as f64 * 1000.0 / rate).round_ties_even() as u64;
        let at = |ms: u64| (ms.min(end) as f64 * (rate / 1000.0)) as u64;
        (at(from), at(to) - at(from))
    })
}

/// `part` gets the sample rate and length, and gives the first frame and how many to read.
fn read_wav(mut file: impl Read + Seek, part: impl Fn(f64, u64) -> (u64, u64)) -> Result<Sound, String> {
    let bad = |_| "is not a WAV file that can be read".to_string();
    let size = file.seek(SeekFrom::End(0)).map_err(bad)?;
    file.rewind().map_err(bad)?;
    let mut head = [0; 12];
    file.read_exact(&mut head).map_err(bad)?;
    if &head[..4] != b"RIFF" || &head[8..] != b"WAVE" {
        return Err("is not a WAV file".into());
    }
    let mut format: Option<(u16, usize, f64, usize)> = None;
    loop {
        let mut chunk = [0; 8];
        file.read_exact(&mut chunk).map_err(|_| "has no sound in it")?;
        let length = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as u64;
        let begin = file.stream_position().map_err(bad)?;
        if &chunk[..4] == b"fmt " {
            let mut f = [0; 40];
            let n = length.min(40) as usize;
            file.read_exact(&mut f[..n]).map_err(bad)?;
            let short = |i: usize| u16::from_le_bytes([f[i], f[i + 1]]);
            // Extensible files keep the real kind further on.
            let kind = if short(0) == 0xfffe { short(24) } else { short(0) };
            let rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]) as f64;
            format = Some((kind, short(2) as usize, rate, short(14) as usize / 8));
        } else if &chunk[..4] == b"data" {
            let (kind, channels, rate, bytes) = format.ok_or("is not a WAV file that can be read")?;
            let known = matches!((kind, bytes), (1, 1..=4) | (3, 4 | 8));
            if !known || channels == 0 || rate == 0.0 {
                return Err("uses a WAV encoding that isn't supported".into());
            }
            let frame = channels * bytes;
            // Streamed files don't know their length.
            let frames = length.min(size - begin) / frame as u64;
            let (first, count) = part(rate, frames);
            let first = first.min(frames);
            let mut data = vec![0; count.min(frames - first) as usize * frame];
            file.seek(SeekFrom::Start(begin + first * frame as u64)).map_err(bad)?;
            file.read_exact(&mut data).map_err(bad)?;
            let value = |b: &[u8]| match (kind, b) {
                (1, [a]) => (*a as f64 - 128.0) / 128.0,
                (3, [a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]) as f64,
                (3, _) => f64::from_le_bytes(b.try_into().expect("8 bytes")),
                _ => {
                    // The sample sits in the high bytes.
                    let mut v = [0; 4];
                    v[4 - b.len()..].copy_from_slice(b);
                    i32::from_le_bytes(v) as f64 / 2147483648.0
                }
            };
            let channel = |c: usize| data.chunks_exact(frame).map(|f| value(&f[c * bytes..][..bytes])).collect();
            return Ok(Sound { rate, channels: (0..channels).map(channel).collect() });
        }
        file.seek(SeekFrom::Start(begin + length + length % 2)).map_err(bad)?;
    }
}

type Complex = [f64; 2];

fn times(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Discrete Fourier transform of a fixed length.
pub struct Fourier {
    n: usize,
    turns: Vec<Complex>,
    /// For lengths that are no power of two (Bluestein): the chirp and its transform.
    chirp: Option<(Vec<Complex>, Vec<Complex>, Box<Fourier>)>,
}

impl Fourier {
    pub fn new(n: usize) -> Self {
        let turn = |k: usize, n: usize| {
            let (s, c) = (-TAU * k as f64 / n as f64).sin_cos();
            [c, s]
        };
        if n.is_power_of_two() {
            // One run of turns for each stage, so that reading them stays in order.
            let stages = (0..n.trailing_zeros()).flat_map(|s| (0..1 << s).map(move |k| turn(k, 2 << s)));
            return Self { n, turns: stages.collect(), chirp: None };
        }
        let chirp: Vec<Complex> = (0..n).map(|k| turn(k * k % (2 * n), 2 * n)).collect();
        let inner = Self::new((2 * n).next_power_of_two());
        let mut other = vec![[0.0; 2]; inner.n];
        for (k, c) in chirp.iter().enumerate() {
            other[k] = [c[0], -c[1]];
            other[(inner.n - k) % inner.n] = other[k];
        }
        inner.run(&mut other);
        Self { n, turns: Vec::new(), chirp: Some((chirp, other, Box::new(inner))) }
    }

    fn run(&self, v: &mut [Complex]) {
        if let Some((chirp, other, inner)) = &self.chirp {
            let mut a = vec![[0.0; 2]; inner.n];
            a.iter_mut().zip(v.iter().zip(chirp)).for_each(|(a, (v, c))| *a = times(*v, *c));
            inner.run(&mut a);
            // The transform back is a transform with the imaginary parts turned round.
            a.iter_mut().zip(other).for_each(|(a, b)| *a = times(*a, *b).map(|x| x / inner.n as f64));
            a.iter_mut().for_each(|a| a[1] = -a[1]);
            inner.run(&mut a);
            v.iter_mut().zip(a.iter().zip(chirp)).for_each(|(v, (a, c))| *v = times([a[0], -a[1]], *c));
            return;
        }
        let bits = self.n.trailing_zeros();
        for i in 0..self.n {
            let j = i.reverse_bits().checked_shr(usize::BITS - bits).unwrap_or(0);
            if i < j {
                v.swap(i, j);
            }
        }
        let mut half = 1;
        while half < self.n {
            let turns = &self.turns[half - 1..][..half];
            for block in v.chunks_exact_mut(2 * half) {
                let (a, b) = block.split_at_mut(half);
                for ((a, b), turn) in a.iter_mut().zip(b).zip(turns) {
                    let t = times(*b, *turn);
                    *b = [a[0] - t[0], a[1] - t[1]];
                    *a = [a[0] + t[0], a[1] + t[1]];
                }
            }
            half *= 2;
        }
    }

    /// Squared strength of each frequency from 0 up to half the sample rate.
    pub fn power(&self, v: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut v: Vec<Complex> = v.map(|x| [x, 0.0]).collect();
        self.run(&mut v);
        v[..self.n / 2 + 1].iter().map(|c| c[0] * c[0] + c[1] * c[1]).collect()
    }
}

/// Values on a grid, row by row.
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f64>,
}

impl Grid {
    pub fn row(&self, y: usize) -> &[f64] {
        &self.data[y * self.w..][..self.w]
    }
    /// Lowest and highest value.
    pub fn range(&self) -> (f64, f64) {
        self.data.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)))
    }
}

/// Loudness in dB with a row for each frequency up to `highest` and a column for each moment.
pub fn spectrogram(data: &[f64], rate: f64, window: usize, highest: f64) -> Grid {
    let n = window.min(data.len());
    let step = n - n * 3 / 4;
    let hann: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (TAU * i as f64 / n as f64).cos()).collect();
    let scale = 1.0 / (rate * hann.iter().map(|w| w * w).sum::<f64>());
    let h = (0..=n / 2).filter(|k| *k as f64 * rate / n as f64 <= highest).count();
    let fourier = Fourier::new(n);
    let starts: Vec<usize> = (0..=data.len() - n).step_by(step).collect();
    let columns: Vec<Vec<f64>> = starts
        .par_iter()
        .map(|s| {
            let part = &data[*s..][..n];
            let mean = part.iter().sum::<f64>() / n as f64;
            let mut power = fourier.power(part.iter().zip(&hann).map(|(v, w)| (v - mean) * w));
            power.truncate(h);
            for (k, p) in power.iter_mut().enumerate() {
                let sides = if k == 0 || 2 * k == n { 1.0 } else { 2.0 };
                *p = 10.0 * (*p * scale * sides + 1e-10).log10();
            }
            power
        })
        .collect();
    Grid { w: columns.len(), h, data: (0..h).flat_map(|y| columns.iter().map(move |c| c[y])).collect() }
}

/// Gaussian blur, mirrored at the ends.
pub fn blur(v: &[f64], sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as usize;
    if sigma <= 0.0 || radius == 0 {
        return v.to_vec();
    }
    let kernel: Vec<f64> = (0..=radius).map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp()).collect();
    let total = kernel[0] + 2.0 * kernel[1..].iter().sum::<f64>();
    let n = v.len() as isize;
    let at = |i: isize| {
        let i = i.rem_euclid(2 * n);
        v[i.min(2 * n - 1 - i) as usize]
    };
    let sum = |i: isize| (1..=radius as isize).map(|k| kernel[k as usize] * (at(i - k) + at(i + k))).sum::<f64>();
    (0..n).map(|i| (kernel[0] * at(i) + sum(i)) / total).collect()
}

pub fn blur_grid(g: &Grid, sigma: f64) -> Grid {
    let columns: Vec<Vec<f64>> = (0..g.w).into_par_iter().map(|x| blur(&(0..g.h).map(|y| g.data[y * g.w + x]).collect::<Vec<_>>(), sigma)).collect();
    let rows = (0..g.h).into_par_iter().flat_map_iter(|y| blur(&columns.iter().map(|c| c[y]).collect::<Vec<_>>(), sigma));
    Grid { w: g.w, h: g.h, data: rows.collect() }
}

/// Loudness around each moment: root mean square over 1024 samples.
pub fn envelope(v: &[f64]) -> Vec<f64> {
    let mut sums = vec![0.0];
    sums.extend(v.iter().scan(0.0, |s, x| {
        *s += x * x;
        Some(*s)
    }));
    // Shorter signals come out 1024 long, as numpy's convolution makes them.
    let lead = v.len().min(1024).div_ceil(2);
    let sum = |i: usize| sums[(i + lead).min(v.len())] - sums[(i + lead).saturating_sub(1024).min(v.len())];
    (0..v.len().max(1024)).map(|i| (sum(i).max(0.0) / 1024.0).sqrt()).collect()
}

pub enum Band {
    Below(f64),
    Between(f64, f64),
    Above(f64),
}

/// Part of a sound within a band of frequencies (Hz): a 4th order Butterworth filter run
/// forwards and backwards, so that nothing shifts in time.
pub fn filter(v: &[f64], rate: f64, band: Band) -> Vec<f64> {
    // Poles of the filter in the s-plane, for the bilinear transform with a rate of 2.
    let warp = |f: f64| 4.0 * (PI * (f / (rate / 2.0)).clamp(0.001, 0.999) / 2.0).tan();
    let poles = [5.0, 7.0].map(|m: f64| [(PI * m / 8.0).cos(), (PI * m / 8.0).sin()]);
    let inverse = |p: Complex| {
        let d = p[0] * p[0] + p[1] * p[1];
        [p[0] / d, -p[1] / d]
    };
    let (poles, top): (Vec<Complex>, [f64; 3]) = match band {
        Band::Below(f) => (poles.map(|p| p.map(|x| x * warp(f))).into(), [1.0, 2.0, 1.0]),
        Band::Above(f) => (poles.map(|p| inverse(p).map(|x| x * warp(f))).into(), [1.0, -2.0, 1.0]),
        Band::Between(lo, hi) => {
            let (lo, hi) = (warp(lo), warp(hi));
            let pair = poles.iter().flat_map(|p| {
                let p = p.map(|x| x * (hi - lo) / 2.0);
                let square = times(p, p);
                let root = sqrt([square[0] - lo * hi, square[1]]);
                [[p[0] + root[0], p[1] + root[1]], [p[0] - root[0], p[1] - root[1]]]
            });
            (pair.collect(), [1.0, 0.0, -1.0])
        }
    };
    // One second order section for each pole and its mirror image.
    let sections: Vec<[f64; 5]> = poles
        .iter()
        .map(|p| {
            let z = times([4.0 + p[0], p[1]], inverse([4.0 - p[0], -p[1]]));
            let (a1, a2) = (-2.0 * z[0], z[0] * z[0] + z[1] * z[1]);
            // Unit gain where the band lets everything through.
            let gain = match band {
                Band::Below(_) => (1.0 + a1 + a2) / 4.0,
                Band::Above(_) => (1.0 - a1 + a2) / 4.0,
                Band::Between(lo, hi) => {
                    let middle = 2.0 * ((warp(lo) * warp(hi)).sqrt() / 4.0).atan();
                    let at = |c: [f64; 3]| (c[0] + c[1] * middle.cos() + c[2] * (2.0 * middle).cos()).hypot(c[1] * middle.sin() + c[2] * (2.0 * middle).sin());
                    at([1.0, a1, a2]) / at(top)
                }
            };
            [top[0] * gain, top[1] * gain, top[2] * gain, a1, a2]
        })
        .collect();
    // Start and end with the signal turned about its end points, to settle the filter.
    let edge = (3 * (2 * sections.len() + 1)).min(v.len() - 1);
    let (first, last) = (v[0], v[v.len() - 1]);
    let mut out: Vec<f64> = (1..=edge).rev().map(|i| 2.0 * first - v[i]).collect();
    out.extend(v);
    out.extend((1..=edge).map(|i| 2.0 * last - v[v.len() - 1 - i]));
    for _ in 0..2 {
        for [b0, b1, b2, a1, a2] in &sections {
            let settled = out[0] * (b0 + b1 + b2) / (1.0 + a1 + a2);
            let mut s2 = b2 * out[0] - a2 * settled;
            let mut s1 = b1 * out[0] - a1 * settled + s2;
            for x in &mut out {
                let y = b0 * *x + s1;
                s1 = b1 * *x - a1 * y + s2;
                s2 = b2 * *x - a2 * y;
                *x = y;
            }
        }
        out.reverse();
    }
    out[edge..][..v.len()].to_vec()
}

fn sqrt(c: Complex) -> Complex {
    let length = c[0].hypot(c[1]);
    [((length + c[0]) / 2.0).max(0.0).sqrt(), ((length - c[0]) / 2.0).max(0.0).sqrt().copysign(c[1])]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourier_matches_the_definition() {
        for n in [1, 2, 8, 9, 30, 97] {
            let v: Vec<f64> = (0..n).map(|i| ((i * i + 3) % 11) as f64 - 4.0).collect();
            for (k, p) in Fourier::new(n).power(v.iter().copied()).into_iter().enumerate() {
                let sum = |f: fn(f64) -> f64| v.iter().enumerate().map(|(i, x)| x * f(TAU * (i * k) as f64 / n as f64)).sum::<f64>();
                let want = sum(f64::cos).powi(2) + sum(f64::sin).powi(2);
                assert!((p - want).abs() < 1e-8 * (1.0 + want), "{n} {k}: {p} {want}");
            }
        }
    }

    #[test]
    fn filters_keep_their_band() {
        let tone = |f: f64| (0..8000).map(|i| (TAU * f * i as f64 / 8000.0).sin()).collect::<Vec<f64>>();
        let loud = |v: Vec<f64>| v[2000..6000].iter().fold(0f64, |m, x| m.max(x.abs()));
        for (f, want) in [(50.0, [1.0, 0.0, 0.0]), (700.0, [0.0, 1.0, 0.0]), (3500.0, [0.0, 0.0, 1.0])] {
            let bands = [Band::Below(200.0), Band::Between(200.0, 2000.0), Band::Above(2000.0)];
            for (band, want) in bands.into_iter().zip(want) {
                let got = loud(filter(&tone(f), 8000.0, band));
                assert!((got - want).abs() < 0.02, "{f} Hz: {got}, not {want}");
            }
        }
    }
}
