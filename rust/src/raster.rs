//! Greyscale rasters and the handful of OpenCV-equivalent filters the generators use.

use std::f64::consts::PI;
use std::path::Path;

use rayon::prelude::*;

#[derive(Clone)]
pub struct Raster {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

/// A picture as it was loaded.
pub struct Colour {
    pub w: usize,
    pub h: usize,
    pub data: Vec<[u8; 3]>,
}

impl Colour {
    pub fn load(path: &Path) -> Result<Self, String> {
        let img = image::ImageReader::open(path)
            .map_err(|e| e.to_string())?
            .with_guessed_format()
            .map_err(|e| e.to_string())?
            .decode()
            .map_err(|e| e.to_string())?
            .into_rgb8();
        Ok(Self { w: img.width() as usize, h: img.height() as usize, data: img.pixels().map(|p| p.0).collect() })
    }

    pub fn at(&self, x: usize, y: usize) -> [u8; 3] {
        self.data[y * self.w + x]
    }

    pub fn grey_at(&self, x: usize, y: usize) -> f32 {
        let [r, g, b] = self.at(x, y).map(f32::from);
        (0.299 * r + 0.587 * g + 0.114 * b).trunc()
    }

    pub fn grey(&self) -> Raster {
        let data = (0..self.w * self.h).into_par_iter().map(|i| self.grey_at(i % self.w, i / self.w)).collect();
        Raster { w: self.w, h: self.h, data }
    }

    /// Stretch the 0.5 to 99.5 percentile range of all three channels together to 0-255.
    pub fn auto_contrast(&self) -> Self {
        let mut counts = [0usize; 256];
        self.data.iter().flatten().for_each(|v| counts[*v as usize] += 1);
        let ranked = |rank: usize| {
            let mut seen = 0;
            counts.iter().position(|n| { seen += n; seen > rank }).unwrap_or(255) as f64
        };
        let percentile = |p: f64| {
            let r = p / 100.0 * (self.data.len() * 3).saturating_sub(1) as f64;
            let (a, b) = (ranked(r as usize), ranked(r.ceil() as usize));
            a + (b - a) * r.fract()
        };
        let (lo, hi) = (percentile(0.5), percentile(99.5));
        let table: Vec<u8> = (0..256).map(|v| if hi > lo { ((v as f64 - lo) * 255.0 / (hi - lo)).clamp(0.0, 255.0) as u8 } else { v as u8 }).collect();
        Self { w: self.w, h: self.h, data: self.data.par_iter().map(|p| p.map(|v| table[v as usize])).collect() }
    }
}

/// OpenCV's BORDER_REFLECT_101.
fn reflect(mut i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * n - 2 - i };
    }
    i as usize
}

impl Raster {
    /// Load an image as 8-bit grey (0..=255), using the Python app's weights.
    pub fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Self {
        Self { w: self.w, h: self.h, data: self.data.par_iter().map(|v| f(*v)).collect() }
    }

    pub fn zip(&self, o: &Self, f: impl Fn(f32, f32) -> f32 + Sync) -> Self {
        let data = self.data.par_iter().zip(&o.data).map(|(a, b)| f(*a, *b)).collect();
        Self { w: self.w, h: self.h, data }
    }

    pub fn max(&self) -> f32 {
        self.data.iter().copied().fold(f32::MIN, f32::max)
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.w + x] as f64
    }

    /// Bilinear sample; `px`/`py` address pixel corners as the Python helper does.
    #[inline]
    pub fn sample(&self, px: f64, py: f64) -> f64 {
        let (ix, iy) = (px as isize, py as isize);
        let (fx, fy) = (px - ix as f64, py - iy as f64);
        self.bilinear(ix, iy, fx, fy)
    }

    /// Bilinear sample with pixel centres at half-integers (used by LIC).
    #[inline]
    pub fn sample_centered(&self, px: f64, py: f64) -> f64 {
        let (x0, y0) = ((px - 0.5).floor(), (py - 0.5).floor());
        self.bilinear(x0 as isize, y0 as isize, px - 0.5 - x0, py - 0.5 - y0)
    }

    #[inline]
    fn bilinear(&self, ix: isize, iy: isize, fx: f64, fy: f64) -> f64 {
        let cx = |v: isize| v.clamp(0, self.w as isize - 1) as usize;
        let cy = |v: isize| v.clamp(0, self.h as isize - 1) as usize;
        let (x0, x1, y0, y1) = (cx(ix), cx(ix + 1), cy(iy), cy(iy + 1));
        self.at(x0, y0) * (1.0 - fx) * (1.0 - fy)
            + self.at(x1, y0) * fx * (1.0 - fy)
            + self.at(x0, y1) * (1.0 - fx) * fy
            + self.at(x1, y1) * fx * fy
    }

    /// Separable convolution with odd-length kernels.
    fn convolve(&self, kx: &[f32], ky: &[f32]) -> Self {
        let (w, h) = (self.w, self.h);
        let (rx, ry) = (kx.len() / 2, ky.len() / 2);
        let mut tmp = vec![0f32; w * h];
        tmp.par_chunks_mut(w).zip(self.data.par_chunks(w)).for_each_init(Vec::new, |pad, (out, row)| {
            pad.clear();
            pad.extend((0..w + 2 * rx).map(|i| row[reflect(i as isize - rx as isize, w)]));
            for (k, c) in kx.iter().enumerate() {
                for (o, v) in out.iter_mut().zip(&pad[k..]) {
                    *o += v * c;
                }
            }
        });
        let mut data = vec![0f32; w * h];
        data.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            for (k, c) in ky.iter().enumerate() {
                let sy = reflect(y as isize + k as isize - ry as isize, h);
                for (o, v) in out.iter_mut().zip(&tmp[sy * w..sy * w + w]) {
                    *o += v * c;
                }
            }
        });
        Self { w, h, data }
    }

    pub fn gaussian(&self, kx: usize, ky: usize, sigma: f64) -> Self {
        self.convolve(&gaussian_kernel(kx, sigma), &gaussian_kernel(ky, sigma))
    }

    /// `cv2.GaussianBlur(float_image, (0, 0), sigma)`: OpenCV picks the kernel size.
    pub fn blur(&self, sigma: f64) -> Self {
        let k = (sigma * 8.0 + 1.0).round_ties_even() as usize | 1;
        self.gaussian(k, k, sigma)
    }

    /// `cv2.GaussianBlur` on an 8-bit image. OpenCV rounds the kernel to whole 256ths, carrying
    /// each rounding error to the next weight; the sums below stay exact in `f32`.
    pub fn gaussian_u8(&self, k: usize, sigma: f64) -> Self {
        let mut kernel = vec![0f32; k];
        let (mut carry, mut rest) = (0.0, 256.0);
        for (i, v) in gaussian_weights(k, sigma).iter().take(k / 2).enumerate() {
            let exact = v * 256.0 + carry;
            let whole = exact.round_ties_even();
            carry = exact - whole;
            rest -= 2.0 * whole;
            (kernel[i], kernel[k - 1 - i]) = (whole as f32, whole as f32);
        }
        kernel[k / 2] = rest as f32;
        self.convolve(&kernel, &kernel).map(|v| ((v as u32 + 32768) >> 16) as f32)
    }

    /// `cv2.adaptiveThreshold` (Gaussian, binary): true where a pixel beats its neighbourhood mean minus `c`.
    pub fn above_local_mean(&self, block: usize, c: f64) -> Vec<bool> {
        // OpenCV repeats the border pixel here, so pad by hand before blurring.
        let r = block / 2;
        let (pw, ph) = (self.w + 2 * r, self.h + 2 * r);
        let clamp = |v: usize, n: usize| v.saturating_sub(r).min(n - 1);
        let data = (0..pw * ph).map(|i| self.data[clamp(i / pw, self.h) * self.w + clamp(i % pw, self.w)]).collect();
        let padded = Self { w: pw, h: ph, data };
        let small: &[f32] = match block {
            3 => &[0.25, 0.5, 0.25],
            5 => &[0.0625, 0.25, 0.375, 0.25, 0.0625],
            7 => &[0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
            _ => &[],
        };
        let mean = if small.is_empty() {
            padded.gaussian(block, block, 0.3 * ((block - 1) as f64 * 0.5 - 1.0) + 0.8)
        } else {
            padded.convolve(small, small)
        };
        let c = c.round_ties_even() as f32;
        (0..self.w * self.h)
            .map(|i| self.data[i] - mean.data[(i / self.w + r) * pw + i % self.w + r].round_ties_even() > -c)
            .collect()
    }

    /// Sobel derivatives (d/dx, d/dy) for kernel size 3 or 5.
    pub fn sobel(&self, ksize: usize) -> (Self, Self) {
        let (s, d): (&[f32], &[f32]) = match ksize {
            3 => (&[1.0, 2.0, 1.0], &[-1.0, 0.0, 1.0]),
            _ => (&[1.0, 4.0, 6.0, 4.0, 1.0], &[-1.0, -2.0, 0.0, 2.0, 1.0]),
        };
        (self.convolve(d, s), self.convolve(s, d))
    }

    /// `cv2.resize(..., INTER_AREA)` for shrinking an 8-bit image.
    pub fn shrink_area(&self, nw: usize, nh: usize) -> Self {
        self.shrink_area_f32(nw, nh).map(f32::round)
    }

    /// `cv2.resize(..., INTER_AREA)` for shrinking a float image.
    pub fn shrink_area_f32(&self, nw: usize, nh: usize) -> Self {
        let weights = |n: usize, m: usize| -> Vec<Vec<(usize, f64)>> {
            let scale = n as f64 / m as f64;
            (0..m)
                .map(|i| {
                    let (a, b) = (i as f64 * scale, ((i + 1) as f64 * scale).min(n as f64));
                    (a as usize..(b.ceil() as usize).min(n))
                        .map(|p| (p, ((p + 1) as f64).min(b) - (p as f64).max(a)))
                        .map(|(p, c)| (p, c / (b - a)))
                        .collect()
                })
                .collect()
        };
        let (wx, wy) = (weights(self.w, nw), weights(self.h, nh));
        let data = wy
            .par_iter()
            .flat_map_iter(|ys| {
                wx.iter().map(move |xs| {
                    let sum: f64 = ys.iter().map(|(y, cy)| cy * xs.iter().map(|(x, cx)| cx * self.at(*x, *y)).sum::<f64>()).sum();
                    sum as f32
                })
            })
            .collect();
        Self { w: nw, h: nh, data }
    }

    /// Pillow's `resize((nw, nh), LANCZOS)` for an 8-bit image.
    pub fn lanczos(&self, nw: usize, nh: usize) -> Self {
        // For each new pixel: the first old pixel and the weights, in 22-bit fixed point.
        let weights = |n: usize, m: usize| -> Vec<(usize, Vec<i64>)> {
            let scale = n as f64 / m as f64;
            let wide = scale.max(1.0);
            let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * PI).sin() / (x * PI) };
            let lobe = |x: f64| if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
            (0..m)
                .map(|i| {
                    let c = (i as f64 + 0.5) * scale;
                    let (a, b) = ((c - 3.0 * wide + 0.5).max(0.0) as usize, ((c + 3.0 * wide + 0.5) as usize).min(n));
                    let k: Vec<f64> = (a..b).map(|x| lobe((x as f64 - c + 0.5) * (1.0 / wide))).collect();
                    let sum: f64 = k.iter().sum();
                    (a, k.iter().map(|v| (v / sum * (1 << 22) as f64).round() as i64).collect())
                })
                .collect()
        };
        let pass = |k: &(usize, Vec<i64>), old: &dyn Fn(usize) -> f32| {
            let sum: i64 = k.1.iter().enumerate().map(|(i, v)| v * old(k.0 + i) as i64).sum();
            ((sum + (1 << 21)) >> 22).clamp(0, 255) as f32
        };
        let (wx, wy) = (weights(self.w, nw), weights(self.h, nh));
        let wide: Vec<f32> = (0..self.h).flat_map(|y| wx.iter().map(move |k| (y, k))).map(|(y, k)| pass(k, &|x| self.data[y * self.w + x])).collect();
        let data = wy.iter().flat_map(|k| (0..nw).map(move |x| (x, k))).map(|(x, k)| pass(k, &|y| wide[y * nw + x])).collect();
        Self { w: nw, h: nh, data }
    }

    /// `cv2.Canny` (3x3 Sobel, L1 magnitude) on an 8-bit image: 255 on edges, else 0.
    pub fn canny(&self, low: f64, high: f64) -> Self {
        let (w, h) = (self.w as isize, self.h as isize);
        let (low, high) = (low.min(high).floor() as i32, low.max(high).floor() as i32);
        // Canny repeats the border pixel, unlike `sobel`.
        let px = |x: isize, y: isize| self.data[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] as i32;
        let grad: Vec<(i32, i32)> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let dx = px(x + 1, y - 1) + 2 * px(x + 1, y) + px(x + 1, y + 1) - px(x - 1, y - 1) - 2 * px(x - 1, y) - px(x - 1, y + 1);
                let dy = px(x - 1, y + 1) + 2 * px(x, y + 1) + px(x + 1, y + 1) - px(x - 1, y - 1) - 2 * px(x, y - 1) - px(x + 1, y - 1);
                (dx, dy)
            })
            .collect();
        let mag = |x: isize, y: isize| {
            if x < 0 || y < 0 || x >= w || y >= h {
                return 0;
            }
            let (dx, dy) = grad[(y * w + x) as usize];
            dx.abs() + dy.abs()
        };
        // 0 = not an edge, 1 = weak, 2 = strong.
        let mut state: Vec<u8> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y, m) = (i % w, i / w, mag(i % w, i / w));
                if m <= low {
                    return 0;
                }
                let (dx, dy) = grad[i as usize];
                let (ax, ay) = (dx.abs() as i64, (dy.abs() as i64) << 15);
                let tg22 = ax * 13573;
                let peak = if ay < tg22 {
                    m > mag(x - 1, y) && m >= mag(x + 1, y)
                } else if ay > tg22 + (ax << 16) {
                    m > mag(x, y - 1) && m >= mag(x, y + 1)
                } else {
                    let s = if (dx ^ dy) < 0 { -1 } else { 1 };
                    m > mag(x - s, y - 1) && m > mag(x + s, y + 1)
                };
                if peak { 1 + (m > high) as u8 } else { 0 }
            })
            .collect();
        let mut stack: Vec<isize> = (0..w * h).filter(|i| state[*i as usize] == 2).collect();
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            for ny in (y - 1).max(0)..=(y + 1).min(h - 1) {
                for nx in (x - 1).max(0)..=(x + 1).min(w - 1) {
                    let n = ny * w + nx;
                    if state[n as usize] == 1 {
                        state[n as usize] = 2;
                        stack.push(n);
                    }
                }
            }
        }
        Self { w: self.w, h: self.h, data: state.iter().map(|s| if *s == 2 { 255.0 } else { 0.0 }).collect() }
    }

    /// Distance in pixels from each pixel to the nearest marked one, like
    /// `cv2.distanceTransform(..., DIST_L2, 5)`: steps of 1, 1.4 and 2.1969.
    pub fn distance_to(marked: &[bool], w: usize, h: usize) -> Self {
        const STEPS: [(isize, isize, u32); 8] = [
            (-1, -2, 143_976), (1, -2, 143_976), (-2, -1, 143_976), (-1, -1, 91_750),
            (0, -1, 65_536), (1, -1, 91_750), (2, -1, 143_976), (-1, 0, 65_536),
        ];
        let mut d: Vec<u32> = marked.iter().map(|m| if *m { 0 } else { u32::MAX / 2 }).collect();
        // Down the picture looking back, then up it looking ahead.
        for (dir, i) in (0..w * h).map(|i| (1, i)).chain((0..w * h).rev().map(|i| (-1, i))) {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            for (dx, dy, cost) in STEPS {
                let (nx, ny) = (x + dx * dir, y + dy * dir);
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    d[i] = d[i].min(d[ny as usize * w + nx as usize] + cost);
                }
            }
        }
        Self { w, h, data: d.iter().map(|v| *v as f32 / 65536.0).collect() }
    }

    /// Brightness, contrast, blur and invert exactly as each image generator applies them.
    pub fn adjusted(&self, brightness: f64, contrast: f64, blur: f64, invert: bool) -> Self {
        let mut img = self.clone();
        if brightness != 0.0 {
            let d = (brightness * 2.55).trunc() as f32;
            img = img.map(|v| (v + d).clamp(0.0, 255.0));
        }
        if contrast != 0.0 {
            let c = contrast * 2.55;
            let f = (259.0 * (c + 255.0) / (255.0 * (259.0 - c))) as f32;
            img = img.map(|v| (f * (v - 128.0) + 128.0).clamp(0.0, 255.0).trunc());
        }
        if blur > 0.0 {
            img = img.gaussian_u8((blur * 3.0) as usize | 1, blur);
        }
        if invert {
            img = img.map(|v| 255.0 - v);
        }
        img
    }
}

fn gaussian_kernel(n: usize, sigma: f64) -> Vec<f32> {
    gaussian_weights(n, sigma).iter().map(|v| *v as f32).collect()
}

fn gaussian_weights(n: usize, sigma: f64) -> Vec<f64> {
    let c = (n - 1) as f64 / 2.0;
    let k: Vec<f64> = (0..n).map(|i| (-(i as f64 - c).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = k.iter().sum();
    k.iter().map(|v| v / sum).collect()
}

/// Edge Tangent Flow: iteratively smoothed unit vectors that run along edges.
pub fn compute_etf(grey: &Raster, sigma: f64, iterations: usize) -> (Raster, Raster) {
    const EPS: f32 = 1e-8;
    let (gx, gy) = grey.sobel(5);
    let mag = gx.zip(&gy, |a, b| (a * a + b * b).sqrt());
    let unit = |v: &Raster, m: &Raster, sign: f32| v.zip(m, |v, m| if m > EPS { sign * v / (m + EPS) } else { 0.0 });
    let (mut tx, mut ty) = (unit(&gy, &mag, -1.0), unit(&gx, &mag, 1.0));
    let peak = mag.max();
    let mut weight = mag.map(|m| m / (peak + EPS));
    let sigma = sigma.max(0.5);
    let k = 2 * ((2.5 * sigma).round_ties_even() as usize).max(2) + 1;
    for _ in 0..iterations.max(1) {
        let sx = tx.zip(&weight, |a, b| a * b).gaussian(k, k, sigma);
        let sy = ty.zip(&weight, |a, b| a * b).gaussian(k, k, sigma);
        let m = sx.zip(&sy, |a, b| (a * a + b * b).sqrt());
        tx = unit(&sx, &m, 1.0);
        ty = unit(&sy, &m, 1.0);
        let sw = weight.gaussian(k, k, sigma);
        let peak = sw.max();
        weight = sw.map(|m| m / (peak + EPS));
    }
    (tx, ty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_contrast_matches_numpy() {
        let v = |i: usize| (20 + i * 37 % 201) as u8;
        let img = Colour { w: 10, h: 10, data: (0..100).map(|i| [v(i * 3), v(i * 3 + 1), v(i * 3 + 2)]).collect() }.auto_contrast();
        assert_eq!(img.data[..3], [[0, 46, 94], [141, 189, 236], [26, 73, 121]]);
        assert_eq!(img.data.iter().flatten().map(|v| *v as u32).sum::<u32>(), 38029);
        assert_eq!(img.grey().data.iter().sum::<f32>(), 12642.0);
    }

    #[test]
    fn lanczos_matches_pillow() {
        let data = (0..17 * 23).map(|i| (i % 23, i / 23)).map(|(x, y)| ((x * x * 7 + y * 31 + x * y) % 256) as f32).collect();
        let img = Raster { w: 23, h: 17, data };
        for (w, h, sum, first) in [(9, 5, 5785.0, [39.0, 137.0, 148.0, 122.0, 130.0, 145.0]), (40, 11, 56445.0, [9.0, 10.0, 15.0, 25.0, 39.0, 60.0])] {
            let out = img.lanczos(w, h).data;
            assert_eq!(out[..6], first);
            assert_eq!(out.iter().sum::<f32>(), sum);
        }
    }

    #[test]
    fn distances_match_opencv() {
        // cv2.distanceTransform with one zero pixel at (1, 0) of a 4x3 image.
        let mut marked = [false; 12];
        marked[1] = true;
        let d = Raster::distance_to(&marked, 4, 3);
        let want = [1.0, 0.0, 1.0, 2.0, 1.4, 1.0, 1.4, 2.1969, 2.1969, 2.0, 2.1969, 2.8];
        assert!(d.data.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4), "{:?}", d.data);
    }
}
