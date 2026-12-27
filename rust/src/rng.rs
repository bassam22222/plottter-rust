//! Bit-exact ports of the generators behind `numpy.random.default_rng` and
//! Python's `random.Random`, so a seed draws the same art as the Python app.

use std::sync::LazyLock;

/// NumPy's PCG64 (XSL-RR 128/64) seeded through `SeedSequence`.
pub struct Pcg64 {
    state: u128,
    inc: u128,
    /// High half of the last 64-bit draw, kept for the next 32-bit one.
    spare: Option<u32>,
}

const PCG_MULT: u128 = 0x2360ED051FC65DA44385DF649FCCF645;

impl Pcg64 {
    pub fn new(seed: u64) -> Self {
        let w = seed_sequence(seed);
        let s = ((w[0] as u128) << 64) | w[1] as u128;
        let i = ((w[2] as u128) << 64) | w[3] as u128;
        let mut r = Self { state: 0, inc: (i << 1) | 1, spare: None };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    fn next_u64(&mut self) -> u64 {
        self.step();
        let xored = (self.state >> 64) as u64 ^ self.state as u64;
        xored.rotate_right((self.state >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        self.spare.take().unwrap_or_else(|| {
            let v = self.next_u64();
            self.spare = Some((v >> 32) as u32);
            v as u32
        })
    }

    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// `Generator.permutation(n)` for n below 2^32.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            // Draw just enough bits and retry until the value is in 0..=i.
            let mask = usize::MAX >> i.leading_zeros();
            let j = loop {
                let v = self.next_u32() as usize & mask;
                if v <= i {
                    break v;
                }
            };
            out.swap(i, j);
        }
        out
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.random()
    }

    /// `Generator.choice(n, size, replace=False)`.
    pub fn sample(&mut self, n: usize, size: usize) -> Vec<usize> {
        let (mut out, first) = if n > 10_000 && size > n / 50 {
            ((0..n).collect::<Vec<_>>(), (n - size).max(1))
        } else {
            // Floyd's algorithm.
            let mut seen = std::collections::HashSet::with_capacity(size);
            let mut pick = |j: usize| {
                let v = self.below(j as u32 + 1);
                let v = if seen.contains(&v) { j } else { v };
                seen.insert(v);
                v
            };
            ((n - size..n).map(&mut pick).collect(), 1)
        };
        for i in (first..out.len()).rev() {
            let j = self.below(i as u32 + 1);
            out.swap(i, j);
        }
        out.split_off(out.len() - size)
    }

    /// `Generator.integers(0, n)` for n from 1 to 2^32 - 1.
    pub fn below(&mut self, n: u32) -> usize {
        if n == 1 {
            return 0; // NumPy draws nothing here
        }
        let reject = n.wrapping_neg() % n;
        loop {
            let m = self.next_u32() as u64 * n as u64;
            if m as u32 >= reject {
                return (m >> 32) as usize;
            }
        }
    }

    /// `Generator.standard_normal()`: a 256-layer ziggurat.
    pub fn normal(&mut self) -> f64 {
        const EDGE: f64 = 3.6541528853610088;
        let (ki, wi, fi) = &*ZIGGURAT;
        loop {
            let r = self.next_u64();
            let (i, sign, r) = ((r & 0xff) as usize, r >> 8 & 1, r >> 9 & 0xf_ffff_ffff_ffff);
            let x = r as f64 * wi[i] * if sign == 1 { -1.0 } else { 1.0 };
            if r < ki[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let a = -(-self.random()).ln_1p() / EDGE;
                    let b = -(-self.random()).ln_1p();
                    if b + b > a * a {
                        return if r >> 8 & 1 == 1 { -(EDGE + a) } else { EDGE + a };
                    }
                }
            }
            if (fi[i - 1] - fi[i]) * self.random() + fi[i] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    /// `Generator.choice(len(p), size, replace=True, p=p)`; `p` need not be normalised.
    pub fn choice_repeated(&mut self, p: &[f64], size: usize) -> Vec<usize> {
        let mut acc = 0.0;
        let cdf: Vec<f64> = p.iter().map(|v| { acc += v; acc }).collect();
        (0..size)
            .map(|_| {
                let v = self.random() * acc;
                cdf.partition_point(|c| *c <= v).min(p.len() - 1)
            })
            .collect()
    }

    /// `Generator.choice(len(p), size, replace=False, p=p)`.
    pub fn choice_weighted(&mut self, p: &[f64], size: usize) -> Vec<usize> {
        let mut p = p.to_vec();
        let mut found: Vec<usize> = Vec::with_capacity(size);
        let size = size.min(p.iter().filter(|v| **v > 0.0).count());
        while found.len() < size {
            let x: Vec<f64> = (0..size - found.len()).map(|_| self.random()).collect();
            for &i in &found {
                p[i] = 0.0;
            }
            let mut acc = 0.0;
            let mut cdf: Vec<f64> = p.iter().map(|v| { acc += v; acc }).collect();
            let total = acc;
            cdf.iter_mut().for_each(|v| *v /= total);
            let mut seen = std::collections::HashSet::new();
            for v in x {
                let i = cdf.partition_point(|c| *c <= v).min(p.len() - 1);
                if seen.insert(i) {
                    found.push(i);
                }
            }
        }
        found
    }
}

/// Layer limits, widths and heights for `Pcg64::normal` (Marsaglia and Tsang).
static ZIGGURAT: LazyLock<([u64; 256], [f64; 256], [f64; 256])> = LazyLock::new(|| {
    const AREA: f64 = 0.00492867323397465524494;
    let m = (1u64 << 52) as f64;
    let height = |x: f64| (-0.5 * x * x).exp();
    let (mut ki, mut wi, mut fi) = ([0; 256], [0.0; 256], [1.0; 256]);
    let mut x = 3.6541528853610088;
    let base = AREA / height(x);
    ki[0] = (x / base * m) as u64;
    wi[0] = base / m;
    (wi[255], fi[255]) = (x / m, height(x));
    for i in (1..255).rev() {
        let next = (-2.0 * (AREA / x + height(x)).ln()).sqrt();
        ki[i + 1] = (next / x * m) as u64;
        x = next;
        (wi[i], fi[i]) = (x / m, height(x));
    }
    (ki, wi, fi)
});

fn seed_sequence(seed: u64) -> [u64; 4] {
    const MULT_A: u32 = 0x931e8875;
    const MULT_B: u32 = 0x58f38ded;
    fn hashmix(v: u32, h: &mut u32) -> u32 {
        let v = v ^ *h;
        *h = h.wrapping_mul(MULT_A);
        let v = v.wrapping_mul(*h);
        v ^ (v >> 16)
    }
    fn mix(x: u32, y: u32) -> u32 {
        let r = x.wrapping_mul(0xca01f9dd).wrapping_sub(y.wrapping_mul(0x4973f715));
        r ^ (r >> 16)
    }
    let entropy = [seed as u32, (seed >> 32) as u32, 0, 0];
    let mut h = 0x43b0d7e5u32;
    let mut pool = entropy.map(|e| hashmix(e, &mut h));
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut h));
            }
        }
    }
    let mut h = 0x8b51f9ddu32;
    let mut out = [0u32; 8];
    for (i, o) in out.iter_mut().enumerate() {
        let v = pool[i % 4] ^ h;
        h = h.wrapping_mul(MULT_B);
        let v = v.wrapping_mul(h);
        *o = v ^ (v >> 16);
    }
    std::array::from_fn(|i| out[2 * i] as u64 | (out[2 * i + 1] as u64) << 32)
}

/// CPython's `random.Random(seed)` (MT19937) for non-negative seeds below 2^32.
pub struct PyRandom {
    mt: [u32; 624],
    idx: usize,
}

impl PyRandom {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = 19650218;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        let mut i = 1;
        for _ in 0..624 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525)).wrapping_add(seed);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x80000000;
        Self { mt, idx: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.idx == 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x80000000) | (self.mt[(k + 1) % 624] & 0x7fffffff);
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908b0df } else { 0 };
            }
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }

    /// `Random.randint(0, 2**31)`, the way the generators derive NumPy seeds.
    pub fn numpy_seed(&mut self) -> u64 {
        loop {
            let v = self.next_u32();
            if v <= 1 << 31 {
                return v as u64;
            }
        }
    }

    /// `Random.randrange(n)`, which also picks for `Random.choice`.
    pub fn below(&mut self, n: u32) -> usize {
        loop {
            let v = self.next_u32() >> n.leading_zeros();
            if v < n {
                return v as usize;
            }
        }
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        lo + (hi - lo) * ((a * 67108864.0 + b) / 9007199254740992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normals_and_integers_match_numpy() {
        let mut r = Pcg64::new(5);
        let n: Vec<f64> = (0..200_000).map(|_| r.normal()).collect();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} {b}");
        close(n[0], -0.8019314252534474);
        close(n[199_999], -0.5297185494771829);
        close(n.iter().fold(0.0, |m, v| v.abs().max(m)), 4.820175842608121);
        close(n.iter().sum(), 365.9578149829071);
        assert_eq!(r.below(1_000_003), 637722);
        let mut r = Pcg64::new(5);
        assert_eq!([0; 6].map(|_| r.below(7)), [4, 5, 0, 5, 3, 3]);
    }

    #[test]
    fn matches_numpy_default_rng_42() {
        let mut r = Pcg64::new(42);
        assert_eq!([r.random(), r.random()], [0.7739560485559633, 0.4388784397520523]);
    }

    #[test]
    fn matches_numpy_permutation() {
        let mut r = Pcg64::new(42);
        r.random();
        assert_eq!(r.permutation(12), [0, 8, 7, 10, 9, 3, 6, 5, 2, 4, 11, 1]);
        assert_eq!(r.permutation(5), [1, 4, 2, 3, 0]);
    }

    #[test]
    fn matches_python_random_42() {
        let mut r = PyRandom::new(42);
        assert_eq!([r.uniform(0.0, 1.0), r.uniform(0.0, 1.0)], [0.6394267984578837, 0.025010755222666936]);
    }
}
