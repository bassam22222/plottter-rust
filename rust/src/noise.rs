//! Perlin noise, matching the Python `noise` library.

/// `noise.pnoise2(x, y, base=seed)` for positive coordinates, in single precision like the
/// original. Seeds repeat every 256.
pub fn perlin(x: f64, y: f64, seed: usize) -> f64 {
    let (x, y, seed) = (x as f32, y as f32, seed & 255);
    let hash = |i: usize| if i < 512 { MIX[i & 255] } else { BEYOND[i - 512] } as usize;
    let (i, j) = (x.floor() as usize, y.floor() as usize);
    let (x, y) = (x.fract(), y.fract());
    let slope = |di: usize, dj: usize| {
        let (x, y) = (x - di as f32, y - dj as f32);
        let corner = hash(hash(((i + di) & 255) + seed) + ((j + dj) & 255) + seed);
        let (gx, gy) = GRADIENTS[hash(corner) & 15];
        x * gx + y * gy
    };
    let ease = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let mix = |t: f32, a: f32, b: f32| a + t * (b - a);
    let (fx, fy) = (ease(x), ease(y));
    mix(fy, mix(fx, slope(0, 0), slope(1, 0)), mix(fx, slope(0, 1), slope(1, 1))) as f64
}

/// Several layers of `perlin`, each twice as fine and half as strong as the one before.
pub fn layered(x: f64, y: f64, layers: i32, seed: usize) -> f64 {
    let (mut sum, mut most, mut strength, mut scale) = (0f32, 0f32, 1f32, 1f64);
    for _ in 0..layers {
        sum += perlin(x * scale, y * scale, seed) as f32 * strength;
        most += strength;
        strength *= 0.5;
        scale *= 2.0;
    }
    (sum / most) as f64
}

#[rustfmt::skip]
const GRADIENTS: [(f32, f32); 16] = [
    (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 0.0),
    (0.0, 1.0), (0.0, -1.0), (0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (0.0, 1.0),
];

/// Ken Perlin's permutation as the `noise` library ships it: entry 180 is 19 there, not 9.
#[rustfmt::skip]
const MIX: [u8; 256] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225,
    140, 36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148,
    247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32,
    57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122,
    60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54,
    65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169,
    200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64,
    52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212,
    207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213,
    119, 248, 152, 2, 44, 154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9,
    129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104,
    218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241,
    81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157,
    184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93,
    222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180,
];

/// The library's table is too short for large seeds and coordinates: it reads on into whatever
/// comes next in memory. These are those bytes, because presets such as Flow Field's Turbulent
/// get part of their look from them.
#[rustfmt::skip]
const BEYOND: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63,
    0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 191,
    0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 191, 0, 0, 128, 63,
    0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 191, 0, 0, 128, 191,
    0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 63, 0, 0, 128, 63,
    0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 63, 0, 0, 128, 191,
    0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 191, 0, 0, 128, 63,
    0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 191, 0, 0, 128, 191,
    0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 63,
    0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 191,
    0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 63,
    0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 191,
    0, 0, 128, 191, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 63,
    0, 0, 128, 191, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 128, 191,
    0, 0, 128, 191, 0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 63,
    0, 0, 128, 191, 0, 0, 0, 0, 0, 0, 128, 191, 0, 0, 128, 191,
];

#[cfg(test)]
mod tests {
    #[test]
    fn perlin_matches_the_noise_library() {
        for (x, y, want) in [(0.0, 0.0, 0.0), (0.3, 0.7, -0.04138058423995972), (300.1, 300.4, -0.29737627506256104)] {
            assert!((super::perlin(x, y, 42) - want).abs() < 1e-6, "{x} {y}");
        }
    }

    #[test]
    fn layers_match_the_noise_library() {
        for (x, y, n, want) in [(0.37, 2.21, 1, -0.3083586096763611), (0.37, 2.21, 4, -0.17971378564834595), (1.9, 2.87, 3, -0.09787388145923615)] {
            assert!((super::layered(x, y, n, 42) - want).abs() < 1e-6, "{x} {y} {n}");
        }
    }

    #[test]
    fn large_seeds_read_on_like_the_library() {
        for (x, y, n, seed, want) in [(3.7, 221.3, 1, 200, 0.31063857674598694), (90.37, 52.21, 4, 255, 0.2219618260860443), (0.37, 2.21, 3, 250, -0.04688354954123497)] {
            assert!((super::layered(x, y, n, seed) - want).abs() < 1e-6, "{x} {y} {n} {seed}");
        }
    }
}
