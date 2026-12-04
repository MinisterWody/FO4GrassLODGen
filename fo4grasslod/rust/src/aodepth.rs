//! The depth renders of the ambient-occlusion occluder: `ao._render_depths`'s loop
//! over directions and triangles, with numpy's arithmetic in numpy's order.
//!
//! The vertices' places in every render (`sx`, `sy`, `dep`, direction by direction) come from
//! Python, which works them out with the same numpy calls for both twins; the loop here is what
//! was slow (a few numpy calls per triangle and direction).

#![allow(clippy::neg_cmp_op_on_partial_ord)] // NaN fails these tests, as in numpy

use crate::par;

/// The alpha test of `billboard._alpha_test`: the texture's alpha (bytes; the Python reads the
/// same numbers as float32), the texels whose bilinear sample can reach the threshold (one bit a
/// texel, bit i of word i / 64: a 2048 x 2048 texture's is 512 KiB, where most samples stop),
/// and the material's numbers.
pub struct AlphaTest<'a> {
    pub alpha: &'a [u8],
    pub bits: &'a [u64],
    pub w: usize,
    pub h: usize,
    pub tile_u: bool,
    pub tile_v: bool,
    pub alpha_mul: f64,
    pub threshold: f64,
    pub uv: &'a [f64], // vertices x 2
}

/// `x.floor()` without the C runtime's floorf (the default x86-64 target has no SSE4.1 round):
/// exact, -0 and NaN included.
#[inline]
fn floor32(x: f32) -> f32 {
    if !(x.abs() < 8388608.0) || x == 0.0 {
        return x.floor(); // whole already (2^23 and over), NaN, or a zero of either sign
    }
    let t = x as i32 as f32;
    if t > x {
        t - 1.0
    } else {
        t
    }
}

#[inline]
fn wrap(u: f32, tile: bool) -> f32 {
    if tile {
        u - floor32(u)
    } else {
        u.clamp(0.0, 1.0) // np.clip(u, 0.0, 1.0): NaN stays NaN
    }
}

impl AlphaTest<'_> {
    /// `alpha * alpha_mul >= threshold` at (u, v); None when an index falls outside (Python
    /// would raise there).
    #[inline]
    fn passes(&self, u: f32, v: f32) -> Option<bool> {
        let w = self.w as i64;
        let h = self.h as i64;
        // float32 * Python int stays float32
        let x = wrap(u, self.tile_u) * ((self.w - 1) as f32);
        let y = wrap(v, self.tile_v) * ((self.h - 1) as f32);
        let x0f = floor32(x);
        let y0f = floor32(y);
        if !(x0f.is_finite() && y0f.is_finite()) {
            return None;
        }
        let x0 = x0f as i32 as i64;
        let y0 = y0f as i32 as i64;
        let i00 = y0 * w + x0;
        let n = self.alpha.len() as i64;
        // numpy indexing: negative counts from the end
        let at = |i: i64| -> Option<usize> {
            if i >= 0 && i < n {
                Some(i as usize)
            } else if i < 0 && i >= -n {
                Some((i + n) as usize)
            } else {
                None
            }
        };
        let c = at(i00)?;
        if self.bits[c >> 6] >> (c & 63) & 1 == 0 {
            return Some(false);
        }
        let dx = (x0 + 1).min(w - 1) - x0;
        let dy = ((y0 + 1).min(h - 1) - y0) * w;
        // float32 - int32 promotes to float64
        let fx = x as f64 - x0 as f64;
        let fy = y as f64 - y0 as f64;
        let t = |i: i64| -> Option<f64> { Some(self.alpha[at(i)?] as f64) };
        let a = t(i00)? * (1.0 - fx) + t(i00 + dx)? * fx;
        let b = t(i00 + dy)? * (1.0 - fx) + t(i00 + dy + dx)? * fx;
        let mut alpha = a * (1.0 - fy) + b * fy;
        alpha *= self.alpha_mul;
        Some(alpha >= self.threshold)
    }
}

/// Renders every direction into `out` (directions x size x size, preset to -inf by the caller).
/// `sx`, `sy`, `dep`: directions x vertices. Returns false when the alpha test met an index
/// outside the texture.
#[allow(clippy::too_many_arguments)]
pub fn depths(
    n_dir: usize,
    size: usize,
    n_vert: usize,
    sx: &[f64],
    sy: &[f64],
    dep: &[f64],
    tris: &[i64],
    test: Option<&AlphaTest>,
    out: &mut [f32],
    threads: usize,
) -> bool {
    let shared = par::Shared::new(out);
    let failed = std::sync::atomic::AtomicBool::new(false);
    par::ranges(n_dir, threads, 1, |start, stop| {
        for k in start..stop {
            // each direction writes only its own render
            let z =
                unsafe { std::slice::from_raw_parts_mut(shared.get(k * size * size), size * size) };
            let row = k * n_vert;
            if !one(
                size,
                &sx[row..row + n_vert],
                &sy[row..row + n_vert],
                &dep[row..row + n_vert],
                tris,
                test,
                z,
            ) {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    !failed.load(std::sync::atomic::Ordering::Relaxed)
}

fn one(
    size: usize,
    sx: &[f64],
    sy: &[f64],
    dep: &[f64],
    tris: &[i64],
    test: Option<&AlphaTest>,
    z: &mut [f32],
) -> bool {
    let last = size as i64 - 1;
    for t in tris.chunks_exact(3) {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (x0, x1, x2) = (sx[i0], sx[i1], sx[i2]);
        let (y0, y1, y2) = (sy[i0], sy[i1], sy[i2]);
        let den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if den.abs() < 1e-9 {
            continue;
        }
        let minx = 0i64.max(py_min3(x0, x1, x2).floor() as i64);
        let maxx = last.min(py_max3(x0, x1, x2).ceil() as i64);
        let miny = 0i64.max(py_min3(y0, y1, y2).floor() as i64);
        let maxy = last.min(py_max3(y0, y1, y2).ceil() as i64);
        if minx > maxx || miny > maxy {
            continue;
        }
        let (d0, d1, d2) = (dep[i0], dep[i1], dep[i2]);
        let a0 = y1 - y2;
        let b0 = x2 - x1;
        let a1 = y2 - y0;
        let b1 = x0 - x2;
        for gy in miny..=maxy {
            let fy = gy as f64 + 0.5;
            let ry = fy - y2;
            let zrow = gy as usize * size;
            for gx in minx..=maxx {
                let fx = gx as f64 + 0.5;
                let rx = fx - x2;
                let w0 = (a0 * rx + b0 * ry) / den;
                let w1 = (a1 * rx + b1 * ry) / den;
                let w2 = 1.0 - w0 - w1;
                if !(w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) {
                    continue;
                }
                let d = (w0 * d0 + w1 * d1 + w2 * d2) as f32;
                let cell = &mut z[zrow + gx as usize];
                if !(d > *cell) {
                    continue;
                }
                if let Some(at) = test {
                    let u = (w0 * at.uv[i0 * 2] + w1 * at.uv[i1 * 2] + w2 * at.uv[i2 * 2]) as f32;
                    let v = (w0 * at.uv[i0 * 2 + 1]
                        + w1 * at.uv[i1 * 2 + 1]
                        + w2 * at.uv[i2 * 2 + 1]) as f32;
                    match at.passes(u, v) {
                        Some(true) => {}
                        Some(false) => continue,
                        None => return false,
                    }
                }
                *cell = d;
            }
        }
    }
    true
}

/// Python's min(a, b, c): the first of the smallest (NaN comparisons are false).
#[inline]
fn py_min3(a: f64, b: f64, c: f64) -> f64 {
    let mut m = a;
    if b < m {
        m = b;
    }
    if c < m {
        m = c;
    }
    m
}

#[inline]
fn py_max3(a: f64, b: f64, c: f64) -> f64 {
    let mut m = a;
    if b > m {
        m = b;
    }
    if c > m {
        m = c;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor32_is_floor() {
        let mut x = 0x1234_5678u32;
        let specials = [
            0.0f32,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            8388607.5,
            -8388607.5,
            8388608.0,
            -8388609.0,
            1e30,
            -1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            -1e-45,
        ];
        let check = |v: f32| {
            let (a, b) = (floor32(v), v.floor());
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{v}: {a} / {b}"
            );
        };
        for v in specials {
            check(v);
        }
        for _ in 0..2_000_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            check(f32::from_bits(x));
            check((x as f32 / u32::MAX as f32) * 4096.0 - 2048.0);
        }
    }
}
