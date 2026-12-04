//! The brightness rounds of `shading.apply_a8_diffuse`: twelve times, the visible
//! texels' mean colour, the scale that takes it to the target, and every texel multiplied by
//! it and clipped to 0..1. numpy's arithmetic in numpy's order: the mean of an (n, 3) float32
//! array along its first axis in float64 is a running sum per channel, divided by n.

/// `np.clip(x, 0.0, 1.0)` of a float32 (NaN stays NaN).
#[inline]
fn clip01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn sums(texels: &[f32]) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for t in texels.chunks_exact(3) {
        s[0] += t[0] as f64;
        s[1] += t[1] as f64;
        s[2] += t[2] as f64;
    }
    s
}

/// The rounds, in place: `shown` the visible texels (n x 3, not empty), `hidden` the others.
/// Returns the scales used (rounds x 3) so the caller could apply them elsewhere.
pub fn rounds(
    shown: &mut [f32],
    hidden: &mut [f32],
    target: [f32; 3],
    rounds: usize,
) -> Vec<[f32; 3]> {
    let n = (shown.len() / 3) as f64;
    let mut total = sums(shown);
    let mut used = Vec::with_capacity(rounds);
    for r in 0..rounds {
        let mut scale = [1.0f32; 3];
        for c in 0..3 {
            let current = (total[c] / n) as f32;
            if current > 1e-8f32 {
                scale[c] = target[c] / current;
            }
        }
        used.push(scale);
        let last = r + 1 == rounds;
        let mut next = [0.0f64; 3];
        for t in shown.chunks_exact_mut(3) {
            for c in 0..3 {
                t[c] = clip01(t[c] * scale[c]);
            }
            if !last {
                next[0] += t[0] as f64;
                next[1] += t[1] as f64;
                next[2] += t[2] as f64;
            }
        }
        total = next;
    }
    for t in hidden.chunks_exact_mut(3) {
        for s in &used {
            for c in 0..3 {
                t[c] = clip01(t[c] * s[c]);
            }
        }
    }
    used
}

/// `shading._srgb_bytes`: numpy's
/// `np.clip(np.floor(_linear_to_srgb(x) * 255.0 + 0.5), 0, 255).astype(np.uint8)` of float32
/// numbers, every step in float32 as numpy does it (its Python-float constants rounded to
/// float32 from their double value, the power from the C runtime's powf, as numpy's float32
/// power loop calls it). False on a NaN (numpy's byte for it is not defined).
pub fn srgb_bytes(m: &crate::libm::Libm, x: &[f32], out: &mut [u8]) -> bool {
    let knee = 0.0031308f64 as f32;
    let slope = 12.92f64 as f32;
    let scale = 1.055f64 as f32;
    let offset = 0.055f64 as f32;
    let gamma = (1.0f64 / 2.4f64) as f32;
    for (o, &v) in out.iter_mut().zip(x) {
        let f = clip01(v);
        if f.is_nan() {
            return false;
        }
        // np.where evaluates both; only the chosen one matters
        let s = if f <= knee {
            f * slope
        } else {
            scale * m.powf(f, gamma) - offset
        };
        let b = (s * 255.0f32 + 0.5f32).floor().clamp(0.0, 255.0);
        *o = b as u8;
    }
    true
}
