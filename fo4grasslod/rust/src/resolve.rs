//! The render's resolve into its canvas: `dds.resolve_fant_keep_coverage_x4_any` and
//! `canvas_opt.bake_material_maps` in Rust.
//!
//! The Python twins stay the reference. They resize float images with Pillow's BOX filter
//! (`Image.resize(..., Resampling.BOX, box=...)`); `resample` is Pillow's float path
//! (Resample.c): `precompute_coeffs` in double, the horizontal pass over the rows the vertical
//! one needs, then the vertical pass (or, as the installed Pillow orders them, the vertical
//! pass first: see `RULE_HEIGHT`), each output a double sum (its taps in order, from 0.0)
//! stored as a float32, and `_resize`'s crop when the box is whole and as large as the output.
//! Here the planes of one image are resized together (interleaved), which changes no sum. The
//! rest is numpy's float32 arithmetic in its order (a Python float meets a float32 array as a
//! float32, NEP 50).

// The negated comparisons keep numpy's answer for NaN (a comparison with NaN is False).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

// numpy's float32 of the Python floats the comparisons use
const EPS_ALPHA: f32 = 1e-8f64 as f32;
const EPS_WEIGHT: f32 = 1e-6f64 as f32;
const EPS_LENGTH: f32 = 1e-8f64 as f32;

/// Pillow's coefficients for one axis: per output, the first input and how many, and the
/// normalised weights (``ksize`` per output).
struct Coeffs {
    bounds: Vec<(usize, usize)>,
    kk: Vec<f64>,
    ksize: usize,
}

fn box_filter(x: f64) -> f64 {
    if x > -0.5 && x <= 0.5 {
        1.0
    } else {
        0.0
    }
}

/// ``precompute_coeffs`` for the BOX filter (support 0.5).
fn coeffs(in_size: usize, in0: f32, in1: f32, out_size: usize) -> Coeffs {
    let mut filterscale = ((in1 - in0) as f64) / out_size as f64;
    let scale = filterscale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = 0.5 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut kk = vec![0.0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    let inv = 1.0 / filterscale;
    for xx in 0..out_size {
        let center = in0 as f64 + (xx as f64 + 0.5) * scale;
        let mut ww = 0.0f64;
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64);
        let taps = (xmax - xmin).clamp(0, ksize as i64) as usize;
        let k = &mut kk[xx * ksize..(xx + 1) * ksize];
        for (x, v) in k.iter_mut().enumerate().take(taps) {
            let w = box_filter(((x as i64 + xmin) as f64 - center + 0.5) * inv);
            *v = w;
            ww += w;
        }
        if ww != 0.0 {
            for v in k.iter_mut().take(taps) {
                *v /= ww;
            }
        }
        bounds.push((xmin as usize, taps));
    }
    Coeffs { bounds, kk, ksize }
}

/// The order of Pillow's two passes, which changed between releases: the Python side
/// finds the installed Pillow's by resizing a few images (`rust.resample_rule`).
/// ``RULE_HORIZONTAL`` (Pillow 12.0 and 12.1): always the horizontal pass first.
/// ``RULE_TALL`` (Pillow 12.2 and 12.3, `Image.resize`): the vertical pass first when the image
/// is more than 100 times as tall as wide and the height shrinks.
/// ``RULE_HEIGHT`` (Pillow 13, `ImagingResampleInner`): the vertical pass first when the height
/// shrinks by more than twice as much as the width.
pub const RULE_HORIZONTAL: u32 = 0;
pub const RULE_TALL: u32 = 1;
pub const RULE_HEIGHT: u32 = 2;
pub const RULES: u32 = 3;

/// Whether Pillow's ``rule`` runs the vertical pass first for this resize.
pub fn vertical_first(rule: u32, w: usize, h: usize, out_w: usize, out_h: usize) -> bool {
    let (w, h, out_w, out_h) = (w as i64, h as i64, out_w as i64, out_h as i64);
    match rule {
        RULE_TALL => h > w * 100 && out_h < h,
        RULE_HEIGHT => (h - out_h) > 0 && (h - out_h) > (w - out_w) * 2,
        _ => false,
    }
}

/// One row of the horizontal pass: each output a double sum of its taps in order, from 0.0,
/// stored as a float32.
#[inline]
fn horizontal_row<const P: usize>(ch: &Coeffs, src: &[f32], dst: &mut [f32]) {
    for (xx, o) in dst.chunks_exact_mut(P).enumerate() {
        let (xmin, taps) = ch.bounds[xx];
        let k = &ch.kk[xx * ch.ksize..xx * ch.ksize + taps];
        let mut ss = [0f64; P];
        for (x, &kx) in k.iter().enumerate() {
            let px = &src[P * (x + xmin)..P * (x + xmin + 1)];
            for p in 0..P {
                ss[p] += px[p] as f64 * kx;
            }
        }
        for p in 0..P {
            o[p] = ss[p] as f32;
        }
    }
}

/// ``Image.fromarray(plane, 'F').resize((out_w, out_h), Image.Resampling.BOX, box=b)`` of ``P``
/// planes of one geometry at once (``w`` x ``h`` each), given row by row, interleaved
/// (``row(y, buf)`` writes ``buf[x * P + p]``), with the passes in the order of Pillow's
/// ``rule``. Returns the resized planes, interleaved (``(yy * out_w + xx) * P + p``).
pub fn resample<const P: usize, F: FnMut(usize, &mut [f32])>(
    w: usize,
    h: usize,
    out_w: usize,
    out_h: usize,
    b: [f32; 4],
    rule: u32,
    mut row: F,
) -> Vec<f32> {
    let mut buf = vec![0f32; P * w];
    // _resize: a whole box as large as the output is a crop
    if b[0] - (b[0] as i32) as f32 == 0.0
        && b[2] - b[0] == out_w as f32
        && b[1] - (b[1] as i32) as f32 == 0.0
        && b[3] - b[1] == out_h as f32
    {
        let (x0, y0) = (b[0] as usize, b[1] as usize);
        let mut out = vec![0f32; P * out_w * out_h];
        for (yy, o) in out.chunks_exact_mut(P * out_w).enumerate() {
            row(y0 + yy, &mut buf);
            o.copy_from_slice(&buf[P * x0..P * (x0 + out_w)]);
        }
        return out;
    }
    let need_h = out_w != w || b[0] != 0.0 || b[2] != out_w as f32;
    let need_v = out_h != h || b[1] != 0.0 || b[3] != out_h as f32;
    let cv = coeffs(h, b[1], b[3], out_h);
    if need_v && vertical_first(rule, w, h, out_w, out_h) {
        return resample_vertical_first::<P, F>(w, out_w, out_h, b, need_h, &cv, buf, row);
    }
    let first = cv.bounds[0].0;
    let last = cv.bounds[out_h - 1].0 + cv.bounds[out_h - 1].1;
    // the horizontal pass (or the rows as they are), over the rows the vertical pass reads
    let (tw, trows, shift) = if need_h {
        (out_w, last.saturating_sub(first), first)
    } else {
        (w, h, 0)
    };
    let mut temp = vec![0f32; P * tw * trows];
    if need_h {
        let ch = coeffs(w, b[0], b[2], out_w);
        for (ty, t) in temp.chunks_exact_mut(P * out_w).enumerate() {
            row(ty + first, &mut buf);
            horizontal_row::<P>(&ch, &buf, t);
        }
    } else {
        for (y, t) in temp.chunks_exact_mut(P * w).enumerate() {
            row(y, &mut buf);
            t.copy_from_slice(&buf);
        }
    }
    if !need_v {
        return temp;
    }
    // the vertical pass: each output's sum runs over its rows in order, as Pillow's does (a
    // row of sums at a time)
    let mut out = vec![0f32; P * tw * out_h];
    let mut ss = vec![0f64; P * tw];
    for (yy, o) in out.chunks_exact_mut(P * tw).enumerate() {
        let (ymin, taps) = cv.bounds[yy];
        let ymin = ymin - shift;
        let k = &cv.kk[yy * cv.ksize..yy * cv.ksize + taps];
        ss.iter_mut().for_each(|v| *v = 0.0);
        for (y, &ky) in k.iter().enumerate() {
            let line = &temp[P * tw * (y + ymin)..P * tw * (y + ymin + 1)];
            for (s, &v) in ss.iter_mut().zip(line) {
                *s += v as f64 * ky;
            }
        }
        for (d, &s) in o.iter_mut().zip(&ss) {
            *d = s as f32;
        }
    }
    out
}

/// Pillow 13's other order: the vertical pass over the full width (its rows read once each, in
/// order, every output's sum still over its own rows in order from 0.0), then the horizontal
/// pass over its rows.
#[allow(clippy::too_many_arguments)]
fn resample_vertical_first<const P: usize, F: FnMut(usize, &mut [f32])>(
    w: usize,
    out_w: usize,
    out_h: usize,
    b: [f32; 4],
    need_h: bool,
    cv: &Coeffs,
    mut buf: Vec<f32>,
    mut row: F,
) -> Vec<f32> {
    let mut temp = vec![0f32; P * w * out_h];
    // the outputs whose rows have begun and not ended, each with its sums
    let mut open: std::collections::VecDeque<(usize, Vec<f64>)> = std::collections::VecDeque::new();
    let mut spare: Vec<Vec<f64>> = Vec::new();
    let mut next = 0usize;
    let first = cv.bounds.iter().map(|&(m, _)| m).min().unwrap_or(0);
    let last = cv.bounds.iter().map(|&(m, t)| m + t).max().unwrap_or(0);
    for y in first..last {
        // outputs that begin at or before this row (their bounds start in order)
        while next < out_h && cv.bounds[next].0 <= y {
            let mut ss = spare.pop().unwrap_or_else(|| vec![0f64; P * w]);
            ss.iter_mut().for_each(|v| *v = 0.0);
            open.push_back((next, ss));
            next += 1;
        }
        let mut read = false;
        for (yy, ss) in open.iter_mut() {
            let (ymin, taps) = cv.bounds[*yy];
            if y < ymin || y >= ymin + taps {
                continue;
            }
            if !read {
                row(y, &mut buf);
                read = true;
            }
            let ky = cv.kk[*yy * cv.ksize + (y - ymin)];
            for (s, &v) in ss.iter_mut().zip(&buf) {
                *s += v as f64 * ky;
            }
        }
        // outputs whose last row this was (or that have none)
        let mut i = 0;
        while i < open.len() {
            let (yy, _) = open[i];
            let (ymin, taps) = cv.bounds[yy];
            if ymin + taps <= y + 1 {
                let (yy, ss) = open.remove(i).unwrap();
                for (d, &s) in temp[P * w * yy..P * w * (yy + 1)].iter_mut().zip(&ss) {
                    *d = s as f32;
                }
                spare.push(ss);
            } else {
                i += 1;
            }
        }
    }
    // outputs with no rows at all stay 0.0, as Pillow's empty sums do
    if !need_h {
        return temp;
    }
    let ch = coeffs(w, b[0], b[2], out_w);
    let mut out = vec![0f32; P * out_w * out_h];
    for (t, o) in temp
        .chunks_exact(P * w)
        .zip(out.chunks_exact_mut(P * out_w))
    {
        horizontal_row::<P>(&ch, t, o);
    }
    out
}

/// numpy's ``np.clip(np.floor(v), 0, 255).astype(np.uint8)`` of a float32.
#[inline]
fn to_u8(v: f32) -> u8 {
    let f = v.floor();
    let c = if f.is_nan() || f > 0.0 { f } else { 0.0 };
    let c = if c.is_nan() || c < 255.0 { c } else { 255.0 };
    c as u8
}

/// ``np.clip(x, 0.0, 1.0)`` of a float32.
#[inline]
fn clip01(x: f32) -> f32 {
    let m = if x.is_nan() || x > 0.0 { x } else { 0.0 };
    if m.is_nan() || m < 1.0 {
        m
    } else {
        1.0
    }
}

/// ``np.float32(v) / 255.0`` of every byte.
fn unit_table() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (v, o) in t.iter_mut().enumerate() {
        *o = v as f32 / 255.0f32;
    }
    t
}

/// Non-negative float32s in ascending order (their bits order them): an LSD radix sort.
fn sort_nonnegative(values: &mut [f32]) {
    let mut keys: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
    let mut other = vec![0u32; keys.len()];
    for pass in 0..4 {
        let shift = 8 * pass;
        let mut count = [0usize; 257];
        for &k in &keys {
            count[((k >> shift) & 0xff) as usize + 1] += 1;
        }
        if count.contains(&keys.len()) {
            continue;
        }
        for i in 0..256 {
            count[i + 1] += count[i];
        }
        for &k in &keys {
            let d = ((k >> shift) & 0xff) as usize;
            other[count[d]] = k;
            count[d] += 1;
        }
        std::mem::swap(&mut keys, &mut other);
    }
    for (v, k) in values.iter_mut().zip(keys) {
        *v = f32::from_bits(k);
    }
}

/// ``resolve_fant_keep_coverage_x4_any`` without its integral case. ``crop``: h x w x 4 RGBA (a
/// view with a row stride of ``stride`` bytes); ``boost``: ``dds.boost_alpha`` of every alpha.
/// Writes the resolved RGBA (height x width x 4) and the alpha before the boost.
#[allow(clippy::too_many_arguments)]
pub fn resolve(
    crop: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    width: usize,
    height: usize,
    threshold: f64,
    boost: &[u8; 256],
    out: &mut [u8],
    matched: &mut [u8],
    rule: u32,
) {
    let f255 = 255.0f32;
    let unit = unit_table();
    // a, then the premultiplied colour (sf[..., :3] * a)
    let planes = resample::<4, _>(
        w,
        h,
        width,
        height,
        [0.0, 0.0, w as f32, h as f32],
        rule,
        |y, buf| {
            let line = &crop[y * stride..y * stride + 4 * w];
            for (px, o) in line.chunks_exact(4).zip(buf.chunks_exact_mut(4)) {
                let a = unit[px[3] as usize];
                o[0] = a;
                o[1] = unit[px[0] as usize] * a;
                o[2] = unit[px[1] as usize] * a;
                o[3] = unit[px[2] as usize] * a;
            }
        },
    );
    let n = width * height;
    let ref32 = (threshold / 255.0) as f32;
    // the coverage the high-resolution raster has: its share of texels at or above ref
    let above: Vec<bool> = unit.iter().map(|&v| v >= ref32).collect();
    let mut count = 0usize;
    for y in 0..h {
        let line = &crop[y * stride..y * stride + 4 * w];
        count += line
            .chunks_exact(4)
            .filter(|px| above[px[3] as usize])
            .count();
    }
    let target = count as f64 / (w * h) as f64;
    // cov(f): the share of np.clip(out_a * f, 0, 1) at or above ref, from the sorted alphas
    // (a product and a clip keep the order)
    let mut sorted: Vec<f32> = planes.chunks_exact(4).map(|p| p[0]).collect();
    sort_nonnegative(&mut sorted);
    let cov = |f: f64| -> f64 {
        let f32v = f as f32;
        let k = sorted.partition_point(|&v| !(clip01(v * f32v) >= ref32));
        (n - k) as f64 / n as f64
    };
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    while cov(hi) < target && hi < 128.0 {
        hi *= 2.0;
    }
    let corrected_f: Option<f64> = if hi >= 128.0 && cov(hi) < target {
        None
    } else {
        for _ in 0..40 {
            let mid = (lo + hi) * 0.5;
            if cov(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let dl = (cov(lo) - target).abs();
        let dh = (cov(hi) - target).abs();
        Some(if dh < dl { hi } else { lo })
    };
    for (i, p) in planes.chunks_exact(4).enumerate() {
        let out_a = p[0];
        let a = match corrected_f {
            None => out_a,
            Some(f) => clip01(out_a * f as f32),
        };
        let a8 = to_u8(a * f255 + 0.5f32);
        matched[i] = a8;
        let valid = out_a > EPS_ALPHA;
        for c in 0..3 {
            let rgb = if valid { p[c + 1] / out_a } else { 0.0 };
            out[4 * i + c] = to_u8(rgb * f255 + 0.5f32);
        }
        out[4 * i + 3] = boost[a8 as usize];
    }
}

/// ``bake_material_maps`` without the canvas: the content's normal map (ch x cw x 3) and
/// smooth/spec map (ch x cw x 3). ``diffuse``, ``normal``, ``specular``: the full rasters
/// (rw x rh, with (row, pixel) strides in bytes), ``b``: the crop as Pillow's box.
#[allow(clippy::too_many_arguments)]
pub fn material_maps(
    diffuse: &[u8],
    d_stride: (usize, usize),
    normal: &[u8],
    n_stride: (usize, usize),
    specular: &[u8],
    s_stride: (usize, usize),
    rw: usize,
    rh: usize,
    b: [f32; 4],
    cw: usize,
    ch: usize,
    normal_out: &mut [u8],
    spec_out: &mut [u8],
    rule: u32,
) {
    let f1275 = 127.5f32;
    let unit = unit_table();
    // normal_raster[..., :3].astype(np.float32) / 127.5 - 1.0
    let mut signed = [0f32; 256];
    for (v, o) in signed.iter_mut().enumerate() {
        *o = v as f32 / f1275 - 1.0f32;
    }
    // coverage, then normal * coverage and smooth/spec * coverage
    let planes = resample::<7, _>(rw, rh, cw, ch, b, rule, |y, buf| {
        let (dr, nr, sr) = (
            &diffuse[y * d_stride.0..],
            &normal[y * n_stride.0..],
            &specular[y * s_stride.0..],
        );
        for (x, o) in buf.chunks_exact_mut(7).enumerate() {
            let c = unit[dr[x * d_stride.1 + 3] as usize];
            let np = &nr[x * n_stride.1..x * n_stride.1 + 3];
            let sp = &sr[x * s_stride.1..x * s_stride.1 + 3];
            o[0] = c;
            for k in 0..3 {
                o[1 + k] = signed[np[k] as usize] * c;
                o[4 + k] = sp[k] as f32 * c;
            }
        }
    });
    for (i, p) in planes.chunks_exact(7).enumerate() {
        let weight = p[0];
        let valid = weight > EPS_WEIGHT;
        let mut n = [0f32; 3];
        let mut s = [0f32; 3];
        if valid {
            for k in 0..3 {
                n[k] = p[1 + k] / weight;
                s[k] = p[4 + k] / weight;
            }
        }
        let length = ((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]).sqrt();
        for v in n.iter_mut() {
            *v = if length > EPS_LENGTH {
                *v / length
            } else {
                0.0
            };
        }
        if !valid {
            n = [0.0, 0.0, 1.0];
        }
        for k in 0..3 {
            normal_out[3 * i + k] = to_u8((n[k] + 1.0f32) * f1275 + 0.5f32);
            spec_out[3 * i + k] = to_u8(s[k] + 0.5f32);
        }
    }
}

/// ``ao.reduce`` without the canvas: the openness of the content (ch x cw), averaged over the
/// grass in each texel (255 where there is none). ``diffuse``, ``ao``: the full rasters (rw x rh,
/// (row, pixel) strides in bytes; ``ao`` one byte a texel); ``b``: the crop as Pillow's box.
#[allow(clippy::too_many_arguments)]
pub fn occlusion(
    diffuse: &[u8],
    d_stride: (usize, usize),
    ao: &[u8],
    a_stride: (usize, usize),
    rw: usize,
    rh: usize,
    b: [f32; 4],
    cw: usize,
    ch: usize,
    out: &mut [u8],
    rule: u32,
) {
    let unit = unit_table();
    let planes = resample::<2, _>(rw, rh, cw, ch, b, rule, |y, buf| {
        let (dr, ar) = (&diffuse[y * d_stride.0..], &ao[y * a_stride.0..]);
        for (x, o) in buf.chunks_exact_mut(2).enumerate() {
            let c = unit[dr[x * d_stride.1 + 3] as usize];
            o[0] = c;
            o[1] = ar[x * a_stride.1] as f32 * c;
        }
    });
    for (o, p) in out.iter_mut().zip(planes.chunks_exact(2)) {
        let value = if p[0] > EPS_WEIGHT {
            p[1] / p[0]
        } else {
            255.0
        };
        *o = to_u8(value + 0.5f32);
    }
}

/// The bounding box of the texels with alpha above 0 (``canvas_opt.visible_content``'s
/// ``np.nonzero``): (x min, y min, x max, y max), inclusive, or None when there is none.
pub fn alpha_bounds(
    raster: &[u8],
    stride: (usize, usize),
    w: usize,
    h: usize,
) -> Option<[usize; 4]> {
    let alpha = |x: usize, y: usize| raster[y * stride.0 + x * stride.1 + 3];
    let row_any = |y: usize| (0..w).any(|x| alpha(x, y) != 0);
    let y0 = (0..h).find(|&y| row_any(y))?;
    let y1 = (y0..h).rev().find(|&y| row_any(y)).unwrap_or(y0);
    let mut x0 = w;
    let mut x1: Option<usize> = None;
    for y in y0..=y1 {
        // only the columns outside the box found so far can widen it
        if let Some(x) = (0..x0).find(|&x| alpha(x, y) != 0) {
            x0 = x;
        }
        let start = x1.map_or(0, |v| v + 1);
        if let Some(x) = (start..w).rev().find(|&x| alpha(x, y) != 0) {
            x1 = Some(x);
        }
    }
    Some([x0, y0, x1.unwrap_or(x0), y1])
}
