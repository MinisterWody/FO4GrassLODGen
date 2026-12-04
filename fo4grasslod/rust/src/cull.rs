//! Grass culling, one cell per call: `collisiongrid.build_cell_geometry` and
//! `CellGeometry.cast`.
//!
//! Exactness:
//! - Every product numpy hands to BLAS goes to the same BLAS function with the same arguments:
//!   the placement transform of a model's triangles and segments (`x @ a.T`, dgemm), and the
//!   planes of its solids (`pl[:, :3] @ rot.T`, dgemm; `n @ pos`, dgemv). `rust.py` finds
//!   these functions in numpy's own OpenBLAS and checks them against numpy's `@` first.
//! - Everything else is numpy's elementwise arithmetic in numpy's order (no FMA): `_dot` is
//!   `(a0*b0 + a1*b1) + a2*b2`, `np.cross` is `a1*b2 - a2*b1` and so on, `np.minimum` and
//!   `np.maximum` pass NaN on, `np.clip` is `min(max(x, lo), hi)`.
//! - A probe takes the lowest owner of all bodies that block it, so the order the pairs are
//!   tested in does not matter; the bins are still made exactly as `_pairs` makes them, so the
//!   same pairs are tested.

// Indexing loops mirror numpy's columns; `!(a <= b)` is meant: NaN fails the test as in numpy.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

pub const CELL_SIZE: f64 = 4096.0;
pub const MARGIN: f64 = 256.0;
pub const BIN_SIZE: f64 = 64.0;
pub const MODE_LINE: u32 = 0;
pub const MODE_CAPSULE: u32 = 1;
pub const MODE_BOX: u32 = 2;
const EPS: f64 = 1e-12;

// ------------------------------------------------------------------------------------ BLAS
/// cblas_dgemm of an ILP64 OpenBLAS (64-bit integers), as numpy 2's scipy-openblas64 has it.
pub type Dgemm = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i64,
    i64,
    i64,
    f64,
    *const f64,
    i64,
    *const f64,
    i64,
    f64,
    *mut f64,
    i64,
);
/// cblas_dgemv of the same library.
pub type Dgemv = unsafe extern "C" fn(
    i32,
    i32,
    i64,
    i64,
    f64,
    *const f64,
    i64,
    *const f64,
    i64,
    f64,
    *mut f64,
    i64,
);

const ROW_MAJOR: i32 = 101;
const COL_MAJOR: i32 = 102;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

pub struct Blas {
    pub dgemm: Dgemm,
    pub dgemv: Dgemv,
}

impl Blas {
    /// numpy's `x @ b.T` for x (m, 3) with rows `ldx` numbers apart and b (3, 3) C-contiguous:
    /// matmul calls dgemm(RowMajor, NoTrans, Trans, m, 3, 3, 1, x, ldx, b, 3, 0, out, 3).
    pub fn times_transposed(&self, x: &[f64], m: usize, ldx: usize, b: &[f64; 9], out: &mut [f64]) {
        debug_assert!(m >= 2 && x.len() >= (m - 1) * ldx + 3 && out.len() >= 3 * m);
        unsafe {
            (self.dgemm)(
                ROW_MAJOR,
                NO_TRANS,
                TRANS,
                m as i64,
                3,
                3,
                1.0,
                x.as_ptr(),
                ldx as i64,
                b.as_ptr(),
                3,
                0.0,
                out.as_mut_ptr(),
                3,
            )
        }
    }

    /// numpy's `n @ v` for n (m, 3) C-contiguous: matmul's gemv calls
    /// dgemv(ColMajor, Trans, 3, m, 1, n, 3, v, 1, 0, out, 1).
    pub fn times_vector(&self, n: &[f64], m: usize, v: &[f64; 3], out: &mut [f64]) {
        debug_assert!(m >= 2 && n.len() >= 3 * m && out.len() >= m);
        unsafe {
            (self.dgemv)(
                COL_MAJOR,
                TRANS,
                3,
                m as i64,
                1.0,
                n.as_ptr(),
                3,
                v.as_ptr(),
                1,
                0.0,
                out.as_mut_ptr(),
                1,
            )
        }
    }
}

// ------------------------------------------------------------------------------- models
/// A convex solid of a model: planes (P x 4, float64), radius, layer, first triangle, count.
pub struct Solid {
    pub planes: *const f64,
    pub count_planes: usize,
    pub radius: f64,
    pub layer: u8,
    pub first: usize,
    pub count: usize,
}

/// `nifcollision.CollisionModel`: pointers to its numpy arrays (float32 triangles, segments and
/// radii, uint8 layers). `rust.py` keeps the arrays alive until the model is freed.
pub struct Model {
    pub tris: *const f32,
    pub tri_r: *const f32,
    pub tri_l: *const u8,
    pub nt: usize,
    pub segs: *const f32,
    pub seg_r: *const f32,
    pub seg_l: *const u8,
    pub ns: usize,
    pub solids: Vec<Solid>,
}

// The arrays are numpy's, read only, and outlive the handle (rust.py frees the handle first).
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    pub fn empty(&self) -> bool {
        self.nt == 0 && self.ns == 0
    }
    fn tris(&self) -> &[f32] {
        if self.nt == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.tris, 9 * self.nt) }
        }
    }
    fn tri_r(&self) -> &[f32] {
        if self.nt == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.tri_r, self.nt) }
        }
    }
    fn tri_l(&self) -> &[u8] {
        if self.nt == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.tri_l, self.nt) }
        }
    }
    fn segs(&self) -> &[f32] {
        if self.ns == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.segs, 6 * self.ns) }
        }
    }
    fn seg_r(&self) -> &[f32] {
        if self.ns == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.seg_r, self.ns) }
        }
    }
    fn seg_l(&self) -> &[u8] {
        if self.ns == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.seg_l, self.ns) }
        }
    }
}

impl Solid {
    fn planes(&self) -> &[f64] {
        if self.count_planes == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.planes, 4 * self.count_planes) }
        }
    }
}

static MODELS: Mutex<Option<HashMap<i64, Arc<Model>>>> = Mutex::new(None);
static NEXT_MODEL: AtomicI64 = AtomicI64::new(1);

pub fn add_model(m: Model) -> i64 {
    let handle = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
    MODELS
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(handle, Arc::new(m));
    handle
}

pub fn free_model(handle: i64) {
    if let Ok(mut g) = MODELS.lock() {
        if let Some(map) = g.as_mut() {
            map.remove(&handle);
        }
    }
}

pub fn get_models(handles: &[i64]) -> Option<Vec<Option<Arc<Model>>>> {
    let g = MODELS.lock().ok()?;
    let map = g.as_ref();
    let mut out = Vec::with_capacity(handles.len());
    for &h in handles {
        if h < 0 {
            out.push(None);
        } else {
            out.push(Some(map?.get(&h)?.clone()));
        }
    }
    Some(out)
}

pub fn model_count() -> usize {
    MODELS
        .lock()
        .map(|g| g.as_ref().map_or(0, |m| m.len()))
        .unwrap_or(0)
}

// ------------------------------------------------------------------------------- numpy ops
#[inline]
pub(crate) fn npmin(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b < a {
        b
    } else {
        a
    }
}

#[inline]
pub(crate) fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b > a {
        b
    } else {
        a
    }
}

#[inline]
fn clip01(x: f64) -> f64 {
    // np.clip(x, 0.0, 1.0): NaN stays NaN (the sign of a zero s or t changes no distance)
    x.clamp(0.0, 1.0)
}

pub(crate) type V3 = [f64; 3];

#[inline]
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn vertex(t: &[f64], k: usize) -> V3 {
    [t[3 * k], t[3 * k + 1], t[3 * k + 2]]
}

/// `segment_segment_d2` for one pair.
pub(crate) fn segment_segment_d2(p1: V3, d1: V3, p2: V3, d2: V3) -> f64 {
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    let c = dot(d1, r);
    let b = dot(d1, d2);
    let denom = a * e - b * b;
    let has_a = a > EPS;
    let has_e = e > EPS;
    let skew = denom > 1e-9 * a * e;
    let mut s = if skew && has_a {
        clip01((b * f - c * e) / denom)
    } else {
        0.0
    };
    let t0 = if has_e { (b * s + f) / e } else { 0.0 };
    let low = t0 < 0.0 || !has_e;
    let high = t0 > 1.0;
    let t = clip01(t0);
    if low && has_a {
        s = clip01(-c / a);
    }
    if high && has_a {
        s = clip01((b - c) / a);
    }
    let diff = [
        r[0] + d1[0] * s - d2[0] * t,
        r[1] + d1[1] * s - d2[1] * t,
        r[2] + d1[2] * s - d2[2] * t,
    ];
    dot(diff, diff)
}

/// `_point_face_d2` for one pair.
fn point_face_d2(p: V3, a: V3, e0: V3, e1: V3, n: V3, nn: f64) -> f64 {
    let w = sub(p, a);
    let d00 = dot(e0, e0);
    let d01 = dot(e0, e1);
    let d11 = dot(e1, e1);
    let d20 = dot(w, e0);
    let d21 = dot(w, e1);
    let den0 = d00 * d11 - d01 * d01;
    let ok = den0 > EPS;
    let den = if ok { den0 } else { 1.0 };
    let v = (d11 * d20 - d01 * d21) / den;
    let u = (d00 * d21 - d01 * d20) / den;
    let inside = ok && v >= 0.0 && u >= 0.0 && v + u <= 1.0;
    if !inside {
        return f64::INFINITY;
    }
    let h = dot(w, n);
    h * h / if nn > EPS { nn } else { 1.0 }
}

/// `vertical_segment_triangle_d2` for one pair; `t` holds the triangle's nine numbers.
fn vertical_segment_triangle_d2(x: f64, y: f64, z0: f64, length: f64, t: &[f64]) -> f64 {
    let a = vertex(t, 0);
    let b = vertex(t, 1);
    let c = vertex(t, 2);
    let e0 = sub(b, a);
    let e1 = sub(c, a);
    let det = e0[0] * e1[1] - e0[1] * e1[0];
    let ok = det.abs() > EPS;
    let safe = if ok { det } else { 1.0 };
    let px = x - a[0];
    let py = y - a[1];
    let u = (px * e1[1] - py * e1[0]) / safe;
    let v = (e0[0] * py - e0[1] * px) / safe;
    let zh = a[2] + u * e0[2] + v * e1[2];
    if ok && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && zh >= z0 && zh <= z0 + length {
        return 0.0;
    }
    let p0 = [x, y, z0];
    let d = [0.0, 0.0, length];
    let mut best = segment_segment_d2(p0, d, a, e0);
    best = npmin(best, segment_segment_d2(p0, d, b, sub(c, b)));
    best = npmin(best, segment_segment_d2(p0, d, c, sub(a, c)));
    let n = cross(e0, e1);
    let nn = dot(n, n);
    best = npmin(best, point_face_d2(p0, a, e0, e1, n, nn));
    let p1 = [p0[0] + d[0], p0[1] + d[1], p0[2] + d[2]];
    npmin(best, point_face_d2(p1, a, e0, e1, n, nn))
}

/// `box_triangle_overlap` for one pair.
pub(crate) fn box_triangle_overlap(centre: V3, half: V3, t: &[f64]) -> bool {
    let v0 = sub(vertex(t, 0), centre);
    let v1 = sub(vertex(t, 1), centre);
    let v2 = sub(vertex(t, 2), centre);
    for k in 0..3 {
        let lo = npmin(npmin(v0[k], v1[k]), v2[k]);
        let hi = npmax(npmax(v0[k], v1[k]), v2[k]);
        if !(lo <= half[k] && hi >= -half[k]) {
            return false;
        }
    }
    let e = [sub(v1, v0), sub(v2, v1), sub(v0, v2)];
    let n = cross(e[0], e[1]);
    if !(dot(n, v0).abs() <= dot([n[0].abs(), n[1].abs(), n[2].abs()], half)) {
        return false;
    }
    for edge in &e {
        for k in 0..3 {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            let ai = -edge[j];
            let aj = edge[i];
            let p0 = ai * v0[i] + aj * v0[j];
            let p1 = ai * v1[i] + aj * v1[j];
            let p2 = ai * v2[i] + aj * v2[j];
            let rad = ai.abs() * half[i] + aj.abs() * half[j];
            let lo = npmin(npmin(p0, p1), p2);
            let hi = npmax(npmax(p0, p1), p2);
            if !(lo <= rad && hi >= -rad) {
                return false;
            }
        }
    }
    true
}

// ------------------------------------------------------------------------------- the cell
/// One placed mesh: world = rotation @ (scale * p_model) + position.
pub struct Instance {
    pub model: Arc<Model>,
    pub rotation: [f64; 9],
    pub position: V3,
    pub scale: f64,
    pub owner: i64,
}

/// `CellGeometry`: what reaches the cell, cell-local.
#[derive(Default)]
pub struct Geometry {
    pub tris: Vec<f64>,
    pub tri_r: Vec<f64>,
    pub tri_o: Vec<i64>,
    pub segs: Vec<f64>,
    pub seg_r: Vec<f64>,
    pub seg_o: Vec<i64>,
    pub planes: Vec<f64>,
    pub solid_start: Vec<usize>,
    pub solid_r: Vec<f64>,
    pub solid_o: Vec<i64>,
    pub solid_min: Vec<f64>,
    pub solid_max: Vec<f64>,
}

impl Geometry {
    pub fn empty(&self) -> bool {
        self.tri_r.is_empty() && self.seg_r.is_empty() && self.solid_r.is_empty()
    }
}

#[inline]
/// Whether a box reaches the cell grown by `margin` (west, east, south, north).
fn reaches(lo: V3, hi: V3, margin: [f64; 4]) -> bool {
    let (x_lo, x_hi) = (-margin[0], CELL_SIZE + margin[1]);
    let (y_lo, y_hi) = (-margin[2], CELL_SIZE + margin[3]);
    lo[0] <= x_hi && hi[0] >= x_lo && lo[1] <= y_hi && hi[1] >= y_lo
}

/// Column minimum and maximum of rows of three (numpy's `min(0)` and `max(0)`, NaN passed on).
fn bounds(rows: &[f64]) -> (V3, V3) {
    let mut lo = [rows[0], rows[1], rows[2]];
    let mut hi = lo;
    for r in rows.chunks_exact(3).skip(1) {
        for k in 0..3 {
            lo[k] = npmin(lo[k], r[k]);
            hi[k] = npmax(hi[k], r[k]);
        }
    }
    (lo, hi)
}

/// numpy's `r.max()` (NaN passed on).
fn max_of(v: &[f64]) -> f64 {
    v.iter().skip(1).fold(v[0], |m, &x| npmax(m, x))
}

/// `build_cell_geometry` (with its `margin`, west, east, south, north: MARGIN on every side for
/// the grass test, the sealed-space test's grid margins for it). Errors are the cases Python
/// raises on.
pub fn build(
    cell_x: i64,
    cell_y: i64,
    inst: &[Instance],
    allowed: &[bool; 256],
    blas: &Blas,
    margin: [f64; 4],
) -> Result<Geometry, String> {
    let origin = [cell_x as f64 * CELL_SIZE, cell_y as f64 * CELL_SIZE, 0.0];
    let mut g = Geometry {
        solid_start: vec![0],
        ..Default::default()
    };
    let mut local: Vec<f64> = Vec::new();
    let mut world: Vec<f64> = Vec::new();
    let mut world_segs: Vec<f64> = Vec::new();
    let mut n_buf: Vec<f64> = Vec::new();
    let mut d_buf: Vec<f64> = Vec::new();
    for it in inst {
        let m = &*it.model;
        if m.empty() {
            continue;
        }
        let s = it.scale;
        let pos = sub(it.position, origin);
        let mut a = [0.0f64; 9];
        for k in 0..9 {
            a[k] = it.rotation[k] * s;
        }
        let abs_s = s.abs();
        let nt = m.nt;
        let mut have_world = false;
        let (tl, ns) = (m.tri_l(), m.ns);
        if nt > 0 && tl.iter().any(|&l| allowed[l as usize]) {
            // m.triangles.reshape(-1, 3).astype(np.float64) @ a.T + pos
            local.clear();
            local.extend(m.tris().iter().map(|&v| v as f64));
            world.resize(9 * nt, 0.0);
            blas.times_transposed(&local, 3 * nt, 3, &a, &mut world);
            for row in world.chunks_exact_mut(3) {
                row[0] += pos[0];
                row[1] += pos[1];
                row[2] += pos[2];
            }
            have_world = true;
            let tr = m.tri_r();
            let kept: Vec<usize> = (0..nt).filter(|&t| allowed[tl[t] as usize]).collect();
            let r: Vec<f64> = kept.iter().map(|&t| tr[t] as f64 * abs_s).collect();
            let pad = max_of(&r);
            let flat: Vec<f64> = kept
                .iter()
                .flat_map(|&t| world[9 * t..9 * t + 9].iter().copied())
                .collect();
            let (lo, hi) = bounds(&flat);
            if reaches(
                [lo[0] - pad, lo[1] - pad, lo[2] - pad],
                [hi[0] + pad, hi[1] + pad, hi[2] + pad],
                margin,
            ) {
                g.tris.extend_from_slice(&flat);
                g.tri_r.extend_from_slice(&r);
                g.tri_o.extend(std::iter::repeat_n(it.owner, kept.len()));
            }
        }
        let sl = m.seg_l();
        if ns > 0 && sl.iter().any(|&l| allowed[l as usize]) {
            local.clear();
            local.extend(m.segs().iter().map(|&v| v as f64));
            world_segs.resize(6 * ns, 0.0);
            blas.times_transposed(&local, 2 * ns, 3, &a, &mut world_segs);
            for row in world_segs.chunks_exact_mut(3) {
                row[0] += pos[0];
                row[1] += pos[1];
                row[2] += pos[2];
            }
            let sr = m.seg_r();
            let kept: Vec<usize> = (0..ns).filter(|&k| allowed[sl[k] as usize]).collect();
            let r: Vec<f64> = kept.iter().map(|&k| sr[k] as f64 * abs_s).collect();
            let pad = max_of(&r);
            let flat: Vec<f64> = kept
                .iter()
                .flat_map(|&k| world_segs[6 * k..6 * k + 6].iter().copied())
                .collect();
            let (lo, hi) = bounds(&flat);
            if reaches(
                [lo[0] - pad, lo[1] - pad, lo[2] - pad],
                [hi[0] + pad, hi[1] + pad, hi[2] + pad],
                margin,
            ) {
                g.segs.extend_from_slice(&flat);
                g.seg_r.extend_from_slice(&r);
                g.seg_o.extend(std::iter::repeat_n(it.owner, kept.len()));
            }
        }
        if !have_world {
            continue;
        }
        for sol in &m.solids {
            let np_ = sol.count_planes;
            if !allowed[sol.layer as usize] || np_ < 4 || sol.count == 0 || s == 0.0 {
                continue;
            }
            let planes = sol.planes();
            // world_tris[first : first + count] (a slice past the end is shorter)
            let a0 = sol.first.min(nt);
            let a1 = sol.first.saturating_add(sol.count).min(nt);
            if a1 <= a0 {
                return Err("solid without triangles".into());
            }
            let r = sol.radius * abs_s;
            let (hlo, hhi) = bounds(&world[9 * a0..9 * a1]);
            let lo = [hlo[0] - r, hlo[1] - r, hlo[2] - r];
            let hi = [hhi[0] + r, hhi[1] + r, hhi[2] + r];
            if !reaches(lo, hi, margin) {
                continue;
            }
            n_buf.resize(3 * np_, 0.0);
            d_buf.resize(np_, 0.0);
            blas.times_transposed(planes, np_, 4, &it.rotation, &mut n_buf);
            blas.times_vector(&n_buf, np_, &pos, &mut d_buf);
            for i in 0..np_ {
                let mut d = planes[4 * i + 3] * s - d_buf[i];
                let mut n = [n_buf[3 * i], n_buf[3 * i + 1], n_buf[3 * i + 2]];
                if s < 0.0 {
                    n = [-n[0], -n[1], -n[2]];
                    d = -d;
                }
                g.planes.extend_from_slice(&[n[0], n[1], n[2], d]);
            }
            let last = *g.solid_start.last().unwrap();
            g.solid_start.push(last + np_);
            g.solid_r.push(r);
            g.solid_o.push(it.owner);
            g.solid_min.extend_from_slice(&lo);
            g.solid_max.extend_from_slice(&hi);
        }
    }
    Ok(g)
}

// ------------------------------------------------------------------------------- the cast
struct Probes {
    x: Vec<f64>,
    y: Vec<f64>,
    z0: Vec<f64>,
    length: f64,
    radius: Vec<f64>,
    half_x: Vec<f64>,
    half_y: Vec<f64>,
    mode: u32,
}

/// The primitives whose boxes (grown by `reach`) reach the cell, with the bins they cover
/// (`_pairs` before its probe loop): (primitive, x0, x1, y0, y1).
fn spans(lo: &[f64], hi: &[f64], reach: f64) -> Vec<(u32, i64, i64, i64, i64)> {
    let nb = ((CELL_SIZE + 2.0 * MARGIN) / BIN_SIZE).ceil() as i64;
    let bin = |v: f64| -> i64 {
        let f = (v / BIN_SIZE).floor();
        (if f < 0.0 {
            0.0
        } else if f > (nb - 1) as f64 {
            (nb - 1) as f64
        } else {
            f
        }) as i64
    };
    let (l0, l1) = (CELL_SIZE + MARGIN, -MARGIN);
    let m = lo.len() / 3;
    let mut out = Vec::new();
    for p in 0..m {
        let (lx, ly, hx, hy) = (lo[3 * p], lo[3 * p + 1], hi[3 * p], hi[3 * p + 1]);
        let keep = lx - reach <= l0 && hx + reach >= l1 && ly - reach <= l0 && hy + reach >= l1;
        if !keep {
            continue;
        }
        let x0 = bin(lx - reach + MARGIN);
        let x1 = bin(hx + reach + MARGIN);
        let y0 = bin(ly - reach + MARGIN);
        let y1 = bin(hy + reach + MARGIN);
        out.push((p as u32, x0, x1, y0, y1));
    }
    out
}

/// The bins in CSR form (bin start, primitive), only for the bins a probe stands in: a probe
/// tests the primitives of its own bin and no other.
fn bins(spans: &[(u32, i64, i64, i64, i64)], occupied: &[bool]) -> (Vec<usize>, Vec<u32>) {
    let nb = ((CELL_SIZE + 2.0 * MARGIN) / BIN_SIZE).ceil() as i64;
    let nbins = (nb * nb) as usize;
    let mut count = vec![0usize; nbins + 1];
    for &(_, x0, x1, y0, y1) in spans {
        for by in y0..=y1 {
            let row = (by * nb) as usize;
            for bx in x0..=x1 {
                let b = row + bx as usize;
                if occupied[b] {
                    count[b + 1] += 1;
                }
            }
        }
    }
    for i in 0..nbins {
        count[i + 1] += count[i];
    }
    let mut fill = count.clone();
    let mut prims = vec![0u32; count[nbins]];
    for &(p, x0, x1, y0, y1) in spans {
        for by in y0..=y1 {
            let row = (by * nb) as usize;
            for bx in x0..=x1 {
                let b = row + bx as usize;
                if occupied[b] {
                    prims[fill[b]] = p;
                    fill[b] += 1;
                }
            }
        }
    }
    (count, prims)
}

/// The bin under each probe's centre.
fn probe_bins(pr: &Probes) -> Vec<usize> {
    let nb = ((CELL_SIZE + 2.0 * MARGIN) / BIN_SIZE).ceil() as i64;
    let bin = |v: f64| -> i64 {
        let f = ((v + MARGIN) / BIN_SIZE).floor();
        (if f < 0.0 {
            0.0
        } else if f > (nb - 1) as f64 {
            (nb - 1) as f64
        } else {
            f
        }) as i64
    };
    (0..pr.x.len())
        .map(|i| (bin(pr.y[i]) * nb + bin(pr.x[i])) as usize)
        .collect()
}

#[inline]
fn report(owner: &mut [i64], p: usize, o: i64) {
    if owner[p] < 0 || o < owner[p] {
        owner[p] = o;
    }
}

/// `CellGeometry.cast`: the owner of a blocking body per probe, -1 where free. `pts` are world
/// positions; `radius`, `half_x` and `half_y` one value per point.
#[allow(clippy::too_many_arguments)]
pub fn cast(
    g: &Geometry,
    cell_x: i64,
    cell_y: i64,
    pts: &[f64],
    height: f64,
    depth: f64,
    mode: u32,
    radius: &[f64],
    half_x: &[f64],
    half_y: &[f64],
    owner: &mut [i64],
) -> Result<(), String> {
    let n = owner.len();
    owner.iter_mut().for_each(|o| *o = -1);
    if n == 0 || g.empty() {
        return Ok(());
    }
    let origin = [cell_x as f64 * CELL_SIZE, cell_y as f64 * CELL_SIZE, 0.0];
    let mut pr = Probes {
        x: Vec::with_capacity(n),
        y: Vec::with_capacity(n),
        z0: Vec::with_capacity(n),
        length: height + depth,
        radius: if mode == MODE_CAPSULE {
            radius.to_vec()
        } else {
            vec![0.0; n]
        },
        half_x: Vec::new(),
        half_y: Vec::new(),
        mode,
    };
    for i in 0..n {
        let p = sub([pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]], origin);
        pr.x.push(p[0]);
        pr.y.push(p[1]);
        pr.z0.push(p[2] - depth);
    }
    if mode == MODE_BOX {
        pr.half_x = half_x.to_vec();
        pr.half_y = half_y.to_vec();
    } else {
        pr.half_x = pr.radius.clone();
        pr.half_y = pr.radius.clone();
    }
    // Python: max(hx.max(), hy.max()), numpy's max passing NaN on, Python's max keeping the first
    let hxm = max_of(&pr.half_x);
    let hym = max_of(&pr.half_y);
    let reach = if hym > hxm { hym } else { hxm };
    if reach < 0.0 {
        // `_pairs` would repeat by a negative bin count and fail (the sizes are checked before)
        return Err("a negative probe size".into());
    }
    let len = pr.length;

    // the primitives' boxes and the ones that reach the cell
    let nt = g.tri_r.len();
    let mut tlo = vec![0.0; 3 * nt];
    let mut thi = vec![0.0; 3 * nt];
    for t in 0..nt {
        let v = &g.tris[9 * t..9 * t + 9];
        for k in 0..3 {
            tlo[3 * t + k] = npmin(npmin(v[k], v[3 + k]), v[6 + k]) - g.tri_r[t];
            thi[3 * t + k] = npmax(npmax(v[k], v[3 + k]), v[6 + k]) + g.tri_r[t];
        }
    }
    let ns = g.seg_r.len();
    let mut slo = vec![0.0; 3 * ns];
    let mut shi = vec![0.0; 3 * ns];
    for k in 0..ns {
        let v = &g.segs[6 * k..6 * k + 6];
        for c in 0..3 {
            slo[3 * k + c] = npmin(v[c], v[3 + c]) - g.seg_r[k];
            shi[3 * k + c] = npmax(v[c], v[3 + c]) + g.seg_r[k];
        }
    }
    let tri_spans = if nt > 0 {
        spans(&tlo, &thi, reach)
    } else {
        Vec::new()
    };
    let seg_spans = if ns > 0 {
        spans(&slo, &shi, reach)
    } else {
        Vec::new()
    };
    let nsol = g.solid_r.len();
    let sol_spans = if nsol > 0 && mode != MODE_LINE {
        spans(&g.solid_min, &g.solid_max, 0.0)
    } else {
        Vec::new()
    };
    if tri_spans.is_empty() && seg_spans.is_empty() && sol_spans.is_empty() {
        return Ok(());
    }
    // (`_pairs` bins the probes only when it has primitives; a NaN there fails in numpy)
    if pr.x.iter().chain(pr.y.iter()).any(|v| v.is_nan()) {
        return Err("a grass position is not a number".into());
    }
    let pbins = probe_bins(&pr);
    let nb = ((CELL_SIZE + 2.0 * MARGIN) / BIN_SIZE).ceil() as usize;
    let mut occupied = vec![false; nb * nb];
    for &b in &pbins {
        occupied[b] = true;
    }

    // ---- triangles
    let (lo, hi) = (&tlo, &thi);
    if !tri_spans.is_empty() {
        let (start, prims) = bins(&tri_spans, &occupied);
        {
            for p in 0..n {
                let b = pbins[p];
                let (x, y, z0) = (pr.x[p], pr.y[p], pr.z0[p]);
                let (hx, hy, cap) = (pr.half_x[p], pr.half_y[p], pr.radius[p]);
                for &ti in &prims[start[b]..start[b + 1]] {
                    let t = ti as usize;
                    let (l, h) = (&lo[3 * t..3 * t + 3], &hi[3 * t..3 * t + 3]);
                    let ok = x + hx >= l[0]
                        && x - hx <= h[0]
                        && y + hy >= l[1]
                        && y - hy <= h[1]
                        && z0 + len + cap >= l[2]
                        && z0 - cap <= h[2];
                    if !ok {
                        continue;
                    }
                    let tri = &g.tris[9 * t..9 * t + 9];
                    let tr = g.tri_r[t];
                    let hit = if pr.mode == MODE_BOX {
                        let half = [hx + tr, hy + tr, len * 0.5 + tr];
                        box_triangle_overlap([x, y, z0 + len * 0.5], half, tri)
                    } else {
                        let rr = cap + tr;
                        vertical_segment_triangle_d2(x, y, z0, len, tri) <= rr * rr
                    };
                    if hit {
                        report(owner, p, g.tri_o[t]);
                    }
                }
            }
        }
    }

    // ---- capsules and spheres
    let (lo, hi) = (&slo, &shi);
    if !seg_spans.is_empty() {
        let (start, prims) = bins(&seg_spans, &occupied);
        {
            for p in 0..n {
                let b = pbins[p];
                let (x, y, z0) = (pr.x[p], pr.y[p], pr.z0[p]);
                let (hx, hy, cap) = (pr.half_x[p], pr.half_y[p], pr.radius[p]);
                for &si in &prims[start[b]..start[b + 1]] {
                    let k = si as usize;
                    let (l, h) = (&lo[3 * k..3 * k + 3], &hi[3 * k..3 * k + 3]);
                    let ok = x + hx >= l[0]
                        && x - hx <= h[0]
                        && y + hy >= l[1]
                        && y - hy <= h[1]
                        && z0 + len + cap >= l[2]
                        && z0 - cap <= h[2];
                    if !ok {
                        continue;
                    }
                    let seg = &g.segs[6 * k..6 * k + 6];
                    let sr = g.seg_r[k];
                    let (wide, inside_box) = if pr.mode == MODE_BOX {
                        // the collider's box again (the same numbers as `lo` and `hi`)
                        let ok = x + hx >= l[0]
                            && x - hx <= h[0]
                            && y + hy >= l[1]
                            && y - hy <= h[1]
                            && z0 + len >= l[2]
                            && z0 <= h[2];
                        (npmax(hx, hy), ok)
                    } else {
                        (cap, true)
                    };
                    if !inside_box {
                        continue;
                    }
                    let reach2 = wide + sr;
                    let s0 = vertex(seg, 0);
                    let s1 = vertex(seg, 1);
                    let d2 = segment_segment_d2([x, y, z0], [0.0, 0.0, len], s0, sub(s1, s0));
                    if d2 <= reach2 * reach2 {
                        report(owner, p, g.seg_o[k]);
                    }
                }
            }
        }
    }

    // ---- convex solids (standing inside one)
    if !sol_spans.is_empty() {
        let (start, prims) = bins(&sol_spans, &occupied);
        {
            for p in 0..n {
                let b = pbins[p];
                let (x, y) = (pr.x[p], pr.y[p]);
                let zc = pr.z0[p] + len * 0.5;
                for &qi in &prims[start[b]..start[b + 1]] {
                    let q = qi as usize;
                    let (l, h) = (
                        &g.solid_min[3 * q..3 * q + 3],
                        &g.solid_max[3 * q..3 * q + 3],
                    );
                    if !(x >= l[0]
                        && x <= h[0]
                        && y >= l[1]
                        && y <= h[1]
                        && zc >= l[2]
                        && zc <= h[2])
                    {
                        continue;
                    }
                    let (a0, a1) = (g.solid_start[q], g.solid_start[q + 1]);
                    let mut worst = f64::NEG_INFINITY;
                    for k in a0..a1 {
                        let pl = &g.planes[4 * k..4 * k + 4];
                        let s = pl[0] * x + pl[1] * y + pl[2] * zc + pl[3];
                        worst = if k == a0 { s } else { npmax(worst, s) };
                    }
                    if a1 > a0 && worst <= g.solid_r[q] {
                        report(owner, p, g.solid_o[q]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_and_min_pass_nan() {
        assert!(clip01(f64::NAN).is_nan());
        assert!(npmin(1.0, f64::NAN).is_nan());
        assert!(npmax(f64::NAN, 1.0).is_nan());
        assert_eq!(npmin(2.0, 1.0), 1.0);
    }

    #[test]
    fn segment_distance() {
        let d = segment_segment_d2(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 10.0],
            [3.0, 0.0, 5.0],
            [0.0, 4.0, 0.0],
        );
        assert_eq!(d, 9.0);
    }
}
