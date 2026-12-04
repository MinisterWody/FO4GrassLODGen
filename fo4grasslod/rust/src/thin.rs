//! LOD density: `thinning._eliminate` in Rust.
//!
//! The Python twin stays the reference; every number here is worked out with the operations
//! numpy uses, in its order:
//!
//! - elementwise float64 arithmetic as written in the Python (no fused multiply-add, which Rust
//!   never makes on its own);
//! - `np.bincount`, `np.add.at` and the weight update add up in the order of their inputs;
//! - `ndarray.sum()` is numpy's pairwise sum (`pairwise_sum`);
//! - hypot, arccos and the power come from the C runtime numpy uses (`libm.rs`).
//!
//! One difference in method: the Python works out, after the first round, only the priorities
//! that can reach a round's threshold ("lazy"), which picks the same cards as working
//! out every priority every round. Here every priority is worked out every round.

use crate::libm::{power, Libm};
use crate::par::{self, Shared};

const REACH_RADII: f64 = 3.0;
const AREA_TILE: f64 = 512.0;
const CELL_SIZE: f64 = 4096.0;
const DUPLICATE_DISTANCE: f64 = 0.5;
const BATCH_SHARE: f64 = 0.03;
const MIN_BATCH: i64 = 1024;
const EPS: f64 = 1e-9;
const NEIGHBOUR_CELLS: [(i64, i64); 5] = [(0, 0), (1, -1), (1, 0), (1, 1), (0, 1)];
const PIECE: usize = 16_384;

struct Clock {
    on: bool,
    last: std::time::Instant,
    parts: Vec<(&'static str, f64)>,
}

impl Clock {
    fn new() -> Clock {
        Clock {
            on: std::env::var_os("FO4GL_TIMING").is_some(),
            last: std::time::Instant::now(),
            parts: Vec::new(),
        }
    }
    fn lap(&mut self, name: &'static str) {
        if !self.on {
            return;
        }
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last).as_secs_f64();
        self.last = now;
        match self.parts.iter_mut().find(|p| p.0 == name) {
            Some(p) => p.1 += dt,
            None => self.parts.push((name, dt)),
        }
    }
    fn report(&self) {
        if self.on {
            for (name, dt) in &self.parts {
                eprintln!("[thin] {name:16} {dt:8.3}");
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub density: f64,
    pub area_density: f64,
    pub cell_density: f64,
    pub type_balance: f64,
    pub neighbour_weight: f64,
    pub footprint_size: f64,
    pub protect_lone: bool,
    pub remove_duplicates: bool,
}

#[derive(Default, Debug)]
pub struct Info {
    pub duplicates_removed: i64,
    pub lone: i64,
    pub thinned: i64,
    pub short: i64,
    pub rounds: i64,
    pub evaluations: i64,
    pub pairs: i64,
}

/// C's conversion of a float64 to int64 as numpy's ``astype(np.int64)`` does it on x86-64
/// (cvttsd2si: NaN and numbers out of range give the "integer indefinite", i64::MIN).
#[inline]
fn c_i64(v: f64) -> i64 {
    const LIMIT: f64 = (1u64 << 63) as f64; // 2**63, exactly
    if v.is_nan() || !(-LIMIT..LIMIT).contains(&v) {
        i64::MIN
    } else {
        v as i64
    }
}

/// numpy's ``pairwise_sum`` for float64 (loops_utils.h.src), as ``ndarray.sum()`` uses it.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// ``ndarray.sum()`` of a contiguous float64 array: the identity 0 plus the pairwise sum.
#[inline]
fn np_sum(a: &[f64]) -> f64 {
    0.0 + pairwise_sum(a)
}

/// ``np.clip(x, lo, hi)`` (_NPY_CLIP: the maximum, then the minimum; NaN goes through).
#[inline]
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let m = if x.is_nan() || x > lo { x } else { lo };
    if m.is_nan() || m < hi {
        m
    } else {
        hi
    }
}

/// ``np.maximum(a, b)`` for float64 (a when a >= b or a is NaN).
#[inline]
fn np_maximum(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() {
        a
    } else {
        b
    }
}

/// ``thinning.stable_hash``.
#[inline]
fn stable_hash(x: f64, y: f64, salt: i64) -> f64 {
    let qx = c_i64((x * 8.0).round_ties_even());
    let qy = c_i64((y * 8.0).round_ties_even());
    let mut h = qx.wrapping_mul(73856093) ^ qy.wrapping_mul(19349663) ^ salt.wrapping_mul(83492791);
    h = (h ^ (h >> 13)).wrapping_mul(0x5BD1E995);
    ((h ^ (h >> 15)) & 0xFFFFFF) as f64 / 16777216.0
}

/// ``thinning.pair_weight`` for one pair, then float32 (the Python keeps the weights as float32).
#[inline]
fn pair_weight(m: &Libm, d: f64, r: f64, nw: f64) -> f32 {
    let q = np_clip(d / (2.0 * r), 0.0, 1.0);
    let lens = (2.0 * r * r * m.acos(q) - 0.5 * d * np_maximum(4.0 * r * r - d * d, 0.0).sqrt())
        / (std::f64::consts::PI * r * r);
    let t = np_clip(1.0 - d / (REACH_RADII * r), 0.0, 1.0);
    (lens + nw * t * t) as f32
}

/// One type's cards on a grid of squares as wide as the reach (``thinning._Grid``).
struct Grid {
    reach: f64,
    span: i64,
    order: Vec<u32>,
    sx: Vec<f64>,
    sy: Vec<f64>,
    first: Vec<u32>,
    last: Vec<u32>,
    keys: Vec<i64>,
    square: Vec<u32>, // the square of every card, in grid order
}

impl Grid {
    fn new(xs: &[f64], ys: &[f64], reach: f64) -> Grid {
        let n = xs.len();
        let mut cx: Vec<i64> = xs.iter().map(|&v| c_i64((v / reach).floor())).collect();
        let mut cy: Vec<i64> = ys.iter().map(|&v| c_i64((v / reach).floor())).collect();
        let mx = *cx.iter().min().unwrap();
        let my = *cy.iter().min().unwrap();
        for v in cx.iter_mut() {
            *v = v.wrapping_sub(mx);
        }
        for v in cy.iter_mut() {
            *v = v.wrapping_sub(my);
        }
        let span = cy.iter().max().unwrap().wrapping_add(3);
        let key: Vec<i64> = (0..n)
            .map(|i| {
                (cx[i].wrapping_add(1))
                    .wrapping_mul(span)
                    .wrapping_add(cy[i].wrapping_add(1))
            })
            .collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&i| key[i as usize]); // stable, as _stable_order
        let sk: Vec<i64> = order.iter().map(|&i| key[i as usize]).collect();
        let sx = order.iter().map(|&i| xs[i as usize]).collect();
        let sy = order.iter().map(|&i| ys[i as usize]).collect();
        let mut first = vec![0u32];
        for i in 1..n {
            if sk[i] != sk[i - 1] {
                first.push(i as u32);
            }
        }
        let mut last: Vec<u32> = first[1..].to_vec();
        last.push(n as u32);
        let keys: Vec<i64> = first.iter().map(|&f| sk[f as usize]).collect();
        let mut square = vec![0u32; n];
        for (s, (&f, &l)) in first.iter().zip(last.iter()).enumerate() {
            for v in &mut square[f as usize..l as usize] {
                *v = s as u32;
            }
        }
        Grid {
            reach,
            span,
            order,
            sx,
            sy,
            first,
            last,
            keys,
            square,
        }
    }
}

/// The pairs of one type with the square (dx, dy) from each card's own, in the Python's order:
/// (first index, second index, weight) in global card numbers, and the duplicates among them.
struct Found {
    a: Vec<u32>,
    b: Vec<u32>,
    w: Vec<f32>,
    dup: Vec<(u32, u32)>,
}

fn type_pairs(m: &Libm, g: &Grid, index: &[u32], rk: f64, s: &Settings, dx: i64, dy: i64) -> Found {
    let n = g.order.len();
    let reach = g.reach;
    let limit = reach * reach * (1.0 + 1e-9);
    let mut out = Found {
        a: Vec::new(),
        b: Vec::new(),
        w: Vec::new(),
        dup: Vec::new(),
    };
    let shift = dx.wrapping_mul(g.span).wrapping_add(dy);
    // The square each square pairs with, or none.
    let target: Vec<Option<(u32, u32)>> = if dx == 0 && dy == 0 {
        Vec::new()
    } else {
        g.keys
            .iter()
            .map(|&k| {
                let t = k.wrapping_add(shift);
                let at = g.keys.partition_point(|&v| v < t).min(g.keys.len() - 1);
                if g.keys[at] == t {
                    Some((g.first[at], g.last[at]))
                } else {
                    None
                }
            })
            .collect()
    };
    for p in 0..n {
        let s_of = g.square[p] as usize;
        let (lo, hi) = if dx == 0 && dy == 0 {
            (p + 1, g.last[s_of] as usize)
        } else {
            match target[s_of] {
                Some((f, l)) => (f as usize, l as usize),
                None => (0, 0),
            }
        };
        let (px, py) = (g.sx[p], g.sy[p]);
        for q in lo..hi {
            let ex = px - g.sx[q];
            let ey = py - g.sy[q];
            if ex * ex + ey * ey < limit {
                let d = m.hypot(ex, ey);
                if d < reach {
                    let (i, j) = (g.order[p], g.order[q]);
                    let (i, j) = if i < j { (i, j) } else { (j, i) };
                    let (gi, gj) = (index[i as usize], index[j as usize]);
                    out.a.push(gi);
                    out.b.push(gj);
                    out.w.push(pair_weight(m, d, rk, s.neighbour_weight));
                    if s.remove_duplicates && d < DUPLICATE_DISTANCE {
                        out.dup.push((gi, gj));
                    }
                }
            }
        }
    }
    out
}

/// What a card's priority is worked out from (``thinning.PRIORITY_RECORD``).
#[derive(Clone, Copy)]
struct Rec {
    w: f64,
    ru: f64,
    rv: f64,
    cu: f64,
    cv: f64,
    rc: i32,
    cc: i32,
}

/// A float64 as a whole number in the same order as numpy sorts them: -0 as 0, NaN last.
#[inline]
fn fkey(v: f64) -> u64 {
    if v.is_nan() {
        return u64::MAX;
    }
    let b = if v == 0.0 { 0u64 } else { v.to_bits() };
    if b >> 63 == 1 {
        !b
    } else {
        b | (1 << 63)
    }
}

/// The ``kth`` smallest of ``keys`` (0-based, as np.partition): a histogram of the top 16 bits
/// on threads, then the one bucket that holds it.
fn kth_key(keys: &[u64], kth: usize, threads: usize) -> u64 {
    let parts = (threads * 4).max(1);
    let hists = par::items(parts, threads, |p| {
        let (a, b) = (p * keys.len() / parts, (p + 1) * keys.len() / parts);
        let mut hist = vec![0u32; 1 << 16];
        for &k in &keys[a..b] {
            hist[(k >> 48) as usize] += 1;
        }
        hist
    });
    let mut below = 0usize;
    let mut bucket = 0usize;
    for b in 0..(1usize << 16) {
        let count: usize = hists.iter().map(|h| h[b] as usize).sum();
        if below + count > kth {
            bucket = b;
            break;
        }
        below += count;
    }
    let mut inside: Vec<u64> = keys
        .iter()
        .copied()
        .filter(|&k| (k >> 48) as usize == bucket)
        .collect();
    let (_, v, _) = inside.select_nth_unstable(kth - below);
    *v
}

/// Grass coverage on a grid of square tiles (``thinning._Coverage``).
struct Coverage {
    tile: f64,
    rows: i64,
    grid: Vec<f64>,
    cell: Vec<i32>,
    u: Vec<f64>,
    v: Vec<f64>,
    corner: Vec<i32>,
    reference: f64,
}

impl Coverage {
    fn new(
        x: &[f64],
        y: &[f64],
        area: &[f64],
        tile: f64,
        sampled: bool,
        threads: usize,
    ) -> Coverage {
        let n = x.len();
        let min = |a: &[f64]| a.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = |a: &[f64]| a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let x0 = c_i64((min(x) / tile).floor()) - 1;
        let y0 = c_i64((min(y) / tile).floor()) - 1;
        let columns = c_i64((max(x) / tile).floor()) - x0 + 2;
        let rows = c_i64((max(y) / tile).floor()) - y0 + 2;
        let mut grid = vec![0.0f64; (columns * rows).max(0) as usize];
        let mut cell = vec![0i32; n];
        let (mut u, mut v, mut corner) = if sampled {
            (vec![0.0f64; n], vec![0.0f64; n], vec![0i32; n])
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        {
            let (pc, pu, pv, pk) = (
                Shared::new(&mut cell),
                Shared(u.as_mut_ptr()),
                Shared(v.as_mut_ptr()),
                Shared(corner.as_mut_ptr()),
            );
            let (x0f, y0f) = (x0 as f64, y0 as f64);
            par::ranges(n, threads, 1 << 18, |s, e| {
                for i in s..e {
                    let ix = c_i64((x[i] / tile).floor()).wrapping_sub(x0);
                    let iy = c_i64((y[i] / tile).floor()).wrapping_sub(y0);
                    unsafe { pc.write(i, ix.wrapping_mul(rows).wrapping_add(iy) as i32) };
                    if sampled {
                        let fx = x[i] / tile - 0.5 - x0f;
                        let fy = y[i] / tile - 0.5 - y0f;
                        let lx = fx.floor();
                        let ly = fy.floor();
                        unsafe {
                            pu.write(i, fx - lx);
                            pv.write(i, fy - ly);
                            pk.write(
                                i,
                                c_i64(lx).wrapping_mul(rows).wrapping_add(c_i64(ly)) as i32,
                            );
                        }
                    }
                }
            });
        }
        let t2 = tile * tile;
        for i in 0..n {
            grid[cell[i] as usize] += area[i] / t2;
        }
        let total = np_sum(&grid);
        let squares: Vec<f64> = grid.iter().map(|&g| g * g).collect();
        let reference = if total > 0.0 {
            np_sum(&squares) / total
        } else {
            1.0
        };
        Coverage {
            tile,
            rows,
            grid,
            cell,
            u,
            v,
            corner,
            reference,
        }
    }

    fn remove(&mut self, cards: &[u32], area: &[f64]) {
        let t2 = self.tile * self.tile;
        for &c in cards {
            let c = c as usize;
            self.grid[self.cell[c] as usize] += -area[c] / t2;
        }
    }

    /// ``factor_of`` of one card (power not 0), from its corner, u and v.
    #[inline]
    fn factor_at(&self, m: &Libm, corner: i32, u: f64, v: f64, p: f64) -> f64 {
        let g = &self.grid;
        let k = corner as i64;
        let rows = self.rows;
        let at = |i: i64| g[i as usize];
        let (ou, ov) = (1.0 - u, 1.0 - v);
        let d = at(k) * ou * ov
            + at(k + rows) * u * ov
            + at(k + 1) * ou * v
            + at(k + (rows + 1)) * u * v;
        power(m, np_maximum(d, 0.0) / self.reference, p)
    }
}

pub struct Input<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub kind: &'a [i64],
    pub radius: &'a [f64],
    pub salt: Option<&'a [i64]>,
}

/// ``_eliminate``: the cards LOD density keeps (true) and its counts.
pub fn eliminate(
    inp: &Input,
    s: &Settings,
    target: i64,
    threads: usize,
    m: &Libm,
) -> Result<(Vec<bool>, Info), i32> {
    let n = inp.x.len();
    let (x, y) = (inp.x, inp.y);
    let mut clock = Clock::new();
    let mut info = Info::default();
    let mut keep = vec![true; n];
    // ---- the position hash (ties)
    let mut h = vec![0.0f64; n];
    {
        let ph = Shared::new(&mut h);
        let by = inp.salt.unwrap_or(inp.kind);
        par::ranges(n, threads, 1 << 18, |a, b| {
            for i in a..b {
                unsafe { ph.write(i, stable_hash(x[i], y[i], by[i])) };
            }
        });
    }
    clock.lap("hash");
    // ---- kinds: sorted values, every card's place among them, every kind's cards
    let mut kinds: Vec<i64> = inp.kind.to_vec();
    kinds.sort_unstable();
    kinds.dedup();
    let kind_index: Vec<u32> = inp
        .kind
        .iter()
        .map(|k| kinds.binary_search(k).unwrap() as u32)
        .collect();
    let nk = kinds.len();
    let mut cards_of: Vec<Vec<u32>> = vec![Vec::new(); nk];
    for (i, &k) in kind_index.iter().enumerate() {
        cards_of[k as usize].push(i as u32);
    }
    clock.lap("kinds");
    // ---- neighbours of the same type within reach, type by type and square by square
    let mut jobs: Vec<(usize, f64)> = Vec::new(); // (kind, rk)
    for (k, idx) in cards_of.iter().enumerate() {
        let rk = inp.radius[idx[0] as usize] * s.footprint_size;
        if rk > 0.0 && idx.len() >= 2 && REACH_RADII * rk > 0.0 {
            jobs.push((k, rk));
        }
    }
    let grids: Vec<Grid> = par::items(jobs.len(), threads, |j| {
        let idx = &cards_of[jobs[j].0];
        let xs: Vec<f64> = idx.iter().map(|&i| x[i as usize]).collect();
        let ys: Vec<f64> = idx.iter().map(|&i| y[i as usize]).collect();
        Grid::new(&xs, &ys, REACH_RADII * jobs[j].1)
    });
    clock.lap("grids");
    let work: Vec<(usize, usize)> = (0..jobs.len())
        .flat_map(|j| (0..5).map(move |d| (j, d)))
        .collect();
    let found: Vec<Found> = par::items(work.len(), threads, |w| {
        let (j, d) = work[w];
        let (dx, dy) = NEIGHBOUR_CELLS[d];
        type_pairs(m, &grids[j], &cards_of[jobs[j].0], jobs[j].1, s, dx, dy)
    });
    clock.lap("pairs");
    drop(grids);
    let total: usize = found.iter().map(|f| f.a.len()).sum();
    if total >= (u32::MAX / 2) as usize || n >= (1usize << 31) {
        return Err(crate::ERR_TOO_LARGE); // (pair numbers are u32, both ends listed)
    }
    let mut pi: Vec<u32> = vec![0; total];
    let mut pj: Vec<u32> = vec![0; total];
    let mut pw: Vec<f32> = vec![0.0; total];
    let mut dups: Vec<(u32, u32)> = Vec::new();
    {
        let mut at = Vec::with_capacity(found.len());
        let mut sum = 0usize;
        for f in &found {
            at.push(sum);
            sum += f.a.len();
        }
        let (si, sj, sw) = (
            Shared::new(&mut pi),
            Shared::new(&mut pj),
            Shared::new(&mut pw),
        );
        let (found_ref, at) = (&found, &at);
        par::items(found.len(), threads, |k| {
            let f = &found_ref[k];
            unsafe {
                std::ptr::copy_nonoverlapping(f.a.as_ptr(), si.get(at[k]), f.a.len());
                std::ptr::copy_nonoverlapping(f.b.as_ptr(), sj.get(at[k]), f.b.len());
                std::ptr::copy_nonoverlapping(f.w.as_ptr(), sw.get(at[k]), f.w.len());
            }
        });
        for f in &found {
            dups.extend_from_slice(&f.dup);
        }
    }
    drop(found);
    // ---- duplicates: of cards of one type on one spot, the one with the lower hash goes
    if !dups.is_empty() {
        dups.sort_unstable();
        for &(a, b) in &dups {
            let (a, b) = (a as usize, b as usize);
            if keep[a] && keep[b] {
                let gone = if (h[a], a) < (h[b], b) { a } else { b };
                keep[gone] = false;
            }
        }
    }
    drop(dups);
    info.duplicates_removed = keep.iter().filter(|&&k| !k).count() as i64;
    let mut alive = keep.clone();
    if alive.iter().any(|&a| !a) {
        let mut w = 0;
        for r in 0..pi.len() {
            if alive[pi[r] as usize] && alive[pj[r] as usize] {
                pi[w] = pi[r];
                pj[w] = pj[r];
                pw[w] = pw[r];
                w += 1;
            }
        }
        pi.truncate(w);
        pj.truncate(w);
        pw.truncate(w);
    }
    clock.lap("dups live");
    info.pairs = pi.len() as i64;
    // ---- every card's pairs (both ends), in pair order
    let mut start = vec![0u64; n + 1];
    for r in 0..pi.len() {
        start[pi[r] as usize + 1] += 1;
        start[pj[r] as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut entries = vec![0u32; 2 * pi.len()];
    {
        let pe = Shared::new(&mut entries);
        let parts = (threads * 2).max(1);
        let (pi, pj, start) = (&pi, &pj, &start);
        par::items(parts, threads, |part| {
            let (lo, hi) = (part * n / parts, (part + 1) * n / parts);
            if lo == hi {
                return;
            }
            let mut fill: Vec<u64> = start[lo..hi].to_vec();
            for r in 0..pi.len() {
                let a = pi[r] as usize;
                if a >= lo && a < hi {
                    unsafe { pe.write(fill[a - lo] as usize, r as u32) };
                    fill[a - lo] += 1;
                }
                let b = pj[r] as usize;
                if b >= lo && b < hi {
                    unsafe { pe.write(fill[b - lo] as usize, r as u32) };
                    fill[b - lo] += 1;
                }
            }
        });
    }
    // ---- weights: the sum over first ends, plus the sum over second ends (np.bincount)
    let mut weight = vec![0.0f64; n];
    {
        let pwt = Shared::new(&mut weight);
        let (pi, pj, pw, start, entries) = (&pi, &pj, &pw, &start, &entries);
        par::ranges(n, threads, 1 << 16, |a, b| {
            for c in a..b {
                let (mut s1, mut s2) = (0.0f64, 0.0f64);
                for &r in &entries[start[c] as usize..start[c + 1] as usize] {
                    let r = r as usize;
                    if pi[r] as usize == c {
                        s1 += pw[r] as f64;
                    }
                    if pj[r] as usize == c {
                        s2 += pw[r] as f64;
                    }
                }
                unsafe { pwt.write(c, s1 + s2) };
            }
        });
    }
    clock.lap("weights");
    let degree = |c: usize| start[c + 1] - start[c];
    let lone: Vec<bool> = (0..n).map(|c| alive[c] && degree(c) == 0).collect();
    info.lone = lone.iter().filter(|&&l| l).count() as i64;
    // ---- coverage
    let area: Vec<f64> = inp
        .radius
        .iter()
        .map(|&r| std::f64::consts::PI * r * r)
        .collect();
    let (area_power, cell_power) = (s.area_density, s.cell_density);
    let mut region = Coverage::new(x, y, &area, AREA_TILE, area_power != 0.0, threads);
    let mut cellc = Coverage::new(x, y, &area, CELL_SIZE, cell_power != 0.0, threads);
    let dead: Vec<u32> = (0..n as u32).filter(|&c| !alive[c as usize]).collect();
    region.remove(&dead, &area);
    cellc.remove(&dead, &area);
    drop(dead);
    clock.lap("coverage");
    let mut counts = vec![0i64; nk];
    let mut kept_per_kind = vec![0i64; nk];
    for c in 0..n {
        counts[kind_index[c] as usize] += 1;
        if alive[c] {
            kept_per_kind[kind_index[c] as usize] += 1;
        }
    }
    let share = s.type_balance * s.density;
    let floor: Vec<i64> = counts
        .iter()
        .map(|&c| c_i64((share * c as f64).ceil()))
        .collect();
    let mut active: Vec<bool> = (0..n)
        .map(|c| alive[c] && !(s.protect_lone && lone[c]))
        .collect();
    drop(lone);
    let mut active_per_kind = vec![0i64; nk];
    for c in 0..n {
        if active[c] {
            active_per_kind[kind_index[c] as usize] += 1;
        }
    }
    let mut to_go = alive.iter().filter(|&&a| a).count() as i64 - target;
    // What a card's priority is worked out from, side by side (as PRIORITY_RECORD).
    let mut rec: Vec<Rec> = vec![
        Rec {
            w: 0.0,
            ru: 0.0,
            rv: 0.0,
            cu: 0.0,
            cv: 0.0,
            rc: 0,
            cc: 0
        };
        n
    ];
    {
        let pr = Shared::new(&mut rec);
        let (weight, region, cellc) = (&weight, &region, &cellc);
        par::ranges(n, threads, 1 << 18, |a, b| {
            #[allow(clippy::needless_range_loop)]
            for c in a..b {
                unsafe {
                    pr.write(
                        c,
                        Rec {
                            w: weight[c],
                            ru: region.u.get(c).copied().unwrap_or(0.0),
                            rv: region.v.get(c).copied().unwrap_or(0.0),
                            cu: cellc.u.get(c).copied().unwrap_or(0.0),
                            cv: cellc.v.get(c).copied().unwrap_or(0.0),
                            rc: region.corner.get(c).copied().unwrap_or(0),
                            cc: cellc.corner.get(c).copied().unwrap_or(0),
                        },
                    )
                };
            }
        });
    }
    region.u = Vec::new();
    region.v = Vec::new();
    region.corner = Vec::new();
    cellc.u = Vec::new();
    cellc.v = Vec::new();
    cellc.corner = Vec::new();
    drop(weight);
    let mut rank = vec![-1i32; n];
    let mut beaten = vec![false; n];
    let mut cand: Vec<u32> = (0..n as u32).filter(|&c| active[c as usize]).collect();
    clock.lap("setup");
    while to_go > 0 {
        let above: Vec<bool> = (0..nk).map(|k| kept_per_kind[k] > floor[k]).collect();
        let every = above.iter().all(|&a| a);
        // (candidates only ever leave: a card taken is no longer active, and a type at its
        // floor never rises above it again)
        cand.retain(|&c| active[c as usize] && (every || above[kind_index[c as usize] as usize]));
        if cand.is_empty() {
            break;
        }
        clock.lap("r candidates");
        let mc = cand.len();
        let mut keys = vec![0u64; mc];
        let nan = std::sync::atomic::AtomicBool::new(false);
        {
            let pk = Shared::new(&mut keys);
            let (rec, region, cellc, cand, nan) = (&rec, &region, &cellc, &cand, &nan);
            par::ranges(mc, threads, PIECE, |a, b| {
                for i in a..b {
                    let r = &rec[cand[i] as usize];
                    let fr = if area_power == 0.0 {
                        1.0
                    } else {
                        region.factor_at(m, r.rc, r.ru, r.rv, area_power)
                    };
                    let fc = if cell_power == 0.0 {
                        1.0
                    } else {
                        cellc.factor_at(m, r.cc, r.cu, r.cv, cell_power)
                    };
                    let p = (r.w + EPS) * fr * fc;
                    if p.is_nan() {
                        nan.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    unsafe { pk.write(i, fkey(p)) };
                }
            });
        }
        if nan.into_inner() {
            return Err(crate::ERR_ARGS); // (numpy's order of NaN priorities is not followed here)
        }
        clock.lap("r eval");
        info.evaluations += mc as i64;
        let batch = to_go.min(MIN_BATCH.max((BATCH_SHARE * mc as f64).ceil() as i64));
        // The threshold: the batch-th highest priority (-1 when every candidate is taken).
        let tau_key = if (batch as usize) < mc {
            kth_key(&keys, mc - batch as usize, threads)
        } else {
            fkey(-1.0)
        };
        clock.lap("r tau");
        let pieces = par::items(threads * 4, threads, |part| {
            let (a, b) = (part * mc / (threads * 4), (part + 1) * mc / (threads * 4));
            let mut got: Vec<(u64, u64, u32)> = Vec::new();
            for i in a..b {
                if keys[i] >= tau_key {
                    let c = cand[i];
                    got.push((keys[i], fkey(h[c as usize]), c));
                }
            }
            got
        });
        drop(keys);
        let mut chosen: Vec<(u64, u64, u32)> =
            Vec::with_capacity(pieces.iter().map(|p| p.len()).sum());
        for p in pieces {
            chosen.extend(p);
        }
        clock.lap("r chosen");
        // (the chosen cards in card order, for the check below)
        let in_order: Vec<u32> = chosen.iter().map(|c| c.2).collect();
        // Order: priority, then the position hash, then the index (np.lexsort); the rank of each.
        chosen.sort_unstable();
        for (r, &(_, _, c)) in chosen.iter().enumerate() {
            rank[c as usize] = r as i32;
        }
        clock.lap("r order");
        // A candidate is taken only when no other candidate of its type within reach comes before it.
        {
            let pb = Shared::new(&mut beaten);
            let (rank, in_order, start, entries, pi, pj) =
                (&rank, &in_order, &start, &entries, &pi, &pj);
            par::ranges(in_order.len(), threads, PIECE, |a, b| {
                for &node in &in_order[a..b] {
                    let node = node as usize;
                    let mine = rank[node];
                    let mut out = false;
                    for &r in &entries[start[node] as usize..start[node + 1] as usize] {
                        let r = r as usize;
                        if rank[pi[r] as usize].max(rank[pj[r] as usize]) > mine {
                            out = true;
                            break;
                        }
                    }
                    if out {
                        unsafe { pb.write(node, true) };
                    }
                }
            });
        }
        drop(in_order);
        clock.lap("r check");
        // The highest priorities first.
        let mut take: Vec<u32> = chosen
            .iter()
            .rev()
            .filter(|c| !beaten[c.2 as usize])
            .map(|c| c.2)
            .collect();
        for &(_, _, c) in &chosen {
            rank[c as usize] = -1;
            beaten[c as usize] = false;
        }
        drop(chosen);
        if s.type_balance > 0.0 {
            let room: Vec<i64> = (0..nk).map(|k| kept_per_kind[k] - floor[k]).collect();
            let mut pos = vec![0i64; nk];
            take.retain(|&c| {
                let k = kind_index[c as usize] as usize;
                let ok = pos[k] < room[k];
                pos[k] += 1;
                ok
            });
        }
        if take.len() as i64 > to_go {
            take.truncate(to_go as usize);
        }
        if take.is_empty() {
            break;
        }
        for &c in &take {
            let c = c as usize;
            alive[c] = false;
            active[c] = false;
            kept_per_kind[kind_index[c] as usize] -= 1;
            active_per_kind[kind_index[c] as usize] -= 1;
        }
        to_go -= take.len() as i64;
        region.remove(&take, &area);
        cellc.remove(&take, &area);
        clock.lap("r remove");
        // A pair with one end removed lowers the other end's weight. numpy adds them up under
        // their first end, then under their second, each in pair order; per card that is what
        // the pairs it is the second end of take away, then what those it is the first end of
        // take away. The contributions, as (card << 33 | pass << 32 | pair), sorted.
        let parts = (threads * 4).max(1);
        let pieces = par::items(parts, threads, |part| {
            let (a, b) = (part * take.len() / parts, (part + 1) * take.len() / parts);
            let mut got: Vec<u64> = Vec::new();
            for &t in &take[a..b] {
                let t = t as usize;
                for &r in &entries[start[t] as usize..start[t + 1] as usize] {
                    let ru = r as usize;
                    let key = if pi[ru] as usize == t {
                        (pj[ru] as u64) << 33 | r as u64
                    } else {
                        (pi[ru] as u64) << 33 | 1 << 32 | r as u64
                    };
                    got.push(key);
                }
            }
            got
        });
        let mut contrib: Vec<u64> = Vec::with_capacity(pieces.iter().map(|p| p.len()).sum());
        for p in pieces {
            contrib.extend(p);
        }
        contrib.sort_unstable();
        let mut i = 0;
        while i < contrib.len() {
            let c = (contrib[i] >> 33) as usize;
            let (mut s1, mut s2) = (0.0f64, 0.0f64);
            while i < contrib.len() && (contrib[i] >> 33) as usize == c {
                let r = (contrib[i] & 0xFFFF_FFFF) as usize;
                if contrib[i] >> 32 & 1 == 0 {
                    s1 += pw[r] as f64;
                } else {
                    s2 += pw[r] as f64;
                }
                i += 1;
            }
            let w = &mut rec[c].w;
            *w = (*w - s1) - s2;
        }
        drop(contrib);
        clock.lap("r weights");
        info.rounds += 1;
    }
    clock.lap("end");
    clock.report();
    let kept_before = keep.iter().filter(|&&k| k).count() as i64;
    let kept_after = alive.iter().filter(|&&a| a).count() as i64;
    info.thinned = kept_before - kept_after;
    info.short = (kept_after - target).max(0);
    Ok((alive, info))
}
