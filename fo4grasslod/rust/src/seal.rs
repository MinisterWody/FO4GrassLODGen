//! The sealed-space test of one cell: `sealed.py` (0.2.9.78; per-side margins and the
//! undecided answer, 0.2.9.80; the sky test, hidden grass, 0.2.9.81; lighter, 0.2.9.83).
//!
//! The cubes are made solid by the same tests on the same cubes as `sealed.Grid`: land below
//! the column's lowest corner, `box_triangle_overlap` over each triangle's box of cubes (the cube
//! grown by the triangle's radius), the planes of the convex solids at the cube centres, the
//! capsules' distance from the centres. Two things differ, neither of which changes an answer:
//! - a column is filled only when a blade or a pocket reaches it (the Python fills the grid);
//! - a pocket is followed (breadth first over the free runs of the columns) only until it meets
//!   the sky (a run that ends at the top of the grid) or a column without land: then it is open,
//!   as the whole pocket is. Followed to its end without meeting either, it is undecided when it
//!   met the grid's sides (the sides it met are the whole pocket's) and sealed when not.
//!
//! The sky test (`Grid.sky_out`) walks each of the given directions from a cube's centre, cube
//! by cube, as `sealed.Grid.sky_out` does; it stops counting once `need` lines have got out (the
//! answer is then the same). Its result is kept per cube. A line asks only the cubes it crosses
//! (`cube_solid`, the tests `fill` makes for those cubes), not whole columns (0.2.9.83).
//!
//! The bodies whose boxes reach a column are listed per column (CSR of indices into one list
//! of bodies); the highest cube they reach in a column is worked out only where a blade
//! stands (0.2.9.83).
//!
//! Arithmetic is numpy's, in numpy's order (see cull.rs).

// Indexing loops mirror numpy's columns; `!(a <= b)` is meant: NaN fails the test as in numpy.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::cull::{
    box_triangle_overlap, npmax, npmin, segment_segment_d2, Geometry, CELL_SIZE, V3,
};

pub const VOX: f64 = 32.0;
pub const SEAL_MARGIN: f64 = 1024.0;
/// Columns per side of the narrow grid: (CELL_SIZE + 2 * SEAL_MARGIN) / VOX.
pub const GRID: usize = 192;
pub const MAX_LAYERS: usize = 512;
/// A point's answer: `sealed.OPEN`, `SEALED`, `UNDECIDED`.
pub const ANSWER_OPEN: u8 = 0;
pub const ANSWER_SEALED: u8 = 1;
pub const ANSWER_UNDECIDED: u8 = 2;
pub const ANSWER_HIDDEN: u8 = 3;
/// The grid's sides, as bits (`sealed.WEST`, ...).
pub const WEST: u8 = 1;
pub const EAST: u8 = 2;
pub const SOUTH: u8 = 4;
pub const NORTH: u8 = 8;
/// Half a cube's diagonal: 16 * sqrt(3), as sealed.py writes it.
pub const HALF_DIAGONAL: f64 = 27.712812921102035;
const WORDS: usize = MAX_LAYERS / 64;
/// `max_k` of a column `top` has not worked out yet.
const NOT_YET: i64 = i64::MIN;

const UNKNOWN: u8 = 0;
const OPEN: u8 = 1;
const SEALED: u8 = 2;
const VISITING: u8 = 3;
const UNDECIDED: u8 = 4;

const TRIANGLE: u8 = 0;
const SOLID: u8 = 1;
const SEGMENT: u8 = 2;

#[derive(Clone, Copy)]
struct Entry {
    kind: u8,
    index: u32,
    klo: u16,
    khi: u16,
}

/// What a call did: cubes per column, columns filled, free runs made, runs visited by the
/// pocket searches, the sides the undecided points' pockets reach, and for the sky test the
/// points it hid, the cubes it looked out of, the lines it walked and the seconds it took.
#[derive(Default, Clone, Copy)]
pub struct Info {
    pub layers: usize,
    pub columns: usize,
    pub runs: usize,
    pub visits: usize,
    pub sides: u8,
    pub hidden: usize,
    pub sky_cubes: usize,
    pub sky_lines: usize,
    pub sky_seconds: f64,
}

/// Columns along x and y of the grid that reaches `margins` (west, east, south, north) past
/// the cell (`sealed.dims`), or None when a margin is not a multiple of VOX from 0.
pub fn dims(margins: [f64; 4]) -> Option<(usize, usize)> {
    for &m in &margins {
        if !(m >= 0.0 && m % VOX == 0.0 && m <= 65536.0) {
            return None;
        }
    }
    let nx = ((CELL_SIZE + margins[0] + margins[1]) / VOX) as usize;
    let ny = ((CELL_SIZE + margins[2] + margins[3]) / VOX) as usize;
    Some((nx, ny))
}

struct Grid<'a> {
    g: &'a Geometry,
    nx: usize,
    ny: usize,
    /// The grid's cell-local south-west corner: (-west, -south).
    ox: f64,
    oy: f64,
    z0: f64,
    nz: usize,
    kg: Vec<usize>,
    has_land: Vec<bool>,
    /// The highest cube any body's box or the land reaches in the column (-1: none), once
    /// `top` has worked it out (NOT_YET before).
    max_k: Vec<i64>,
    /// The bodies whose box of cubes reaches each column: `entries[start[c]..start[c + 1]]`,
    /// indices into `bodies`.
    start: Vec<usize>,
    entries: Vec<u32>,
    bodies: Vec<Entry>,
    /// Per column: 0 while not filled, else 1 + its index in `col_runs`.
    filled: Vec<u32>,
    col_runs: Vec<(usize, usize)>,
    /// The solid cubes of each filled column (as col_runs).
    col_bits: Vec<[u64; WORDS]>,
    /// Per column not filled: 0 while no cube of it was asked alone (`cube_solid`), else 1 + its
    /// index in `probes`: the cubes asked, and which of them are solid.
    probed: Vec<u32>,
    probes: Vec<([u64; WORDS], [u64; WORDS])>,
    runs: Vec<(u16, u16)>,
    run_col: Vec<u32>,
    state: Vec<u8>,
    /// Per run: the sides its pocket reaches, once it is known to be undecided.
    side: Vec<u8>,
    queue: Vec<usize>,
    info: Info,
}

/// `sealed.bottom` and `sealed.layers`: the grid's lowest z and its cubes per column.
fn extent(g: &Geometry, col_land: &[f64], points: &[f64]) -> (f64, usize) {
    let mut pz_min = f64::INFINITY;
    let mut pz_max = f64::NEG_INFINITY;
    let mut have_p = false;
    for p in points.chunks_exact(3) {
        if p[2].is_finite() {
            have_p = true;
            pz_min = pz_min.min(p[2]);
            pz_max = pz_max.max(p[2]);
        }
    }
    let mut land_min = f64::INFINITY;
    let mut land_max = f64::NEG_INFINITY;
    let mut have_land = false;
    for &v in col_land {
        if v.is_finite() {
            have_land = true;
            land_min = land_min.min(v);
            land_max = land_max.max(v);
        }
    }
    let low = match (have_p, have_land) {
        (true, true) => pz_min.min(land_min),
        (true, false) => pz_min,
        (false, true) => land_min,
        (false, false) => 0.0,
    };
    let z0 = ((low - VOX) / VOX).floor() * VOX;
    let mut top = z0;
    if have_p {
        top = top.max(pz_max);
    }
    if have_land {
        top = top.max(land_max);
    }
    let nt = g.tri_r.len();
    for t in 0..nt {
        let v = &g.tris[9 * t..9 * t + 9];
        let h = npmax(npmax(v[2], v[5]), v[8]) + g.tri_r[t];
        if h.is_finite() {
            top = top.max(h);
        }
    }
    let ns = g.seg_r.len();
    for s in 0..ns {
        let v = &g.segs[6 * s..6 * s + 6];
        let h = npmax(v[2], v[5]) + g.seg_r[s];
        if h.is_finite() {
            top = top.max(h);
        }
    }
    for s in 0..g.solid_r.len() {
        let h = g.solid_max[3 * s + 2];
        if h.is_finite() {
            top = top.max(h);
        }
    }
    let n = (((top - z0) / VOX).floor() + 2.0).min(MAX_LAYERS as f64);
    (z0, n as usize)
}

/// `sealed._cube_boxes` of one box: the inclusive cube index box, clipped, or None when it
/// does not reach the grid (or is not finite).
fn cube_box(lo_w: V3, hi_w: V3, origin: V3, dims: [usize; 3]) -> Option<([usize; 3], [usize; 3])> {
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        let l = ((lo_w[a] - origin[a]) / VOX).floor();
        let h = ((hi_w[a] - origin[a]) / VOX).floor();
        let top = (dims[a] - 1) as f64;
        if !(l.is_finite() && h.is_finite() && h >= 0.0 && l <= top) {
            return None;
        }
        lo[a] = l.max(0.0).min(top) as usize;
        hi[a] = h.max(0.0).min(top) as usize;
    }
    Some((lo, hi))
}

impl<'a> Grid<'a> {
    fn new(
        g: &'a Geometry,
        ground: &[f64],
        points: &[f64],
        margins: [f64; 4],
        (nx, ny): (usize, usize),
    ) -> Grid<'a> {
        let n = ny + 1;
        let cols = nx * ny;
        let mut col_land = vec![0.0f64; cols];
        for i in 0..nx {
            for j in 0..ny {
                let a = npmin(ground[i * n + j], ground[(i + 1) * n + j]);
                let b = npmin(ground[i * n + j + 1], ground[(i + 1) * n + j + 1]);
                col_land[i * ny + j] = npmin(a, b);
            }
        }
        let (z0, nz) = extent(g, &col_land, points);
        let mut kg = vec![0usize; cols];
        let mut has_land = vec![false; cols];
        for c in 0..cols {
            let v = col_land[c];
            if v.is_finite() {
                has_land[c] = true;
                let f = ((v - z0) / VOX).floor().max(0.0).min(nz as f64);
                kg[c] = f as usize;
            }
        }
        let (ox, oy) = (-margins[0], -margins[2]);
        let origin = [ox, oy, z0];
        let dims = [nx, ny, nz];
        // every body's box of cubes, then the bodies of each column (counted, then placed)
        let mut boxes: Vec<(u8, u32, [usize; 3], [usize; 3])> = Vec::new();
        for t in 0..g.tri_r.len() {
            let v = &g.tris[9 * t..9 * t + 9];
            let r = g.tri_r[t];
            let mut lo = [0.0; 3];
            let mut hi = [0.0; 3];
            for a in 0..3 {
                lo[a] = npmin(npmin(v[a], v[3 + a]), v[6 + a]) - r;
                hi[a] = npmax(npmax(v[a], v[3 + a]), v[6 + a]) + r;
            }
            if let Some((l, h)) = cube_box(lo, hi, origin, dims) {
                boxes.push((TRIANGLE, t as u32, l, h));
            }
        }
        for s in 0..g.solid_r.len() {
            let lo = [
                g.solid_min[3 * s],
                g.solid_min[3 * s + 1],
                g.solid_min[3 * s + 2],
            ];
            let hi = [
                g.solid_max[3 * s],
                g.solid_max[3 * s + 1],
                g.solid_max[3 * s + 2],
            ];
            if let Some((l, h)) = cube_box(lo, hi, origin, dims) {
                boxes.push((SOLID, s as u32, l, h));
            }
        }
        for s in 0..g.seg_r.len() {
            let v = &g.segs[6 * s..6 * s + 6];
            let r = g.seg_r[s];
            let mut lo = [0.0; 3];
            let mut hi = [0.0; 3];
            for a in 0..3 {
                lo[a] = npmin(v[a], v[3 + a]) - r;
                hi[a] = npmax(v[a], v[3 + a]) + r;
            }
            if let Some((l, h)) = cube_box(lo, hi, origin, dims) {
                boxes.push((SEGMENT, s as u32, l, h));
            }
        }
        let mut count = vec![0usize; cols + 1];
        for (_k, _i, l, h) in &boxes {
            for i in l[0]..=h[0] {
                let row = &mut count[i * ny + 1..];
                for j in l[1]..=h[1] {
                    row[j] += 1;
                }
            }
        }
        for c in 0..cols {
            count[c + 1] += count[c];
        }
        let start = count.clone();
        let mut at = count;
        let mut entries = vec![0u32; start[cols]];
        let mut bodies = Vec::with_capacity(boxes.len());
        for (b, (kind, index, l, h)) in boxes.iter().enumerate() {
            bodies.push(Entry {
                kind: *kind,
                index: *index,
                klo: l[2] as u16,
                khi: h[2] as u16,
            });
            for i in l[0]..=h[0] {
                for j in l[1]..=h[1] {
                    let c = i * ny + j;
                    entries[at[c]] = b as u32;
                    at[c] += 1;
                }
            }
        }
        Grid {
            g,
            nx,
            ny,
            ox,
            oy,
            z0,
            nz,
            kg,
            has_land,
            max_k: vec![NOT_YET; cols],
            start,
            entries,
            bodies,
            filled: vec![0; cols],
            col_runs: Vec::new(),
            col_bits: Vec::new(),
            probed: vec![0; cols],
            probes: Vec::new(),
            runs: Vec::new(),
            run_col: Vec::new(),
            state: Vec::new(),
            side: Vec::new(),
            queue: Vec::new(),
            info: Info {
                layers: nz,
                ..Default::default()
            },
        }
    }

    fn solid_at(&self, e: &Entry, centre: V3) -> bool {
        let g = self.g;
        let i = e.index as usize;
        match e.kind {
            TRIANGLE => {
                let r = g.tri_r[i];
                let half = VOX / 2.0 + r;
                box_triangle_overlap(centre, [half, half, half], &g.tris[9 * i..9 * i + 9])
            }
            SOLID => {
                let (a, b) = (g.solid_start[i], g.solid_start[i + 1]);
                let mut worst = f64::NAN;
                for p in a..b {
                    let pl = &g.planes[4 * p..4 * p + 4];
                    let v = pl[0] * centre[0] + pl[1] * centre[1] + pl[2] * centre[2] + pl[3];
                    worst = if p == a { v } else { npmax(worst, v) };
                }
                b > a && worst <= g.solid_r[i]
            }
            _ => {
                let s = &g.segs[6 * i..6 * i + 6];
                let a = [s[0], s[1], s[2]];
                let d = [s[3] - s[0], s[4] - s[1], s[5] - s[2]];
                let d2 = segment_segment_d2(centre, [0.0, 0.0, 0.0], a, d);
                let reach = g.seg_r[i] + HALF_DIAGONAL;
                d2 <= reach * reach
            }
        }
    }

    /// Fill column c (its solid cubes and free runs) once; returns its runs.
    fn fill(&mut self, c: usize) -> (usize, usize) {
        let f = self.filled[c];
        if f != 0 {
            return self.col_runs[f as usize - 1];
        }
        let nz = self.nz;
        let mut bits = [0u64; WORDS];
        for k in 0..self.kg[c] {
            bits[k >> 6] |= 1u64 << (k & 63);
        }
        let (i, j) = (c / self.ny, c % self.ny);
        let cx = self.ox + (i as f64 + 0.5) * VOX;
        let cy = self.oy + (j as f64 + 0.5) * VOX;
        for n in self.start[c]..self.start[c + 1] {
            let e = self.bodies[self.entries[n] as usize];
            for k in e.klo as usize..=e.khi as usize {
                if bits[k >> 6] >> (k & 63) & 1 != 0 {
                    continue;
                }
                let centre = [cx, cy, self.z0 + (k as f64 + 0.5) * VOX];
                if self.solid_at(&e, centre) {
                    bits[k >> 6] |= 1u64 << (k & 63);
                }
            }
        }
        let first = self.runs.len();
        let mut k = 0;
        while k < nz {
            if bits[k >> 6] >> (k & 63) & 1 != 0 {
                k += 1;
                continue;
            }
            let s = k;
            while k < nz && bits[k >> 6] >> (k & 63) & 1 == 0 {
                k += 1;
            }
            self.runs.push((s as u16, k as u16));
            self.run_col.push(c as u32);
            self.state.push(UNKNOWN);
            self.side.push(0);
        }
        let got = (first, self.runs.len() - first);
        self.col_runs.push(got);
        self.col_bits.push(bits);
        self.filled[c] = self.col_runs.len() as u32;
        self.info.columns += 1;
        self.info.runs += got.1;
        got
    }

    /// The free run of column c holding cube k, or None where the cube is solid.
    fn run_at(&mut self, c: usize, k: usize) -> Option<usize> {
        let (first, n) = self.fill(c);
        (first..first + n).find(|&r| (self.runs[r].0 as usize) <= k && k < self.runs[r].1 as usize)
    }

    /// The highest cube any body's box or the land reaches in column c (-1: none).
    fn top(&mut self, c: usize) -> i64 {
        if self.max_k[c] == NOT_YET {
            let mut m = if self.has_land[c] {
                self.kg[c] as i64 - 1
            } else {
                -1
            };
            for n in self.start[c]..self.start[c + 1] {
                m = m.max(self.bodies[self.entries[n] as usize].khi as i64);
            }
            self.max_k[c] = m;
        }
        self.max_k[c]
    }

    /// Whether cube k of column c is solid: from the column's cubes once it is filled, else by
    /// the tests `fill` makes for that cube alone (land below it, then the bodies whose boxes
    /// hold it), kept for the column.
    fn cube_solid(&mut self, c: usize, k: usize) -> bool {
        let f = self.filled[c];
        if f != 0 {
            let bits = &self.col_bits[f as usize - 1];
            return bits[k >> 6] >> (k & 63) & 1 != 0;
        }
        if k < self.kg[c] {
            return true;
        }
        let slot = match self.probed[c] {
            0 => {
                self.probes.push(([0; WORDS], [0; WORDS]));
                self.probed[c] = self.probes.len() as u32;
                self.probes.len() - 1
            }
            p => p as usize - 1,
        };
        let (w, bit) = (k >> 6, 1u64 << (k & 63));
        if self.probes[slot].0[w] & bit != 0 {
            return self.probes[slot].1[w] & bit != 0;
        }
        let (i, j) = (c / self.ny, c % self.ny);
        let cx = self.ox + (i as f64 + 0.5) * VOX;
        let cy = self.oy + (j as f64 + 0.5) * VOX;
        let centre = [cx, cy, self.z0 + (k as f64 + 0.5) * VOX];
        let mut solid = false;
        for n in self.start[c]..self.start[c + 1] {
            let e = self.bodies[self.entries[n] as usize];
            if (e.klo as usize) <= k && k <= e.khi as usize && self.solid_at(&e, centre) {
                solid = true;
                break;
            }
        }
        self.probes[slot].0[w] |= bit;
        if solid {
            self.probes[slot].1[w] |= bit;
        }
        solid
    }

    /// `sealed.Grid.sky_out` of the free cube (i0, j0, k0): how many of the directions `dirs`
    /// (x, y, z each) leave the grid, through its top or a side, before they meet a solid cube;
    /// counting stops at `need`.
    fn sky_out(&mut self, i0: usize, j0: usize, k0: usize, dirs: &[f64], need: usize) -> usize {
        let (nx, ny, nz) = (self.nx as i64, self.ny as i64, self.nz as i64);
        let mut out = 0;
        for d in dirs.chunks_exact(3) {
            self.info.sky_lines += 1;
            let (mut ci, mut cj, mut ck) = (i0 as i64, j0 as i64, k0 as i64);
            let delta = [1.0 / d[0].abs(), 1.0 / d[1].abs(), 1.0 / d[2].abs()];
            let mut tm = [0.5 * delta[0], 0.5 * delta[1], 0.5 * delta[2]];
            let step = [
                if d[0] > 0.0 { 1i64 } else { -1 },
                if d[1] > 0.0 { 1i64 } else { -1 },
                if d[2] > 0.0 { 1i64 } else { -1 },
            ];
            loop {
                if tm[0] <= tm[1] && tm[0] <= tm[2] {
                    ci += step[0];
                    tm[0] += delta[0];
                } else if tm[1] <= tm[2] {
                    cj += step[1];
                    tm[1] += delta[1];
                } else {
                    ck += step[2];
                    tm[2] += delta[2];
                }
                if ci < 0 || ci >= nx || cj < 0 || cj >= ny || ck >= nz {
                    out += 1;
                    break;
                }
                if ck < 0 || self.cube_solid((ci * ny + cj) as usize, ck as usize) {
                    break;
                }
            }
            if out >= need {
                break;
            }
        }
        out
    }

    /// Whether run r lets out to the sky or a column without land.
    fn sky(&self, r: usize) -> bool {
        let c = self.run_col[r] as usize;
        self.runs[r].1 as usize == self.nz || !self.has_land[c]
    }

    /// The sides of the grid column c is on (bits).
    fn sides_of(&self, c: usize) -> u8 {
        let (i, j) = (c / self.ny, c % self.ny);
        let mut b = 0;
        if i == 0 {
            b |= WEST;
        }
        if i == self.nx - 1 {
            b |= EAST;
        }
        if j == 0 {
            b |= SOUTH;
        }
        if j == self.ny - 1 {
            b |= NORTH;
        }
        b
    }

    /// Run r's pocket: (OPEN, SEALED or UNDECIDED, the sides an undecided one reaches),
    /// followed until it meets the sky or a column without land, or to its end.
    fn pocket(&mut self, r: usize) -> (u8, u8) {
        match self.state[r] {
            OPEN => return (OPEN, 0),
            SEALED => return (SEALED, 0),
            UNDECIDED => return (UNDECIDED, self.side[r]),
            _ => {}
        }
        let mut queue = std::mem::take(&mut self.queue);
        queue.clear();
        queue.push(r);
        self.state[r] = VISITING;
        let mut found = false;
        let mut sides = 0u8;
        let mut head = 0;
        let (nx, ny) = (self.nx, self.ny);
        'search: while head < queue.len() {
            let q = queue[head];
            head += 1;
            self.info.visits += 1;
            if self.sky(q) {
                found = true;
                break;
            }
            let c = self.run_col[q] as usize;
            sides |= self.sides_of(c);
            let (s, e) = self.runs[q];
            let (i, j) = (c / ny, c % ny);
            let mut next = [usize::MAX; 4];
            if i + 1 < nx {
                next[0] = c + ny;
            }
            if i > 0 {
                next[1] = c - ny;
            }
            if j + 1 < ny {
                next[2] = c + 1;
            }
            if j > 0 {
                next[3] = c - 1;
            }
            for &nc in &next {
                if nc == usize::MAX {
                    continue;
                }
                let (first, n) = self.fill(nc);
                for o in first..first + n {
                    let (os, oe) = self.runs[o];
                    if os < e && oe > s {
                        match self.state[o] {
                            OPEN => {
                                found = true;
                                break 'search;
                            }
                            UNKNOWN => {
                                self.state[o] = VISITING;
                                queue.push(o);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        let mark = if found {
            OPEN
        } else if sides != 0 {
            UNDECIDED
        } else {
            SEALED
        };
        let side = if mark == UNDECIDED { sides } else { 0 };
        for &q in &queue {
            self.state[q] = mark;
            self.side[q] = side;
        }
        self.queue = queue;
        (mark, side)
    }
}

/// `sealed.seal` of cell (cell_x, cell_y) in the grid reaching `margins` (west, east, south,
/// north) past it: `ground` is the (nx + 1) x (ny + 1) lattice (`dims`), `points` world x, y, z
/// rows; writes each point's answer to `out` (ANSWER_OPEN, ANSWER_SEALED, ANSWER_UNDECIDED, and
/// with `sky` (the sky test's directions and how many must get out) ANSWER_HIDDEN).
#[allow(clippy::too_many_arguments)]
pub fn seal(
    g: &Geometry,
    cell_x: i64,
    cell_y: i64,
    ground: &[f64],
    points: &[f64],
    margins: [f64; 4],
    sky: Option<(&[f64], usize)>,
    out: &mut [u8],
) -> Info {
    let m = points.len() / 3;
    let (nx, ny) = match dims(margins) {
        Some(d) => d,
        None => return Info::default(),
    };
    if m == 0 || ground.len() < (nx + 1) * (ny + 1) {
        for o in out.iter_mut() {
            *o = ANSWER_OPEN;
        }
        return Info::default();
    }
    let mut grid = Grid::new(g, ground, points, margins, (nx, ny));
    let (cx0, cy0) = (cell_x as f64 * CELL_SIZE, cell_y as f64 * CELL_SIZE);
    let (z0, nz) = (grid.z0, grid.nz);
    let mut sides = 0u8;
    // the sky test's answer per start cube (column * nz + cube): lines out, counted to `need`
    let mut looked: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for p in 0..m {
        out[p] = ANSWER_OPEN;
        let (x, y, z) = (points[3 * p], points[3 * p + 1], points[3 * p + 2]);
        let fi = ((x - cx0 + margins[0]) / VOX).floor();
        let fj = ((y - cy0 + margins[2]) / VOX).floor();
        let fk = ((z + 1.0 - z0) / VOX).floor();
        if !(fi >= 0.0
            && fi < nx as f64
            && fj >= 0.0
            && fj < ny as f64
            && fk >= 0.0
            && fk < nz as f64)
        {
            continue;
        }
        let (i, j, k) = (fi as usize, fj as usize, fk as usize);
        let c = i * ny + j;
        if k as i64 > grid.top(c) {
            continue; // nothing solid from here up: the sky
        }
        // a blade in a solid cube looks out of each free cube beside it whose pocket let it out
        // (open or undecided); a side of the grid or the sky above it there keeps it
        let mut beside = [(0usize, 0usize, 0usize, 0usize); 5];
        let mut n_beside = 0usize;
        let mut way_out = false;
        let (answer, side) = match grid.run_at(c, k) {
            Some(r) => match grid.pocket(r) {
                (OPEN, _) => (ANSWER_OPEN, 0),
                (UNDECIDED, s) => (ANSWER_UNDECIDED, s),
                _ => (ANSWER_SEALED, 0),
            },
            None => {
                let mut near_open = false;
                let mut near_sides = 0u8;
                for (di, dj, dk, bit) in [
                    (1i64, 0i64, 0usize, EAST),
                    (-1, 0, 0, WEST),
                    (0, 1, 0, NORTH),
                    (0, -1, 0, SOUTH),
                    (0, 0, 1, 0),
                ] {
                    let (ni, nj, nk) = (i as i64 + di, j as i64 + dj, k + dk);
                    if ni < 0 || ni >= nx as i64 || nj < 0 || nj >= ny as i64 {
                        near_sides |= bit; // a side of the grid
                        way_out = true;
                        continue;
                    }
                    if nk >= nz {
                        near_open = true; // above the grid: the sky
                        way_out = true;
                        continue;
                    }
                    let nc = ni as usize * ny + nj as usize;
                    if let Some(r) = grid.run_at(nc, nk) {
                        let lets_out = match grid.pocket(r) {
                            (OPEN, _) => {
                                near_open = true;
                                true
                            }
                            (UNDECIDED, s) => {
                                near_sides |= s;
                                true
                            }
                            _ => false,
                        };
                        if lets_out {
                            beside[n_beside] = (ni as usize, nj as usize, nk, r);
                            n_beside += 1;
                        }
                    }
                    if near_open && sky.is_none() {
                        break; // open: without the sky test the rest does not matter
                    }
                }
                if near_open {
                    (ANSWER_OPEN, 0)
                } else if near_sides != 0 {
                    (ANSWER_UNDECIDED, near_sides)
                } else {
                    (ANSWER_SEALED, 0)
                }
            }
        };
        let (mut answer, mut side) = (answer, side);
        if let Some((dirs, need)) = sky {
            if answer == ANSWER_OPEN || answer == ANSWER_UNDECIDED {
                // the cubes it looks out of: its own, or those beside it that let it out; it is
                // hidden when each has something solid above it (its run does not reach the top)
                // and fewer than `need` lines get out of the grid from it
                if let Some(r) = grid.run_at(c, k) {
                    beside[0] = (i, j, k, r);
                    n_beside = 1;
                }
                let mut hid = !way_out && n_beside > 0;
                for &(si, sj, sk, r) in &beside[..n_beside] {
                    if !hid {
                        break;
                    }
                    if (grid.runs[r].1 as usize) >= nz {
                        hid = false;
                        break;
                    }
                    let key = (si * ny + sj) * nz + sk;
                    let got = match looked.get(&key) {
                        Some(&v) => v,
                        None => {
                            grid.info.sky_cubes += 1;
                            let t = std::time::Instant::now();
                            let v = grid.sky_out(si, sj, sk, dirs, need);
                            grid.info.sky_seconds += t.elapsed().as_secs_f64();
                            looked.insert(key, v);
                            v
                        }
                    };
                    hid = got < need;
                }
                if hid {
                    answer = ANSWER_HIDDEN;
                    side = 0;
                    grid.info.hidden += 1;
                }
            }
        }
        out[p] = answer;
        sides |= side;
    }
    grid.info.sides = sides;
    grid.info
}
