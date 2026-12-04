//! Card trim: `cardfit.trimmed_fit` in Rust, given what numpy works out first.
//!
//! The Python twin stays the reference. numpy keeps three things: the projection of the opaque
//! texels on the support directions (`pts @ normals.T`, a BLAS product whose rounding depends on
//! the CPU's kernel), the direction tables (cos and sin, `billboard._support_fit_tables`) and the
//! trim levels (`cardfit._levels`, from np.geomspace). Everything else is here, with numpy's
//! operations in numpy's order:
//!
//! - `_side_tables`: the m + 1 outermost values of each direction, sorted (their values do not
//!   depend on how np.partition orders them), and np.searchsorted on them. Only those texels are
//!   kept with their indices: no other texel can lie beyond a side (`dropped`), and a sample of
//!   each direction bounds them, so one pass over the product finds them;
//! - `_Search.candidates` and `_descend`: the coordinate descent, row by row (a row that does not
//!   move in a sweep stays where it is, so stopping it early is what the vectorised sweeps do);
//! - `_polygons`: vertices `ax * s + bx * s_next`, the containment test, the shoelace sum in order;
//! - `dropped`, `polygon`, `_pools`, `erase_cost` with `outside_ranges`, `_clip` and
//!   `clamp_footprint`.
// Index loops mirror the numpy code they replace, and the negated comparisons keep numpy's
// answer for NaN (a comparison with NaN is False).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

const SHORTLIST: usize = 48;
const SWEEPS: usize = 3;
const CHUNK: usize = 512;
const SAFETY: f64 = 1.5;
const SHOWN: f64 = 1.0;
const ERASE_MIN_SIDE: usize = 8;

/// numpy's order for a sort or an argmin of floats: NaN after every number (argmin takes the
/// first NaN, as numpy does).
#[inline]
fn np_less(a: f64, b: f64) -> bool {
    if a.is_nan() {
        false
    } else if b.is_nan() {
        true
    } else {
        a < b
    }
}

/// ``np.argmin`` of a row: the first NaN, else the first smallest.
fn argmin(v: &[f64]) -> usize {
    if let Some(i) = v.iter().position(|x| x.is_nan()) {
        return i;
    }
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] < v[best] {
            best = i;
        }
    }
    best
}

/// ``np.clip(x, lo, hi)`` for float64.
#[inline]
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let m = if x.is_nan() || x > lo { x } else { lo };
    if m.is_nan() || m < hi {
        m
    } else {
        hi
    }
}

/// Python's ``max(a, b)`` and ``min(a, b)`` of floats.
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// numpy's min and max of a small float64 array (NaN wins).
fn np_min(v: impl Iterator<Item = f64>) -> f64 {
    let mut out = f64::INFINITY;
    let mut first = true;
    for x in v {
        if x.is_nan() {
            return x;
        }
        if first || x < out {
            out = x;
        }
        first = false;
    }
    out
}
fn np_max(v: impl Iterator<Item = f64>) -> f64 {
    let mut out = f64::NEG_INFINITY;
    let mut first = true;
    for x in v {
        if x.is_nan() {
            return x;
        }
        if first || x > out {
            out = x;
        }
        first = false;
    }
    out
}

pub struct Tables<'a> {
    pub k: usize,
    pub d: usize,
    pub normals: &'a [f64], // d x 2
    pub c: &'a [i64],       // m x k
    pub ax: &'a [f64],      // m x k
    pub bx: &'a [f64],
    pub ay: &'a [f64],
    pub by: &'a [f64],
}

impl Tables<'_> {
    fn rows(&self) -> usize {
        self.c.len() / self.k
    }
}

pub struct Fit {
    pub polygon: Vec<[f64; 2]>,
    pub area: f64,
    pub drop: Vec<bool>, // over the opaque texels, in np.nonzero order
    pub erased: f64,
    pub cost: f64,
}

struct Search<'a> {
    t: &'a Tables<'a>,
    h: usize,
    w: usize,
    outer: usize,      // texels kept per direction in `top`
    top: Vec<f64>,     // d x outer: the negated projections of the outermost texels, rising
    top_idx: Vec<u32>, // d x outer: their texels
    levels: Vec<usize>,
    keep: Vec<f64>,   // d x L
    beyond: Vec<i64>, // d x L
    margin: Vec<f64>,
    slack: Vec<f64>,
    inside_only: bool,
    sorted: bool, // `top` sorted (a NaN among it), else only at `levels`
}

impl<'a> Search<'a> {
    fn new(
        t: &'a Tables<'a>,
        h: usize,
        w: usize,
        proj: &[f64],
        levels: &[i64],
        inside_only: bool,
    ) -> Search<'a> {
        Search::with_order(t, h, w, proj, levels, inside_only, false)
    }

    /// ``sort_all``: every direction's outermost values sorted, as the search did before it selected (the tests).
    fn with_order(
        t: &'a Tables<'a>,
        h: usize,
        w: usize,
        proj: &[f64],
        levels: &[i64],
        inside_only: bool,
        sort_all: bool,
    ) -> Search<'a> {
        let d = t.d;
        let n = proj.len() / d;
        let levels: Vec<usize> = levels.iter().map(|&l| l as usize).collect();
        let (wf, hf) = (w as f64, h as f64);
        let texel: Vec<f64> = (0..d)
            .map(|j| t.normals[2 * j].abs() / wf + t.normals[2 * j + 1].abs() / hf)
            .collect();
        let margin = texel.iter().map(|&x| SAFETY * x).collect();
        let slack: Vec<f64> = texel.iter().map(|&x| (SAFETY - SHOWN) * x).collect();
        // _side_tables
        let nl = levels.len();
        let m = (n - 1).min(*levels.last().unwrap());
        let outer = m + 1;
        let picks: Vec<usize> = levels.iter().map(|&lv| lv.min(m)).collect();
        let (top, top_idx, sorted) = outermost(
            proj,
            n,
            d,
            outer,
            if sort_all { None } else { Some(&picks) },
        );
        let mut keep = vec![0.0; d * nl];
        let mut beyond = vec![0i64; d * nl];
        for j in 0..d {
            let top = &top[j * outer..(j + 1) * outer];
            for (l, &lv) in levels.iter().enumerate() {
                let lv = lv.min(m);
                keep[j * nl + l] = -top[lv];
                let v = top[lv] - slack[j] - 1e-12;
                // np.searchsorted(top, v, 'left'): how many are below v. v is under top[lv]
                // (slack > 0), and `top` holds every value under top[lv] before it (see
                // `outermost`), so they are counted there.
                beyond[j * nl + l] = if sorted {
                    top.partition_point(|&x| np_less(x, v))
                } else {
                    top[..lv].iter().filter(|&&x| np_less(x, v)).count()
                } as i64;
            }
        }
        Search {
            t,
            h,
            w,
            outer,
            top,
            top_idx,
            levels,
            keep,
            beyond,
            margin,
            slack,
            inside_only,
            sorted,
        }
    }

    fn nl(&self) -> usize {
        self.levels.len()
    }

    /// ``_polygons`` of one direction set (row) for one set of support values: (x, y, area, ok).
    fn polygon(&self, row: usize, sup: &[f64], x: &mut [f64], y: &mut [f64]) -> (f64, bool) {
        let t = self.t;
        let k = t.k;
        for i in 0..k {
            let nx = sup[(i + 1) % k];
            let at = row * k + i;
            x[i] = t.ax[at] * sup[i] + t.bx[at] * nx;
            y[i] = t.ay[at] * sup[i] + t.by[at] * nx;
        }
        let mut ok = true;
        if k != 3 {
            'outer: for i in 0..k {
                for j in 0..k {
                    let dj = t.c[row * k + j] as usize;
                    let v = x[i] * t.normals[2 * dj] + y[i] * t.normals[2 * dj + 1];
                    if !(v <= sup[j] + 1e-7) {
                        ok = false;
                        break 'outer;
                    }
                }
            }
        }
        if self.inside_only {
            for i in 0..k {
                if !(x[i] >= -1e-8 && x[i] <= 1.0 + 1e-8 && y[i] >= -1e-8 && y[i] <= 1.0 + 1e-8) {
                    ok = false;
                }
            }
        }
        let mut s = 0.0f64;
        for i in 0..k {
            let n = (i + 1) % k;
            let term = x[i] * y[n] - y[i] * x[n];
            s = if i == 0 { term } else { s + term };
        }
        (0.5 * s.abs(), ok)
    }

    /// ``_descend`` of one row: (levels, area in texels, cost).
    fn descend(&self, row: usize, lam: f64) -> (Vec<usize>, f64, f64) {
        let t = self.t;
        let (k, nl) = (t.k, self.nl());
        let wh = (self.w * self.h) as f64;
        let dirs: Vec<usize> = (0..k).map(|i| t.c[row * k + i] as usize).collect();
        let tt = |i: usize, l: usize| self.keep[dirs[i] * nl + l] + self.margin[dirs[i]];
        let bb = |i: usize, l: usize| self.beyond[dirs[i] * nl + l];
        let mut lev = vec![0usize; k];
        let mut sup: Vec<f64> = (0..k).map(|i| tt(i, 0)).collect();
        let (mut x, mut y) = (vec![0.0; k], vec![0.0; k]);
        let mut trial = vec![0.0; k];
        let mut cost = vec![0.0; nl];
        for _ in 0..(if nl > 1 { SWEEPS } else { 0 }) {
            let mut moved = false;
            for i in 0..k {
                let total: i64 = (0..k).map(|j| bb(j, lev[j])).sum();
                let others = total - bb(i, lev[i]);
                for l in 0..nl {
                    trial.copy_from_slice(&sup);
                    trial[i] = tt(i, l);
                    let (area, ok) = self.polygon(row, &trial, &mut x, &mut y);
                    cost[l] = if ok {
                        area * wh + lam * ((others + bb(i, l)) as f64)
                    } else {
                        f64::INFINITY
                    };
                }
                let best = argmin(&cost);
                if cost[best] < cost[lev[i]] - 1e-9 {
                    moved = true;
                    lev[i] = best;
                    sup[i] = tt(i, best);
                }
            }
            if !moved {
                break;
            }
        }
        let (area, ok) = self.polygon(row, &sup, &mut x, &mut y);
        let area = area * wh;
        let total: i64 = (0..k).map(|j| bb(j, lev[j])).sum();
        let cost = if ok {
            area + lam * (total as f64)
        } else {
            f64::INFINITY
        };
        (lev, area, cost)
    }

    /// ``candidates``: the ``count`` best direction sets with their levels and areas.
    fn candidates(&self, lam: f64, count: usize) -> Vec<(usize, Vec<usize>, f64)> {
        let t = self.t;
        let (k, nl) = (t.k, self.nl());
        let wh = (self.w * self.h) as f64;
        let rows = t.rows();
        let (mut x, mut y) = (vec![0.0; k], vec![0.0; k]);
        let mut sup = vec![0.0; k];
        let least: Vec<f64> = (0..rows)
            .map(|r| {
                for i in 0..k {
                    let d = t.c[r * k + i] as usize;
                    sup[i] = self.keep[d * nl + nl - 1] + self.margin[d];
                }
                let a = self.polygon(r, &sup, &mut x, &mut y).0 * wh;
                // np.nan_to_num(nan=0, posinf=0)
                if a.is_nan() || a == f64::INFINITY {
                    0.0
                } else if a == f64::NEG_INFINITY {
                    f64::MIN
                } else {
                    a
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&a, &b| fcmp(least[a], least[b])); // stable
        let mut found: Vec<(f64, usize, Vec<usize>, f64)> = Vec::new();
        for chunk in order.chunks(CHUNK) {
            if found.len() >= count && least[chunk[0]] > found[count - 1].0 {
                break;
            }
            for &r in chunk {
                let (lev, area, cost) = self.descend(r, lam);
                if cost.is_finite() {
                    found.push((cost, r, lev, area));
                }
            }
            found.sort_by(|a, b| fcmp(a.0, b.0).then(a.1.cmp(&b.1)));
            found.truncate(count.max(1));
        }
        found
            .into_iter()
            .map(|(_c, r, lev, area)| (r, lev, area))
            .collect()
    }

    /// ``dropped``: the opaque texels a card of these levels cannot show whole, as sorted texel
    /// indices (np.nonzero order). Only the outermost texels of a direction can lie beyond one of
    /// its sides: the others lie at or under its last level's support value.
    fn dropped(&self, row: usize, lev: &[usize]) -> Vec<usize> {
        let t = self.t;
        let (k, nl, outer) = (t.k, self.nl(), self.outer);
        let mut out = Vec::new();
        for i in 0..k {
            let dj = t.c[row * k + i] as usize;
            let v = (self.keep[dj * nl + lev[i]] + self.slack[dj]) + 1e-12;
            // `top` holds the projections negated: -x > v >= -top[lv] puts x under top[lv], so
            // the texels beyond the side are all before lv (see `outermost`)
            let at = dj * outer;
            if self.sorted {
                let end = self.top[at..at + outer].partition_point(|&x| -x > v);
                out.extend(self.top_idx[at..at + end].iter().map(|&p| p as usize));
                continue;
            }
            let lv = self.levels[lev[i]].min(outer - 1);
            out.extend(
                self.top[at..at + lv]
                    .iter()
                    .zip(&self.top_idx[at..at + lv])
                    .filter(|&(&x, _)| -x > v)
                    .map(|(_, &p)| p as usize),
            );
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// ``polygon``: the card's vertices (clipped to the texture for quads and rectangles).
    fn card(&self, row: usize, lev: &[usize]) -> Vec<[f64; 2]> {
        let t = self.t;
        let (k, nl) = (t.k, self.nl());
        let sup: Vec<f64> = (0..k)
            .map(|i| {
                let dj = t.c[row * k + i] as usize;
                self.keep[dj * nl + lev[i]] + self.margin[dj]
            })
            .collect();
        let (mut x, mut y) = (vec![0.0; k], vec![0.0; k]);
        self.polygon(row, &sup, &mut x, &mut y);
        (0..k)
            .map(|i| {
                if self.inside_only {
                    [np_clip(x[i], 0.0, 1.0), np_clip(y[i], 0.0, 1.0)]
                } else {
                    [x[i], y[i]]
                }
            })
            .collect()
    }
}

/// A float's place in the order of floats, as an integer (-0.0 just under 0.0).
fn order_key(x: f64) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 {
        !b
    } else {
        b ^ (1 << 63)
    }
}

fn from_order_key(k: u64) -> f64 {
    f64::from_bits(if k >> 63 == 1 { k ^ (1 << 63) } else { !k })
}

/// Per direction, the ``count`` texels furthest along it: their negated projections and their
/// texels, d x count each. ``proj``: n x d. A sample gives each direction a bound most texels lie
/// under; one pass over ``proj`` collects the rest (a direction with too few looks at every
/// texel).
///
/// They are not sorted. At each place in ``picks`` (rising) the value is the one a
/// sort puts there (numpy's ``partition`` then ``sort`` of ``-proj``), and every value before it
/// is at or under it, every value after it at or over it: all the search reads is the values at
/// those places and which values lie under them. Sorting every direction's few thousand texels
/// was most of the search's set-up. With a NaN among them (no order to keep) they are sorted.
/// ``picks`` None: every direction sorted. The third value: sorted.
fn outermost(
    proj: &[f64],
    n: usize,
    d: usize,
    count: usize,
    picks: Option<&[usize]>,
) -> (Vec<f64>, Vec<u32>, bool) {
    let picks = picks.map(|p| {
        let mut p = p.to_vec();
        p.sort_unstable();
        p.dedup();
        p
    });
    let mut cands: Vec<Vec<(u64, u32)>> = vec![Vec::new(); d];
    let mut done = vec![false; d];
    if count < n / 4 && n >= 4096 {
        let rows: Vec<usize> = (0..n).step_by(n / 2048).collect();
        let want = ((count as f64 / n as f64) * rows.len() as f64 * 2.0) as usize + 32;
        if want < rows.len() {
            let mut bounds = vec![0u64; d];
            // the sampled rows read once, row by row (direction by direction, each
            // read touched every sampled row again)
            let r = rows.len();
            let mut samples = vec![0u64; d * r];
            for (o, &p) in rows.iter().enumerate() {
                for (j, &x) in proj[p * d..(p + 1) * d].iter().enumerate() {
                    samples[j * r + o] = order_key(-x);
                }
            }
            for (b, sample) in bounds.iter_mut().zip(samples.chunks_exact_mut(r)) {
                sample.select_nth_unstable(want);
                *b = sample[want];
            }
            // a row's tests made into bits first, then only the few set ones taken:
            // a branch per direction and texel, taken at random about one time in twenty, was
            // most of this pass
            let mut keys = [0u64; 64];
            for (p, row) in proj.chunks_exact(d).enumerate() {
                for (j0, part) in row.chunks(64).enumerate() {
                    let base = j0 * 64;
                    let mut m = 0u64;
                    for (j, &x) in part.iter().enumerate() {
                        let key = order_key(-x);
                        keys[j] = key;
                        m |= ((key <= bounds[base + j]) as u64) << j;
                    }
                    while m != 0 {
                        let j = m.trailing_zeros() as usize;
                        cands[base + j].push((keys[j], p as u32));
                        m &= m - 1;
                    }
                }
            }
            for (c, f) in cands.iter_mut().zip(done.iter_mut()) {
                *f = c.len() >= count;
                if !*f {
                    c.clear();
                }
            }
        }
    }
    let mut vals = Vec::with_capacity(d * count);
    let mut idx = Vec::with_capacity(d * count);
    for (j, c) in cands.iter_mut().enumerate() {
        if !done[j] {
            *c = (0..n)
                .map(|p| (order_key(-proj[p * d + j]), p as u32))
                .collect();
        }
        if count < c.len() {
            c.select_nth_unstable(count - 1);
            c.truncate(count);
        }
        match &picks {
            None => c.sort_unstable(),
            Some(picks) => {
                if c.iter().any(|&(key, _)| from_order_key(key).is_nan()) {
                    // no order to keep with a NaN: every direction sorted, as before
                    return outermost(proj, n, d, count, None);
                }
                // the places from the last back: each select stays in the part before the last
                let mut end = c.len();
                for &at in picks.iter().rev() {
                    if at < end {
                        c[..end].select_nth_unstable(at);
                        end = at;
                    }
                }
            }
        }
        for &(key, p) in c.iter() {
            vals.push(from_order_key(key));
            idx.push(p);
        }
    }
    (vals, idx, picks.is_none())
}

fn fcmp(a: f64, b: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(&b).unwrap(),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (true, true) => Ordering::Equal,
    }
}

// ----------------------------------------------------------------------------- the clamp footprint
/// ``_clip``: Sutherland-Hodgman against one axis-aligned line.
fn clip(poly: &[[f64; 2]], axis: usize, bound: f64, keep_below: bool) -> Vec<[f64; 2]> {
    let n = poly.len();
    let mut out = Vec::new();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let ina = if keep_below {
            a[axis] <= bound
        } else {
            a[axis] >= bound
        };
        let inb = if keep_below {
            b[axis] <= bound
        } else {
            b[axis] >= bound
        };
        if ina {
            out.push(a);
        }
        if ina != inb {
            let t = (bound - a[axis]) / (b[axis] - a[axis]);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
    }
    out
}

/// ``outside_ranges``: where a card leaves the unit square, (side, from, to).
fn outside_ranges(p: &[[f64; 2]]) -> Vec<(usize, f64, f64)> {
    let eps = 1e-7;
    let mut out = Vec::new();
    for (side, &(axis, bound, below)) in [
        (0usize, 0.0, true),
        (0, 1.0, false),
        (1, 0.0, true),
        (1, 1.0, false),
    ]
    .iter()
    .enumerate()
    {
        let reach = if below {
            bound - np_min(p.iter().map(|v| v[axis]))
        } else {
            np_max(p.iter().map(|v| v[axis])) - bound
        };
        if reach <= eps {
            continue;
        }
        let part = clip(p, axis, bound, below);
        if part.len() < 3 {
            continue;
        }
        let other = 1 - axis;
        out.push((
            side,
            np_min(part.iter().map(|v| v[other])),
            np_max(part.iter().map(|v| v[other])),
        ));
    }
    out
}

/// ``_edge_texels``.
fn edge_texels(lo: f64, hi: f64, n: usize, reach: f64) -> (i64, i64) {
    let nf = n as f64;
    let a = py_min(py_max(lo, 0.5 / nf), 1.0 - 0.5 / nf) * nf - 0.5;
    let b = py_min(py_max(hi, 0.5 / nf), 1.0 - 0.5 / nf) * nf - 0.5;
    let first = (a - reach + 1e-9).floor() as i64 + 1;
    let last = (b + reach - 1e-9).ceil() as i64 - 1;
    (first.max(0), last.min(n as i64 - 1))
}

/// ``clamp_footprint`` of one card for a level of ``h`` x ``w`` texels: the texels it marks (all
/// on the level's edge), as sorted indices.
fn clamp_footprint(ranges: &[(usize, f64, f64)], h: usize, w: usize, threshold: i64) -> Vec<usize> {
    let mut marked = Vec::new();
    let reach = 1.0 - (threshold.clamp(1, 254) as f64) / 255.0;
    for &(side, lo, hi) in ranges {
        if side < 2 {
            let (a, b) = edge_texels(lo, hi, h, reach);
            let col = if side == 0 { 0 } else { w - 1 };
            if a <= b {
                marked.extend((a.max(0)..=b).map(|r| r as usize * w + col));
            }
        } else {
            let (a, b) = edge_texels(lo, hi, w, reach);
            let row = if side == 2 { 0 } else { h - 1 };
            if a <= b {
                marked.extend((a.max(0)..=b).map(|c| row * w + c as usize));
            }
        }
    }
    marked.sort_unstable();
    marked.dedup();
    marked
}

/// ``_pools``: opaque base texels under each texel of the mip levels that count.
fn pools(opaque: &[bool], h: usize, w: usize) -> Vec<(usize, usize, Vec<i64>)> {
    let mut out = Vec::new();
    let mut n = 1;
    while h.is_multiple_of(1 << n)
        && w.is_multiple_of(1 << n)
        && (h >> n).min(w >> n) >= ERASE_MIN_SIDE
    {
        let f = 1 << n;
        let (ph, pw) = (h >> n, w >> n);
        let mut pool = vec![0i64; ph * pw];
        for yy in 0..h {
            for xx in 0..w {
                if opaque[yy * w + xx] {
                    pool[(yy / f) * pw + xx / f] += 1;
                }
            }
        }
        out.push((ph, pw, pool));
        n += 1;
    }
    out
}

/// ``erase_cost``. ``gone``: the opaque texels the card drops (their indices in np.nonzero order).
fn erase_cost(
    polygon: &[[f64; 2]],
    pools: &[(usize, usize, Vec<i64>)],
    ys: &[usize],
    xs: &[usize],
    gone: &[usize],
    threshold: i64,
) -> f64 {
    if pools.is_empty() {
        return 0.0;
    }
    let ranges = outside_ranges(polygon);
    if ranges.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f64;
    for (lvl, (ph, pw, pool)) in pools.iter().enumerate() {
        let n = lvl + 1;
        let fp = clamp_footprint(&ranges, *ph, *pw, threshold);
        if fp.is_empty() {
            continue;
        }
        let s: i64 = fp.iter().map(|&i| pool[i]).sum();
        total += s as f64;
        if !gone.is_empty() {
            let c = gone
                .iter()
                .filter(|&&p| {
                    fp.binary_search(&((ys[p] >> n) * pw + (xs[p] >> n)))
                        .is_ok()
                })
                .count() as i64;
            total -= c as f64;
        }
    }
    total / (pools.len() + 1) as f64
}

/// The best card so far: cost, polygon, area, the texels it drops, erased.
type Best = (f64, Vec<[f64; 2]>, f64, Vec<usize>, f64);

/// ``trimmed_fit`` after its first test (at least TRIM_MIN_TEXELS opaque texels). ``opaque``: the
/// mask, h x w; ``proj``: numpy's ``pts @ normals.T`` for its opaque texels in np.nonzero order.
#[allow(clippy::too_many_arguments)]
pub fn trimmed_fit(
    t: &Tables,
    opaque: &[bool],
    h: usize,
    w: usize,
    proj: &[f64],
    levels: &[i64],
    lam: f64,
    threshold: i64,
    erase: bool,
    triangle: bool,
) -> Result<Option<Fit>, String> {
    let n = proj.len() / t.d;
    let mut ys = Vec::with_capacity(n);
    let mut xs = Vec::with_capacity(n);
    for yy in 0..h {
        for xx in 0..w {
            if opaque[yy * w + xx] {
                ys.push(yy);
                xs.push(xx);
            }
        }
    }
    if ys.len() != n || n == 0 || levels.is_empty() {
        return Err(format!("{} opaque texels for {} projections", ys.len(), n));
    }
    let timing = std::env::var_os("FO4GL_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let search = Search::new(t, h, w, proj, levels, !triangle);
    let t1 = std::time::Instant::now();
    let pools = if erase && triangle {
        pools(opaque, h, w)
    } else {
        Vec::new()
    };
    let count = if pools.is_empty() { 1 } else { SHORTLIST };
    let t2 = std::time::Instant::now();
    let cands = search.candidates(lam, count);
    let t3 = std::time::Instant::now();
    let mut best: Option<Best> = None;
    let ncand = cands.len();
    for (row, lev, area) in cands {
        let listed = search.dropped(row, &lev);
        let poly = search.card(row, &lev);
        let erased = if pools.is_empty() {
            0.0
        } else {
            erase_cost(&poly, &pools, &ys, &xs, &listed, threshold)
        };
        let dropped = listed.len() as i64;
        let cost = area + lam * (dropped as f64 + erased);
        if best.as_ref().is_none_or(|b| cost < b.0 - 1e-9) {
            best = Some((cost, poly, area, listed, erased));
        }
    }
    if timing {
        let t4 = std::time::Instant::now();
        eprintln!(
            "[trim] n {n} rows {} levels {} new {:.1} pools {:.1} candidates {:.1} ({ncand}) shortlist {:.1} ms",
            t.rows(),
            levels.len(),
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3,
            (t3 - t2).as_secs_f64() * 1e3,
            (t4 - t3).as_secs_f64() * 1e3
        );
    }
    Ok(best.map(|(cost, polygon, area, gone, erased)| {
        let mut drop = vec![false; h * w];
        for &p in &gone {
            drop[ys[p] * w + xs[p]] = true;
        }
        Fit {
            polygon,
            area,
            drop,
            erased,
            cost,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn selected_sides_read_as_the_sorted_ones() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for case in 0..60 {
            let d = [8usize, 64, 70][case % 3];
            let k = 3;
            let n = [50usize, 900, 5000, 20000][case % 4];
            let normals: Vec<f64> = (0..d)
                .flat_map(|j| {
                    let a = j as f64 * std::f64::consts::TAU / d as f64;
                    [a.cos(), a.sin()]
                })
                .collect();
            let rows = 40;
            let c: Vec<i64> = (0..rows * k)
                .map(|_| (rng(&mut s) * d as f64) as i64)
                .collect();
            let zeros = vec![0.0; rows * k];
            let t = Tables {
                k,
                d,
                normals: &normals,
                c: &c,
                ax: &zeros,
                bx: &zeros,
                ay: &zeros,
                by: &zeros,
            };
            // coarse values, so many are equal
            let proj: Vec<f64> = (0..n * d)
                .map(|_| (rng(&mut s) * 300.0).floor() / 300.0 - 0.5)
                .collect();
            let top = (n as f64 * 0.05) as i64 + 1;
            let mut levels: Vec<i64> = vec![0, 1, 2, 5, 11, top / 4, top / 2, top];
            levels.sort_unstable();
            levels.dedup();
            let a = Search::with_order(&t, 64, 64, &proj, &levels, false, false);
            let b = Search::with_order(&t, 64, 64, &proj, &levels, false, true);
            assert!(!a.sorted && b.sorted);
            assert_eq!(a.keep, b.keep, "case {case}");
            assert_eq!(a.beyond, b.beyond, "case {case}");
            for row in 0..rows {
                let lev: Vec<usize> = (0..k)
                    .map(|_| (rng(&mut s) * levels.len() as f64) as usize)
                    .collect();
                assert_eq!(
                    a.dropped(row, &lev),
                    b.dropped(row, &lev),
                    "case {case} row {row}"
                );
            }
        }
    }
}
