//! Texture finishing and the atlas: `dds.bleed_rgb` in Rust.
//!
//! The Python twin stays the reference. `bleed_rgb` fills the texels outside the known ones ring
//! by ring: a texel next to a filled one gets the float32 mean of its filled 8-neighbours, summed
//! in the order of the neighbour offsets (an unfilled neighbour adds 0.0 x 0.0), the rings that are
//! filled at a step reading only what was filled before it. The rings are the breadth-first
//! distances from the known texels (8-neighbourhood), so they are found once and each is filled in
//! place: a texel of the same ring counts 0 and adds +0.0 whether it is filled yet or not. What
//! no ring reaches gets the mean of the known texels: numpy's `mean(axis=0)` of the (texels x
//! channels) float32 array sums each channel in texel order, from 0.0, then divides by the count.
//! As in the Python, the image has a frame of one texel that is never filled, so every texel has
//! its 8 neighbours at fixed offsets.

#![allow(clippy::needless_range_loop)]

#[inline]
fn round_u8(v: f32) -> u8 {
    // np.clip(np.floor(v + 0.5), 0, 255).astype(np.uint8) of a float32
    let g = v + 0.5f32;
    if (0.0..8388608.0).contains(&g) {
        // a cast truncates, which is the floor here (not a call to floorf, whose
        // answer it is: 0 <= g < 2^23, and -0.0 gives 0 either way)
        return (g as u32).min(255) as u8;
    }
    let f = g.floor();
    let c = if f.is_nan() || f > 0.0 { f } else { 0.0 };
    let c = if c.is_nan() || c < 255.0 { c } else { 255.0 };
    c as u8
}

const NONE: u8 = u8::MAX; // never filled (and the frame)

/// `dds.bleed_rgb` of an h x w x c image read from ``rgb`` (rows ``stride`` bytes apart, texels
/// ``px`` apart), written to ``out`` (h x w x c).
#[allow(clippy::too_many_arguments)]
pub fn bleed(
    rgb: &[u8],
    stride: usize,
    px: usize,
    h: usize,
    w: usize,
    c: usize,
    known: &[u8],
    steps: usize,
    out: &mut [u8],
) {
    if px == c && stride == w * c {
        out.copy_from_slice(&rgb[..h * w * c]);
    } else {
        for y in 0..h {
            let row = &rgb[y * stride..y * stride + px * (w - 1) + c];
            let o = &mut out[y * w * c..(y + 1) * w * c];
            for (x, t) in o.chunks_exact_mut(c).enumerate() {
                for ch in 0..c {
                    t[ch] = row[x * px + ch];
                }
            }
        }
    }
    let bits = Bits::from_mask(h, w, |y, x| known[y * w + x] != 0);
    bleed_in_place(out, w * c, c, h, w, c, &bits, steps);
}

/// One bit per texel, rows of whole 64-bit words (the bits past ``w`` clear).
struct Bits {
    h: usize,
    w: usize,
    words: usize, // a row's
    b: Vec<u64>,
}

impl Bits {
    fn empty(h: usize, w: usize) -> Bits {
        let words = w.div_ceil(64);
        Bits {
            h,
            w,
            words,
            b: vec![0; h * words],
        }
    }

    fn from_mask(h: usize, w: usize, set: impl Fn(usize, usize) -> bool) -> Bits {
        let mut out = Bits::empty(h, w);
        for y in 0..h {
            let row = &mut out.b[y * out.words..(y + 1) * out.words];
            for x in 0..w {
                if set(y, x) {
                    row[x >> 6] |= 1 << (x & 63);
                }
            }
        }
        out
    }

    fn tail(&self) -> u64 {
        // the bits of a row's last word inside the image
        match self.w & 63 {
            0 => u64::MAX,
            r => (1u64 << r) - 1,
        }
    }

    fn count(&self) -> usize {
        self.b.iter().map(|v| v.count_ones() as usize).sum()
    }

    fn any(&self) -> bool {
        self.b.iter().any(|&v| v != 0)
    }

    /// The texels with a texel of ``self`` among their 8 neighbours or themselves (inside the
    /// image: the frame is never reached).
    fn dilate(&self) -> Bits {
        let (h, n) = (self.h, self.words);
        let mut out = Bits::empty(h, self.w);
        let mut col = vec![0u64; n];
        let tail = self.tail();
        for y in 0..h {
            for (k, v) in col.iter_mut().enumerate() {
                let mut a = self.b[y * n + k];
                if y > 0 {
                    a |= self.b[(y - 1) * n + k];
                }
                if y + 1 < h {
                    a |= self.b[(y + 1) * n + k];
                }
                *v = a;
            }
            let row = &mut out.b[y * n..(y + 1) * n];
            for k in 0..n {
                let a = col[k];
                let from_left = if k > 0 { col[k - 1] >> 63 } else { 0 };
                let from_right = if k + 1 < n { col[k + 1] << 63 } else { 0 };
                row[k] = a | (a << 1) | from_left | (a >> 1) | from_right;
            }
            row[n - 1] &= tail;
        }
        out
    }

    fn and_not(&self, other: &Bits) -> Bits {
        let mut out = Bits::empty(self.h, self.w);
        for ((o, &a), &b) in out.b.iter_mut().zip(&self.b).zip(&other.b) {
            *o = a & !b;
        }
        out
    }

    fn not(&self) -> Bits {
        let mut out = Bits::empty(self.h, self.w);
        let tail = self.tail();
        for (k, (o, &a)) in out.b.iter_mut().zip(&self.b).enumerate() {
            *o = !a
                & if k % self.words == self.words - 1 {
                    tail
                } else {
                    u64::MAX
                };
        }
        out
    }

    /// Every set texel, (y, x), in raster order.
    fn each(&self, mut f: impl FnMut(usize, usize)) {
        for y in 0..self.h {
            for k in 0..self.words {
                let mut v = self.b[y * self.words + k];
                while v != 0 {
                    let t = v.trailing_zeros() as usize;
                    f(y, (k << 6) + t);
                    v &= v - 1;
                }
            }
        }
    }
}

/// ``bleed`` of ``img`` in place (rows ``stride`` bytes apart, texels ``px`` apart, ``c``
/// channels): only the texels outside ``known`` are written, and every value read is a known
/// texel's.
///
/// The rings are found with whole words of bits: ring r is the texels the known ones
/// reach in r steps of the 8-neighbourhood and not in fewer, which is what the breadth-first
/// search found, texel by texel. A ring's texels read only texels of the rings before it, so the
/// order they are filled in does not matter: they are filled row by row (`bleed_reference`, the
/// search, filled them in the order it found them). About three times as fast.
#[allow(clippy::too_many_arguments)]
fn bleed_in_place(
    img: &mut [u8],
    stride: usize,
    px: usize,
    h: usize,
    w: usize,
    c: usize,
    known: &Bits,
    steps: usize,
) {
    let count = known.count();
    if count == 0 || count == h * w {
        return;
    }
    let ww = w + 2;
    let at = |y: usize, x: usize| (y + 1) * ww + x + 1;
    let offsets: [isize; 8] = [
        -(ww as isize) - 1,
        -(ww as isize),
        -(ww as isize) + 1,
        -1,
        1,
        ww as isize - 1,
        ww as isize,
        ww as isize + 1,
    ];
    // ring of every texel: 0 known, 1.. the step that fills it, NONE none (and the frame)
    let mut ring = vec![NONE; (h + 2) * ww];
    known.each(|y, x| ring[at(y, x)] = 0);
    let mut work = vec![0f32; (h + 2) * ww * c];
    // the known texels next to an unknown one: the only known texels a ring reads
    let unknown = known.not();
    let edge = {
        let reach = unknown.dilate();
        let mut e = Bits::empty(h, w);
        for ((o, &a), &b) in e.b.iter_mut().zip(&known.b).zip(&reach.b) {
            *o = a & b;
        }
        e
    };
    edge.each(|y, x| {
        let i = at(y, x);
        for ch in 0..c {
            work[i * c + ch] = img[y * stride + x * px + ch] as f32;
        }
    });
    let mut reached = Bits {
        h,
        w,
        words: known.words,
        b: known.b.clone(),
    };
    let mut rings: Vec<Vec<usize>> = Vec::new();
    for step in 1..=steps {
        let new = reached.dilate().and_not(&reached);
        if !new.any() {
            break;
        }
        let mut list = Vec::with_capacity(new.count());
        new.each(|y, x| {
            let i = at(y, x);
            ring[i] = step as u8;
            list.push(i);
        });
        for (r, &n) in reached.b.iter_mut().zip(&new.b) {
            *r |= n;
        }
        rings.push(list);
    }
    match c {
        3 => ring_means::<3>(&rings, &ring, &mut work, &offsets),
        4 => ring_means::<4>(&rings, &ring, &mut work, &offsets),
        1 => ring_means::<1>(&rings, &ring, &mut work, &offsets),
        _ => ring_means_any(c, &rings, &ring, &mut work, &offsets),
    }
    let filled: usize = count + rings.iter().map(|r| r.len()).sum::<usize>();
    let mean: Option<Vec<u8>> = if filled < h * w {
        // read before anything is written (only unknown texels are written)
        let mut sum = vec![0f32; c];
        known.each(|y, x| {
            for ch in 0..c {
                sum[ch] += img[y * stride + x * px + ch] as f32;
            }
        });
        Some(sum.iter().map(|&s| round_u8(s / count as f32)).collect())
    } else {
        None
    };
    for texels in &rings {
        for &i in texels {
            let (y, x) = (i / ww - 1, i % ww - 1);
            for ch in 0..c {
                img[y * stride + x * px + ch] = round_u8(work[i * c + ch]);
            }
        }
    }
    if let Some(mean) = mean {
        reached.not().each(|y, x| {
            img[y * stride + x * px..y * stride + x * px + c].copy_from_slice(&mean);
        });
    }
}

/// The breadth-first bleed `bleed` replaced, kept to test it against.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn bleed_reference(
    rgb: &[u8],
    stride: usize,
    px: usize,
    h: usize,
    w: usize,
    c: usize,
    known: &[u8],
    steps: usize,
    out: &mut [u8],
) {
    if px == c && stride == w * c {
        out.copy_from_slice(&rgb[..h * w * c]);
    } else {
        for y in 0..h {
            let row = &rgb[y * stride..y * stride + px * (w - 1) + c];
            let o = &mut out[y * w * c..(y + 1) * w * c];
            for (x, t) in o.chunks_exact_mut(c).enumerate() {
                for ch in 0..c {
                    t[ch] = row[x * px + ch];
                }
            }
        }
    }
    let count = known.iter().filter(|&&k| k != 0).count();
    if count == 0 || count == h * w {
        return;
    }
    let ww = w + 2;
    let at = |y: usize, x: usize| (y + 1) * ww + x + 1;
    let offsets: [isize; 8] = [
        -(ww as isize) - 1,
        -(ww as isize),
        -(ww as isize) + 1,
        -1,
        1,
        ww as isize - 1,
        ww as isize,
        ww as isize + 1,
    ];
    // ring of every texel: 0 known, 1.. the step that fills it, NONE none
    let mut ring = vec![NONE; (h + 2) * ww];
    let mut work = vec![0f32; (h + 2) * ww * c];
    let mut frontier: Vec<usize> = Vec::with_capacity(count);
    for y in 0..h {
        for x in 0..w {
            if known[y * w + x] != 0 {
                let i = at(y, x);
                ring[i] = 0;
                frontier.push(i);
            }
        }
    }
    // the frame is never filled: mark it so the search does not step onto it
    let frame = NONE - 1;
    for x in 0..ww {
        ring[x] = frame;
        ring[(h + 1) * ww + x] = frame;
    }
    for y in 0..h + 2 {
        ring[y * ww] = frame;
        ring[y * ww + ww - 1] = frame;
    }
    let mut rings: Vec<Vec<usize>> = Vec::new();
    for step in 1..=steps {
        let mut next = Vec::new();
        for &i in &frontier {
            let mut edge = false;
            for off in offsets {
                let j = (i as isize + off) as usize;
                if ring[j] == NONE {
                    ring[j] = step as u8;
                    next.push(j);
                }
                edge |= ring[j] == step as u8;
            }
            if step == 1 && edge {
                // a known texel next to an unknown one: the only known texels a ring reads
                let (y, x) = (i / ww - 1, i % ww - 1);
                for ch in 0..c {
                    work[i * c + ch] = out[(y * w + x) * c + ch] as f32;
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next.clone();
        rings.push(next);
    }
    match c {
        3 => ring_means::<3>(&rings, &ring, &mut work, &offsets),
        4 => ring_means::<4>(&rings, &ring, &mut work, &offsets),
        1 => ring_means::<1>(&rings, &ring, &mut work, &offsets),
        _ => {
            let mut acc = vec![0f32; c];
            for (r, texels) in rings.iter().enumerate() {
                let before = r as u8; // filled before this step: ring <= before
                for &i in texels {
                    acc.iter_mut().for_each(|v| *v = 0.0);
                    let mut cnt = 0f32;
                    for off in offsets {
                        let j = (i as isize + off) as usize;
                        let k = if ring[j] <= before { 1.0f32 } else { 0.0f32 };
                        for ch in 0..c {
                            acc[ch] += work[j * c + ch] * k;
                        }
                        cnt += k;
                    }
                    for ch in 0..c {
                        work[i * c + ch] = acc[ch] / cnt;
                    }
                }
            }
        }
    }
    for texels in &rings {
        for &i in texels {
            let (y, x) = (i / ww - 1, i % ww - 1);
            for ch in 0..c {
                out[(y * w + x) * c + ch] = round_u8(work[i * c + ch]);
            }
        }
    }
    let filled: usize = count + rings.iter().map(|r| r.len()).sum::<usize>();
    if filled < h * w {
        let mut sum = vec![0f32; c];
        for y in 0..h {
            for x in 0..w {
                if known[y * w + x] != 0 {
                    for ch in 0..c {
                        sum[ch] += rgb[y * stride + x * px + ch] as f32;
                    }
                }
            }
        }
        let mean: Vec<u8> = sum.iter().map(|&s| round_u8(s / count as f32)).collect();
        for y in 0..h {
            for x in 0..w {
                if ring[at(y, x)] == NONE {
                    out[(y * w + x) * c..(y * w + x + 1) * c].copy_from_slice(&mean);
                }
            }
        }
    }
}

/// ``ring_means`` of any number of channels.
fn ring_means_any(
    c: usize,
    rings: &[Vec<usize>],
    ring: &[u8],
    work: &mut [f32],
    offsets: &[isize; 8],
) {
    let mut acc = vec![0f32; c];
    for (r, texels) in rings.iter().enumerate() {
        let before = r as u8;
        for &i in texels {
            acc.iter_mut().for_each(|v| *v = 0.0);
            let mut cnt = 0f32;
            for &off in offsets {
                let j = (i as isize + off) as usize;
                if ring[j] <= before {
                    for ch in 0..c {
                        acc[ch] += work[j * c + ch];
                    }
                    cnt += 1.0;
                }
            }
            for ch in 0..c {
                work[i * c + ch] = acc[ch] / cnt;
            }
        }
    }
}

/// The means of the rings (``bleed``), ``C`` channels. A neighbour not yet filled is
/// skipped where it was added times 0: the values are never negative, so adding +0.0 left the sum
/// as it was, and the sums are the same, in the same order.
fn ring_means<const C: usize>(
    rings: &[Vec<usize>],
    ring: &[u8],
    work: &mut [f32],
    offsets: &[isize; 8],
) {
    for (r, texels) in rings.iter().enumerate() {
        let before = r as u8; // filled before this step: ring <= before
        for &i in texels {
            let mut acc = [0f32; C];
            let mut cnt = 0f32;
            for &off in offsets {
                let j = (i as isize + off) as usize;
                if ring[j] <= before {
                    let v = &work[j * C..j * C + C];
                    for ch in 0..C {
                        acc[ch] += v[ch];
                    }
                    cnt += 1.0;
                }
            }
            let o = &mut work[i * C..i * C + C];
            for ch in 0..C {
                o[ch] = acc[ch] / cnt;
            }
        }
    }
}

// ------------------------------------------------------------------------------ mip chains
/// The level sizes of a chain: Direct3D's max(1, side >> 1) down to 1 x 1.
pub fn chain_sizes(h: usize, w: usize) -> Vec<(usize, usize)> {
    let mut out = vec![(h, w)];
    let (mut h, mut w) = (h, w);
    while h > 1 || w > 1 {
        h = (h / 2).max(1);
        w = (w / 2).max(1);
        out.push((h, w));
    }
    out
}

/// `dds._coverage` of an alpha plane.
fn coverage(alpha: impl Iterator<Item = u8>, n: usize, threshold: u8) -> f64 {
    if n == 0 {
        return 0.0;
    }
    alpha.filter(|&a| a >= threshold).count() as f64 / n as f64
}

/// `dds._preserve_coverage` of 8-bit alpha (``_preserve_coverage_u8``): the table every value of
/// ``hist`` maps to.
fn coverage_table(hist: &[usize; 256], size: usize, target: f64, threshold: u8) -> [u8; 256] {
    let mut t = [0u8; 256];
    if size == 0 || target <= 0.0 {
        return t;
    }
    if target >= 1.0 {
        for (v, o) in t.iter_mut().enumerate() {
            *o = (v as u8).max(threshold);
        }
        return t;
    }
    let thr = threshold as f32;
    let count = |hit: &dyn Fn(usize) -> bool| -> usize {
        (0..256).filter(|&v| hit(v)).map(|v| hist[v]).sum()
    };
    let (mut lo, mut hi) = (0.0f64, 8.0f64);
    for _ in 0..18 {
        let mid = (lo + hi) * 0.5;
        let m = mid as f32;
        let cov = count(&|v| clip255(v as f32 * m) >= thr) as f64 / size as f64;
        if cov < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lut = |f: f64| -> [u8; 256] {
        let m = f as f32;
        let mut l = [0u8; 256];
        for (v, o) in l.iter_mut().enumerate() {
            *o = clip255((v as f32 * m + 0.5f32).floor()) as u8;
        }
        l
    };
    let (a, b) = (lut(lo), lut(hi));
    let da = (count(&|v| a[v] >= threshold) as f64 / size as f64 - target).abs();
    let db = (count(&|v| b[v] >= threshold) as f64 / size as f64 - target).abs();
    if db < da {
        b
    } else {
        a
    }
}

#[inline]
fn clip255(x: f32) -> f32 {
    let m = if x.is_nan() || x > 0.0 { x } else { 0.0 };
    if m.is_nan() || m < 255.0 {
        m
    } else {
        255.0
    }
}

fn histogram(alpha: impl Iterator<Item = u8>) -> [usize; 256] {
    let mut h = [0usize; 256];
    for a in alpha {
        h[a as usize] += 1;
    }
    h
}

/// The quads of `dds._quads`: for a level h x w, the (dy, dx) of every texel the next level averages.
fn quads(h: usize, w: usize) -> Vec<(usize, usize)> {
    let (kh, kw) = (if h == 1 { 1 } else { 2 }, if w == 1 { 1 } else { 2 });
    let mut q = Vec::new();
    for dy in 0..kh {
        for dx in 0..kw {
            q.push((dy, dx));
        }
    }
    q
}

/// `dds._down2_rgba(img, preserve=True)` of an h x w RGBA level.
fn down2_rgba(img: &[u8], h: usize, w: usize, threshold: u8) -> (Vec<u8>, usize, usize) {
    let (nh, nw) = ((h / 2).max(1), (w / 2).max(1));
    let (kh, kw) = (if h == 1 { 1 } else { 2 }, if w == 1 { 1 } else { 2 });
    let q = quads(h, w);
    let nq = q.len() as f32;
    let has_min = 1e-6f64 as f32;
    let mut out = vec![0u8; nh * nw * 4];
    for y in 0..nh {
        for x in 0..nw {
            let px = |(dy, dx): (usize, usize)| &img[((y * kh + dy) * w + x * kw + dx) * 4..][..4];
            if q.iter().all(|&d| px(d)[3] == 0) {
                // nothing shows: the sums are 0, so the texel stays 0 (most of a
                // billboard texture is empty)
                continue;
            }
            let p0 = px(q[0]);
            let mut asum = p0[3] as f32;
            let mut rgb = [
                p0[0] as f32 * p0[3] as f32,
                p0[1] as f32 * p0[3] as f32,
                p0[2] as f32 * p0[3] as f32,
            ];
            for &d in &q[1..] {
                let p = px(d);
                let a = p[3] as f32;
                asum += a;
                for c in 0..3 {
                    rgb[c] += p[c] as f32 * a;
                }
            }
            let o = &mut out[(y * nw + x) * 4..][..4];
            for c in 0..3 {
                let v = if asum > has_min { rgb[c] / asum } else { 0.0 };
                o[c] = round_u8(v);
            }
            o[3] = round_u8(asum / nq);
        }
    }
    // the coverage of the level it came from, kept
    let target = coverage(img.chunks_exact(4).map(|p| p[3]), h * w, threshold);
    let hist = histogram(out.chunks_exact(4).map(|p| p[3]));
    let t = coverage_table(&hist, nh * nw, target, threshold);
    for p in out.chunks_exact_mut(4) {
        p[3] = t[p[3] as usize];
    }
    (out, nh, nw)
}

/// `dds.bleed_transparent_rgba` in place: the RGB of the texels with alpha 0 from the others.
fn bleed_rgba(img: &mut [u8], h: usize, w: usize, steps: usize) {
    // in place: the known texels' colour is only read, the others' only written
    let known = Bits::from_mask(h, w, |y, x| img[(y * w + x) * 4 + 3] > 0);
    bleed_in_place(img, w * 4, 4, h, w, 3, &known, steps);
}

/// `dds.mip_chain` of an h x w RGBA image. `erase`: per level after the first, its mask (h x w, 1
/// erased) or nothing (`transparent_border` instead when `border`). Returns every level.
#[allow(clippy::too_many_arguments)]
pub fn mip_chain(
    base: &[u8],
    h: usize,
    w: usize,
    threshold: u8,
    border: bool,
    erase: Option<&[Vec<u8>]>,
    do_bleed: bool,
    steps: usize,
) -> Vec<Vec<u8>> {
    let mut first = base.to_vec();
    if do_bleed {
        bleed_rgba(&mut first, h, w, steps);
    }
    let mut out = vec![first];
    let (mut ch, mut cw) = (h, w);
    let mut level = 0usize;
    while ch > 1 || cw > 1 {
        let prev = out.last().unwrap();
        let target = coverage(prev.chunks_exact(4).map(|p| p[3]), ch * cw, threshold);
        let (mut nxt, nh, nw) = down2_rgba(prev, ch, cw, threshold);
        if border {
            if nh < 3 || nw < 3 {
                nxt.iter_mut().for_each(|v| *v = 0);
            } else {
                for y in 0..nh {
                    for x in 0..nw {
                        if y == 0 || x == 0 || y == nh - 1 || x == nw - 1 {
                            nxt[(y * nw + x) * 4..][..4].copy_from_slice(&[0; 4]);
                        }
                    }
                }
                let inner = (nh - 2) * (nw - 2);
                let desired = (target * (nh * nw) as f64 / inner as f64).min(1.0);
                let interior = |y: usize, x: usize| y > 0 && x > 0 && y < nh - 1 && x < nw - 1;
                let mut hist = [0usize; 256];
                for y in 1..nh - 1 {
                    for x in 1..nw - 1 {
                        hist[nxt[(y * nw + x) * 4 + 3] as usize] += 1;
                    }
                }
                let t = coverage_table(&hist, inner, desired, threshold);
                for y in 0..nh {
                    for x in 0..nw {
                        if interior(y, x) {
                            let a = &mut nxt[(y * nw + x) * 4 + 3];
                            *a = t[*a as usize];
                        }
                    }
                }
            }
        } else if let Some(masks) = erase {
            let mask = &masks[level];
            if mask.iter().any(|&m| m != 0) {
                let lost = nxt
                    .chunks_exact(4)
                    .zip(mask)
                    .any(|(p, &m)| m != 0 && p[3] >= threshold);
                for (p, &m) in nxt.chunks_exact_mut(4).zip(mask) {
                    if m != 0 {
                        p.copy_from_slice(&[0; 4]);
                    }
                }
                let rest = mask.iter().filter(|&&m| m == 0).count();
                if lost && rest > 0 {
                    let desired = (target * mask.len() as f64 / rest as f64).min(1.0);
                    let hist = histogram(
                        nxt.chunks_exact(4)
                            .zip(mask)
                            .filter(|(_, &m)| m == 0)
                            .map(|(p, _)| p[3]),
                    );
                    let t = coverage_table(&hist, rest, desired, threshold);
                    for (p, &m) in nxt.chunks_exact_mut(4).zip(mask) {
                        if m == 0 {
                            p[3] = t[p[3] as usize];
                        }
                    }
                }
            }
        }
        if do_bleed {
            bleed_rgba(&mut nxt, nh, nw, steps);
        }
        out.push(nxt);
        ch = nh;
        cw = nw;
        level += 1;
    }
    out
}

/// `dds.bc5_mip_chain` of an h x w x c image (c >= 2; two channels get a third of 255).
pub fn bc5_chain(base: &[u8], h: usize, w: usize, c: usize) -> Vec<Vec<u8>> {
    let mut first = vec![0u8; h * w * 3];
    for (o, p) in first.chunks_exact_mut(3).zip(base.chunks_exact(c)) {
        o[0] = p[0];
        o[1] = p[1];
        o[2] = if c == 2 { 255 } else { p[2] };
    }
    let mut out = vec![first];
    let (mut ch, mut cw) = (h, w);
    while ch > 1 || cw > 1 {
        let prev = out.last().unwrap();
        let (nh, nw) = ((ch / 2).max(1), (cw / 2).max(1));
        let (kh, kw) = (if ch == 1 { 1 } else { 2 }, if cw == 1 { 1 } else { 2 });
        let q = quads(ch, cw);
        let nq = q.len() as f32;
        let mut nxt = vec![0u8; nh * nw * 3];
        for y in 0..nh {
            for x in 0..nw {
                for k in 0..3 {
                    let at = |(dy, dx): (usize, usize)| {
                        prev[((y * kh + dy) * cw + x * kw + dx) * 3 + k] as f32
                    };
                    let mut total = at(q[0]);
                    for &d in &q[1..] {
                        total += at(d);
                    }
                    nxt[(y * nw + x) * 3 + k] = round_u8(total / nq);
                }
            }
        }
        out.push(nxt);
        ch = nh;
        cw = nw;
    }
    out
}

/// `normalmap.mip_chain` of an h x w x c image (c >= 2): every level (h x w x 3).
pub fn normal_chain(base: &[u8], h: usize, w: usize, c: usize) -> Vec<Vec<u8>> {
    let mut first = vec![0u8; h * w * 3];
    let mut a = vec![0f64; h * w];
    let mut b = vec![0f64; h * w];
    for (i, p) in base.chunks_exact(c).enumerate() {
        first[3 * i] = p[0];
        first[3 * i + 1] = p[1];
        first[3 * i + 2] = 128;
        a[i] = p[0] as f64 / 127.5 - 1.0;
        b[i] = 1.0 - p[1] as f64 / 127.5;
    }
    let mut out = vec![first];
    let (mut ch, mut cw) = (h, w);
    while ch > 1 || cw > 1 {
        let (nh, nw) = ((ch / 2).max(1), (cw / 2).max(1));
        let (kh, kw) = (if ch == 1 { 1 } else { 2 }, if cw == 1 { 1 } else { 2 });
        let q = quads(ch, cw);
        let n = q.len() as f64;
        let mut na = vec![0f64; nh * nw];
        let mut nb = vec![0f64; nh * nw];
        let mut level = vec![0u8; nh * nw * 3];
        for y in 0..nh {
            for x in 0..nw {
                let at = |(dy, dx): (usize, usize)| (y * kh + dy) * cw + x * kw + dx;
                // Python's sum(): from the integer 0
                let (mut sa, mut sb, mut sl) = (0.0f64, 0.0f64, 0.0f64);
                for &d in &q {
                    sa += a[at(d)];
                }
                for &d in &q {
                    sb += b[at(d)];
                }
                for &d in &q {
                    let (pa, pb) = (a[at(d)], b[at(d)]);
                    sl += (pa * pa + pb * pb).sqrt();
                }
                let (ma, mb, ml) = (sa / n, sb / n, sl / n);
                let got = (ma * ma + mb * mb).sqrt();
                let scale = if got > 1e-6 { ml / got } else { 1.0 };
                // _limit
                let (xa, xb) = (ma * scale, mb * scale);
                let length = (xa * xa + xb * xb).sqrt();
                let s2 = if length > 1.0 {
                    1.0 / length.max(1e-12)
                } else {
                    1.0
                };
                let (fa, fb) = (xa * s2, xb * s2);
                let i = y * nw + x;
                na[i] = fa;
                nb[i] = fb;
                level[3 * i] = round_u8_64((fa + 1.0) * 127.5);
                level[3 * i + 1] = round_u8_64((1.0 - fb) * 127.5);
                level[3 * i + 2] = 128;
            }
        }
        out.push(level);
        a = na;
        b = nb;
        ch = nh;
        cw = nw;
    }
    out
}

/// `normalmap.mip_chain(..., smooth=True)` (`normalmap._smooth_chain`) of an h x w x c image
/// (c >= 2): every level (h x w x 3). Per 2 x 2: the sideways part the mean of its size with the
/// sign of its mean, the other two their means, made unit length (numpy's order throughout).
pub fn normal_chain_smooth(base: &[u8], h: usize, w: usize, c: usize) -> Vec<Vec<u8>> {
    let mut first = vec![0u8; h * w * 3];
    let mut a = vec![0f64; h * w];
    let mut b = vec![0f64; h * w];
    let mut z = vec![0f64; h * w];
    for (i, p) in base.chunks_exact(c).enumerate() {
        first[3 * i] = p[0];
        first[3 * i + 1] = p[1];
        first[3 * i + 2] = 128;
        let (pa, pb) = (p[0] as f64 / 127.5 - 1.0, 1.0 - p[1] as f64 / 127.5);
        a[i] = pa;
        b[i] = pb;
        // np.sqrt(np.maximum(1.0 - a * a - b * b, 0.0))
        let t = 1.0 - pa * pa - pb * pb;
        z[i] = (if t > 0.0 || t.is_nan() { t } else { 0.0 }).sqrt();
    }
    let mut out = vec![first];
    let (mut ch, mut cw) = (h, w);
    while ch > 1 || cw > 1 {
        let (nh, nw) = ((ch / 2).max(1), (cw / 2).max(1));
        let (kh, kw) = (if ch == 1 { 1 } else { 2 }, if cw == 1 { 1 } else { 2 });
        let q = quads(ch, cw);
        let n = q.len() as f64;
        let mut na = vec![0f64; nh * nw];
        let mut nb = vec![0f64; nh * nw];
        let mut nz = vec![0f64; nh * nw];
        let mut level = vec![0u8; nh * nw * 3];
        for y in 0..nh {
            for x in 0..nw {
                let at = |(dy, dx): (usize, usize)| (y * kh + dy) * cw + x * kw + dx;
                // Python's sum(): from the integer 0
                let (mut sa, mut sb, mut sz, mut ss) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for &d in &q {
                    sa += a[at(d)];
                }
                for &d in &q {
                    sb += b[at(d)];
                }
                for &d in &q {
                    sz += z[at(d)];
                }
                for &d in &q {
                    ss += a[at(d)].abs();
                }
                let (ma, mb, mz, size) = (sa / n, sb / n, sz / n, ss / n);
                let side = if ma < 0.0 { -size } else { size };
                let l = (side * side + mb * mb + mz * mz).sqrt();
                let l = if l > 1e-12 || l.is_nan() { l } else { 1e-12 };
                let (fa, fb, fz) = (side / l, mb / l, mz / l);
                let i = y * nw + x;
                na[i] = fa;
                nb[i] = fb;
                nz[i] = fz;
                level[3 * i] = round_u8_64((fa + 1.0) * 127.5);
                level[3 * i + 1] = round_u8_64((1.0 - fb) * 127.5);
                level[3 * i + 2] = 128;
            }
        }
        out.push(level);
        a = na;
        b = nb;
        z = nz;
        ch = nh;
        cw = nw;
    }
    out
}

#[inline]
fn round_u8_64(v: f64) -> u8 {
    // np.clip(np.floor(v + 0.5), 0, 255) of a float64, stored in a uint8 array
    let f = (v + 0.5).floor();
    let c = if f.is_nan() || f > 0.0 { f } else { 0.0 };
    let c = if c.is_nan() || c < 255.0 { c } else { 255.0 };
    c as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn bleed_is_the_breadth_first_bleed() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for case in 0..400 {
            let h = 1 + (rng(&mut s) % 70) as usize;
            let w = 1 + (rng(&mut s) % 150) as usize;
            let c = [1usize, 2, 3, 4, 5][case % 5];
            let px = c + (case % 3);
            let stride = px * w + (case % 2) * 7;
            let steps = [0usize, 1, 2, 8, 30][(case / 5) % 5];
            let dense = 1 + rng(&mut s) % 40; // in 64: how many texels are known
            let rgb: Vec<u8> = (0..stride * h).map(|_| rng(&mut s) as u8).collect();
            let known: Vec<u8> = (0..h * w)
                .map(|_| (rng(&mut s) % 64 < dense) as u8)
                .collect();
            let (mut a, mut b) = (vec![0u8; h * w * c], vec![0u8; h * w * c]);
            bleed(&rgb, stride, px, h, w, c, &known, steps, &mut a);
            bleed_reference(&rgb, stride, px, h, w, c, &known, steps, &mut b);
            assert_eq!(a, b, "case {case}: {h} x {w} x {c}, steps {steps}");
        }
    }

    #[test]
    fn rgba_bleed_in_place_is_the_copied_one() {
        let mut s = 0x1234_5678_9abc_def1u64;
        for case in 0..100 {
            let h = 1 + (rng(&mut s) % 60) as usize;
            let w = 1 + (rng(&mut s) % 130) as usize;
            let mut img: Vec<u8> = (0..h * w * 4).map(|_| rng(&mut s) as u8).collect();
            for p in img.chunks_exact_mut(4) {
                if !rng(&mut s).is_multiple_of(3) {
                    p[3] = 0;
                }
            }
            let known: Vec<u8> = img.chunks_exact(4).map(|p| (p[3] > 0) as u8).collect();
            let mut want = vec![0u8; h * w * 3];
            bleed_reference(&img, w * 4, 4, h, w, 3, &known, 8, &mut want);
            bleed_rgba(&mut img, h, w, 8);
            let got: Vec<u8> = img.chunks_exact(4).flat_map(|p| p[..3].to_vec()).collect();
            assert_eq!(got, want, "case {case}: {h} x {w}");
        }
    }
}
