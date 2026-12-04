//! The proxies: the grass cache read, `geometry.build_proxy`, `nif_proxy.build_proxy_nif`
//! and the build BA2 (`pipeline._write_proxy_ba2`, `ba2.Ba2Writer`), on threads of this process.
//!
//! The Python twins stay the reference. What a card needs that does not depend on the placements
//! (each plane's local vertices before scaling, its UVs in the atlas, its frame, every texture
//! path) is worked out by numpy and handed over (`rust.proxy_request`), so this side does only
//! what every placement repeats, with numpy's float32 arithmetic in numpy's order:
//!
//! - `read_gid`: half floats to float32, x and y moved from the cache block to the cell in float32
//!   (`block_x + x - cell_x`, the Python floats made float32 first, NEP 50), and `validate_cell`;
//! - `variants.variant_indices` (float64 and the uint64 hash), the variants of a model taken in
//!   the order of their picks (`np.argsort(kind='stable')`), chunks of at most 65535 vertices;
//! - `_plane_vertices` for the plain frame (Normal bake off, or no normal field): local
//!   coordinates times the placement's scale, `np.einsum('nij,nkj->nki')` (numpy's kernel adds the
//!   three products in order and its result starts at +0.0, so a -0.0 sum is +0.0), the anchor,
//!   and the frame vectors through the same product, each divided by `np.linalg.norm`;
//! - the triangles wound by the first placement of every variation (`_oriented_triangles`);
//! - terrain vertex colours (`terrain.vertex_factor`);
//! - the NIF byte for byte: half floats rounded as numpy rounds them (`f32_to_f16`), the bytes of
//!   `_float_to_byte`, each shape's bound sphere in float64, the blocks and strings;
//! - the BA2: payloads in job order, the name table, then the header and the records (CRC-32 name
//!   hashes), written to `<output>.tmp` and moved into place when complete.
//!
//! The Contour and Lean bakes stay in Python (`rust.proxy_request` says so).

#![allow(clippy::needless_range_loop)]

use std::collections::{HashMap, HashSet};
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

pub type Res<T> = Result<T, String>;

const CELL_SIZE: f64 = 4096.0;
const BLOCK_CELLS: i64 = 12;
const ANCHOR: f32 = 2048.0; // REFERENCE_ANCHOR_OFFSET, as numpy makes it float32
const MAX_INDEX: usize = 65535;

// ----------------------------------------------------------------------------- half floats
/// numpy's float32 -> float16 (`npy_floatbits_to_halfbits`, round half to even).
pub fn f32_to_f16(v: f32) -> u16 {
    let f = v.to_bits();
    let h_sgn = ((f & 0x8000_0000) >> 16) as u16;
    let f_exp = f & 0x7f80_0000;
    if f_exp >= 0x4780_0000 {
        if f_exp == 0x7f80_0000 {
            let f_sig = f & 0x007f_ffff;
            if f_sig != 0 {
                let mut ret = (0x7c00u32 + (f_sig >> 13)) as u16;
                if ret == 0x7c00 {
                    ret += 1;
                }
                return h_sgn + ret;
            }
            return h_sgn + 0x7c00;
        }
        return h_sgn + 0x7c00;
    }
    if f_exp <= 0x3800_0000 {
        if f_exp < 0x3300_0000 {
            return h_sgn;
        }
        let e = f_exp >> 23;
        let mut f_sig = 0x0080_0000 + (f & 0x007f_ffff);
        f_sig >>= 113 - e;
        if (f_sig & 0x3fff) != 0x1000 || (f & 0x7ff) != 0 {
            f_sig += 0x1000;
        }
        return h_sgn + (f_sig >> 13) as u16;
    }
    let h_exp = ((f_exp - 0x3800_0000) >> 13) as u16;
    let mut f_sig = f & 0x007f_ffff;
    if (f_sig & 0x3fff) != 0x1000 {
        f_sig += 0x1000;
    }
    h_sgn + h_exp + (f_sig >> 13) as u16
}

/// float16 -> float32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let v = man as f32 * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

// ------------------------------------------------------------------------------- CRC-32
fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *v = c;
    }
    t
}

/// `ba2.ba2_hash`: CRC-32 started at 0, no final XOR.
fn ba2_hash(text: &[u8], table: &[u32; 256]) -> u32 {
    let mut c = 0u32;
    for &b in text {
        c = table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

// ------------------------------------------------------------------------------ requests
struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let s = self
            .b
            .get(self.at..self.at + n)
            .ok_or("request cut short")?;
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Res<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Res<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Res<String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| e.to_string())
    }
    fn f32s(&mut self, n: usize) -> Res<Vec<f32>> {
        (0..n).map(|_| self.f32()).collect()
    }
}

/// One card plane of one variant, as numpy worked it out (`_plane_vertices` before the
/// placements): local x, y, z before the scale, UVs in the texture, the frame, the root shift.
pub struct Plane {
    key: u8, // 0 y, 1 x, 2 d1, 3 d2
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    uv: Vec<[f32; 2]>,
    frame: [[f32; 3]; 3], // normal, tangent, bitangent
    sep: f32,
}

pub struct Variant {
    planes: Vec<Plane>,
    terrain: Option<(f32, f32)>, // np.float32 of the reference and the strength
}

pub struct Arm {
    key: u8, // as Plane.key, 4 = every plane ('both')
    vertices: usize,
    texture: String, // lower case, as the NIF stores it
}

pub struct Layout {
    topology: u8, // 0 triangle, 1 mixed, 2 quad
    ks: Vec<usize>,
    arms: Vec<Arm>,
}

pub struct Model {
    arm_count: usize,
    variants: Vec<Variant>,
    layouts: Vec<Layout>,
}

pub struct Job {
    path: String,
    name: String,
    light: (f64, f64),
}

pub struct Request {
    threads: usize,
    normal_maps: bool,
    passthru: bool,
    shared_specular: bool,
    threshold: u8,
    tokens: Vec<String>,
    excluded: HashSet<String>,
    keys: HashMap<String, usize>,
    models: Vec<Model>,
    jobs: Vec<Job>,
    shared_normal: String,
    shared_spec: String,
    output: String,
}

fn parse_plane(c: &mut Cursor) -> Res<Plane> {
    let key = c.u8()?;
    let n = c.u32()? as usize;
    if !(3..=4).contains(&n) || key > 3 {
        return Err(format!("plane {key} with {n} vertices"));
    }
    let x = c.f32s(n)?;
    let y = c.f32s(n)?;
    let z = c.f32s(n)?;
    let flat = c.f32s(2 * n)?;
    let uv = flat.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
    let mut frame = [[0f32; 3]; 3];
    for f in frame.iter_mut() {
        for v in f.iter_mut() {
            *v = c.f32()?;
        }
    }
    let sep = c.f32()?;
    Ok(Plane {
        key,
        x,
        y,
        z,
        uv,
        frame,
        sep,
    })
}

pub fn parse_request(b: &[u8]) -> Res<Request> {
    let mut c = Cursor { b, at: 0 };
    let threads = (c.u32()? as usize).max(1);
    let flags = c.u32()?;
    let threshold = c.u32()?;
    if threshold > 255 {
        return Err(format!("alpha threshold {threshold}"));
    }
    let tokens = (0..c.u32()?).map(|_| c.string()).collect::<Res<Vec<_>>>()?;
    let excluded = (0..c.u32()?)
        .map(|_| c.string())
        .collect::<Res<HashSet<_>>>()?;
    let mut keys = HashMap::new();
    for _ in 0..c.u32()? {
        let k = c.string()?;
        let m = c.u32()? as usize;
        keys.insert(k, m);
    }
    let mut models = Vec::new();
    for _ in 0..c.u32()? {
        let arm_count = c.u32()? as usize;
        let mut variants = Vec::new();
        for _ in 0..c.u32()? {
            let terrain = if c.u8()? != 0 {
                Some((c.f64()? as f32, c.f64()? as f32))
            } else {
                None
            };
            let planes = (0..c.u32()?)
                .map(|_| parse_plane(&mut c))
                .collect::<Res<Vec<_>>>()?;
            variants.push(Variant { planes, terrain });
        }
        let mut layouts = Vec::new();
        for _ in 0..c.u32()? {
            let topology = c.u8()?;
            let ks = (0..c.u32()?)
                .map(|_| c.u32().map(|v| v as usize))
                .collect::<Res<Vec<_>>>()?;
            let mut arms = Vec::new();
            for _ in 0..c.u32()? {
                let key = c.u8()?;
                let vertices = c.u32()? as usize;
                let texture = c.string()?;
                if key > 4 || vertices == 0 {
                    return Err(format!("arm {key} with {vertices} vertices"));
                }
                arms.push(Arm {
                    key,
                    vertices,
                    texture,
                });
            }
            if ks.iter().any(|&k| k >= variants.len()) {
                return Err("layout of a variant the model does not have".into());
            }
            layouts.push(Layout { topology, ks, arms });
        }
        models.push(Model {
            arm_count,
            variants,
            layouts,
        });
    }
    if keys.values().any(|&m| m >= models.len()) {
        return Err("card key of a model the request does not have".into());
    }
    let mut jobs = Vec::new();
    for _ in 0..c.u32()? {
        let path = c.string()?;
        let name = c.string()?;
        let light = (c.f64()?, c.f64()?);
        jobs.push(Job { path, name, light });
    }
    let shared_normal = c.string()?;
    let shared_spec = c.string()?;
    let output = c.string()?;
    if c.at != b.len() {
        return Err("request too long".into());
    }
    Ok(Request {
        threads,
        normal_maps: flags & 1 != 0,
        passthru: flags & 2 != 0,
        shared_specular: flags & 4 != 0,
        threshold: threshold as u8,
        tokens,
        excluded,
        keys,
        models,
        jobs,
        shared_normal,
        shared_spec,
        output,
    })
}

// -------------------------------------------------------------------------------- the cache
pub struct Group {
    model_path: String,
    uniform: bool,
    fit: bool,
    lighting: bool,
    inst: Vec<[f32; 14]>,
}

pub struct Cell {
    cell_x: i64,
    cell_y: i64,
    groups: Vec<Group>,
}

/// `gid.CELL_RE` (`x(-?\d+)y(-?\d+)\.gid$`, any case) searched in a file name.
pub(crate) fn cell_coordinates(name: &str) -> Res<(i64, i64)> {
    if !name.is_ascii() {
        return Err(format!("not an ASCII name: {name}"));
    }
    let b = name.as_bytes();
    let number = |at: usize| -> Option<(i64, usize)> {
        let mut i = at;
        let neg = b.get(i) == Some(&b'-');
        if neg {
            i += 1;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start || i - start > 18 {
            return None;
        }
        let v: i64 = name[start..i].parse().ok()?;
        Some((if neg { -v } else { v }, i))
    };
    for at in 0..b.len() {
        if b[at] | 0x20 != b'x' {
            continue;
        }
        let Some((x, i)) = number(at + 1) else {
            continue;
        };
        if b.get(i).map(|c| c | 0x20) != Some(b'y') {
            continue;
        }
        let Some((y, j)) = number(i + 1) else {
            continue;
        };
        if b.len() - j == 4 && b[j..].eq_ignore_ascii_case(b".gid") {
            return Ok((x, y));
        }
    }
    Err(format!(
        "GID filename does not contain cell coordinates: {name}"
    ))
}

/// `gid.normalize_model_path`.
pub(crate) fn normalize_model_path(p: &str) -> String {
    let s = p.replace('/', "\\");
    let s = s.trim_start_matches('\\');
    if s.len() >= 7 && s.as_bytes()[..7].eq_ignore_ascii_case(b"meshes\\") {
        s[7..].to_string()
    } else {
        s.to_string()
    }
}

pub(crate) fn trunc_div(v: i64, d: i64) -> i64 {
    // math.trunc(value / divisor) for the cell coordinates there are
    v / d
}

/// `gid.read_gid` then `gid.validate_cell`.
pub fn parse_cell(name: &str, data: &[u8]) -> Res<Cell> {
    let (cell_x, cell_y) = cell_coordinates(name)?;
    let mut c = Cursor { b: data, at: 0 };
    let short = |e: String| format!("{e} in {name}");
    let block_x = (trunc_div(cell_x, BLOCK_CELLS) * BLOCK_CELLS) as f64 * CELL_SIZE;
    let block_y = (trunc_div(cell_y, BLOCK_CELLS) * BLOCK_CELLS) as f64 * CELL_SIZE;
    let (bx, by) = (block_x as f32, block_y as f32);
    let (ox, oy) = (
        (cell_x as f64 * CELL_SIZE) as f32,
        (cell_y as f64 * CELL_SIZE) as f32,
    );
    let count = c.u32().map_err(short)?;
    let mut groups = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let n = c.u32().map_err(short)? as usize;
        let raw = c.take(n).map_err(short)?;
        let end = raw.iter().position(|&v| v == 0).unwrap_or(raw.len());
        let model = std::str::from_utf8(&raw[..end]).map_err(|e| format!("{e} in {name}"))?;
        if !model.is_ascii() {
            // (Python's lower() and strip() of other characters are its own)
            return Err(format!("a model path that is not ASCII in {name}"));
        }
        let _wave = c.f32().map_err(short)?;
        let _form = c.u32().map_err(short)?;
        let flags = c.take(3).map_err(short)?;
        let (fit, uniform, lighting) = (flags[0] != 0, flags[1] != 0, flags[2] != 0);
        let blocks = c.u32().map_err(short)?;
        let mut inst = Vec::new();
        for _ in 0..blocks {
            let desc = c.take(36).map_err(short)?;
            let blades = u32::from_le_bytes(desc[28..32].try_into().unwrap()) as usize;
            let stride = u32::from_le_bytes(desc[32..36].try_into().unwrap()) as usize;
            if stride < 16 {
                return Err(format!("Unsupported GID stride {stride} in {name}"));
            }
            let words = c.take(blades * stride * 2).map_err(short)?;
            inst.reserve(blades);
            for blade in words.chunks_exact(stride * 2) {
                let a = |i: usize| f16_to_f32(u16::from_le_bytes([blade[2 * i], blade[2 * i + 1]]));
                inst.push([
                    (bx + a(0)) - ox,
                    (by + a(1)) - oy,
                    a(2),
                    a(3),
                    a(4),
                    a(5),
                    a(6),
                    a(8),
                    a(9),
                    a(10),
                    a(12),
                    a(7),
                    a(11),
                    a(13),
                ]);
            }
        }
        let model_path = normalize_model_path(model);
        // validate_cell
        // str.strip(): Python's ASCII whitespace includes the separators 0x1c-0x1f
        if model_path
            .bytes()
            .all(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1f))
        {
            return Err(format!("Empty model path in {name}"));
        }
        if inst.iter().any(|r| r.iter().any(|v| !v.is_finite())) {
            return Err(format!("Non-finite values in {name}"));
        }
        let (lo, hi) = (-0.5f32, 4096.5f32);
        if inst
            .iter()
            .any(|r| r[0] < lo || r[0] > hi || r[1] < lo || r[1] > hi)
        {
            return Err(format!("Placement outside cell {cell_x},{cell_y}"));
        }
        groups.push(Group {
            model_path,
            uniform,
            fit,
            lighting,
            inst,
        });
    }
    if c.at != data.len() {
        return Err(format!(
            "GID parser stopped at {} of {}: {name}",
            c.at,
            data.len()
        ));
    }
    Ok(Cell {
        cell_x,
        cell_y,
        groups,
    })
}

fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn read_cell(path: &str) -> Res<Cell> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    parse_cell(file_name(path), &data)
}

/// Every cache file read and checked, side by side (`build_commonwealth`'s first pass): per file,
/// its cell and every group's model path and placements. The blob: per file, i64 cell x, i64
/// cell y, u32 groups, then per group u32 path length, the path, u64 placements.
pub fn survey(paths: &[String], threads: usize) -> Res<Vec<u8>> {
    let cells: Vec<Res<Vec<u8>>> = crate::par::items(paths.len(), threads, |i| {
        let cell = read_cell(&paths[i])?;
        let mut b = Vec::new();
        b.extend_from_slice(&cell.cell_x.to_le_bytes());
        b.extend_from_slice(&cell.cell_y.to_le_bytes());
        b.extend_from_slice(&(cell.groups.len() as u32).to_le_bytes());
        for g in &cell.groups {
            b.extend_from_slice(&(g.model_path.len() as u32).to_le_bytes());
            b.extend_from_slice(g.model_path.as_bytes());
            b.extend_from_slice(&(g.inst.len() as u64).to_le_bytes());
        }
        Ok(b)
    });
    let mut out = Vec::new();
    for c in cells {
        out.extend_from_slice(&c?);
    }
    Ok(out)
}

pub fn parse_survey_request(b: &[u8]) -> Res<(Vec<String>, usize)> {
    let mut c = Cursor { b, at: 0 };
    let threads = (c.u32()? as usize).max(1);
    let paths = (0..c.u32()?).map(|_| c.string()).collect::<Res<Vec<_>>>()?;
    if c.at != b.len() {
        return Err("request too long".into());
    }
    Ok((paths, threads))
}

// --------------------------------------------------------------------------- the geometry
/// `variants.variant_indices`.
fn variant_pick(cell_x: i64, cell_y: i64, inst: &[[f32; 14]], count: usize) -> Vec<usize> {
    if count <= 1 || inst.is_empty() {
        return vec![0; inst.len()];
    }
    let mask = 0xFFFF_FFFFu64;
    let (cx, cy) = (cell_x as f64 * CELL_SIZE, cell_y as f64 * CELL_SIZE);
    inst.iter()
        .map(|r| {
            let x = ((cx + r[0] as f64) * 2.0).floor() as i64;
            let y = ((cy + r[1] as f64) * 2.0).floor() as i64;
            let mut h = (x as u64).wrapping_mul(0x9E37_79B1) & mask;
            h ^= (y as u64).wrapping_mul(0x85EB_CA77) & mask;
            h ^= h >> 16;
            h = h.wrapping_mul(0x7FEB_352D) & mask;
            h ^= h >> 15;
            h = h.wrapping_mul(0x846C_A68B) & mask;
            h ^= h >> 16;
            (h % count as u64) as usize
        })
        .collect()
}

/// numpy's `np.einsum('nij,...j->...i')` of one 3 x 3 matrix and one vector (see the module notes).
#[inline]
fn product(m: &[f32], v: [f32; 3]) -> [f32; 3] {
    let row = |r: usize| 0.0f32 + ((m[3 * r] * v[0] + m[3 * r + 1] * v[1]) + m[3 * r + 2] * v[2]);
    [row(0), row(1), row(2)]
}

/// `basis` of `_plane_vertices`: the vector through the matrix, divided by its length.
#[inline]
fn unit(a: [f32; 3]) -> [f32; 3] {
    let len = ((a[0] * a[0] + a[1] * a[1]) + a[2] * a[2]).sqrt();
    if len > 1e-12f64 as f32 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0; 3]
    }
}

struct Shape {
    texture: String,
    part: usize,
    vertices_per_instance: usize,
    arm_both: bool,
    topology: u8,
    lead: bool,
    pos: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    normal: Vec<[f32; 3]>,
    tangent: Vec<[f32; 3]>,
    bitangent: Vec<[f32; 3]>,
    tris: Vec<[u16; 3]>,
    colors: Option<Vec<[u8; 4]>>,
}

fn arm_planes(v: &Variant, key: u8) -> Vec<&Plane> {
    v.planes
        .iter()
        .filter(|p| key == 4 || p.key == key)
        .collect()
}

/// `_oriented_triangles` of a plane's first placement.
fn oriented(local: &[[f32; 3]], normal: [f32; 3]) -> Res<Vec<[u16; 3]>> {
    let mut rows: Vec<[u16; 3]> = if local.len() == 3 {
        vec![[0, 1, 2]]
    } else {
        vec![[0, 1, 2], [2, 3, 0]]
    };
    for t in rows.iter_mut() {
        let (p0, p1, p2) = (
            local[t[0] as usize],
            local[t[1] as usize],
            local[t[2] as usize],
        );
        let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let face = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let f64s = face.map(|v| v as f64);
        let ln = (f64s[0] * f64s[0] + f64s[1] * f64s[1] + f64s[2] * f64s[2]).sqrt();
        if ln <= 1e-8 {
            return Err("degenerate adaptive billboard triangle".into());
        }
        let d =
            f64s[0] * normal[0] as f64 + f64s[1] * normal[1] as f64 + f64s[2] * normal[2] as f64;
        if d < 0.0 {
            t.swap(1, 2);
        }
    }
    Ok(rows)
}

/// `_cards_for_variations` for the plain frame, and the shape's vertex colours.
fn shape_of(
    model: &Model,
    arm: &Arm,
    chunk: &[[f32; 14]],
    cw: &[usize],
    uniform: bool,
) -> Res<Shape> {
    let mut used: Vec<usize> = cw.to_vec();
    used.sort_unstable();
    used.dedup();
    let slot: Vec<usize> = cw.iter().map(|k| used.partition_point(|u| u < k)).collect();
    let per: Vec<Vec<&Plane>> = used
        .iter()
        .map(|&k| arm_planes(&model.variants[k], arm.key))
        .collect();
    let sig = |ps: &Vec<&Plane>| ps.iter().map(|p| (p.key, p.x.len())).collect::<Vec<_>>();
    if per.iter().any(|ps| sig(ps) != sig(&per[0])) || per[0].is_empty() {
        return Err("card variants built together differ in their planes".into());
    }
    let nplanes = per[0].len();
    let counts: Vec<usize> = per[0].iter().map(|p| p.x.len()).collect();
    let vpi: usize = counts.iter().sum();
    let ninst = chunk.len();
    if ninst * vpi > 65536 {
        return Err("proxy shape exceeds 16-bit indices".into());
    }
    let one = 1.0f32;
    let scale: Vec<(f32, f32)> = chunk
        .iter()
        .map(|r| {
            let s = one + r[13];
            (if uniform { s } else { one }, s)
        })
        .collect();
    let local = |p: &Plane, v: usize, i: usize| -> [f32; 3] {
        let (ws, hs) = scale[i];
        [p.x[v] * ws, p.y[v] * ws, p.z[v] * hs + p.sep]
    };
    // the winding of every plane and variation, from the variation's first placement
    let mut first = vec![usize::MAX; used.len()];
    for (i, &s) in slot.iter().enumerate() {
        if first[s] == usize::MAX {
            first[s] = i;
        }
    }
    let mut tri_table: Vec<Vec<Vec<[u16; 3]>>> = vec![Vec::new(); used.len()];
    for (s, &i) in first.iter().enumerate() {
        if i == usize::MAX {
            continue;
        }
        for p in &per[s] {
            let l: Vec<[f32; 3]> = (0..p.x.len()).map(|v| local(p, v, i)).collect();
            tri_table[s].push(oriented(&l, p.frame[0])?);
        }
    }
    let nv = ninst * vpi;
    let mut sh = Shape {
        texture: arm.texture.clone(),
        part: 0,
        vertices_per_instance: arm.vertices,
        arm_both: arm.key == 4,
        topology: 0,
        lead: false,
        pos: Vec::with_capacity(nv),
        uv: Vec::with_capacity(nv),
        normal: Vec::with_capacity(nv),
        tangent: Vec::with_capacity(nv),
        bitangent: Vec::with_capacity(nv),
        tris: Vec::new(),
        colors: None,
    };
    for (i, r) in chunk.iter().enumerate() {
        let s = slot[i];
        let m = &r[4..13];
        let anchor = [r[0] - ANCHOR, r[1] - ANCHOR, r[2]];
        let base = (i * vpi) as u32;
        let mut first_vertex = 0u32;
        for j in 0..nplanes {
            let p = per[s][j];
            let frame = [
                unit(product(m, p.frame[0])),
                unit(product(m, p.frame[1])),
                unit(product(m, p.frame[2])),
            ];
            for v in 0..p.x.len() {
                let q = product(m, local(p, v, i));
                sh.pos
                    .push([q[0] + anchor[0], q[1] + anchor[1], q[2] + anchor[2]]);
                sh.uv.push(p.uv[v]);
                sh.normal.push(frame[0]);
                sh.tangent.push(frame[1]);
                sh.bitangent.push(frame[2]);
            }
            for t in &tri_table[s][j] {
                let at = |c: usize| ((t[c] as u32 + first_vertex) as u16 as u32 + base) as u16;
                sh.tris.push([at(0), at(1), at(2)]);
            }
            first_vertex += p.x.len() as u32;
        }
        let _ = counts.len();
    }
    // terrain brightness (`vertex_colors` of `terrain.vertex_factor`)
    if model.variants[used[0]].terrain.is_some() {
        let mut colors = Vec::with_capacity(nv);
        for (i, r) in chunk.iter().enumerate() {
            let (reference, strength) = model.variants[used[slot[i]]]
                .terrain
                .ok_or("a variant without terrain brightness")?;
            let rel = clip01(r[3] / reference);
            let factor = 1.0f32 - strength * (1.0f32 - rel);
            let c = clip_u8((factor * 255.0f32 + 0.5f32).floor());
            for _ in 0..arm.vertices {
                colors.push([c, c, c, 255]);
            }
        }
        sh.colors = Some(colors);
    }
    Ok(sh)
}

#[inline]
fn clip01(x: f32) -> f32 {
    let m = if x.is_nan() || x > 0.0 { x } else { 0.0 };
    if m.is_nan() || m < 1.0 {
        m
    } else {
        1.0
    }
}

/// `.clip(0, 255).astype(np.uint8)` of a floored float32.
#[inline]
fn clip_u8(f: f32) -> u8 {
    let c = if f.is_nan() || f > 0.0 { f } else { 0.0 };
    let c = if c.is_nan() || c < 255.0 { c } else { 255.0 };
    c as u8
}

/// `nif_proxy._float_to_byte`.
#[inline]
fn to_byte(a: f32) -> u8 {
    let x = if a.is_nan() || a > -1.0 { a } else { -1.0 };
    let x = if x.is_nan() || x < 1.0 { x } else { 1.0 };
    (((x + 1.0f32) * 0.5f32 * 255.0f32) + 0.5f32).floor() as u8
}

#[derive(Default, Clone, Copy)]
pub struct Counters {
    pub instances: u64,
    pub shapes: u64,
    pub vertices: u64,
    pub triangles: u64,
    pub skipped: u64,
    pub triangle_instances: u64,
    pub mixed_instances: u64,
    pub quad_instances: u64,
}

impl Counters {
    pub fn row(&self, size: u64) -> [u64; 9] {
        [
            size,
            self.shapes,
            self.vertices,
            self.triangles,
            self.instances,
            self.skipped,
            self.triangle_instances,
            self.mixed_instances,
            self.quad_instances,
        ]
    }
}

/// `geometry.build_proxy` then `pipeline._build_cell_result`'s checks: the cell's shapes, the
/// model path of each, and how many placements were skipped.
fn build_cell(req: &Request, cell: &Cell) -> Res<(Vec<(Shape, String)>, u64)> {
    // the groups of every model (lower case), in the order they first come
    let mut order: Vec<(String, Vec<usize>)> = Vec::new();
    for (gi, g) in cell.groups.iter().enumerate() {
        if !g.model_path.is_ascii() {
            return Err(format!("not an ASCII model path: {}", g.model_path));
        }
        let key = g.model_path.to_ascii_lowercase();
        match order.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(gi),
            None => order.push((key, vec![gi])),
        }
    }
    let mut shapes = Vec::new();
    let mut skipped = 0u64;
    for (key, gl) in &order {
        let model_path = &cell.groups[gl[0]].model_path;
        let bypass = {
            let p = model_path.replace('/', "\\").to_ascii_lowercase();
            req.tokens.iter().any(|t| p.contains(t.as_str()))
        };
        if bypass || req.excluded.contains(key) {
            skipped += gl
                .iter()
                .map(|&g| cell.groups[g].inst.len() as u64)
                .sum::<u64>();
            continue;
        }
        let mi = *req
            .keys
            .get(model_path)
            .or_else(|| req.keys.get(key))
            .ok_or_else(|| format!("No card for {model_path}"))?;
        let model = &req.models[mi];
        let nvar = model.variants.len();
        let mut by_flags: Vec<((bool, bool, bool), Vec<usize>)> = Vec::new();
        for &g in gl {
            let gr = &cell.groups[g];
            let f = (gr.uniform, gr.fit, gr.lighting);
            match by_flags.iter_mut().find(|(k, _)| *k == f) {
                Some((_, v)) => v.push(g),
                None => by_flags.push((f, vec![g])),
            }
        }
        let mut part = 0usize;
        let mut placed = vec![0usize; model.arm_count];
        for (_, gs) in &by_flags {
            let merged: Vec<[f32; 14]> = gs
                .iter()
                .flat_map(|&g| cell.groups[g].inst.iter().copied())
                .collect();
            let uniform = cell.groups[gs[0]].uniform;
            let pick = variant_pick(cell.cell_x, cell.cell_y, &merged, nvar);
            for layout in &model.layouts {
                if layout.arms.len() != model.arm_count {
                    return Err(format!(
                        "card variants of {model_path} differ in their number of shapes"
                    ));
                }
                let (insts, which): (Vec<[f32; 14]>, Vec<usize>) = if nvar > 1 {
                    let mut take: Vec<usize> = (0..merged.len())
                        .filter(|&i| layout.ks.contains(&pick[i]))
                        .collect();
                    take.sort_by_key(|&i| pick[i]);
                    (
                        take.iter().map(|&i| merged[i]).collect(),
                        take.iter().map(|&i| pick[i]).collect(),
                    )
                } else {
                    (merged.clone(), pick.clone())
                };
                if insts.is_empty() {
                    continue;
                }
                for (index, arm) in layout.arms.iter().enumerate() {
                    let size = MAX_INDEX / arm.vertices;
                    if size == 0 {
                        return Err("an arm with more vertices than an index can hold".into());
                    }
                    for start in (0..insts.len()).step_by(size) {
                        let end = (start + size).min(insts.len());
                        let mut sh =
                            shape_of(model, arm, &insts[start..end], &which[start..end], uniform)?;
                        sh.part = part;
                        sh.topology = layout.topology;
                        sh.lead = index == 0;
                        shapes.push((sh, model_path.clone()));
                        placed[index] += end - start;
                        part += 1;
                    }
                }
            }
        }
        if placed.iter().any(|&p| p != placed[0]) {
            return Err("Proxy arm instance mismatch".into());
        }
    }
    // _build_cell_result: the topologies it accepts
    for (s, _) in &shapes {
        let ok = if s.arm_both {
            (6..=8).contains(&s.vertices_per_instance)
        } else {
            (3..=4).contains(&s.vertices_per_instance)
        };
        if !ok || s.pos.len() % s.vertices_per_instance != 0 {
            return Err("Unsupported proxy topology".into());
        }
    }
    Ok((shapes, skipped))
}

// ------------------------------------------------------------------------------------ NIF
fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_i32(o: &mut Vec<u8>, v: i32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(o: &mut Vec<u8>, v: f32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_sized(o: &mut Vec<u8>, s: &str) {
    put_u32(o, s.len() as u32);
    o.extend_from_slice(s.as_bytes());
}

const VERTEX_DESC: u64 = 0x0001_B000_0043_0205; // nif_proxy.VERTEX_DESC
const VERTEX_DESC_COLOR: u64 = (0x3B << 44) | (5 << 24) | (4 << 20) | (3 << 16) | (2 << 8) | 6;
const ALPHA_FLAGS: u16 = 4844;

fn identity_av(o: &mut Vec<u8>, name_idx: i32) {
    put_i32(o, name_idx);
    put_u32(o, 0);
    put_i32(o, -1);
    put_u32(o, 14);
    for v in [
        0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
    ] {
        put_f32(o, v);
    }
    put_i32(o, -1);
}

/// `Path(model_path.replace('\\', '/')).stem`; None for a name whose stem Python's versions
/// could disagree on.
fn stem(model_path: &str) -> Option<&str> {
    if model_path.contains(':') {
        return None;
    }
    let name = model_path
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()?;
    let i = name.rfind('.')?;
    if i == 0 || i + 1 >= name.len() {
        return None;
    }
    Some(&name[..i])
}

fn companion(diffuse: &str, suffix: &str) -> String {
    let p = match diffuse.rfind('.') {
        Some(i) => &diffuse[..i],
        None => diffuse,
    };
    format!("{p}{suffix}.dds")
}

fn shape_block(
    o: &mut Vec<u8>,
    s: &Shape,
    name_idx: i32,
    shader_ref: i32,
    alpha_ref: i32,
) -> Res<()> {
    let nv = s.pos.len();
    let nt = s.tris.len();
    if nv > 65535 || nt > 65535 {
        return Err(format!("Too many vertices or triangles: {nv}, {nt}"));
    }
    // _shape_bounds, in float64
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &s.pos {
        for k in 0..3 {
            let v = p[k] as f64;
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let mut far = 0.0f64;
    for p in &s.pos {
        let d = |k: usize| {
            let x = p[k] as f64 - center[k];
            x * x
        };
        let r = (d(0) + d(1)) + d(2);
        if r > far {
            far = r;
        }
    }
    let radius = far.sqrt();
    identity_av(o, name_idx);
    for c in center {
        put_f32(o, c as f32);
    }
    put_f32(o, radius as f32);
    put_i32(o, -1);
    put_i32(o, shader_ref);
    put_i32(o, alpha_ref);
    let colored = s.colors.is_some();
    o.extend_from_slice(
        &(if colored {
            VERTEX_DESC_COLOR
        } else {
            VERTEX_DESC
        })
        .to_le_bytes(),
    );
    put_u32(o, nt as u32);
    o.extend_from_slice(&(nv as u16).to_le_bytes());
    let size = nv * if colored { 24 } else { 20 } + nt * 6;
    put_u32(o, size as u32);
    o.reserve(size);
    for v in 0..nv {
        let h = |x: f32, o: &mut Vec<u8>| o.extend_from_slice(&f32_to_f16(x).to_le_bytes());
        let p = s.pos[v];
        h(p[0], o);
        h(p[1], o);
        h(p[2], o);
        let t = s.tangent[v];
        h(t[0], o);
        h(s.uv[v][0], o);
        h(s.uv[v][1], o);
        let n = s.normal[v];
        o.extend_from_slice(&[to_byte(n[0]), to_byte(n[1]), to_byte(n[2]), to_byte(t[1])]);
        let b = s.bitangent[v];
        o.extend_from_slice(&[to_byte(b[0]), to_byte(b[1]), to_byte(b[2]), to_byte(t[2])]);
        if let Some(c) = &s.colors {
            o.extend_from_slice(&c[v]);
        }
    }
    for t in &s.tris {
        for &i in t {
            o.extend_from_slice(&i.to_le_bytes());
        }
    }
    Ok(())
}

fn shader_block(
    o: &mut Vec<u8>,
    req: &Request,
    empty_idx: i32,
    texture_set: i32,
    colors: bool,
    light: (f64, f64),
) {
    let at = o.len();
    put_u32(o, 0);
    put_i32(o, empty_idx);
    put_u32(o, 0);
    put_i32(o, -1);
    put_u32(
        o,
        if req.passthru {
            0x8040_0001
        } else {
            0x8000_0000
        },
    );
    let mut f2 = if req.passthru { 0x15 } else { 0x10 };
    if colors {
        f2 |= 0x20;
    }
    put_u32(o, f2);
    for v in [0.0f32, 0.0, 1.0, 1.0] {
        put_f32(o, v);
    }
    put_i32(o, texture_set);
    for v in [0.0f32, 0.0, 0.0, 1.0] {
        put_f32(o, v);
    }
    put_i32(o, -1);
    put_u32(o, 0);
    for v in [1.0f32, 0.0, 1.0] {
        put_f32(o, v);
    }
    let spec = if req.passthru { 1.0f32 } else { 0.0 };
    for v in [spec, spec, spec, 1.0] {
        put_f32(o, v);
    }
    put_f32(o, light.1 as f32);
    put_f32(o, f32::MAX);
    put_f32(o, light.0 as f32);
    put_f32(o, 1.0);
    put_f32(o, 5.0);
    for _ in 0..6 {
        put_f32(o, -1.0);
    }
    debug_assert_eq!(o.len() - at, 140);
}

/// `nif_proxy.build_proxy_nif`.
fn write_nif(req: &Request, shapes: &[(Shape, String)], light: (f64, f64)) -> Res<Vec<u8>> {
    let ns = shapes.len();
    let mut strings: Vec<String> = vec!["FO4GrassLODCell".into()];
    let mut name_idx = Vec::with_capacity(ns);
    for (i, (s, model_path)) in shapes.iter().enumerate() {
        let st = stem(model_path)
            .ok_or_else(|| format!("a model name Python reads its own way: {model_path}"))?;
        let mut name = format!("Grass_{st}_{}", s.part);
        if strings.contains(&name) {
            name = format!("{name}_{i}");
        }
        name_idx.push(strings.len() as i32);
        strings.push(name);
    }
    let empty_idx = strings.len() as i32;
    strings.push(String::new());
    let base = 1 + ns as i32;
    let alpha_idx = base + 2 * ns as i32;
    let mut blocks: Vec<(u16, Vec<u8>)> = Vec::with_capacity(2 + 3 * ns);
    let mut root = Vec::new();
    identity_av(&mut root, 0);
    put_u32(&mut root, ns as u32);
    for i in 0..ns {
        put_i32(&mut root, 1 + i as i32);
    }
    blocks.push((0, root));
    for (j, (s, _)) in shapes.iter().enumerate() {
        let mut b = Vec::new();
        shape_block(&mut b, s, name_idx[j], base + 2 * j as i32, alpha_idx)?;
        blocks.push((1, b));
    }
    for (j, (s, _)) in shapes.iter().enumerate() {
        let mut b = Vec::new();
        shader_block(
            &mut b,
            req,
            empty_idx,
            base + 2 * j as i32 + 1,
            s.colors.is_some(),
            light,
        );
        blocks.push((2, b));
        let mut t = Vec::new();
        let tex = &s.texture;
        let normal = if req.normal_maps {
            companion(tex, "_n")
        } else {
            req.shared_normal.clone()
        };
        let spec = if req.shared_specular {
            req.shared_spec.clone()
        } else {
            companion(tex, "_s")
        };
        put_u32(&mut t, 10);
        for x in [tex.as_str(), &normal, "", "", "", "", "", &spec, "", ""] {
            put_sized(&mut t, x);
        }
        blocks.push((3, t));
    }
    let mut a = Vec::new();
    put_i32(&mut a, empty_idx);
    put_u32(&mut a, 0);
    put_i32(&mut a, -1);
    a.extend_from_slice(&ALPHA_FLAGS.to_le_bytes());
    a.push(req.threshold);
    blocks.push((4, a));
    // block types in the order they first come
    let names = [
        "NiNode",
        "BSTriShape",
        "BSLightingShaderProperty",
        "BSShaderTextureSet",
        "NiAlphaProperty",
    ];
    let mut types: Vec<u16> = Vec::new();
    for (t, _) in &blocks {
        if !types.contains(t) {
            types.push(*t);
        }
    }
    let total: usize = blocks.iter().map(|(_, b)| b.len()).sum();
    let mut o = Vec::with_capacity(total + 1024);
    o.extend_from_slice(b"Gamebryo File Format, Version 20.2.0.7\n");
    put_u32(&mut o, 0x1402_0007);
    o.push(1);
    put_u32(&mut o, 12);
    put_u32(&mut o, blocks.len() as u32);
    put_u32(&mut o, 130);
    o.push(15);
    o.extend_from_slice(b"FO4GrassLODGen\0");
    for _ in 0..3 {
        o.extend_from_slice(&[1, 0]);
    }
    o.extend_from_slice(&(types.len() as u16).to_le_bytes());
    for &t in &types {
        put_sized(&mut o, names[t as usize]);
    }
    for (t, _) in &blocks {
        let idx = types.iter().position(|x| x == t).unwrap() as u16;
        o.extend_from_slice(&idx.to_le_bytes());
    }
    for (_, b) in &blocks {
        put_u32(&mut o, b.len() as u32);
    }
    put_u32(&mut o, strings.len() as u32);
    put_u32(
        &mut o,
        strings.iter().map(|s| s.len()).max().unwrap_or(0) as u32,
    );
    for s in &strings {
        put_sized(&mut o, s);
    }
    put_u32(&mut o, 0);
    for (_, b) in &blocks {
        o.extend_from_slice(b);
    }
    put_u32(&mut o, 1);
    put_u32(&mut o, 0);
    Ok(o)
}

/// One job: the cell's NIF and its counts.
fn cell_nif(req: &Request, job: &Job) -> Res<Built> {
    let cell = read_cell(&job.path)?;
    let (shapes, skipped) = build_cell(req, &cell)?;
    let mut c = Counters {
        skipped,
        ..Default::default()
    };
    for (s, _) in &shapes {
        c.shapes += 1;
        c.vertices += s.pos.len() as u64;
        c.triangles += s.tris.len() as u64;
        if s.lead {
            let n = (s.pos.len() / s.vertices_per_instance) as u64;
            c.instances += n;
            match s.topology {
                0 => c.triangle_instances += n,
                1 => c.mixed_instances += n,
                _ => c.quad_instances += n,
            }
        }
    }
    let total: u64 = cell.groups.iter().map(|g| g.inst.len() as u64).sum();
    if c.instances + c.skipped != total {
        return Err(format!(
            "Proxy instance mismatch {} != {total}",
            c.instances + c.skipped
        ));
    }
    Ok((write_nif(req, &shapes, job.light)?, c))
}

// --------------------------------------------------------------------------------- the BA2
/// What a running build shares with its poller.
pub struct Run {
    pub written: AtomicUsize,
    pub rows: Mutex<Vec<[u64; 9]>>,
    pub error: Mutex<Option<String>>,
    pub done: AtomicBool,
    pub cancel: AtomicBool,
}

impl Run {
    pub fn new() -> Run {
        Run {
            written: AtomicUsize::new(0),
            rows: Mutex::new(Vec::new()),
            error: Mutex::new(None),
            done: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
        }
    }
}

impl Default for Run {
    fn default() -> Self {
        Run::new()
    }
}

/// `ba2.norm`.
fn norm(p: &str) -> String {
    p.replace('/', "\\")
        .trim_start_matches('\\')
        .to_ascii_lowercase()
}

/// `ba2.pack_record`.
fn record(name: &str, offset: u64, size: u64, table: &[u32; 256]) -> Res<Vec<u8>> {
    let n = norm(name);
    let (dir, file) = match n.rfind('\\') {
        Some(i) => (&n[..i], &n[i + 1..]),
        None => ("", n.as_str()),
    };
    let (stem, ext) = match file.rfind('.') {
        Some(i) => (&file[..i], &file[i + 1..]),
        None => (file, ""),
    };
    if ext.len() > 4 {
        return Err("extension too long".into());
    }
    let mut r = Vec::with_capacity(36);
    put_u32(&mut r, ba2_hash(stem.as_bytes(), table));
    let mut e = [0u8; 4];
    e[..ext.len()].copy_from_slice(ext.as_bytes());
    r.extend_from_slice(&e);
    put_u32(&mut r, ba2_hash(dir.as_bytes(), table));
    put_u32(&mut r, 0x0010_0100);
    r.extend_from_slice(&offset.to_le_bytes());
    put_u32(&mut r, 0);
    put_u32(&mut r, size as u32);
    put_u32(&mut r, 0xBAAD_F00D);
    Ok(r)
}

/// A cell's NIF and its counts.
type Built = (Vec<u8>, Counters);

/// The build: cells on `req.threads` threads, written in job order as they come (at most a few
/// per thread wait in memory).
pub fn build(req: &Request, run: &Run) -> Res<()> {
    let n = req.jobs.len();
    for j in &req.jobs {
        if !j.name.is_ascii() || norm(&j.name) != j.name {
            return Err(format!(
                "an archive path the writer does not expect: {}",
                j.name
            ));
        }
    }
    let mut seen = HashSet::new();
    if req.jobs.iter().any(|j| !seen.insert(j.name.clone())) {
        return Err("duplicate BA2 path".into());
    }
    let temp = format!("{}.tmp", req.output);
    let result = (|| -> Res<()> {
        let table = crc_table();
        let mut f = std::io::BufWriter::with_capacity(
            1 << 22,
            std::fs::File::create(&temp).map_err(|e| format!("{temp}: {e}"))?,
        );
        let io = |e: std::io::Error| format!("{temp}: {e}");
        f.write_all(&vec![0u8; 24 + 36 * n]).map_err(io)?;
        let mut offsets = Vec::with_capacity(n);
        let mut offset = (24 + 36 * n) as u64;
        let window = 2 * req.threads + 2;
        let next = AtomicUsize::new(0);
        let slots: Mutex<HashMap<usize, Res<Built>>> = Mutex::new(HashMap::new());
        let ready = Condvar::new();
        let room = Condvar::new();
        let written = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let outcome: Res<()> = std::thread::scope(|scope| {
            for _ in 0..req.threads.min(n.max(1)) {
                scope.spawn(|| loop {
                    if failed.load(Ordering::Relaxed) || run.cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    {
                        let mut g = slots.lock().unwrap();
                        while i >= written.load(Ordering::Relaxed) + window
                            && !failed.load(Ordering::Relaxed)
                        {
                            g = room.wait(g).unwrap();
                        }
                    }
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        cell_nif(req, &req.jobs[i])
                    }))
                    .unwrap_or_else(|_| Err("a panic in the proxy builder".into()));
                    if r.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    slots.lock().unwrap().insert(i, r);
                    ready.notify_all();
                });
            }
            for i in 0..n {
                let r = {
                    let mut g = slots.lock().unwrap();
                    loop {
                        if let Some(r) = g.remove(&i) {
                            break r;
                        }
                        if run.cancel.load(Ordering::Relaxed) {
                            failed.store(true, Ordering::Relaxed);
                            room.notify_all();
                            return Err("cancelled".into());
                        }
                        g = ready
                            .wait_timeout(g, std::time::Duration::from_millis(50))
                            .unwrap()
                            .0;
                    }
                };
                let (data, counters) = match r {
                    Ok(v) => v,
                    Err(e) => {
                        failed.store(true, Ordering::Relaxed);
                        room.notify_all();
                        return Err(e);
                    }
                };
                f.write_all(&data).map_err(io)?;
                offsets.push((offset, data.len() as u64));
                offset += data.len() as u64;
                run.rows
                    .lock()
                    .unwrap()
                    .push(counters.row(data.len() as u64));
                written.store(i + 1, Ordering::Relaxed);
                run.written.store(i + 1, Ordering::Relaxed);
                room.notify_all();
            }
            Ok(())
        });
        outcome?;
        // the name table, then the header and the records
        let name_off = offset;
        for j in &req.jobs {
            f.write_all(&(j.name.len() as u16).to_le_bytes())
                .map_err(io)?;
            f.write_all(j.name.as_bytes()).map_err(io)?;
        }
        f.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut head = Vec::with_capacity(24 + 36 * n);
        head.extend_from_slice(b"BTDX");
        put_u32(&mut head, 1);
        head.extend_from_slice(b"GNRL");
        put_u32(&mut head, n as u32);
        head.extend_from_slice(&name_off.to_le_bytes());
        for (j, &(o, s)) in req.jobs.iter().zip(&offsets) {
            head.extend_from_slice(&record(&j.name, o, s, &table)?);
        }
        f.write_all(&head).map_err(io)?;
        let file = f.into_inner().map_err(|e| format!("{temp}: {e}"))?;
        drop(file);
        std::fs::rename(&temp, &req.output).map_err(|e| format!("{}: {e}", req.output))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}
