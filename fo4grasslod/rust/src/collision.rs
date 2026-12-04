//! The collision of a Fallout 4 mesh, parsed: what `nifcollision.read_collision_model`
//! and `hknp` read from the file, without their arithmetic.
//!
//! The transforms (node chains, compound instances, scaled shapes) are matrix products that
//! numpy hands to BLAS and LAPACK (`@`, `np.linalg.inv`, `np.linalg.svd`), so they stay in
//! Python: this module writes a record of what the Python code reads, in the order it reads it,
//! and `collision_rust.py` does the same arithmetic on it with the same numpy calls. What is
//! done here is parsing, plus the compressed-mesh vertex decode, which is elementwise
//! (`lo + q * ((hi - lo) / c)`, `codec[:3] + q * codec[3:]`).
//!
//! Errors: the messages of `hknp.HknpError` are written out as Python words them. Anything
//! Python would fail on in another way (a NIF it cannot split, a packfile struct.error), or a
//! number this module cannot pass on exactly (NaN in the compressed-mesh decode), is an `Err`:
//! the caller then runs the Python code.

use std::collections::HashMap;

pub const MAX_OBJECTS: usize = 8192;
pub const MAX_DEPTH: u32 = 128;
const HKNP_MAX_DEPTH: u32 = 16;

const NODE_TYPES: [&[u8]; 18] = [
    b"NiNode",
    b"BSFadeNode",
    b"BSLeafAnimNode",
    b"BSTreeNode",
    b"BSMultiBoundNode",
    b"BSValueNode",
    b"BSOrderedNode",
    b"BSRangeNode",
    b"BSBlastNode",
    b"BSDamageStage",
    b"BSDebrisNode",
    b"BSMasterParticleSystem",
    b"NiSwitchNode",
    b"NiLODNode",
    b"NiBillboardNode",
    b"NiBSParticleNode",
    b"NiSortAdjustNode",
    b"BSFaceGenNiNode",
];
const AV_TYPES: [&[u8]; 4] = [
    b"BSTriShape",
    b"BSSubIndexTriShape",
    b"BSMeshLODTriShape",
    b"BSDynamicTriShape",
];

// Status of the record.
pub const PARSED: u32 = 0;
pub const NO_COLLISION: u32 = 1;
pub const NOT_FO4: u32 = 2;

// Events of a body's shape tree (collision_rust.py reads them).
const EV_CLASS: u8 = 1;
const EV_UNSUPPORTED: u8 = 2;
const EV_MESH: u8 = 3;
const EV_POLYTOPE: u8 = 4;
const EV_CONVEX: u8 = 5;
const EV_CAPSULE: u8 = 6;
const EV_SPHERE: u8 = 7;
const EV_COMPOUND: u8 = 8;
const EV_SCALED: u8 = 9;
const EV_LEAVE: u8 = 10;

fn rd_u16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
fn rd_u32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn rd_i32(d: &[u8], o: usize) -> i32 {
    rd_u32(d, o) as i32
}
fn rd_f32(d: &[u8], o: usize) -> f32 {
    f32::from_bits(rd_u32(d, o))
}

/// `bytes.decode('ascii', 'replace')`.
fn ascii_replace(b: &[u8]) -> String {
    b.iter()
        .map(|&c| if c < 0x80 { c as char } else { '\u{FFFD}' })
        .collect()
}

// ------------------------------------------------------------------------------- the NIF
/// `nif_header.Cur`: a read past the end is an error (IndexError / struct.error), except
/// `bytes`, which is cut short as a Python slice is.
struct Cur<'a> {
    d: &'a [u8],
    o: usize,
}

impl Cur<'_> {
    fn u8(&mut self) -> Result<u8, String> {
        let v = *self.d.get(self.o).ok_or("header ends early")?;
        self.o += 1;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16, String> {
        if self.o + 2 > self.d.len() {
            return Err("header ends early".into());
        }
        let v = rd_u16(self.d, self.o);
        self.o += 2;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        if self.o + 4 > self.d.len() {
            return Err("header ends early".into());
        }
        let v = rd_u32(self.d, self.o);
        self.o += 4;
        Ok(v)
    }
    fn bytes(&mut self, n: usize) -> &[u8] {
        let a = self.o.min(self.d.len());
        let b = self.o.saturating_add(n).min(self.d.len());
        self.o = self.o.saturating_add(n);
        &self.d[a..b]
    }
    fn sized(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.bytes(n).to_vec())
    }
    fn short(&mut self) -> Result<(), String> {
        let n = self.u8()? as usize;
        self.bytes(n);
        Ok(())
    }
}

pub struct Nif<'a> {
    pub bsver: u32,
    pub types: Vec<&'a [u8]>,
    pub blocks: Vec<&'a [u8]>,
    pub end: usize,
}

/// `nif_header.split_blocks` (block type names as bytes: they are only compared with ASCII names).
pub fn split_blocks(d: &[u8]) -> Result<Nif<'_>, String> {
    let nl = d.iter().position(|&b| b == b'\n').ok_or("no header line")?;
    if d[..nl].iter().any(|&b| b >= 0x80) {
        return Err("header line is not ASCII".into());
    }
    let mut c = Cur { d, o: nl + 1 };
    c.u32()?; // version
    c.u8()?; // endian
    c.u32()?; // user version
    let nblocks = c.u32()? as usize;
    let bsver = c.u32()?;
    c.short()?; // author
    if bsver > 130 {
        c.u32()?;
    }
    if bsver < 131 {
        c.short()?; // process script
    }
    c.short()?; // export script
    if bsver >= 103 {
        c.short()?; // max filepath
    }
    let ntypes = c.u16()? as usize;
    let mut names = Vec::with_capacity(ntypes);
    let mut spans = Vec::with_capacity(ntypes);
    for _ in 0..ntypes {
        let n = c.u32()? as usize;
        let a = c.o.min(d.len());
        c.bytes(n);
        let b = c.o.min(d.len());
        spans.push((a, b));
    }
    for (a, b) in spans {
        names.push(&d[a..b]);
    }
    let mut idx = Vec::with_capacity(nblocks.min(1 << 20));
    for _ in 0..nblocks {
        idx.push(c.u16()? as usize);
    }
    let mut sizes = Vec::with_capacity(nblocks.min(1 << 20));
    for _ in 0..nblocks {
        sizes.push(c.u32()? as usize);
    }
    let nstr = c.u32()?;
    c.u32()?; // max string length
    for _ in 0..nstr {
        c.sized()?;
    }
    let ng = c.u32()?;
    for _ in 0..ng {
        c.u32()?;
    }
    let mut o = c.o;
    let mut types = Vec::with_capacity(nblocks);
    let mut blocks = Vec::with_capacity(nblocks);
    for i in 0..nblocks {
        let t = *names.get(idx[i]).ok_or("block type index out of range")?;
        types.push(t);
        let a = o.min(d.len());
        let b = o.saturating_add(sizes[i]).min(d.len());
        blocks.push(&d[a..b]);
        o = o.saturating_add(sizes[i]);
    }
    Ok(Nif {
        bsver,
        types,
        blocks,
        end: o,
    })
}

/// `nifcollision._roots`.
fn roots(d: &[u8], end: usize, count: usize) -> Vec<i64> {
    if end.saturating_add(4) <= d.len() {
        let n = rd_u32(d, end) as usize;
        if n > 0 && n <= 64 && end + 4 + 4 * n <= d.len() {
            let r: Vec<i64> = (0..n)
                .map(|k| rd_i32(d, end + 4 + 4 * k) as i64)
                .filter(|&r| r >= 0 && (r as usize) < count)
                .collect();
            if !r.is_empty() {
                return r;
            }
        }
    }
    if count > 0 {
        vec![0]
    } else {
        Vec::new()
    }
}

struct Av {
    raw: [u8; 52],
    collision: i32,
    children: Vec<i32>,
}

/// `nifcollision._read_av`.
fn read_av(block: &[u8], is_node: bool) -> Option<Av> {
    let n = block.len() as u64;
    if n < 8 {
        return None;
    }
    let extra = rd_u32(block, 4) as u64;
    let o = 8 + 4 * extra + 4;
    if extra > 4096 || o + 4 + 12 + 36 + 4 + 4 > n {
        return None;
    }
    let mut o = (o + 4) as usize;
    let mut raw = [0u8; 52];
    raw.copy_from_slice(&block[o..o + 52]);
    o += 52;
    let collision = rd_i32(block, o);
    o += 4;
    let mut children = Vec::new();
    if is_node {
        if o as u64 + 4 > n {
            return None;
        }
        let count = rd_u32(block, o) as u64;
        if count > MAX_OBJECTS as u64 || o as u64 + 4 + 4 * count > n {
            return None;
        }
        children = (0..count as usize)
            .map(|k| rd_i32(block, o + 4 + 4 * k))
            .collect();
    }
    if (0..13).any(|k| !rd_f32(&raw, 4 * k).is_finite()) {
        return None;
    }
    Some(Av {
        raw,
        collision,
        children,
    })
}

struct Visit {
    parent: i64,
    raw: [u8; 52],
    // Some((system, body)) when `add` reaches `bodies_of`
    body: Option<(i32, u32)>,
}

// ------------------------------------------------------------------------------- hknp
const MAGIC: [u8; 8] = [0x57, 0xE0, 0xE0, 0x57, 0x10, 0xC0, 0xC0, 0x10];

enum PErr {
    /// hknp.HknpError: the message as Python words it.
    Hknp(String),
    /// Anything else: Python decides.
    Python(String),
}

type PResult<T> = Result<T, PErr>;
/// Per body: filter info, motion id, position and orientation (raw), the shape's events.
type BodyRecord = (u32, u32, Vec<u8>, Option<Vec<u8>>);

fn hk<T>(msg: impl Into<String>) -> PResult<T> {
    Err(PErr::Hknp(msg.into()))
}

struct Packfile<'a> {
    d: &'a [u8],
    local: HashMap<u64, u64>,
    glob: HashMap<u64, u64>,
    classes: HashMap<u64, String>,
}

impl<'a> Packfile<'a> {
    /// `hknp.Packfile.__init__`.
    fn new(data: &'a [u8]) -> PResult<Self> {
        if data.len() < 0x100 || data[..8] != MAGIC {
            return hk("not a Havok packfile");
        }
        let version = rd_u32(data, 0x0C);
        let (ptr_size, little) = (data[0x10], data[0x11]);
        let sections = rd_i32(data, 0x14);
        if ptr_size != 8 || little != 1 {
            return hk(format!(
                "unsupported packfile layout (pointer size {ptr_size}, little-endian {little})"
            ));
        }
        if !(1..=8).contains(&sections) {
            return hk(format!("unsupported packfile section count {sections}"));
        }
        let mut base = 0x40usize;
        if version >= 11 {
            let extra = rd_u16(data, 0x3E);
            if extra != 0xFFFF {
                base += extra as usize;
            }
        }
        let mut heads: HashMap<String, [u64; 7]> = HashMap::new();
        for i in 0..sections as usize {
            let o = base + i * 0x40;
            if o + 0x30 > data.len() {
                return hk("truncated section headers");
            }
            let raw = &data[o..o + 19];
            let name = ascii_replace(raw.split(|&b| b == 0).next().unwrap_or(&[]));
            let mut h = [0u64; 7];
            for (k, v) in h.iter_mut().enumerate() {
                *v = rd_u32(data, o + 0x14 + 4 * k) as u64;
            }
            heads.insert(name, h);
        }
        let (data_head, names_head) = match (heads.get("__data__"), heads.get("__classnames__")) {
            (Some(a), Some(b)) => (*a, *b),
            _ => return hk("packfile has no __data__ / __classnames__ section"),
        };
        let names_start = names_head[0];
        let [start, local, glob, virt, exports, _imports, _end] = data_head;
        if start + exports > data.len() as u64
            || !(local <= glob && glob <= virt && virt <= exports)
        {
            return hk("packfile data section exceeds the block");
        }
        let mut pf = Packfile {
            d: &data[start as usize..(start + local) as usize],
            local: HashMap::new(),
            glob: HashMap::new(),
            classes: HashMap::new(),
        };
        let mut o = start + local;
        while o + 7 < start + glob {
            let (src, dst) = (rd_u32(data, o as usize), rd_u32(data, o as usize + 4));
            if src != 0xFFFF_FFFF {
                pf.local.insert(src as u64, dst as u64);
            }
            o += 8;
        }
        let mut o = start + glob;
        while o + 11 < start + virt {
            let (src, dst) = (rd_u32(data, o as usize), rd_u32(data, o as usize + 8));
            if src != 0xFFFF_FFFF {
                pf.glob.insert(src as u64, dst as u64);
            }
            o += 12;
        }
        let mut o = start + virt;
        while o + 11 < start + exports {
            let (src, name_off) = (rd_u32(data, o as usize), rd_u32(data, o as usize + 8));
            o += 12;
            if src == 0xFFFF_FFFF {
                continue;
            }
            // data.find(b'\0', a, a + 128); the name when found past a, else ''
            let a = names_start + name_off as u64;
            let mut name = String::new();
            if (a as usize) < data.len() {
                let a = a as usize;
                let stop = (a + 128).min(data.len());
                if let Some(e) = data[a..stop].iter().position(|&b| b == 0) {
                    name = ascii_replace(&data[a..a + e]);
                }
            }
            pf.classes.insert(src as u64, name);
        }
        Ok(pf)
    }

    fn need(&self, off: u64, size: u64) -> PResult<()> {
        if off + size > self.d.len() as u64 {
            return hk(format!(
                "read of {size} bytes at {off:#x} is outside the data section"
            ));
        }
        Ok(())
    }
    fn u32(&self, off: u64) -> PResult<u32> {
        self.need(off, 4)?;
        Ok(rd_u32(self.d, off as usize))
    }
    fn bytes(&self, off: u64, n: u64) -> PResult<&'a [u8]> {
        self.need(off, n)?;
        Ok(&self.d[off as usize..(off + n) as usize])
    }
    /// `array`: (data offset, element count) of the hkArray at `off`.
    fn array(&self, off: u64, stride: u64) -> PResult<(u64, u64)> {
        let count = (self.u32(off + 8)? & 0x3FFF_FFFF) as u64;
        let target = self.local.get(&off).copied();
        match target {
            Some(t) if count > 0 => {
                self.need(t, count * stride)?;
                Ok((t, count))
            }
            _ => Ok((0, 0)),
        }
    }
    /// `rel_array`: the hkRelArray at `off` (its offset is relative to itself).
    fn rel_array(&self, off: u64, stride: u64) -> PResult<(u64, u64)> {
        self.need(off, 4)?;
        let count = rd_u16(self.d, off as usize) as u64;
        let rel = rd_u16(self.d, off as usize + 2) as u64;
        if count == 0 {
            return Ok((0, 0));
        }
        self.need(off + rel, count * stride)?;
        Ok((off + rel, count))
    }
    /// `_radius`.
    fn radius(&self, off: u64) -> PResult<f64> {
        let r = f32::from_bits(self.u32(off + 0x14)?) as f64;
        Ok(if r.is_finite() && 0.0 < r && r < 1e4 {
            r
        } else {
            0.0
        })
    }
}

struct Events {
    b: Vec<u8>,
}

impl Events {
    fn text(&mut self, tag: u8, s: &str) {
        self.b.push(tag);
        self.b.extend_from_slice(&(s.len() as u32).to_le_bytes());
        self.b.extend_from_slice(s.as_bytes());
    }
    fn tag(&mut self, tag: u8) {
        self.b.push(tag);
    }
    fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }
    fn raw(&mut self, r: &[u8]) {
        self.b.extend_from_slice(r);
    }
}

/// The finite x, y, z of `count` hkVector4 (the w lanes may hold integers).
fn finite_xyz(raw: &[u8], count: usize) -> bool {
    (0..count).all(|i| (0..3).all(|k| rd_f32(raw, 16 * i + 4 * k).is_finite()))
}

impl Packfile<'_> {
    /// `Packfile.shape`.
    fn shape(&self, off: u64, ev: &mut Events, depth: u32) -> PResult<()> {
        let cls = self.classes.get(&off).cloned().unwrap_or_default();
        ev.text(EV_CLASS, &cls);
        if depth > HKNP_MAX_DEPTH {
            ev.text(EV_UNSUPPORTED, &format!("{cls} (nesting too deep)"));
            return Ok(());
        }
        match cls.as_str() {
            "hknpCompressedMeshShape" => self.mesh(off, ev),
            "hknpDynamicCompoundShape" | "hknpStaticCompoundShape" => self.compound(off, ev, depth),
            "hknpCapsuleShape" => {
                let ends = self.bytes(off + 0x50, 32)?;
                let r = self.radius(off)?;
                ev.tag(EV_CAPSULE);
                ev.raw(ends);
                ev.f64(r);
                Ok(())
            }
            "hknpSphereShape" => {
                let (v_off, v_n) = self.rel_array(off + 0x30, 16)?;
                let centre = if v_n > 0 {
                    Some(self.bytes(v_off, 16)?)
                } else {
                    None
                };
                let r = self.radius(off)?;
                ev.tag(EV_SPHERE);
                match centre {
                    Some(c) => {
                        ev.raw(&[1]);
                        ev.raw(c);
                    }
                    None => ev.raw(&[0]),
                }
                ev.f64(r);
                Ok(())
            }
            "hknpConvexPolytopeShape" => self.polytope(off, ev),
            "hknpConvexShape" => {
                let (v_off, v_n) = self.rel_array(off + 0x30, 16)?;
                let verts = if v_n > 0 {
                    self.bytes(v_off, 16 * v_n)?
                } else {
                    &[][..]
                };
                if v_n == 0 || !finite_xyz(verts, v_n as usize) {
                    ev.text(EV_UNSUPPORTED, "hknpConvexShape (no usable vertices)");
                    return Ok(());
                }
                let r = self.radius(off)?;
                ev.tag(EV_CONVEX);
                ev.u32(v_n as u32);
                ev.raw(verts);
                ev.f64(r);
                Ok(())
            }
            "hknpScaledConvexShape" => {
                let child = match self.glob.get(&(off + 0x30)) {
                    Some(&c) => c,
                    None => {
                        ev.text(EV_UNSUPPORTED, "hknpScaledConvexShape (no child)");
                        return Ok(());
                    }
                };
                let scale = self.bytes(off + 0x40, 16)?;
                let translation = self.bytes(off + 0x50, 16)?;
                ev.tag(EV_SCALED);
                ev.raw(scale);
                ev.raw(translation);
                self.shape(child, ev, depth + 1)?;
                ev.tag(EV_LEAVE);
                Ok(())
            }
            _ => {
                let msg = if cls.is_empty() {
                    format!("object at {off:#x} without a class")
                } else {
                    cls.clone()
                };
                ev.text(EV_UNSUPPORTED, &msg);
                Ok(())
            }
        }
    }

    fn polytope(&self, off: u64, ev: &mut Events) -> PResult<()> {
        let (v_off, v_n) = self.rel_array(off + 0x30, 16)?;
        let (p_off, p_n) = self.rel_array(off + 0x40, 16)?;
        let (f_off, f_n) = self.rel_array(off + 0x44, 4)?;
        let (i_off, i_n) = self.rel_array(off + 0x48, 1)?;
        if v_n < 3 || f_n == 0 || i_n == 0 {
            ev.text(EV_UNSUPPORTED, "hknpConvexPolytopeShape (no faces)");
            return Ok(());
        }
        let verts = self.bytes(v_off, 16 * v_n)?;
        let faces = self.bytes(f_off, 4 * f_n)?;
        let index = self.bytes(i_off, i_n)?;
        let mut tris: Vec<[i64; 3]> = Vec::new();
        for f in faces.chunks_exact(4) {
            let first = rd_u16(f, 0) as u64;
            let count = f[2] as u64;
            if count < 3 || first + count > i_n {
                continue;
            }
            let poly = &index[first as usize..(first + count) as usize];
            if *poly.iter().max().unwrap() as u64 >= v_n {
                continue;
            }
            for k in 1..(count as usize - 1) {
                tris.push([poly[0] as i64, poly[k] as i64, poly[k + 1] as i64]);
            }
        }
        let r = self.radius(off)?;
        let planes = if p_n >= 4 {
            self.bytes(p_off, 16 * p_n)?
        } else {
            &[][..]
        };
        ev.tag(EV_POLYTOPE);
        ev.u32(v_n as u32);
        ev.raw(verts);
        ev.u32(tris.len() as u32);
        for t in &tris {
            for v in t {
                ev.raw(&v.to_le_bytes());
            }
        }
        ev.u32(if p_n >= 4 { p_n as u32 } else { 0 });
        ev.raw(planes);
        ev.f64(r);
        Ok(())
    }

    fn compound(&self, off: u64, ev: &mut Events, depth: u32) -> PResult<()> {
        let (base, count) = self.array(off + 0x60, 0x80)?;
        for i in 0..count {
            let o = base + i * 0x80;
            let child = match self.glob.get(&(o + 0x50)) {
                Some(&c) => c,
                None => continue, // a free slot of the hkFreeListArray
            };
            let f = self.bytes(o, 80)?;
            let scale_any = (0..3).any(|k| rd_f32(f, 64 + 4 * k) != 0.0);
            if !finite_xyz(f, 5) || !scale_any {
                ev.text(EV_UNSUPPORTED, "hknpShapeInstance (unusable transform)");
                continue;
            }
            ev.tag(EV_COMPOUND);
            ev.raw(f);
            self.shape(child, ev, depth + 1)?;
            ev.tag(EV_LEAVE);
        }
        Ok(())
    }

    fn mesh(&self, off: u64, ev: &mut Events) -> PResult<()> {
        let data = match self.glob.get(&(off + 0x60)) {
            Some(&d)
                if self.classes.get(&d).map(|s| s.as_str())
                    == Some("hknpCompressedMeshShapeData") =>
            {
                d
            }
            _ => {
                ev.text(EV_UNSUPPORTED, "hknpCompressedMeshShape (no data)");
                return Ok(());
            }
        };
        let tris = self.mesh_triangles(data)?;
        if !tris.is_empty() {
            ev.tag(EV_MESH);
            ev.u32((tris.len() / 9) as u32);
            for v in &tris {
                ev.f64(*v);
            }
        }
        Ok(())
    }

    /// `Packfile.mesh_triangles`: (T x 9) float64, numpy's elementwise arithmetic.
    fn mesh_triangles(&self, data: u64) -> PResult<Vec<f64>> {
        let lo_raw = self.bytes(data + 0x20, 16)?;
        let hi_raw = self.bytes(data + 0x30, 16)?;
        let lo: [f64; 3] = [0, 1, 2].map(|k| rd_f32(lo_raw, 4 * k) as f64);
        let hi: [f64; 3] = [0, 1, 2].map(|k| rd_f32(hi_raw, 4 * k) as f64);
        let (s_off, s_n) = self.array(data + 0x50, 0x60)?;
        let (p_off, p_n) = self.array(data + 0x60, 4)?;
        let (x_off, x_n) = self.array(data + 0x70, 2)?;
        let (v_off, v_n) = self.array(data + 0x80, 4)?;
        let (w_off, w_n) = self.array(data + 0x90, 8)?;
        if s_n == 0 || p_n == 0 {
            return Ok(Vec::new());
        }
        let prims = self.bytes(p_off, 4 * p_n)?;
        let packed = if v_n > 0 {
            self.bytes(v_off, 4 * v_n)?
        } else {
            &[][..]
        };
        let shared_index = if x_n > 0 {
            self.bytes(x_off, 2 * x_n)?
        } else {
            &[][..]
        };
        let mut shared: Vec<[f64; 3]> = Vec::new();
        if w_n > 0 {
            if !(lo.iter().chain(hi.iter()).all(|v| v.is_finite())) {
                return Err(PErr::Python("non-finite mesh bounds".into()));
            }
            let raw = self.bytes(w_off, 8 * w_n)?;
            let scale = [
                (hi[0] - lo[0]) / 2097151.0, // 0x1FFFFF
                (hi[1] - lo[1]) / 2097151.0,
                (hi[2] - lo[2]) / 4194303.0, // 0x3FFFFF
            ];
            shared.reserve(w_n as usize);
            for k in 0..w_n as usize {
                let v = u64::from_le_bytes(raw[8 * k..8 * k + 8].try_into().unwrap());
                let q = [
                    (v & 0x1F_FFFF) as f64,
                    ((v >> 21) & 0x1F_FFFF) as f64,
                    ((v >> 42) & 0x3F_FFFF) as f64,
                ];
                shared.push([
                    lo[0] + q[0] * scale[0],
                    lo[1] + q[1] * scale[1],
                    lo[2] + q[2] * scale[2],
                ]);
            }
        }
        let mut out = Vec::new();
        for i in 0..s_n {
            let o = s_off + i * 0x60;
            let codec_raw = self.bytes(o + 0x30, 24)?;
            self.need(o + 0x48, 12)?;
            let first_vertex = rd_u32(self.d, (o + 0x48) as usize) as u64;
            let shared_ref = rd_u32(self.d, (o + 0x4C) as usize) as u64;
            let prim_ref = rd_u32(self.d, (o + 0x50) as usize) as u64;
            let nn = self.bytes(o + 0x58, 2)?;
            let (n_packed, n_shared) = (nn[0] as u64, nn[1] as u64);
            let first_shared = shared_ref >> 8;
            let (n_prims, first_prim) = (prim_ref & 0xFF, prim_ref >> 8);
            if n_prims == 0 {
                continue;
            }
            if first_prim + n_prims > p_n
                || first_vertex + n_packed > v_n
                || first_shared + n_shared > x_n
            {
                return hk("compressed mesh section points outside its arrays");
            }
            let codec: [f64; 6] = [0, 1, 2, 3, 4, 5].map(|k| rd_f32(codec_raw, 4 * k) as f64);
            if !codec.iter().all(|v| v.is_finite()) {
                return Err(PErr::Python("non-finite mesh codec".into()));
            }
            let mut verts: Vec<[f64; 3]> = Vec::with_capacity((n_packed + n_shared) as usize);
            for k in 0..n_packed as usize {
                let pv = rd_u32(packed, 4 * (first_vertex as usize + k));
                let q = [
                    (pv & 0x7FF) as f64,
                    ((pv >> 11) & 0x7FF) as f64,
                    (pv >> 22) as f64,
                ];
                verts.push([
                    codec[0] + q[0] * codec[3],
                    codec[1] + q[1] * codec[4],
                    codec[2] + q[2] * codec[5],
                ]);
            }
            if n_shared > 0 {
                let idx: Vec<usize> = (0..n_shared as usize)
                    .map(|k| rd_u16(shared_index, 2 * (first_shared as usize + k)) as usize)
                    .collect();
                if *idx.iter().max().unwrap() as u64 >= w_n {
                    return hk("compressed mesh shared vertex index out of range");
                }
                verts.extend(idx.iter().map(|&j| shared[j]));
            }
            let p = &prims[4 * first_prim as usize..4 * (first_prim + n_prims) as usize];
            let nv = verts.len();
            let valid: Vec<&[u8]> = p
                .chunks_exact(4)
                .filter(|q| !(q[0] == 0xDE && q[1] == 0xAD && q[2] == 0xDE && q[3] == 0xAD))
                .filter(|q| (*q.iter().max().unwrap() as usize) < nv)
                .collect();
            if valid.is_empty() {
                continue;
            }
            // p[:, :3] for all, then (0, 2, 3) of the quads
            for q in &valid {
                for &k in &q[..3] {
                    out.extend_from_slice(&verts[k as usize]);
                }
            }
            for q in valid.iter().filter(|q| q[2] != q[3]) {
                for &k in &[q[0], q[2], q[3]] {
                    out.extend_from_slice(&verts[k as usize]);
                }
            }
        }
        Ok(out)
    }

    /// `Packfile.bodies`: per body (filter info, motion id, position and orientation (raw), events).
    fn bodies(&self) -> PResult<Vec<BodyRecord>> {
        let root = self
            .classes
            .iter()
            .filter(|(_, c)| c.as_str() == "hknpPhysicsSystemData")
            .map(|(&o, _)| o)
            .min();
        let root = match root {
            Some(r) => r,
            None => return hk("packfile has no hknpPhysicsSystemData"),
        };
        let (base, count) = self.array(root + 0x40, 0x60)?;
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let o = base + i * 0x60;
            let head = self.bytes(o + 0x0C, 12)?;
            let motion = rd_u32(head, 0);
            let filter_info = rd_u32(head, 8);
            let mut placement = self.bytes(o + 0x30, 12)?.to_vec();
            placement.extend_from_slice(self.bytes(o + 0x40, 16)?);
            let events = match self.glob.get(&o) {
                Some(&shape) => {
                    let mut ev = Events { b: Vec::new() };
                    self.shape(shape, &mut ev, 0)?;
                    Some(ev.b)
                }
                None => None,
            };
            out.push((filter_info, motion, placement, events));
        }
        Ok(out)
    }
}

/// `nifcollision.bodies_of` for one physics system block: Ok(record) or Err (Python decides).
fn system_record(block: &[u8]) -> Result<Vec<u8>, String> {
    let mut rec = Vec::new();
    let error = |rec: &mut Vec<u8>, msg: &str| {
        rec.extend_from_slice(&1u32.to_le_bytes());
        rec.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        rec.extend_from_slice(msg.as_bytes());
    };
    // hknp.physics_system_bytes
    if block.len() < 4 {
        error(&mut rec, "short bhkPhysicsSystem block");
        return Ok(rec);
    }
    let n = rd_u32(block, 0) as usize;
    if 4 + n > block.len() {
        error(&mut rec, "bhkPhysicsSystem byte array exceeds the block");
        return Ok(rec);
    }
    let parsed = Packfile::new(&block[4..4 + n]).and_then(|pf| pf.bodies());
    match parsed {
        Err(PErr::Hknp(msg)) => error(&mut rec, &msg),
        Err(PErr::Python(why)) => return Err(why),
        Ok(bodies) => {
            rec.extend_from_slice(&2u32.to_le_bytes());
            rec.extend_from_slice(&(bodies.len() as u32).to_le_bytes());
            for (filter_info, motion, placement, events) in bodies {
                rec.extend_from_slice(&filter_info.to_le_bytes());
                rec.extend_from_slice(&motion.to_le_bytes());
                rec.extend_from_slice(&placement);
                match events {
                    Some(e) => {
                        rec.push(1);
                        rec.extend_from_slice(&(e.len() as u32).to_le_bytes());
                        rec.extend_from_slice(&e);
                    }
                    None => rec.push(0),
                }
            }
        }
    }
    Ok(rec)
}

/// The record of one mesh (`collision_rust.py` reads it). Err: Python decides.
pub fn parse(d: &[u8]) -> Result<Vec<u8>, String> {
    let nif = split_blocks(d)?;
    let mut out = Vec::new();
    if nif.bsver < 130 || nif.bsver > 139 {
        out.extend_from_slice(&NOT_FO4.to_le_bytes());
        out.extend_from_slice(&nif.bsver.to_le_bytes());
        return Ok(out);
    }
    let count = nif.blocks.len();
    if !nif.types.iter().any(|t| *t == b"bhkNPCollisionObject") {
        out.extend_from_slice(&NO_COLLISION.to_le_bytes());
        return Ok(out);
    }
    // the walk (read_collision_model's loop)
    let mut visits: Vec<Visit> = Vec::new();
    let mut stack: Vec<(i64, i64, u32)> = roots(d, nif.end, count)
        .into_iter()
        .rev()
        .map(|r| (r, -1, 0))
        .collect();
    let mut seen = vec![false; count];
    let mut visited = 0usize;
    while visited < MAX_OBJECTS {
        let (index, parent, depth) = match stack.pop() {
            Some(e) => e,
            None => break,
        };
        if index < 0 || index as usize >= count || seen[index as usize] {
            continue;
        }
        let index = index as usize;
        seen[index] = true;
        visited += 1;
        let typ = nif.types[index];
        let is_node = NODE_TYPES.contains(&typ);
        if !is_node && !AV_TYPES.contains(&typ) {
            continue;
        }
        let av = match read_av(nif.blocks[index], is_node) {
            Some(a) => a,
            None => continue,
        };
        let mut body = None;
        if av.collision >= 0 {
            let c = av.collision as usize;
            if c < count && nif.types[c] == b"bhkNPCollisionObject" && nif.blocks[c].len() >= 14 {
                let b = nif.blocks[c];
                body = Some((rd_i32(b, 6), rd_u32(b, 10)));
            }
        }
        let id = visits.len() as i64;
        visits.push(Visit {
            parent,
            raw: av.raw,
            body,
        });
        if is_node && depth < MAX_DEPTH {
            for &child in av.children.iter().rev() {
                if child >= 0 {
                    stack.push((child as i64, id, depth + 1));
                }
            }
        }
    }
    // keep the visits that reach a body and their ancestors
    let mut needed: Vec<bool> = visits.iter().map(|v| v.body.is_some()).collect();
    for i in (0..visits.len()).rev() {
        if needed[i] && visits[i].parent >= 0 {
            needed[visits[i].parent as usize] = true;
        }
    }
    let mut new_id = vec![-1i64; visits.len()];
    let mut kept = 0i64;
    for (i, &n) in needed.iter().enumerate() {
        if n {
            new_id[i] = kept;
            kept += 1;
        }
    }
    out.extend_from_slice(&PARSED.to_le_bytes());
    out.extend_from_slice(&(kept as u32).to_le_bytes());
    let mut systems: Vec<i32> = Vec::new();
    for (i, v) in visits.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        let parent = if v.parent >= 0 {
            new_id[v.parent as usize]
        } else {
            -1
        };
        out.extend_from_slice(&(parent as i32).to_le_bytes());
        match v.body {
            Some((system, body)) => {
                out.push(1);
                out.extend_from_slice(&system.to_le_bytes());
                out.extend_from_slice(&body.to_le_bytes());
                if !systems.contains(&system) {
                    systems.push(system);
                }
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0i32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        out.extend_from_slice(&v.raw);
    }
    out.extend_from_slice(&(systems.len() as u32).to_le_bytes());
    for &s in &systems {
        out.extend_from_slice(&s.to_le_bytes());
        if s >= 0 && (s as usize) < count && nif.types[s as usize] == b"bhkPhysicsSystem" {
            out.extend_from_slice(&system_record(nif.blocks[s as usize])?);
        } else {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    Ok(out)
}
