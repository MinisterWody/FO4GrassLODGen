//! Plugin reads: `grassgen.read_load_order` and `placements.read_placement_data`.
//!
//! The Python twins stay the reference. This walks the same groups and records in the same way,
//! inflates compressed records with miniz_oxide (zlib's format; the bytes are the same), and folds
//! the plugins in load order exactly as the Python does, dict order included: a key assigned
//! again keeps its place, a key taken out and assigned again goes to the end.
//!
//! Strings go back as bytes (the Python decodes them and applies its own path rules). Anything
//! the Python would stop on (a record cut short, a damaged zlib stream) is an error here, and
//! the build then runs the Python, which stops the same way.
//!
//! The plugins are read on threads once the worldspace's form is known (every plugin's read
//! depends on it alone; it is found in the first plugin that has it), then folded in order.

use crate::par;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

const COMPRESSED: u32 = 0x0004_0000;
const DELETED: u32 = 0x0000_0020;
const FLT_MAX_LIMIT: f64 = 1e30;
const BASE_TYPES: [&[u8; 4]; 11] = [
    b"STAT", b"SCOL", b"MSTT", b"FURN", b"ACTI", b"CONT", b"DOOR", b"TERM", b"FLOR", b"TREE",
    b"PKIN",
];

pub type Res<T> = Result<T, String>;

// ----------------------------------------------------------------------------- helpers
/// A dict with Python's order: assignment keeps an existing key's place, removal frees it.
pub struct Ordered<K: Hash + Eq + Copy, V> {
    at: HashMap<K, usize>,
    items: Vec<Option<(K, V)>>,
}

impl<K: Hash + Eq + Copy, V> Ordered<K, V> {
    pub fn new() -> Self {
        Ordered {
            at: HashMap::new(),
            items: Vec::new(),
        }
    }
    pub fn set(&mut self, k: K, v: V) {
        match self.at.get(&k) {
            Some(&i) => self.items[i] = Some((k, v)),
            None => {
                self.at.insert(k, self.items.len());
                self.items.push(Some((k, v)));
            }
        }
    }
    pub fn pop(&mut self, k: &K) {
        if let Some(i) = self.at.remove(k) {
            self.items[i] = None;
        }
    }
    pub fn get(&self, k: &K) -> Option<&V> {
        self.at
            .get(k)
            .and_then(|&i| self.items[i].as_ref().map(|e| &e.1))
    }
    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        match self.at.get(k) {
            Some(&i) => self.items[i].as_mut().map(|e| &mut e.1),
            None => None,
        }
    }
    pub fn contains(&self, k: &K) -> bool {
        self.at.contains_key(k)
    }
    pub fn iter(&self) -> impl Iterator<Item = &(K, V)> {
        self.items.iter().flatten()
    }
    pub fn len(&self) -> usize {
        self.at.len()
    }
    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }
}

impl<K: Hash + Eq + Copy, V> Default for Ordered<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

fn u16_at(b: &[u8], o: usize) -> Res<u16> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| format!("cut short at {o}"))
}
fn u32_at(b: &[u8], o: usize) -> Res<u32> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| format!("cut short at {o}"))
}
fn i32_at(b: &[u8], o: usize) -> Res<i32> {
    u32_at(b, o).map(|v| v as i32)
}
fn f32_at(b: &[u8], o: usize) -> Res<f32> {
    u32_at(b, o).map(f32::from_bits)
}
fn i16_at(b: &[u8], o: usize) -> Res<i16> {
    u16_at(b, o).map(|v| v as i16)
}
/// Python's ``b[a:b]``: cut to what is there.
fn slice(b: &[u8], a: usize, e: usize) -> &[u8] {
    let n = b.len();
    &b[a.min(n)..e.min(n)]
}

/// ``grassgen._subrecords``: (type, data) in order; a data block past the end is cut short.
fn subrecords(data: &[u8]) -> Res<Vec<([u8; 4], &[u8])>> {
    let n = data.len();
    let mut out = Vec::new();
    let (mut off, mut big) = (0usize, None::<usize>);
    while off + 6 <= n {
        let typ = [data[off], data[off + 1], data[off + 2], data[off + 3]];
        let mut size = u16_at(data, off + 4)? as usize;
        off += 6;
        if &typ == b"XXXX" {
            big = Some(u32_at(data, off)? as usize);
            off += size;
            continue;
        }
        if let Some(b) = big.take() {
            size = b;
        }
        out.push((typ, slice(data, off, off + size)));
        off += size;
    }
    Ok(out)
}

/// A record's data: ``mm[pos + 24 : pos + 24 + size]``, inflated when compressed (after the
/// 4-byte size, as zlib.decompress(raw[4:])).
fn data_of(mm: &[u8], pos: usize, size: usize, flags: u32) -> Res<std::borrow::Cow<'_, [u8]>> {
    let raw = slice(mm, pos + 24, pos + 24 + size);
    if flags & COMPRESSED != 0 {
        let body = slice(raw, 4, raw.len());
        match miniz_oxide::inflate::decompress_to_vec_zlib(body) {
            Ok(v) => Ok(std::borrow::Cow::Owned(v)),
            Err(e) => Err(format!("zlib error in the record at {pos}: {:?}", e.status)),
        }
    } else {
        Ok(std::borrow::Cow::Borrowed(raw))
    }
}

/// ``grassgen.remap``: a file form ID to the runtime one. ``table``: (light, index) per MAST, then
/// the plugin itself.
#[inline]
fn remap(fid: u32, table: &[(bool, u32)]) -> u64 {
    let hi = (fid >> 24) as usize;
    let (light, idx) = if hi < table.len() {
        table[hi]
    } else {
        table[table.len() - 1]
    };
    if light {
        0xFE00_0000u64 | ((idx as u64) << 12) | (fid & 0xFFF) as u64
    } else {
        ((idx as u64) << 24) | (fid & 0x00FF_FFFF) as u64
    }
}

fn rstrip_nul(b: &[u8]) -> &[u8] {
    let mut e = b.len();
    while e > 0 && b[e - 1] == 0 {
        e -= 1;
    }
    &b[..e]
}

fn before_nul(b: &[u8]) -> &[u8] {
    match b.iter().position(|&c| c == 0) {
        Some(i) => &b[..i],
        None => b,
    }
}

pub struct Plugin {
    pub path: String,
    pub table: Vec<(bool, u32)>,
}

fn read_file(path: &str) -> Res<Vec<u8>> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

// ----------------------------------------------------------------------------- generation
pub struct Grass {
    pub model: Vec<u8>,
    pub data: Vec<u8>, // the 29 bytes of DATA the Python unpacks
}

#[derive(Clone)]
pub struct Land {
    pub plugin: u32,
    pub offset: u64,
    pub size: u32,
    pub flags: u32,
}

#[derive(Clone)]
pub struct Cell {
    pub fid: u64,
    pub water: Option<f32>,
    pub land: Option<Land>,
    pub textures: Vec<u64>, // a set: in the order found, without repeats
}

#[derive(Default)]
pub struct Generation {
    pub grass: Ordered<u64, Grass>,
    pub ltex: Ordered<u64, Vec<u64>>,
    pub world_id: Option<u64>,
    pub default_water: f64,
    pub cells: Ordered<(i32, i32), Cell>,
}

/// What one plugin does to the state, in its order.
enum GenOp {
    Grass(u64, Option<Grass>),
    Ltex(u64, Vec<u64>),
    World(u64, bool, Option<f32>), // form, whether its EDID is the worldspace's, DNAM water
    Cell(Option<((i32, i32), u64, Option<f32>)>), // None: no cell (deleted, no XCLC, world unknown)
    Land(Option<(Land, Vec<u64>)>), // None: deleted
    CellAt(usize, u64),            // a CELL whose data is read below (job, form)
    LandAt(usize, Land),           // a LAND whose data is read below
    GroupStart,                    // `cell = None` at every top group
}

fn set_of(v: Vec<u64>) -> Vec<u64> {
    let mut seen = HashSet::new();
    v.into_iter().filter(|x| seen.insert(*x)).collect()
}

/// What a CELL record says (XCLC and XCLW), or what a LAND record's textures are.
enum Read {
    Cell(Option<((i32, i32), Option<f32>)>),
    Land(Vec<u64>),
}

fn read_cell(mm: &[u8], pos: usize, size: usize, flags: u32) -> Res<Read> {
    let data = data_of(mm, pos, size, flags)?;
    let (mut xy, mut water) = (None, None);
    for (t, d) in subrecords(&data)? {
        if &t == b"XCLC" && d.len() >= 8 {
            xy = Some((i32_at(d, 0)?, i32_at(d, 4)?));
        } else if &t == b"XCLW" && d.len() >= 4 {
            water = Some(f32_at(d, 0)?);
        }
    }
    Ok(Read::Cell(xy.map(|xy| {
        (xy, water.filter(|&w| (w as f64) < FLT_MAX_LIMIT))
    })))
}

fn read_land(mm: &[u8], pos: usize, size: usize, flags: u32, table: &[(bool, u32)]) -> Res<Read> {
    let data = data_of(mm, pos, size, flags)?;
    let mut tex = Vec::new();
    for (t, d) in subrecords(&data)? {
        if (&t == b"BTXT" || &t == b"ATXT") && d.len() >= 4 {
            tex.push(remap(u32_at(d, 0)?, table));
        }
    }
    Ok(Read::Land(set_of(tex)))
}

fn gen_plugin(
    mm: &[u8],
    index: u32,
    table: &[(bool, u32)],
    world: &[u8],
    world_id: Option<u64>,
    threads: usize,
) -> Res<(Vec<GenOp>, Option<u64>)> {
    let (ops, jobs, world_id) = gen_walk(mm, index, table, world, world_id)?;
    // The CELL and LAND records (inflating the land is most of the work), on threads.
    let pieces = (threads * 4).max(1).min(jobs.len().max(1));
    let read: Vec<Res<Vec<Read>>> = par::items(pieces, threads, |p| {
        let (a, b) = (p * jobs.len() / pieces, (p + 1) * jobs.len() / pieces);
        let mut out = Vec::with_capacity(b - a);
        for &(pos, size, flags) in &jobs[a..b] {
            let is_land = &mm[pos..pos + 4] == b"LAND";
            out.push(if is_land {
                read_land(mm, pos, size, flags, table)?
            } else {
                read_cell(mm, pos, size, flags)?
            });
        }
        Ok(out)
    });
    let mut got: Vec<Option<Read>> = Vec::with_capacity(jobs.len());
    for r in read {
        got.extend(r?.into_iter().map(Some));
    }
    let ops = ops
        .into_iter()
        .map(|op| match op {
            GenOp::CellAt(i, fid) => match got[i].take() {
                Some(Read::Cell(Some((xy, w)))) => GenOp::Cell(Some((xy, fid, w))),
                _ => GenOp::Cell(None),
            },
            GenOp::LandAt(i, land) => match got[i].take() {
                Some(Read::Land(tex)) => GenOp::Land(Some((land, tex))),
                _ => GenOp::Land(None),
            },
            op => op,
        })
        .collect();
    Ok((ops, world_id))
}

type Job = (usize, usize, u32);

fn gen_walk(
    mm: &[u8],
    index: u32,
    table: &[(bool, u32)],
    world: &[u8],
    world_id: Option<u64>,
) -> Res<(Vec<GenOp>, Vec<Job>, Option<u64>)> {
    let n = mm.len();
    let mut ops = Vec::new();
    let mut jobs: Vec<Job> = Vec::new();
    let mut world_id = world_id;
    if n == 0 {
        return Ok((ops, jobs, world_id));
    }
    let mut off = 24 + u32_at(mm, 4)? as usize;
    while off + 24 <= n {
        let gsize = u32_at(mm, off + 4)? as usize;
        let label = &mm[off + 8..off + 12];
        let end = off + gsize;
        if &mm[off..off + 4] != b"GRUP" || gsize < 24 {
            break;
        }
        if label == b"GRAS" || label == b"LTEX" || label == b"WRLD" {
            let mut pos = off + 24;
            ops.push(GenOp::GroupStart);
            while pos < end {
                if pos + 16 > n {
                    return Err(format!("cut short at {pos}"));
                }
                let rt = &mm[pos..pos + 4];
                if rt == b"GRUP" {
                    let gs = u32_at(mm, pos + 4)? as usize;
                    let glabel = u32_at(mm, pos + 8)?;
                    let gtype = i32_at(mm, pos + 12)?;
                    if (gtype == 1 && world_id.is_some() && Some(remap(glabel, table)) != world_id)
                        || gtype == 8
                    {
                        if gs == 0 {
                            return Err(format!("empty group at {pos}"));
                        }
                        pos += gs;
                        continue;
                    }
                    pos += 24;
                    continue;
                }
                let size = u32_at(mm, pos + 4)? as usize;
                let flags = u32_at(mm, pos + 8)?;
                let fid = remap(u32_at(mm, pos + 12)?, table);
                match rt {
                    b"GRAS" => {
                        let g = if flags & DELETED != 0 {
                            None
                        } else {
                            let data = data_of(mm, pos, size, flags)?;
                            let (mut model, mut d) = (None, None);
                            for (t, s) in subrecords(&data)? {
                                if &t == b"MODL" {
                                    model = Some(rstrip_nul(s).to_vec());
                                } else if &t == b"DATA" {
                                    d = Some(s.to_vec());
                                }
                            }
                            match (model, d) {
                                (Some(m), Some(d)) if d.len() >= 29 => Some(Grass {
                                    model: m,
                                    data: d[..29].to_vec(),
                                }),
                                _ => None,
                            }
                        };
                        ops.push(GenOp::Grass(fid, g));
                    }
                    b"LTEX" => {
                        let mut lst = Vec::new();
                        if flags & DELETED == 0 {
                            let data = data_of(mm, pos, size, flags)?;
                            for (t, d) in subrecords(&data)? {
                                if &t == b"GNAM" {
                                    for k in 0..d.len() / 4 {
                                        lst.push(remap(u32_at(d, 4 * k)?, table));
                                    }
                                }
                            }
                        }
                        ops.push(GenOp::Ltex(fid, lst));
                    }
                    b"WRLD" => {
                        let data = data_of(mm, pos, size, flags)?;
                        let (mut edid, mut dnam) = (None, None);
                        for (t, d) in subrecords(&data)? {
                            if &t == b"EDID" {
                                edid = Some(rstrip_nul(d).to_vec());
                            } else if &t == b"DNAM" && d.len() >= 8 {
                                dnam = Some(f32_at(d, 4)?);
                            }
                        }
                        let named = edid.as_deref() == Some(world);
                        if world_id.is_none() && named {
                            world_id = Some(fid);
                        }
                        ops.push(GenOp::World(fid, named, dnam));
                    }
                    b"CELL" => {
                        if world_id.is_some() && flags & DELETED == 0 {
                            jobs.push((pos, size, flags));
                            ops.push(GenOp::CellAt(jobs.len() - 1, fid));
                        } else {
                            ops.push(GenOp::Cell(None));
                        }
                    }
                    b"LAND" => {
                        // (read below whether or not a cell is current: the fold leaves it alone
                        // without one, as the Python does not read it then)
                        if flags & DELETED != 0 {
                            ops.push(GenOp::Land(None));
                        } else {
                            jobs.push((pos, size, flags));
                            ops.push(GenOp::LandAt(
                                jobs.len() - 1,
                                Land {
                                    plugin: index,
                                    offset: pos as u64,
                                    size: size as u32,
                                    flags,
                                },
                            ));
                        }
                    }
                    _ => {}
                }
                pos += 24 + size;
            }
        }
        off = end;
    }
    Ok((ops, jobs, world_id))
}

fn gen_fold(st: &mut Generation, ops: Vec<GenOp>) {
    let mut cell: Option<(i32, i32)> = None;
    for op in ops {
        match op {
            GenOp::GroupStart => cell = None,
            GenOp::Grass(fid, Some(g)) => st.grass.set(fid, g),
            GenOp::Grass(fid, None) => st.grass.pop(&fid),
            GenOp::Ltex(fid, l) => st.ltex.set(fid, l),
            GenOp::World(fid, named, dnam) => {
                if st.world_id.is_none() && named {
                    st.world_id = Some(fid);
                }
                if Some(fid) == st.world_id {
                    if let Some(w) = dnam {
                        st.default_water = w as f64;
                    }
                }
                cell = None;
            }
            GenOp::CellAt(..) | GenOp::LandAt(..) => {} // (replaced by gen_plugin)
            GenOp::Cell(None) => cell = None,
            GenOp::Cell(Some((xy, fid, water))) => {
                let (land, textures) = match st.cells.get(&xy) {
                    Some(prev) => (prev.land.clone(), prev.textures.clone()),
                    None => (None, Vec::new()),
                };
                st.cells.set(
                    xy,
                    Cell {
                        fid,
                        water,
                        land,
                        textures,
                    },
                );
                cell = Some(xy);
            }
            GenOp::Land(l) => {
                if let Some(xy) = cell {
                    if let Some(c) = st.cells.get_mut(&xy) {
                        match l {
                            None => {
                                c.land = None;
                                c.textures = Vec::new();
                            }
                            Some((land, tex)) => {
                                c.land = Some(land);
                                c.textures = tex;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// ``read_load_order`` without the headers (the Python reads those): every plugin's GRAS, LTEX,
/// WRLD, exterior CELL and LAND records, later plugins winning.
pub fn generation(plugins: &[Plugin], world: &[u8], threads: usize) -> Res<Generation> {
    let mut st = Generation::default();
    let mut k = 0;
    // In order until the worldspace is known: each read depends on it.
    while k < plugins.len() && st.world_id.is_none() {
        let mm = read_file(&plugins[k].path)?;
        let (ops, _) = gen_plugin(
            &mm,
            k as u32,
            &plugins[k].table,
            world,
            st.world_id,
            threads,
        )?;
        gen_fold(&mut st, ops);
        k += 1;
    }
    let world_id = st.world_id;
    let rest: Vec<Res<Vec<GenOp>>> = par::items(plugins.len() - k, threads, |i| {
        let p = &plugins[k + i];
        let mm = read_file(&p.path)?;
        gen_plugin(&mm, (k + i) as u32, &p.table, world, world_id, 1).map(|r| r.0)
    });
    for ops in rest {
        gen_fold(&mut st, ops?);
    }
    Ok(st)
}

pub fn generation_blob(st: &Generation) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"FGEN");
    b.push(st.world_id.is_some() as u8);
    b.extend_from_slice(&st.world_id.unwrap_or(0).to_le_bytes());
    b.extend_from_slice(&st.default_water.to_le_bytes());
    b.extend_from_slice(&(st.grass.len() as u32).to_le_bytes());
    for (fid, g) in st.grass.iter() {
        b.extend_from_slice(&fid.to_le_bytes());
        b.extend_from_slice(&(g.model.len() as u32).to_le_bytes());
        b.extend_from_slice(&g.model);
        b.extend_from_slice(&g.data);
    }
    b.extend_from_slice(&(st.ltex.len() as u32).to_le_bytes());
    for (fid, l) in st.ltex.iter() {
        b.extend_from_slice(&fid.to_le_bytes());
        b.extend_from_slice(&(l.len() as u32).to_le_bytes());
        for v in l {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    b.extend_from_slice(&(st.cells.len() as u32).to_le_bytes());
    for ((x, y), c) in st.cells.iter() {
        b.extend_from_slice(&x.to_le_bytes());
        b.extend_from_slice(&y.to_le_bytes());
        b.extend_from_slice(&c.fid.to_le_bytes());
        b.push(c.water.is_some() as u8);
        b.extend_from_slice(&c.water.unwrap_or(0.0).to_le_bytes());
        match &c.land {
            Some(l) => {
                b.push(1);
                b.extend_from_slice(&l.plugin.to_le_bytes());
                b.extend_from_slice(&l.offset.to_le_bytes());
                b.extend_from_slice(&l.size.to_le_bytes());
                b.extend_from_slice(&l.flags.to_le_bytes());
            }
            None => {
                b.push(0);
                b.extend_from_slice(&[0u8; 20]);
            }
        }
        b.extend_from_slice(&(c.textures.len() as u32).to_le_bytes());
        for t in &c.textures {
            b.extend_from_slice(&t.to_le_bytes());
        }
    }
    b
}

// ----------------------------------------------------------------------------- placements
pub struct Base {
    pub record: [u8; 4],
    pub models: Vec<Vec<u8>>, // every MODL, cut at the first NUL (the Python keeps the first usable one)
    pub bounds: Option<[i16; 6]>,
    pub parts: Vec<(u64, Vec<f32>)>, // SCOL: part base, rows x 7
    pub cell: u64,
}

#[derive(Clone, Copy)]
pub struct Ref {
    pub base: u64,
    pub pos: [f32; 6],
    pub scale: f32,
    pub flags: u32,
    pub parent: u64,
    pub pflags: u8,
}

#[derive(Default)]
pub struct Placements {
    pub world_id: Option<u64>,
    pub bases: Ordered<u64, Base>,
    pub refs: Ordered<u64, Ref>,
    pub packin: Ordered<u64, Ordered<u64, Ref>>,
    pub deleted: Ordered<u64, ()>,
    pub grass_bounds: Ordered<u64, [i16; 6]>,
    pub grass_models: Ordered<u64, Vec<u8>>,
}

enum PlaceOp {
    Base(u64, Option<Base>),
    Grass(u64, Option<[i16; 6]>, Option<Vec<u8>>), // bounds (the last OBND), the last MODL
    World(u64),
    Ref(Option<u64>, u64, Option<Ref>, bool), // pack-in cell (None: the worldspace), form, ref, deleted
    PackinCell(u64),                          // setdefault
}

fn ref_of(data: &[u8], flags: u32, table: &[(bool, u32)]) -> Res<Option<Ref>> {
    let (mut base, mut parent, mut pflags, mut scale, mut pos) = (0u64, 0u64, 0u8, 1.0f32, None);
    for (t, d) in subrecords(data)? {
        if &t == b"NAME" && d.len() >= 4 {
            base = remap(u32_at(d, 0)?, table);
        } else if &t == b"DATA" && d.len() >= 24 {
            let mut p = [0f32; 6];
            for (k, v) in p.iter_mut().enumerate() {
                *v = f32_at(d, 4 * k)?;
            }
            pos = Some(p);
        } else if &t == b"XSCL" && d.len() >= 4 {
            scale = f32_at(d, 0)?;
        } else if &t == b"XESP" && d.len() >= 5 {
            parent = remap(u32_at(d, 0)?, table);
            pflags = d[4];
        }
    }
    match pos {
        Some(pos) if base != 0 => Ok(Some(Ref {
            base,
            pos,
            scale,
            flags,
            parent,
            pflags,
        })),
        _ => Ok(None),
    }
}

fn base_of(rt: &[u8], data: &[u8], table: &[(bool, u32)]) -> Res<Base> {
    let mut b = Base {
        record: [rt[0], rt[1], rt[2], rt[3]],
        models: Vec::new(),
        bounds: None,
        parts: Vec::new(),
        cell: 0,
    };
    let mut part: Option<u64> = None;
    for (t, d) in subrecords(data)? {
        // (the Python takes a MODL only while it has no model; which MODL that is depends on
        // its path rules, so every MODL goes back and the Python picks)
        if &t == b"MODL" {
            b.models.push(before_nul(d).to_vec());
            continue;
        }
        if &t == b"OBND" && d.len() >= 12 {
            let mut o = [0i16; 6];
            for (k, v) in o.iter_mut().enumerate() {
                *v = i16_at(d, 2 * k)?;
            }
            b.bounds = Some(o);
        } else if rt == b"SCOL" {
            if &t == b"ONAM" && d.len() >= 4 {
                part = Some(remap(u32_at(d, 0)?, table));
            } else if &t == b"DATA" {
                if let Some(p) = part.take() {
                    let n = d.len() / 28;
                    if n > 0 {
                        let mut rows = Vec::with_capacity(n * 7);
                        for k in 0..n * 7 {
                            rows.push(f32_at(d, 4 * k)?);
                        }
                        b.parts.push((p, rows));
                    }
                }
            }
        } else if rt == b"PKIN" && &t == b"CNAM" && d.len() >= 4 {
            b.cell = remap(u32_at(d, 0)?, table);
        }
    }
    Ok(b)
}

/// The REFR records of a cell-children group (``placements.refs_of``).
fn refs_of(
    mm: &[u8],
    mut pos: usize,
    end: usize,
    table: &[(bool, u32)],
    cell: Option<u64>,
    ops: &mut Vec<PlaceOp>,
) -> Res<()> {
    while pos + 24 <= end {
        if &mm[pos..pos + 4] == b"GRUP" {
            pos += 24;
            continue;
        }
        let size = u32_at(mm, pos + 4)? as usize;
        let flags = u32_at(mm, pos + 8)?;
        let fid = u32_at(mm, pos + 12)?;
        if &mm[pos..pos + 4] == b"REFR" {
            let fid = remap(fid, table);
            let r = if flags & DELETED != 0 {
                None
            } else {
                ref_of(&data_of(mm, pos, size, flags)?, flags, table)?
            };
            ops.push(PlaceOp::Ref(cell, fid, r, flags & DELETED != 0));
        }
        pos += 24 + size;
    }
    Ok(())
}

fn place_plugin(
    mm: &[u8],
    table: &[(bool, u32)],
    world: &[u8],
    world_id: Option<u64>,
    packin: Option<&HashSet<u64>>,
) -> Res<(Vec<PlaceOp>, Option<u64>)> {
    let n = mm.len();
    let mut ops = Vec::new();
    let mut world_id = world_id;
    if n < 24 {
        return Ok((ops, world_id));
    }
    let mut off = 24 + u32_at(mm, 4)? as usize;
    while off + 24 <= n {
        if &mm[off..off + 4] != b"GRUP" {
            break;
        }
        let gsize = u32_at(mm, off + 4)? as usize;
        if gsize < 24 {
            break;
        }
        let label = &mm[off + 8..off + 12];
        let end = (off + gsize).min(n);
        if packin.is_none() && BASE_TYPES.iter().any(|t| &t[..] == label) {
            let mut pos = off + 24;
            while pos + 24 <= end {
                let rt = &mm[pos..pos + 4];
                if rt == b"GRUP" {
                    pos += 24;
                    continue;
                }
                let size = u32_at(mm, pos + 4)? as usize;
                let flags = u32_at(mm, pos + 8)?;
                let fid = remap(u32_at(mm, pos + 12)?, table);
                if flags & DELETED != 0 {
                    ops.push(PlaceOp::Base(fid, None));
                } else {
                    ops.push(PlaceOp::Base(
                        fid,
                        Some(base_of(rt, &data_of(mm, pos, size, flags)?, table)?),
                    ));
                }
                pos += 24 + size;
            }
        } else if packin.is_none() && label == b"GRAS" {
            let mut pos = off + 24;
            while pos + 24 <= end {
                if &mm[pos..pos + 4] == b"GRUP" {
                    pos += 24;
                    continue;
                }
                let size = u32_at(mm, pos + 4)? as usize;
                let flags = u32_at(mm, pos + 8)?;
                let fid = remap(u32_at(mm, pos + 12)?, table);
                let (mut bounds, mut model) = (None, None);
                if flags & DELETED == 0 {
                    for (t, d) in subrecords(&data_of(mm, pos, size, flags)?)? {
                        if &t == b"OBND" && d.len() >= 12 {
                            let mut o = [0i16; 6];
                            for (k, v) in o.iter_mut().enumerate() {
                                *v = i16_at(d, 2 * k)?;
                            }
                            bounds = Some(o);
                        } else if &t == b"MODL" {
                            model = Some(before_nul(d).to_vec());
                        }
                    }
                }
                ops.push(PlaceOp::Grass(fid, bounds, model));
                pos += 24 + size;
            }
        } else if packin.is_none() && label == b"WRLD" {
            let mut pos = off + 24;
            while pos + 24 <= end {
                let rt = &mm[pos..pos + 4];
                if rt == b"GRUP" {
                    let gs = u32_at(mm, pos + 4)? as usize;
                    let glabel = u32_at(mm, pos + 8)?;
                    let gtype = i32_at(mm, pos + 12)?;
                    if gtype == 1 && (world_id.is_none() || Some(remap(glabel, table)) != world_id)
                    {
                        pos += gs.max(24);
                    } else if gtype == 6 {
                        refs_of(mm, pos + 24, (pos + gs).min(end), table, None, &mut ops)?;
                        pos += gs.max(24);
                    } else {
                        pos += 24;
                    }
                    continue;
                }
                let size = u32_at(mm, pos + 4)? as usize;
                let flags = u32_at(mm, pos + 8)?;
                let fid = u32_at(mm, pos + 12)?;
                if rt == b"WRLD" && world_id.is_none() {
                    for (t, d) in subrecords(&data_of(mm, pos, size, flags)?)? {
                        if &t == b"EDID" {
                            if lower(rstrip_nul(d)) == lower(world) {
                                world_id = Some(remap(fid, table));
                                ops.push(PlaceOp::World(remap(fid, table)));
                            }
                            break;
                        }
                    }
                }
                pos += 24 + size;
            }
        } else if let Some(cells) = packin {
            if label == b"CELL" {
                let mut pos = off + 24;
                while pos + 24 <= end {
                    if &mm[pos..pos + 4] == b"GRUP" {
                        let gs = u32_at(mm, pos + 4)? as usize;
                        let glabel = u32_at(mm, pos + 8)?;
                        let gtype = i32_at(mm, pos + 12)?;
                        if gtype == 6 {
                            let cell = remap(glabel, table);
                            if cells.contains(&cell) {
                                ops.push(PlaceOp::PackinCell(cell));
                                refs_of(
                                    mm,
                                    pos + 24,
                                    (pos + gs).min(end),
                                    table,
                                    Some(cell),
                                    &mut ops,
                                )?;
                            }
                            pos += gs.max(24);
                        } else {
                            pos += 24;
                        }
                        continue;
                    }
                    pos += 24 + u32_at(mm, pos + 4)? as usize;
                }
            }
        }
        off = end;
    }
    Ok((ops, world_id))
}

/// Python's ``str.lower()`` of latin-1 text compared with another: the bytes the Python would
/// compare, lowered the same way (latin-1 letters included).
fn lower(b: &[u8]) -> Vec<char> {
    b.iter()
        .flat_map(|&c| char::from(c).to_lowercase())
        .collect()
}

fn place_fold(st: &mut Placements, ops: Vec<PlaceOp>) {
    for op in ops {
        match op {
            PlaceOp::Base(fid, Some(b)) => st.bases.set(fid, b),
            PlaceOp::Base(fid, None) => st.bases.pop(&fid),
            PlaceOp::Grass(fid, bounds, model) => {
                // (taken out, then assigned as the subrecords come: each dict gets the form at its end)
                st.grass_bounds.pop(&fid);
                st.grass_models.pop(&fid);
                if let Some(b) = bounds {
                    st.grass_bounds.set(fid, b);
                }
                if let Some(m) = model {
                    st.grass_models.set(fid, m);
                }
            }
            PlaceOp::World(w) => {
                if st.world_id.is_none() {
                    st.world_id = Some(w);
                }
            }
            PlaceOp::PackinCell(c) => {
                if !st.packin.contains(&c) {
                    st.packin.set(c, Ordered::new());
                }
            }
            PlaceOp::Ref(cell, fid, r, deleted) => {
                let into = match cell {
                    None => &mut st.refs,
                    Some(c) => st.packin.get_mut(&c).expect("pack-in cell set first"),
                };
                match r {
                    None => {
                        into.pop(&fid);
                        if deleted {
                            st.deleted.set(fid, ());
                        }
                    }
                    Some(r) => {
                        into.set(fid, r);
                        st.deleted.pop(&fid);
                    }
                }
            }
        }
    }
}

fn place_pass(
    st: &mut Placements,
    plugins: &[Plugin],
    world: &[u8],
    threads: usize,
    packin: Option<&HashSet<u64>>,
) -> Res<()> {
    let mut k = 0;
    if packin.is_none() {
        while k < plugins.len() && st.world_id.is_none() {
            let mm = read_file(&plugins[k].path)?;
            let (ops, _) = place_plugin(&mm, &plugins[k].table, world, st.world_id, None)?;
            place_fold(st, ops);
            k += 1;
        }
    }
    let world_id = st.world_id;
    let rest: Vec<Res<Vec<PlaceOp>>> = par::items(plugins.len() - k, threads, |i| {
        let p = &plugins[k + i];
        let mm = read_file(&p.path)?;
        place_plugin(&mm, &p.table, world, world_id, packin).map(|r| r.0)
    });
    for ops in rest {
        place_fold(st, ops?);
    }
    Ok(())
}

/// ``read_placement_data`` without the headers: base objects, the worldspace's references and
/// the references of the pack-in cells that are placed, later plugins winning.
pub fn placements(plugins: &[Plugin], world: &[u8], threads: usize) -> Res<Placements> {
    let mut st = Placements::default();
    place_pass(&mut st, plugins, world, threads, None)?;
    let placed: HashSet<u64> = st.refs.iter().map(|(_, r)| r.base).collect();
    let cells: HashSet<u64> = st
        .bases
        .iter()
        .filter(|(fid, b)| &b.record == b"PKIN" && b.cell != 0 && placed.contains(fid))
        .map(|(_, b)| b.cell)
        .collect();
    if !cells.is_empty() {
        place_pass(&mut st, plugins, world, threads, Some(&cells))?;
    }
    Ok(st)
}

fn put_ref(b: &mut Vec<u8>, fid: u64, r: &Ref) {
    b.extend_from_slice(&fid.to_le_bytes());
    b.extend_from_slice(&r.base.to_le_bytes());
    for v in r.pos {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&r.scale.to_le_bytes());
    b.extend_from_slice(&r.flags.to_le_bytes());
    b.extend_from_slice(&r.parent.to_le_bytes());
    b.push(r.pflags);
    b.extend_from_slice(&[0u8; 3]);
}

pub fn placements_blob(st: &Placements) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"FPLC");
    b.push(st.world_id.is_some() as u8);
    b.extend_from_slice(&st.world_id.unwrap_or(0).to_le_bytes());
    b.extend_from_slice(&(st.bases.len() as u32).to_le_bytes());
    for (fid, base) in st.bases.iter() {
        b.extend_from_slice(&fid.to_le_bytes());
        b.extend_from_slice(&base.record);
        b.extend_from_slice(&(base.models.len() as u32).to_le_bytes());
        for m in &base.models {
            b.extend_from_slice(&(m.len() as u32).to_le_bytes());
            b.extend_from_slice(m);
        }
        b.push(base.bounds.is_some() as u8);
        for v in base.bounds.unwrap_or([0; 6]) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&(base.parts.len() as u32).to_le_bytes());
        for (p, rows) in &base.parts {
            b.extend_from_slice(&p.to_le_bytes());
            b.extend_from_slice(&((rows.len() / 7) as u32).to_le_bytes());
            for v in rows {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        b.extend_from_slice(&base.cell.to_le_bytes());
    }
    b.extend_from_slice(&(st.refs.len() as u32).to_le_bytes());
    for (fid, r) in st.refs.iter() {
        put_ref(&mut b, *fid, r);
    }
    b.extend_from_slice(&(st.packin.len() as u32).to_le_bytes());
    for (cell, refs) in st.packin.iter() {
        b.extend_from_slice(&cell.to_le_bytes());
        b.extend_from_slice(&(refs.len() as u32).to_le_bytes());
        for (fid, r) in refs.iter() {
            put_ref(&mut b, *fid, r);
        }
    }
    b.extend_from_slice(&(st.deleted.len() as u32).to_le_bytes());
    for (fid, _) in st.deleted.iter() {
        b.extend_from_slice(&fid.to_le_bytes());
    }
    b.extend_from_slice(&(st.grass_bounds.len() as u32).to_le_bytes());
    for (fid, o) in st.grass_bounds.iter() {
        b.extend_from_slice(&fid.to_le_bytes());
        for v in o {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    b.extend_from_slice(&(st.grass_models.len() as u32).to_le_bytes());
    for (fid, m) in st.grass_models.iter() {
        b.extend_from_slice(&fid.to_le_bytes());
        b.extend_from_slice(&(m.len() as u32).to_le_bytes());
        b.extend_from_slice(m);
    }
    b
}

// ----------------------------------------------------------------------------- the request
pub struct Request {
    pub kind: u32,
    pub threads: usize,
    pub world: Vec<u8>,
    pub plugins: Vec<Plugin>,
}

/// The request ``rust.py`` packs: threads, world name, then per plugin its path (UTF-8)
/// and its table ((light, index) per MAST, then itself).
pub fn parse_request(kind: u32, b: &[u8]) -> Res<Request> {
    let mut at = 0usize;
    let u32n = |at: &mut usize| -> Res<u32> {
        let v = u32_at(b, *at)?;
        *at += 4;
        Ok(v)
    };
    let threads = u32n(&mut at)? as usize;
    let wl = u32n(&mut at)? as usize;
    let world = b.get(at..at + wl).ok_or("request cut short")?.to_vec();
    at += wl;
    let np = u32n(&mut at)? as usize;
    let mut plugins = Vec::with_capacity(np);
    for _ in 0..np {
        let pl = u32n(&mut at)? as usize;
        let path = String::from_utf8(b.get(at..at + pl).ok_or("request cut short")?.to_vec())
            .map_err(|e| e.to_string())?;
        at += pl;
        let nt = u32n(&mut at)? as usize;
        let mut table = Vec::with_capacity(nt);
        for _ in 0..nt {
            let light = *b.get(at).ok_or("request cut short")? != 0;
            at += 1;
            table.push((light, u32n(&mut at)?));
        }
        if table.is_empty() {
            return Err("a plugin without a table".into());
        }
        plugins.push(Plugin { path, table });
    }
    Ok(Request {
        kind,
        threads,
        world,
        plugins,
    })
}

pub fn run(req: &Request) -> Res<Vec<u8>> {
    match req.kind {
        0 => generation(&req.plugins, &req.world, req.threads).map(|s| generation_blob(&s)),
        1 => placements(&req.plugins, &req.world, req.threads).map(|s| placements_blob(&s)),
        k => Err(format!("unknown plugin read {k}")),
    }
}
