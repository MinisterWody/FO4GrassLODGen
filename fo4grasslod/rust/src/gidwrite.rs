//! LOD density's write of the LOD's copy of the grass cache: `thinning.thin_cache`'s `write`
//! of every file, on threads (0.2.9.74). In Python it held the GIL for most of each file
//! (`gid.read_gid_raw`, `gid.filter_block` per block, `gid.encode_gid_raw`), which slowed the
//! main thread's asset staging it runs alongside; called through ctypes, this runs without it.
//!
//! Exactness:
//! - A file whose blades all stay is written as it is (Python copies it).
//! - Otherwise every group header, and every block that keeps all its blades (or has none), is
//!   written as read; a block that keeps none is left out; one that keeps some gets
//!   `gid._block_header`'s bounds: the kept blades' float16 x, y and z as float32, plus the
//!   block origin in float32 for x and y; their float32 minimum and maximum, as float64 -30 and
//!   +30; the centre `(hi - lo) * 0.5 + lo` and the half size `hi - c` in float64, stored as
//!   float32.
//! - What Python would not write back bit for bit this way is left to Python: a NaN wave period
//!   (Python's float round trip of it is the platform's), and a NaN or infinite position among a
//!   rewritten block's kept blades (numpy's minimum and maximum of those are its own). So is a
//!   file Python would reject (it then says why), and a mask that is not the file's blades.

use crate::gidread::f16_to_f64;
use crate::proxy::{cell_coordinates, trunc_div, Res};
use std::path::Path;

const CELL_SIZE: f64 = 4096.0;
const BLOCK_CELLS: i64 = 12;
const BOUND_PAD: f64 = 30.0;
/// An item's mask start for "the file as it is".
pub const AS_IT_IS: u64 = u64::MAX;

pub struct Item {
    pub src: String,
    pub dst: String,
    /// (start, blades) in the masks, or None: the file as it is
    pub mask: Option<(usize, usize)>,
}

pub struct Request {
    pub threads: usize,
    pub items: Vec<Item>,
}

fn take<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Res<&'a [u8]> {
    let end = at.checked_add(n).ok_or("request cut short")?;
    let s = b.get(*at..end).ok_or("request cut short")?;
    *at = end;
    Ok(s)
}

fn u32_of(b: &[u8], at: &mut usize) -> Res<u32> {
    Ok(u32::from_le_bytes(take(b, at, 4)?.try_into().unwrap()))
}

fn u64_of(b: &[u8], at: &mut usize) -> Res<u64> {
    Ok(u64::from_le_bytes(take(b, at, 8)?.try_into().unwrap()))
}

fn string_of(b: &[u8], at: &mut usize) -> Res<String> {
    let n = u32_of(b, at)? as usize;
    String::from_utf8(take(b, at, n)?.to_vec()).map_err(|e| e.to_string())
}

/// u32 threads; u32 items, and per item its source and target paths (u32 bytes, UTF-8 each),
/// u64 mask start (AS_IT_IS: the file as it is) and u64 blades.
pub fn parse_request(b: &[u8], mask_len: usize) -> Res<Request> {
    let mut at = 0usize;
    let threads = (u32_of(b, &mut at)? as usize).max(1);
    let n = u32_of(b, &mut at)? as usize;
    let mut items = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let src = string_of(b, &mut at)?;
        let dst = string_of(b, &mut at)?;
        let start = u64_of(b, &mut at)?;
        let blades = u64_of(b, &mut at)?;
        let mask = if start == AS_IT_IS {
            None
        } else {
            let s = usize::try_from(start).map_err(|e| e.to_string())?;
            let k = usize::try_from(blades).map_err(|e| e.to_string())?;
            if s.checked_add(k).is_none_or(|e| e > mask_len) {
                return Err("a mask beyond the masks given".into());
            }
            Some((s, k))
        };
        items.push(Item { src, dst, mask });
    }
    if at != b.len() {
        return Err("request too long".into());
    }
    Ok(Request { threads, items })
}

/// `parse_gid_raw`, every block filtered with `keep` (a byte per blade of the file, in its
/// order; non-zero: kept) as `filter_block` does, and `encode_gid_raw`.
pub fn rewrite(data: &[u8], name: &str, keep: &[u8]) -> Res<Vec<u8>> {
    let (cell_x, cell_y) = cell_coordinates(name)?;
    let ox = (((trunc_div(cell_x, BLOCK_CELLS) * BLOCK_CELLS) as f64) * CELL_SIZE) as f32;
    let oy = (((trunc_div(cell_y, BLOCK_CELLS) * BLOCK_CELLS) as f64) * CELL_SIZE) as f32;
    let n = data.len() as u128;
    let need = |off: usize, size: u128| -> Res<()> {
        if off as u128 + size > n {
            return Err(format!(
                "GID file ends inside a record at {off} of {n}: {name}"
            ));
        }
        Ok(())
    };
    let rd = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let mut off = 0usize;
    need(off, 4)?;
    let group_count = rd(off);
    off += 4;
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&group_count.to_le_bytes());
    let mut at = 0usize; // into keep
    for _ in 0..group_count {
        let group_start = off;
        need(off, 4)?;
        let name_len = rd(off) as usize;
        off += 4;
        need(off, name_len as u128 + 15)?;
        if f32::from_bits(rd(off + name_len)).is_nan() {
            return Err(format!("a NaN wave period in {name}"));
        }
        let block_count = rd(off + name_len + 11);
        // the name's length and bytes, the wave period, form ID and flags, as read
        out.extend_from_slice(&data[group_start..off + name_len + 11]);
        off += name_len + 15;
        let mut blocks: Vec<u8> = Vec::new();
        let mut kept_blocks = 0u32;
        for _ in 0..block_count {
            need(off, 36)?;
            let header = &data[off..off + 36];
            let blades = rd(off + 28) as usize;
            let stride = rd(off + 32) as usize;
            off += 36;
            if stride < 16 {
                return Err(format!("Unsupported GID stride {stride} in {name}"));
            }
            need(off, blades as u128 * stride as u128 * 2)?;
            let row = 2 * stride;
            let words = &data[off..off + blades * row];
            off += blades * row;
            let m = at
                .checked_add(blades)
                .and_then(|e| keep.get(at..e))
                .ok_or_else(|| format!("a mask shorter than the blades of {name}"))?;
            at += blades;
            let kept = m.iter().filter(|&&v| v != 0).count();
            if kept == blades {
                // (numpy's all() of a block without blades is true too: it stays as it is)
                blocks.extend_from_slice(header);
                blocks.extend_from_slice(words);
                kept_blocks += 1;
                continue;
            }
            if kept == 0 {
                continue;
            }
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for (i, _) in m.iter().enumerate().filter(|(_, &v)| v != 0) {
                let r = &words[i * row..i * row + 6];
                for a in 0..3 {
                    let h = u16::from_le_bytes([r[2 * a], r[2 * a + 1]]);
                    if h & 0x7c00 == 0x7c00 {
                        return Err(format!("a position that is not finite in {name}"));
                    }
                    let mut v = f16_to_f64(h) as f32;
                    if a == 0 {
                        v += ox;
                    } else if a == 1 {
                        v += oy;
                    }
                    // (a zero's sign can differ from numpy's choice; -30 and +30 make it one)
                    if v < lo[a] {
                        lo[a] = v;
                    }
                    if v > hi[a] {
                        hi[a] = v;
                    }
                }
            }
            let mut centre = [0f64; 3];
            let mut half = [0f64; 3];
            for a in 0..3 {
                let l = lo[a] as f64 - BOUND_PAD;
                let h = hi[a] as f64 + BOUND_PAD;
                centre[a] = (h - l) * 0.5 + l;
                half[a] = h - centre[a];
            }
            for v in centre.iter().chain(half.iter()) {
                blocks.extend_from_slice(&(*v as f32).to_le_bytes());
            }
            blocks.extend_from_slice(&0u32.to_le_bytes());
            blocks.extend_from_slice(&(kept as u32).to_le_bytes());
            blocks.extend_from_slice(&(stride as u32).to_le_bytes());
            for (i, _) in m.iter().enumerate().filter(|(_, &v)| v != 0) {
                blocks.extend_from_slice(&words[i * row..(i + 1) * row]);
            }
            kept_blocks += 1;
        }
        out.extend_from_slice(&kept_blocks.to_le_bytes());
        out.extend_from_slice(&blocks);
    }
    if off as u128 != n {
        return Err(format!("GID parser stopped at {off} of {n}: {name}"));
    }
    if at != keep.len() {
        return Err(format!("a mask longer than the blades of {name}"));
    }
    Ok(out)
}

fn write_item(item: &Item, masks: &[u8]) -> Res<()> {
    let data = std::fs::read(&item.src).map_err(|e| format!("{}: {e}", item.src))?;
    let bytes = match item.mask {
        None => data,
        Some((s, k)) => {
            let name = Path::new(&item.src)
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| format!("no file name: {}", item.src))?;
            rewrite(&data, name, &masks[s..s + k])?
        }
    };
    // as the Python writes it: a temporary file, then replacing the target with it
    let tmp = format!("{}.tmp", item.dst);
    let done = std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, &item.dst));
    if let Err(e) = done {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", item.dst));
    }
    Ok(())
}

/// Every item on threads: (items written, the first reason an item was left). `left[i]` is set
/// to 1 for an item left to Python.
pub fn write(req: &Request, masks: &[u8], left: &mut [u8]) -> (usize, String) {
    let results = crate::par::items(req.items.len(), req.threads, |i| {
        write_item(&req.items[i], masks)
    });
    let mut written = 0usize;
    let mut first = String::new();
    for (i, r) in results.into_iter().enumerate() {
        match r {
            Ok(()) => written += 1,
            Err(e) => {
                left[i] = 1;
                if first.is_empty() {
                    first = e;
                }
            }
        }
    }
    (written, first)
}
