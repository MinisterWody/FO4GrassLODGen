//! LOD density's read of the grass cache: `thinning.thin_cache`'s `read` of every
//! file (`gid.read_gid_raw`, then `block_positions` of the groups it counts), on threads.
//!
//! Exactness: x and y are numpy's float16 -> float64 of the stored half floats plus the block
//! origin (`rust.py` compares the conversion of all 65,536 half floats with numpy's first).
//! A file Python would reject is an error here too, and Python then reads it and says why.

use crate::proxy::{cell_coordinates, normalize_model_path, trunc_div};
use std::collections::HashMap;

const CELL_SIZE: f64 = 4096.0;
const BLOCK_CELLS: i64 = 12;

/// numpy's `npy_halfbits_to_doublebits`: float16 to float64 bit for bit (a signalling NaN stays
/// one, which widening through float32 on the FPU would not keep).
pub fn f16_to_f64(h: u16) -> f64 {
    let sign = ((h & 0x8000) as u64) << 48;
    let mut exp = h & 0x7c00;
    let bits = match exp {
        0 => {
            let mut sig = h & 0x03ff;
            if sig == 0 {
                sign
            } else {
                sig <<= 1;
                while sig & 0x0400 == 0 {
                    sig <<= 1;
                    exp += 1;
                }
                sign + ((1023 - 15 - exp as u64) << 52) + (((sig & 0x03ff) as u64) << 42)
            }
        }
        0x7c00 => sign + 0x7ff0_0000_0000_0000 + (((h & 0x03ff) as u64) << 42),
        _ => sign + ((((h & 0x7fff) as u64) + 0xfc000) << 42),
    };
    f64::from_bits(bits)
}

pub struct Request {
    pub threads: usize,
    pub kinds: Vec<String>,
    pub paths: Vec<String>,
}

fn take<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let s = b.get(*at..*at + n).ok_or("request cut short")?;
    *at += n;
    Ok(s)
}

fn u32_of(b: &[u8], at: &mut usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take(b, at, 4)?.try_into().unwrap()))
}

fn string_of(b: &[u8], at: &mut usize) -> Result<String, String> {
    let n = u32_of(b, at)? as usize;
    String::from_utf8(take(b, at, n)?.to_vec()).map_err(|e| e.to_string())
}

/// u32 threads, u32 kinds and each kind's model path (lower case), u32 files and each path.
pub fn parse_request(b: &[u8]) -> Result<Request, String> {
    let mut at = 0usize;
    let threads = (u32_of(b, &mut at)? as usize).max(1);
    let kinds = (0..u32_of(b, &mut at)?)
        .map(|_| string_of(b, &mut at))
        .collect::<Result<Vec<_>, _>>()?;
    let paths = (0..u32_of(b, &mut at)?)
        .map(|_| string_of(b, &mut at))
        .collect::<Result<Vec<_>, _>>()?;
    if at != b.len() {
        return Err("request too long".into());
    }
    Ok(Request {
        threads,
        kinds,
        paths,
    })
}

struct File {
    groups: Vec<(i32, u64)>,
    x: Vec<f64>,
    y: Vec<f64>,
    k: Vec<i32>,
}

/// `parse_gid_raw` and the positions of the counted groups.
fn read_file(path: &str, kinds: &HashMap<String, i32>) -> Result<File, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let name = std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("no file name: {path}"))?;
    let (cell_x, cell_y) = cell_coordinates(name)?;
    let bx = ((trunc_div(cell_x, BLOCK_CELLS) * BLOCK_CELLS) as f64) * CELL_SIZE;
    let by = ((trunc_div(cell_y, BLOCK_CELLS) * BLOCK_CELLS) as f64) * CELL_SIZE;
    let n = data.len() as u128;
    let mut off = 0usize;
    let need = |off: usize, size: u128| -> Result<(), String> {
        if off as u128 + size > n {
            return Err(format!(
                "GID file ends inside a record at {off} of {n}: {name}"
            ));
        }
        Ok(())
    };
    let rd = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    need(off, 4)?;
    let group_count = rd(off);
    off += 4;
    let mut out = File {
        groups: Vec::new(),
        x: Vec::new(),
        y: Vec::new(),
        k: Vec::new(),
    };
    for _ in 0..group_count {
        need(off, 4)?;
        let name_len = rd(off) as usize;
        off += 4;
        need(off, name_len as u128 + 15)?;
        let raw = &data[off..off + name_len];
        off += name_len;
        let block_count = rd(off + 11);
        off += 15;
        let model = &raw[..raw.iter().position(|&b| b == 0).unwrap_or(raw.len())];
        if !model.is_ascii() {
            // (Python's decode('utf-8', 'replace') and lower() of other text are its own)
            return Err(format!("a model path that is not ASCII in {name}"));
        }
        let path = normalize_model_path(std::str::from_utf8(model).unwrap()).to_ascii_lowercase();
        let kind = kinds.get(&path).copied();
        let mut blades_total = 0u64;
        for _ in 0..block_count {
            need(off, 36)?;
            let blades = rd(off + 28) as usize;
            let stride = rd(off + 32) as usize;
            off += 36;
            if stride < 16 {
                return Err(format!("Unsupported GID stride {stride} in {name}"));
            }
            need(off, blades as u128 * stride as u128 * 2)?;
            if let Some(k) = kind {
                for i in 0..blades {
                    let w = off + 2 * i * stride;
                    let hx = u16::from_le_bytes([data[w], data[w + 1]]);
                    let hy = u16::from_le_bytes([data[w + 2], data[w + 3]]);
                    out.x.push(f16_to_f64(hx) + bx);
                    out.y.push(f16_to_f64(hy) + by);
                    out.k.push(k);
                }
            }
            off += blades * stride * 2;
            blades_total += blades as u64;
        }
        out.groups.push((kind.unwrap_or(-1), blades_total));
    }
    if off as u128 != n {
        return Err(format!("GID parser stopped at {off} of {n}: {name}"));
    }
    Ok(out)
}

/// Every file on threads, in order: u32 files; per file u32 groups and per group i32 kind (-1:
/// not counted) and u64 blades; zeros up to a multiple of 8; then u64 cards and their x (f64),
/// y (f64) and kind (i32).
pub fn read(req: &Request) -> Result<Vec<u8>, String> {
    let kinds: HashMap<String, i32> = req
        .kinds
        .iter()
        .enumerate()
        .map(|(i, k)| (k.clone(), i as i32))
        .collect();
    let files = crate::par::items(req.paths.len(), req.threads, |i| {
        read_file(&req.paths[i], &kinds)
    });
    let mut head = Vec::new();
    head.extend_from_slice(&(files.len() as u32).to_le_bytes());
    let mut files_ok = Vec::with_capacity(files.len());
    for f in files {
        let f = f?;
        head.extend_from_slice(&(f.groups.len() as u32).to_le_bytes());
        for &(k, b) in &f.groups {
            head.extend_from_slice(&k.to_le_bytes());
            head.extend_from_slice(&b.to_le_bytes());
        }
        files_ok.push(f);
    }
    let total: usize = files_ok.iter().map(|f| f.x.len()).sum();
    let mut out = Vec::with_capacity(head.len() + 16 + total * 20);
    out.extend_from_slice(&head);
    // the arrays start on 8 bytes: zeros up to there, then u64 cards
    while out.len() % 8 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&(total as u64).to_le_bytes());
    for f in &files_ok {
        for v in &f.x {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for f in &files_ok {
        for v in &f.y {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for f in &files_ok {
        for v in &f.k {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}
