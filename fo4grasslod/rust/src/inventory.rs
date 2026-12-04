//! The cache inventory of the asset staging: `staging.inventory_gid_models`'s read of every
//! file (`gid.read_gid_raw`; per group its name and blade count and, when asked, its blades'
//! brightness histogram as `terrain.brightness_histogram` makes it), on threads (0.2.9.75). In
//! Python it held the GIL for every file of every worldspace.
//!
//! - Per file, per group: the name's bytes up to its first NUL, and the blade count.
//! - With `bins`, per name over the files read: the sum of the histograms of its groups that have
//!   blades. A blade's brightness is its fourth half float, as float64; NaN and infinity are left
//!   out; the bin is it times `bins`, truncated, clipped to 0..bins - 1 (`bins` a power of two,
//!   the product is exact).
//! - A file the Python would reject fails the call; the Python then reads the files and says why.

use crate::gidread::f16_to_f64;
use crate::proxy::{cell_coordinates, Res};
use std::collections::HashMap;
use std::path::Path;

pub struct Request {
    pub threads: usize,
    pub bins: usize,
    pub paths: Vec<String>,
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

/// u32 threads, u32 bins (0: no histograms), u32 files and their paths (u32 bytes, UTF-8 each).
pub fn parse_request(b: &[u8]) -> Res<Request> {
    let mut at = 0usize;
    let threads = (u32_of(b, &mut at)? as usize).max(1);
    let bins = u32_of(b, &mut at)? as usize;
    if bins > 1 << 16 {
        return Err(format!("{bins} bins"));
    }
    let n = u32_of(b, &mut at)? as usize;
    let mut paths = Vec::with_capacity(n.min(1 << 20));
    for _ in 0..n {
        let len = u32_of(b, &mut at)? as usize;
        paths.push(String::from_utf8(take(b, &mut at, len)?.to_vec()).map_err(|e| e.to_string())?);
    }
    if at != b.len() {
        return Err("request too long".into());
    }
    Ok(Request {
        threads,
        bins,
        paths,
    })
}

/// One file: per group (the name up to its NUL, blades, the histogram if `bins` and blades).
#[allow(clippy::type_complexity)]
fn read_file(path: &str, bins: usize) -> Res<Vec<(Vec<u8>, u64, Option<Vec<u64>>)>> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let name = Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("no file name: {path}"))?;
    cell_coordinates(name)?; // (as parse_gid_raw: a cache file is named by its cell)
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
    let mut out = Vec::new();
    for _ in 0..group_count {
        need(off, 4)?;
        let name_len = rd(off) as usize;
        off += 4;
        need(off, name_len as u128 + 15)?;
        let full = &data[off..off + name_len];
        let model = full[..full.iter().position(|&b| b == 0).unwrap_or(full.len())].to_vec();
        let block_count = rd(off + name_len + 11);
        off += name_len + 15;
        let mut blades_total = 0u64;
        let mut hist = if bins > 0 {
            Some(vec![0u64; bins])
        } else {
            None
        };
        for _ in 0..block_count {
            need(off, 36)?;
            let blades = rd(off + 28) as usize;
            let stride = rd(off + 32) as usize;
            off += 36;
            if stride < 16 {
                return Err(format!("Unsupported GID stride {stride} in {name}"));
            }
            need(off, blades as u128 * stride as u128 * 2)?;
            let row = 2 * stride;
            if let Some(h) = hist.as_mut() {
                for r in 0..blades {
                    let at = off + r * row + 6;
                    let half = u16::from_le_bytes([data[at], data[at + 1]]);
                    if half & 0x7c00 == 0x7c00 {
                        continue; // (NaN or infinity: not counted)
                    }
                    let i = (f16_to_f64(half) * bins as f64).trunc() as i64;
                    h[i.clamp(0, bins as i64 - 1) as usize] += 1;
                }
            }
            blades_total += blades as u64;
            off += blades * row;
        }
        out.push((
            model,
            blades_total,
            if blades_total > 0 { hist } else { None },
        ));
    }
    if off as u128 != n {
        return Err(format!("GID parser stopped at {off} of {n}: {name}"));
    }
    Ok(out)
}

/// The blob `rust.py` unpacks: u32 files; per file u32 groups and per group u32 name index and
/// u64 blades; u32 names, each u32 bytes and the bytes; a byte per name (1: it has a histogram);
/// zero bytes to a multiple of 8; and per name with one, `bins` u64 counts.
pub fn read(req: &Request) -> Res<Vec<u8>> {
    let results = crate::par::items(req.paths.len(), req.threads, |i| {
        read_file(&req.paths[i], req.bins)
    });
    let mut index: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut sums: Vec<Option<Vec<u64>>> = Vec::new();
    let mut blob = Vec::new();
    blob.extend_from_slice(&(results.len() as u32).to_le_bytes());
    for r in results {
        let groups = r?;
        blob.extend_from_slice(&(groups.len() as u32).to_le_bytes());
        for (model, blades, hist) in groups {
            let k = match index.get(&model) {
                Some(&k) => k,
                None => {
                    let k = names.len() as u32;
                    index.insert(model.clone(), k);
                    names.push(model);
                    sums.push(None);
                    k
                }
            };
            if let Some(h) = hist {
                match sums[k as usize].as_mut() {
                    Some(s) => s.iter_mut().zip(h.iter()).for_each(|(a, b)| *a += b),
                    None => sums[k as usize] = Some(h),
                }
            }
            blob.extend_from_slice(&k.to_le_bytes());
            blob.extend_from_slice(&blades.to_le_bytes());
        }
    }
    blob.extend_from_slice(&(names.len() as u32).to_le_bytes());
    for name in &names {
        blob.extend_from_slice(&(name.len() as u32).to_le_bytes());
        blob.extend_from_slice(name);
    }
    blob.extend(sums.iter().map(|s| s.is_some() as u8));
    while blob.len() % 8 != 0 {
        blob.push(0);
    }
    for s in sums.iter().flatten() {
        for v in s {
            blob.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(blob)
}
