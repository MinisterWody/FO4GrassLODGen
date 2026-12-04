//! The walk through an archive's name table (the pilot; `archives._names`).

/// Walk `count` names of a BA2 name table (`buf[..len]`, each a little-endian u16 length and
/// that many bytes) and report the names whose last bytes match one of the suffixes, ignoring
/// ASCII case. `suffixes` is `n_suffixes` suffixes of `suffix_len` bytes each, lower case;
/// with `suffix_len` 0 every name is reported (ABI 2).
///
/// For every match, in table order, writes the entry index, the offset of its first byte in
/// `buf` and its length to `index`, `start` and `length` (room for `room` matches).
///
/// Returns the number of matches, -1 if the table is cut short (as the Python twin returns
/// None), or -2 if there are more matches than `room`.
///
/// # Safety
/// The pointers must be valid for the lengths given.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_name_table(
    buf: *const u8,
    len: usize,
    count: u32,
    suffixes: *const u8,
    n_suffixes: usize,
    suffix_len: usize,
    index: *mut u32,
    start: *mut u64,
    length: *mut u32,
    room: usize,
) -> i64 {
    crate::guarded_count(|| {
        name_table(
            buf, len, count, suffixes, n_suffixes, suffix_len, index, start, length, room,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn name_table(
    buf: *const u8,
    len: usize,
    count: u32,
    suffixes: *const u8,
    n_suffixes: usize,
    suffix_len: usize,
    index: *mut u32,
    start: *mut u64,
    length: *mut u32,
    room: usize,
) -> i64 {
    if buf.is_null() && len != 0 {
        return -1;
    }
    let buf: &[u8] = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(buf, len)
    };
    let sfx: &[u8] = if n_suffixes == 0 || suffix_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(suffixes, n_suffixes * suffix_len)
    };
    let mut pos: usize = 0;
    let mut found: usize = 0;
    for i in 0..count as usize {
        if pos + 2 > len {
            return -1;
        }
        let n = buf[pos] as usize | (buf[pos + 1] as usize) << 8;
        pos += 2;
        if pos + n > len {
            return -1;
        }
        let hit = if suffix_len == 0 {
            true
        } else if n >= suffix_len {
            let tail = &buf[pos + n - suffix_len..pos + n];
            sfx.chunks_exact(suffix_len).any(|s| {
                tail.iter()
                    .zip(s)
                    .all(|(a, b)| a.to_ascii_lowercase() == *b)
            })
        } else {
            false
        };
        if hit {
            if found >= room {
                return -2;
            }
            *index.add(found) = i as u32;
            *start.add(found) = pos as u64;
            *length.add(found) = n as u32;
            found += 1;
        }
        pos += n;
    }
    found as i64
}
