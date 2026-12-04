//! FO4GrassLODGen Rust helpers, loaded by `fo4grasslod/rust.py` through ctypes.
//!
//! Every function has a Python twin that stays the reference (README.md lists them). The library
//! also gives `rust.py` the C runtime's math functions it uses, to compare with numpy's.
//!
//! No panic leaves this library: every export runs its work under `catch_unwind` and returns an
//! error code instead, so a bug here costs the Python fallback, never the build.

pub mod aodepth;
pub mod cardfit;
pub mod collision;
pub mod cull;
pub mod gidread;
pub mod gidwrite;
pub mod inventory;
pub mod libm;
pub mod look;
pub mod mips;
pub mod names;
pub mod par;
pub mod plugins;
pub mod proxy;
pub mod resolve;
pub mod seal;
pub mod thin;

pub use names::fo4gl_name_table;

/// ABI version; `rust.py` loads the library only when it is the one it was written for.
/// 3: fo4gl_libm, fo4gl_thin, the plugin reads. 4: fo4gl_trim_fit.
/// 5: proxies, mips. 6: culling (fo4gl_cull_model, fo4gl_cull_cell,
/// fo4gl_collision_parse, fo4gl_lod_read, fo4gl_half_to_double). 7: Pillow's pass order
/// (`rule`) for fo4gl_resolve, fo4gl_material_maps and fo4gl_occlusion; fo4gl_resample.
/// 8: fo4gl_ao_depths, fo4gl_a8_rounds. 9: fo4gl_srgb_bytes (powf). 10: fo4gl_lod_write.
/// 11: fo4gl_inventory_read. 12: fo4gl_seal_cell. 13: fo4gl_seal_cell with the grid's margins
/// and three answers. 14: fo4gl_seal_cell with the sky test (hidden grass). 15: its info
/// with the sky test's seconds.
pub const ABI: u32 = 16;

/// Error codes shared by the exports.
pub const ERR_PANIC: i32 = -100;
pub const ERR_NO_LIBM: i32 = -101;
pub const ERR_ARGS: i32 = -102;
pub const ERR_TOO_LARGE: i32 = -103;

#[no_mangle]
pub extern "C" fn fo4gl_abi() -> u32 {
    ABI
}

/// Runs `f`, turning a panic into ERR_PANIC.
pub fn guarded<F: FnOnce() -> i32>(f: F) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => ERR_PANIC,
    }
}

/// `guarded` for the exports that return a count (negative: an error code).
pub fn guarded_count<F: FnOnce() -> i64>(f: F) -> i64 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(n) => n,
        Err(_) => ERR_PANIC as i64,
    }
}

/// The C runtime's functions on arrays, for the comparison with numpy: `which` 0 hypot(a, b),
/// 1 acos(a), 2 numpy's `a ** p` (libm::power), 3 pow(a, b). Returns 0, or ERR_NO_LIBM.
///
/// # Safety
/// `a`, `out` (and `b` for 0 and 3) hold `n` numbers.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_libm(
    which: u32,
    a: *const f64,
    b: *const f64,
    out: *mut f64,
    n: usize,
    p: f64,
) -> i32 {
    guarded(|| {
        let m = match libm::get() {
            Some(m) => m,
            None => return ERR_NO_LIBM,
        };
        if n == 0 {
            return 0;
        }
        let a = std::slice::from_raw_parts(a, n);
        let out = std::slice::from_raw_parts_mut(out, n);
        match which {
            0 | 3 => {
                let b = std::slice::from_raw_parts(b, n);
                for i in 0..n {
                    out[i] = if which == 0 {
                        m.hypot(a[i], b[i])
                    } else {
                        m.pow(a[i], b[i])
                    };
                }
            }
            1 => {
                for i in 0..n {
                    out[i] = m.acos(a[i]);
                }
            }
            2 => {
                for i in 0..n {
                    out[i] = libm::power(&m, a[i], p);
                }
            }
            _ => return ERR_ARGS,
        }
        0
    })
}

/// LOD density (`thinning._eliminate`, see thin.rs). `settings`: density, area density,
/// cell density, type balance, neighbour weight, footprint size, protect lone (0/1), remove
/// duplicates (0/1). `salt` may be null (the kinds are the salt). Writes 1 for every card kept
/// to `keep` and duplicates removed, lone cards, thinned, short, rounds, priorities worked out
/// and pairs to `info`. Returns 0, or an error code.
///
/// # Safety
/// The arrays hold `n` numbers (settings 8, info 7).
#[no_mangle]
pub unsafe extern "C" fn fo4gl_thin(
    n: usize,
    x: *const f64,
    y: *const f64,
    kind: *const i64,
    radius: *const f64,
    salt: *const i64,
    settings: *const f64,
    target: i64,
    threads: u32,
    keep: *mut u8,
    info: *mut i64,
) -> i32 {
    guarded(|| {
        let m = match libm::get() {
            Some(m) => m,
            None => return ERR_NO_LIBM,
        };
        if n == 0
            || x.is_null()
            || y.is_null()
            || kind.is_null()
            || radius.is_null()
            || keep.is_null()
        {
            return ERR_ARGS;
        }
        let st = std::slice::from_raw_parts(settings, 8);
        let s = thin::Settings {
            density: st[0],
            area_density: st[1],
            cell_density: st[2],
            type_balance: st[3],
            neighbour_weight: st[4],
            footprint_size: st[5],
            protect_lone: st[6] != 0.0,
            remove_duplicates: st[7] != 0.0,
        };
        let inp = thin::Input {
            x: std::slice::from_raw_parts(x, n),
            y: std::slice::from_raw_parts(y, n),
            kind: std::slice::from_raw_parts(kind, n),
            radius: std::slice::from_raw_parts(radius, n),
            salt: if salt.is_null() {
                None
            } else {
                Some(std::slice::from_raw_parts(salt, n))
            },
        };
        let (alive, got) = match thin::eliminate(&inp, &s, target, threads.max(1) as usize, &m) {
            Ok(r) => r,
            Err(code) => return code,
        };
        let out = std::slice::from_raw_parts_mut(keep, n);
        for i in 0..n {
            out[i] = alive[i] as u8;
        }
        let inf = std::slice::from_raw_parts_mut(info, 7);
        inf.copy_from_slice(&[
            got.duplicates_removed,
            got.lone,
            got.thinned,
            got.short,
            got.rounds,
            got.evaluations,
            got.pairs,
        ]);
        0
    })
}

// ----------------------------------------------------------------------------- plugin reads
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Mutex;

static RESULTS: Mutex<Option<HashMap<i64, Vec<u8>>>> = Mutex::new(None);
static NEXT: AtomicI64 = AtomicI64::new(1);

fn put_error(msg: &str, buf: *mut u8, cap: usize) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let b = msg.as_bytes();
    let n = b.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf, n);
        *buf.add(n) = 0;
    }
}

/// A plugin read (plugins.rs): `kind` 0 the generation's, 1 the culling's. `request` as
/// `rust.py` packs it. Returns a handle for fo4gl_plugin_result (> 0), or an error code with the
/// reason in `error` (NUL-terminated, at most `error_cap` bytes).
///
/// # Safety
/// `request` holds `len` bytes; `error` has room for `error_cap`.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_plugin_read(
    kind: u32,
    request: *const u8,
    len: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut handle = 0i64;
    let mut message = String::new();
    let code = guarded(|| {
        let req = match plugins::parse_request(kind, std::slice::from_raw_parts(request, len)) {
            Ok(r) => r,
            Err(e) => {
                message = e;
                return ERR_ARGS;
            }
        };
        match plugins::run(&req) {
            Ok(blob) => {
                handle = NEXT.fetch_add(1, Ordering::Relaxed);
                RESULTS
                    .lock()
                    .unwrap()
                    .get_or_insert_with(HashMap::new)
                    .insert(handle, blob);
                0
            }
            Err(e) => {
                message = e;
                ERR_ARGS
            }
        }
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    handle
}

/// The size of a plugin read's result; copies it to `buf` when `cap` is at least that.
///
/// # Safety
/// `buf` has room for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_plugin_result(
    handle: i64,
    _part: u32,
    buf: *mut u8,
    cap: usize,
) -> i64 {
    guarded_count(|| {
        let guard = RESULTS.lock().unwrap();
        match guard.as_ref().and_then(|m| m.get(&handle)) {
            Some(blob) => {
                if !buf.is_null() && cap >= blob.len() {
                    std::ptr::copy_nonoverlapping(blob.as_ptr(), buf, blob.len());
                }
                blob.len() as i64
            }
            None => ERR_ARGS as i64,
        }
    })
}

#[no_mangle]
pub extern "C" fn fo4gl_plugin_free(handle: i64) {
    if let Ok(mut g) = RESULTS.lock() {
        if let Some(m) = g.as_mut() {
            m.remove(&handle);
        }
    }
}

// ----------------------------------------------------------------------------- card trim
/// Card trim (`cardfit.trimmed_fit`, see cardfit.rs) after its first test. `opaque`: h x w (1 for
/// opaque); `proj`: numpy's `pts @ normals.T`, n x d; the direction tables of
/// `billboard._support_fit_tables` (normals d x 2, C and the four coefficient tables rows x k);
/// `levels` from `cardfit._levels`. `flags`: 1 erase, 2 triangle (else quad or rectangle, kept
/// inside the texture). Writes the polygon (k x 2), the texels given up (h x w) and area, erased
/// and cost. Returns 1, 0 when no card fits (the Python's None), or an error code.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_trim_fit(
    h: usize,
    w: usize,
    opaque: *const u8,
    n: usize,
    proj: *const f64,
    k: u32,
    d: u32,
    normals: *const f64,
    rows: usize,
    c: *const i64,
    ax: *const f64,
    bx: *const f64,
    ay: *const f64,
    by: *const f64,
    levels: *const i64,
    n_levels: usize,
    lam: f64,
    threshold: i64,
    flags: u32,
    polygon: *mut f64,
    drop: *mut u8,
    out: *mut f64,
) -> i32 {
    guarded(|| {
        let (k, d) = (k as usize, d as usize);
        if h == 0 || w == 0 || n == 0 || k < 3 || d == 0 || rows == 0 || n_levels == 0 {
            return ERR_ARGS;
        }
        let s = |p: *const f64, len: usize| std::slice::from_raw_parts(p, len);
        let t = cardfit::Tables {
            k,
            d,
            normals: s(normals, 2 * d),
            c: std::slice::from_raw_parts(c, rows * k),
            ax: s(ax, rows * k),
            bx: s(bx, rows * k),
            ay: s(ay, rows * k),
            by: s(by, rows * k),
        };
        let mask: Vec<bool> = std::slice::from_raw_parts(opaque, h * w)
            .iter()
            .map(|&v| v != 0)
            .collect();
        let fit = match cardfit::trimmed_fit(
            &t,
            &mask,
            h,
            w,
            s(proj, n * d),
            std::slice::from_raw_parts(levels, n_levels),
            lam,
            threshold,
            flags & 1 != 0,
            flags & 2 != 0,
        ) {
            Ok(f) => f,
            Err(_) => return ERR_ARGS,
        };
        match fit {
            None => 0,
            Some(f) => {
                let poly = std::slice::from_raw_parts_mut(polygon, 2 * k);
                for (i, v) in f.polygon.iter().enumerate() {
                    poly[2 * i] = v[0];
                    poly[2 * i + 1] = v[1];
                }
                let dr = std::slice::from_raw_parts_mut(drop, h * w);
                for (o, &g) in dr.iter_mut().zip(f.drop.iter()) {
                    *o = g as u8;
                }
                let o = std::slice::from_raw_parts_mut(out, 3);
                o.copy_from_slice(&[f.area, f.erased, f.cost]);
                1
            }
        }
    })
}

// ------------------------------------------------------------------------------ resolve
/// `dds.resolve_fant_keep_coverage_x4_any` when the sizes do not divide (resolve.rs). `crop`:
/// h x w x 4 RGBA, rows `stride` bytes apart; `boost`: `dds.boost_alpha` of the 256 alphas.
/// Writes the RGBA (height x width x 4) and the coverage-matched alpha (height x width).
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_resolve(
    crop: *const u8,
    stride: usize,
    w: usize,
    h: usize,
    width: usize,
    height: usize,
    threshold: f64,
    boost: *const u8,
    out: *mut u8,
    matched: *mut u8,
    rule: u32,
) -> i32 {
    guarded(|| {
        if w == 0
            || h == 0
            || width == 0
            || height == 0
            || stride < 4 * w
            || !threshold.is_finite()
            || rule >= resolve::RULES
        {
            return ERR_ARGS;
        }
        if width * height > (1 << 28) || w * h > (1 << 28) {
            return ERR_TOO_LARGE;
        }
        let crop = std::slice::from_raw_parts(crop, stride * (h - 1) + 4 * w);
        let boost: &[u8; 256] = &*(boost as *const [u8; 256]);
        let out = std::slice::from_raw_parts_mut(out, 4 * width * height);
        let matched = std::slice::from_raw_parts_mut(matched, width * height);
        resolve::resolve(
            crop, stride, w, h, width, height, threshold, boost, out, matched, rule,
        );
        0
    })
}

/// `canvas_opt.bake_material_maps` without the canvas (resolve.rs): the content's normal and
/// smooth/spec maps (ch x cw x 3). The rasters are rw x rh with (row, pixel) strides in bytes;
/// `bx` the crop as Pillow's box (4 floats).
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_material_maps(
    diffuse: *const u8,
    d_row: usize,
    d_px: usize,
    normal: *const u8,
    n_row: usize,
    n_px: usize,
    specular: *const u8,
    s_row: usize,
    s_px: usize,
    rw: usize,
    rh: usize,
    bx: *const f32,
    cw: usize,
    ch: usize,
    normal_out: *mut u8,
    spec_out: *mut u8,
    rule: u32,
) -> i32 {
    guarded(|| {
        if rw == 0
            || rh == 0
            || cw == 0
            || ch == 0
            || d_px < 4
            || n_px < 3
            || s_px < 3
            || rule >= resolve::RULES
        {
            return ERR_ARGS;
        }
        if d_row < d_px * rw || n_row < n_px * rw || s_row < s_px * rw {
            return ERR_ARGS;
        }
        if cw * ch > (1 << 28) || rw * rh > (1 << 28) {
            return ERR_TOO_LARGE;
        }
        let b: [f32; 4] = *(bx as *const [f32; 4]);
        // Pillow's checks (_resize): these raise there
        if !(b[0] >= 0.0
            && b[1] >= 0.0
            && b[2] <= rw as f32
            && b[3] <= rh as f32
            && b[2] - b[0] >= 0.0
            && b[3] - b[1] >= 0.0)
        {
            return ERR_ARGS;
        }
        let len = |row: usize, px: usize, c: usize| row * (rh - 1) + px * (rw - 1) + c;
        let diffuse = std::slice::from_raw_parts(diffuse, len(d_row, d_px, 4));
        let normal = std::slice::from_raw_parts(normal, len(n_row, n_px, 3));
        let specular = std::slice::from_raw_parts(specular, len(s_row, s_px, 3));
        let normal_out = std::slice::from_raw_parts_mut(normal_out, 3 * cw * ch);
        let spec_out = std::slice::from_raw_parts_mut(spec_out, 3 * cw * ch);
        resolve::material_maps(
            diffuse,
            (d_row, d_px),
            normal,
            (n_row, n_px),
            specular,
            (s_row, s_px),
            rw,
            rh,
            b,
            cw,
            ch,
            normal_out,
            spec_out,
            rule,
        );
        0
    })
}

/// `ao.reduce` without the canvas (resolve.rs): the content's openness (ch x cw). `diffuse` (RGBA)
/// and `ao` (one byte a texel) are rw x rh with (row, pixel) strides in bytes; `bx` the crop as
/// Pillow's box (4 floats).
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_occlusion(
    diffuse: *const u8,
    d_row: usize,
    d_px: usize,
    ao: *const u8,
    a_row: usize,
    a_px: usize,
    rw: usize,
    rh: usize,
    bx: *const f32,
    cw: usize,
    ch: usize,
    out: *mut u8,
    rule: u32,
) -> i32 {
    guarded(|| {
        if rw == 0
            || rh == 0
            || cw == 0
            || ch == 0
            || d_px < 4
            || a_px < 1
            || rule >= resolve::RULES
        {
            return ERR_ARGS;
        }
        if d_row < d_px * rw || a_row < a_px * rw {
            return ERR_ARGS;
        }
        if cw * ch > (1 << 28) || rw * rh > (1 << 28) {
            return ERR_TOO_LARGE;
        }
        let b: [f32; 4] = *(bx as *const [f32; 4]);
        if !(b[0] >= 0.0
            && b[1] >= 0.0
            && b[2] <= rw as f32
            && b[3] <= rh as f32
            && b[2] - b[0] >= 0.0
            && b[3] - b[1] >= 0.0)
        {
            return ERR_ARGS;
        }
        let diffuse = std::slice::from_raw_parts(diffuse, d_row * (rh - 1) + d_px * (rw - 1) + 4);
        let ao = std::slice::from_raw_parts(ao, a_row * (rh - 1) + a_px * (rw - 1) + 1);
        let out = std::slice::from_raw_parts_mut(out, cw * ch);
        resolve::occlusion(
            diffuse,
            (d_row, d_px),
            ao,
            (a_row, a_px),
            rw,
            rh,
            b,
            cw,
            ch,
            out,
            rule,
        );
        0
    })
}

/// `ao._render_depths` after the vertices' places (aodepth.rs): `n_dir` renders of `size` x
/// `size` into `out` (preset to -inf). `sx`, `sy`, `dep`: n_dir x n_vert float64; `tris`: n_tri
/// x 3 int64. With `alpha` (not null) the alpha test of `billboard._alpha_test`: `alpha` (bytes,
/// tw x th), `could` (tw x th bits in u64 words, bit i of word i / 64), `uv` n_vert x 2 float64,
/// `flags` bit 0 tile u, bit 1 tile v.
/// Returns 0, ERR_ARGS, or 1 when the alpha test reached outside the texture.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_ao_depths(
    n_dir: usize,
    size: usize,
    n_vert: usize,
    sx: *const f64,
    sy: *const f64,
    dep: *const f64,
    n_tri: usize,
    tris: *const i64,
    alpha: *const u8,
    could: *const u64,
    tw: usize,
    th: usize,
    uv: *const f64,
    flags: u32,
    alpha_mul: f64,
    threshold: f64,
    out: *mut f32,
    threads: usize,
) -> i32 {
    guarded(|| {
        if n_dir == 0 || size == 0 || n_vert == 0 {
            return ERR_ARGS;
        }
        if n_dir * size * size > (1 << 28) || n_dir * n_vert > (1 << 30) {
            return ERR_TOO_LARGE;
        }
        let sx = std::slice::from_raw_parts(sx, n_dir * n_vert);
        let sy = std::slice::from_raw_parts(sy, n_dir * n_vert);
        let dep = std::slice::from_raw_parts(dep, n_dir * n_vert);
        let tris = if n_tri == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(tris, n_tri * 3)
        };
        if tris.iter().any(|&i| i < 0 || i as usize >= n_vert) {
            return ERR_ARGS;
        }
        let test = if alpha.is_null() {
            None
        } else {
            if tw == 0 || th == 0 || could.is_null() || uv.is_null() {
                return ERR_ARGS;
            }
            Some(aodepth::AlphaTest {
                alpha: std::slice::from_raw_parts(alpha, tw * th),
                bits: std::slice::from_raw_parts(could, (tw * th).div_ceil(64)),
                w: tw,
                h: th,
                tile_u: flags & 1 != 0,
                tile_v: flags & 2 != 0,
                alpha_mul,
                threshold,
                uv: std::slice::from_raw_parts(uv, n_vert * 2),
            })
        };
        let out = std::slice::from_raw_parts_mut(out, n_dir * size * size);
        if aodepth::depths(
            n_dir,
            size,
            n_vert,
            sx,
            sy,
            dep,
            tris,
            test.as_ref(),
            out,
            threads,
        ) {
            0
        } else {
            1
        }
    })
}

/// The brightness rounds of `shading.apply_a8_diffuse` (look.rs), in place: `shown` (n x 3
/// float32, n > 0) the visible texels, `hidden` (m x 3) the others, `target` 3 floats.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_a8_rounds(
    shown: *mut f32,
    n: usize,
    hidden: *mut f32,
    m: usize,
    target: *const f32,
    rounds: usize,
) -> i32 {
    guarded(|| {
        if n == 0 || rounds > 1000 {
            return ERR_ARGS;
        }
        let shown = std::slice::from_raw_parts_mut(shown, n * 3);
        let hidden = if m == 0 {
            &mut [][..]
        } else {
            std::slice::from_raw_parts_mut(hidden, m * 3)
        };
        let t = std::slice::from_raw_parts(target, 3);
        look::rounds(shown, hidden, [t[0], t[1], t[2]], rounds);
        0
    })
}

/// `shading._srgb_bytes` (look.rs): `n` float32 numbers to sRGB bytes. ERR_NO_LIBM without
/// the C runtime's powf; 1 on a NaN.
///
/// # Safety
/// The arrays hold `n` numbers.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_srgb_bytes(x: *const f32, n: usize, out: *mut u8) -> i32 {
    guarded(|| {
        let m = match libm::get() {
            Some(m) => m,
            None => return ERR_NO_LIBM,
        };
        if n == 0 {
            return 0;
        }
        let x = std::slice::from_raw_parts(x, n);
        let out = std::slice::from_raw_parts_mut(out, n);
        if look::srgb_bytes(&m, x, out) {
            0
        } else {
            1
        }
    })
}

/// One float image resized as `Image.fromarray(src, 'F').resize((out_w, out_h), BOX, box=bx)`
/// under Pillow's pass order `rule` (resolve.rs): `rust.resample_rule` finds the installed
/// Pillow's with it.
///
/// # Safety
/// `src` holds w x h floats, `bx` 4, `out` out_w x out_h.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_resample(
    src: *const f32,
    w: usize,
    h: usize,
    out_w: usize,
    out_h: usize,
    bx: *const f32,
    rule: u32,
    out: *mut f32,
) -> i32 {
    guarded(|| {
        if w == 0 || h == 0 || out_w == 0 || out_h == 0 || rule >= resolve::RULES {
            return ERR_ARGS;
        }
        if out_w * out_h > (1 << 28) || w * h > (1 << 28) {
            return ERR_TOO_LARGE;
        }
        let b: [f32; 4] = *(bx as *const [f32; 4]);
        if !(b[0] >= 0.0
            && b[1] >= 0.0
            && b[2] <= w as f32
            && b[3] <= h as f32
            && b[2] - b[0] >= 0.0
            && b[3] - b[1] >= 0.0)
        {
            return ERR_ARGS;
        }
        let src = std::slice::from_raw_parts(src, w * h);
        let r = resolve::resample::<1, _>(w, h, out_w, out_h, b, rule, |y, buf| {
            buf.copy_from_slice(&src[y * w..(y + 1) * w])
        });
        std::slice::from_raw_parts_mut(out, out_w * out_h).copy_from_slice(&r);
        0
    })
}

/// The bounding box of the texels with alpha above 0 (resolve.rs): writes x min, y min, x max,
/// y max (inclusive) and returns 1, or 0 when there is none. `raster`: RGBA, w x h, (row, pixel)
/// strides in bytes.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_alpha_bounds(
    raster: *const u8,
    row: usize,
    px: usize,
    w: usize,
    h: usize,
    out: *mut i64,
) -> i32 {
    guarded(|| {
        if w == 0 || h == 0 || px < 4 || row < px * w {
            return ERR_ARGS;
        }
        let raster = std::slice::from_raw_parts(raster, row * (h - 1) + px * (w - 1) + 4);
        match resolve::alpha_bounds(raster, (row, px), w, h) {
            None => 0,
            Some(b) => {
                let o = std::slice::from_raw_parts_mut(out, 4);
                for (d, v) in o.iter_mut().zip(b) {
                    *d = v as i64;
                }
                1
            }
        }
    })
}

// ------------------------------------------------------------------------------ proxies
/// The cache read of `build_commonwealth`'s first pass (proxy.rs): `request` is u32 threads, u32
/// files, then each file's path. Returns a handle for fo4gl_plugin_result / fo4gl_plugin_free
/// (the blob: per file, i64 cell x, i64 cell y, u32 groups, then per group u32 length, the model
/// path and u64 placements), or an error code with the reason in `error`.
///
/// # Safety
/// `request` holds `len` bytes; `error` has room for `error_cap`.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_proxy_survey(
    request: *const u8,
    len: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut handle = 0i64;
    let mut message = String::new();
    let code = guarded(|| {
        let run = || -> Result<Vec<u8>, String> {
            let (paths, threads) =
                proxy::parse_survey_request(std::slice::from_raw_parts(request, len))?;
            proxy::survey(&paths, threads)
        };
        match run() {
            Ok(blob) => {
                handle = NEXT.fetch_add(1, Ordering::Relaxed);
                RESULTS
                    .lock()
                    .unwrap()
                    .get_or_insert_with(HashMap::new)
                    .insert(handle, blob);
                0
            }
            Err(e) => {
                message = e;
                ERR_ARGS
            }
        }
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    handle
}

type Runs = HashMap<i64, (std::sync::Arc<proxy::Run>, std::thread::JoinHandle<()>)>;
static RUNS: Mutex<Option<Runs>> = Mutex::new(None);

/// Start the proxy BA2 (proxy.rs) on threads of its own: `request` as `rust.py` packs it.
/// Returns a handle for fo4gl_proxy_poll and fo4gl_proxy_free (> 0), or an error code with the
/// reason in `error`.
///
/// # Safety
/// `request` holds `len` bytes; `error` has room for `error_cap`.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_proxy_start(
    request: *const u8,
    len: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut handle = 0i64;
    let mut message = String::new();
    let code = guarded(
        || match proxy::parse_request(std::slice::from_raw_parts(request, len)) {
            Err(e) => {
                message = e;
                ERR_ARGS
            }
            Ok(req) => {
                let run = std::sync::Arc::new(proxy::Run::new());
                let shared = run.clone();
                let worker = std::thread::spawn(move || {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        proxy::build(&req, &shared)
                    }))
                    .unwrap_or_else(|_| Err("a panic in the proxy builder".into()));
                    if let Err(e) = r {
                        *shared.error.lock().unwrap() = Some(e);
                    }
                    shared.done.store(true, Ordering::Release);
                });
                handle = NEXT.fetch_add(1, Ordering::Relaxed);
                RUNS.lock()
                    .unwrap()
                    .get_or_insert_with(HashMap::new)
                    .insert(handle, (run, worker));
                0
            }
        },
    );
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    handle
}

/// How a proxy build goes: copies the rows of the cells written from `from` on (9 u64 each: the
/// NIF's size, shapes, vertices, triangles, placements, skipped placements, triangle, mixed and
/// quad placements; at most `cap` rows) to `rows` and returns how many it copied. `state` gets 0
/// while it runs, 1 when it is done, -1 when it failed (the reason in `error`).
///
/// # Safety
/// `rows` has room for 9 x `cap` values, `state` for one, `error` for `error_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_proxy_poll(
    handle: i64,
    from: usize,
    rows: *mut u64,
    cap: usize,
    state: *mut i32,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    guarded_count(|| {
        let run = match RUNS.lock().unwrap().as_ref().and_then(|m| m.get(&handle)) {
            Some((r, _)) => r.clone(),
            None => return ERR_ARGS as i64,
        };
        let done = run.done.load(Ordering::Acquire);
        let have = run.rows.lock().unwrap();
        if from > have.len() {
            return ERR_ARGS as i64;
        }
        let n = (have.len() - from).min(cap);
        if n > 0 {
            let out = std::slice::from_raw_parts_mut(rows, 9 * cap);
            for (i, r) in have[from..from + n].iter().enumerate() {
                out[9 * i..9 * i + 9].copy_from_slice(r);
            }
        }
        let failed = run.error.lock().unwrap().clone();
        *state = match (&failed, done) {
            (Some(e), _) => {
                put_error(e, error, error_cap);
                -1
            }
            (None, true) => 1,
            (None, false) => 0,
        };
        n as i64
    })
}

/// Stop (when still running) and forget a proxy build.
#[no_mangle]
pub extern "C" fn fo4gl_proxy_free(handle: i64) {
    let entry = RUNS
        .lock()
        .ok()
        .and_then(|mut g| g.as_mut().and_then(|m| m.remove(&handle)));
    if let Some((run, worker)) = entry {
        run.cancel.store(true, Ordering::Relaxed);
        let _ = worker.join();
    }
}

/// numpy's float32 -> float16 (proxy.rs) of `n` values, for the comparison with numpy.
///
/// # Safety
/// `src` and `dst` hold `n` values.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_half(n: usize, src: *const u32, dst: *mut u16) -> i32 {
    guarded(|| {
        let s = std::slice::from_raw_parts(src, n);
        let d = std::slice::from_raw_parts_mut(dst, n);
        for (o, &v) in d.iter_mut().zip(s) {
            *o = proxy::f32_to_f16(f32::from_bits(v));
        }
        0
    })
}

// --------------------------------------------------------------------------------- mips
/// `dds.bleed_rgb` (mips.rs) of an h x w x c uint8 image (rows `stride` bytes apart, texels `px`
/// bytes apart, channels next to each other); `known`: h x w (1 known). Writes h x w x c.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_bleed(
    rgb: *const u8,
    stride: usize,
    px: usize,
    h: usize,
    w: usize,
    c: usize,
    known: *const u8,
    steps: usize,
    out: *mut u8,
) -> i32 {
    guarded(|| {
        if h == 0 || w == 0 || c == 0 || px < c || stride < px * w {
            return ERR_ARGS;
        }
        if h * w > (1 << 30) {
            return ERR_TOO_LARGE;
        }
        if steps > 250 {
            return ERR_ARGS; // (rings are counted in a byte)
        }
        let rgb = std::slice::from_raw_parts(rgb, stride * (h - 1) + px * (w - 1) + c);
        let known = std::slice::from_raw_parts(known, h * w);
        let out = std::slice::from_raw_parts_mut(out, h * w * c);
        mips::bleed(rgb, stride, px, h, w, c, known, steps, out);
        0
    })
}

/// `dds.mip_chain` (mips.rs) of an h x w RGBA image (contiguous). `flags`: 1 transparent border,
/// 2 bleed, 4 erase (`masks`: every level after the first, h x w each, 1 erased). Writes every
/// level, one after the other, to `out`.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_mip_chain(
    base: *const u8,
    h: usize,
    w: usize,
    threshold: u32,
    flags: u32,
    masks: *const u8,
    steps: usize,
    out: *mut u8,
) -> i32 {
    guarded(|| {
        if h == 0 || w == 0 || threshold > 255 || steps > 250 || h * w > (1 << 30) {
            return ERR_ARGS;
        }
        let sizes = mips::chain_sizes(h, w);
        let erase: Option<Vec<Vec<u8>>> = if flags & 4 != 0 {
            let mut at = 0usize;
            Some(
                sizes[1..]
                    .iter()
                    .map(|&(lh, lw)| {
                        let m = std::slice::from_raw_parts(masks.add(at), lh * lw).to_vec();
                        at += lh * lw;
                        m
                    })
                    .collect(),
            )
        } else {
            None
        };
        let levels = mips::mip_chain(
            std::slice::from_raw_parts(base, h * w * 4),
            h,
            w,
            threshold as u8,
            flags & 1 != 0,
            erase.as_deref(),
            flags & 2 != 0,
            steps,
        );
        let mut at = 0usize;
        for l in levels {
            std::ptr::copy_nonoverlapping(l.as_ptr(), out.add(at), l.len());
            at += l.len();
        }
        0
    })
}

/// `dds.bc5_mip_chain` or (`normal` 1) `normalmap.mip_chain` (mips.rs) of an h x w x c image
/// (contiguous, c >= 2). Writes every level (h x w x 3), one after the other, to `out`.
///
/// # Safety
/// The arrays hold the numbers their sizes say.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_data_chain(
    base: *const u8,
    h: usize,
    w: usize,
    c: usize,
    normal: u32,
    out: *mut u8,
) -> i32 {
    guarded(|| {
        if h == 0 || w == 0 || c < 2 || h * w > (1 << 30) {
            return ERR_ARGS;
        }
        let src = std::slice::from_raw_parts(base, h * w * c);
        let levels = if normal == 2 {
            mips::normal_chain_smooth(src, h, w, c)
        } else if normal != 0 {
            mips::normal_chain(src, h, w, c)
        } else {
            mips::bc5_chain(src, h, w, c)
        };
        let mut at = 0usize;
        for l in levels {
            std::ptr::copy_nonoverlapping(l.as_ptr(), out.add(at), l.len());
            at += l.len();
        }
        0
    })
}

// --------------------------------------------------------------------------------- culling
/// Keep a collision model for fo4gl_cull_cell (cull.rs), without copying it: triangles (`nt` x
/// 9 float32), their radius (float32) and layer (uint8); segments (`ns` x 6), radius and layer;
/// then `nsol` solids: the address of each one's planes (P x 4 float64), P, radius, layer, first
/// triangle, triangle count. Returns a handle (> 0) or an error code.
///
/// # Safety
/// The arrays hold the numbers their counts say and stay alive until fo4gl_cull_model_free.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fo4gl_cull_model(
    nt: usize,
    tris: *const f32,
    tri_r: *const f32,
    tri_l: *const u8,
    ns: usize,
    segs: *const f32,
    seg_r: *const f32,
    seg_l: *const u8,
    nsol: usize,
    plane_at: *const usize,
    plane_count: *const i64,
    solid_r: *const f64,
    solid_l: *const i64,
    solid_first: *const i64,
    solid_count: *const i64,
) -> i64 {
    let mut handle = 0i64;
    let code = guarded(|| {
        if (nt > 0 && (tris.is_null() || tri_r.is_null() || tri_l.is_null()))
            || (ns > 0 && (segs.is_null() || seg_r.is_null() || seg_l.is_null()))
        {
            return ERR_ARGS;
        }
        let mut solids = Vec::with_capacity(nsol);
        if nsol > 0 {
            let (at, k, r, l, f, c) = (
                std::slice::from_raw_parts(plane_at, nsol),
                std::slice::from_raw_parts(plane_count, nsol),
                std::slice::from_raw_parts(solid_r, nsol),
                std::slice::from_raw_parts(solid_l, nsol),
                std::slice::from_raw_parts(solid_first, nsol),
                std::slice::from_raw_parts(solid_count, nsol),
            );
            for i in 0..nsol {
                let layer = match u8::try_from(l[i]) {
                    Ok(v) => v,
                    Err(_) => return ERR_ARGS,
                };
                if f[i] < 0 || c[i] < 0 || k[i] < 0 || (k[i] > 0 && at[i] == 0) {
                    return ERR_ARGS;
                }
                solids.push(cull::Solid {
                    planes: at[i] as *const f64,
                    count_planes: k[i] as usize,
                    radius: r[i],
                    layer,
                    first: f[i] as usize,
                    count: c[i] as usize,
                });
            }
        }
        handle = cull::add_model(cull::Model {
            tris,
            tri_r,
            tri_l,
            nt,
            segs,
            seg_r,
            seg_l,
            ns,
            solids,
        });
        0
    });
    if code != 0 {
        return code as i64;
    }
    handle
}

/// Forget a model kept by fo4gl_cull_model.
#[no_mangle]
pub extern "C" fn fo4gl_cull_model_free(handle: i64) {
    cull::free_model(handle);
}

/// How many models are kept (tests).
#[no_mangle]
pub extern "C" fn fo4gl_cull_models() -> i64 {
    cull::model_count() as i64
}

/// One cell of grass culling (cull.rs): `build_cell_geometry` of `n` placed meshes (`models`:
/// a handle per mesh, -1 for none; `rotation` n x 9, `position` n x 3, `scale` n; the owner of a
/// mesh is its index) on the layers `allowed` (256 bytes), then `CellGeometry.cast` of `np`
/// points (np x 3, world) with one radius, half x and half y each. `dgemm` and `dgemv` are
/// numpy's BLAS functions. Writes the owners to `owner` and to `info`: triangles, segments,
/// solids, geometry seconds, cast seconds. Returns 0 or an error code (reason in `error`).
///
/// # Safety
/// The arrays hold the numbers their counts say; `dgemm` and `dgemv` are the functions.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fo4gl_cull_cell(
    cell_x: i64,
    cell_y: i64,
    n: usize,
    models: *const i64,
    rotation: *const f64,
    position: *const f64,
    scale: *const f64,
    allowed: *const u8,
    np_: usize,
    pts: *const f64,
    radius: *const f64,
    half_x: *const f64,
    half_y: *const f64,
    height: f64,
    depth: f64,
    mode: u32,
    dgemm: usize,
    dgemv: usize,
    owner: *mut i64,
    info: *mut f64,
    error: *mut u8,
    error_cap: usize,
) -> i32 {
    let mut message = String::new();
    let code = guarded(|| {
        if dgemm == 0 || dgemv == 0 || mode > 2 {
            return ERR_ARGS;
        }
        let blas = cull::Blas {
            dgemm: std::mem::transmute::<usize, cull::Dgemm>(dgemm),
            dgemv: std::mem::transmute::<usize, cull::Dgemv>(dgemv),
        };
        let handles = if n == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(models, n)
        };
        let got = match cull::get_models(handles) {
            Some(g) => g,
            None => {
                message = "a model handle is not known".into();
                return ERR_ARGS;
            }
        };
        let (rot, pos, sc) = if n == 0 {
            (&[][..], &[][..], &[][..])
        } else {
            (
                std::slice::from_raw_parts(rotation, 9 * n),
                std::slice::from_raw_parts(position, 3 * n),
                std::slice::from_raw_parts(scale, n),
            )
        };
        let mut inst = Vec::with_capacity(n);
        for (i, m) in got.into_iter().enumerate() {
            if let Some(model) = m {
                let mut r = [0.0; 9];
                r.copy_from_slice(&rot[9 * i..9 * i + 9]);
                inst.push(cull::Instance {
                    model,
                    rotation: r,
                    position: [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]],
                    scale: sc[i],
                    owner: i as i64,
                });
            }
        }
        let mut allow = [false; 256];
        for (k, a) in std::slice::from_raw_parts(allowed, 256).iter().enumerate() {
            allow[k] = *a != 0;
        }
        let t0 = std::time::Instant::now();
        let g = match cull::build(cell_x, cell_y, &inst, &allow, &blas, [cull::MARGIN; 4]) {
            Ok(g) => g,
            Err(e) => {
                message = e;
                return ERR_ARGS;
            }
        };
        let t1 = std::time::Instant::now();
        let out = if np_ == 0 {
            &mut [][..]
        } else {
            std::slice::from_raw_parts_mut(owner, np_)
        };
        if np_ > 0 {
            let r = cull::cast(
                &g,
                cell_x,
                cell_y,
                std::slice::from_raw_parts(pts, 3 * np_),
                height,
                depth,
                mode,
                std::slice::from_raw_parts(radius, np_),
                std::slice::from_raw_parts(half_x, np_),
                std::slice::from_raw_parts(half_y, np_),
                out,
            );
            if let Err(e) = r {
                message = e;
                return ERR_ARGS;
            }
        }
        let t2 = std::time::Instant::now();
        let info = std::slice::from_raw_parts_mut(info, 5);
        info[0] = g.tri_r.len() as f64;
        info[1] = g.seg_r.len() as f64;
        info[2] = g.solid_r.len() as f64;
        info[3] = (t1 - t0).as_secs_f64();
        info[4] = (t2 - t1).as_secs_f64();
        0
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
    }
    code
}

/// The sealed-space test of one cell (seal.rs, `sealed.seal`) in the grid reaching `margins`
/// (4: west, east, south, north) past it: `build_cell_geometry` of `n` placed meshes with those
/// margins (arguments as fo4gl_cull_cell's), `ground` the (nx + 1) x (ny + 1) land heights of
/// `sealed.ground_lattice`, then the `np` points (np x 3, world). With `sky` (sky_n directions,
/// x, y, z each; null for none) the sky test runs too: a covered point the test leaves where
/// fewer than `sky_need` of them get out of the grid is hidden. Writes each point's answer to
/// `answers` (0 open, 1 sealed, 2 undecided, 3 hidden), and to `info`: triangles, segments,
/// solids, geometry seconds, seal seconds, cubes per column, columns filled, free runs, runs
/// visited, the sides the undecided points' pockets reach (bits: west 1, east 2, south 4,
/// north 8), points hidden, cubes looked out of, lines walked, the sky test's seconds (14
/// numbers). Returns 0 or an error code (reason in `error`).
///
/// # Safety
/// The arrays hold the numbers their counts say; `dgemm` and `dgemv` are the functions.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fo4gl_seal_cell(
    cell_x: i64,
    cell_y: i64,
    n: usize,
    models: *const i64,
    rotation: *const f64,
    position: *const f64,
    scale: *const f64,
    allowed: *const u8,
    margins: *const f64,
    ground: *const f64,
    np_: usize,
    pts: *const f64,
    sky: *const f64,
    sky_n: usize,
    sky_need: usize,
    dgemm: usize,
    dgemv: usize,
    answers: *mut u8,
    info: *mut f64,
    error: *mut u8,
    error_cap: usize,
) -> i32 {
    let mut message = String::new();
    let code = guarded(|| {
        if dgemm == 0 || dgemv == 0 || ground.is_null() || margins.is_null() {
            return ERR_ARGS;
        }
        if !sky.is_null() && (sky_n == 0 || sky_need == 0) {
            message = "the sky test needs directions and a count that must get out".into();
            return ERR_ARGS;
        }
        let mut margin = [0.0f64; 4];
        margin.copy_from_slice(std::slice::from_raw_parts(margins, 4));
        let (nx, ny) = match seal::dims(margin) {
            Some(d) => d,
            None => {
                message = format!(
                    "grid margins {margin:?}: not multiples of {} from 0",
                    seal::VOX
                );
                return ERR_ARGS;
            }
        };
        let blas = cull::Blas {
            dgemm: std::mem::transmute::<usize, cull::Dgemm>(dgemm),
            dgemv: std::mem::transmute::<usize, cull::Dgemv>(dgemv),
        };
        let handles = if n == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(models, n)
        };
        let got = match cull::get_models(handles) {
            Some(g) => g,
            None => {
                message = "a model handle is not known".into();
                return ERR_ARGS;
            }
        };
        let (rot, pos, sc) = if n == 0 {
            (&[][..], &[][..], &[][..])
        } else {
            (
                std::slice::from_raw_parts(rotation, 9 * n),
                std::slice::from_raw_parts(position, 3 * n),
                std::slice::from_raw_parts(scale, n),
            )
        };
        let mut inst = Vec::with_capacity(n);
        for (i, m) in got.into_iter().enumerate() {
            if let Some(model) = m {
                let mut r = [0.0; 9];
                r.copy_from_slice(&rot[9 * i..9 * i + 9]);
                inst.push(cull::Instance {
                    model,
                    rotation: r,
                    position: [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]],
                    scale: sc[i],
                    owner: i as i64,
                });
            }
        }
        let mut allow = [false; 256];
        for (k, a) in std::slice::from_raw_parts(allowed, 256).iter().enumerate() {
            allow[k] = *a != 0;
        }
        let t0 = std::time::Instant::now();
        let g = match cull::build(cell_x, cell_y, &inst, &allow, &blas, margin) {
            Ok(g) => g,
            Err(e) => {
                message = e;
                return ERR_ARGS;
            }
        };
        let t1 = std::time::Instant::now();
        let lattice = std::slice::from_raw_parts(ground, (nx + 1) * (ny + 1));
        let (points, out) = if np_ == 0 {
            (&[][..], &mut [][..])
        } else {
            (
                std::slice::from_raw_parts(pts, 3 * np_),
                std::slice::from_raw_parts_mut(answers, np_),
            )
        };
        let dirs = if sky.is_null() {
            None
        } else {
            Some((std::slice::from_raw_parts(sky, 3 * sky_n), sky_need))
        };
        let got = seal::seal(&g, cell_x, cell_y, lattice, points, margin, dirs, out);
        let t2 = std::time::Instant::now();
        let info = std::slice::from_raw_parts_mut(info, 14);
        info[0] = g.tri_r.len() as f64;
        info[1] = g.seg_r.len() as f64;
        info[2] = g.solid_r.len() as f64;
        info[3] = (t1 - t0).as_secs_f64();
        info[4] = (t2 - t1).as_secs_f64();
        info[5] = got.layers as f64;
        info[6] = got.columns as f64;
        info[7] = got.runs as f64;
        info[8] = got.visits as f64;
        info[9] = got.sides as f64;
        info[10] = got.hidden as f64;
        info[11] = got.sky_cubes as f64;
        info[12] = got.sky_lines as f64;
        info[13] = got.sky_seconds;
        0
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
    }
    code
}

/// The collision record of one NIF (collision.rs) for `collision_rust.py`. Returns its size,
/// copied to `out` when `cap` is at least that (call again with more room otherwise), or an
/// error code with the reason in `error` (the Python code then reads the mesh).
///
/// # Safety
/// `data` holds `len` bytes, `out` has room for `cap`, `error` for `error_cap`.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_collision_parse(
    data: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut size = 0i64;
    let mut message = String::new();
    let code = guarded(|| {
        let d = if len == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(data, len)
        };
        match collision::parse(d) {
            Ok(rec) => {
                if !out.is_null() && cap >= rec.len() {
                    std::ptr::copy_nonoverlapping(rec.as_ptr(), out, rec.len());
                }
                size = rec.len() as i64;
                0
            }
            Err(e) => {
                message = e;
                ERR_ARGS
            }
        }
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    size
}

/// LOD density's read of the grass cache (gidread.rs): `request` as `rust.py` packs it.
/// Returns a handle for fo4gl_plugin_result / fo4gl_plugin_free, or an error code with the
/// reason in `error`.
///
/// # Safety
/// `request` holds `len` bytes; `error` has room for `error_cap`.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_lod_read(
    request: *const u8,
    len: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut handle = 0i64;
    let mut message = String::new();
    let code = guarded(|| {
        let run = || -> Result<Vec<u8>, String> {
            let req = gidread::parse_request(std::slice::from_raw_parts(request, len))?;
            gidread::read(&req)
        };
        match run() {
            Ok(blob) => {
                handle = NEXT.fetch_add(1, Ordering::Relaxed);
                RESULTS
                    .lock()
                    .unwrap()
                    .get_or_insert_with(HashMap::new)
                    .insert(handle, blob);
                0
            }
            Err(e) => {
                message = e;
                ERR_ARGS
            }
        }
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    handle
}

/// LOD density's write of the LOD's copy of the cache (gidwrite.rs): `request` as `rust.py`
/// packs it, `mask` its items' keep masks (a byte per blade). `left[i]` becomes 1 for an item
/// left to Python, the first one's reason in `error`. Returns the items written, or an error
/// code (nothing was written) with the reason in `error`.
///
/// # Safety
/// `request` holds `len` bytes, `mask` `mask_len`, `left` `left_len`; `error` has room for
/// `error_cap`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fo4gl_lod_write(
    request: *const u8,
    len: usize,
    mask: *const u8,
    mask_len: usize,
    left: *mut u8,
    left_len: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut message = String::new();
    let mut written = 0i64;
    let code = guarded(|| {
        let masks: &[u8] = if mask_len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(mask, mask_len)
        };
        match gidwrite::parse_request(std::slice::from_raw_parts(request, len), mask_len) {
            Ok(req) if req.items.len() <= left_len => {
                let left = std::slice::from_raw_parts_mut(left, left_len);
                let (n, first) = gidwrite::write(&req, masks, left);
                written = n as i64;
                message = first;
                0
            }
            Ok(_) => {
                message = "fewer left bytes than items".into();
                ERR_ARGS
            }
            Err(e) => {
                message = e;
                ERR_ARGS
            }
        }
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    if !message.is_empty() {
        put_error(&message, error, error_cap);
    }
    written
}

/// The asset staging's inventory of the grass cache (inventory.rs): `request` as `rust.py` packs
/// it. Returns a handle for fo4gl_plugin_result / fo4gl_plugin_free, or an error code with the
/// reason in `error`.
///
/// # Safety
/// `request` holds `len` bytes; `error` has room for `error_cap`.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_inventory_read(
    request: *const u8,
    len: usize,
    error: *mut u8,
    error_cap: usize,
) -> i64 {
    let mut handle = 0i64;
    let mut message = String::new();
    let code = guarded(|| {
        let run = || -> Result<Vec<u8>, String> {
            let req = inventory::parse_request(std::slice::from_raw_parts(request, len))?;
            inventory::read(&req)
        };
        match run() {
            Ok(blob) => {
                handle = NEXT.fetch_add(1, Ordering::Relaxed);
                RESULTS
                    .lock()
                    .unwrap()
                    .get_or_insert_with(HashMap::new)
                    .insert(handle, blob);
                0
            }
            Err(e) => {
                message = e;
                ERR_ARGS
            }
        }
    });
    if code != 0 {
        put_error(
            if message.is_empty() {
                "a panic in the library"
            } else {
                &message
            },
            error,
            error_cap,
        );
        return code as i64;
    }
    handle
}

/// float16 -> float64 as LOD density's read converts them (gidread.rs), for the comparison with
/// numpy.
///
/// # Safety
/// `src` and `dst` hold `n` values.
#[no_mangle]
pub unsafe extern "C" fn fo4gl_half_to_double(n: usize, src: *const u16, dst: *mut f64) -> i32 {
    guarded(|| {
        let s = std::slice::from_raw_parts(src, n);
        let d = std::slice::from_raw_parts_mut(dst, n);
        for (o, &v) in d.iter_mut().zip(s) {
            *o = gidread::f16_to_f64(v);
        }
        0
    })
}
