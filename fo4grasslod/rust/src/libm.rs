//! The C runtime's math functions, the ones numpy calls.
//!
//! numpy works out hypot, arccos and the power of float64 numbers with the C runtime of the
//! process: on Windows ucrtbase.dll, elsewhere the system's libm (unless numpy was built with
//! Intel SVML for AVX-512, as on Linux, where its arccos and power differ in the last bit).
//! Rust's own `f64::acos` and friends would come from whatever runtime this library was linked
//! with, so the functions are taken from the same place numpy takes them from, and
//! `rust.py` compares them with numpy on test values before any port uses them.

pub type F1 = unsafe extern "C" fn(f64) -> f64;
pub type F2 = unsafe extern "C" fn(f64, f64) -> f64;
pub type F2f = unsafe extern "C" fn(f32, f32) -> f32;

#[derive(Clone, Copy)]
pub struct Libm {
    pub hypot: F2,
    pub acos: F1,
    pub pow: F2,
    /// powf: numpy's power of float32 numbers
    pub powf: F2f,
}

impl Libm {
    #[inline]
    pub fn hypot(&self, x: f64, y: f64) -> f64 {
        unsafe { (self.hypot)(x, y) }
    }
    #[inline]
    pub fn acos(&self, x: f64) -> f64 {
        unsafe { (self.acos)(x) }
    }
    #[inline]
    pub fn pow(&self, x: f64, y: f64) -> f64 {
        unsafe { (self.pow)(x, y) }
    }
    #[inline]
    pub fn powf(&self, x: f32, y: f32) -> f32 {
        unsafe { (self.powf)(x, y) }
    }
}

#[cfg(windows)]
mod imp {
    use super::{F2f, Libm, F1, F2};
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn find(module: *mut c_void, names: &[&str]) -> *mut c_void {
        for n in names {
            let mut z = n.as_bytes().to_vec();
            z.push(0);
            let p = GetProcAddress(module, z.as_ptr());
            if !p.is_null() {
                return p;
            }
        }
        std::ptr::null_mut()
    }

    pub fn load() -> Option<Libm> {
        unsafe {
            // The universal C runtime numpy and Python use; the API set name is the same DLL.
            let mut module = LoadLibraryW(wide("ucrtbase.dll").as_ptr());
            if module.is_null() {
                module = LoadLibraryW(wide("api-ms-win-crt-math-l1-1-0.dll").as_ptr());
            }
            if module.is_null() {
                return None;
            }
            let hypot = find(module, &["hypot", "_hypot"]);
            let acos = find(module, &["acos"]);
            let pow = find(module, &["pow"]);
            let powf = find(module, &["powf"]);
            if hypot.is_null() || acos.is_null() || pow.is_null() || powf.is_null() {
                return None;
            }
            Some(Libm {
                hypot: std::mem::transmute::<*mut c_void, F2>(hypot),
                acos: std::mem::transmute::<*mut c_void, F1>(acos),
                pow: std::mem::transmute::<*mut c_void, F2>(pow),
                powf: std::mem::transmute::<*mut c_void, F2f>(powf),
            })
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::Libm;

    #[link(name = "m")]
    extern "C" {
        fn hypot(x: f64, y: f64) -> f64;
        fn acos(x: f64) -> f64;
        fn pow(x: f64, y: f64) -> f64;
        fn powf(x: f32, y: f32) -> f32;
    }

    pub fn load() -> Option<Libm> {
        Some(Libm {
            hypot,
            acos,
            pow,
            powf,
        })
    }
}

/// The functions, looked up once (None: the C runtime could not be found).
pub fn get() -> Option<Libm> {
    use std::sync::OnceLock;
    static LIBM: OnceLock<Option<Libm>> = OnceLock::new();
    *LIBM.get_or_init(imp::load)
}

/// `x ** p` as numpy works it out for a float64 array and a Python float: numpy's power loop
/// answers 2, 0.5 and 1 with a square, a square root and a copy, anything else with the C
/// runtime's pow.
#[inline]
pub fn power(m: &Libm, x: f64, p: f64) -> f64 {
    if p == 2.0 {
        x * x
    } else if p == 0.5 {
        x.sqrt()
    } else if p == 1.0 {
        x
    } else {
        m.pow(x, p)
    }
}
