//! Work split over scoped threads. Every piece writes only its own part of the result, so the
//! result is the same for any number of threads.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A raw pointer that threads may share: each thread writes only the indices of its own pieces.
#[derive(Clone, Copy)]
pub struct Shared<T>(pub *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(v: &mut [T]) -> Self {
        Shared(v.as_mut_ptr())
    }
    /// # Safety
    /// `i` is in bounds and no other thread touches it.
    #[inline]
    pub unsafe fn write(self, i: usize, value: T) {
        *self.0.add(i) = value;
    }
    /// # Safety
    /// `i` is in bounds and no other thread writes it.
    #[inline]
    pub unsafe fn get(self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// `f(start, stop)` over `[0, n)` in pieces of at least `min_piece`, on up to `threads` threads.
pub fn ranges<F: Fn(usize, usize) + Sync>(n: usize, threads: usize, min_piece: usize, f: F) {
    if n == 0 {
        return;
    }
    let threads = threads.max(1);
    if threads == 1 || n < 2 * min_piece.max(1) {
        f(0, n);
        return;
    }
    let step = min_piece.max(n.div_ceil(4 * threads));
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(n.div_ceil(step)) {
            s.spawn(|| loop {
                let start = next.fetch_add(step, Ordering::Relaxed);
                if start >= n {
                    break;
                }
                f(start, (start + step).min(n));
            });
        }
    });
}

/// `f(i)` for every item `0..n` on up to `threads` threads, the items handed out one at a time
/// in order; the results come back in item order.
pub fn items<R: Send, F: Fn(usize) -> R + Sync>(n: usize, threads: usize, f: F) -> Vec<R> {
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, R)>> = Vec::new();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut got = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        got.push((i, f(i)));
                    }
                    got
                })
            })
            .collect();
        for h in handles {
            parts.push(h.join().expect("worker thread"));
        }
    });
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for part in parts {
        for (i, r) in part {
            out[i] = Some(r);
        }
    }
    out.into_iter()
        .map(|r| r.expect("every item done"))
        .collect()
}
