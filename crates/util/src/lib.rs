// This code is part of Qiskit.
//
// (C) Copyright IBM 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::env;

pub mod dyn_types;
#[cfg(feature = "py")]
pub mod py;

/// Set the global allocator centrally for both `cext` and `pyext`, so that Cargo feature
/// unification detects that the `global_mimalloc` features on both of them can be safely combined.
/// This is useful for the `--all-features` flag in things like Clippy.
#[cfg(feature = "global_mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// A common type alias to use IndexMap with Qiskit's default hasher all
/// internal crate usage of IndexMap should use this instead of the indexmap
/// crate directly.
#[allow(clippy::disallowed_types)]
pub type IndexMap<K, V> = indexmap::IndexMap<K, V, foldhash::fast::RandomState>;

/// A common type alias to use IndexSet with Qiskit's default hasher all
/// internal crate usage of IndexSet should use this instead of the indexmap
/// crate directly.
#[allow(clippy::disallowed_types)]
pub type IndexSet<V> = indexmap::IndexSet<V, foldhash::fast::RandomState>;

pub mod complex {
    use num_complex::Complex64;

    // This is a very conservative version of an abbreviation for constructing new Complex64.
    // A couple of alternatives to this function are
    // `c64<T: Into<f64>, V: Into<f64>>(re: T, im: V) -> Complex64`
    // Disadvantages are:
    //  1. Some people don't like that this allows things like `c64(1, 0)`. Presumably,
    //     they prefer a more explicit construction.
    //  2. This will not work in `const` and `static` constructs.
    // Another alternative is
    //   macro_rules! c64 {
    //       ($re: expr, $im: expr $(,)*) => {
    //           Complex64::new($re as f64, $im as f64)
    //       };
    // Advantages: This allows things like `c64!(1, 2.0)`, including in
    // `static` and `const` constructs.
    //  Disadvantages:
    //  1. Three characters `c64!` rather than two `c64`.
    //  2. Some people prefer the opposite of the advantages, i.e. more explicitness.
    /// Create a new [`Complex<f64>`]
    #[inline(always)]
    pub const fn c64(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    // Use prefix `C_` to distinguish from real, for example
    pub const C_ZERO: Complex64 = c64(0., 0.);
    pub const C_ONE: Complex64 = c64(1., 0.);
    pub const C_M_ONE: Complex64 = c64(-1., 0.);
    pub const IM: Complex64 = c64(0., 1.);
    pub const M_IM: Complex64 = c64(0., -1.);
}

pub mod alias {
    use num_complex::Complex64;

    pub type GateArray0Q = [[Complex64; 1]; 1];
    pub type GateArray1Q = [[Complex64; 2]; 2];
    pub type GateArray2Q = [[Complex64; 4]; 4];
    pub type GateArray3Q = [[Complex64; 8]; 8];
    pub type GateArray4Q = [[Complex64; 16]; 16];
}

#[inline]
pub fn getenv_use_multiple_threads() -> bool {
    let no_threads = env::var("QISKIT_NO_THREADS")
        .unwrap_or_else(|_| "FALSE".to_string())
        .to_uppercase()
        == "TRUE";
    let parallel_context = env::var("QISKIT_IN_PARALLEL")
        .unwrap_or_else(|_| "FALSE".to_string())
        .to_uppercase()
        == "TRUE";
    let force_threads = env::var("QISKIT_FORCE_THREADS")
        .unwrap_or_else(|_| "FALSE".to_string())
        .to_uppercase()
        == "TRUE";
    if no_threads {
        false
    } else {
        !parallel_context || force_threads
    }
}

#[cfg(test)]
mod test {
    use super::getenv_use_multiple_threads;
    use std::env;
    use std::sync::Mutex;

    const MULTIPROC: &str = "QISKIT_IN_PARALLEL";
    const FORCE_THREADS: &str = "QISKIT_FORCE_THREADS";
    const NO_THREADS: &str = "QISKIT_NO_THREADS";

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_use_multiple_threads_default() {
        let locked = TEST_LOCK.lock().unwrap();
        // Default to true when runningi
        assert!(getenv_use_multiple_threads());
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_multiproc() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(MULTIPROC, "TRUE") };
        // In a multiprocessing context we should not use threading
        assert!(!getenv_use_multiple_threads());
        unsafe { env::remove_var(MULTIPROC) };
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_multiproc_force_threads() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(MULTIPROC, "TRUE") };
        unsafe { env::set_var(FORCE_THREADS, "TRUE") };
        // In a multiprocessing context with force threading set we use threading
        assert!(getenv_use_multiple_threads());
        unsafe { env::remove_var(MULTIPROC) };
        unsafe { env::remove_var(FORCE_THREADS) };
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_force_threads() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(FORCE_THREADS, "TRUE") };
        // Use threading if only force threads is set
        assert!(getenv_use_multiple_threads());
        unsafe { env::remove_var(FORCE_THREADS) };
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_multiproc_force_threads_and_no_threads() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(MULTIPROC, "TRUE") };
        unsafe { env::set_var(FORCE_THREADS, "TRUE") };
        unsafe { env::set_var(NO_THREADS, "TRUE") };
        // Don't use threading if in multiproc, force threads are set, and no threads is set
        assert!(!getenv_use_multiple_threads());
        unsafe { env::remove_var(MULTIPROC) };
        unsafe { env::remove_var(FORCE_THREADS) };
        unsafe { env::remove_var(NO_THREADS) };
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_force_threads_and_no_threads() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(FORCE_THREADS, "TRUE") };
        unsafe { env::set_var(NO_THREADS, "TRUE") };
        // If force threads and no threads are set, don't use threads
        assert!(!getenv_use_multiple_threads());
        unsafe { env::remove_var(FORCE_THREADS) };
        unsafe { env::remove_var(NO_THREADS) };
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_multiproc_and_no_threads() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(MULTIPROC, "TRUE") };
        unsafe { env::set_var(NO_THREADS, "TRUE") };
        // If in multiproc and no threads is set don't use threads
        assert!(!getenv_use_multiple_threads());
        unsafe { env::remove_var(MULTIPROC) };
        unsafe { env::remove_var(NO_THREADS) };
        drop(locked);
    }

    #[test]
    fn test_use_multiple_threads_no_threads() {
        let locked = TEST_LOCK.lock().unwrap();
        unsafe { env::set_var(NO_THREADS, "TRUE") };
        // If no threads is set don't use threads
        assert!(!getenv_use_multiple_threads());
        unsafe { env::remove_var(NO_THREADS) };
        drop(locked);
    }
}
