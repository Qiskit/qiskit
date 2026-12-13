// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit_library::qaoa_ansatz::qaoa_ansatz;
use qiskit_quantum_info::sparse_observable::SparseObservable;

/// @ingroup QkCircuitLibrary
/// Build a *parameterized* QAOA ansatz circuit for a given cost Hamiltonian.
///
/// This creates symbolic parameters internally (`γ[k]`, `β[k]`) and returns a circuit
/// with unbound parameters.
///
/// @param cost  Pointer to a valid `SparseObservable` cost Hamiltonian. Must be non-NULL.
/// @param reps  Number of QAOA layers (p). Must be >= 1.
/// @param insert_barriers  If true, insert barriers between cost/mixer blocks and between layers.
/// @param mixer  Optional mixer Hamiltonian. May be NULL to use the default `Σ_i X_i`.
///
/// @return A newly allocated `QkCircuit*` (caller must free with `qk_circuit_free`),
///         or NULL on invalid input or if circuit construction fails.
///
/// # Safety
/// - `cost` must be a valid pointer to a `SparseObservable` created by the Rust library
///   and alive for the duration of this call.
/// - If `mixer` is non-NULL, it must also be a valid pointer to a `SparseObservable`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_library_qaoa_ansatz(
    cost: *const SparseObservable,
    reps: u32,
    insert_barriers: bool,
    mixer: *const SparseObservable,
) -> *mut CircuitData {
    if reps == 0 {
        return std::ptr::null_mut();
    }

    // SAFETY: `cost` is a raw pointer from C. We check for NULL and only borrow it for this call.
    // If non-NULL, it must point to a valid SparseObservable allocated by Rust and alive for this call.
    let cost = match unsafe { cost.as_ref() } {
        Some(cost) => cost,
        None => return std::ptr::null_mut(),
    };

    // SAFETY: `mixer` may be NULL, which maps to None. If non-NULL, it must be valid for this call.
    let mixer = unsafe { mixer.as_ref() };

    match qaoa_ansatz(cost, reps as usize, insert_barriers, mixer) {
        Ok(circuit) => Box::into_raw(Box::new(circuit)),
        Err(_) => std::ptr::null_mut(),
    }
}
