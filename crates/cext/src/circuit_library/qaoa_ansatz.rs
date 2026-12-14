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

use crate::pointers::ExposesOwnedPointers;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit_library::qaoa_ansatz::qaoa_ansatz;
use qiskit_quantum_info::sparse_observable::SparseObservable;

/// @ingroup QkCircuitLibrary
/// Build a parameterized QAOA ansatz circuit for a given cost Hamiltonian.
///
/// The circuit alternates cost and mixer evolution blocks for the
/// specified number of repetitions. Independent symbolic parameters
/// are generated for the cost and mixer evolutions in each repetition.
/// Parameters that are not used by the resulting circuit, for example
/// due to zero-valued observables, may be absent.
///
/// The initial state is prepared by applying Hadamard gates to all qubits.
/// This is an eigenstate corresponding to the largest eigenvalue of the
/// default mixer, which is the sum of single-qubit Pauli-X operators.
///
/// When a custom mixer is supplied, the initial state is not automatically
/// adapted to that mixer.
///
/// The cost and mixer observables must have real coefficients. Pauli and
/// projector terms supported by the underlying sparse-observable evolution
/// synthesis are accepted.
///
/// Evolution blocks are constructed by applying individual term evolutions
/// in observable iteration order. This is exact for commuting terms and
/// corresponds to a first-order product formula for noncommuting terms.
///
/// The cost and mixer observables are borrowed for the duration of this call.
/// The caller retains ownership of both observables.
///
/// @param cost The cost Hamiltonian. A NULL pointer causes the function to return NULL.
/// @param reps Number of QAOA repetitions. Must be at least 1.
/// @param insert_barriers Whether to insert barriers between cost and mixer
///        evolution blocks and between consecutive repetitions.
/// @param mixer Optional mixer Hamiltonian. May be NULL to use the default X mixer.
///
/// @return A newly allocated QkCircuit on success, which the caller must free
///         using :c:func:`qk_circuit_free`. Returns NULL if the cost is NULL, reps is zero,
///         either observable contains non-real coefficients, the cost and mixer
///         have different qubit counts, or circuit construction fails.
///
/// # Example
/// ```c
/// QkObs *cost = qk_obs_zero(2);
///
/// QkBitTerm bits[2] = {QkBitTerm_Z, QkBitTerm_Z};
/// uint32_t indices[2] = {0, 1};
/// QkObsTerm term = {
///     (QkComplex64){1.0, 0.0}, 2, bits, indices, 2
/// };
/// qk_obs_add_term(cost, &term);
///
/// QkCircuit *qc = qk_circuit_library_qaoa_ansatz(cost, 2, false, NULL);
///
/// qk_circuit_free(qc);
/// qk_obs_free(cost);
/// ```
///
/// # Safety
///
/// Any non-null input pointer must point to a valid, properly aligned QkObs
/// that remains readable and is not mutably aliased for the duration of
/// this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_library_qaoa_ansatz(
    cost: Option<&SparseObservable>,
    reps: u32,
    insert_barriers: bool,
    mixer: Option<&SparseObservable>,
) -> *mut CircuitData {
    let Some(cost) = cost else {
        return std::ptr::null_mut();
    };

    qaoa_ansatz(cost, reps as usize, insert_barriers, mixer)
        .map(ExposesOwnedPointers::into_leaked)
        .unwrap_or_else(|_| std::ptr::null_mut())
}
