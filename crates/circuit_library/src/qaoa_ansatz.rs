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

//! QAOA ansatz circuit construction.
//!
//! This module builds a QAOA circuit as [`CircuitData`] for a cost Hamiltonian expressed as a
//! [`SparseObservable`].
//!
//! The circuit is constructed as:
//!
//! 1. Initial state preparation using Hadamard gates on all qubits,
//!    producing `|+>^{⊗n}`.
//! 2. `reps` alternating applications of:
//!    - cost evolution `exp(-i * γ_k * C)`
//!    - mixer evolution `exp(-i * β_k * B)`
//!
//! The initial state is the maximum-eigenvalue eigenstate of the default X mixer.
//! When using a custom mixer, the initial state remains unchanged.
//!
//! Cost and optional custom mixer evolutions are compiled term-by-term using
//! [`qiskit_synthesis::pauli_evolution::sparse_term_evolution`], which synthesizes
//! supported sparse-observable term evolutions into circuit instructions.
//!
//! # Semantics note: term-by-term product decomposition
//! For an observable `H = Σ_k c_k P_k`, this implementation builds the evolution block as a product
//! of term evolutions `Π_k exp(-i * t * c_k P_k)` in the iteration order of [`SparseObservable`].
//! This is exact when all terms commute; otherwise it corresponds to a first-order product-formula
//! decomposition with the chosen ordering.
//!
//! # Scope
//! - Supports observable terms accepted by the underlying Pauli-evolution synthesis.
//! - Requires real coefficients.
//! - Supports the default X-mixer or a custom mixer observable.
//! - Optionally inserts barriers between QAOA evolution blocks.

use num_complex::Complex64;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::operations::{self, Param, StandardGate, multiply_param, radd_param};
use qiskit_circuit::packed_instruction::PackedOperation;
use qiskit_circuit::parameter::{
    parameter_expression::ParameterExpression, symbol_expr::SymbolVector,
};
use qiskit_circuit::{Clbit, Qubit};
use qiskit_quantum_info::sparse_observable::SparseObservable;
use qiskit_synthesis::pauli_evolution::{CXStructure, sparse_term_evolution};
use smallvec::{SmallVec, smallvec};
use thiserror::Error;

type Instruction = (
    PackedOperation,
    SmallVec<[Param; 3]>,
    Vec<Qubit>,
    Vec<Clbit>,
);

/// Errors returned by QAOA circuit construction.
#[derive(Debug, Error)]
pub enum QaoaError {
    /// `reps` must be at least 1 for this builder API.
    #[error("reps must be >= 1")]
    RepsMustBePositive,

    /// Mixer qubit count mismatch.
    #[error("mixer num_qubits ({mixer}) does not match cost num_qubits ({cost}).")]
    NumQubitsMismatch { cost: u32, mixer: u32 },

    /// A term has an imaginary coefficient; supports only real coefficients.
    #[error(
        "term {term_index} has non-real coefficient {coeff:?} (only real coefficients supported.)"
    )]
    NonRealCoefficient { term_index: usize, coeff: Complex64 },

    /// CircuitData construction failed (internal error).
    #[error("failed to build CircuitData: {err}")]
    CircuitDataBuildFailed { err: String },
}

/// Construct a *parameterized* QAOA ansatz circuit (parameters created internally).
///
/// Independent symbolic parameters `γ[k]` and `β[k]` are generated for each
/// repetition. Parameters that are not used by the resulting circuit,
/// for example due to zero-valued observables, may be absent.
pub fn qaoa_ansatz(
    cost: &SparseObservable,
    reps: usize,
    insert_barriers: bool,
    mixer: Option<&SparseObservable>,
) -> Result<CircuitData, QaoaError> {
    if reps == 0 {
        return Err(QaoaError::RepsMustBePositive);
    }

    // Validate that the cost and mixer contain only real coefficients.
    validate_real_coefficients(cost)?;
    if let Some(m) = mixer {
        validate_real_coefficients(m)?;
    }

    let gammas: Vec<Param> = SymbolVector::new("γ".to_string(), reps)
        .iter()
        .map(|sym| Param::ParameterExpression(ParameterExpression::from_symbol(sym).into()))
        .collect();

    let betas: Vec<Param> = SymbolVector::new("β".to_string(), reps)
        .iter()
        .map(|sym| Param::ParameterExpression(ParameterExpression::from_symbol(sym).into()))
        .collect();

    let n = cost.num_qubits();

    if let Some(m) = mixer {
        let m_n = m.num_qubits();
        if m_n != n {
            return Err(QaoaError::NumQubitsMismatch {
                cost: n,
                mixer: m_n,
            });
        }
    }

    let empty_clbits: Vec<Clbit> = Vec::new();
    let mut global_phase = Param::Float(0.0);

    let barrier = barrier_instruction(n, &empty_clbits);

    let mut insts: Vec<Instruction> = Vec::new();

    // Initial state: |+>^n.
    insts.extend((0..n).map(|q| {
        (
            StandardGate::H.into(),
            smallvec![],
            vec![Qubit(q)],
            empty_clbits.clone(),
        )
    }));

    for layer in 0..reps {
        append_observable_evolution(&mut insts, cost, gammas[layer].clone(), &mut global_phase);

        if insert_barriers {
            insts.push(barrier.clone());
        }

        match mixer {
            None => {
                // Default mixer B = Σ_i X_i.
                // Since RX(θ) = exp(-i θX/2), exp(-i βX) is implemented as RX(2β).
                let angle = multiply_param(&betas[layer], 2.0);
                insts.extend((0..n).map(|q| {
                    (
                        StandardGate::RX.into(),
                        smallvec![angle.clone()],
                        vec![Qubit(q)],
                        empty_clbits.clone(),
                    )
                }));
            }
            Some(m) => {
                append_observable_evolution(&mut insts, m, betas[layer].clone(), &mut global_phase);
            }
        }

        if insert_barriers && layer + 1 < reps {
            insts.push(barrier.clone());
        }
    }

    let iter = insts.into_iter().map(Ok);

    let circuit = CircuitData::from_packed_operations(n, 0, iter, global_phase)
        .map_err(|e| QaoaError::CircuitDataBuildFailed { err: e.to_string() })?;

    Ok(circuit)
}

/// Append a compiled time-evolution block for `obs` under parameter `t`.
///
/// This compiles `exp(-i * t * obs)` by iterating over all terms `c_k P_k` in `obs` and appending
/// an evolution for each term using [`sparse_term_evolution`].
///
/// # Parameter convention
/// Qiskit’s Pauli-rotation gates satisfy `R_P(θ) = exp(-i θ/2 P)`. Therefore, to implement
/// `exp(-i * t * c_k * P_k)`, we pass `θ = 2 * t * c_k` into the term synthesis.
///
/// # Global phase
/// Identity-only terms contribute only a global phase and do not emit gates. These contributions
/// are accumulated into `global_phase`.
fn append_observable_evolution(
    out: &mut Vec<Instruction>,
    obs: &SparseObservable,
    t: Param,
    global_phase: &mut Param,
) {
    for term in obs.iter() {
        let coeff = term.coeff;

        if coeff.re == 0.0 {
            continue;
        }

        // For Pauli rotations, Qiskit uses
        // R{P}(θ) = exp(-i θ/2 * P). We want exp(-i t * coeff * P),
        // so set θ = 2 * t * coeff.
        let angle = multiply_param(&t, 2.0 * coeff.re);

        // Identity term: contributes only global phase.
        // We add (-0.5 * angle) = -(t * coeff), matching pauli_evolution.rs convention.
        if term.indices.is_empty() {
            *global_phase = radd_param(global_phase.clone(), multiply_param(&angle, -0.5));
            continue;
        }

        // Convert the term's bit_terms into a Pauli label string like "ZZX".
        // Indices are already the qubit positions for those non-identity operators.
        let pauli = term
            .bit_terms
            .iter()
            .map(|bit| bit.py_label())
            .collect::<String>();

        let indices: Vec<u32> = term.indices.to_vec();

        let evo = sparse_term_evolution(
            pauli.as_str(),
            indices,
            angle,
            /*phase_gate_for_paulis=*/ false,
            CXStructure::Chain,
        );
        out.extend(evo);
    }
}

/// Validate that `obs` contains only real coefficients.
///
/// QAOA cost and mixer operators are Hamiltonians. The evolution path below
/// constructs rotation angles from the real part of each coefficient, so a
/// nonzero imaginary component cannot be represented without changing the
/// operator semantics.
fn validate_real_coefficients(obs: &SparseObservable) -> Result<(), QaoaError> {
    for (term_index, term) in obs.iter().enumerate() {
        let coeff = term.coeff;
        if coeff.im != 0.0 {
            return Err(QaoaError::NonRealCoefficient { term_index, coeff });
        }
    }
    Ok(())
}

/// Construct a reusable barrier instruction over all `n` qubits.
#[inline]
fn barrier_instruction(n: u32, empty_clbits: &[Clbit]) -> Instruction {
    (
        PackedOperation::from_standard_instruction(operations::StandardInstruction::Barrier(n)),
        smallvec![],
        (0..n).map(Qubit).collect(),
        empty_clbits.to_vec(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_operation::pauli_evolution::PauliEvolution;
    use approx::assert_abs_diff_eq;
    use ndarray::Array2;
    use num_complex::c64;
    use qiskit_circuit::parameter_table::ParameterUuid;

    /// Construct an observable from a single dense term.
    fn observable(label: &str, coefficient: f64) -> SparseObservable {
        let mut obs = SparseObservable::zero(label.len() as u32);
        obs.add_dense_label(label, c64(coefficient, 0.0)).unwrap();
        obs
    }

    /// Bind numerical values to the circuit's existing symbolic parameters.
    ///
    /// Resolve parameters by name and identity rather than assuming an
    /// alphabetical ordering of beta and gamma.
    fn bind_parameters(circuit: &mut CircuitData, bindings: &[(&str, f64)]) {
        assert_eq!(circuit.parameters().len(), bindings.len());

        let mut values = vec![Param::Float(0.0); bindings.len()];
        let mut assigned = vec![false; bindings.len()];

        for &(name, value) in bindings {
            let symbol = circuit
                .parameter_by_name(name)
                .unwrap_or_else(|| panic!("Missing parameter {name}"));

            let uuid = ParameterUuid::from_symbol(symbol);

            let index = circuit
                .parameters()
                .iter()
                .position(|candidate| ParameterUuid::from_symbol(candidate) == uuid)
                .expect("Parameter must be tracked by the circuit");

            assert!(!assigned[index], "Duplicate binding for {name}");

            values[index] = Param::Float(value);
            assigned[index] = true;
        }

        assert!(assigned.iter().all(|&value| value));

        circuit.assign_parameters_from_slice(&values).unwrap();

        assert!(circuit.parameters().is_empty());
    }

    /// Verify a numerical rotation and its qubit operands.
    fn assert_rotation(
        circuit: &CircuitData,
        index: usize,
        expected_gate: StandardGate,
        expected_angle: f64,
        expected_qubits: &[Qubit],
    ) {
        let inst = circuit.iter().nth(index).unwrap();

        assert_eq!(inst.op.standard_gate(), expected_gate);

        assert_eq!(circuit.qargs_interner().get(inst.qubits), expected_qubits);

        match inst.params_view() {
            [Param::Float(angle)] => {
                assert_abs_diff_eq!(*angle, expected_angle, epsilon = 1e-10);
            }
            params => {
                panic!("Expected a single numerical angle, got {params:?}");
            }
        }
    }

    /// Retrieve the numerical global phase of a bound circuit.
    fn numerical_global_phase(circuit: &CircuitData) -> f64 {
        match circuit.global_phase() {
            Param::Float(phase) => *phase,
            phase => panic!("Expected a numerical global phase, got {phase:?}"),
        }
    }

    /// Compute the complete unitary of a bound single-qubit circuit.
    ///
    /// This includes the circuit's global phase and multiplies
    /// instruction matrices in circuit execution order.
    fn single_qubit_unitary(circuit: &CircuitData) -> Array2<Complex64> {
        assert_eq!(circuit.num_qubits(), 1);
        assert!(circuit.parameters().is_empty());

        let mut unitary = Array2::<Complex64>::eye(2);

        for inst in circuit.iter() {
            assert_eq!(circuit.qargs_interner().get(inst.qubits), &[Qubit(0)]);

            let gate_matrix = inst
                .op
                .standard_gate()
                .matrix(inst.params_view())
                .expect("Expected a numerical standard-gate matrix");

            unitary = gate_matrix.dot(&unitary);
        }

        let phase = numerical_global_phase(circuit);
        let phase_factor = c64(phase.cos(), phase.sin());

        unitary.mapv(|value| value * phase_factor)
    }

    /// Compute an exact Hamiltonian evolution using the native
    /// PauliEvolution matrix implementation.
    fn reference_evolution(obs: &SparseObservable, time: f64) -> Array2<Complex64> {
        PauliEvolution::new(obs.clone(), Param::Float(time))
            .unwrap()
            .to_matrix()
            .unwrap()
    }

    #[test]
    fn test_qaoa_default_mixer_rotation_angles() {
        let cost = observable("Z", 1.5);

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        assert_eq!(circuit.num_qubits(), 1);
        assert_eq!(circuit.iter().len(), 3);

        assert_eq!(
            circuit.iter().next().unwrap().op.standard_gate(),
            StandardGate::H
        );

        assert_rotation(&circuit, 1, StandardGate::RZ, 1.2, &[Qubit(0)]);

        assert_rotation(&circuit, 2, StandardGate::RX, 0.6, &[Qubit(0)]);
    }

    #[test]
    fn test_qaoa_custom_mixer_rotation_angles() {
        let cost = observable("Z", 1.5);
        let mixer = observable("Y", 0.75);

        let mut circuit = qaoa_ansatz(&cost, 1, false, Some(&mixer)).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        assert_eq!(circuit.iter().len(), 3);

        assert_rotation(&circuit, 1, StandardGate::RZ, 1.2, &[Qubit(0)]);

        assert_rotation(&circuit, 2, StandardGate::RY, 0.45, &[Qubit(0)]);
    }

    #[test]
    fn test_qaoa_multiple_repetition_parameters() {
        let cost = observable("Z", 1.5);

        let mut circuit = qaoa_ansatz(&cost, 2, false, None).unwrap();

        assert_eq!(circuit.parameters().len(), 4);

        bind_parameters(
            &mut circuit,
            &[("γ[0]", 0.4), ("β[0]", 0.3), ("γ[1]", -0.2), ("β[1]", 0.7)],
        );

        assert_eq!(circuit.iter().len(), 5);

        assert_rotation(&circuit, 1, StandardGate::RZ, 1.2, &[Qubit(0)]);

        assert_rotation(&circuit, 2, StandardGate::RX, 0.6, &[Qubit(0)]);

        assert_rotation(&circuit, 3, StandardGate::RZ, -0.6, &[Qubit(0)]);

        assert_rotation(&circuit, 4, StandardGate::RX, 1.4, &[Qubit(0)]);
    }

    #[test]
    fn test_qaoa_negative_cost_coefficient() {
        let cost = observable("Z", -0.5);

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        assert_rotation(&circuit, 1, StandardGate::RZ, -0.4, &[Qubit(0)]);

        assert_rotation(&circuit, 2, StandardGate::RX, 0.6, &[Qubit(0)]);
    }

    #[test]
    fn test_qaoa_two_qubit_cost() {
        let cost = observable("ZZ", 1.5);

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        assert_eq!(circuit.num_qubits(), 2);
        assert_eq!(circuit.parameters().len(), 2);

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        assert_eq!(circuit.iter().len(), 5);

        let mut instructions = circuit.iter();

        for qubit in [Qubit(0), Qubit(1)] {
            let inst = instructions.next().unwrap();

            assert_eq!(inst.op.standard_gate(), StandardGate::H);

            assert_eq!(circuit.qargs_interner().get(inst.qubits), &[qubit]);
        }

        assert_rotation(&circuit, 2, StandardGate::RZZ, 1.2, &[Qubit(0), Qubit(1)]);

        assert_rotation(&circuit, 3, StandardGate::RX, 0.6, &[Qubit(0)]);

        assert_rotation(&circuit, 4, StandardGate::RX, 0.6, &[Qubit(1)]);
    }

    #[test]
    fn test_qaoa_identity_cost_global_phase() {
        let cost = observable("I", 1.5);

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        assert_eq!(circuit.parameters().len(), 2);

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        assert_eq!(circuit.iter().len(), 2);

        assert_rotation(&circuit, 1, StandardGate::RX, 0.6, &[Qubit(0)]);

        let phase = numerical_global_phase(&circuit);

        // Compare phases modulo 2π.
        assert_abs_diff_eq!(phase.cos(), (-0.6_f64).cos(), epsilon = 1e-10);

        assert_abs_diff_eq!(phase.sin(), (-0.6_f64).sin(), epsilon = 1e-10);
    }

    #[test]
    fn test_qaoa_identity_phase_accumulation() {
        let cost = observable("I", 1.5);

        let mut circuit = qaoa_ansatz(&cost, 2, false, None).unwrap();

        bind_parameters(
            &mut circuit,
            &[("γ[0]", 0.4), ("β[0]", 0.3), ("γ[1]", 0.7), ("β[1]", -0.2)],
        );

        assert_eq!(circuit.iter().len(), 3);

        let expected_phase = -1.5_f64 * (0.4 + 0.7);
        let phase = numerical_global_phase(&circuit);

        assert_abs_diff_eq!(phase.cos(), expected_phase.cos(), epsilon = 1e-10);

        assert_abs_diff_eq!(phase.sin(), expected_phase.sin(), epsilon = 1e-10);

        assert_rotation(&circuit, 1, StandardGate::RX, 0.6, &[Qubit(0)]);

        assert_rotation(&circuit, 2, StandardGate::RX, -0.4, &[Qubit(0)]);
    }

    #[test]
    fn test_qaoa_noncommuting_cost_term_order() {
        let mut cost = SparseObservable::zero(1);

        cost.add_dense_label("X", c64(0.5, 0.0)).unwrap();
        cost.add_dense_label("Z", c64(1.5, 0.0)).unwrap();

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        assert_eq!(circuit.iter().len(), 4);

        assert_rotation(&circuit, 1, StandardGate::RX, 0.4, &[Qubit(0)]);

        assert_rotation(&circuit, 2, StandardGate::RZ, 1.2, &[Qubit(0)]);

        assert_rotation(&circuit, 3, StandardGate::RX, 0.6, &[Qubit(0)]);
    }

    #[test]
    fn test_qaoa_default_mixer_unitary() {
        let cost = observable("Z", 1.5);
        let mixer = observable("X", 1.0);

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        let actual = single_qubit_unitary(&circuit);

        let h = StandardGate::H.matrix(&[]).unwrap();
        let cost_evolution = reference_evolution(&cost, 0.4);
        let mixer_evolution = reference_evolution(&mixer, 0.3);

        let expected = mixer_evolution.dot(&cost_evolution).dot(&h);

        assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }

    #[test]
    fn test_qaoa_projector_cost_unitary() {
        let cost = observable("+", 1.0);
        let mixer = observable("Y", 0.75);

        let mut circuit = qaoa_ansatz(&cost, 1, false, Some(&mixer)).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        let actual = single_qubit_unitary(&circuit);

        let h = StandardGate::H.matrix(&[]).unwrap();
        let cost_evolution = reference_evolution(&cost, 0.4);
        let mixer_evolution = reference_evolution(&mixer, 0.3);

        let expected = mixer_evolution.dot(&cost_evolution).dot(&h);

        assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }

    #[test]
    fn test_qaoa_identity_cost_unitary() {
        let cost = observable("I", 1.5);
        let mixer = observable("X", 1.0);

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        let actual = single_qubit_unitary(&circuit);

        let h = StandardGate::H.matrix(&[]).unwrap();
        let cost_evolution = reference_evolution(&cost, 0.4);
        let mixer_evolution = reference_evolution(&mixer, 0.3);

        let expected = mixer_evolution.dot(&cost_evolution).dot(&h);

        assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }

    #[test]
    fn test_qaoa_noncommuting_cost_unitary() {
        let mut cost = SparseObservable::zero(1);

        cost.add_dense_label("X", c64(0.5, 0.0)).unwrap();
        cost.add_dense_label("Z", c64(1.5, 0.0)).unwrap();

        let mut circuit = qaoa_ansatz(&cost, 1, false, None).unwrap();

        bind_parameters(&mut circuit, &[("γ[0]", 0.4), ("β[0]", 0.3)]);

        let actual = single_qubit_unitary(&circuit);

        let x_term = observable("X", 0.5);
        let z_term = observable("Z", 1.5);
        let mixer = observable("X", 1.0);

        let h = StandardGate::H.matrix(&[]).unwrap();

        let expected = reference_evolution(&mixer, 0.3)
            .dot(&reference_evolution(&z_term, 0.4))
            .dot(&reference_evolution(&x_term, 0.4))
            .dot(&h);

        assert_abs_diff_eq!(actual, expected, epsilon = 1e-8);
    }
}
