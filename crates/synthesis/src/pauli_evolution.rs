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

use crate::multi_controlled::{synth_mcp_noaux_default, synth_mcrz_noaux};
use qiskit_circuit::{
    Clbit, Qubit,
    circuit_data::CircuitData,
    operations::{Param, StandardGate, multiply_param},
    packed_instruction::PackedOperation,
};
use smallvec::{SmallVec, smallvec};

// custom type for a more readable code
pub type Instruction = (
    PackedOperation,
    SmallVec<[Param; 3]>,
    Vec<Qubit>,
    Vec<Clbit>,
);

/// The shape of the CX network used to propagate the parity of the active qubits onto the
/// qubit carrying the rotation.
///
/// All variants implement the same parity computation and differ only in the resulting
/// circuit's depth and connectivity requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CXStructure {
    /// A chain of CX gates in between neighboring qubits. Uses a linear number of CX gates in
    /// linear depth.
    #[default]
    Chain,
    /// A "fountain" of CX gates all targeting the top qubit. Uses a linear number of CX gates in
    /// linear depth.
    Fountain,
    /// A balanced binary tree ("cascade") of CX gates. Uses a linear number of CX gates in
    /// logarithmic depth.
    Cascade,
}

impl std::str::FromStr for CXStructure {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "chain" => Ok(CXStructure::Chain),
            "fountain" => Ok(CXStructure::Fountain),
            "cascade" => Ok(CXStructure::Cascade),
            _ => Err(format!(
                "Unsupported CX structure: '{s}'. Expected one of 'chain', 'fountain' or 'cascade'."
            )),
        }
    }
}

enum BasePhaseGate {
    RZ,
    Phase,
}

impl From<BasePhaseGate> for StandardGate {
    fn from(gate: BasePhaseGate) -> Self {
        match gate {
            BasePhaseGate::RZ => StandardGate::RZ,
            BasePhaseGate::Phase => StandardGate::Phase,
        }
    }
}

/// Return instructions to implement evolution of Pauli terms and projectors.
///
/// Args:
///     term: The term to evolve as string, e.g. "IXYZ" or "++II".
///     indices: The qubit indices the term acts on, e.g. if given as [0, 1, 2, 3] with the
///         Pauli "IXYZ", then the correspondence is I_0 X_1 Y_2 Z_3.
///     time: The rotation angle. Note that this will directly be used as input of the
///         rotation gate and not be multiplied by a factor of 2 (that should be done before so
///         that this function can remain Rust-only).
///     phase_gate_for_paulis: If ``true``, use the [StandardGate::Phase] instead of
///         [StandardGate::RZ] single-qubit Pauli rotations.
///     cx_structure: The shape of the CX network propagating the parity of the active qubits,
///         see [CXStructure].
///
/// Returns:
///     A pointer to an iterator over standard instructions.
pub fn sparse_term_evolution(
    pauli: &str,
    indices: Vec<u32>,
    time: Param,
    phase_gate_for_paulis: bool,
    cx_structure: CXStructure,
) -> Box<dyn Iterator<Item = Instruction>> {
    // ensure the Pauli has no identity terms
    let binding = pauli.to_lowercase(); // lowercase for convenience
    let active = binding
        .as_str()
        .chars()
        .zip(indices)
        .filter(|(pauli, _)| *pauli != 'i');
    let (paulis, indices): (Vec<char>, Vec<u32>) = active.unzip();

    match (phase_gate_for_paulis, indices.len()) {
        (_, 0) => Box::new(std::iter::empty()),
        (false, 1) => Box::new(single_qubit_evolution(paulis[0], indices[0], time)),
        (false, 2) => two_qubit_evolution(&paulis, &indices, time),
        _ => Box::new(multi_qubit_evolution(
            &paulis,
            &indices,
            time,
            phase_gate_for_paulis,
            cx_structure,
        )),
    }
}

/// Implement a single-qubit Pauli evolution of a Pauli given as char, on a given index and
/// for given time. Note that the time here equals the angle of the rotation and is not
/// multiplied by a factor of 2.
fn single_qubit_evolution(
    pauli: char,
    index: u32,
    time: Param,
) -> Box<dyn Iterator<Item = Instruction>> {
    let qubit = vec![Qubit(index)];

    // We don't need to explicitly cover the |1><1| projector case (which is the Phase gate),
    // which will be handled by the multi-qubit evolution.
    match pauli {
        'x' => Box::new(std::iter::once((
            StandardGate::RX.into(),
            smallvec![time],
            qubit,
            vec![],
        ))),
        'y' => Box::new(std::iter::once((
            StandardGate::RY.into(),
            smallvec![time],
            qubit,
            vec![],
        ))),
        'z' => Box::new(std::iter::once((
            StandardGate::RZ.into(),
            smallvec![time],
            qubit,
            vec![],
        ))),
        _ => Box::new(multi_qubit_evolution(
            &[pauli],
            &[index],
            time,
            false,
            CXStructure::default(),
        )),
    }
}

/// Implement a 2-qubit Pauli evolution of a Pauli string, on a given indices and
/// for given time. Note that the time here equals the angle of the rotation and is not
/// multiplied by a factor of 2.
///
/// If possible, Qiskit's native 2-qubit Pauli rotations are used. Otherwise, the general
/// multi-qubit evolution is called.
fn two_qubit_evolution<'a>(
    pauli: &[char],
    indices: &[u32],
    time: Param,
) -> Box<dyn Iterator<Item = Instruction> + 'a> {
    let qubits = vec![Qubit(indices[0]), Qubit(indices[1])];
    let paulistring: String = pauli.iter().collect();

    // We don't need to explicitly cover the |11><11| projector case (which is the CPhase gate),
    // which will be handled by the multi-qubit evolution. The Paulis need special treatment here
    // since the generic code would use CX-RZ-CX instead of the two-qubit Pauli standard gates.
    match paulistring.as_str() {
        "xx" => Box::new(std::iter::once((
            StandardGate::RXX.into(),
            smallvec![time],
            qubits,
            vec![],
        ))),
        "zx" => Box::new(std::iter::once((
            StandardGate::RZX.into(),
            smallvec![time],
            qubits,
            vec![],
        ))),
        "xz" => Box::new(std::iter::once((
            StandardGate::RZX.into(),
            smallvec![time],
            vec![qubits[1], qubits[0]],
            vec![],
        ))),
        "yy" => Box::new(std::iter::once((
            StandardGate::RYY.into(),
            smallvec![time],
            qubits,
            vec![],
        ))),
        "zz" => Box::new(std::iter::once((
            StandardGate::RZZ.into(),
            smallvec![time],
            qubits,
            vec![],
        ))),
        // Note: all CX structures give the same circuit for a 2-qubit Pauli, so we just
        // use the default here.
        _ => Box::new(multi_qubit_evolution(
            pauli,
            indices,
            time,
            false,
            CXStructure::default(),
        )),
    }
}

/// Implement a multi-qubit evolution. See ``sparse_term_evolution`` detailed docs.
fn multi_qubit_evolution(
    pauli: &[char],
    indices: &[u32],
    time: Param,
    phase_gate_for_paulis: bool,
    cx_structure: CXStructure,
) -> impl Iterator<Item = Instruction> + use<> {
    let mut control_qubits: Vec<Qubit> = Vec::new(); // indices of projectors
    let mut control_states: Vec<bool> = Vec::new(); // +1 projector (true) or -1 projector (false)
    let mut pauli_qubits: Vec<Qubit> = Vec::new(); // indices of Paulis
    let mut basis_change: Vec<Instruction> = Vec::new(); // basis changes for all

    let paulis = ['x', 'y', 'z'];
    let positive = ['+', 'r', '0']; // the +1 eigenstate projectors
    let empty_clbits: Vec<Clbit> = Vec::new(); // convenience def we can clone later on

    // We iterate over the sparse term representation and store the basis-changing Clifford
    // and whether the index is a Pauli or a projector. If the latter, we also store the control
    // state (0 for +1 eigenvalue projector, 1 for -1 eigenvalue projector).
    for (bit_term, index) in pauli.iter().zip(indices.iter()) {
        let q = Qubit(*index);
        match bit_term {
            'x' | '+' | '-' => basis_change.push((
                StandardGate::H.into(),
                smallvec![],
                vec![q],
                empty_clbits.clone(),
            )),
            'y' | 'r' | 'l' => basis_change.push((
                StandardGate::SX.into(),
                smallvec![],
                vec![q],
                empty_clbits.clone(),
            )),
            _ => {}
        };

        if paulis.contains(bit_term) {
            pauli_qubits.push(q);
        } else {
            control_qubits.push(q);
            control_states.push(positive.contains(bit_term));
        }
    }

    // get the inverse basis change: H -> H and SX -> SXdg
    let inverse_basis_change: Vec<Instruction> = basis_change
        .iter()
        .map(|(gate, _, qubit, _)| match gate.standard_gate() {
            StandardGate::H => (
                StandardGate::H.into(),
                smallvec![],
                qubit.clone(),
                empty_clbits.clone(),
            ),
            StandardGate::SX => (
                StandardGate::SXdg.into(),
                smallvec![],
                qubit.clone(),
                empty_clbits.clone(),
            ),
            _ => unreachable!("Invalid basis-changing Clifford."),
        })
        .collect();

    // for the Pauli evolution get the CX propagation up to the first qubit, and down
    let cx_network = match cx_structure {
        CXStructure::Chain => cx_chain,
        CXStructure::Fountain => cx_fountain,
        CXStructure::Cascade => cx_cascade,
    };
    let (chain_up, chain_down) = (
        cx_network(pauli_qubits.clone()),
        cx_network(pauli_qubits.clone()).rev(),
    );

    // Get the Z/phase rotation. If we have more than a single rotation qubit, each projector
    // is implemented as open/closed control of the rotation.
    let rotation = if !pauli_qubits.is_empty() {
        // Here we have at least one Pauli rotation, hence the rotation is an RZ rotation
        // per default (unless the user specified otherwise)
        let params: SmallVec<[Param; 3]> = smallvec![time];
        let base_gate = if phase_gate_for_paulis {
            BasePhaseGate::Phase
        } else {
            BasePhaseGate::RZ
        };

        if control_qubits.is_empty() {
            // simple case: no projectors, so we're done
            let gate: PackedOperation = StandardGate::from(base_gate).into();
            vec![(gate, params, vec![pauli_qubits[0]], empty_clbits.clone())]
        } else {
            // if we have projectors, add controls to the target rotation.
            control_qubits.push(pauli_qubits[0]);
            add_open_control(base_gate, params, &control_qubits, &control_states)
        }
    } else {
        // Here we purely have projectors, meaning the target rotation is a phase gate. Remember
        // we have to adjust the rotation angle to account for the different conventions;
        // RZ(t) = exp(-i t/2 Z) vs. P(t) = diag(1, exp(i t)).
        let params: SmallVec<[Param; 3]> = smallvec![multiply_param(&time, -0.5)];
        add_open_control(
            BasePhaseGate::Phase,
            params,
            &control_qubits,
            &control_states,
        )
    };

    // and finally chain everything together
    basis_change
        .into_iter()
        .chain(chain_down)
        .chain(rotation)
        .chain(chain_up)
        .chain(inverse_basis_change)
}

/// Build a CX chain over the active qubits. E.g. with q_1 inactive, this would return
///
///                    ┌───┐
///     q_0: ──────────┤ X ├
///                    └─┬─┘
///     q_1: ────────────┼──
///               ┌───┐  │
///     q_2: ─────┤ X ├──■──
///          ┌───┐└─┬─┘
///     q_3: ┤ X ├──■───────
///          └─┬─┘
///     q_4: ──■────────────
///
fn cx_chain(qubits: Vec<Qubit>) -> Box<dyn DoubleEndedIterator<Item = Instruction>> {
    let num_terms = qubits.len();
    if num_terms < 2 {
        return Box::new(std::iter::empty());
    }

    Box::new(
        (0..num_terms - 1)
            .map(move |i| (qubits[i], qubits[i + 1]))
            .map(|(target, ctrl)| {
                (
                    StandardGate::CX.into(),
                    smallvec![],
                    vec![ctrl, target],
                    vec![],
                )
            }),
    )
}

/// Build a CX fountain over the active qubits. E.g. with q_1 inactive, this would return
///
///         ┌───┐┌───┐┌───┐
///    q_0: ┤ X ├┤ X ├┤ X ├
///         └─┬─┘└─┬─┘└─┬─┘
///    q_1: ──┼────┼────┼──
///           │    │    │
///    q_2: ──■────┼────┼──
///                │    │
///    q_3: ───────■────┼──
///                     │
///    q_4: ────────────■──
///
fn cx_fountain(qubits: Vec<Qubit>) -> Box<dyn DoubleEndedIterator<Item = Instruction>> {
    let num_terms = qubits.len();
    if num_terms < 2 {
        return Box::new(std::iter::empty());
    }

    let first_qubit = qubits[0];
    Box::new((1..num_terms).rev().map(move |i| {
        let ctrl = qubits[i];
        (
            StandardGate::CX.into(),
            smallvec![],
            vec![ctrl, first_qubit],
            vec![],
        )
    }))
}

/// Build a CX cascade over the active qubits: a balanced binary tree reducing the parity of all
/// active qubits onto the first one in logarithmic depth. E.g. for 8 active qubits, the parity is
/// accumulated on the top qubit using three layers
///
///          ┌───┐          ┌───┐     ┌───┐
///    q_0: ─┤ X ├──────────┤ X ├─────┤ X ├
///          └─┬─┘          └─┬─┘     └─┬─┘
///    q_1: ───■──────────────┼─────────┼──
///               ┌───┐       │         │
///    q_2: ──────┤ X ├───────■─────────┼──
///               └─┬─┘                 │
///    q_3: ────────■───────────────────┼──
///                    ┌───┐     ┌───┐  │
///    q_4: ───────────┤ X ├─────┤ X ├──■──
///                    └─┬─┘     └─┬─┘
///    q_5: ─────────────■─────────┼───────
///                         ┌───┐  │
///    q_6: ────────────────┤ X ├──■───────
///                         └─┬─┘
///    q_7: ──────────────────■────────────
///
fn cx_cascade(qubits: Vec<Qubit>) -> Box<dyn DoubleEndedIterator<Item = Instruction>> {
    let num_terms = qubits.len();
    if num_terms < 2 {
        return Box::new(std::iter::empty());
    }

    // Reduce the parity onto qubits[0] in ceil(log2(num_terms)) layers. In the layer with a given
    // `stride`, the qubit at index `i + stride` is accumulated into the one at index `i`, for
    // every index `i` that is still "alive", i.e. a multiple of `2 * stride`.
    let mut layers: Vec<Vec<Instruction>> = Vec::new();
    let mut stride = 1;
    while stride < num_terms {
        layers.push(
            (0..num_terms - stride)
                .step_by(2 * stride)
                .map(|i| {
                    (
                        StandardGate::CX.into(),
                        smallvec![],
                        vec![qubits[i + stride], qubits[i]],
                        vec![],
                    )
                })
                .collect(),
        );
        stride *= 2;
    }

    let gates: Vec<Instruction> = layers.into_iter().rev().flatten().collect();
    Box::new(gates.into_iter())
}


/// Add controls to a standard gate, either Phase or RZ, returning the synthesized [`CircuitData`] directly.
fn add_control_phase_rz(
    num_ctrl_qubits: usize,
    gate: BasePhaseGate,
    params: &[Param],
) -> CircuitData {
    let [phase] = params else {
        unreachable!("RZ and Phase gates always have exactly one parameter")
    };

    match gate {
        BasePhaseGate::RZ => synth_mcrz_noaux(num_ctrl_qubits, phase.clone()),
        BasePhaseGate::Phase => synth_mcp_noaux_default(num_ctrl_qubits, phase.clone()),
    }
    .expect("synth_mcrz_noaux / synth_mcp_noaux_default only fail on circuit construction errors.")
}

/// Flatten a synthesized [`CircuitData`] into a [`Vec`] of [`Instruction`] tuples.
/// Since this function only handles MCPhase and MCRZ gates, it asserts that the global_phase is 0.
///
/// # Panics
///
/// Panics if `circuit` carries a non-zero global phase.
fn circuit_to_instructions(circuit: CircuitData, global_qubits: &[Qubit]) -> Vec<Instruction> {
    assert!(
        matches!(circuit.global_phase(), Param::Float(p) if *p == 0.0),
        "circuit_to_instructions: circuit has a non-zero global phase ({:?})",
        circuit.global_phase(),
    );
    circuit
        .iter()
        .map(|inst| {
            let op = inst.op.clone();
            let params: SmallVec<[Param; 3]> = inst.params_view().iter().cloned().collect();
            let qubits: Vec<Qubit> = circuit
                .get_qargs(inst.qubits)
                .iter()
                .map(|local_q| global_qubits[local_q.index()])
                .collect();
            (op, params, qubits, vec![])
        })
        .collect()
}

/// Add open multi-controls to either Phase or RZ standard gate,
/// by sandwitching a layer of X gates.
fn add_open_control(
    gate: BasePhaseGate,
    params: SmallVec<[Param; 3]>,
    controls: &[Qubit],
    control_states: &[bool],
) -> Vec<Instruction> {
    let circuit = add_control_phase_rz(controls.len() - 1, gate, &params);
    let insts = circuit_to_instructions(circuit, controls);
    let x_gates: Vec<Instruction> = (0..control_states.len())
        .filter(|&i| control_states[i])
        .map(|i| {
            (
                StandardGate::X.into(),
                smallvec![],
                vec![controls[i]],
                vec![],
            )
        })
        .collect();

    if x_gates.is_empty() {
        insts
    } else {
        let mut sandwiched = x_gates.clone();
        sandwiched.extend(insts);
        sandwiched.extend(x_gates);
        sandwiched
    }
}
