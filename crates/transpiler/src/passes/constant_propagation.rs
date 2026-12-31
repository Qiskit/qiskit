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

//! Constant propagation of single-qubit states.
//!
//! The pass assumes that all qubits are initialized to `|0>` and traverses the circuit in
//! topological order, tracking whether each qubit is in one of the six single-qubit Pauli
//! eigenstates `|0>`, `|1>`, `|+>`, `|->`, `|R>`, or `|L>` (see [QubitState]), or in an unknown
//! state. When the tracked states allow it, operations are removed or replaced by simpler ones:
//!
//! * A single-qubit gate acting on an eigenstate is removed, with its eigenvalue accounted for
//!   in the circuit's global phase (e.g. `RZ` on `|0>` or `X` on `|->`).
//! * A controlled gate is removed if any of its controls is in `|0>`, and controls in `|1>` are
//!   dropped. If the target is an eigenstate of the base gate, the operation reduces to a phase
//!   operation on the controls (phase kickback). For controlled-phase gates, every participating
//!   qubit is treated as a control.
//! * A SWAP of two equal known states is removed, a SWAP of two different known states is
//!   replaced by single-qubit gates, and a SWAP with one known state is replaced by two CX gates,
//!   following the relaxed peephole optimization of Liu, Bello, and Zhou (CGO 2021).
//! * A reset of a qubit in `|0>` is removed.
//!
//! The pass updates tracked states through single-qubit Clifford gates, gates whose action on
//! the current tracked states is known, measurements (which leave `|0>` and `|1>` unchanged),
//! resets, barriers, and delays. Any other operation—including an unsimplified two-qubit gate,
//! a control-flow operation, or a non-standard gate—makes the states of its qubits unknown.
//! In particular, entangled states are never tracked.
//!
//! The output circuit produces the same output state as the input circuit on the all-`|0>` input,
//! including the global phase, but does not in general implement the same unitary. The pass
//! should therefore only be run on complete circuits whose qubits are initialized to `|0>`,
//! and not on circuits intended for use as subroutines.

use pyo3::prelude::*;

use hashbrown::HashMap;
use qiskit_circuit::Qubit;
use qiskit_circuit::bit::ShareableQubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, NodeIndex, NodeType, PyDAGCircuit};
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::packed_instruction::PackedOperation;
use smallvec::{SmallVec, smallvec};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::fmt;
use std::fmt::Display;

use qiskit_circuit::operations::{
    Operation, OperationRef, Param, StandardGate, StandardInstruction, multiply_param, radd_param,
};
use qiskit_quantum_info::clifford::Pauli1q;

// ------------------------------------------------------------------------------------------------
// Tracking qubit states
// ------------------------------------------------------------------------------------------------

/// Tracks the state of a qubit as one of the six single-qubit Pauli eigenstates,
/// or `Unknown`.
///
/// `Stabilized { pauli: P, negative }` represents the eigenstate of `P` with
/// eigenvalue `(-1)^negative`. Equivalently, `(-1)^negative * P` stabilizes
/// the state with eigenvalue +1. This identifies a state up to a global phase;
/// no phase of the state vector is tracked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QubitState {
    /// The eigenstate of `pauli` with eigenvalue `(-1)^negative`.
    Stabilized { pauli: Pauli1q, negative: bool },
    /// The tracker cannot establish that the qubit is in one of the six
    /// Pauli eigenstates above.
    Unknown,
}

impl QubitState {
    const ZERO: Self = Self::Stabilized {
        pauli: Pauli1q::Z,
        negative: false,
    };
    const ONE: Self = Self::Stabilized {
        pauli: Pauli1q::Z,
        negative: true,
    };
    const PLUS: Self = Self::Stabilized {
        pauli: Pauli1q::X,
        negative: false,
    };
    const MINUS: Self = Self::Stabilized {
        pauli: Pauli1q::X,
        negative: true,
    };
    const RIGHT: Self = Self::Stabilized {
        pauli: Pauli1q::Y,
        negative: false,
    };
    const LEFT: Self = Self::Stabilized {
        pauli: Pauli1q::Y,
        negative: true,
    };
}

impl fmt::Display for QubitState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let symbol = match *self {
            Self::PLUS => "+",
            Self::MINUS => "-",
            Self::RIGHT => "R",
            Self::LEFT => "L",
            Self::ZERO => "0",
            Self::ONE => "1",
            _ => "_",
        };
        write!(f, "{symbol}")
    }
}

/// Keeps track of the state each qubit is in.
#[derive(Clone, Debug)]
struct StateTracker {
    state: Vec<QubitState>,
}

impl StateTracker {
    fn all_zero(num_qubits: usize) -> Self {
        Self {
            state: vec![QubitState::ZERO; num_qubits],
        }
    }

    fn set_unknown(&mut self, qubits: &[Qubit]) {
        for q in qubits {
            self.state[q.index()] = QubitState::Unknown;
        }
    }

    fn get(&self, q: Qubit) -> QubitState {
        self.state[q.index()]
    }

    fn set(&mut self, q: Qubit, s: QubitState) {
        self.state[q.index()] = s;
    }

    fn swap(&mut self, q0: Qubit, q1: Qubit) {
        self.state.swap(q0.index(), q1.index());
    }
}

impl Display for StateTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (q, state) in self.state.iter().enumerate() {
            if q > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{q}: \"{state}\"")?;
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------
// Replacement instructions
// ------------------------------------------------------------------------------------------------

/// One instruction in [Replacement].
struct ReplacementInstruction {
    op: PackedOperation,
    params: SmallVec<[Param; 3]>,
    qubits: Vec<Qubit>,
}

/// Represents how an instruction is simplified: a list of (simpler)
/// instructions and a global phase update.
struct Replacement {
    instructions: Vec<ReplacementInstruction>,
    global_phase: Param,
}

impl Replacement {
    /// Creates a replacement with the given instructions and global phase.
    fn new(instructions: Vec<ReplacementInstruction>, global_phase: Param) -> Self {
        Self {
            instructions,
            global_phase,
        }
    }

    /// Creates a replacement consisting of a single operation and a global phase.
    fn single(
        op: impl Into<PackedOperation>,
        params: SmallVec<[Param; 3]>,
        qubits: Vec<Qubit>,
        global_phase: Param,
    ) -> Self {
        Self::new(
            vec![ReplacementInstruction {
                op: op.into(),
                params,
                qubits,
            }],
            global_phase,
        )
    }

    /// Creates an empty replacement (no instructions and zero global phase).
    fn empty() -> Self {
        Self {
            instructions: vec![],
            global_phase: Param::Float(0.0),
        }
    }

    /// Creates a replacement consisting only of a global phase.
    fn phase_only(global_phase: Param) -> Self {
        Self {
            instructions: vec![],
            global_phase,
        }
    }

    /// Appends `other`: its operations go after ours and its phase is added to ours.
    fn extend(&mut self, other: Replacement) {
        self.global_phase = radd_param(
            std::mem::replace(&mut self.global_phase, Param::Float(0.)),
            other.global_phase,
        );
        self.instructions.extend(other.instructions);
    }

    /// Appends the operation `op` with parameters `params` on `qubits`.
    fn push(
        &mut self,
        op: impl Into<PackedOperation>,
        params: SmallVec<[Param; 3]>,
        qubits: impl Into<Vec<Qubit>>,
    ) {
        self.instructions.push(ReplacementInstruction {
            op: op.into(),
            params,
            qubits: qubits.into(),
        });
    }
}

// ------------------------------------------------------------------------------------------------
// Helper functions
// ------------------------------------------------------------------------------------------------

/// A single-qubit phase gate `diag(1, exp(i * phase))`, with its parameters.
type PhaseGate = (StandardGate, SmallVec<[Param; 3]>);

/// Returns the Pauli eigenbasis and eigenphases of a single-qubit gate, if supported.
///
/// The result `(P, phase_plus, phase_minus)` means that `gate` acts on the
/// +1 and -1 eigenstates of `P` by phases `exp(i * phase_plus)` and
/// `exp(i * phase_minus)`, respectively.
///
/// For example, `RZ(theta)` returns `(Z, -theta/2, theta/2)` and `SX` returns `(X, 0, pi/2)`.
///
/// Returns `None` for unsupported gates and also for the identity.
fn pauli_eigenphases(gate: StandardGate, params: &[Param]) -> Option<(Pauli1q, Param, Param)> {
    let half = |mult: f64| multiply_param(&params[0], mult);
    Some(match gate {
        StandardGate::X => (Pauli1q::X, Param::Float(0.), Param::Float(PI)),
        StandardGate::SX => (Pauli1q::X, Param::Float(0.), Param::Float(FRAC_PI_2)),
        StandardGate::SXdg => (Pauli1q::X, Param::Float(0.), Param::Float(-FRAC_PI_2)),
        StandardGate::RX => (Pauli1q::X, half(-0.5), half(0.5)),
        StandardGate::Y => (Pauli1q::Y, Param::Float(0.), Param::Float(PI)),
        StandardGate::RY => (Pauli1q::Y, half(-0.5), half(0.5)),
        StandardGate::Z => (Pauli1q::Z, Param::Float(0.), Param::Float(PI)),
        StandardGate::S => (Pauli1q::Z, Param::Float(0.), Param::Float(FRAC_PI_2)),
        StandardGate::Sdg => (Pauli1q::Z, Param::Float(0.), Param::Float(-FRAC_PI_2)),
        StandardGate::T => (Pauli1q::Z, Param::Float(0.), Param::Float(FRAC_PI_4)),
        StandardGate::Tdg => (Pauli1q::Z, Param::Float(0.), Param::Float(-FRAC_PI_4)),
        StandardGate::Phase | StandardGate::U1 => (Pauli1q::Z, Param::Float(0.), params[0].clone()),
        StandardGate::RZ => (Pauli1q::Z, half(-0.5), half(0.5)),
        _ => return None,
    })
}

/// The same as [pauli_eigenphases], but with each eigenphase given as the phase gate
/// `diag(1, exp(i * phase))` that applies it, or `None` when the eigenphase is zero.
///
/// For example, `SX` returns `(X, None, Some(S))` and `RZ(theta)` returns
/// `(Z, Some(Phase(-theta/2)), Some(Phase(theta/2)))`.
fn pauli_eigenphase_gates(
    gate: StandardGate,
    params: &[Param],
) -> Option<(Pauli1q, Option<PhaseGate>, Option<PhaseGate>)> {
    // The phase gate `Phase(mult * theta)`, where `theta` is the gate's (rotation) angle.
    let phase = |mult: f64| {
        Some((
            StandardGate::Phase,
            smallvec![multiply_param(&params[0], mult)],
        ))
    };
    match gate {
        StandardGate::X => Some((Pauli1q::X, None, Some((StandardGate::Z, smallvec![])))),
        StandardGate::SX => Some((Pauli1q::X, None, Some((StandardGate::S, smallvec![])))),
        StandardGate::SXdg => Some((Pauli1q::X, None, Some((StandardGate::Sdg, smallvec![])))),
        StandardGate::Y => Some((Pauli1q::Y, None, Some((StandardGate::Z, smallvec![])))),
        StandardGate::Z
        | StandardGate::S
        | StandardGate::Sdg
        | StandardGate::T
        | StandardGate::Tdg => Some((Pauli1q::Z, None, Some((gate, smallvec![])))),
        StandardGate::Phase | StandardGate::U1 => Some((
            Pauli1q::Z,
            None,
            Some((gate, params.iter().cloned().collect())),
        )),
        StandardGate::RX => Some((Pauli1q::X, phase(-0.5), phase(0.5))),
        StandardGate::RY => Some((Pauli1q::Y, phase(-0.5), phase(0.5))),
        StandardGate::RZ => Some((Pauli1q::Z, phase(-0.5), phase(0.5))),
        _ => None,
    }
}

/// For a single-qubit Clifford gate `C`, returns the images of `+X`, `+Y`, `+Z` under the
/// Schrodinger conjugation `C P C^dagger`, each given as `(pauli, negated)`.
fn clifford_1q_pauli_images(gate: StandardGate) -> Option<[(Pauli1q, bool); 3]> {
    Some(match gate {
        StandardGate::I => [
            (Pauli1q::X, false),
            (Pauli1q::Y, false),
            (Pauli1q::Z, false),
        ],
        StandardGate::X => [(Pauli1q::X, false), (Pauli1q::Y, true), (Pauli1q::Z, true)],
        StandardGate::Y => [(Pauli1q::X, true), (Pauli1q::Y, false), (Pauli1q::Z, true)],
        StandardGate::Z => [(Pauli1q::X, true), (Pauli1q::Y, true), (Pauli1q::Z, false)],
        StandardGate::H => [(Pauli1q::Z, false), (Pauli1q::Y, true), (Pauli1q::X, false)],
        StandardGate::S => [(Pauli1q::Y, false), (Pauli1q::X, true), (Pauli1q::Z, false)],
        StandardGate::Sdg => [(Pauli1q::Y, true), (Pauli1q::X, false), (Pauli1q::Z, false)],
        StandardGate::SX => [(Pauli1q::X, false), (Pauli1q::Z, false), (Pauli1q::Y, true)],
        StandardGate::SXdg => [(Pauli1q::X, false), (Pauli1q::Z, true), (Pauli1q::Y, false)],
        _ => return None,
    })
}

/// Returns the base gate and its parameters for a supported controlled
/// standard gate.
///
/// The result `(base, params, global_phase)` describes the operation on the target
/// qubits. The `global_phase` value is currently only an implementation workaround
/// for `CU`: since Rust does not represent its base gate separately, the
/// fourth `CU` parameter is returned here rather than as part of `params`.
/// For all other supported gates, `global_phase` is zero and the base gate's parameters
/// are returned unchanged.
///
/// Returns `None` for unsupported gates.
fn base_gate(gate: StandardGate, params: &[Param]) -> Option<(StandardGate, &[Param], Param)> {
    let base = match gate {
        StandardGate::CX | StandardGate::CCX | StandardGate::C3X => StandardGate::X,
        StandardGate::CY => StandardGate::Y,
        StandardGate::CZ | StandardGate::CCZ => StandardGate::Z,
        StandardGate::CH => StandardGate::H,
        StandardGate::CS => StandardGate::S,
        StandardGate::CSdg => StandardGate::Sdg,
        StandardGate::CSX | StandardGate::C3SX => StandardGate::SX,
        StandardGate::CRX => StandardGate::RX,
        StandardGate::CRY => StandardGate::RY,
        StandardGate::CRZ => StandardGate::RZ,
        StandardGate::CPhase => StandardGate::Phase,
        StandardGate::CU1 => StandardGate::U1,
        StandardGate::CU3 => StandardGate::U3,
        StandardGate::CSwap => StandardGate::Swap,
        StandardGate::CU => return Some((StandardGate::U, &params[..3], params[3].clone())),
        _ => return None,
    };
    Some((base, params, Param::Float(0.)))
}

/// The standard gate applying `base` with `num_ctrl` (closed) controls, if there is one.
fn controlled_gate(base: StandardGate, num_ctrl: usize) -> Option<StandardGate> {
    Some(match (base, num_ctrl) {
        (base, 0) => base,
        (StandardGate::X, 1) => StandardGate::CX,
        (StandardGate::X, 2) => StandardGate::CCX,
        (StandardGate::X, 3) => StandardGate::C3X,
        (StandardGate::Y, 1) => StandardGate::CY,
        (StandardGate::Z, 1) => StandardGate::CZ,
        (StandardGate::Z, 2) => StandardGate::CCZ,
        (StandardGate::H, 1) => StandardGate::CH,
        (StandardGate::S, 1) => StandardGate::CS,
        (StandardGate::Sdg, 1) => StandardGate::CSdg,
        (StandardGate::SX, 1) => StandardGate::CSX,
        (StandardGate::SX, 3) => StandardGate::C3SX,
        (StandardGate::RX, 1) => StandardGate::CRX,
        (StandardGate::RY, 1) => StandardGate::CRY,
        (StandardGate::RZ, 1) => StandardGate::CRZ,
        (StandardGate::Phase, 1) => StandardGate::CPhase,
        (StandardGate::U1, 1) => StandardGate::CU1,
        (StandardGate::U3, 1) => StandardGate::CU3,
        (StandardGate::U, 1) => StandardGate::CU,
        (StandardGate::Swap, 1) => StandardGate::CSwap,
        _ => return None,
    })
}

/// Controlled gates that are diagonal and symmetric under permutations of their qubits, so that
/// any qubit can act as a control.
fn is_controlled_phase_gate(gate: StandardGate) -> bool {
    matches!(
        gate,
        StandardGate::CZ
            | StandardGate::CCZ
            | StandardGate::CPhase
            | StandardGate::CU1
            | StandardGate::CS
            | StandardGate::CSdg
    )
}

/// Single-qubit Clifford gates mapping the (known) state `s` to |0>.
fn basis_change_to_zero(s: QubitState) -> &'static [StandardGate] {
    match s {
        QubitState::ZERO => &[],
        QubitState::ONE => &[StandardGate::X],
        QubitState::PLUS => &[StandardGate::H],
        QubitState::MINUS => &[StandardGate::H, StandardGate::X],
        QubitState::RIGHT => &[StandardGate::Sdg, StandardGate::H],
        QubitState::LEFT => &[StandardGate::S, StandardGate::H],
        _ => unreachable!("basis_change_to_zero is only called on known states"),
    }
}

/// Single-qubit Clifford gates mapping |0> to the (known) state `s`.
fn basis_change_from_zero(s: QubitState) -> &'static [StandardGate] {
    match s {
        QubitState::ZERO => &[],
        QubitState::ONE => &[StandardGate::X],
        QubitState::PLUS => &[StandardGate::H],
        QubitState::MINUS => &[StandardGate::X, StandardGate::H],
        QubitState::RIGHT => &[StandardGate::H, StandardGate::S],
        QubitState::LEFT => &[StandardGate::H, StandardGate::Sdg],
        _ => unreachable!("basis_change_from_zero is only called on known states"),
    }
}

/// Single-qubit Clifford gates mapping the (known) state `from` to the (known) state `to`,
/// via |0>.
///
/// ToDo: the resulting sequence is not always minimal, e.g. |+> -> |-> gives H X H instead of Z.
fn state_change(from: QubitState, to: QubitState) -> impl Iterator<Item = StandardGate> {
    basis_change_to_zero(from)
        .iter()
        .chain(basis_change_from_zero(to))
        .copied()
}

// ------------------------------------------------------------------------------------------------
// Gate simplification
// ------------------------------------------------------------------------------------------------

/// Simplify a single-qubit gate.
///
/// Returns `None` if no simplification is possible and the gate is kept as is.
fn simplify_1q(
    gate: StandardGate,
    qubit: Qubit,
    params: &[Param],
    tracker: &StateTracker,
) -> Option<Replacement> {
    if gate == StandardGate::I {
        return Some(Replacement::empty());
    }
    let (pauli, ph_plus, ph_minus) = pauli_eigenphases(gate, params)?;
    match tracker.get(qubit) {
        QubitState::Stabilized { pauli: p, negative } if p == pauli => {
            Some(Replacement::phase_only(if negative {
                ph_minus
            } else {
                ph_plus
            }))
        }
        _ => None,
    }
}

/// Simplify a controlled gate.
///
/// Returns `None` if no simplification is possible and the gate is kept as is.
fn simplify_controlled(
    gate: StandardGate,
    qubits: &[Qubit],
    params: &[Param],
    tracker: &StateTracker,
) -> Option<Replacement> {
    let (base, base_params, base_global_phase) = base_gate(gate, params)?;
    let is_symmetric_phase_gate = is_controlled_phase_gate(gate);

    // For controlled-phase gates, all qubits are symmetric and act as controls.
    // Otherwise, the first qubits are controls and the rest are targets.
    let (controls, targets): (&[Qubit], &[Qubit]) = if is_symmetric_phase_gate {
        (qubits, &[])
    } else {
        qubits.split_at(gate.num_ctrl_qubits() as usize)
    };

    // If any of the controls is in |0>, the gate can be removed.
    if controls.iter().any(|q| tracker.get(*q) == QubitState::ZERO) {
        return Some(Replacement::empty());
    }

    // Collect control qubits that are not in |1>.
    let remaining_controls: SmallVec<[Qubit; 4]> = controls
        .iter()
        .copied()
        .filter(|q| tracker.get(*q) != QubitState::ONE)
        .collect();

    // Controlled phase-gates.
    if is_symmetric_phase_gate {
        // If there is nothing to simplify, keep the gate.
        if remaining_controls.len() == controls.len() {
            return None;
        }
        // If every qubit is in |1>, the gate reduces to a global phase gate.
        if remaining_controls.is_empty() {
            let (_, _, phase) = pauli_eigenphases(base, base_params)
                .expect("controlled-phase gates have Z-diagonal base gates");
            return Some(Replacement::phase_only(phase));
        }
        // Controlled gate over a smaller number of controls.
        let reduced = controlled_gate(base, remaining_controls.len() - 1)?;
        return Some(Replacement::single(
            reduced,
            base_params.into(),
            remaining_controls.into_vec(),
            Param::Float(0.),
        ));
    }

    // Controlled gates, some of the controls are in |1> and can be removed.
    if remaining_controls.len() < controls.len()
        && let Some(reduced) = controlled_gate(base, remaining_controls.len())
    {
        let (new_params, phase) = if remaining_controls.is_empty() {
            (base_params.into(), base_global_phase)
        } else {
            (params.iter().cloned().collect(), Param::Float(0.))
        };

        let new_qubits: Vec<Qubit> = remaining_controls.iter().chain(targets).copied().collect();

        return Some(Replacement::single(reduced, new_params, new_qubits, phase));
    }

    // If the target is an eigenstate of the base gate, the gate leaves the target
    // unchanged and induces the corresponding phase on the controls.
    if let [target] = targets
        && let Some((pauli, on_plus, on_minus)) = pauli_eigenphase_gates(base, base_params)
        && let QubitState::Stabilized { pauli: p, negative } = tracker.get(*target)
        && p == pauli
    {
        let Some((phase_gate, phase_params)) = (if negative { on_minus } else { on_plus }) else {
            // The eigenphase is zero.
            return Some(Replacement::empty());
        };
        // There is at least one remaining control, since otherwise the gate would have been
        // reduced to its base gate above.
        let num_controls = remaining_controls
            .len()
            .checked_sub(1)
            .expect("we must have at least one remaining control");
        let reduced = controlled_gate(phase_gate, num_controls)?;
        return Some(Replacement::single(
            reduced,
            phase_params,
            remaining_controls.into_vec(),
            Param::Float(0.),
        ));
    }

    // No simplification is possible.
    None
}

/// Appends a gate sequence that exchanges the states of `known` and
/// `unknown`, assuming `known` is initially in the state `state`.
///
/// The sequence first maps `state` to |0> on `known`, then transfers the
/// arbitrary state of `unknown` to `known` using two CX gates, and finally
/// prepares `state` on `unknown`.
///
/// Thus, for any state |psi> of `unknown`, the resulting transformation is:
/// `|state>_known |psi>_unknown -> |psi>_known |state>_unknown`.
///
/// ToDo: the single-qubit gates are not always optimal, e.g. for |1> one can use
/// CX(u, k) CX(k, u) X(k) instead of X(k) CX(u, k) CX(k, u) X(u).
fn push_swap_with_known(out: &mut Replacement, known: Qubit, state: QubitState, unknown: Qubit) {
    for &gate in basis_change_to_zero(state) {
        out.push(gate, smallvec![], [known]);
    }
    out.push(StandardGate::CX, smallvec![], [unknown, known]);
    out.push(StandardGate::CX, smallvec![], [known, unknown]);
    for &gate in basis_change_from_zero(state) {
        out.push(gate, smallvec![], [unknown]);
    }
}

/// Simplifies a SWAP gate.
///
/// A simplification is possible when at least one of the swap's qubits is in a known state,
/// following the relaxed peephole optimization of Liu, Bello, Zhou, CGO 2021. Returns `None` if
/// both states are unknown.
fn simplify_swap(qubits: &[Qubit], tracker: &StateTracker) -> Option<Replacement> {
    let &[q0, q1] = qubits else {
        unreachable!("a SWAP gate acts on two qubits");
    };
    let (s0, s1) = (tracker.get(q0), tracker.get(q1));

    let mut out = Replacement::empty();
    match (s0, s1) {
        (QubitState::Unknown, QubitState::Unknown) => return None,
        // Swapping identical states has no effect.
        _ if s0 == s1 => {}
        // One state is known.
        (QubitState::Unknown, _) => push_swap_with_known(&mut out, q1, s1, q0),
        (_, QubitState::Unknown) => push_swap_with_known(&mut out, q0, s0, q1),
        // Both states are known: prepare each qubit in the other's state, using (phase-exact)
        // single-qubit gates only.
        _ => {
            for gate in state_change(s0, s1) {
                out.push(gate, smallvec![], [q0]);
            }
            for gate in state_change(s1, s0) {
                out.push(gate, smallvec![], [q1]);
            }
        }
    }
    Some(out)
}

/// Simplify one instruction given the current tracker.
///
/// Return `None` if the instruction is kept as is.
fn simplify(
    op: &OperationRef,
    qubits: &[Qubit],
    params: &[Param],
    tracker: &StateTracker,
) -> Option<Replacement> {
    match op {
        OperationRef::StandardGate(gate) => {
            let gate = *gate;
            if gate.num_qubits() == 1 {
                simplify_1q(gate, qubits[0], params, tracker)
            } else if gate == StandardGate::Swap {
                simplify_swap(qubits, tracker)
            } else if gate.is_controlled_gate() {
                simplify_controlled(gate, qubits, params, tracker)
            } else {
                // ToDo: RZZ and other diagonal gates with a qubit in a computational basis state.
                None
            }
        }
        OperationRef::StandardInstruction(StandardInstruction::Reset) => {
            (tracker.get(qubits[0]) == QubitState::ZERO).then(Replacement::empty)
        }
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------
// Tracker update
// ------------------------------------------------------------------------------------------------

/// Update state tracker after applying a single-qubit gate.
fn update_1q(gate: StandardGate, params: &[Param], qubit: Qubit, tracker: &mut StateTracker) {
    let QubitState::Stabilized { pauli, negative } = tracker.get(qubit) else {
        return; // unknown stays unknown
    };
    if let Some(images) = clifford_1q_pauli_images(gate) {
        let (new_pauli, flip) = match pauli {
            Pauli1q::X => images[0],
            Pauli1q::Y => images[1],
            Pauli1q::Z => images[2],
        };
        tracker.set(
            qubit,
            QubitState::Stabilized {
                pauli: new_pauli,
                negative: negative ^ flip,
            },
        );
    } else if pauli_eigenphases(gate, params).is_some_and(|(p, ..)| p == pauli) {
        // The state is an eigenstate of the gate, so it does not change.
    } else {
        // ToDo: use the gate's matrix to also track non-Clifford gates mapping between the six
        // states (e.g. RX(pi/2)).
        tracker.set_unknown(&[qubit]);
    }
}

/// Update tracker after applying an instruction.
fn update_tracker(
    op: &OperationRef,
    qubits: &[Qubit],
    params: &[Param],
    tracker: &mut StateTracker,
) {
    match op {
        OperationRef::StandardGate(gate) if gate.num_qubits() == 1 => {
            update_1q(*gate, params, qubits[0], tracker)
        }
        OperationRef::StandardGate(StandardGate::Swap) => tracker.swap(qubits[0], qubits[1]),
        OperationRef::StandardGate(StandardGate::GlobalPhase) => {}
        OperationRef::StandardInstruction(
            StandardInstruction::Barrier(_) | StandardInstruction::Delay(_),
        ) => {}
        OperationRef::StandardInstruction(StandardInstruction::Reset) => {
            tracker.set(qubits[0], QubitState::ZERO)
        }
        OperationRef::StandardInstruction(StandardInstruction::Measure) => {
            // A measurement keeps computational basis states and destroys everything else.
            if !matches!(
                tracker.get(qubits[0]),
                QubitState::Stabilized {
                    pauli: Pauli1q::Z,
                    ..
                }
            ) {
                tracker.set_unknown(qubits);
            }
        }
        _ => {
            // Any other operation, including unsimplified multi-qubit gates, makes the states of
            // its qubits unknown.
            tracker.set_unknown(qubits);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Main algorithm
// ------------------------------------------------------------------------------------------------

/// Simplify one instruction given the current tracker, and updates the tracker.
/// Return `None` if the instruction is kept as is.
fn process_instruction(
    op: &OperationRef,
    qubits: &[Qubit],
    params: &[Param],
    tracker: &mut StateTracker,
) -> Option<Replacement> {
    let Some(replacement) = simplify(op, qubits, params, tracker) else {
        update_tracker(op, qubits, params, tracker);
        return None;
    };

    // When a SWAP gets simplified, update the tracker based on the original SWAP gate.
    if matches!(op, OperationRef::StandardGate(StandardGate::Swap)) {
        update_tracker(op, qubits, params, tracker);
        return Some(replacement);
    }

    let mut out = Replacement::new(
        Vec::with_capacity(replacement.instructions.len()),
        replacement.global_phase,
    );
    for rop in replacement.instructions {
        match process_instruction(&rop.op.view(), &rop.qubits, &rop.params, tracker) {
            None => out.instructions.push(rop),
            Some(r) => out.extend(r),
        }
    }
    Some(out)
}

/// Build a DAG with one local qubit per qubit of the replaced node, and a map from local qubits to
/// node's qubits.
fn replacement_to_dag(
    node_qargs: &[Qubit],
    instructions: Vec<ReplacementInstruction>,
) -> Result<(DAGCircuit, HashMap<Qubit, Qubit>), DAGError> {
    let num_qubits = node_qargs.len();
    let mut local =
        DAGCircuit::with_capacity(num_qubits, 0, None, Some(instructions.len()), None, None);
    for _ in 0..num_qubits {
        local.add_qubit_unchecked(ShareableQubit::new_anonymous())?;
    }
    let to_local: HashMap<Qubit, Qubit> = node_qargs
        .iter()
        .enumerate()
        .map(|(i, q)| (*q, Qubit::new(i)))
        .collect();
    let qubit_map: HashMap<Qubit, Qubit> = to_local.iter().map(|(g, l)| (*l, *g)).collect();

    for op in instructions {
        let local_qargs: SmallVec<[Qubit; 3]> = op
            .qubits
            .iter()
            .map(|q| {
                *to_local
                    .get(q)
                    .expect("replacement ops must act only on the replaced node's qubits")
            })
            .collect();
        let params = (!op.params.is_empty()).then(|| Parameters::Params(op.params));
        local.apply_operation_back(
            op.op,
            &local_qargs,
            &[],
            params,
            None,
            #[cfg(feature = "cache_pygates")]
            None,
        )?;
    }
    Ok((local, qubit_map))
}

/// Run constant propagation on a circuit, assuming all qubits are initially
/// in the |0> state.
///
/// The pass preserves the circuit's output state for this initial state, but
/// does not necessarily preserve its unitary action on arbitrary input states.
pub fn run_constant_propagation(dag: &mut DAGCircuit) -> Result<(), DAGError> {
    let node_indices = dag.topological_op_nodes(false).collect::<Vec<_>>();
    let num_nodes = node_indices.len();

    let mut tracker = StateTracker::all_zero(dag.num_qubits());
    let mut replacements: Vec<(NodeIndex, Replacement)> = Vec::with_capacity(num_nodes);

    // ToDo: early-terminate if no constant propagation is any longer possible
    // (for instance, if all qubits are in unknown state and there are no resets)
    for node_index in node_indices {
        if let NodeType::Operation(inst) = &dag[node_index]
            && let Some(replacement) = process_instruction(
                &inst.op.view(),
                dag.get_qargs(inst.qubits),
                inst.params_view(),
                &mut tracker,
            )
        {
            replacements.push((node_index, replacement));
        }
    }

    for (node_index, replacement) in replacements {
        let Replacement {
            instructions,
            global_phase,
        } = replacement;

        // ToDo: use more efficient DAGCircuit's method to remove/insert 1q gates.
        if instructions.is_empty() {
            dag.remove_op_node(node_index);
        } else {
            let node_qargs = match &dag[node_index] {
                NodeType::Operation(inst) => dag.get_qargs(inst.qubits),
                _ => unreachable!(),
            };
            let (local_dag, qubit_map) = replacement_to_dag(node_qargs, instructions)?;
            dag.substitute_node_with_dag(
                node_index,
                &local_dag,
                Some(&qubit_map),
                None,
                None,
                None,
            )?;
        }
        dag.add_global_phase(&global_phase)?;
    }

    Ok(())
}

/// Run the ConstantPropagation pass on `dag`.
///
/// Assuming that all qubits start in the |0> state, removes or simplifies gates that act
/// trivially, or as simpler gates, on the single-qubit states the qubits are known to be in.
/// The resulting circuit produces the same output state as the original one on the all-|0>
/// input, including the global phase, but does not in general implement the same unitary.
///
/// Args:
///     dag (DAGCircuit): the DAG to be optimized. It is modified in place.
#[pyfunction]
#[pyo3(name = "run_constant_propagation")]
fn py_run_constant_propagation(dag: &mut PyDAGCircuit) -> PyResult<()> {
    run_constant_propagation(dag.try_write()?).map_err(Into::into)
}

#[pymodule(
    submodule,
    module = "qiskit._accelerate",
    name = "constant_propagation"
)]
pub mod constant_propagation_mod {
    #[pymodule_export]
    use super::py_run_constant_propagation;
}

#[cfg(all(test, not(miri)))]
mod test {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

    use approx::AbsDiffEq;
    use itertools::Itertools;
    use ndarray::linalg::kron;
    use ndarray::{Array1, Array2, Axis, array};
    use num_complex::Complex64;
    use smallvec::{SmallVec, smallvec};

    use qiskit_circuit::Qubit;
    use qiskit_circuit::circuit_data::CircuitData;
    use qiskit_circuit::operations::{
        Operation, OperationRef, Param, STANDARD_GATE_SIZE, StandardGate,
    };
    use qiskit_synthesis::matrix::sim::sim_unitary_circuit;

    use super::{
        QubitState, StateTracker, basis_change_from_zero, basis_change_to_zero,
        process_instruction, state_change,
    };

    const TOL: f64 = 1e-10;

    const ALL_STATES: [QubitState; 6] = [
        QubitState::ZERO,
        QubitState::ONE,
        QubitState::PLUS,
        QubitState::MINUS,
        QubitState::RIGHT,
        QubitState::LEFT,
    ];

    // ---------------------------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------------------------

    fn all_standard_gates() -> impl Iterator<Item = StandardGate> {
        (0..STANDARD_GATE_SIZE as u8).map(::bytemuck::checked::cast::<_, StandardGate>)
    }

    /// A few numeric parameter values for `gate`, including multiples of pi/2.
    fn sample_params(gate: StandardGate) -> Vec<SmallVec<[Param; 3]>> {
        let values = [0.0, FRAC_PI_2, PI, -FRAC_PI_4, 0.37, -1.23, 2.9];
        let n = gate.num_params() as usize;
        if n == 0 {
            return vec![smallvec![]];
        }
        (0..values.len())
            .map(|i| {
                (0..n)
                    .map(|k| Param::Float(values[(i + 2 * k) % values.len()]))
                    .collect()
            })
            .collect()
    }

    /// The state vector of a single-qubit state. For `Unknown`, returns some generic state that
    /// is not one of the six.
    fn ket(s: QubitState) -> Array1<Complex64> {
        let c = Complex64::new;
        let r = FRAC_1_SQRT_2;
        match s {
            QubitState::ZERO => array![c(1., 0.), c(0., 0.)],
            QubitState::ONE => array![c(0., 0.), c(1., 0.)],
            QubitState::PLUS => array![c(r, 0.), c(r, 0.)],
            QubitState::MINUS => array![c(r, 0.), c(-r, 0.)],
            QubitState::RIGHT => array![c(r, 0.), c(0., r)],
            QubitState::LEFT => array![c(r, 0.), c(0., -r)],
            _ => array![
                c(0.35_f64.cos(), 0.),
                Complex64::from_polar(0.35_f64.sin(), 0.3)
            ],
        }
    }

    /// Tensor product of the single-qubit states `states`; `states[q]` is qubit `q`
    /// (little-endian, as in Qiskit).
    fn product_state(states: &[QubitState]) -> Array1<Complex64> {
        states
            .iter()
            .rev()
            .fold(Array2::ones((1, 1)), |acc, s| {
                kron(&acc, &ket(*s).insert_axis(Axis(1)))
            })
            .remove_axis(Axis(1))
    }

    /// A standard gate with its parameters and qubits, as in [CircuitData::from_standard_gates].
    type Gate = (StandardGate, SmallVec<[Param; 3]>, SmallVec<[Qubit; 2]>);

    /// The unitary of the circuit on `num_qubits` qubits consisting of `gates` and `global_phase`.
    fn unitary(
        num_qubits: usize,
        gates: impl IntoIterator<Item = Gate>,
        global_phase: Param,
    ) -> Array2<Complex64> {
        let circuit =
            CircuitData::from_standard_gates(num_qubits as u32, gates, global_phase).unwrap();
        sim_unitary_circuit(&circuit).unwrap()
    }

    /// Applies the circuit consisting of `gates` and `global_phase` to the state `psi`.
    fn apply(
        psi: &Array1<Complex64>,
        gates: impl IntoIterator<Item = Gate>,
        global_phase: Param,
    ) -> Array1<Complex64> {
        unitary(psi.len().trailing_zeros() as usize, gates, global_phase).dot(psi)
    }

    /// Applies single-qubit standard gates without parameters to the single-qubit state `psi`.
    fn apply_1q(
        psi: &Array1<Complex64>,
        gates: impl IntoIterator<Item = StandardGate>,
    ) -> Array1<Complex64> {
        let gates = gates
            .into_iter()
            .map(|gate| (gate, smallvec![], smallvec![Qubit(0)]));
        apply(psi, gates, Param::Float(0.))
    }

    /// Whether qubit `q` of `state` is in the product state described by `s`.
    fn claim_holds(state: &Array1<Complex64>, q: usize, s: QubitState) -> bool {
        if s == QubitState::Unknown {
            return true;
        }
        let k = ket(s);
        let mut err = 0.;
        for i0 in (0..state.len()).filter(|i| (i >> q) & 1 == 0) {
            let i1 = i0 | (1 << q);
            let (a0, a1) = (state[i0], state[i1]);
            let overlap = k[0].conj() * a0 + k[1].conj() * a1;
            err += (a0 - overlap * k[0]).norm_sqr() + (a1 - overlap * k[1]).norm_sqr();
        }
        err.sqrt() < TOL
    }

    // ---------------------------------------------------------------------------------------------
    // (a) Basis changes
    // ---------------------------------------------------------------------------------------------

    /// The basis changes are exact, including the global phase, for the representatives of
    /// [QubitState]. The SWAP tests would not catch a phase here, as it cancels in a SWAP.
    #[test]
    fn basis_changes_are_phase_exact() {
        let zero = ket(QubitState::ZERO);
        for s in ALL_STATES {
            let out = apply_1q(&ket(s), basis_change_to_zero(s).iter().copied());
            assert!(out.abs_diff_eq(&zero, TOL), "basis_change_to_zero({s})");
            let out = apply_1q(&zero, basis_change_from_zero(s).iter().copied());
            assert!(out.abs_diff_eq(&ket(s), TOL), "basis_change_from_zero({s})");
            for t in ALL_STATES {
                let out = apply_1q(&ket(s), state_change(s, t));
                assert!(out.abs_diff_eq(&ket(t), TOL), "state_change({s}, {t})");
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // (b) Exhaustive local check of the rules and the tracker, on all product states
    // ---------------------------------------------------------------------------------------------

    #[test]
    fn local_rewrites_exact_on_all_product_states() {
        // Each qubit is in one of the six states (known to the tracker), or in some other state
        // (unknown to the tracker).
        let options: Vec<QubitState> = ALL_STATES
            .iter()
            .copied()
            .chain([QubitState::Unknown])
            .collect();
        for gate in all_standard_gates().filter(|g| g.num_qubits() >= 1) {
            let n = gate.num_qubits() as usize;
            let qubits: Vec<Qubit> = (0..n).map(Qubit::new).collect();
            for params in sample_params(gate) {
                let gate_qubits = qubits.iter().copied().collect();
                let gate_unitary = unitary(n, [(gate, params.clone(), gate_qubits)], 0.0.into());
                for combo in (0..n)
                    .map(|_| options.iter().copied())
                    .multi_cartesian_product()
                {
                    let context = format!(
                        "{} {params:?} on [{}]",
                        gate.name(),
                        combo.iter().join(", ")
                    );
                    let mut tracker = StateTracker::all_zero(n);
                    for (q, s) in combo.iter().enumerate() {
                        tracker.set(Qubit::new(q), *s);
                    }
                    let psi = product_state(&combo);
                    let expected = gate_unitary.dot(&psi);

                    let op = OperationRef::StandardGate(gate);
                    if let Some(r) = process_instruction(&op, &qubits, &params, &mut tracker) {
                        let gates = r.instructions.iter().map(|rop| {
                            (
                                rop.op.standard_gate(),
                                rop.params.clone(),
                                rop.qubits.iter().copied().collect(),
                            )
                        });
                        let actual = apply(&psi, gates, r.global_phase);
                        assert!(actual.abs_diff_eq(&expected, TOL), "rewrite of {context}");
                    }
                    for q in 0..n {
                        let claim = tracker.get(Qubit::new(q));
                        assert!(
                            claim_holds(&expected, q, claim),
                            "tracker claims qubit {q} is {claim} after {context}"
                        );
                    }
                }
            }
        }
    }
}
