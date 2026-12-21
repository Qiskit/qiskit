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

use ndarray::Array2;
use num_complex::Complex64;

use qiskit_circuit::operations::PauliProductRotation;
use qiskit_mir::{
    ops::pbc::{
        AngleType,
        Pauli::{self, I, X, Y, Z},
        PauliRotation, PauliString,
    },
    prelude::*,
};
use qiskit_mir_passes::small_angle_synthesis::SmallAngleSynthesis;
use qiskit_passmanager::{PassContext, StaticPass as _};

// --- Generic MIR helpers ---

/// Create a rotation about `paulis`, with `angle` in units of `rad / pi`.
fn rotation(paulis: &[Pauli], angle: f64) -> PauliRotation {
    PauliRotation::new(PauliString::new(paulis.to_vec()), AngleType::new(angle))
}

/// Get the rotations in `mir`, which must not contain any other operations.
fn get_rotations(mir: &Mir) -> Vec<PauliRotation> {
    mir.instructions()
        .iter_main()
        .map(|node| {
            let MirOp::PauliRotation(rot) = node.weight().op() else {
                panic!("the pass produced a non-rotation")
            };
            rot.clone()
        })
        .collect()
}

/// Calculate the unitary matrix of `rotations`, applied in order.
fn unitary(rotations: &[PauliRotation]) -> Array2<Complex64> {
    rotations
        .iter()
        .map(|rot| {
            let paulis = rot.paulis().as_slice();
            let gate = PauliProductRotation {
                x: paulis.iter().map(|p| matches!(p, X | Y)).collect(),
                z: paulis.iter().map(|p| matches!(p, Y | Z)).collect(),
                angle: rot.angle().as_rad().into(),
            };
            gate.matrix().unwrap()
        })
        .reduce(|acc, mat| mat.dot(&acc))
        .unwrap()
}

/// Calculate the process fidelity of two unitary matrices, which ignores global phase.
fn process_fidelity(left: &Array2<Complex64>, right: &Array2<Complex64>) -> f64 {
    let trace = (left.mapv(|x| x.conj()) * right).sum();
    (trace / left.nrows() as f64).norm_sqr()
}

// --- Tests of `SmallAngleSynthesis` ---

const EPSILON: f64 = 1e-3;

/// Build a program of `rotations` that all act on one qid, and run the pass on it.
///
/// Returns the output, and whether the pass reported that it modified the program.
fn run_pass(rotations: &[PauliRotation]) -> (Mir, bool) {
    let mut mir = Mir::new();
    let width = rotations[0].paulis().len() as u32;
    let qid = mir
        .resource_table_mut()
        .add_qid(QidInfo::base(width))
        .unwrap();
    for rot in rotations {
        mir.instructions_mut().push_back(MirInstruction::new(
            MirOp::PauliRotation(rot.clone()),
            QidList::new(vec![qid]),
            Default::default(),
            Default::default(),
        ));
    }

    // `PassManager::run` does not return `ir_modified`, so call the pass directly.
    let mut context = PassContext::dummy();
    let out = SmallAngleSynthesis::new(EPSILON)
        .run(Box::new(mir), &mut context)
        .unwrap();
    (*out, context.ir_modified)
}

/// Check that `out` contains only Clifford+T rotations, and has the same unitary as `expected`
/// up to a global phase and an error of `EPSILON` for each rotation.
fn assert_synthesized(out: &Mir, expected: &[PauliRotation]) {
    out.verify().unwrap();
    let rotations = get_rotations(out);
    for rot in &rotations {
        assert_eq!(rot.angle().get() % AngleType::T_LIKE.get(), 0.0, "{rot}");
    }

    let fidelity = process_fidelity(&unitary(expected), &unitary(&rotations));
    let error = EPSILON * expected.len() as f64;
    assert!(
        fidelity >= 1.0 - error.powi(2),
        "{expected:?} has fidelity {fidelity}"
    );
}

/// Rotations that are neither Clifford nor T become equivalent Clifford+T sequences.
#[test]
fn small_angles_are_synthesized() {
    let programs: [&[PauliRotation]; 13] = [
        // A single Pauli.
        &[rotation(&[X], 0.1)],
        &[rotation(&[Y], 0.1)],
        &[rotation(&[Z], 0.1)],
        &[rotation(&[I, X], 0.1)],
        // Several Paulis, with each Pauli as the first one.
        &[rotation(&[X, Z], 0.1)],
        &[rotation(&[I, Y, X], 0.1)],
        &[rotation(&[Z, I, Y], 0.1)],
        // Angles with a Clifford component.
        &[rotation(&[X], 0.7)],
        &[rotation(&[X, Z], -0.1)],
        // Several rotations, whose neighbors do not commute.
        &[
            rotation(&[X], 0.1),
            rotation(&[Z], 0.5),
            rotation(&[Y], 0.7),
        ],
        &[rotation(&[X, Z], 0.1), rotation(&[I, X], -0.1)],
        // The same angle modulo a Clifford, about different Paulis.
        &[rotation(&[X, Z], 0.125), rotation(&[I, Y], 0.625)],
        // An angle whose Hadamards all cancel.
        &[rotation(&[X, Z], 0.12)],
    ];
    for program in programs {
        let (out, modified) = run_pass(program);
        assert!(modified);
        assert_synthesized(&out, program);
    }
}

/// Rotations that are already Clifford or T are not synthesized.
#[test]
fn clifford_and_t_rotations_are_unchanged() {
    let rotations = [
        rotation(&[X, Z], 0.25),
        rotation(&[I, Y], 0.5),
        rotation(&[Z, Z], 1.0),
        rotation(&[Y, I], -0.75),
    ];
    let (out, modified) = run_pass(&rotations);
    assert!(!modified);
    assert_eq!(get_rotations(&out), rotations);
}

/// Rotations about the identity are only a global phase, so the pass ignores them.
#[test]
fn identity_rotations_are_unchanged() {
    let rotations = [rotation(&[I, I], 0.1), rotation(&[I, I], 0.7)];
    let (out, modified) = run_pass(&rotations);
    assert!(!modified);
    assert_eq!(get_rotations(&out), rotations);
}
