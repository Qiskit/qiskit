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

use std::sync::Arc;

use qiskit_mir::{
    instruction::MirInstruction,
    line_graph::Index,
    mir::Mir,
    ops::MirOp,
    ops::pbc::{self, AngleType, Pauli, PauliString},
    qid::{Qid, QidList},
};
use qiskit_mir_targets::bb::{self, measurement_table::PackedData};
use qiskit_passmanager::{PassContext, StaticPass};

#[derive(thiserror::Error, Debug)]
pub enum NativizePbcError {
    // Plausibly we shouldn't need to even check for this; the MIR is invalid if it occurs.  It's
    // here because we don't have a clear policy on what pre-conditions we can expect and what
    // behaviour we are allowed to have if they are violated.
    #[error("encountered an invalid Pauli-string length")]
    InvalidPauliStringLength,
}

/// Rewrite PBC operations on data and modules into "native" sets of PBC operations for the target.
///
/// This is very similar to what the [Tour de Gross paper][tdg-paper] describes as "native"
/// PBC operations, but this pass is not limited to the same order of operations.
///
/// [tdg-paper]: https://arxiv.org/abs/2506.03094
///
/// # Preconditions
///
/// * Run [`ModularizePbc`](crate::modularize_pbc::ModularizePbc) first, targeting the data qids or
///   module qids.
///
///   This pass only touches PBC operations that act only on entire-data/module compound physical
///   qids.  Operations on the single-bit physical qids or any virtual qids are left untouched.
///
/// * Run routing / module localization first.
///
///   This pass transforms in-module measurements and inter-connected-module measurements, but does
///   not implement its own routing.  A pass must first run that decomposes 3+ module operations
///   into 1- and 2-module operations, and all modules must be connected.
///
///   TODO: we haven't written such a pass yet.
///
/// # Transformations
///
/// * Single-module PPMs acting on the `data` or `module` qid are legalized by inserting native
///   Clifford rotation sequences on either side.  This pass does not insert data dependence on the
///   pivot where none previously existed; a later pass is responsible for the data-flow analysis to
///   know when it is safe to use the pivot.
///
///   **Note**: in particular, the inserted rotations may not be at program points where the pivot
///   is safe to use.
///
/// * TODO: nativisation of connected two-module measurements.
///
/// * TODO: decide whether to nativise rotations in this pass, or in another; this is more
///   complicated because nativisation here requires additional live-range analysis of the pivot.
///
/// # Postconditions
///
/// * All PPMs that match the above preconditions will be written to involve only native PBC
///   operations.
///
/// * Operations that do not match a condition are left untouched.
pub struct NativizePbc {
    target: Arc<bb::GrossTarget>,
}
impl NativizePbc {
    pub fn new(target: Arc<bb::GrossTarget>) -> Self {
        Self { target }
    }

    /// Get the module of a given `qid`, if any.
    #[inline]
    fn module_of(&self, qid: Qid) -> Option<&bb::GrossModule> {
        self.target
            .module_from_qid(qid)
            .and_then(|id| self.target.modules().get(id))
    }

    /// Nativize a single-module PPM at `idx` that is on the `module` qid.
    ///
    /// **Panics** if `idx` does not correspond to a PPM on a valid module `qid`.
    fn nativize_ppm_module_inmodule(
        &self,
        ir: &mut Mir,
        idx: Index,
    ) -> Result<bool, NativizePbcError> {
        let Some((paulis, &[qid])) = extract_ppm(ir, idx) else {
            panic!("caller must ensure a single-qid PPM");
        };
        let module = self
            .module_of(qid)
            .expect("caller must ensure a module qid");
        assert_eq!(module.module(), qid, "caller must ensure a module qid");
        let table = &self.target.measurement_tables()[module.table_id()];
        let (&pivot, meas) = paulis
            .as_slice()
            .split_first()
            .ok_or(NativizePbcError::InvalidPauliStringLength)?;
        let meas = pack_pauli_11q(meas).ok_or(NativizePbcError::InvalidPauliStringLength)?;
        match insert_inmodule_ppm_rotations(ir, idx, meas, pivot, table, module.data()) {
            Some(meas) => {
                let MirOp::PauliMeasure(ppm) = ir.instructions_mut()[idx].weight_mut().op_mut()
                else {
                    unreachable!("this branch is known to have a PPM at `idx`");
                };
                *ppm = pbc::PauliMeasure::new(unpack_pauli_12q(meas, pivot));
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Nativize a single-module PPM at `idx` that is on the `data` qid.
    ///
    /// **Panics** if `idx` does not correspond to a PPM on a valid data `qid`.
    fn nativize_ppm_data_inmodule(
        &self,
        ir: &mut Mir,
        idx: Index,
    ) -> Result<bool, NativizePbcError> {
        let Some((paulis, &[data])) = extract_ppm(ir, idx) else {
            panic!("caller must ensure a single-qid PPM");
        };
        let module = self.module_of(data).expect("caller must ensure a data qid");
        assert_eq!(module.data(), data, "caller must ensure a data qid");
        let table = &self.target.measurement_tables()[module.table_id()];
        let meas =
            pack_pauli_11q(paulis.as_slice()).ok_or(NativizePbcError::InvalidPauliStringLength)?;
        let pivot = Pauli::I;
        match insert_inmodule_ppm_rotations(ir, idx, meas, pivot, table, module.data()) {
            Some(meas) => {
                let MirOp::PauliMeasure(ppm) = ir.instructions_mut()[idx].weight_mut().op_mut()
                else {
                    unreachable!("this branch is known to have a PPM at `idx`");
                };
                // This leaves the PPM as an 11q measurement on only the data qubits.  That's
                // semantically equivalent to the 12q measurement with identity on the pivot, and
                // this pass doesn't handle live-range analysis to know if we can use the pivot.
                *ppm = pbc::PauliMeasure::new(unpack_pauli_11q(meas));
                Ok(true)
            }
            None => Ok(false),
        }
    }
}
impl StaticPass<Mir> for NativizePbc {
    fn run(&self, mut ir: Box<Mir>, ctx: &mut PassContext) -> anyhow::Result<Box<Mir>> {
        let mut modified = false;
        let mut next_index = ir.instructions().head_index();
        while let Some(cur_index) = next_index {
            let node = &ir.instructions()[cur_index];
            // Set up the `next` pointer immediately so it ignores any additions we make around the
            // current node.
            next_index = node.next();
            let inst = node.weight();
            match inst.op() {
                MirOp::PauliMeasure(_) => {
                    let &[qid] = inst.qids().inner() else {
                        // TODO: this pass should also be able to handle two-module PPMs on
                        // _connected_ modules, but the initial implementation is just in-module.
                        continue;
                    };
                    let Some(module) = self.module_of(qid) else {
                        // Either it's an invalid qid (which isn't our problem), or it's virtual.
                        continue;
                    };
                    if qid == module.module() {
                        modified |= self.nativize_ppm_module_inmodule(&mut ir, cur_index)?;
                    } else if qid == module.data() {
                        modified |= self.nativize_ppm_data_inmodule(&mut ir, cur_index)?;
                    }
                    // ... otherwise the op wasn't modularised, which isn't our problem; leave it.
                }
                MirOp::PauliRotation(_) => {
                    // TODO: we also need to handle `PauliRotation` of various forms of angle.  That
                    // includes choosing several things:
                    //
                    // * whether to apply the "multi-qubit rotation" -> "controlled-Pauli and
                    //   single-qubit rotation" transformation in this pass, or whether that should
                    //   be separate.
                    //
                    // * whether to emit a controlled Pauli at any point, or whether to immediately
                    //   decompose it into measurements.
                    //
                    // * how and when to track a Clifford frame update, or whether to write out
                    //   Paulis and re-collect it into a Clifford frame later.
                    //
                    // Nativising Pauli rotations for the bicycle architecture requires involving
                    // the pivot qubit directly and introducing more Pauli frames, which might make
                    // it more appropriate to live in a separate pass that runs before this, and
                    // limiting the scope of this to nativising Pauli measurements?
                }
                // Other non-PBC ops aren't handled by this pass anyway.
                _ => (),
            };
        }
        ctx.ir_modified = modified;
        Ok(ir)
    }
}

/// Convert from Pauli-slice format into the packed format used by measurement tables.
fn pack_pauli_11q(pauli: &[Pauli]) -> Option<PackedData> {
    if pauli.len() != 11 {
        return None;
    }
    let mut out = 0usize;
    for &p in pauli.iter().rev() {
        let p = p as usize;
        out <<= 1;
        out |= (p | (p << 10)) & 0b1000_0000_0001;
    }
    Some(PackedData::from_index_unmasked(out))
}
/// Convert from the measurement-table format back into an 11q Pauli string.
fn unpack_pauli_11q(pauli: PackedData) -> PauliString {
    PauliString::new(pauli.to_paulis().to_vec())
}
/// Convert from the measurement-table format to a 12q Pauli string, prepending the given `pivot`
/// qubit.
fn unpack_pauli_12q(pauli: PackedData, pivot: Pauli) -> PauliString {
    let mut out = Vec::with_capacity(12);
    out.push(pivot);
    out.extend(pauli.to_paulis());
    PauliString::new(out)
}

/// True iff conjugating `meas` by `rot` causes the conjugated measure to have the same polarity as
/// `meas`, in the form `exp(-i pi/4 rot) . meas . exp(i pi/4 rot)`.
///
/// In this, we're treating `meas`, `rot` and the implied conjugated measurement as being the
/// "Hermitian" Pauli form; that is, wherever `rot` has both the `x` and `z` bits set, we read a
/// literal `Y`, not `-iY`, and the same in `meas` and the conjugated measurement.
///
/// The result of this is meaningless if `meas` and `rot` commute, which can't ever happen in a
/// valid measurement table.
fn conjugation_keeps_measurement_polarity(meas: PackedData, rot: PackedData) -> bool {
    let (m, r) = (meas.value(), rot.value());
    let mx_rz = m & (r >> 11);
    let mz_rx = (m >> 11) & r;
    // Qubitwise anticommutation; this is where the multiplication and its output involves all of
    // `XYZ` (e.g. it's not `X.X == 1` or `X.1 == X` or the like).
    let anti = mx_rz ^ mz_rx;
    let out = m ^ r;
    // For places where all three Paulis are used (`anti`), `(!out.y) ^ (m.z & r.x)` marks the
    // places where they appear in cyclic order `X . Y = iZ`.  It's easiest to understand by writing
    // out a truth table:
    //
    //               out_not_y
    //  mr actual mz_rx  |  cyclic
    //  XY   iZ     0    1    1
    //  XZ  -iY     0    0    0
    //  YX  -iZ     1    1    0
    //  YZ   iX     0    1    1
    //  ZX   iY     1    0    1
    //  ZY  -iX     1    1    0
    let out_not_y = out ^ (out >> 11);
    let cyclic = anti & (out_not_y ^ mz_rx);
    // If `|x|` is the number of ones, then `|anti| + 2|cyclic|` is the power of `-i` in the output.
    // A table requires `meas` and `rot` to anticommute in total, so we never see `1` or `-1` phase.
    // The measurement result is retained if the output phase is `-i` and negated if it's `i`.
    ((anti.count_ones() / 2) + cyclic.count_ones()).is_multiple_of(2)
}

/// Extract the Pauli string and qid list from the PPM at a given instruction index.
///
/// Returns `None` if there is no PPM in the specified location.
fn extract_ppm(ir: &Mir, idx: Index) -> Option<(&PauliString, &[Qid])> {
    ir.instructions().data(idx).and_then(|n| {
        let inst = n.weight();
        let MirOp::PauliMeasure(ppm) = inst.op() else {
            return None;
        };
        Some((ppm.paulis(), inst.qids().inner()))
    })
}

/// Insert the legalising "native rotations" around a PPM that measures the string `meas` on the
/// data and `pivot` on the pivot, using the given `table`.
///
/// The native rotations are inserted around the program point `idx` on qid `data`.  This function
/// assumes that `idx` points to the PPM in question, and that `data` is the 11q data qid of the
/// relevant module.
///
/// Returns the new Pauli to measure on the data qubits, if a rewrite occurred.  Returns `None` if
/// no rewrite occurred.  The polarity of the measurement will always be the same as the input.
fn insert_inmodule_ppm_rotations(
    ir: &mut Mir,
    idx: Index,
    mut meas: PackedData,
    pivot: Pauli,
    table: &bb::MeasurementTable,
    data: Qid,
) -> Option<PackedData> {
    let mut modified = false;
    while let Some(next) = table.next(meas, pivot) {
        modified = true;
        let rot = next.compose(meas);
        let angle = if conjugation_keeps_measurement_polarity(next, rot) {
            -AngleType::S_LIKE
        } else {
            AngleType::S_LIKE
        };
        let rot_op = |angle| pbc::PauliRotation::new(unpack_pauli_11q(rot), angle);
        // This inserts the native rotations on the data qid, even though they'll actually neeed to
        // involve the pivot as an ancilla to load them.  This is because this pass doesn't do any
        // live-range analysis on the pivot; we can't be sure that the current location in the
        // instruction order is valid without further data analysis, which we defer to a later pass.
        //
        // If `pivot` is not `I`, it's likely that this _isn't_ a valid location; the `pivot` is
        // most likely live in that case.  If it is `I`, it could go either way.
        ir.instructions_mut().insert_before(
            idx,
            MirInstruction::new(
                MirOp::PauliRotation(rot_op(angle)),
                QidList::new(vec![data]),
                Default::default(),
                Default::default(),
            ),
        );
        // TODO: this is inserting an explicit Clifford operation _after_ the measurement.  This is
        // not necessarily a good idea; we may instead want to keep hold of this in memory and
        // propagate it through other rotations and PPMs prior to attempting to synthesise them.
        // For an initial implementation, we simply output the chain verbatim.
        ir.instructions_mut().insert_after(
            idx,
            MirInstruction::new(
                MirOp::PauliRotation(rot_op(-angle)),
                QidList::new(vec![data]),
                Default::default(),
                Default::default(),
            ),
        );
        meas = next;
    }
    modified.then_some(meas)
}
