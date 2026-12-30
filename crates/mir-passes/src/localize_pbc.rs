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

//! Localize multi-module PBC operations to single modules.

use hashbrown::HashMap;

use qiskit_mir::prelude::*;
use qiskit_passmanager::{PassContext, StaticPass};

/// Decompose PBC operations (non-Clifford rotations and measurements) that span more
/// than one module into in-module operations, linked by ZZ projections between the
/// pivots of neighboring modules.
///
/// [tdg-paper]: https://arxiv.org/abs/2506.03094
///
/// TODO: the link is always `ZZ`, which is native between neighboring GrossTarget modules. Another
/// target might need a different basis.
///
/// # Preconditions
///
/// * Run [`ModularizePbc`](crate::modularize_pbc::ModularizePbc) first.
///
/// # Postconditions
///
/// * No measurement or non-Clifford rotation acts on more than one module.
///
/// * The only inter-module operations that this pass adds are `ZZ` projections on the ancillas of
///   neighboring modules.
///
/// TODO: should this merge with `SmallAngleToAncilla` (#17853)? That pass handles rotations on one
/// module, and this pass handles rotations and measurements on two or more. As far as I understand
/// the order of the two passes does not matter but I think conceptually this pass makes sense to be
/// separated and ran first.
///
/// TODO: how does this pass know which modules are neighbors? `GrossTarget` does not store
/// connectivity yet. I'm also assuming layout is a precondition of ModularizePbc as well,
/// modules are only useful if defined on physical qids, but maybe I should be more careful?
///
/// TODO: language consistency, ancilla or pivot?
pub struct LocalizePbc {
    /// Mapping from the data qid of each module to its ancilla.
    // TODO: where should this come from? `SmallAngleToAncilla` needs the same map.
    // keeps this pass target-agnostic, read the target/ancilla_for map from the `PassContext`?
    // for now, assume the caller builds this mapping
    _ancilla_for: HashMap<Qid, Qid>,
}

impl LocalizePbc {
    pub fn new(_ancilla_for: HashMap<Qid, Qid>) -> Self {
        Self { _ancilla_for }
    }
    fn localize(&self, _ir: &mut Mir, _idx: Index) -> anyhow::Result<bool> {
        Ok(false)
    }
}

impl StaticPass<Mir> for LocalizePbc {
    fn run(&self, mut ir: Box<Mir>, context: &mut PassContext) -> anyhow::Result<Box<Mir>> {
        let mut modified = false;
        let mut next_index = ir.instructions().head_index();
        while let Some(cur_index) = next_index {
            next_index = ir.instructions()[cur_index].next();
            modified |= self.localize(&mut ir, cur_index)?;
        }
        context.ir_modified = modified;
        Ok(ir)
    }
}
