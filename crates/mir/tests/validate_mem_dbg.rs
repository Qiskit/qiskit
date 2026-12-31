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

//! Validate the memory analysis of MIR structs with the `mem_dbg` feature.

use mem_dbg::{DbgFlags, MemDbg, MemSize, SizeFlags};
use qiskit_mir::ops::pbc::{AngleType, Pauli, PauliRotation, PauliString};
use qiskit_mir::prelude::*;
use qiskit_mir::qid::BitLayout;

#[test]
fn mir_mem_dbg() {
    let mut mir = Mir::new();
    let empty = mir.mem_size(SizeFlags::default());

    let qids = (0..2)
        .map(|_| mir.resource_table_mut().add_qid(QidInfo::base(1)).unwrap())
        .collect();
    let with_qids = mir.mem_size(SizeFlags::default());
    assert!(with_qids > empty, "qids should be counted");

    mir.instructions_mut().push_back(MirInstruction::new(
        MirOp::PauliRotation(PauliRotation::new(
            PauliString::new(vec![Pauli::X; 2]),
            AngleType::new(0.5),
        )),
        QidList::new(qids),
        SymbolIdList::default(),
        SymbolIdList::default(),
    ));
    let with_instruction = mir.mem_size(SizeFlags::default());
    assert!(
        with_instruction > with_qids,
        "instructions should be counted"
    );

    // Check that the memory tree can be rendered.
    mir.mem_dbg_on(&mut String::new(), DbgFlags::default())
        .unwrap();
}

/// A full table uses the space it reserved, plus the heap memory of its alias layouts.
#[test]
fn resource_table_mem_size() {
    let mut table = ResourceTable::with_capacity(QidSpace::Virtual, 2, 1);
    let reserved = table.mem_size(SizeFlags::CAPACITY);
    let without_relation = ResourceTable::with_capacity(QidSpace::Virtual, 2, 0);
    assert!(
        reserved > without_relation.mem_size(SizeFlags::CAPACITY),
        "reserved relations should be counted"
    );

    // Fill the reserved space. Adding the alias also adds its relation to `base`.
    let base = table.add_qid(QidInfo::base(1)).unwrap();
    let layout = [Some(base.bit(0)), None, None];
    table
        .add_qid(QidInfo::new(BitLayout::Alias(layout.into())))
        .unwrap();
    let full = reserved + size_of_val(&layout);
    assert_eq!(table.mem_size(SizeFlags::default()), full);
    assert_eq!(table.mem_size(SizeFlags::CAPACITY), full);
}
