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

//! An example memory report for MIR.
//!
//! Shows how much memory a `Mir` takes per instruction as it grows to millions of instructions, and
//! how that memory divides between the instructions and the tables.
//!
//! Run with:
//! ```bash
//! cargo run --example memory_report -p qiskit-mir --features mem_dbg
//! ```

#![allow(clippy::print_stdout)]

use mem_dbg::{DbgFlags, MemDbg, MemSize, SizeFlags};
use qiskit_mir::ops::pbc::{AngleType, Pauli, PauliRotation, PauliString};
use qiskit_mir::prelude::*;

const NUM_QIDS: u32 = 1_000;

/// Build a 2-qubit `PauliRotation` instruction.
fn pauli_rotation_instruction(qids: &[Qid]) -> MirInstruction {
    let op = MirOp::PauliRotation(PauliRotation::new(
        PauliString::new(vec![Pauli::X; 2]),
        AngleType::new(0.5),
    ));
    MirInstruction::new(
        op,
        QidList::new(qids.to_vec()),
        SymbolIdList::default(),
        SymbolIdList::default(),
    )
}

/// Build a `Mir` with `NUM_QIDS` single-qubit qids and `n` instructions that cycle through their
/// neighboring pairs.
fn build_mir(n: u32) -> Mir {
    let mut mir = Mir::new();
    let qids = (0..NUM_QIDS)
        .map(|_| mir.resource_table_mut().add_qid(QidInfo::base(1)).unwrap())
        .collect::<Vec<_>>();
    for pair in qids.windows(2).cycle().take(n as usize) {
        mir.instructions_mut()
            .push_back(pauli_rotation_instruction(pair));
    }
    mir
}

fn main() {
    println!("=== Mir (2-qubit PauliRotation on {NUM_QIDS} qids) ===");
    println!();
    println!("--- 1. Scaling with the number of instructions ---");
    println!("used:      items in use + their heap data");
    println!("allocated: used + spare Vec capacity");
    println!();
    println!(
        "{:>10}  {:>14}  {:>14}  {:>12}  {:>12}",
        "N", "used", "allocated", "used/instr", "alloc/instr"
    );
    let mut last = None;
    for n in [1_000_u32, 10_000, 100_000, 1_000_000] {
        let mir = build_mir(n);
        let used = mir.mem_size(SizeFlags::default());
        let allocated = mir.mem_size(SizeFlags::CAPACITY);
        println!(
            "{:>10}  {:>12} B  {:>12} B  {:>10.2} B  {:>10.2} B",
            n,
            used,
            allocated,
            used as f64 / f64::from(n),
            allocated as f64 / f64::from(n),
        );
        last = Some((n, mir));
    }

    let (n, mir) = last.expect("at least one size");
    println!();
    println!("--- 2. Mir layout ({n} instructions) ---");

    // Note: `DbgFlags::RUST_LAYOUT` on enums needs the nightly build and we currently use stable.
    // It would panic if the tree walk reaches an enum (`MirOp`, `Slot`,
    // `Pauli`, `QidSpace`, `BitLayout`).  It is only safe here because `mem_dbg` prints a `Vec`
    // as a single leaf, so the walk stops at `slots` and never reaches `Slot` or `MirOp`, and
    // because `ResourceTable` is also a leaf, so the walk never reaches `QidSpace` or `BitLayout`.
    mir.mem_dbg(DbgFlags::default() | DbgFlags::CAPACITY | DbgFlags::RUST_LAYOUT)
        .expect("failed to print mem_dbg tree");

    // `mem_dbg` prints a `Vec` as a single leaf, so the tree above stops at `slots`. Break one
    // instruction down instead: this shows where the per-node heap data comes from.
    let instruction = pauli_rotation_instruction(&[Qid::virt(0), Qid::virt(1)]);
    println!();
    println!("--- 3. MirInstruction layout ---");

    // Don't use `RUST_LAYOUT` flad, since it requires the nigthly build for the inner enums.
    // Fields are printed in declaration order instead.
    instruction
        .mem_dbg(DbgFlags::default())
        .expect("failed to print mem_dbg tree");
}
