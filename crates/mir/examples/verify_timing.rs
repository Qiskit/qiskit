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

//! Timing report for [`Mir::verify`], by the number of qids in the program and in each instruction.
//!
//! Run with:
//! ```bash
//! cargo run --release --example verify_timing -p qiskit-mir
//! ```

#![allow(clippy::print_stdout)]

use std::time::Instant;

use qiskit_mir::ops::pbc::{AngleType, Pauli, PauliRotation, PauliString};
use qiskit_mir::prelude::*;

const NUM_INSTRUCTIONS: u32 = 100_000;

/// Build a program with `num_qids` qids, where each instruction is a [`PauliRotation`] on `width`
/// neighboring qids.
fn build_mir(num_qids: usize, width: usize) -> Mir {
    let mut mir = Mir::new();
    let qids = (0..num_qids)
        .map(|_| mir.resource_table_mut().add_qid(QidInfo::base(1)).unwrap())
        .collect::<Vec<_>>();
    let rotation = MirOp::PauliRotation(PauliRotation::new(
        PauliString::new(vec![Pauli::X; width]),
        AngleType::new(0.5),
    ));
    for neighbors in qids.windows(width).cycle().take(NUM_INSTRUCTIONS as usize) {
        mir.instructions_mut().push_back(MirInstruction::new(
            rotation.clone(),
            QidList::new(neighbors.to_vec()),
            SymbolIdList::default(),
            SymbolIdList::default(),
        ));
    }
    mir
}

fn main() {
    println!("{:>8} {:>8} {:>16}", "qids", "width", "ns/instruction");
    for width in [2, 12, 108] {
        for num_qids in [1_000, 10_000, 100_000] {
            let mir = build_mir(num_qids, width);
            let start = Instant::now();
            mir.verify().unwrap();
            let time = start.elapsed() / NUM_INSTRUCTIONS;
            println!("{num_qids:>8} {width:>8} {:>16}", time.as_nanos());
        }
    }
}
