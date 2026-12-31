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

//! Print the measurement table's recipe for one 11-qubit Pauli.
//!
//! For each pivot Pauli, this prints the chain of native rotations that takes the input to a
//! native measurement.  The chains are validated by the unit tests in `measurement_table.rs`.
//!
//! The input and the Paulis in the chain are printed as 11 letters, over the data qubits only.  The
//! native rotations and the final native measurement are printed as 12 letters, where the last
//! letter is the pivot qubit.  All Paulis are printed with the highest qubit first.
//!
//! Usage: `cargo run --release -p qiskit-mir-targets --example bb_table_chain ZXIIIIIIIIX`
use qiskit_mir_targets::bb::{
    self, MeasurementTable,
    measurement_table::PackedData,
    pauli::{Pauli as MirPauli, SinglePauli},
};

/// Get the 11 data letters of a `PackedData` (remove `Display`'s 12th letter, a placeholder).
fn data_str(p: PackedData) -> String {
    p.to_string()[..11].to_string()
}

/// Print the chain of native rotations and the final native measurement for each pivot.
///
/// Each hop is printed as the current Pauli, then the 12-qubit native rotation applied to it.
/// The last row is the native measurement: the final Pauli of the chain, with the pivot Pauli.
#[allow(clippy::print_stdout)]
fn print_chain(table: &MeasurementTable, native_rotations: &[[MirPauli<6>; 2]], p: PackedData) {
    println!("input: {}", data_str(p));
    for pivot in SinglePauli::INDEX_ORDER {
        println!();
        println!("pivot={pivot}  ({} rotations)", table.chain_len(p, pivot));
        let mut cur = p;
        let mut hop = 0;
        while let Some(next) = table.next(cur, pivot) {
            // `next = cur ^ r_data` when `cur` anticommutes with `r_data` --> `r_data = cur ^ next`
            let r_data = PackedData::from_index_unmasked(cur.index() ^ next.index());
            let rotation = native_rotations
                .iter()
                .find(|r| PackedData::pack(**r) == r_data)
                .expect("the table only uses native rotations");
            println!(
                "  {hop}  {}  rotate {}{}",
                data_str(cur),
                rotation[1],
                rotation[0]
            );
            hop += 1;
            cur = next;
        }
        println!("  {hop}  {}{pivot}  measure", data_str(cur));
    }
}

fn main() -> Result<(), String> {
    let arg = std::env::args()
        .nth(1)
        .ok_or("usage: bb_table_chain PAULI11   (for example ZXIIIIIIIIX)")?;
    let p = PackedData::from_ascii(arg.as_bytes())
        .ok_or_else(|| format!("`{arg}`: expected 11 letters over I, X, Y, Z"))?;

    let automorphisms = &bb::SHIFT_AUTOMORPHISMS_G;
    let table = MeasurementTable::from_automorphisms(automorphisms);
    let native_rotations: Vec<_> = bb::native_rotations(automorphisms).collect();
    print_chain(&table, &native_rotations, p);
    Ok(())
}
