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

//! Print and check the measurement table's recipe for one 11-qubit Pauli.
//!
//! Usage: `cargo run --release -p qiskit-mir-targets --example bb_table_chain -- ZXIIIIIIIII`

use qiskit_mir_targets::bb::{
    self, MeasurementTable,
    measurement_table::PackedData,
    pauli::{Pauli as MirPauli, SinglePauli as SingleMirPauli},
};

/// Parse a Pauli string of 11 letters over `I`, `X`, `Y`, `Z` into MIR format: `[low, high]`
/// halves, with the pivot (slot 0) dropped by `PackedData::pack`.
///
/// The string is read in the order MIR prints it (the first letter is the highest bit).
///
/// # Errors
///
/// If the string contains letters other than `I`, `X`, `Y`, `Z`, or is not of length 11.
fn parse_pauli(s: &str) -> Result<PackedData, String> {
    if s.chars().count() != 11 {
        return Err(format!("`{s}`: expected 11 letters over IXYZ"));
    }
    let mut halves = [MirPauli::<6>::I; 2];
    for (i, c) in s.chars().rev().enumerate() {
        let slot = i + 1; // slot 0 is the pivot, dropped by `pack`
        let (half, bit) = if slot < 6 {
            (0, slot as u8)
        } else {
            (1, (slot - 6) as u8)
        };
        let single = match c {
            'I' => continue,
            'X' => MirPauli::<6>::x(bit),
            'Y' => MirPauli::<6>::y(bit),
            'Z' => MirPauli::<6>::z(bit),
            _ => return Err(format!("`{s}`: bad letter `{c}` (use I, X, Y, Z)")),
        };
        halves[half] = halves[half].matmul(single);
    }
    Ok(PackedData::pack(halves))
}

/// Get the 11 data letters of a `PackedData` (remove `Display`'s 12th letter, a placeholder).
fn data_str(p: PackedData) -> String {
    p.to_string()[..11].to_string()
}

/// Format a full 12-qubit native (rotation or measurement) as `data|pivot`.
fn native_str(m: [MirPauli<6>; 2]) -> String {
    let [low, high] = m;
    let low = low.to_string();
    // `Display` writes the highest bit first, so the last letter of `low` (bit 0) is the pivot.
    let (low_data, pivot) = low.split_at(5);
    format!("{high}{low_data}|{pivot}")
}

/// Print and check the MIR measurement table's recipe for one 11-qubit Pauli `p`.
///
/// For each pivot (I, X, Y, Z):
///
/// - walk the chain with `table.next(cur, pivot)` and print it as (pauli, instruction) rows:
///   one `rotate` row per hop, then a final `measure` row;
/// - compute the expected data rotation for each hop as `r_data = cur ^ next`, verify that `cur`
///   anticommutes with `r_data`, and find a matching 12-qubit native rotation `r`;
/// - check that the last Pauli, with the pivot letter added, is in the native measurements list;
/// - check that the number of hops equals `table.chain_len(p, pivot)`.
///
/// Also check that `best_chain_any` and `best_chain_pauli` (length and pivot) equal the shortest
/// measured chain (over all pivots, and over X, Y, Z respectively).  Ties between pivots are
/// resolved by `SinglePauli`'s `Ord`, the same as in the table.
///
/// The checks print `true` / `false` for now, we can convert them to unit tests later on.
///
/// # Arguments
///
/// * `table` - the MIR measurement table.
/// * `native_rotations` - the table's native rotations.
/// * `native_measures` - the table's native measurements.
/// * `p` - the input Pauli, data qubits only.
#[allow(clippy::print_stdout)]
fn print_chain(
    table: &MeasurementTable,
    native_rotations: &[[MirPauli<6>; 2]],
    native_measures: &[[MirPauli<6>; 2]],
    p: PackedData,
) {
    let mut hops_per_pivot = Vec::new();

    println!("input: {}", data_str(p));
    println!();

    for pivot in SingleMirPauli::INDEX_ORDER {
        let expected = table.chain_len(p, pivot);
        println!("pivot={pivot}   expected chain_len={expected}");
        println!("  #  pauli        instruction");

        // Print one row per hop: the Pauli, and a 12-qubit native rotation `r` applied to it in order to reach next step.
        // On data qubits, `next = cur.evolve_pi_2(r_data) == cur ^ r_data` when `cur` anticommutes with `r_data`.
        // We compute `r_data` directly as `r_data = cur ^ next`, verify that `cur` anticommutes with `r_data`,
        // and find the first 12-qubit native rotation `r` whose data qubits match `r_data`.
        // If no native rotation matches, we print an error (should not happen on a valid chain).
        let (mut cur, mut hops, mut all_native) = (p, 0u8, true);
        while let Some(next) = table.next(cur, pivot) {
            let r_data = PackedData::from_index_unmasked(cur.index() ^ next.index());
            let anticommutes = cur.anticommutes(r_data);
            let rotation = native_rotations
                .iter()
                .find(|r| PackedData::pack(**r) == r_data);
            match rotation {
                Some(r) if anticommutes => {
                    println!("  {hops}  {}  rotate   {}", data_str(cur), native_str(*r));
                }
                Some(r) => {
                    all_native = false;
                    println!(
                        "  {hops}  {}  rotate   {} (does not anticommute)",
                        data_str(cur),
                        native_str(*r)
                    );
                }
                None => {
                    all_native = false;
                    println!(
                        "  {hops}  {}  rotate   NO NATIVE (computed {})",
                        data_str(cur),
                        data_str(r_data)
                    );
                }
            }
            hops += 1;
            cur = next;
            if hops > 15 {
                println!("  chain length > 15?");
                break;
            }
        }

        // last row is the measurement, should be a native with this pivot letter.
        let end_native = native_measures
            .iter()
            .find(|m| m[0].at(0) == pivot && PackedData::pack(**m) == cur);
        match end_native {
            Some(m) => println!("  {hops}  {}  measure  {}", data_str(cur), native_str(*m)),
            None => println!(
                "  {hops}  {}  measure  NO NATIVE with pivot {pivot}",
                data_str(cur)
            ),
        }

        println!(
            "  hops == chain_len: {}  ({hops} vs {expected})",
            hops == expected
        );
        println!("  every rotation is native: {all_native}");
        println!(
            "  last measure is native, pivot {pivot}: {}",
            end_native.is_some()
        );
        hops_per_pivot.push((hops, pivot));
        println!();
    }

    // best_chain_* vs the measured (hops, pivot).  `min` on the tuple breaks ties by the enum order
    // (I < X < Z < Y), the same as the table.
    let best_any = table.best_chain_any(p);
    let best_pauli = table.best_chain_pauli(p);
    let min_any = *hops_per_pivot.iter().min().expect("there are 4 pivots");
    let min_pauli = *hops_per_pivot
        .iter()
        .skip(1)
        .min()
        .expect("there are 3 non-identity pivots");
    println!();
    println!(
        "  best_chain_any   {best_any:?}  measured min {min_any:?}  equal: {}",
        best_any == min_any
    );
    println!(
        "  best_chain_pauli {best_pauli:?}  measured min {min_pauli:?}  equal: {}",
        best_pauli == min_pauli
    );
}

fn main() -> Result<(), String> {
    let pauli = std::env::args()
        .nth(1)
        .ok_or("usage: bb_table_chain PAULI11   (for example ZXIIIIIIIII)")?;
    let p = parse_pauli(&pauli)?;

    let table = MeasurementTable::from_automorphisms(&bb::SHIFT_AUTOMORPHISMS_G);
    let native_rotations: Vec<_> = bb::native_rotations(&bb::SHIFT_AUTOMORPHISMS_G).collect();
    let native_measures: Vec<_> = bb::native_measures(&bb::SHIFT_AUTOMORPHISMS_G).collect();

    print_chain(&table, &native_rotations, &native_measures, p);
    Ok(())
}
