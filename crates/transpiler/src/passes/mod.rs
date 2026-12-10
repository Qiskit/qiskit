// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Module for transpiler pass implementations
//!
//! This module contains function definitions for transpiler passes
//! these fall into two categories per pass. The standalone transpiler
//! pass functions are {verb}_pass_name where verb is typically run. These
//! function are a standalone pass functions that operated directly on a
//! [DAGCircuit]. The second class are the functions that end in _mod. These
//! are Python submodule functions designed to be exported to the qiskit-pyext
//! crate. These are public to be passed to qiskit-pyext and are only used
//! for building Python submodules.

mod apply_layout;
mod barrier_before_final_measurement;
mod basis_translator;
mod check_map;
pub mod common;
mod commutation_analysis;
mod commutation_cancellation;
mod commutative_optimization;
mod consolidate_blocks;
mod constrained_reschedule;
mod convert_to_pauli_rotations;
mod dense_layout;
mod disjoint_layout;
mod elide_permutations;
mod filter_op_nodes;
mod gate_direction;
mod gates_in_basis;
#[cfg(feature = "py")]
mod high_level_synthesis;
mod instruction_duration_check;
mod inverse_cancellation;
mod litinski_transformation;
mod optimize_1q_gates_decomposition;
mod optimize_clifford_t;
mod remove_diagonal_gates_before_measure;
mod remove_identity_equiv;
pub mod sabre;
mod schedule_analysis;
mod split_2q_unitaries;
mod substitute_pi4_rotations;
#[cfg(feature = "py")]
mod synthesize_rz_rotations;
mod two_qubit_peephole;
pub mod unitary_synthesis;
mod unroll_3q_or_more;
pub mod vf2;
mod wrap_angles;

#[cfg(feature = "py")]
pub use apply_layout::apply_layout_mod;
pub use apply_layout::{apply_layout, update_layout};
#[cfg(feature = "py")]
pub use barrier_before_final_measurement::barrier_before_final_measurements_mod;
pub use barrier_before_final_measurement::run_barrier_before_final_measurements;
#[cfg(feature = "py")]
pub use basis_translator::basis_translator_mod;
pub use basis_translator::run_basis_translator;
#[cfg(feature = "py")]
pub use check_map::check_map_mod;
pub use check_map::run_check_map;
pub use commutation_analysis::analyze_commutations;
#[cfg(feature = "py")]
pub use commutation_analysis::commutation_analysis_mod;
pub use commutation_cancellation::cancel_commutations;
#[cfg(feature = "py")]
pub use commutation_cancellation::commutation_cancellation_mod;
#[cfg(feature = "py")]
pub use commutative_optimization::commutative_optimization_mod;
pub use commutative_optimization::run_commutative_optimization;
#[cfg(feature = "py")]
pub use consolidate_blocks::consolidate_blocks_mod;
pub use consolidate_blocks::{DecomposerType, run_consolidate_blocks};
#[cfg(feature = "py")]
pub use constrained_reschedule::constrained_reschedule_mod;
pub use constrained_reschedule::run_constrained_reschedule;
pub use convert_to_pauli_rotations::convert_to_pauli_rotations;
#[cfg(feature = "py")]
pub use convert_to_pauli_rotations::convert_to_pauli_rotations_mod;
pub use dense_layout::best_subset;
#[cfg(feature = "py")]
pub use dense_layout::dense_layout_mod;
#[cfg(feature = "py")]
pub use disjoint_layout::disjoint_utils_mod;
pub use disjoint_layout::{combine_barriers, distribute_components};
#[cfg(feature = "py")]
pub use elide_permutations::elide_permutations_mod;
pub use elide_permutations::run_elide_permutations;
pub use filter_op_nodes::filter_labeled_op;
#[cfg(feature = "py")]
pub use filter_op_nodes::filter_op_nodes_mod;
#[cfg(feature = "py")]
pub use gate_direction::gate_direction_mod;
pub use gate_direction::{
    check_direction_coupling_map, check_direction_target, fix_direction_coupling_map,
    fix_direction_target,
};
#[cfg(feature = "py")]
pub use gates_in_basis::gates_in_basis_mod;
pub use gates_in_basis::{gates_missing_from_basis, gates_missing_from_target};
#[cfg(feature = "py")]
pub use high_level_synthesis::{
    HighLevelSynthesisData, high_level_synthesis_mod, run_high_level_synthesis,
};
#[cfg(feature = "py")]
pub use instruction_duration_check::instruction_duration_check_mod;
pub use instruction_duration_check::run_instruction_duration_check;
#[cfg(feature = "py")]
pub use inverse_cancellation::inverse_cancellation_mod;
pub use inverse_cancellation::run_inverse_cancellation_standard_gates;
#[cfg(feature = "py")]
pub use litinski_transformation::litinski_transformation_mod;
pub use litinski_transformation::{LitinskiTransformationOptions, run_litinski_transformation};
#[cfg(feature = "py")]
pub use optimize_1q_gates_decomposition::optimize_1q_gates_decomposition_mod;
pub use optimize_1q_gates_decomposition::{
    Optimize1qGatesDecompositionState, run_optimize_1q_gates_decomposition,
};
#[cfg(feature = "py")]
pub use optimize_clifford_t::optimize_clifford_t_mod;
pub use optimize_clifford_t::run_optimize_clifford_t;
#[cfg(feature = "py")]
pub use remove_diagonal_gates_before_measure::remove_diagonal_gates_before_measure_mod;
pub use remove_diagonal_gates_before_measure::run_remove_diagonal_before_measure;
#[cfg(feature = "py")]
pub use remove_identity_equiv::remove_identity_equiv_mod;
pub use remove_identity_equiv::run_remove_identity_equiv;
#[cfg(feature = "py")]
pub use schedule_analysis::alap_schedule_analysis::alap_schedule_analysis_mod;
pub use schedule_analysis::alap_schedule_analysis::run_alap_schedule_analysis;
#[cfg(feature = "py")]
pub use schedule_analysis::asap_schedule_analysis::asap_schedule_analysis_mod;
pub use schedule_analysis::asap_schedule_analysis::run_asap_schedule_analysis;
#[cfg(feature = "py")]
pub use schedule_analysis::scheduling_mod;
pub use split_2q_unitaries::run_split_2q_unitaries;
#[cfg(feature = "py")]
pub use split_2q_unitaries::split_2q_unitaries_mod;
pub use substitute_pi4_rotations::run_substitute_pi4_rotations;
#[cfg(feature = "py")]
pub use substitute_pi4_rotations::substitute_pi4_rotations_mod;
#[cfg(feature = "py")]
pub use synthesize_rz_rotations::{py_run_synthesize_rz_rotations, synthesize_rz_rotations_mod};
pub use two_qubit_peephole::two_qubit_unitary_peephole_optimize;
#[cfg(feature = "py")]
pub use two_qubit_peephole::{py_two_qubit_unitary_peephole_optimize, two_qubit_peephole_mod};
#[cfg(feature = "py")]
pub use unitary_synthesis::unitary_synthesis_mod;
pub use unitary_synthesis::{UnitarySynthesisConfig, UnitarySynthesisState, run_unitary_synthesis};
pub use unroll_3q_or_more::run_unroll_3q_or_more;
#[cfg(feature = "py")]
pub use unroll_3q_or_more::unroll_3q_or_more_mod;
#[cfg(feature = "py")]
pub use vf2::{error_map_mod, vf2_layout_mod};
pub use vf2::{vf2_layout_pass_average, vf2_layout_pass_exact};
pub use wrap_angles::run_wrap_angles;
#[cfg(feature = "py")]
pub use wrap_angles::wrap_angles_mod;
