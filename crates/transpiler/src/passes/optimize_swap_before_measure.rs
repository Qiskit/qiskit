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

use pyo3::prelude::*;

use hashbrown::HashSet;
use qiskit_circuit::packed_instruction::PackedInstruction;
use thiserror::Error;

use qiskit_circuit::Qubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, NodeIndex, NodeType, PyDAGCircuit};
use qiskit_circuit::operations::{OperationRef, StandardGate, StandardInstruction};

/// Errors that can be produced by [`run_optimize_swap_before_measure`].
#[derive(Debug, Error)]
pub enum OptimizeSwapBeforeMeasureError {
    #[error(transparent)]
    Dag(#[from] DAGError),
}

impl From<OptimizeSwapBeforeMeasureError> for PyErr {
    fn from(value: OptimizeSwapBeforeMeasureError) -> Self {
        match value {
            OptimizeSwapBeforeMeasureError::Dag(err) => err.into(),
        }
    }
}

/// Collect the tail of swaps and measurements at the end of `dag`.
///
/// The tail is the largest set of [`StandardGate::Swap`] and [`StandardInstruction::Measure`] nodes
/// whose successors are also in the tail.
///
/// Return a tuple indicating whether the tail contains a swap, and the nodes in reverse topological order.
fn collect_tail_of_swaps_and_measures(dag: &DAGCircuit) -> (bool, Vec<NodeIndex>) {
    let mut tail: HashSet<NodeIndex> = HashSet::new();
    let mut reverse_order: Vec<NodeIndex> = Vec::new();
    let mut contains_swap: bool = false;
    let mut worklist: Vec<NodeIndex> = dag.qubit_io_map().iter().map(|[_, out]| *out).collect();
    while let Some(cur) = worklist.pop() {
        if matches!(dag[cur], NodeType::QubitOut(_)) {
            worklist.extend(dag.predecessors(cur));
            continue;
        }
        if tail.contains(&cur) {
            continue;
        }
        let NodeType::Operation(inst) = &dag[cur] else {
            continue;
        };
        let is_swap = matches!(
            inst.op.view(),
            OperationRef::StandardGate(StandardGate::Swap)
        );
        let is_measure = matches!(
            inst.op.view(),
            OperationRef::StandardInstruction(StandardInstruction::Measure)
        );
        if !is_swap && !is_measure {
            continue;
        }
        if dag.successors(cur).all(|s| {
            matches!(dag[s], NodeType::QubitOut(_) | NodeType::ClbitOut(_)) || tail.contains(&s)
        }) {
            tail.insert(cur);
            reverse_order.push(cur);
            worklist.extend(dag.predecessors(cur));
            contains_swap |= is_swap;
        }
    }
    (contains_swap, reverse_order)
}

/// Run the OptimizeSwapBeforeMeasure pass on `dag`.
///
/// The pass removes all swaps at the end of `dag` and remaps the measurements
/// to the corresponding qubits.
///
/// Return `None` if no optimization was performed. Otherwise, `dag` is modified in-place
/// and the resulting qubit permutation is returned.
pub fn run_optimize_swap_before_measure(
    dag: &mut DAGCircuit,
) -> Result<Option<Vec<usize>>, OptimizeSwapBeforeMeasureError> {
    // Fast check: if there are no swap gates in the DAG, there is nothing to do.
    if dag.get_op_counts().keys().all(|k| k != "swap") {
        return Ok(None);
    }

    let (contains_swap, reversed_tail) = collect_tail_of_swaps_and_measures(dag);

    // Another fast check: if there are no swap gates in the collected tail, there is nothing to do.
    if !contains_swap {
        return Ok(None);
    }

    let removed_insts: Vec<PackedInstruction> = reversed_tail
        .iter()
        .rev()
        .map(|node| dag.remove_op_node(*node))
        .collect();

    let mut mapping: Vec<usize> = (0..dag.num_qubits()).collect();

    for mut inst in removed_insts {
        match inst.op.view() {
            OperationRef::StandardGate(StandardGate::Swap) => {
                let qargs = dag.get_qargs(inst.qubits);
                let index0 = qargs[0].index();
                let index1 = qargs[1].index();
                mapping.swap(index0, index1);
            }
            OperationRef::StandardInstruction(StandardInstruction::Measure) => {
                let qargs = dag.get_qargs(inst.qubits);
                let mapped_qargs: Vec<Qubit> = qargs
                    .iter()
                    .map(|q| Qubit::new(mapping[q.index()]))
                    .collect();
                inst.qubits = dag.add_qargs(&mapped_qargs);
                dag.push_back(inst)?;
            }
            _ => {
                unreachable!("only swaps and measures should be collected");
            }
        }
    }

    Ok(Some(mapping))
}

/// Run the OptimizeSwapBeforeMeasure pass on `dag`.
///
/// Return `None` if no optimization was performed. Otherwise, `dag` is modified in-place
/// and the resulting qubit permutation is returned.
#[pyfunction]
#[pyo3(name = "run")]
pub fn py_run_optimize_swap_before_measure(dag: &mut PyDAGCircuit) -> PyResult<Option<Vec<usize>>> {
    let dag = dag.try_write()?;
    Ok(run_optimize_swap_before_measure(dag)?)
}

#[pymodule(
    submodule,
    module = "qiskit._accelerate",
    name = "optimize_swap_before_measure"
)]
pub mod optimize_swap_before_measure_mod {
    #[pymodule_export]
    use super::py_run_optimize_swap_before_measure;
}
