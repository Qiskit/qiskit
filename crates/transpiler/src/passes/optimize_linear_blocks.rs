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

use fixedbitset::FixedBitSet;
use hashbrown::HashMap;
use pyo3::prelude::*;
use rustworkx_core::petgraph::Direction;
use rustworkx_core::petgraph::stable_graph::NodeIndex;

use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, PyDAGCircuit, Wire};
use qiskit_circuit::operations::{Operation, OperationRef, StandardGate};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{BlocksMode, Qubit, VarsMode};

/// The maximum number of qubits of a block.
///
/// The time for the elimination is quadratic in this number even if the matrix is sparse.  With a
/// limit, the time for the pass is linear in the size of circuits with many qubits.
const MAX_BLOCK_QUBITS: usize = 256;

/// The control and target of a CX gate.
type Cx<Q> = [Q; 2];

/// The number of two-qubit (or larger) operations and of all operations on a path.
type PathLength = [usize; 2];

/// An element of the circuit in an order in which every block is contiguous.
enum Item {
    Operation(NodeIndex),
    Block(CxBlock),
}

/// A group of CX gates that can be executed back-to-back.
#[derive(Default)]
struct CxBlock {
    gates: Vec<Cx<Qubit>>,
    qubits: Vec<Qubit>,
    /// Whether an operation outside the block depends on it.
    has_successor: bool,
}

/// Collect all CX gates of `dag` greedily into blocks.
fn collect_blocks(dag: &DAGCircuit) -> Vec<Item> {
    enum Slot {
        Operation(NodeIndex),
        Block(usize),
    }
    let mut slots: Vec<Slot> = Vec::with_capacity(dag.num_ops());
    let mut blocks: Vec<CxBlock> = Vec::new();
    // The index of the last slot of each block.  Its other slots are outdated.
    let mut position: Vec<usize> = Vec::new();
    // The last block on each qubit, unless another operation follows it on this qubit.
    let mut open: Vec<Option<usize>> = vec![None; dag.num_qubits()];

    for node in dag.topological_op_nodes(false) {
        let inst = dag[node].unwrap_operation();
        let qargs = dag.get_qargs(inst.qubits);
        let is_cx = inst.label.is_none()
            && matches!(inst.op.view(), OperationRef::StandardGate(StandardGate::CX));
        if !is_cx {
            for qubit in qargs {
                if let Some(index) = open[qubit.index()].take() {
                    blocks[index].has_successor = true;
                }
            }
            slots.push(Slot::Operation(node));
            continue;
        }

        let gate = [qargs[0], qargs[1]];
        let previous = gate.map(|qubit| open[qubit.index()]);
        if let [Some(first), Some(second)] = previous
            && first == second
        {
            blocks[first].gates.push(gate);
            continue;
        }

        // Nothing depends on a block without successor, so it can be delayed until this gate and
        // absorb the other qubit or the block on it.  A block with a successor must stay where it
        // is.  If no block can be delayed, this gate starts a new one.
        let can_grow = |index: &usize| {
            !blocks[*index].has_successor && blocks[*index].qubits.len() < MAX_BLOCK_QUBITS
        };
        let index = match previous.map(|index| index.filter(can_grow)) {
            [None, None] => {
                blocks.push(CxBlock::default());
                position.push(0);
                blocks.len() - 1
            }
            [Some(index), None] | [None, Some(index)] => index,
            [Some(first), Some(second)] => {
                let (small, large) = if blocks[first].qubits.len() < blocks[second].qubits.len() {
                    (first, second)
                } else {
                    (second, first)
                };
                if blocks[small].qubits.len() + blocks[large].qubits.len() > MAX_BLOCK_QUBITS {
                    small
                } else {
                    let mut small = std::mem::take(&mut blocks[small]);
                    for qubit in &small.qubits {
                        open[qubit.index()] = Some(large);
                    }
                    blocks[large].gates.append(&mut small.gates);
                    blocks[large].qubits.append(&mut small.qubits);
                    large
                }
            }
        };
        for qubit in gate {
            let previous = open[qubit.index()].replace(index);
            if let Some(previous) = previous.filter(|previous| *previous != index) {
                blocks[previous].has_successor = true;
            }
            if previous != Some(index) {
                blocks[index].qubits.push(qubit);
            }
        }
        blocks[index].gates.push(gate);
        position[index] = slots.len();
        slots.push(Slot::Block(index));
    }

    let mut items = Vec::with_capacity(slots.len());
    for (slot_index, slot) in slots.into_iter().enumerate() {
        match slot {
            Slot::Operation(node) => items.push(Item::Operation(node)),
            Slot::Block(index) => {
                // A block that was merged into another one is empty.
                if position[index] == slot_index && !blocks[index].gates.is_empty() {
                    items.push(Item::Block(std::mem::take(&mut blocks[index])));
                }
            }
        }
    }
    items
}

/// Shorten runs of CX gates on the same two qubits, using only gates that are already there.
///
/// Two equal gates cancel, and ``cx(a, b) cx(b, a) cx(a, b) cx(b, a) = cx(b, a) cx(a, b)``.
fn reduce_two_qubit_runs(gates: &[Cx<usize>], num_qubits: usize) -> Vec<Cx<usize>> {
    let mut runs: Vec<Vec<Cx<usize>>> = Vec::new();
    let mut last_run: Vec<Option<usize>> = vec![None; num_qubits];
    // The two qubits of each run, and the last run on them before it.
    let mut previous: Vec<[(usize, Option<usize>); 2]> = Vec::new();
    for &gate in gates {
        let index = match gate.map(|qubit| last_run[qubit]) {
            [Some(first), Some(second)] if first == second => first,
            _ => {
                runs.push(Vec::new());
                previous.push(gate.map(|qubit| (qubit, last_run[qubit])));
                runs.len() - 1
            }
        };
        for qubit in gate {
            last_run[qubit] = Some(index);
        }
        let run = &mut runs[index];
        if run.last() == Some(&gate) {
            run.pop();
            if run.is_empty() {
                // The next gates can continue the runs before this one.
                for (qubit, run) in previous[index] {
                    last_run[qubit] = run;
                }
            }
        } else if run.len() == 3 {
            // The run alternates between the two directions.
            *run = vec![run[1], run[0]];
        } else {
            run.push(gate);
        }
    }
    runs.concat()
}

/// Synthesize the linear function of a CX circuit with Gaussian elimination.
///
/// Returns ``None`` if the result does not have fewer gates than the input.  This can be decided
/// early, so it is fast for blocks with few gates on many qubits, in contrast to `synth_pmh`.
fn synthesize(gates: &[Cx<usize>], num_qubits: usize) -> Option<Vec<Cx<usize>>> {
    fn add_row(rows: &mut [FixedBitSet], source: usize, target: usize) {
        let row = std::mem::take(&mut rows[source]);
        rows[target].symmetric_difference_with(&row);
        rows[source] = row;
    }
    let mut rows: Vec<FixedBitSet> = (0..num_qubits)
        .map(|qubit| {
            let mut row = FixedBitSet::with_capacity(num_qubits);
            row.insert(qubit);
            row
        })
        .collect();
    for &[control, target] in gates {
        add_row(&mut rows, control, target);
    }

    // The additions that reduce the matrix to the identity.  Each one is its own inverse, so in
    // reverse order they are a circuit for the matrix.
    let mut circuit: Vec<Cx<usize>> = Vec::with_capacity(gates.len());
    let mut eliminate = |source: usize, target: usize, rows: &mut [FixedBitSet]| {
        add_row(rows, source, target);
        circuit.push([source, target]);
        (circuit.len() < gates.len()).then_some(())
    };
    for column in 0..num_qubits {
        if !rows[column].contains(column) {
            let pivot = (column + 1..num_qubits).find(|row| rows[*row].contains(column));
            eliminate(
                pivot.expect("CX circuits are invertible"),
                column,
                &mut rows,
            )?;
        }
        for row in column + 1..num_qubits {
            if rows[row].contains(column) {
                eliminate(column, row, &mut rows)?;
            }
        }
    }
    for column in (0..num_qubits).rev() {
        for row in 0..column {
            if rows[row].contains(column) {
                eliminate(column, row, &mut rows)?;
            }
        }
    }
    circuit.reverse();
    Some(circuit)
}

/// Return equivalent circuits for a block with fewer CX gates, the best one first.
///
/// The circuits use every gate (including its direction) at most as often as the block does.
fn find_candidates(gates: &[Cx<usize>], num_qubits: usize) -> Vec<Vec<Cx<usize>>> {
    // The gates of a block connect all of its qubits.  If they form a tree, no gate is redundant.
    if gates.len() < num_qubits {
        return Vec::new();
    }
    let mut candidates = vec![reduce_two_qubit_runs(gates, num_qubits)];
    if num_qubits > 2 {
        // Reversing the circuit inverts its matrix.  Reversing it and exchanging the controls and
        // targets transposes the matrix.  The number of gates that are needed does not change, but
        // the elimination gives different results.  The same holds for the order of the qubits.
        for variant in 0..8 {
            let transform = |circuit: &[Cx<usize>]| -> Vec<Cx<usize>> {
                let map = |&[control, target]: &Cx<usize>| {
                    let gate = if variant & 1 == 0 {
                        [control, target]
                    } else {
                        [target, control]
                    };
                    if variant & 2 == 0 {
                        gate
                    } else {
                        gate.map(|qubit| num_qubits - 1 - qubit)
                    }
                };
                if variant & 4 == 0 {
                    circuit.iter().map(map).collect()
                } else {
                    circuit.iter().rev().map(map).collect()
                }
            };
            // Each transformation is its own inverse.
            candidates.extend(
                synthesize(&transform(gates), num_qubits).map(|circuit| transform(&circuit)),
            );
        }
    }

    let mut available: HashMap<Cx<usize>, usize> = HashMap::new();
    for gate in gates {
        *available.entry(*gate).or_default() += 1;
    }
    candidates.retain(|candidate| {
        if candidate.len() >= gates.len() {
            return false;
        }
        let mut available = available.clone();
        candidate.iter().all(|gate| match available.get_mut(gate) {
            Some(count) if *count > 0 => {
                *count -= 1;
                true
            }
            _ => false,
        })
    });
    candidates.sort_by_key(|candidate| candidate.len());
    candidates
}

/// Add an operation on `wires` to the longest paths that end on each wire.
fn extend_paths(
    paths: &mut [PathLength],
    wires: impl Iterator<Item = usize> + Clone,
    weight: PathLength,
) {
    let mut longest = [0, 0];
    for wire in wires.clone() {
        for (longest, path) in longest.iter_mut().zip(paths[wire]) {
            *longest = path.max(*longest);
        }
    }
    for wire in wires {
        paths[wire] = [longest[0] + weight[0], longest[1] + weight[1]];
    }
}

/// Resynthesize blocks of CX gates if this does not make the circuit deeper.
///
/// See the documentation of the Python class ``OptimizeLinearBlocks`` for the exact conditions.
///
/// Returns ``None`` if the circuit does not change.
pub fn run_optimize_linear_blocks(dag: &DAGCircuit) -> Result<Option<DAGCircuit>, DAGError> {
    if dag.get_op_counts().get("cx").is_none_or(|count| *count < 2) {
        return Ok(None);
    }

    let mut items = collect_blocks(dag);
    let mut local_index: Vec<usize> = vec![0; dag.num_qubits()];
    let mut candidates: Vec<(usize, Vec<Vec<Cx<usize>>>)> = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let Item::Block(block) = item else { continue };
        for (local, qubit) in block.qubits.iter().enumerate() {
            local_index[qubit.index()] = local;
        }
        let gates: Vec<Cx<usize>> = block
            .gates
            .iter()
            .map(|gate| gate.map(|qubit| local_index[qubit.index()]))
            .collect();
        let block_candidates = find_candidates(&gates, block.qubits.len());
        if !block_candidates.is_empty() {
            candidates.push((index, block_candidates));
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    // A replacement is accepted if no path through it is longer than the longest path of the
    // circuit.  For this we need the longest paths of the original circuit that start after each
    // block, and those of the new circuit that end before it.
    let (num_qubits, num_clbits) = (dag.num_qubits(), dag.num_clbits());
    let num_wires = num_qubits + num_clbits + dag.vars().len();
    let wires = |node: NodeIndex| {
        dag.dag()
            .edges_directed(node, Direction::Incoming)
            .map(move |edge| match edge.weight() {
                Wire::Qubit(qubit) => qubit.index(),
                Wire::Clbit(clbit) => num_qubits + clbit.index(),
                Wire::Var(var) => num_qubits + num_clbits + var.index(),
            })
    };
    let weight = |node: NodeIndex| -> PathLength {
        let op = &dag[node].unwrap_operation().op;
        if op.directive() {
            [0, 0]
        } else {
            [(op.num_qubits() > 1) as usize, 1]
        }
    };
    let cx_wires = |gate: &Cx<Qubit>| gate.map(|qubit| qubit.index()).into_iter();

    let mut paths: Vec<PathLength> = vec![[0, 0]; num_wires];
    let mut paths_after: Vec<Vec<PathLength>> = Vec::with_capacity(candidates.len());
    let mut remaining = candidates.iter().rev().peekable();
    for (index, item) in items.iter().enumerate().rev() {
        match item {
            Item::Operation(node) => extend_paths(&mut paths, wires(*node), weight(*node)),
            Item::Block(block) => {
                if remaining.next_if(|(other, _)| *other == index).is_some() {
                    paths_after.push(
                        block
                            .qubits
                            .iter()
                            .map(|qubit| paths[qubit.index()])
                            .collect(),
                    );
                }
                for gate in block.gates.iter().rev() {
                    extend_paths(&mut paths, cx_wires(gate), [1, 1]);
                }
            }
        }
    }
    let longest = paths.iter().fold([0, 0], |longest, path| {
        [path[0].max(longest[0]), path[1].max(longest[1])]
    });

    paths.fill([0, 0]);
    let mut changed = false;
    let mut remaining = candidates.into_iter().peekable();
    for (index, item) in items.iter_mut().enumerate() {
        match item {
            Item::Operation(node) => extend_paths(&mut paths, wires(*node), weight(*node)),
            Item::Block(block) => {
                if let Some((_, candidates)) = remaining.next_if(|(other, _)| *other == index) {
                    let qubits = &block.qubits;
                    let after = paths_after.pop().expect("there is one entry per block");
                    let before: Vec<PathLength> =
                        qubits.iter().map(|qubit| paths[qubit.index()]).collect();
                    let accepted = candidates.into_iter().find(|candidate| {
                        let mut through = before.clone();
                        for gate in candidate {
                            extend_paths(&mut through, gate.iter().copied(), [1, 1]);
                        }
                        through.iter().zip(&after).all(|(before, after)| {
                            before[0] + after[0] <= longest[0] && before[1] + after[1] <= longest[1]
                        })
                    });
                    if let Some(candidate) = accepted {
                        block.gates = candidate
                            .into_iter()
                            .map(|gate| gate.map(|qubit| qubits[qubit]))
                            .collect();
                        changed = true;
                    }
                }
                for gate in &block.gates {
                    extend_paths(&mut paths, cx_wires(gate), [1, 1]);
                }
            }
        }
    }
    if !changed {
        return Ok(None);
    }

    let mut out = dag
        .copy_empty_like_with_same_capacity(VarsMode::Alike, BlocksMode::Keep)
        .into_builder();
    for item in items {
        match item {
            Item::Operation(node) => {
                out.push_back(dag[node].unwrap_operation().clone())?;
            }
            Item::Block(block) => {
                for gate in block.gates {
                    let qubits = out.insert_qargs(&gate);
                    out.push_back(PackedInstruction::from_standard_gate(
                        StandardGate::CX,
                        None,
                        qubits,
                    ))?;
                }
            }
        }
    }
    Ok(Some(out.build()))
}

#[pyfunction]
#[pyo3(name = "optimize_linear_blocks")]
pub fn py_run_optimize_linear_blocks(dag: &PyDAGCircuit) -> PyResult<Option<PyDAGCircuit>> {
    Ok(run_optimize_linear_blocks(dag.try_read()?)?
        .map(|out_dag| PyDAGCircuit::from_dagcircuit_with_cloned_metadata(out_dag, dag)))
}

#[pymodule(
    submodule,
    module = "qiskit._accelerate",
    name = "optimize_linear_blocks"
)]
pub mod optimize_linear_blocks_mod {
    #[pymodule_export]
    use super::py_run_optimize_linear_blocks;
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use qiskit_circuit::circuit_data::CircuitData;
    use qiskit_circuit::operations::Param;
    use smallvec::smallvec;

    fn cx_circuit(num_qubits: u32, gates: &[[u32; 2]]) -> DAGCircuit {
        let gates = gates.iter().map(|gate| {
            (
                StandardGate::CX,
                smallvec![],
                smallvec![Qubit(gate[0]), Qubit(gate[1])],
            )
        });
        let circuit =
            CircuitData::from_standard_gates(num_qubits, gates, Param::Float(0.0)).unwrap();
        DAGCircuit::from_circuit_data(&circuit, false, None, None).unwrap()
    }

    #[test]
    fn test_full_entanglement_layer() {
        for num_qubits in [3, 5, 9, 80] {
            let gates: Vec<_> = (0..num_qubits)
                .flat_map(|i| (i + 1..num_qubits).map(move |j| [i, j]))
                .collect();
            let out = run_optimize_linear_blocks(&cx_circuit(num_qubits, &gates))
                .unwrap()
                .expect("the circuit can be reduced");
            assert_eq!(out.num_ops(), num_qubits as usize - 1);
        }
    }

    #[test]
    fn test_two_qubit_run() {
        let gates = [[0, 1], [1, 0], [0, 1], [1, 0]];
        let out = run_optimize_linear_blocks(&cx_circuit(2, &gates))
            .unwrap()
            .expect("the circuit can be reduced");
        let qargs: Vec<_> = out
            .topological_op_nodes(false)
            .map(|node| out.get_qargs(out[node].unwrap_operation().qubits).to_vec())
            .collect();
        assert_eq!(qargs, [[Qubit(1), Qubit(0)], [Qubit(0), Qubit(1)]]);
    }

    #[test]
    fn test_nested_two_qubit_runs() {
        let half = [[0, 1], [1, 2], [2, 1], [0, 2], [1, 0]];
        let mut gates = half.to_vec();
        gates.extend(half.iter().rev());
        assert!(reduce_two_qubit_runs(&gates, 3).is_empty());
        gates.push([2, 0]);
        assert_eq!(reduce_two_qubit_runs(&gates, 3), [[2, 0]]);
    }

    /// Return the matrix over GF(2) that a CX circuit implements.
    fn matrix(dag: &DAGCircuit) -> Vec<FixedBitSet> {
        let num_qubits = dag.num_qubits();
        let mut rows: Vec<FixedBitSet> = (0..num_qubits)
            .map(|qubit| {
                let mut row = FixedBitSet::with_capacity(num_qubits);
                row.insert(qubit);
                row
            })
            .collect();
        for node in dag.topological_op_nodes(false) {
            let qargs = dag.get_qargs(dag[node].unwrap_operation().qubits);
            let control = rows[qargs[0].index()].clone();
            rows[qargs[1].index()].symmetric_difference_with(&control);
        }
        rows
    }

    #[test]
    fn test_wide_circuits_are_split() {
        // Three chains with redundant gates.  The first two fit into one block each, but not into
        // the same block when they are connected.  The third one is too wide for one block.
        let num_qubits = 1000;
        let chain = |start: u32, end: u32| {
            (start..end - 1).flat_map(|i| [[i, i + 1], [i + 1, i], [i + 1, i]])
        };
        let gates: Vec<_> = chain(0, 200)
            .chain(chain(200, 400))
            .chain(chain(400, num_qubits))
            .chain([[0, 200], [400, 200]])
            .collect();
        let dag = cx_circuit(num_qubits, &gates);
        let widths: Vec<_> = collect_blocks(&dag)
            .iter()
            .filter_map(|item| match item {
                Item::Block(block) => Some(block.qubits.len()),
                Item::Operation(_) => None,
            })
            .collect();
        assert!(widths.len() > 3);
        assert!(widths.iter().all(|width| *width <= MAX_BLOCK_QUBITS));
        let out = run_optimize_linear_blocks(&dag)
            .unwrap()
            .expect("the circuit can be reduced");
        assert_eq!(out.num_ops(), num_qubits as usize - 1);
        assert_eq!(matrix(&out), matrix(&dag));
    }
}
