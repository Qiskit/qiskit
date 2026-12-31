// This code is part of Qiskit.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! Optimization of Toffoli pairs with the same controls and target.

use std::cmp::Reverse;
use std::collections::{BTreeSet, VecDeque};

use hashbrown::{HashMap, HashSet};
use pyo3::prelude::*;
use rustworkx_core::petgraph::Outgoing;
use rustworkx_core::petgraph::stable_graph::NodeIndex;
use rustworkx_core::petgraph::visit::{EdgeRef, NodeIndexable};
use smallvec::SmallVec;

use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, NodeType, PyDAGCircuit, Wire};
use qiskit_circuit::operations::StandardGate;
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{BlockMapper, BlocksMode, Qubit, VarsMode};
use qiskit_util::{IndexMap, IndexSet};

use super::common::DIAGONAL_GATES;

#[derive(Clone, Copy)]
enum Replacement {
    Remove,
    Cx([Qubit; 2]),
    Rccx([Qubit; 3]),
}

impl Replacement {
    fn gate(&self) -> Option<(StandardGate, &[Qubit])> {
        match self {
            Self::Remove => None,
            Self::Cx(qargs) => Some((StandardGate::CX, qargs)),
            Self::Rccx(qargs) => Some((StandardGate::RCCX, qargs)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    Permutation,
    RelativePhase,
}

struct Search<'a> {
    dag: &'a DAGCircuit,
    depth: Vec<usize>,
    // Later matches see earlier replacements while the DAG stays intact.
    replacements: IndexMap<NodeIndex, Replacement>,
    max_gap: usize,
    max_qubits: usize,
    max_candidates: usize,
}

/// Unmatched CCX gates keyed by their sorted controls and target.
type Candidates = HashMap<[Qubit; 3], VecDeque<NodeIndex>>;

/// Operations between two CCX gates that can affect the match.
struct Gap {
    pair_qubits: [Qubit; 3],
    rule: Rule,
    /// Indices 0 and 1 are the controls. Index 2 is the target.
    tracked: IndexSet<Qubit>,
    actions: Vec<Action>,
    /// Wires that depend on an operation postponed until after the pair.
    postponed: HashSet<Qubit>,
}

/// A truth table operation on indices into [`Gap::tracked`].
enum Action {
    /// An X on the last qubit, controlled on the others.
    Flip(SmallVec<[usize; 3]>),
    /// Check that a diagonal gate sees the same bit with and without the pair.
    CheckPhase(usize),
}

impl Action {
    fn commutes_with_ccx(&self) -> bool {
        // A flip must preserve both controls and never read the CCX target.
        match self {
            Self::CheckPhase(q) => *q != 2,
            Self::Flip(qubits) => {
                let (&target, controls) = qubits.split_last().expect("a flip has a target");
                target >= 2 && !controls.contains(&2)
            }
        }
    }
}

impl Search<'_> {
    fn run(mut self, use_rccx: bool) -> IndexMap<NodeIndex, Replacement> {
        let mut candidates = Candidates::new();
        let mut endpoints = Vec::new();
        let mut deferred = Vec::new();
        for (depth, layer) in self.dag.multigraph_layers().enumerate() {
            for node in layer {
                let NodeType::Operation(inst) = &self.dag[node] else {
                    continue;
                };
                self.depth[node.index()] = depth;
                if inst.op.try_standard_gate() != Some(StandardGate::CCX) {
                    continue;
                }
                let &[a, b, target] = self.dag.get_qargs(inst.qubits) else {
                    unreachable!("a CCX gate has three qubits")
                };
                endpoints.push(([a.min(b), a.max(b), target], node));
            }

            // Try shorter gaps first. An inner cancellation can expose an outer pair.
            endpoints.sort_unstable_by_key(|(key, _)| {
                let latest = candidates.get(key).and_then(VecDeque::back);
                (Reverse(latest.map(|n| self.depth[n.index()])), *key)
            });
            for (key, node) in endpoints.drain(..) {
                let matched = self.match_endpoint(&mut candidates, node, key, Rule::Permutation);
                if use_rccx && !matched {
                    deferred.push((key, node));
                }
            }
        }

        // A later cancellation can invalidate an overlapping RCCX match.
        candidates.clear();
        for (key, node) in deferred {
            if !self.replacements.contains_key(&node) {
                self.match_endpoint(&mut candidates, node, key, Rule::RelativePhase);
            }
        }
        self.replacements
    }

    fn match_endpoint(
        &mut self,
        candidates: &mut Candidates,
        second: NodeIndex,
        qubits: [Qubit; 3],
        rule: Rule,
    ) -> bool {
        let end = self.depth[second.index()];
        let queue = candidates.entry(qubits).or_default();
        for (index, &first) in queue.iter().enumerate().rev() {
            let Some(replacement) = self.match_pair(first, end, qubits, rule) else {
                continue;
            };
            let first_replacement = match rule {
                Rule::Permutation => Replacement::Remove,
                Rule::RelativePhase => replacement,
            };
            self.replacements.insert(first, first_replacement);
            self.replacements.insert(second, replacement);
            queue.remove(index);
            return true;
        }
        if queue.len() == self.max_candidates {
            queue.pop_front();
        }
        queue.push_back(second);
        false
    }

    /// Follow dependencies from the first CCX up to the layer of the second.
    fn match_pair(
        &self,
        first: NodeIndex,
        end: usize,
        qubits: [Qubit; 3],
        rule: Rule,
    ) -> Option<Replacement> {
        let mut gap = Gap {
            pair_qubits: qubits,
            rule,
            tracked: IndexSet::from_iter(qubits),
            actions: Vec::new(),
            postponed: HashSet::new(),
        };
        let mut remaining = self.max_gap;
        let mut pending = BTreeSet::new();
        let mut node = first;
        loop {
            for edge in self.dag.dag().edges_directed(node, Outgoing) {
                let next = edge.target();
                let depth = self.depth[next.index()];
                if depth >= end {
                    continue;
                }
                // A postponed measurement can feed back through a clbit or variable.
                if let Wire::Qubit(q) = edge.weight()
                    && !gap.follows(q)
                {
                    continue;
                }
                // Paths can merge. Count each operation only once.
                if pending.insert((depth, next)) {
                    remaining = remaining.checked_sub(1)?;
                }
            }
            let Some((_, next)) = pending.pop_first() else {
                break;
            };
            node = next;
            gap.visit(self.dag, node, self.replacements.get(&node))?;
            if gap.tracked.len() > self.max_qubits {
                return None;
            }
        }
        compare(&gap.actions, gap.tracked.len(), qubits, rule)
    }
}

impl Gap {
    fn follows(&self, q: &Qubit) -> bool {
        self.tracked.contains(q) || self.postponed.contains(q)
    }

    fn visit(
        &mut self,
        dag: &DAGCircuit,
        node: NodeIndex,
        replacement: Option<&Replacement>,
    ) -> Option<()> {
        let (gate, qubits) = if let Some(replacement) = replacement {
            let Some((gate, qubits)) = replacement.gate() else {
                return Some(());
            };
            // A CX replacement can drop the only control shared with this gap.
            if !qubits.iter().any(|q| self.follows(q)) {
                return Some(());
            }
            (Some(gate), qubits)
        } else {
            let inst = dag[node].unwrap_operation();
            (inst.op.try_standard_gate(), dag.get_qargs(inst.qubits))
        };

        if qubits.iter().any(|q| self.postponed.contains(q)) {
            return self.postpone(qubits);
        }
        match gate {
            Some(StandardGate::I) => (),
            Some(StandardGate::X | StandardGate::CX | StandardGate::CCX) => {
                self.record_flip(qubits)
            }
            Some(StandardGate::RCCX) if self.rule == Rule::RelativePhase => {
                self.record_flip(qubits)
            }
            Some(gate) if DIAGONAL_GATES.contains(&gate) => {
                if self.rule == Rule::Permutation {
                    let indices = qubits.iter().filter_map(|q| self.tracked.get_index_of(q));
                    self.actions.extend(indices.map(Action::CheckPhase));
                }
            }
            _ => return self.postpone(qubits),
        }
        Some(())
    }

    // An unsupported operation can move past the second CCX only if its dependents can too.
    fn postpone(&mut self, qubits: &[Qubit]) -> Option<()> {
        if qubits.iter().any(|q| self.pair_qubits.contains(q)) {
            return None;
        }
        self.postponed.extend(qubits);
        Some(())
    }

    fn record_flip(&mut self, qargs: &[Qubit]) {
        // A flip on an untracked target cannot change the RCCX phase.
        let target = qargs.last().expect("a flip has a target");
        if self.rule == Rule::RelativePhase && !self.tracked.contains(target) {
            return;
        }
        let indices = qargs
            .iter()
            .map(|&q| self.tracked.insert_full(q).0)
            .collect();
        self.actions.push(Action::Flip(indices));
    }
}

fn apply_flip(state: &mut [u64], qubits: &[usize]) {
    let (&target, controls) = qubits.split_last().expect("a flip has a target");
    state[target] ^= controls.iter().fold(u64::MAX, |flip, &q| flip & state[q]);
}

/// Return the target difference if all other bits and phases agree.
fn permutation_difference(
    actions: &[Action],
    without_pair: &mut [u64],
    with_pair: &mut [u64],
) -> Option<u64> {
    with_pair.copy_from_slice(without_pair);
    with_pair[2] ^= with_pair[0] & with_pair[1];
    for action in actions {
        match action {
            Action::Flip(qubits) => {
                apply_flip(without_pair, qubits);
                apply_flip(with_pair, qubits);
            }
            // Equal inputs give equal phases, even for symbolic angles.
            Action::CheckPhase(q) if without_pair[*q] != with_pair[*q] => return None,
            Action::CheckPhase(_) => (),
        }
    }
    with_pair[2] ^= with_pair[0] & with_pair[1];

    if without_pair[..2] != with_pair[..2] || without_pair[3..] != with_pair[3..] {
        return None;
    }
    Some(without_pair[2] ^ with_pair[2])
}

// Bit j of INPUTS[i] is the value of qubit i for input j.
const INPUTS: [u64; 6] = [
    0xaaaa_aaaa_aaaa_aaaa,
    0xcccc_cccc_cccc_cccc,
    0xf0f0_f0f0_f0f0_f0f0,
    0xff00_ff00_ff00_ff00,
    0xffff_0000_ffff_0000,
    0xffff_ffff_0000_0000,
];

/// Find a replacement for the second CCX that works for every basis state.
fn compare(
    actions: &[Action],
    width: usize,
    [a, b, target]: [Qubit; 3],
    rule: Rule,
) -> Option<Replacement> {
    if rule == Rule::Permutation && actions.iter().all(Action::commutes_with_ccx) {
        return Some(Replacement::Remove);
    }

    let num_states = 1usize.checked_shl(width as u32)?;
    let mut state = SmallVec::<[u64; 16]>::from_elem(0, width);
    let mut with_pair = SmallVec::<[u64; 16]>::from_elem(0, width);
    let mut can_remove = rule == Rule::Permutation;
    let mut valid_controls = [true, true];

    for start in (0..num_states).step_by(u64::BITS as usize) {
        // Qubits above the first six have a constant value within a batch.
        for (i, word) in state.iter_mut().enumerate() {
            *word = match INPUTS.get(i) {
                Some(&input) => input,
                None if start & (1 << i) != 0 => u64::MAX,
                None => 0,
            };
        }

        match rule {
            Rule::Permutation => {
                let difference = permutation_difference(actions, &mut state, &mut with_pair)?;
                // A CX after the gap flips the target exactly when its control is set.
                can_remove &= difference == 0;
                for i in 0..2 {
                    valid_controls[i] &= difference == state[i];
                }
            }
            Rule::RelativePhase => {
                for action in actions {
                    if let Action::Flip(qubits) = action {
                        apply_flip(&mut state, qubits);
                    }
                }
                // RCCX adds i^(a & b) * (-1)^(a & target) before the flip.
                // The gap must preserve both factors for one order of the controls.
                if state[0] & state[1] != INPUTS[0] & INPUTS[1] {
                    return None;
                }
                for i in 0..2 {
                    valid_controls[i] &= state[i] & state[2] == INPUTS[i] & INPUTS[2];
                }
            }
        }
        if !can_remove && valid_controls == [false, false] {
            return None;
        }
    }

    if can_remove {
        return Some(Replacement::Remove);
    }
    let [control, other] = if valid_controls[0] { [a, b] } else { [b, a] };
    Some(match rule {
        Rule::Permutation => Replacement::Cx([control, target]),
        Rule::RelativePhase => Replacement::Rccx([control, other, target]),
    })
}

/// Optimize pairs of Toffoli gates on the same controls and target.
pub fn run_optimize_toffoli_pairs(
    dag: &mut DAGCircuit,
    use_rccx: bool,
    max_gap: usize,
    max_candidates: usize,
    max_qubits: usize,
) -> Result<(), DAGError> {
    if dag.get_op_counts().get("ccx").copied().unwrap_or_default() < 2
        || max_candidates == 0
        || max_qubits < 3
    {
        return Ok(());
    }
    let search = Search {
        dag,
        // Unvisited nodes and wire outputs lie beyond the current gap.
        depth: vec![usize::MAX; dag.dag().node_bound()],
        replacements: IndexMap::default(),
        max_gap,
        max_qubits,
        max_candidates,
    };
    let replacements = search.run(use_rccx);
    if replacements
        .values()
        .all(|r| matches!(r, Replacement::Remove))
    {
        for node in replacements.into_keys() {
            dag.remove_op_node(node);
        }
        return Ok(());
    }

    // CX can drop a control and RCCX can swap the controls.
    let mut blocks = BlockMapper::new();
    *dag = dag.rebuild_dag_with(
        |out, inst, node| -> Result<(), DAGError> {
            let Some(replacement) = replacements.get(&node) else {
                let inst =
                    blocks.map_instruction(inst, |id| out.add_block(dag.blocks()[id].clone()));
                out.push_back(inst)?;
                return Ok(());
            };
            if let Some((gate, qargs)) = replacement.gate() {
                let qubits = out.insert_qargs(qargs);
                let mut new_inst = PackedInstruction::from_standard_gate(gate, None, qubits);
                new_inst.label = inst.label.clone();
                out.push_back(new_inst)?;
            }
            Ok(())
        },
        VarsMode::Alike,
        BlocksMode::Drop,
    )?;
    Ok(())
}

#[pyfunction(name = "optimize_toffoli_pairs")]
pub fn py_run_optimize_toffoli_pairs(
    dag: &mut PyDAGCircuit,
    use_rccx: bool,
    max_gap: usize,
    max_candidates: usize,
    max_qubits: usize,
) -> PyResult<()> {
    Ok(run_optimize_toffoli_pairs(
        dag.try_write()?,
        use_rccx,
        max_gap,
        max_candidates,
        max_qubits,
    )?)
}

#[pymodule(
    submodule,
    module = "qiskit._accelerate",
    name = "optimize_toffoli_pairs"
)]
pub mod optimize_toffoli_pairs_mod {
    #[pymodule_export]
    use super::py_run_optimize_toffoli_pairs;
}

#[cfg(test)]
mod tests {
    use super::{Action, Replacement, Rule, compare};
    use qiskit_circuit::Qubit;
    use smallvec::smallvec;

    const PAIR: [Qubit; 3] = [Qubit(0), Qubit(1), Qubit(2)];

    #[test]
    fn test_permutation_must_match_across_batches() {
        // The first 64 inputs permit removal. The next 64 require a CX from qubit 1.
        let actions = [Action::Flip(smallvec![6, 0])];
        assert!(compare(&actions, 7, PAIR, Rule::Permutation).is_none());
    }

    #[test]
    fn test_skip_unrepresentable_table() {
        // Flipping a control would normally reduce the pair to a CX.
        let actions = [Action::Flip(smallvec![0])];
        assert!(compare(&actions, usize::BITS as usize, PAIR, Rule::Permutation).is_none());
    }

    #[test]
    fn test_second_batch_restricts_rccx_control_order() {
        // The target flips only when qubit 6 is one and qubit 1 is zero.
        // Only qubit 1 can be the first RCCX control in both batches.
        let actions = [
            Action::Flip(smallvec![1]),
            Action::Flip(smallvec![6, 1, 2]),
            Action::Flip(smallvec![1]),
        ];
        assert!(matches!(
            compare(&actions, 7, PAIR, Rule::RelativePhase),
            Some(Replacement::Rccx([Qubit(1), Qubit(0), Qubit(2)]))
        ));
    }
}
