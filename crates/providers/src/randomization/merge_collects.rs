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

//! Merging each run of collect operations into one synthesis layer.

use hashbrown::{HashMap, HashSet};

use thiserror::Error;

use rustworkx_core::petgraph::Direction as PetDirection;
use rustworkx_core::petgraph::algo::has_path_connecting;
use rustworkx_core::petgraph::stable_graph::NodeIndex;

use std::sync::Arc;

use qiskit_circuit::Qubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError};
use qiskit_circuit::packed_instruction::PackedOperation;

use super::Direction;
use super::emissions::{Collect, CollectError};
use super::navigation::{collect_at, collectors, next_on_wire, on_every_box, wires_of};
use super::partition::Partition;
use super::synths::{Synth, SynthName};

/// An error from merging collects.
#[derive(Debug, Error)]
pub enum MergeCollectsError {
    #[error(transparent)]
    Collect(#[from] CollectError),
    #[error(transparent)]
    Dag(#[from] DAGError),
}

pub type Result<T> = std::result::Result<T, MergeCollectsError>;

/// Merge the runs of collects in this circuit and in every box body nested in it.
pub fn merge_collects(dag: &mut DAGCircuit) -> Result<()> {
    on_every_box(dag, &mut merge_components)
}

/// Merge each run of collects that composes into one layer, with one replacement per run.
fn merge_components(dag: &mut DAGCircuit) -> Result<()> {
    let order: Vec<NodeIndex> = collectors(dag).collect();
    if order.len() < 2 {
        return Ok(());
    }
    let rank: HashMap<NodeIndex, usize> = order
        .iter()
        .enumerate()
        .map(|(at, node)| (*node, at))
        .collect();
    let at_of: HashMap<NodeIndex, usize> = dag
        .topological_op_nodes(false)
        .enumerate()
        .map(|(at, node)| (node, at))
        .collect();

    let mut runs = Runs::new(order.len());
    for (at, node) in order.iter().enumerate() {
        for next in ahead_of(dag, *node) {
            let Some(theirs) = rank.get(&next) else {
                continue;
            };
            if are_adjacent(dag, *node, next) && composes(dag, &[*node, next]) {
                runs.join(at, *theirs);
            }
        }
    }

    // The collectors come in topological order, so each run lists its members in circuit order.
    let mut grouped: Vec<Vec<NodeIndex>> = vec![Vec::new(); order.len()];
    for (at, node) in order.iter().enumerate() {
        grouped[runs.root(at)].push(*node);
    }

    let positions: HashMap<Qubit, usize> = (0..dag.num_qubits())
        .map(|wire| (Qubit(wire as u32), wire))
        .collect();
    for members in grouped {
        if members.len() < 2 {
            continue;
        }
        if has_operations_within(dag, &members, &at_of) {
            continue;
        }
        let Some(RunPlan {
            frame,
            synth,
            factorization,
        }) = run_plan(dag, &members)
        else {
            continue;
        };
        let op = PackedOperation::from_custom_operation(Box::new(survivor_collect(
            dag,
            &members,
            &frame,
            synth,
            factorization,
        )?));
        dag.replace_block(&members, op, None, None, false, &positions, &HashMap::new())?;
    }
    Ok(())
}

/// The parts of the survivor that replaces a whole run.
struct RunPlan {
    /// The wires of every member, in circuit order.
    frame: Vec<Qubit>,
    /// The synth the survivor uses.
    synth: Arc<dyn Synth>,
    /// The factors of the survivor's span.
    factorization: Partition<u32>,
}

/// A run's wires, synth and factors over those wires.
struct RunSpan {
    /// The wires of every member, in circuit order.
    frame: Vec<Qubit>,
    /// The synth every member names.
    synth: Arc<dyn Synth>,
    /// The factors of the run, over wires rather than positions in the frame.
    factorization: Partition<Qubit>,
}

/// Determine a run's span, or `None` if the run does not compose.
fn run_span(dag: &DAGCircuit, members: &[NodeIndex]) -> Option<RunSpan> {
    let synth = Arc::clone(&collect_at(dag, members[0]).synth);
    let name = SynthName::of(synth.as_ref());
    let mut frame: Vec<Qubit> = Vec::new();
    let mut parts: Vec<Vec<Qubit>> = Vec::new();
    let mut seen_wires: HashSet<Qubit> = HashSet::new();
    let mut seen_parts: HashSet<Vec<Qubit>> = HashSet::new();
    for member in members.iter().copied() {
        if SynthName::of(collect_at(dag, member).synth.as_ref()) != name {
            return None;
        }
        for wire in wires_of(dag, member) {
            if seen_wires.insert(*wire) {
                frame.push(*wire);
            }
        }
        for part in factors_on_wires(dag, member)? {
            if seen_parts.insert(part.clone()) {
                parts.push(part);
            }
        }
    }
    frame.sort_unstable_by_key(|wire| wire.0);
    parts.sort_by_key(|part| part.iter().copied().min());
    let factorization: Partition<Qubit> = Partition::new(parts).ok()?;
    if factorization.num_elements() != frame.len() {
        return None;
    }
    synth.num_params(factorization.uniform_size()?)?;
    Some(RunSpan {
        frame,
        synth,
        factorization,
    })
}

/// Return whether a run of collects composes into one layer.
fn composes(dag: &DAGCircuit, members: &[NodeIndex]) -> bool {
    run_span(dag, members).is_some()
}

/// Build the parts of the survivor for a whole run of collects.
fn run_plan(dag: &DAGCircuit, members: &[NodeIndex]) -> Option<RunPlan> {
    let RunSpan {
        frame,
        synth,
        factorization: on_wires,
    } = run_span(dag, members)?;
    let at = positions_in(&frame);
    let local: Option<Vec<Vec<u32>>> = on_wires
        .iter()
        .map(|part| part.iter().map(|wire| at.get(wire).copied()).collect())
        .collect();
    let factorization = Partition::new(local?).ok()?;
    Some(RunPlan {
        frame,
        synth,
        factorization,
    })
}

/// A grouping of collects into runs.
struct Runs {
    /// The parent of each collect, where a root is its own parent.
    parent_indices: Vec<usize>,
}

impl Runs {
    fn new(len: usize) -> Self {
        Runs {
            parent_indices: (0..len).collect(),
        }
    }

    fn root(&mut self, mut at: usize) -> usize {
        while self.parent_indices[at] != at {
            let up = self.parent_indices[at];
            self.parent_indices[at] = self.parent_indices[up];
            at = self.parent_indices[at];
        }
        at
    }

    fn join(&mut self, one: usize, other: usize) {
        let (one, other) = (self.root(one), self.root(other));
        if one != other {
            self.parent_indices[other.max(one)] = other.min(one);
        }
    }
}

/// Build the survivor that holds every member's gathered gates, in circuit order.
fn survivor_collect(
    dag: &DAGCircuit,
    members: &[NodeIndex],
    frame: &[Qubit],
    synth: Arc<dyn Synth>,
    factorization: Partition<u32>,
) -> Result<Collect> {
    let mut survivor = Collect::new(synth, factorization)?;
    let at = positions_in(frame);
    for from in members.iter().copied() {
        let theirs = wires_of(dag, from);
        for (qubits, instruction) in collect_at(dag, from).iter() {
            let on: Vec<u32> = qubits
                .iter()
                .map(|own| {
                    *at.get(&theirs[*own as usize])
                        .expect("the survivor's frame holds every wire of every member")
                })
                .collect();
            survivor.push(on, instruction.clone())?;
        }
    }
    Ok(survivor)
}

/// Map each wire of a frame to its position in that frame.
fn positions_in(frame: &[Qubit]) -> HashMap<Qubit, u32> {
    frame
        .iter()
        .enumerate()
        .map(|(at, wire)| (*wire, at as u32))
        .collect()
}

/// The distinct operations that follow a collect along its wires.
///
/// Each neighbour appears once, however many wires lead to it.
fn ahead_of(dag: &DAGCircuit, node: NodeIndex) -> Vec<NodeIndex> {
    let mut ahead: Vec<NodeIndex> = Vec::new();
    for wire in wires_of(dag, node) {
        let Some(next) = next_on_wire(dag, node, *wire, Direction::Forward) else {
            continue;
        };
        if !ahead.contains(&next) {
            ahead.push(next);
        }
    }
    ahead
}

/// Return whether two collects are adjacent.
///
/// Two collects are adjacent when every wire they share connects them directly, and when no path
/// runs from one to the other around the wires they do not share.
fn are_adjacent(dag: &DAGCircuit, node: NodeIndex, next: NodeIndex) -> bool {
    connected_on_shared_wires(dag, node, next) && !has_operations_between(dag, node, next)
}

/// Return whether the next operation along every shared wire is the other collect.
fn connected_on_shared_wires(dag: &DAGCircuit, node: NodeIndex, next: NodeIndex) -> bool {
    let theirs: HashSet<Qubit> = wires_of(dag, next).iter().copied().collect();
    wires_of(dag, node)
        .iter()
        .filter(|wire| theirs.contains(*wire))
        .all(|wire| next_on_wire(dag, node, *wire, Direction::Forward) == Some(next))
}

/// Return whether a path leads from one collect to the other by way of another operation.
fn has_operations_between(dag: &DAGCircuit, node: NodeIndex, next: NodeIndex) -> bool {
    let ours: HashSet<Qubit> = wires_of(dag, node).iter().copied().collect();
    let theirs: HashSet<Qubit> = wires_of(dag, next).iter().copied().collect();
    let private = |wires: &HashSet<Qubit>, others: &HashSet<Qubit>| {
        wires.iter().any(|wire| !others.contains(wire))
    };
    if !private(&ours, &theirs) || !private(&theirs, &ours) {
        return false;
    }
    dag.dag()
        .neighbors_directed(node, PetDirection::Outgoing)
        .filter(|successor| *successor != next)
        .any(|successor| has_path_connecting(dag.dag(), successor, next, None))
}

/// Return whether an operation outside a run sits between two of its members.
///
/// This is the whole-run form of [`has_operations_between`]. A run can be replaced by a single
/// operation exactly when no path leaves the run and returns to it, so one walk forward from the
/// operations just after the run answers the question for every member.
fn has_operations_within(
    dag: &DAGCircuit,
    members: &[NodeIndex],
    at_of: &HashMap<NodeIndex, usize>,
) -> bool {
    let inside: HashSet<NodeIndex> = members.iter().copied().collect();
    // Edges run forward, so nothing past the last member can lead back into the run.
    let last = members
        .iter()
        .filter_map(|member| at_of.get(member))
        .copied()
        .max()
        .unwrap_or(0);
    let mut ahead: Vec<NodeIndex> = members
        .iter()
        .flat_map(|at| dag.dag().neighbors_directed(*at, PetDirection::Outgoing))
        .filter(|node| !inside.contains(node))
        .collect();
    let mut seen: HashSet<NodeIndex> = ahead.iter().copied().collect();
    while let Some(node) = ahead.pop() {
        if inside.contains(&node) {
            return true;
        }
        if at_of.get(&node).is_none_or(|at| *at > last) {
            continue;
        }
        for next in dag.dag().neighbors_directed(node, PetDirection::Outgoing) {
            if seen.insert(next) {
                ahead.push(next);
            }
        }
    }
    false
}

/// Return a collect's factors as wires.
fn factors_on_wires(dag: &DAGCircuit, node: NodeIndex) -> Option<Vec<Vec<Qubit>>> {
    let wires = wires_of(dag, node);
    collect_at(dag, node)
        .factorization()
        .iter()
        .map(|part| {
            part.iter()
                .map(|local| wires.get(*local as usize).copied())
                .collect()
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use qiskit_circuit::annotation::Annotation;
    use qiskit_circuit::dag_circuit::DAGCircuitBuilder;
    use qiskit_circuit::operations::{Operation, StandardGate};

    use crate::randomization::DistributionKind;
    use crate::randomization::absorb_dressings::absorb_dressings;
    use crate::randomization::annotations::{Dressing, Twirl};
    use crate::randomization::lower_annotations::lower_annotations;
    use crate::randomization::lower_annotations::tests::{annotated_box, circuit, entangler, gate};
    use crate::randomization::partition::Partition;
    use crate::randomization::synths::RzRx;
    use crate::randomization::virtual_type::VirtualType;
    use crate::tensor::Dim;
    use crate::{FunctionError, ProgramFunction};
    use enumflags2::BitFlags;
    use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
    use qiskit_circuit::operations::Param;
    use qiskit_circuit::packed_instruction::PackedInstruction;

    #[derive(Debug, Clone, Copy)]
    pub(crate) struct TestSynth {
        name: &'static str,
        width: usize,
    }

    impl TestSynth {
        pub(crate) const fn new(name: &'static str, width: usize) -> Self {
            TestSynth { name, width }
        }
    }

    impl Synth for TestSynth {
        fn name(&self) -> &str {
            self.name
        }

        fn virtual_types(&self) -> BitFlags<VirtualType> {
            BitFlags::all()
        }

        fn num_params(&self, num_qubits: usize) -> Option<usize> {
            (num_qubits == self.width).then_some(1)
        }

        fn make_template(
            &self,
            _circuit: &mut CircuitData,
            _qubits: &[Qubit],
            _params: &[Param],
        ) -> std::result::Result<(), CircuitDataError> {
            unimplemented!("a test synth is for reading rather than synthesizing")
        }

        fn program_function(
            &self,
            _ty: VirtualType,
            _num_qubits: usize,
            _leading: &[Dim],
        ) -> std::result::Result<ProgramFunction, FunctionError> {
            unimplemented!("a test synth is for reading rather than synthesizing")
        }
    }

    /// A synth whose template is on two qubits.
    pub(crate) fn paired() -> Arc<dyn Synth> {
        Arc::new(TestSynth::new("paired", 2))
    }

    fn singletons(num_qubits: u32) -> Partition<u32> {
        Partition::singletons(0..num_qubits).expect("a range of qubits has no repeats")
    }

    /// The name of each gate that every collect folds in, after absorption.
    fn steps(dag: &DAGCircuit) -> Vec<Vec<String>> {
        let mut dag = dag.clone();
        absorb_dressings(&mut dag).expect("the dressings absorb");
        collectors(&dag)
            .map(|collect| {
                collect_at(&dag, collect)
                    .iter()
                    .map(|(_, inst)| inst.op.view().name().to_string())
                    .collect()
            })
            .collect()
    }

    fn collect_spans(dag: &DAGCircuit) -> Vec<Vec<u32>> {
        let mut spans: Vec<Vec<u32>> = collectors(dag)
            .map(|node| wires_of(dag, node).iter().map(|wire| wire.0).collect())
            .collect();
        spans.sort();
        spans
    }

    fn twirled_box(
        b: &mut DAGCircuitBuilder,
        wires: &[u32],
        decomposition: SynthName,
        body: DAGCircuit,
    ) {
        let twirl: Arc<dyn Annotation> = Arc::new(Twirl {
            distribution: DistributionKind::UniformPauli,
            dressing: Dressing::Left,
            decomposition,
        });
        annotated_box(b, wires, vec![twirl], body);
    }

    fn rzrx_box(b: &mut DAGCircuitBuilder, wires: &[u32], body: DAGCircuit) {
        twirled_box(b, wires, SynthName::new("rzrx"), body)
    }

    fn plain_box(b: &mut DAGCircuitBuilder, wires: &[u32]) {
        let width = wires.len() as u32;
        rzrx_box(b, wires, circuit(width, |b| gate(b, StandardGate::H, 0)));
    }

    fn pairs(parts: impl IntoIterator<Item = Vec<u32>>) -> Partition<u32> {
        Partition::new(parts).expect("a partition the test means")
    }

    fn put_collect(
        b: &mut DAGCircuitBuilder,
        synth: Arc<dyn Synth>,
        factorization: Partition<u32>,
        wires: &[u32],
    ) {
        let collect = Collect::new(synth, factorization).expect("a collect the test means");
        let qargs: Vec<Qubit> = wires.iter().copied().map(Qubit).collect();
        b.apply_operation_back(
            PackedOperation::from_custom_operation(Box::new(collect)),
            &qargs,
            &[],
            None,
            None,
            #[cfg(feature = "cache_pygates")]
            None,
        )
        .expect("a collect on real wires");
    }

    fn name_at(dag: &DAGCircuit, node: NodeIndex) -> String {
        dag.dag()[node]
            .unwrap_operation()
            .op
            .view()
            .name()
            .to_string()
    }

    fn only_collect(dag: &DAGCircuit) -> (Vec<u32>, Partition<u32>) {
        let nodes: Vec<NodeIndex> = collectors(dag).collect();
        assert_eq!(nodes.len(), 1, "one collect left");
        let collect = nodes[0];
        (
            wires_of(dag, collect).iter().map(|wire| wire.0).collect(),
            collect_at(dag, collect).factorization().clone(),
        )
    }

    #[test]
    fn test_paired_collects_sharing_a_factor_merge_over_the_union_of_their_factorizations() {
        let mut dag = circuit(6, |b| {
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[0, 1, 2, 3]);
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[2, 3, 4, 5]);
        });
        assert_eq!(collectors(&dag).count(), 2);

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            only_collect(&dag),
            (
                vec![0, 1, 2, 3, 4, 5],
                pairs([vec![0, 1], vec![2, 3], vec![4, 5]])
            ),
            "the shared factor is one factor of the merge, not two"
        );
    }

    #[test]
    fn test_paired_collects_whose_factor_boundaries_disagree_do_not_merge() {
        let mut dag = circuit(4, |b| {
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[0, 1, 2, 3]);
            put_collect(b, paired(), pairs([vec![0, 1]]), &[1, 2]);
        });

        let before = collect_spans(&dag);
        merge_collects(&mut dag).expect("the collects merge");
        assert_eq!(
            collect_spans(&dag),
            before,
            "one wants qubits 1 and 2 synthesized jointly and the other wants 0 with 1 and 2 with \
             3, and a factor boundary is not something a merge can move"
        );
    }

    #[test]
    fn test_paired_collects_wanting_one_pair_in_opposite_orders_do_not_merge() {
        let mut dag = circuit(4, |b| {
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[0, 1, 2, 3]);
            put_collect(b, paired(), pairs([vec![1, 0]]), &[2, 3]);
        });

        let before = collect_spans(&dag);
        merge_collects(&mut dag).expect("the collects merge");
        assert_eq!(
            collect_spans(&dag),
            before,
            "within-part order is meaningful so the two want different factors"
        );
    }

    #[test]
    fn test_a_per_qubit_collect_does_not_merge_with_a_paired_one() {
        let mut dag = circuit(4, |b| {
            put_collect(b, Arc::new(RzRx), singletons(2), &[0, 1]);
            put_collect(b, paired(), pairs([vec![0, 1]]), &[1, 2]);
        });

        let before = collect_spans(&dag);
        merge_collects(&mut dag).expect("the collects merge");
        assert_eq!(collect_spans(&dag), before);
    }

    #[test]
    fn test_a_twirls_own_pair_is_never_merged_but_the_collects_no_emit_separates_are() {
        let mut dag = lower_annotations(&circuit(1, |b| {
            rzrx_box(
                b,
                &[0],
                circuit(1, |b| {
                    rzrx_box(b, &[0], circuit(1, |b| gate(b, StandardGate::H, 0)));
                }),
            )
        }))
        .expect("a nest of twirled boxes lowers");

        let before = steps(&dag);
        assert_eq!(before.len(), 4, "a collect on each side of each box");
        let total: usize = before.iter().map(Vec::len).sum();

        merge_collects(&mut dag).expect("the collects merge");

        let after = steps(&dag);
        assert_eq!(after.len(), 3, "a layer per twirl half, shared: {after:?}");
        assert_eq!(
            after.iter().map(Vec::len).sum::<usize>(),
            total,
            "the same content, redistributed: a dressing is derived so merging moves nothing"
        );
        assert_eq!(
            after,
            vec![Vec::<String>::new(), vec!["h".to_string()], Vec::new()],
            "the emits stand at their twirl points rather than being taken"
        );
    }

    #[test]
    fn test_collects_with_hard_content_between_them_are_left_alone() {
        let mut dag = lower_annotations(&circuit(2, |b| {
            plain_box(b, &[0, 1]);
            entangler(b, 0, 1);
            plain_box(b, &[0, 1]);
        }))
        .expect("two twirled boxes with an entangler between them lower");

        let before = steps(&dag).len();
        merge_collects(&mut dag).expect("the collects merge");
        assert_eq!(
            steps(&dag).len(),
            before,
            "each box's pair is split by its emits and the two boxes by the entangler"
        );

        let names: Vec<String> = dag
            .topological_op_nodes(false)
            .map(|node| name_at(&dag, node))
            .collect();
        let cx = names
            .iter()
            .position(|name| name == "cx")
            .expect("the entangler stays");
        assert!(names[..cx].contains(&"collect".to_string()));
        assert!(names[cx + 1..].contains(&"collect".to_string()));
    }

    #[test]
    fn test_merging_is_idempotent() {
        let mut dag =
            lower_annotations(&circuit(1, |b| plain_box(b, &[0]))).expect("a twirled box lowers");
        merge_collects(&mut dag).expect("the collects merge");
        let once = steps(&dag);
        merge_collects(&mut dag).expect("a second pass runs");
        assert_eq!(steps(&dag), once, "a second pass changes nothing");
    }

    #[test]
    fn test_a_row_of_boxes_needs_one_more_layer_than_it_has_boxes() {
        let mut dag = lower_annotations(&circuit(2, |b| {
            for _ in 0..3 {
                rzrx_box(
                    b,
                    &[0, 1],
                    circuit(2, |b| {
                        gate(b, StandardGate::H, 0);
                        entangler(b, 0, 1);
                    }),
                );
            }
        }))
        .expect("three twirled boxes lower");

        assert_eq!(
            collectors(&dag).count(),
            6,
            "three boxes, two sides, one full-width collect each"
        );

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(collectors(&dag).count(), 4, "four layers, not six");
    }

    #[test]
    fn test_collects_that_synthesize_differently_do_not_merge() {
        let row = |synths: [Arc<dyn Synth>; 2]| {
            let mut dag = circuit(1, |b| {
                for synth in synths {
                    put_collect(b, synth, singletons(1), &[0]);
                }
            });
            assert_eq!(collectors(&dag).count(), 2, "two collects to try");
            merge_collects(&mut dag).expect("the collects merge");
            collectors(&dag).count()
        };

        let rzrx = || Arc::new(RzRx) as Arc<dyn Synth>;
        let alt = || Arc::new(TestSynth::new("alt", 1)) as Arc<dyn Synth>;
        assert_eq!(
            row([rzrx(), rzrx()]),
            1,
            "two collects named for one synth are one layer"
        );
        assert_eq!(
            row([rzrx(), alt()]),
            2,
            "two collects named for different synths are not one layer"
        );
    }

    #[test]
    fn test_collects_blocked_on_one_shared_wire_do_not_merge() {
        let mut dag = circuit(2, |b| {
            put_collect(b, Arc::new(RzRx), singletons(2), &[0, 1]);
            gate(b, StandardGate::H, 1);
            put_collect(b, Arc::new(RzRx), singletons(2), &[0, 1]);
        });
        assert_eq!(collectors(&dag).count(), 2, "two collects to try");

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            collectors(&dag).count(),
            2,
            "a gate on one shared wire keeps the two apart though they meet on the other"
        );
    }

    #[test]
    fn test_a_run_whose_ends_disagree_is_left_alone() {
        let mut dag = circuit(8, |b| {
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[0, 1, 4, 5]);
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[4, 5, 6, 7]);
            put_collect(b, paired(), pairs([vec![0, 1], vec![2, 3]]), &[1, 2, 6, 7]);
        });
        assert_eq!(collectors(&dag).count(), 3, "three collects to try");

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![0, 1, 4, 5], vec![1, 2, 6, 7], vec![4, 5, 6, 7]],
            "the middle collect shares a whole factor with each end, but the two ends disagree \
             about qubit 1, so the three do not compose, and the run stays as it is"
        );
    }

    #[test]
    fn test_a_blocked_pair_does_not_hold_back_the_run_after_it() {
        let mut dag = circuit(3, |b| {
            put_collect(b, Arc::new(RzRx), singletons(2), &[0, 1]);
            gate(b, StandardGate::X, 1);
            put_collect(b, Arc::new(RzRx), singletons(2), &[0, 1]);
            put_collect(b, Arc::new(RzRx), singletons(2), &[1, 2]);
        });
        assert_eq!(collectors(&dag).count(), 3, "three collects to try");

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![0, 1], vec![0, 1, 2]],
            "the X blocks the first pair on qubit 1, and the two collects after it still merge"
        );
    }

    #[test]
    fn test_a_run_bridged_from_outside_is_left_alone() {
        let mut dag = circuit(4, |b| {
            put_collect(b, Arc::new(RzRx), singletons(2), &[0, 1]);
            put_collect(b, Arc::new(RzRx), singletons(2), &[1, 2]);
            entangler(b, 0, 3);
            put_collect(b, Arc::new(RzRx), singletons(2), &[2, 3]);
        });
        assert_eq!(collectors(&dag).count(), 3, "three collects to try");

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![0, 1], vec![1, 2], vec![2, 3]],
            "each neighboring pair composes, but the entangler runs from the first collect to the \
             last, so one operation cannot replace the three, and the run stays as it is"
        );
    }

    #[test]
    fn test_a_run_of_collects_longer_than_two_becomes_one_layer() {
        let run = |how_many: usize| {
            let mut dag = circuit(1, |b| {
                for _ in 0..how_many {
                    put_collect(b, Arc::new(RzRx), singletons(1), &[0]);
                }
            });
            assert_eq!(
                collectors(&dag).count(),
                how_many,
                "a collect for each step"
            );
            merge_collects(&mut dag).expect("the collects merge");
            collectors(&dag).count()
        };

        assert_eq!(run(3), 1, "the survivor of a merge merges on down the wire");
        assert_eq!(run(5), 1, "the survivor of a merge merges on down the wire");
    }

    #[test]
    fn test_a_narrower_collect_merges_into_the_wider_one_it_meets() {
        let mut dag = lower_annotations(&circuit(3, |b| {
            plain_box(b, &[1]);
            plain_box(b, &[1, 2]);
        }))
        .expect("a one-wire box followed by a two-wire one lowers");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![1], vec![1], vec![1, 2], vec![1, 2]]
        );

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![1], vec![1, 2], vec![1, 2]],
            "the narrow trailing collect merged into the wider leading one"
        );
    }

    #[test]
    fn test_overlapping_collects_collapse_to_one_spanning_both() {
        let mut dag = lower_annotations(&circuit(4, |b| {
            plain_box(b, &[1, 2]);
            plain_box(b, &[2, 3]);
        }))
        .expect("two boxes sharing one wire lower");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![1, 2], vec![1, 2], vec![2, 3], vec![2, 3]]
        );

        merge_collects(&mut dag).expect("the collects merge");

        assert_eq!(
            collect_spans(&dag),
            vec![vec![1, 2], vec![1, 2, 3], vec![2, 3]],
            "the pair meeting on the shared wire is one layer over the wires of both"
        );
    }

    #[test]
    fn test_collects_sharing_no_wire_are_side_by_side_and_left_alone() {
        let mut dag = lower_annotations(&circuit(2, |b| {
            plain_box(b, &[0]);
            plain_box(b, &[1]);
        }))
        .expect("two boxes on separate wires lower");

        let before = collect_spans(&dag);
        merge_collects(&mut dag).expect("the collects merge");
        assert_eq!(
            collect_spans(&dag),
            before,
            "nothing meets in time so whether one wider layer is worth it is not ours to decide"
        );
    }

    #[test]
    fn test_a_merge_that_would_move_content_across_one_of_them_is_declined() {
        let mut dag = lower_annotations(&circuit(4, |b| {
            plain_box(b, &[1, 2]);
            entangler(b, 1, 3);
            plain_box(b, &[2, 3]);
        }))
        .expect("two overlapping boxes with an entangler between them lower");

        let before = collect_spans(&dag);
        merge_collects(&mut dag).expect("the collects merge");
        assert_eq!(
            collect_spans(&dag),
            before,
            "the entangler runs from one collect's wire to the other's, so widening would have \
             to move it across one of them"
        );
    }

    fn gathered_rows(dag: &DAGCircuit, collect: NodeIndex) -> Vec<(Vec<u32>, String)> {
        collect_at(dag, collect)
            .iter()
            .map(|(qubits, inst)| (qubits.to_vec(), inst.op.view().name().to_string()))
            .collect()
    }

    fn put_gathering_collect(
        b: &mut DAGCircuitBuilder,
        wires: &[u32],
        rows: &[(u32, StandardGate)],
    ) {
        let mut collect = Collect::new(Arc::new(RzRx), singletons(wires.len() as u32))
            .expect("rzrx has a template on one qubit");
        for (qubit, gate) in rows {
            collect
                .push(
                    [*qubit],
                    PackedInstruction::from_standard_gate(*gate, None, Default::default()),
                )
                .expect("a gathered gate on one of the collect's own qubits");
        }
        let qargs: Vec<Qubit> = wires.iter().copied().map(Qubit).collect();
        b.apply_operation_back(
            PackedOperation::from_custom_operation(Box::new(collect)),
            &qargs,
            &[],
            None,
            None,
            #[cfg(feature = "cache_pygates")]
            None,
        )
        .expect("a collect on real wires");
    }

    #[test]
    fn test_a_merge_carries_both_collects_rows_into_the_survivor() {
        let mut dag = circuit(2, |b| {
            put_gathering_collect(b, &[0, 1], &[(0, StandardGate::H), (1, StandardGate::S)]);
            put_gathering_collect(b, &[0, 1], &[(1, StandardGate::T)]);
        });
        merge_collects(&mut dag).expect("the collects merge");

        let survivors: Vec<NodeIndex> = collectors(&dag).collect();
        assert_eq!(survivors.len(), 1);
        assert_eq!(
            gathered_rows(&dag, survivors[0]),
            [
                (vec![0], "h".to_string()),
                (vec![1], "s".to_string()),
                (vec![1], "t".to_string()),
            ],
            "the earlier collect's rows first"
        );
    }

    #[test]
    fn test_a_gathered_row_is_remapped_into_the_merged_frame() {
        let mut dag = circuit(3, |b| {
            put_gathering_collect(b, &[0, 1], &[(0, StandardGate::H)]);
            put_gathering_collect(b, &[1, 2], &[(0, StandardGate::T)]);
        });
        merge_collects(&mut dag).expect("the collects merge");

        let survivors: Vec<NodeIndex> = collectors(&dag).collect();
        assert_eq!(survivors.len(), 1);
        assert_eq!(wires_of(&dag, survivors[0]), [Qubit(0), Qubit(1), Qubit(2)]);
        assert_eq!(
            gathered_rows(&dag, survivors[0]),
            [(vec![0], "h".to_string()), (vec![1], "t".to_string())],
            "the trailing collect's own qubit 0 is wire 1, which is position 1 of the merge"
        );
    }
}
