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

//! Merging adjacent collect operations.

use hashbrown::HashMap;

use thiserror::Error;

use rustworkx_core::petgraph::Direction as PetDirection;
use rustworkx_core::petgraph::algo::has_path_connecting;
use rustworkx_core::petgraph::stable_graph::NodeIndex;

use std::sync::Arc;

use qiskit_circuit::Qubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, NodeType};
use qiskit_circuit::packed_instruction::PackedOperation;

use super::Direction;
use super::emissions::{Collect, CollectError};
use super::navigation::{as_collect, collect_at, collectors, next_on_wire, on_every_box, wires_of};
use super::partition::Partition;
use super::synths::{Synth, SynthName};

/// Why collects could not be merged.
#[derive(Debug, Error)]
pub enum MergeCollectsError {
    #[error(transparent)]
    Collect(#[from] CollectError),
    #[error(transparent)]
    Dag(#[from] DAGError),
}

pub type Result<T> = std::result::Result<T, MergeCollectsError>;

/// Merge every pair of collects that meet along a wire in place.
pub fn merge_collects(dag: &mut DAGCircuit) -> Result<()> {
    on_every_box(dag, &mut merge_in_scope)
}

/// Merge collects in one scope.
///
/// Collects that are adjacent on their shared wires can be merged into a single synthesis layer
/// over the union of their wires.
fn merge_in_scope(dag: &mut DAGCircuit) -> Result<()> {
    // Reversed, since the stack is drained from its end and the walk runs forward.
    let mut pending: Vec<NodeIndex> = collectors(dag).collect();
    pending.reverse();
    while let Some(node) = pending.pop() {
        // A merge replaces both of its nodes, so a node put here earlier may be gone.
        if !is_collect(dag, node) {
            continue;
        }
        let Some(plan) = mergeable_successor(dag, node) else {
            continue;
        };
        let merged = merge(dag, node, plan)?;
        // The survivor may merge again, and so may a collect meeting it from behind, whose
        // refusal was against the narrower of the two collects the survivor replaces.
        wake(&mut pending, merged);
        for wire in wires_of(dag, merged) {
            let Some(behind) = next_on_wire(dag, merged, *wire, Direction::Backward) else {
                continue;
            };
            if is_collect(dag, behind) {
                wake(&mut pending, behind);
            }
        }
    }
    Ok(())
}

/// Put a node back on the stack unless it is already waiting.
fn wake(pending: &mut Vec<NodeIndex>, node: NodeIndex) {
    if !pending.contains(&node) {
        pending.push(node);
    }
}

/// Whether a node is still in the DAG and still a collect.
fn is_collect(dag: &DAGCircuit, node: NodeIndex) -> bool {
    match dag.dag().node_weight(node) {
        Some(NodeType::Operation(inst)) => as_collect(inst).is_some(),
        _ => false,
    }
}

/// What merging a collect with the one after it would produce.
struct MergePlan {
    /// The collect that goes.
    next: NodeIndex,
    /// The wires of both, in circuit order.
    frame: Vec<Qubit>,
    /// What the survivor synthesizes with.
    synth: Arc<dyn Synth>,
    /// How the survivor's span is grouped into factors.
    factorization: Partition<u32>,
}

/// The merge `node` may make with the collect just after it, if there is one.
fn mergeable_successor(dag: &DAGCircuit, node: NodeIndex) -> Option<MergePlan> {
    let mut candidates: Vec<NodeIndex> = Vec::new();
    for wire in wires_of(dag, node) {
        let Some(next) = next_on_wire(dag, node, *wire, Direction::Forward) else {
            continue;
        };
        if !candidates.contains(&next) {
            candidates.push(next);
        }
    }
    candidates
        .into_iter()
        .find_map(|next| merge_plan_with(dag, node, next))
}

/// The merge of the collect at `node` with the one at `next`, if the two are one synthesis layer.
fn merge_plan_with(dag: &DAGCircuit, node: NodeIndex, next: NodeIndex) -> Option<MergePlan> {
    // There is no merge unless `next` is a collect too.
    as_collect(dag.dag()[next].unwrap_operation())?;
    // Adjacent on every wire they share. Any content between them means the two are not one
    // layer, which is what keeps a twirl's own pair apart.
    let their_wires = wires_of(dag, next);
    let adjacent = wires_of(dag, node)
        .iter()
        .filter(|wire| their_wires.contains(wire))
        .all(|wire| next_on_wire(dag, node, *wire, Direction::Forward) == Some(next));
    if !adjacent || would_reorder(dag, node, next) {
        return None;
    }
    let frame = union_wires(dag, node, next);
    let (synth, factorization) = merged_synth(dag, node, next, &frame)?;
    Some(MergePlan {
        next,
        frame,
        synth,
        factorization,
    })
}

/// What the merged collect would synthesize with, or `None` if the two cannot be one layer.
///
/// The factorization is the union of the two rather than a retiling at the union width, since a
/// factor boundary is not a merge's to move. Two synths are the same when they are named the same.
///
/// The merged factors still have to be one size the synth has a template for. That cannot fail
/// today and is a guard rather than a rule. A wire the two share sits in a factor of each, and the
/// union is only a partition if those two factors are equal, so sharing a wire already forces the
/// two to agree on width.
fn merged_synth(
    dag: &DAGCircuit,
    node: NodeIndex,
    next: NodeIndex,
    frame: &[Qubit],
) -> Option<(Arc<dyn Synth>, Partition<u32>)> {
    let ours = &collect_at(dag, node).synth;
    let theirs = &collect_at(dag, next).synth;
    if SynthName::of(ours.as_ref()) != SynthName::of(theirs.as_ref()) {
        return None;
    }
    let factorization = merged_factorization(dag, node, next, frame)?;
    ours.num_params(factorization.uniform_size()?)?;
    Some((Arc::clone(ours), factorization))
}

/// The union of the two collects' factorizations, in the merged collect's frame.
///
/// A factor both have is one factor of the merge. Anything else sharing a qubit is a disagreement
/// and no merge.
fn merged_factorization(
    dag: &DAGCircuit,
    node: NodeIndex,
    next: NodeIndex,
    frame: &[Qubit],
) -> Option<Partition<u32>> {
    let mut parts = factors_on_wires(dag, node)?;
    for part in factors_on_wires(dag, next)? {
        // The same factor, within-part order included. Two collects wanting one pair of qubits
        // in opposite orders want different factors, which the partition below reports rather than
        // one of the two orders being imposed on both.
        if !parts.contains(&part) {
            parts.push(part);
        }
    }
    parts.sort_by_key(|part| part.iter().copied().min());
    let on_wires: Partition<Qubit> = Partition::new(parts).ok()?;
    // The merged collect is as wide as its factorization spans, so one that leaves a wire of the
    // frame out is no merge.
    if on_wires.num_elements() != frame.len() {
        return None;
    }
    let local: Option<Vec<Vec<u32>>> = on_wires
        .iter()
        .map(|part| {
            part.iter()
                .map(|wire| frame.iter().position(|own| own == wire).map(|at| at as u32))
                .collect()
        })
        .collect();
    Partition::new(local?).ok()
}

/// A collect's factors as the circuit wires each is on.
///
/// `None` if the factorization indexes past the collect's own wires.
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

/// Whether merging the two would have to move something across one of them.
///
/// The two are adjacent on every wire they share, so a reordering path has to leave `node` on a
/// wire of its own and arrive at `next` on a wire of its own. Without both there is nothing to
/// search for, which is every merge a shared frame or a subset makes.
fn would_reorder(dag: &DAGCircuit, node: NodeIndex, next: NodeIndex) -> bool {
    let ours = wires_of(dag, node);
    let theirs = wires_of(dag, next);
    let private = |wires: &[Qubit], others: &[Qubit]| wires.iter().any(|w| !others.contains(w));
    if !private(ours, theirs) || !private(theirs, ours) {
        return false;
    }
    dag.dag()
        .neighbors_directed(node, PetDirection::Outgoing)
        .filter(|successor| *successor != next)
        .any(|successor| has_path_connecting(dag.dag(), successor, next, None))
}

/// The wires of both collects, in circuit order.
fn union_wires(dag: &DAGCircuit, node: NodeIndex, next: NodeIndex) -> Vec<Qubit> {
    let mut wires: Vec<Qubit> = wires_of(dag, node).to_vec();
    for wire in wires_of(dag, next) {
        if !wires.contains(wire) {
            wires.push(*wire);
        }
    }
    wires.sort_unstable_by_key(|wire| wire.0);
    wires
}

/// The merged collect holding both collects' gathered rows, in circuit order.
///
/// A gathered row records its own collect's qubits, so each is remapped into the merged frame.
/// The earlier collect's rows come first.
fn merged_content(
    dag: &DAGCircuit,
    node: NodeIndex,
    next: NodeIndex,
    frame: &[Qubit],
    synth: Arc<dyn Synth>,
    factorization: Partition<u32>,
) -> Result<Collect> {
    let mut merged = Collect::new(synth, factorization)?;
    for from in [node, next] {
        let theirs = wires_of(dag, from);
        for (qubits, instruction) in collect_at(dag, from).iter() {
            let on: Vec<u32> = qubits
                .iter()
                .map(|at| {
                    let wire = theirs[*at as usize];
                    frame
                        .iter()
                        .position(|own| *own == wire)
                        .expect("a merged frame holds every wire of both collects")
                        as u32
                })
                .collect();
            merged.push(on, instruction.clone())?;
        }
    }
    Ok(merged)
}

/// Contract the two collects into one spanning the wires of both.
fn merge(dag: &mut DAGCircuit, node: NodeIndex, plan: MergePlan) -> Result<NodeIndex> {
    let MergePlan {
        next,
        frame,
        synth,
        factorization,
    } = plan;
    let op = PackedOperation::from_custom_operation(Box::new(merged_content(
        dag,
        node,
        next,
        &frame,
        synth,
        factorization,
    )?));
    // `replace_block` reads the block's qargs in this order, which is circuit order to agree with
    // `union_wires`.
    let positions: HashMap<Qubit, usize> = (0..dag.num_qubits())
        .map(|wire| (Qubit(wire as u32), wire))
        .collect();
    let merged = dag.replace_block(
        &[node, next],
        op,
        None,
        None,
        true,
        &positions,
        &HashMap::new(),
    )?;
    debug_assert_eq!(
        wires_of(dag, merged),
        frame.as_slice(),
        "the merged collect stands on the frame its factorization was built against"
    );
    Ok(merged)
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

    /// What each collect would fold in, by name, read off the collects once absorbed.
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
             3, and a factor boundary is not something a merge may move"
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
