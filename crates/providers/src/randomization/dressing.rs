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

//! The dressing a collect folds in.
//!
//! What lies between a collect and the twirl point it faces. Nothing records it, so the planner
//! [`absorb_dressings`] derives it and gathers it in.

use hashbrown::HashMap;

use thiserror::Error;

use rustworkx_core::petgraph::stable_graph::NodeIndex;

use qiskit_circuit::Qubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, DuplicateWireError};
use qiskit_circuit::packed_instruction::PackedOperation;

use super::Direction;
use super::emissions::{Collect, CollectError, EmitError};
use super::navigation::{
    ContentKind, WireContent, collect_at, collectors, next_on_wire, on_every_box, wires_of,
};

/// How far a dressing extends along the run ahead of a collect.
///
/// Up to the twirl point and no further. A run ending anywhere else is none of this collect's. An
/// emit marks that point, since no collect folds one in.
fn dressing_extent(ahead: impl IntoIterator<Item = ContentKind>) -> usize {
    let mut extent = 0;
    for kind in ahead {
        match kind {
            ContentKind::Easy => extent += 1,
            ContentKind::Emit => return extent,
            ContentKind::Collect | ContentKind::Hard => return 0,
        }
    }
    0
}

/// What a collect reaches both ways, with the wires of its own it reached each node on.
///
/// An emit can be wider than one wire, so only the wires say whether a reached node is wholly
/// this collect's.
fn reached_by(dag: &DAGCircuit, collect: NodeIndex) -> HashMap<NodeIndex, Vec<Qubit>> {
    let wires = wires_of(dag, collect);
    let mut reached = reach(dag, collect, wires, Direction::Backward);
    for (node, on) in reach(dag, collect, wires, Direction::Forward) {
        reached.entry(node).or_default().extend(on);
    }
    reached
}

/// What a collect folds in along its own wires travelling `direction`.
fn reach(
    dag: &DAGCircuit,
    from: NodeIndex,
    wires: &[Qubit],
    direction: Direction,
) -> HashMap<NodeIndex, Vec<Qubit>> {
    let mut taken: HashMap<NodeIndex, Vec<Qubit>> = HashMap::new();
    for wire in wires {
        let extent = dressing_extent(WireContent::ahead(dag, from, *wire, direction));
        let mut at = from;
        for _ in 0..extent {
            let Some(next) = next_on_wire(dag, at, *wire, direction) else {
                break;
            };
            taken.entry(next).or_default().push(*wire);
            at = next;
        }
    }
    taken
}

/// Why a dressing could not be absorbed.
#[derive(Debug, Error)]
pub enum AbsorbDressingError {
    #[error(transparent)]
    Collect(#[from] CollectError),
    #[error(transparent)]
    Emit(#[from] EmitError),
    #[error(transparent)]
    Dag(#[from] DAGError),
    #[error(transparent)]
    DuplicateWire(#[from] DuplicateWireError),
}

pub type Result<T> = std::result::Result<T, AbsorbDressingError>;

/// Absorb every collect's dressing into it, in place.
///
/// Nothing changes but who holds the dressing. A gate folded in stops standing on the wire and is
/// gathered into the collect that will synthesize it.
pub fn absorb_dressings(dag: &mut DAGCircuit) -> Result<()> {
    on_every_box(dag, &mut absorb_in_scope)
}

/// Absorb every dressing in one scope.
///
/// One walk of the scope gathers every collect's dressing in composition order, then the circuit is
/// rewritten. The two cannot interleave, since gathering a gate reads it out of the circuit the
/// rewrite goes on to change.
fn absorb_in_scope(dag: &mut DAGCircuit) -> Result<()> {
    let mut gathering: Vec<(NodeIndex, Collect)> = Vec::new();
    let mut folder: HashMap<NodeIndex, (usize, Vec<Qubit>)> = HashMap::new();
    for collect in collectors(dag) {
        let slot = gathering.len();
        for (node, on) in reached_by(dag, collect) {
            let already = folder.insert(node, (slot, on));
            debug_assert!(already.is_none(), "a node is one collect's to fold in");
        }
        gathering.push((collect, collect_at(dag, collect).clone()));
    }
    if folder.is_empty() {
        return Ok(());
    }

    let spans: Vec<&[Qubit]> = gathering.iter().map(|(at, _)| wires_of(dag, *at)).collect();
    let mut folded: Vec<NodeIndex> = Vec::new();
    for node in dag.topological_op_nodes(false) {
        let Some((slot, on)) = folder.get(&node) else {
            continue;
        };
        gathering[*slot].1.push(
            positions_in(spans[*slot], on),
            dag.dag()[node].unwrap_operation().clone(),
        )?;
        folded.push(node);
    }

    for (at, collect) in gathering {
        if collect.is_empty() {
            continue;
        }
        let op = PackedOperation::from_custom_operation(Box::new(collect));
        dag.substitute_op(at, op, None, None)?;
    }
    for node in folded {
        dag.remove_op_node(node);
    }
    Ok(())
}

/// Where `wires` sit in a collect's own qargs.
fn positions_in(frame: &[Qubit], wires: &[Qubit]) -> impl Iterator<Item = u32> {
    wires.iter().map(|wire| {
        frame
            .iter()
            .position(|own| own == wire)
            .expect("absorbed content is on one of its collect's wires") as u32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use qiskit_circuit::operations::{Operation, StandardGate};

    use crate::randomization::DistributionKind;
    use crate::randomization::annotations::{Dressing, InjectionSite};
    use crate::randomization::lower_annotations::lower_annotations;
    use crate::randomization::lower_annotations::tests::{
        annotated_box, circuit, entangler, foreign, gate, noise, twirl,
    };
    use crate::randomization::navigation::collect_at;

    fn name_at(dag: &DAGCircuit, node: NodeIndex) -> String {
        dag.dag()[node]
            .unwrap_operation()
            .op
            .view()
            .name()
            .to_string()
    }

    /// What each collect folds in, by name, read off the collects once absorbed.
    fn dressed(dag: &DAGCircuit) -> Vec<Vec<String>> {
        let mut dag = dag.clone();
        absorb_dressings(&mut dag).expect("the dressings absorb");
        gathered(&dag)
            .into_iter()
            .map(|steps| steps.into_iter().map(|(_, name)| name).collect())
            .collect()
    }

    /// Every op node in this scope and in every box nested in it.
    fn total_ops(dag: &DAGCircuit) -> usize {
        let mut total = 0;
        let mut dag = dag.clone();
        on_every_box(&mut dag, &mut |scope: &mut DAGCircuit| {
            total += scope.num_ops();
            Ok::<(), ()>(())
        })
        .expect("counting cannot fail");
        total
    }

    /// Every row gathered in this scope and in every box nested in it.
    fn total_gathered(dag: &DAGCircuit) -> usize {
        let mut total = 0;
        let mut dag = dag.clone();
        on_every_box(&mut dag, &mut |scope: &mut DAGCircuit| {
            total += gathered(scope).iter().map(|rows| rows.len()).sum::<usize>();
            Ok::<(), ()>(())
        })
        .expect("counting cannot fail");
        total
    }

    fn content_names(dag: &DAGCircuit) -> Vec<String> {
        dag.topological_op_nodes(false)
            .map(|node| name_at(dag, node))
            .filter(|name| name != "collect")
            .collect()
    }

    fn gathered(dag: &DAGCircuit) -> Vec<Vec<(Vec<u32>, String)>> {
        collectors(dag)
            .map(|collect| {
                collect_at(dag, collect)
                    .iter()
                    .map(|(qubits, inst)| (qubits.to_vec(), inst.op.view().name().to_string()))
                    .collect()
            })
            .collect()
    }

    fn twirled(dressing: Dressing, body: DAGCircuit) -> DAGCircuit {
        twirled_on(dressing, 2, &[0, 1], body)
    }

    fn twirled_on(dressing: Dressing, width: u32, qubits: &[u32], body: DAGCircuit) -> DAGCircuit {
        lower_annotations(&circuit(width, |b| {
            annotated_box(
                b,
                qubits,
                vec![twirl(DistributionKind::UniformPauli, dressing)],
                body,
            )
        }))
        .expect("a twirled box lowers")
    }

    #[test]
    fn test_a_dressing_is_the_easy_run_up_to_the_twirl_point() {
        let lowered = twirled(
            Dressing::Left,
            circuit(2, |b| {
                gate(b, StandardGate::H, 0);
                entangler(b, 0, 1);
            }),
        );

        let dressings = dressed(&lowered);
        assert_eq!(dressings.len(), 2, "one collect on each side of the box");
        assert_eq!(dressings[0], ["h"], "the emit stands at the twirl point");
        assert!(
            dressings[1].is_empty(),
            "the entangler blocks the trailing collect: {dressings:?}"
        );
    }

    #[test]
    fn test_a_dressing_composes_in_circuit_order_either_side_of_its_collect() {
        let lowered = twirled(
            Dressing::Right,
            circuit(2, |b| {
                entangler(b, 0, 1);
                gate(b, StandardGate::H, 0);
            }),
        );

        let folded = dressed(&lowered);
        assert!(
            folded.contains(&vec!["h".to_string()]),
            "the gate after the entangler is the trailing collect's: {folded:?}"
        );
        assert!(
            folded
                .iter()
                .all(|steps| !steps.iter().any(|name| name == "emit")),
            "no dressing takes an emit: {folded:?}"
        );
    }

    #[test]
    fn test_a_dressing_composes_its_steps_in_circuit_order() {
        let lowered = twirled(
            Dressing::Left,
            circuit(2, |b| {
                gate(b, StandardGate::H, 0);
                gate(b, StandardGate::X, 0);
            }),
        );

        let folded = dressed(&lowered);
        assert!(
            folded.contains(&vec!["h".to_string(), "x".to_string()]),
            "the run composes the way it is written: {folded:?}"
        );
    }

    #[test]
    fn test_no_node_is_dressed_by_two_collects() {
        let lowered = lower_annotations(&circuit(2, |b| {
            gate(b, StandardGate::S, 0);
            annotated_box(
                b,
                &[0, 1],
                vec![twirl(DistributionKind::UniformPauli, Dressing::Left)],
                circuit(2, |b| {
                    gate(b, StandardGate::H, 0);
                    annotated_box(
                        b,
                        &[0, 1],
                        vec![twirl(DistributionKind::UniformPauli, Dressing::Right)],
                        circuit(2, |b| entangler(b, 0, 1)),
                    );
                }),
            );
            gate(b, StandardGate::T, 0);
        }))
        .expect("a nest of twirled boxes lowers");

        let before = total_ops(&lowered);
        let mut absorbed = lowered.clone();
        absorb_dressings(&mut absorbed).expect("the dressings absorb");
        assert!(total_gathered(&absorbed) > 0, "something was folded in");
        assert_eq!(
            before - total_ops(&absorbed),
            total_gathered(&absorbed),
            "every folded gate left the circuit exactly once, so no two collects took it"
        );
    }

    #[test]
    fn test_a_single_qubit_gate_behind_hard_content_is_past_the_twirl_point_and_not_dressed() {
        let lowered = twirled(
            Dressing::Left,
            circuit(2, |b| {
                entangler(b, 0, 1);
                gate(b, StandardGate::H, 0);
            }),
        );

        for steps in dressed(&lowered) {
            assert!(
                !steps.contains(&"h".to_string()),
                "no collect folded it in: {steps:?}"
            );
        }
    }

    #[test]
    fn test_one_randomization_does_not_reach_into_its_neighbour() {
        let lowered = lower_annotations(&circuit(1, |b| {
            for _ in 0..2 {
                annotated_box(
                    b,
                    &[0],
                    vec![twirl(DistributionKind::UniformPauli, Dressing::Left)],
                    circuit(1, |b| gate(b, StandardGate::H, 0)),
                );
            }
        }))
        .expect("two twirled boxes lower");

        let folded = dressed(&lowered);
        for steps in &folded {
            assert!(
                steps.iter().filter(|name| *name == "h").count() <= 1,
                "a collect took another randomization's run: {steps:?}"
            );
        }
        let total: usize = folded
            .iter()
            .map(|steps| steps.iter().filter(|name| *name == "h").count())
            .sum();
        assert_eq!(total, 2, "each box's own run is folded in once");
    }

    #[test]
    fn test_an_injection_is_left_standing_like_any_other_emit() {
        let lowered = lower_annotations(&circuit(1, |b| {
            annotated_box(
                b,
                &[0],
                vec![
                    twirl(DistributionKind::UniformPauli, Dressing::Left),
                    noise("layer_1", InjectionSite::Before),
                ],
                circuit(1, |b| gate(b, StandardGate::H, 0)),
            )
        }))
        .expect("a twirled box with an injection lowers");

        let emits: usize = dressed(&lowered)
            .iter()
            .map(|steps| steps.iter().filter(|name| *name == "emit").count())
            .sum();
        assert_eq!(emits, 0, "neither the injection nor a twirl half is taken");
    }

    #[test]
    fn test_a_kept_box_dresses_only_within_itself() {
        let lowered = lower_annotations(&circuit(2, |b| {
            gate(b, StandardGate::S, 0);
            annotated_box(
                b,
                &[0, 1],
                vec![
                    foreign(),
                    twirl(DistributionKind::UniformPauli, Dressing::Left),
                ],
                circuit(2, |b| {
                    gate(b, StandardGate::H, 0);
                    entangler(b, 0, 1);
                }),
            );
            gate(b, StandardGate::T, 0);
        }))
        .expect("a twirled box with a foreign annotation lowers");

        let folded: Vec<String> = dressed(&lowered).into_iter().flatten().collect();
        assert!(
            !folded.iter().any(|name| name == "s" || name == "t"),
            "a gate beside the box belongs to nobody's randomization: {folded:?}"
        );
        assert_eq!(
            folded.iter().filter(|name| *name == "h").count(),
            1,
            "the easy run is out of the box and folded in: {folded:?}"
        );
        assert_eq!(
            folded.iter().filter(|name| *name == "emit").count(),
            0,
            "while the box's pair stands at the twirl point: {folded:?}"
        );
    }

    #[test]
    fn test_a_dressing_counts_easy_gates_up_to_the_first_emit() {
        for (ahead, extent) in [
            (vec![ContentKind::Easy, ContentKind::Emit], 1),
            (
                vec![ContentKind::Easy, ContentKind::Easy, ContentKind::Emit],
                2,
            ),
            (vec![ContentKind::Emit], 0),
            (
                vec![ContentKind::Easy, ContentKind::Emit, ContentKind::Easy],
                1,
            ),
        ] {
            assert_eq!(dressing_extent(ahead.clone()), extent, "{ahead:?}");
        }
    }

    #[test]
    fn test_a_run_that_ends_anywhere_but_a_twirl_point_is_no_dressing() {
        for ahead in [
            vec![ContentKind::Easy, ContentKind::Hard],
            vec![ContentKind::Easy, ContentKind::Collect],
            vec![ContentKind::Easy],
            vec![ContentKind::Hard],
            vec![],
        ] {
            assert_eq!(dressing_extent(ahead.clone()), 0, "{ahead:?}");
        }
    }

    #[test]
    fn test_absorbing_takes_the_dressing_off_the_wire_and_leaves_the_emits_and_hard_content() {
        let mut dag = twirled(
            Dressing::Left,
            circuit(2, |b| {
                gate(b, StandardGate::H, 0);
                entangler(b, 0, 1);
            }),
        );

        absorb_dressings(&mut dag).expect("the dressings absorb");

        let left = content_names(&dag);
        assert!(
            !left.contains(&"h".to_string()),
            "the easy run was gathered: {left:?}"
        );
        assert_eq!(
            left.iter().filter(|name| *name == "emit").count(),
            2,
            "both halves stand at the twirl point: {left:?}"
        );
        assert!(left.contains(&"cx".to_string()), "the hard content stays");

        let once = gathered(&dag);
        absorb_dressings(&mut dag).expect("a second pass absorbs");
        assert_eq!(
            gathered(&dag),
            once,
            "nothing is left for a second pass to find"
        );
    }

    #[test]
    fn test_a_gathered_gate_carries_the_collects_own_qubit_rather_than_the_circuits() {
        let mut dag = twirled_on(
            Dressing::Left,
            4,
            &[2, 3],
            circuit(2, |b| {
                gate(b, StandardGate::H, 1);
                entangler(b, 0, 1);
            }),
        );

        absorb_dressings(&mut dag).expect("the dressings absorb");

        let leading = &gathered(&dag)[0];
        assert_eq!(
            leading
                .iter()
                .find(|(_, name)| name == "h")
                .expect("the easy run was gathered"),
            &(vec![1], "h".to_string()),
            "the gate is on circuit qubit 3, which is the collect's own qubit 1"
        );
        assert!(
            !leading.iter().any(|(_, name)| name == "emit"),
            "no emit is gathered, so only the easy run carries positions: {leading:?}"
        );
    }

    #[test]
    fn test_absorbing_reaches_into_the_body_of_a_kept_box() {
        let mut dag = lower_annotations(&circuit(1, |b| {
            annotated_box(
                b,
                &[0],
                vec![foreign()],
                circuit(1, |b| {
                    annotated_box(
                        b,
                        &[0],
                        vec![twirl(DistributionKind::UniformPauli, Dressing::Left)],
                        circuit(1, |b| gate(b, StandardGate::H, 0)),
                    );
                }),
            )
        }))
        .expect("a twirled box inside a kept one lowers");

        assert!(
            collectors(&dag).next().is_none(),
            "the collects are in the body"
        );
        absorb_dressings(&mut dag).expect("the dressings absorb");

        let kept = dag
            .topological_op_nodes(false)
            .next()
            .expect("the kept box");
        let body = &dag.blocks()[*dag.dag()[kept]
            .unwrap_operation()
            .blocks_view()
            .first()
            .expect("the kept box has a body")];
        assert!(
            gathered(body).iter().any(|steps| !steps.is_empty()),
            "the body's collects gathered their dressings: {:?}",
            gathered(body)
        );
    }
}
