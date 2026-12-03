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

//! Functions to help passes navigate DAG circuits.

#![allow(dead_code)]

use rustworkx_core::petgraph::Direction as PetDirection;
use rustworkx_core::petgraph::stable_graph::NodeIndex;
use rustworkx_core::petgraph::visit::EdgeRef;

use qiskit_circuit::dag_circuit::{DAGCircuit, NodeType, Wire};
use qiskit_circuit::operations::{ControlFlow, Operation, OperationRef};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{Block, Qubit};

use super::Direction;
use super::emissions::{Collect, Emit};

/// The [`Collect`] this instruction is if it is one.
pub(crate) fn as_collect(inst: &PackedInstruction) -> Option<&Collect> {
    match inst.op.view() {
        OperationRef::CustomOperation(op) => op.downcast_ref::<Collect>(),
        _ => None,
    }
}

/// The [`Emit`] this instruction is if it is one.
pub(crate) fn as_emit(inst: &PackedInstruction) -> Option<&Emit> {
    match inst.op.view() {
        OperationRef::CustomOperation(op) => op.downcast_ref::<Emit>(),
        _ => None,
    }
}

/// The collect operation at an index.
///
/// Panics if the node is not a collect.
pub(crate) fn collect_at(dag: &DAGCircuit, node: NodeIndex) -> &Collect {
    as_collect(dag.dag()[node].unwrap_operation()).expect("node must refer to a collect")
}

/// Run `pass` on this circuit and on every box body nested in it at any depth.
///
/// The first scope to refuse stops the walk.
pub(crate) fn on_every_box<E>(
    dag: &mut DAGCircuit,
    pass: &mut impl FnMut(&mut DAGCircuit) -> Result<(), E>,
) -> Result<(), E> {
    pass(dag)?;
    let bodies: Vec<_> = dag
        .op_nodes(true)
        .flat_map(|(_, inst)| box_bodies(inst).iter().copied())
        .collect();
    for body in bodies {
        on_every_box(dag.view_block_mut(body), pass)?;
    }
    Ok(())
}

/// The bodies this instruction holds if it is a box, and nothing for any other instruction.
fn box_bodies(inst: &PackedInstruction) -> &[Block] {
    match inst.op.view() {
        OperationRef::ControlFlow(cf) if matches!(cf.control_flow, ControlFlow::Box { .. }) => {
            inst.blocks_view()
        }
        _ => &[],
    }
}

/// Every collect in this scope in circuit order.
pub(crate) fn collectors(dag: &DAGCircuit) -> impl Iterator<Item = NodeIndex> {
    dag.topological_op_nodes(false)
        .filter(|node| as_collect(dag.dag()[*node].unwrap_operation()).is_some())
}

/// The index of the next node with type `NodeType::Operation`, if it exists.
pub(crate) fn next_on_wire(
    dag: &DAGCircuit,
    from: NodeIndex,
    qubit: Qubit,
    direction: Direction,
) -> Option<NodeIndex> {
    let (search, wire) = match direction {
        Direction::Forward => (PetDirection::Outgoing, Wire::Qubit(qubit)),
        Direction::Backward => (PetDirection::Incoming, Wire::Qubit(qubit)),
    };
    let next = dag
        .dag()
        .edges_directed(from, search)
        .find(|edge| *edge.weight() == wire)
        .map(|edge| match direction {
            Direction::Forward => edge.target(),
            Direction::Backward => edge.source(),
        })?;
    matches!(dag.dag()[next], NodeType::Operation(_)).then_some(next)
}

/// The wires an instruction is on.
pub(crate) fn wires_of(dag: &DAGCircuit, node: NodeIndex) -> &[Qubit] {
    dag.qargs_interner()
        .get(dag.dag()[node].unwrap_operation().qubits)
}

/// The node every one of `wires` reaches next travelling `direction`.
///
/// `None` unless all of the wires arrive at the same node.
pub(crate) fn common_next(
    dag: &DAGCircuit,
    from: NodeIndex,
    wires: &[Qubit],
    direction: Direction,
) -> Option<NodeIndex> {
    let mut common: Option<NodeIndex> = None;
    for wire in wires {
        let next = next_on_wire(dag, from, *wire, direction)?;
        match common {
            None => common = Some(next),
            Some(seen) if seen == next => {}
            Some(_) => return None,
        }
    }
    common
}

/// The kind of content at a given position.
///
/// The "easy" and "hard" designations are as defined in
/// <https://arxiv.org/abs/1512.01098>, that is, they mark whether or
/// not an operation is compiled with a random virtual gate.
///
/// Operations that are not obviously one of the other three (like barriers) 
/// should typically be marked as hard because they will not naturally be
/// composable with virtual gates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ContentKind {
    Easy,
    Emit,
    Collect,
    Hard,
}

impl ContentKind {
    /// What kind of content this instruction represents.
    pub(crate) fn of(inst: &PackedInstruction) -> Self {
        if as_emit(inst).is_some() {
            ContentKind::Emit
        } else if as_collect(inst).is_some() {
            ContentKind::Collect
        } else if matches!(inst.op.view(), OperationRef::StandardGate(gate) if gate.num_qubits() == 1)
        {
            ContentKind::Easy
        } else {
            ContentKind::Hard
        }
    }

    /// Whether a dressing could fold this in.
    pub(crate) fn is_absorbable(self) -> bool {
        matches!(self, ContentKind::Easy)
    }
}

/// Iterator of a DAGCircuit along a given wire in the given direction.
pub struct WireContent<'a> {
    dag: &'a DAGCircuit,
    at: NodeIndex,
    wire: Qubit,
    direction: Direction,
}

impl<'a> WireContent<'a> {
    /// The content `wire` meets ahead of the node `from` travelling `direction`.
    pub(crate) fn ahead(
        dag: &'a DAGCircuit,
        from: NodeIndex,
        wire: Qubit,
        direction: Direction,
    ) -> Self {
        WireContent {
            dag,
            at: from,
            wire,
            direction,
        }
    }
}

impl Iterator for WireContent<'_> {
    type Item = ContentKind;

    fn next(&mut self) -> Option<ContentKind> {
        self.at = next_on_wire(self.dag, self.at, self.wire, self.direction)?;
        Some(ContentKind::of(self.dag.dag()[self.at].unwrap_operation()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::randomization::distributions::{Distribution, UniformPauli};
    use crate::randomization::partition::Partition;
    use crate::randomization::synths::RzRx;

    fn emit_instruction(direction: Direction) -> PackedInstruction {
        let factorization = Partition::singletons(0..1).expect("a range of qubits has no repeats");
        let distribution: Arc<dyn Distribution> = Arc::new(
            UniformPauli::new(factorization).expect("uniform Paulis resolve over singletons"),
        );
        PackedInstruction::from_custom_operation(
            Emit::new(direction, distribution, [0], false)
                .expect("the one factor of a one-qubit Pauli"),
            Default::default(),
            Default::default(),
            None,
        )
    }

    fn collect_instruction() -> PackedInstruction {
        PackedInstruction::from_custom_operation(
            Collect::new(
                Arc::new(RzRx),
                Partition::singletons(0..1).expect("a range"),
            )
            .expect("rzrx has a template on one qubit"),
            Default::default(),
            Default::default(),
            None,
        )
    }

    #[test]
    fn test_what_an_instruction_is() {
        for direction in [Direction::Forward, Direction::Backward] {
            assert_eq!(
                ContentKind::of(&emit_instruction(direction)),
                ContentKind::Emit,
                "{direction:?}"
            );
        }
        assert_eq!(
            ContentKind::of(&collect_instruction()),
            ContentKind::Collect
        );
    }
}
