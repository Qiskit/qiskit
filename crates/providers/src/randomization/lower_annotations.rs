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

//! Lower an annotated circuit into emits and collects.

use std::sync::Arc;

use hashbrown::HashSet;
use thiserror::Error;

use qiskit_circuit::annotation::Annotation;
use qiskit_circuit::bit::{ShareableClbit, ShareableQubit};
use qiskit_circuit::dag_circuit::{
    DAGCircuit, DAGCircuitBuilder, DAGError, DuplicateWireError, NodeIndex,
};
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::operations::{
    BoxDuration, ControlFlow, ControlFlowInstruction, ControlFlowView, CustomOperation, Operation,
    OperationRef,
};
use qiskit_circuit::packed_instruction::{PackedInstruction, PackedOperation};
use qiskit_circuit::{Block, BlocksMode, Clbit, Qubit, VarsMode};

use super::Direction;
use super::annotations::{
    Dressing, InjectNoise, InjectionSite, InvalidAnnotationError, RandomizationAnnotations, Twirl,
};
use super::distributions::Distribution;
use super::emissions::{Collect, CollectError, Emit, EmitError};
use super::navigation::ContentKind;
use super::partition::Partition;
use super::synths::{Synth, SynthName, SynthRegistry};

/// Why a circuit could not be lowered.
#[derive(Debug, Error)]
pub enum LowerAnnotationsError {
    #[error("only `box` control flow can be randomized, not `{0}`")]
    UnsupportedControlFlow(String),
    #[error("qubit {0} is out of its bits")]
    QubitOutOfScope(usize),
    #[error("clbit {0} is out of its bits")]
    ClbitOutOfScope(usize),
    #[error("no synth named `{0}` is registered")]
    UnknownSynth(SynthName),

    #[error(transparent)]
    Collect(#[from] CollectError),
    #[error(transparent)]
    Emit(#[from] EmitError),
    #[error(transparent)]
    InvalidAnnotation(#[from] InvalidAnnotationError),
    #[error(transparent)]
    Dag(#[from] DAGError),
    #[error(transparent)]
    DuplicateWire(#[from] DuplicateWireError),
}

pub type Result<T> = std::result::Result<T, LowerAnnotationsError>;

/// Lower an annotated circuit into emits and collects.
pub fn lower_annotations(dag: &DAGCircuit) -> Result<DAGCircuit> {
    let mut out = dag
        .copy_empty_like_with_capacity(dag.num_ops(), 0, VarsMode::Alike, BlocksMode::Drop)
        .into_builder();
    let bits = BitMapping::identity(dag.num_qubits(), dag.num_clbits());
    LowerAnnotations::default().walk(dag, &mut out, &bits)?;
    Ok(out.build())
}

/// Where an emit happens in a box.
///
/// While [`Location::Start`] and [`Location::End`] are self-descriptive, [`Location::Between`]
/// refers to the location between easy and hard content specified by [`classify_body_content`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Location {
    Start,
    Between,
    End,
}

impl Location {
    /// The direction to the nearer collect.
    ///
    /// Emits at [`Location::Start`] or [`Location::End`] are adjacent to the collect in those positions.
    /// Emits at [`Location::Between`] are deemed nearer to the collect that is on the side of the easy content,
    /// hence the [`Dressing`]'s side.
    fn outward(self, dressing: Dressing) -> Direction {
        match (self, dressing) {
            (Location::Start, _) => Direction::Backward,
            (Location::End, _) => Direction::Forward,
            (Location::Between, Dressing::Left) => Direction::Backward,
            (Location::Between, Dressing::Right) => Direction::Forward,
        }
    }
}

/// An operation to insert on the given wires.
pub(crate) struct WiredInstruction<T: CustomOperation> {
    pub(crate) op: T,
    /// The wires to place the operation on as indices into its box's qargs.
    pub(crate) wires: Vec<u32>,
}

/// The parts of a box that lowering reads.
struct BoxedBody<'a> {
    duration: Option<&'a BoxDuration>,
    annotations: &'a [Arc<dyn Annotation>],
    body: &'a DAGCircuit,
}

/// A box's emits ordered by location.
#[derive(Default)]
struct EmitLayout {
    start: Vec<WiredInstruction<Emit>>,
    between: Vec<WiredInstruction<Emit>>,
    end: Vec<WiredInstruction<Emit>>,
}

impl EmitLayout {
    /// Add an emit at `location`, after everything already there.
    fn push(&mut self, location: Location, emit: Emit, wires: Vec<u32>) {
        let run = match location {
            Location::Start => &mut self.start,
            Location::Between => &mut self.between,
            Location::End => &mut self.end,
        };
        run.push(WiredInstruction { op: emit, wires });
    }
}

/// How a scope's bits map into the output being written.
struct BitMapping {
    qubits: Vec<usize>,
    clbits: Vec<usize>,
}

impl BitMapping {
    /// The identity map.
    fn identity(num_qubits: usize, num_clbits: usize) -> Self {
        BitMapping {
            qubits: (0..num_qubits).collect(),
            clbits: (0..num_clbits).collect(),
        }
    }

    /// The map a box's own wires take into the scope around it.
    fn within(qargs: &[Qubit], cargs: &[Clbit]) -> Self {
        BitMapping {
            qubits: qargs.iter().map(|qubit| qubit.index()).collect(),
            clbits: cargs.iter().map(|clbit| clbit.index()).collect(),
        }
    }

    fn out_qubits(&self, locals: &[Qubit]) -> Result<Vec<Qubit>> {
        locals
            .iter()
            .map(|q| {
                self.qubits
                    .get(q.index())
                    .map(|&i| Qubit(i as u32))
                    .ok_or(LowerAnnotationsError::QubitOutOfScope(q.index()))
            })
            .collect()
    }

    fn out_clbits(&self, locals: &[Clbit]) -> Result<Vec<Clbit>> {
        locals
            .iter()
            .map(|c| {
                self.clbits
                    .get(c.index())
                    .map(|&i| Clbit(i as u32))
                    .ok_or(LowerAnnotationsError::ClbitOutOfScope(c.index()))
            })
            .collect()
    }
}

/// State carried while lowering annotations into emits and collects.
#[derive(Default)]
struct LowerAnnotations {
    synths: SynthRegistry,
}

impl LowerAnnotations {
    /// Lower every operation in `dag` into `out`.
    fn walk(
        &mut self,
        dag: &DAGCircuit,
        out: &mut DAGCircuitBuilder,
        bits: &BitMapping,
    ) -> Result<()> {
        self.walk_nodes(dag, dag.topological_op_nodes(false), out, bits)
    }

    /// Lower `nodes` of `dag` into `out`, lowering an annotated box in place.
    fn walk_nodes(
        &mut self,
        dag: &DAGCircuit,
        nodes: impl IntoIterator<Item = NodeIndex>,
        out: &mut DAGCircuitBuilder,
        bits: &BitMapping,
    ) -> Result<()> {
        for node in nodes {
            let inst = dag.dag()[node].unwrap_operation();
            match inst.op.view() {
                OperationRef::ControlFlow(_) => {
                    let Some(ControlFlowView::Box {
                        duration,
                        annotations,
                        body,
                    }) = dag.try_view_control_flow(inst)
                    else {
                        return Err(LowerAnnotationsError::UnsupportedControlFlow(
                            inst.op.view().name().to_string(),
                        ));
                    };
                    let boxed = BoxedBody {
                        duration,
                        annotations,
                        body,
                    };
                    self.walk_box(dag, inst, boxed, out, bits)?
                }
                _ => copy_instruction(dag, inst, out, bits)?,
            }
        }
        Ok(())
    }

    /// Lower an annotated box.
    ///
    /// If the box includes a duration or foreign annotations, the hard content
    /// is left intact as a [`KeptBoxMetadata`] with the duration or foreign annotations.
    fn walk_box(
        &mut self,
        dag: &DAGCircuit,
        inst: &PackedInstruction,
        boxed: BoxedBody,
        out: &mut DAGCircuitBuilder,
        bits: &BitMapping,
    ) -> Result<()> {
        let BoxedBody {
            duration,
            annotations,
            body,
        } = boxed;
        let randomization = RandomizationAnnotations::new(annotations)?;
        let out_qargs = bits.out_qubits(dag.qargs_interner().get(inst.qubits))?;
        let out_cargs = bits.out_clbits(dag.cargs_interner().get(inst.clbits))?;
        let mut kept = KeptBoxMetadata::declared(
            randomization.foreign,
            duration.cloned(),
            &out_qargs,
            &out_cargs,
        );
        let inner = BitMapping::within(&out_qargs, &out_cargs);

        let Some(twirl) = randomization.twirl else {
            // No twirl so we inline the box if there's no foreign annotations or duration, or add the kept box.
            let Some(kept) = kept else {
                return self.walk(body, out, &inner);
            };
            let whole: Vec<NodeIndex> = body.topological_op_nodes(false).collect();
            let content = self.boxed_content(body, &whole, &kept)?;
            return append_box(
                out,
                content,
                kept.annotations,
                kept.duration,
                kept.qargs,
                kept.cargs,
            );
        };

        let synth = self
            .synths
            .get_shared(&twirl.decomposition)
            .ok_or_else(|| LowerAnnotationsError::UnknownSynth(twirl.decomposition.clone()))?;
        let span = Partition::singletons(0..out_qargs.len() as u32)
            .expect("a range of qubits has no repeats");
        let EmitLayout {
            start,
            between,
            end,
        } = build_emits(twirl, randomization.inject_noise, &span)?;
        let [first, second] = classify_body_content(body, twirl.dressing);

        append_wired(out, collect_wires(&span, &synth)?, &out_qargs)?;
        append_wired(out, start, &out_qargs)?;
        self.write_content(body, &first, out, &inner, &mut kept)?;
        append_wired(out, between, &out_qargs)?;
        self.write_content(body, &second, out, &inner, &mut kept)?;
        append_wired(out, end, &out_qargs)?;
        append_wired(out, collect_wires(&span, &synth)?, &out_qargs)?;
        Ok(())
    }

    /// Write the [`Content`] of a box per [`classify_body_content`].
    fn write_content(
        &mut self,
        body: &DAGCircuit,
        content: &Content,
        out: &mut DAGCircuitBuilder,
        inner: &BitMapping,
        kept: &mut Option<KeptBoxMetadata>,
    ) -> Result<()> {
        if let Content::Hard(nodes) = content
            && let Some(kept) = kept.take()
        {
            let boxed = self.boxed_content(body, nodes, &kept)?;
            return append_box(
                out,
                boxed,
                kept.annotations,
                kept.duration,
                kept.qargs,
                kept.cargs,
            );
        }
        self.walk_nodes(body, content.nodes().iter().copied(), out, inner)
    }

    /// Copy some of a body's nodes into a fresh body.
    fn boxed_content(
        &mut self,
        body: &DAGCircuit,
        nodes: &[NodeIndex],
        kept: &KeptBoxMetadata,
    ) -> Result<DAGCircuit> {
        let (num_qubits, num_clbits) = (kept.qargs.len(), kept.cargs.len());
        let within = BitMapping::identity(num_qubits, num_clbits);
        let mut builder = new_dag_body(num_qubits, num_clbits, nodes.len())?.into_builder();
        self.walk_nodes(body, nodes.iter().copied(), &mut builder, &within)?;
        Ok(builder.build())
    }
}

/// Turn a box's annotations into the emits they declare at their corresponding locations.
fn build_emits(
    twirl: &Twirl,
    injection: Option<&InjectNoise>,
    span: &Partition<u32>,
) -> Result<EmitLayout> {
    let mut layout = EmitLayout::default();
    if let Some(injection) = injection {
        noise_emits(injection, twirl.dressing, span, &mut layout)?;
    }
    twirl_emits(twirl, span, &mut layout)?;
    Ok(layout)
}

/// The emits corresponding to a twirl.
fn twirl_emits(twirl: &Twirl, span: &Partition<u32>, layout: &mut EmitLayout) -> Result<()> {
    let distribution = twirl
        .distribution
        .resolve(span.clone())
        .expect("a kind resolves over one factor per qubit");
    let location = Location::Between;
    let outward = location.outward(twirl.dressing);

    let (near, wires) = place_whole_sample(&distribution, outward, false)?;
    layout.push(location, near, wires);
    let (far, wires) = place_whole_sample(&distribution, outward.reverse(), true)?;
    layout.push(location, far, wires);
    Ok(())
}

/// The emit corresponding to noise injection.
fn noise_emits(
    injection: &InjectNoise,
    dressing: Dressing,
    span: &Partition<u32>,
    layout: &mut EmitLayout,
) -> Result<()> {
    // A site names a side of the hard content. `Between` is the point itself and the
    // other two are a box end beyond the content, which is the side the dressing decides.
    let location = match (injection.site, dressing) {
        (InjectionSite::Between, _) => Location::Between,
        (InjectionSite::Before, Dressing::Left) => Location::Between,
        (InjectionSite::Before, Dressing::Right) => Location::Start,
        (InjectionSite::After, Dressing::Left) => Location::End,
        (InjectionSite::After, Dressing::Right) => Location::Between,
    };
    let distribution = injection
        .resolve(span.clone())
        .expect("a noise map resolves over one factor per qubit");
    let (emit, wires) = place_whole_sample(&distribution, location.outward(dressing), false)?;
    layout.push(location, emit, wires);
    Ok(())
}

/// An emit placing every factor of a sample.
fn place_whole_sample(
    distribution: &Arc<dyn Distribution>,
    direction: Direction,
    adjoint: bool,
) -> Result<(Emit, Vec<u32>)> {
    let factors: Vec<u32> = (0..distribution.num_factors() as u32).collect();
    let wires = emit_wires(distribution, &factors);
    let emit = Emit::new(direction, Arc::clone(distribution), factors, adjoint)?;
    Ok((emit, wires))
}

/// The box wires an emit's qargs are placed on for `factors` of `distribution`.
///
/// The factorization read in `factors` order, which may permute the qubits.
fn emit_wires(distribution: &Arc<dyn Distribution>, factors: &[u32]) -> Vec<u32> {
    factors
        .iter()
        .flat_map(|&factor| {
            distribution
                .factor_qubits(factor)
                .expect("an emit places factors its distribution has")
                .iter()
                .copied()
        })
        .collect()
}

/// The collect on either side of a box.
fn collect_wires(
    span: &Partition<u32>,
    synth: &Arc<dyn Synth>,
) -> Result<Vec<WiredInstruction<Collect>>> {
    Ok(vec![WiredInstruction {
        op: Collect::new(Arc::clone(synth), span.clone())?,
        wires: span.elements().to_vec(),
    }])
}

/// The content of a randomization box divided into easy and hard parts.
///
/// See [`ContentKind`]for the distinction.
enum Content {
    /// What a dressing can fold in.
    Easy(Vec<NodeIndex>),
    /// What stays where it is.
    Hard(Vec<NodeIndex>),
}

impl Content {
    /// The nodes of this part in the order they are written.
    fn nodes(&self) -> &[NodeIndex] {
        match self {
            Content::Easy(nodes) | Content::Hard(nodes) => nodes,
        }
    }
}

/// Return the content of a box classified into easy and hard content, as described by [`ContentKind`].
///
/// From the `dressing` edge of the box, this function walks `body`, marking all the gates that are absorbable
/// into the dressing on each qubit as easy until it encounters an unabsorable gate. It then marks that and the rest
/// of body's gates as hard. The return is ordered temporally as it appears in the box, that is, for [`Dressing::Left`],
/// [`Content::Easy`] then [`Content::Hard`], and the opposite for [`Dressing::Right`].
fn classify_body_content(body: &DAGCircuit, dressing: Dressing) -> [Content; 2] {
    let right = matches!(dressing, Dressing::Right);
    let mut order: Vec<NodeIndex> = body.topological_op_nodes(false).collect();
    if right {
        order.reverse();
    }

    let mut poisoned: HashSet<usize> = HashSet::new();
    let mut easy_nodes = Vec::new();
    let mut hard_nodes = Vec::new();
    for node in order {
        let inst = body.dag()[node].unwrap_operation();
        let qargs = body.qargs_interner().get(inst.qubits);
        let absorbable =
            ContentKind::of(inst).is_absorbable() && !poisoned.contains(&qargs[0].index());
        if absorbable {
            easy_nodes.push(node);
        } else {
            poisoned.extend(qargs.iter().map(|q| q.index()));
            hard_nodes.push(node);
        }
    }
    if right {
        easy_nodes.reverse();
        hard_nodes.reverse();
        return [Content::Hard(hard_nodes), Content::Easy(easy_nodes)];
    }
    [Content::Easy(easy_nodes), Content::Hard(hard_nodes)]
}

/// The metadata of a box after removing its randomization annotations.
struct KeptBoxMetadata<'a> {
    annotations: Vec<Arc<dyn Annotation>>,
    duration: Option<BoxDuration>,
    /// The wires the user wrote the box on.
    qargs: &'a [Qubit],
    cargs: &'a [Clbit],
}

impl<'a> KeptBoxMetadata<'a> {
    /// The metadata to keep, or `None` if the box carries nothing that needs a box.
    fn declared(
        annotations: Vec<Arc<dyn Annotation>>,
        duration: Option<BoxDuration>,
        qargs: &'a [Qubit],
        cargs: &'a [Clbit],
    ) -> Option<Self> {
        let needed = !annotations.is_empty() || duration.is_some();
        needed.then(|| KeptBoxMetadata {
            annotations,
            duration,
            qargs,
            cargs,
        })
    }
}

/// Create an empty body with the given dimensions and anonymous wires.
fn new_dag_body(num_qubits: usize, num_clbits: usize, capacity: usize) -> Result<DAGCircuit> {
    let mut body =
        DAGCircuit::with_capacity(num_qubits, num_clbits, None, Some(capacity), None, None);
    for _ in 0..num_qubits {
        body.add_qubit_unchecked(ShareableQubit::new_anonymous())?;
    }
    for _ in 0..num_clbits {
        body.add_clbit_unchecked(ShareableClbit::new_anonymous())?;
    }
    Ok(body)
}

/// Append an operation to the back of a DAG under construction.
fn append_to(
    out: &mut DAGCircuitBuilder,
    op: PackedOperation,
    params: Option<Parameters<Block>>,
    qargs: &[Qubit],
    cargs: &[Clbit],
) -> Result<()> {
    out.apply_operation_back(
        op,
        qargs,
        cargs,
        params,
        None,
        #[cfg(feature = "cache_pygates")]
        None,
    )?;
    Ok(())
}

/// Copy an instruction verbatim into `out` and remap its bits through `bits`.
fn copy_instruction(
    dag: &DAGCircuit,
    inst: &PackedInstruction,
    out: &mut DAGCircuitBuilder,
    bits: &BitMapping,
) -> Result<()> {
    let qargs = bits.out_qubits(dag.qargs_interner().get(inst.qubits))?;
    let cargs = bits.out_clbits(dag.cargs_interner().get(inst.clbits))?;
    let own = inst.params_view();
    let params = (!own.is_empty()).then(|| Parameters::Params(own.iter().cloned().collect()));
    append_to(out, inst.op.clone(), params, &qargs, &cargs)
}

/// Append operations in the order given, each onto its own box wires.
fn append_wired<T: CustomOperation>(
    out: &mut DAGCircuitBuilder,
    wired: Vec<WiredInstruction<T>>,
    qargs: &[Qubit],
) -> Result<()> {
    for WiredInstruction { op, wires } in wired {
        let on: Vec<Qubit> = wires.iter().map(|wire| qargs[*wire as usize]).collect();
        let op = PackedOperation::from_custom_operation(Box::new(op));
        append_to(out, op, None, &on, &[])?;
    }
    Ok(())
}

/// Append a `box` with this body and these annotations.
fn append_box(
    out: &mut DAGCircuitBuilder,
    body: DAGCircuit,
    annotations: Vec<Arc<dyn Annotation>>,
    duration: Option<BoxDuration>,
    qargs: &[Qubit],
    cargs: &[Clbit],
) -> Result<()> {
    let op = PackedOperation::from_control_flow(Box::new(ControlFlowInstruction {
        control_flow: ControlFlow::Box {
            duration,
            annotations,
        },
        num_qubits: qargs.len() as u32,
        num_clbits: cargs.len() as u32,
    }));
    let block = out.add_block(body);
    append_to(out, op, Some(Parameters::Blocks(vec![block])), qargs, cargs)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use qiskit_circuit::bit::QuantumRegister;
    use qiskit_circuit::operations::StandardGate;

    use crate::program::{FunctionError, ProgramFunction};
    use crate::randomization::distributions::{DistributionKind, Noise};
    use crate::randomization::navigation::as_emit;
    use crate::randomization::virtual_type::VirtualType;
    use crate::tensor::{Dim, PrngKind};

    /// A distribution whose factorization the caller hands it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Given {
        factorization: Partition<u32>,
    }

    impl Given {
        fn new(parts: impl IntoIterator<Item = Vec<u32>>) -> Self {
            Given {
                factorization: Partition::new(parts).expect("a partition the test means"),
            }
        }
    }

    impl Distribution for Given {
        fn virtual_type(&self) -> VirtualType {
            VirtualType::Pauli
        }

        fn factorization(&self) -> &Partition<u32> {
            &self.factorization
        }

        fn program_function(
            &self,
            _kind: PrngKind,
            _leading: &[Dim],
        ) -> std::result::Result<ProgramFunction, FunctionError> {
            unimplemented!("a given factorization is for reading rather than sampling")
        }
    }

    pub(crate) fn circuit(width: u32, fill: impl FnOnce(&mut DAGCircuitBuilder)) -> DAGCircuit {
        let mut dag = DAGCircuit::new();
        dag.add_qreg(QuantumRegister::new_owning("q", width))
            .expect("a fresh register");
        let mut builder = dag.into_builder();
        fill(&mut builder);
        builder.build()
    }

    pub(crate) fn entangler(builder: &mut DAGCircuitBuilder, control: u32, target: u32) {
        builder
            .apply_operation_back(
                PackedOperation::from_standard_gate(StandardGate::CX),
                &[Qubit(control), Qubit(target)],
                &[],
                None,
                None,
                #[cfg(feature = "cache_pygates")]
                None,
            )
            .expect("an entangler on qubits the circuit has");
    }

    pub(crate) fn gate(builder: &mut DAGCircuitBuilder, gate: StandardGate, qubit: u32) {
        builder
            .apply_operation_back(
                PackedOperation::from_standard_gate(gate),
                &[Qubit(qubit)],
                &[],
                None,
                None,
                #[cfg(feature = "cache_pygates")]
                None,
            )
            .expect("a gate on a qubit the circuit has");
    }

    pub(crate) fn annotated_box(
        builder: &mut DAGCircuitBuilder,
        qubits: &[u32],
        annotations: Vec<Arc<dyn Annotation>>,
        body: DAGCircuit,
    ) {
        let qargs: Vec<Qubit> = qubits.iter().copied().map(Qubit).collect();
        append_box(builder, body, annotations, None, &qargs, &[]).expect("a box on real wires");
    }

    pub(crate) fn twirl(distribution: DistributionKind, dressing: Dressing) -> Arc<dyn Annotation> {
        Arc::new(Twirl {
            distribution,
            dressing,
            decomposition: SynthName::new("rzrx"),
        })
    }

    pub(crate) fn noise(reference: &str, site: InjectionSite) -> Arc<dyn Annotation> {
        Arc::new(InjectNoise {
            reference: reference.to_string(),
            modifier: None,
            site,
        })
    }

    #[derive(Debug, Clone, PartialEq)]
    struct Foreign;

    impl Annotation for Foreign {
        fn namespace(&self) -> &str {
            "someone.else"
        }
    }

    pub(crate) fn foreign() -> Arc<dyn Annotation> {
        Arc::new(Foreign)
    }

    fn name(inst: &PackedInstruction) -> String {
        inst.op.view().name().to_string()
    }

    fn ops_in_order(dag: &DAGCircuit) -> Vec<&PackedInstruction> {
        dag.topological_op_nodes(false)
            .map(|node| dag.dag()[node].unwrap_operation())
            .collect()
    }

    fn on_wire(dag: &DAGCircuit, wire: Qubit) -> Vec<&PackedInstruction> {
        ops_in_order(dag)
            .into_iter()
            .filter(|inst| dag.qargs_interner().get(inst.qubits).contains(&wire))
            .collect()
    }

    fn names_on_wire(dag: &DAGCircuit, wire: Qubit) -> Vec<String> {
        on_wire(dag, wire).into_iter().map(name).collect()
    }

    fn shape(dag: &DAGCircuit) -> Vec<(String, Vec<u32>)> {
        let mut out = Vec::new();
        for inst in ops_in_order(dag) {
            let qubits: Vec<u32> = dag
                .qargs_interner()
                .get(inst.qubits)
                .iter()
                .map(|qubit| qubit.0)
                .collect();
            out.push((name(inst), qubits));
            if let [block] = inst.blocks_view() {
                out.extend(shape(&dag.blocks()[*block]));
            }
        }
        out
    }

    fn wired_of<T: CustomOperation + Clone>(dag: &DAGCircuit) -> Vec<WiredInstruction<T>> {
        let mut out = Vec::new();
        for inst in ops_in_order(dag) {
            if let OperationRef::CustomOperation(op) = inst.op.view()
                && let Some(found) = op.downcast_ref::<T>()
            {
                out.push(WiredInstruction {
                    op: found.clone(),
                    wires: dag
                        .qargs_interner()
                        .get(inst.qubits)
                        .iter()
                        .map(|qubit| qubit.0)
                        .collect(),
                });
            }
            if let [block] = inst.blocks_view() {
                out.extend(wired_of(&dag.blocks()[*block]));
            }
        }
        out
    }

    fn emits(dag: &DAGCircuit) -> Vec<WiredInstruction<Emit>> {
        wired_of(dag)
    }

    fn collects(dag: &DAGCircuit) -> Vec<WiredInstruction<Collect>> {
        wired_of(dag)
    }

    fn injections(dag: &DAGCircuit) -> Vec<WiredInstruction<Emit>> {
        emits(dag)
            .into_iter()
            .filter(|wired| wired.op.distribution.downcast_ref::<Noise>().is_some())
            .collect()
    }

    fn twirl_halves(dag: &DAGCircuit) -> Vec<WiredInstruction<Emit>> {
        emits(dag)
            .into_iter()
            .filter(|wired| wired.op.distribution.downcast_ref::<Noise>().is_none())
            .collect()
    }

    #[test]
    fn test_a_twirled_box_gets_collects_and_a_pair() {
        let body = circuit(1, |b| gate(b, StandardGate::H, 0));
        let lowered = lower_annotations(&circuit(1, |b| {
            annotated_box(
                b,
                &[0],
                vec![twirl(DistributionKind::UniformPauli, Dressing::Left)],
                body,
            )
        }))
        .expect("a twirled box lowers");

        assert_eq!(collects(&lowered).len(), 2, "one collect on each side");
        let pair = emits(&lowered);
        assert_eq!(pair.len(), 2, "a twirl is one pair");
        assert!(
            pair[0].op.same_sample(&pair[1].op),
            "one sample, two halves"
        );
        assert_ne!(pair[0].op.adjoint, pair[1].op.adjoint);
        assert_ne!(pair[0].op.direction, pair[1].op.direction);
    }

    #[test]
    fn test_the_two_collects_of_a_box_share_one_synthesizer_but_gather_separately() {
        let lowered = lower_annotations(&circuit(2, |b| {
            annotated_box(
                b,
                &[0, 1],
                vec![twirl(DistributionKind::UniformPauli, Dressing::Left)],
                circuit(2, |b| entangler(b, 0, 1)),
            )
        }))
        .expect("a twirled box lowers");

        let pair = collects(&lowered);
        assert_eq!(pair.len(), 2);
        assert!(
            Arc::ptr_eq(&pair[0].op.synth, &pair[1].op.synth),
            "one synthesizer resolved once for the box"
        );
        assert_eq!(pair[0].wires, vec![0, 1]);
        assert_eq!(pair[1].wires, vec![0, 1]);
        assert!(pair[0].op.is_empty() && pair[1].op.is_empty());
    }

    #[test]
    #[ignore = "no correlated distribution is resolvable yet, so nothing factorizes into anything but singletons; revive with DistributionKind::UniformLocalC1"]
    fn test_a_correlated_distribution_is_placed_one_factor_at_a_time() {
        unimplemented!("revive with a correlated DistributionKind");
    }

    #[test]
    fn test_an_injection_is_one_emit_placing_every_factor_of_one_map() {
        let lowered = lower_annotations(&circuit(3, |b| {
            annotated_box(
                b,
                &[0, 1, 2],
                vec![
                    twirl(DistributionKind::UniformPauli, Dressing::Left),
                    noise("layer_1", InjectionSite::Before),
                ],
                circuit(3, |_| {}),
            )
        }))
        .expect("noise beside a twirl lowers");

        let injected = injections(&lowered);
        assert_eq!(injected.len(), 1, "one sample, however wide the map");
        let emit = &injected[0].op;
        assert_eq!(emit.factors(), [0, 1, 2], "one factor per qubit of the box");
        assert_eq!(emit.distribution.num_factors(), 3);
        assert_eq!(injected[0].wires, vec![0, 1, 2]);
        let map = emit
            .distribution
            .downcast_ref::<Noise>()
            .expect("a noise map");
        assert_eq!(&*map.reference, "layer_1");
    }

    #[test]
    fn test_an_injection_without_a_twirl_is_refused() {
        let error = lower_annotations(&circuit(1, |b| {
            annotated_box(
                b,
                &[0],
                vec![noise("layer_1", InjectionSite::Before)],
                circuit(1, |_| {}),
            )
        }))
        .expect_err("an injection has no collect to resolve at without a twirl");
        assert!(matches!(
            error,
            LowerAnnotationsError::InvalidAnnotation(InvalidAnnotationError::InjectionWithoutTwirl)
        ));
    }

    #[test]
    fn test_an_injection_sits_where_its_site_says_and_faces_away_from_the_content() {
        for (site, outward) in [
            (InjectionSite::Before, Direction::Backward),
            (InjectionSite::After, Direction::Forward),
        ] {
            let lowered = lower_annotations(&circuit(1, |b| {
                annotated_box(
                    b,
                    &[0],
                    vec![
                        twirl(DistributionKind::UniformPauli, Dressing::Left),
                        noise("layer_1", site),
                    ],
                    circuit(1, |b| gate(b, StandardGate::H, 0)),
                )
            }))
            .expect("a noise injection lowers");

            let injected = injections(&lowered);
            assert_eq!(injected.len(), 1, "{site:?}");
            assert_eq!(injected[0].op.direction, outward, "{site:?}");
            assert!(!injected[0].op.adjoint, "an injection is never undone");
        }
    }

    #[test]
    fn test_a_boxs_emits_sit_together_at_the_twirl_point() {
        let lowered = lower_annotations(&circuit(2, |b| {
            annotated_box(
                b,
                &[0, 1],
                vec![
                    twirl(DistributionKind::UniformPauli, Dressing::Left),
                    noise("layer_1", InjectionSite::Before),
                ],
                circuit(2, |b| entangler(b, 0, 1)),
            )
        }))
        .expect("a twirled box with an injection lowers");

        let names: Vec<String> = ops_in_order(&lowered)
            .into_iter()
            .map(name)
            .filter(|name| name != "collect")
            .collect();

        let hard = names
            .iter()
            .position(|name| name == "cx")
            .expect("the entangler stays hard");
        assert!(
            names[..hard].iter().all(|name| name == "emit"),
            "every emit is at the twirl point: {names:?}"
        );
        assert_eq!(hard, names.len() - 1, "and the content follows them all");
        assert_eq!(hard, 3, "a twirl's pair and one noise emit");

        assert_eq!(
            injections(&lowered).len(),
            1,
            "one noise emit over the box rather than one per wire"
        );
        let twirls = twirl_halves(&lowered);
        assert_eq!(
            twirls.len(),
            2,
            "one pair over the whole box rather than one per wire"
        );
        assert!(twirls[0].op.same_sample(&twirls[1].op), "of one sample");
        assert_ne!(twirls[0].op.adjoint, twirls[1].op.adjoint);
        assert_eq!(twirls[0].op.direction, twirls[1].op.direction.reverse());
        for half in &twirls {
            assert_eq!(half.op.factors(), [0, 1], "each placing every factor");
        }
    }

    #[test]
    fn test_the_absorbable_run_sits_on_the_dressing_side_of_the_twirl_point() {
        for (dressing, body, expected) in [
            (
                Dressing::Left,
                circuit(2, |b| {
                    gate(b, StandardGate::H, 0);
                    entangler(b, 0, 1);
                }),
                vec!["h", "emit", "emit", "cx"],
            ),
            (
                Dressing::Right,
                circuit(2, |b| {
                    entangler(b, 0, 1);
                    gate(b, StandardGate::H, 0);
                }),
                vec!["cx", "emit", "emit", "h"],
            ),
        ] {
            let lowered = lower_annotations(&circuit(2, |b| {
                annotated_box(
                    b,
                    &[0, 1],
                    vec![twirl(DistributionKind::UniformPauli, dressing)],
                    body,
                )
            }))
            .expect("a twirled box lowers");

            let on_one_wire: Vec<String> = names_on_wire(&lowered, Qubit(0))
                .into_iter()
                .filter(|name| name != "collect")
                .collect();
            assert_eq!(on_one_wire, expected, "{dressing:?}");
        }
    }

    #[test]
    fn test_a_twirls_near_half_is_written_before_its_far_half() {
        for (dressing, outward) in [
            (Dressing::Left, Direction::Backward),
            (Dressing::Right, Direction::Forward),
        ] {
            let lowered = lower_annotations(&circuit(2, |b| {
                annotated_box(
                    b,
                    &[0, 1],
                    vec![twirl(DistributionKind::UniformPauli, dressing)],
                    circuit(2, |b| entangler(b, 0, 1)),
                )
            }))
            .expect("a twirled box lowers");

            for wire in [Qubit(0), Qubit(1)] {
                let on_one_wire = on_wire(&lowered, wire);
                let collects: Vec<usize> = on_one_wire
                    .iter()
                    .enumerate()
                    .filter(|(_, inst)| name(inst) == "collect")
                    .map(|(at, _)| at)
                    .collect();
                assert_eq!(
                    collects,
                    vec![0, on_one_wire.len() - 1],
                    "a collect on each side: {dressing:?} {wire:?}"
                );

                let halves: Vec<(bool, Direction)> = on_one_wire
                    .iter()
                    .filter_map(|inst| as_emit(inst))
                    .map(|emit| (emit.adjoint, emit.direction))
                    .collect();
                assert_eq!(
                    halves,
                    [(false, outward), (true, outward.reverse())],
                    "the near half first heading out, then the far half heading in: \
                     {dressing:?} {wire:?}"
                );
            }
        }
    }

    #[test]
    fn test_a_box_declaring_nothing_is_dissolved() {
        let body = circuit(1, |b| gate(b, StandardGate::H, 0));
        let lowered = lower_annotations(&circuit(1, |b| annotated_box(b, &[0], Vec::new(), body)))
            .expect("an unannotated box lowers");
        assert_eq!(shape(&lowered), vec![("h".to_string(), vec![0])]);
        assert!(emits(&lowered).is_empty() && collects(&lowered).is_empty());
    }

    #[test]
    fn test_emit_wires_follow_a_permuting_factorization_rather_than_assuming_ascending_wires() {
        let permuting: Arc<dyn Distribution> = Arc::new(Given::new([vec![2], vec![0], vec![1]]));
        assert_eq!(emit_wires(&permuting, &[0, 1, 2]), vec![2, 0, 1]);
        assert_eq!(
            emit_wires(&permuting, &[1, 0]),
            vec![0, 2],
            "the wires follow the factors in the order the emit places them"
        );
    }

    #[test]
    fn test_emit_wires_follow_a_factorization_covering_fewer_qubits_than_it_spans() {
        let partial: Arc<dyn Distribution> = Arc::new(Given::new([vec![3, 1], vec![0]]));
        assert_eq!(
            partial.num_qubits(),
            3,
            "three of the four it reaches across"
        );
        assert_eq!(emit_wires(&partial, &[0]), vec![3, 1]);
        assert_eq!(emit_wires(&partial, &[0, 1]), vec![3, 1, 0]);
    }

    #[test]
    fn test_a_box_we_do_not_randomize_is_kept_with_its_body_copied() {
        let inner = circuit(1, |b| gate(b, StandardGate::H, 0));
        let body = circuit(1, |b| {
            gate(b, StandardGate::S, 0);
            annotated_box(
                b,
                &[0],
                vec![twirl(DistributionKind::UniformPauli, Dressing::Left)],
                inner,
            );
            gate(b, StandardGate::T, 0);
        });
        let lowered = lower_annotations(&circuit(1, |b| {
            annotated_box(b, &[0], vec![foreign()], body)
        }))
        .expect("a box with a foreign annotation lowers");

        assert_eq!(
            shape(&lowered),
            vec![
                ("box".to_string(), vec![0]),
                ("s".to_string(), vec![0]),
                ("collect".to_string(), vec![0]),
                ("h".to_string(), vec![0]),
                ("emit".to_string(), vec![0]),
                ("emit".to_string(), vec![0]),
                ("collect".to_string(), vec![0]),
                ("t".to_string(), vec![0]),
            ]
        );
        assert_eq!(emits(&lowered).len(), 2);
        assert_eq!(collects(&lowered).len(), 2);
    }

    #[test]
    fn test_a_box_we_keep_gets_the_hard_content_and_nothing_else() {
        let lowered = lower_annotations(&circuit(2, |b| {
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
            )
        }))
        .expect("a twirled box with a foreign annotation lowers");

        assert_eq!(
            names_on_wire(&lowered, Qubit(0)),
            ["collect", "h", "emit", "emit", "box", "collect"],
            "the box holds the hard content and sits inside the collects"
        );

        let body = ops_in_order(&lowered)
            .into_iter()
            .find_map(|inst| match inst.blocks_view() {
                [block] => Some(&lowered.blocks()[*block]),
                _ => None,
            })
            .expect("the box survived");
        assert_eq!(
            ops_in_order(body).into_iter().map(name).collect::<Vec<_>>(),
            ["cx"],
            "and holds only what cannot move"
        );
        assert_eq!(
            body.num_qubits(),
            2,
            "at the width the user wrote it, not the width of its content"
        );
    }

    #[test]
    fn test_control_flow_that_is_not_a_box_is_refused() {
        let dag = circuit(1, |builder| {
            builder
                .apply_operation_back(
                    PackedOperation::from_control_flow(Box::new(ControlFlowInstruction {
                        control_flow: ControlFlow::BreakLoop,
                        num_qubits: 1,
                        num_clbits: 0,
                    })),
                    &[Qubit(0)],
                    &[],
                    None,
                    None,
                    #[cfg(feature = "cache_pygates")]
                    None,
                )
                .expect("a break on a real wire");
        });
        let error = lower_annotations(&dag).expect_err("only a box can be randomized");
        assert!(matches!(
            error,
            LowerAnnotationsError::UnsupportedControlFlow(_)
        ));
    }

    #[test]
    fn test_a_twirl_naming_a_synth_the_registry_does_not_have_is_refused() {
        let unknown = SynthName::new("not_a_synth");
        let annotation: Arc<dyn Annotation> = Arc::new(Twirl {
            distribution: DistributionKind::UniformPauli,
            dressing: Dressing::Left,
            decomposition: unknown.clone(),
        });
        let error = lower_annotations(&circuit(1, |b| {
            annotated_box(b, &[0], vec![annotation], circuit(1, |_| {}))
        }))
        .expect_err("a synth has to be registered to be resolved");
        assert!(matches!(error, LowerAnnotationsError::UnknownSynth(name) if name == unknown));
    }
}
