# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Resynthesize pairs of two-qubit blocks separated by other gates.

Unlike adjacent-block consolidation, this pass resynthesizes blocks ``B`` and ``P`` on wires
``(a, b)`` across a gap of other gates.  A helper gate ``g`` is its own inverse, so in circuit
order::

    B; gap; P    ==    (B; g); gap; (g'; P)        where  g' = gap g gap^-1

``g`` is one of nine gates: "apply ``q`` to wire ``b`` where ``p`` on wire ``a`` is -1", for
``p`` and ``q`` in X, Y, Z (CZ is ``Z, Z``; CX is ``Z, X``).  Pushing ``g`` through the gap is
done one wire at a time: ``p`` is conjugated by each gap block on wire ``a`` and must come out
as an operator on wire ``a`` alone.  The phase-sensitive infidelity estimate ``_infidelity``
compares "``p``, then the block" with "the block, then what came out", with a threshold of
``_INFIDELITY_TOL`` per push.  Likewise ``q`` on wire ``b``.  Errors can accumulate along a gap.
``g'`` is the same construction from the two operators that come out, which need not be Paulis.

A block is a run of ``DAGCircuit.collect_2q_runs`` whose gates supply matrices and are standard
gates or ``UnitaryGate`` instructions. Anything else on a wire stops every push that reaches it.
A pair is two consecutive blocks on the same two wires with at most ``_MAX_GAP`` other blocks
between them on each wire.  A block's matrix is the product of its gates.  ``ConsolidateBlocks``
computes it on a copy of the circuit where the copy's blocks can be matched to the runs, and
``_product`` computes it elsewhere.  Blocks hold the ids of their nodes rather than the nodes:
on circuits with millions of gates, holding every node as a Python object costs gigabytes.

A block costs the CX count of its ``TwoQubitBasisDecomposer`` synthesis.  A pair is rewritten
when its cheapest candidate lowers that cost, all four matrices are unitary, and their
syntheses reproduce them within the same phase-sensitive threshold.  Synthesis can
round a matrix to a cheaper one and underestimate its cost.  A candidate is synthesized only if
``_bound``, a lower bound on its cost that is several times as fast as a synthesis, leaves it
room to cost less.  Sweeps over the pairs repeat until none improves; each rewrite lowers the
total CX count, so they end.  A sweep tries only the pairs that a rewrite may have affected.

Changed blocks are written with the configured ``approximation_degree``, as ``UnitarySynthesis``
does. Single-qubit cleanup follows when its runs all supply matrices. Without a target or basis
gates the changed blocks stay ``UnitaryGate`` instructions. A circuit without a rewrite is returned
unchanged.
"""

from __future__ import annotations

import copy
from array import array
from collections import defaultdict

import numpy as np

from qiskit._accelerate.consolidate_blocks import consolidate_blocks
from qiskit._accelerate.two_qubit_decompose import two_qubit_local_invariants
from qiskit._accelerate.unitary_synthesis import synthesize_unitary_matrix
from qiskit.circuit.library import UnitaryGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.predicates import ATOL_DEFAULT
from qiskit.synthesis.two_qubit.two_qubit_decompose import two_qubit_cnot_decompose
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.passes import Optimize1qGatesDecomposition
from qiskit.transpiler.target import Target

# The largest ``_infidelity`` treated as round-off: the infidelity floor of
# RemoveIdentityEquivalent, ConsolidateBlocks and the commutation checker.
_INFIDELITY_TOL = 1e-12
# How far a matrix's local invariants may be from those of a cheaper class of gates while
# ``_bound`` still allows that class.  Leave room for syntheses within ``_INFIDELITY_TOL``.
_INVARIANT_ATOL = 1e-5
# The longest gap searched, in blocks per wire; it bounds the work on all-to-all inputs.
_MAX_GAP = 400
# Blocks per call when the Paulis are pushed through every block at once; this bounds the
# temporary arrays, which take a few kilobytes per block.
_PUSH_CHUNK = 4096
# These gates are locally equivalent to CX, so compare their synthesis costs by CX count.
_CX_EQUIVALENT = frozenset({"cx", "cz", "ecr"})
_DECOMPOSER = two_qubit_cnot_decompose
_PAULIS = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
_I2, _I4 = np.eye(2, dtype=complex), np.eye(4, dtype=complex)
_SWAP = _I4[[0, 2, 1, 3]]


def _on(op, slot):
    """The single-qubit ``op`` on qubit ``slot`` of a block (0 is the lower wire), as 4x4.
    A stack of operators gives the stack of their 4x4 matrices."""
    out = np.zeros((*op.shape[:-2], 4, 4), dtype=complex)
    if slot == 0:
        out[..., :2, :2] = out[..., 2:, 2:] = op  # kron(identity, op)
    else:
        out[..., ::2, ::2] = out[..., 1::2, 1::2] = op  # kron(op, identity)
    return out


def _infidelity(first, second):
    """Phase-sensitive estimate of average gate infidelity for pairs of 4x4 matrices.

    One fifth of the squared Frobenius distance agrees to leading order with the average gate
    infidelity of nearby, phase-aligned unitaries. Unlike that infidelity, it counts a global
    phase difference, and it is zero only for equal matrices even when the inputs are slightly
    nonunitary. Stacks of matrices give an array."""
    size = np.abs(first - second)
    return 0.2 * (size * size).sum(axis=(-2, -1))


def _helper(low, high):
    """The helper gate: apply ``high`` to the higher wire where ``low`` on the lower wire is -1.

    ``low`` and ``high`` square to the identity, so the gate is its own inverse.  It is a CZ up
    to single-qubit gates, so it costs one CX.  Stacks of operators give a stack of gates."""
    low, high = _on(low, 0), _on(high, 1)
    return (_I4 + low + high - low @ high) / 2


_START_HELPERS = _helper(_PAULIS[:, None], _PAULIS)  # indexed by the lower wire's Pauli first


def _push(ops, matrix, slot):
    """Push the stack ``ops`` of operators through a block on qubit ``slot``.  Returns which of
    them come out as an operator on that qubit alone, and what each of them comes out as.
    Given many blocks as ``matrices[:, None]``, both results have a row per block."""
    applied = matrix @ _on(ops, slot)
    images = applied @ matrix.conj().swapaxes(-2, -1)
    # Tracing out the other qubit leaves the part of an image that acts on this qubit alone.
    split = images.reshape(*images.shape[:-2], 2, 2, 2, 2)
    outs = np.trace(split, axis1=slot - 4, axis2=slot - 2) / 2
    # Check the products in circuit order. A near-unitary block can give a local image under
    # conjugation even when moving the operator across it changes their product.
    return _infidelity(applied, _on(outs, slot) @ matrix) <= _INFIDELITY_TOL, outs


def _product(nodes, slot_of):
    """The 4x4 product of gates on one pair of wires, or None if one of them is not a standard
    gate or a ``UnitaryGate``, or supplies no matrix.

    Single-qubit gates are gathered per wire and applied before the next two-qubit gate, so
    the result does not depend on how gates on different wires are interleaved in ``nodes``.
    ``dot`` takes half the time of ``@`` on matrices this small."""

    def with_local_gates(gate, local):
        for slot in (1, 0):
            if local[slot] is not _I2:
                gate = gate.dot(_on(local[slot], slot))
        return gate

    matrix, local = _I4, [_I2, _I2]
    for node in nodes:
        if not (node.is_standard_gate() or isinstance(node.op, UnitaryGate)):
            return None
        gate = node.matrix
        if gate is None:
            return None
        qargs = node.qargs
        slot = slot_of[qargs[0]]
        if len(qargs) == 1:
            local[slot] = gate if local[slot] is _I2 else gate.dot(local[slot])
            continue
        if slot == 1:  # the gate's first qubit is the higher wire
            gate = _SWAP.dot(gate).dot(_SWAP)
        matrix = with_local_gates(gate, local).dot(matrix)
        local = [_I2, _I2]
    return with_local_gates(_I4, local).dot(matrix)


def _bound(matrix) -> int:
    """A lower bound on the CX count of a synthesis that reproduces ``matrix`` within
    ``_INFIDELITY_TOL``, from the local invariants ``G1`` and ``G2`` of the matrix.

    Fewer than three CX gates need ``G1`` real and nonnegative; one CX gate has
    ``(G1, G2) = (0, 1)`` and none has ``(1, 3)``."""
    real, imaginary, second = two_qubit_local_invariants(matrix)
    if abs(imaginary) > _INVARIANT_ATOL or real < -_INVARIANT_ATOL:
        return 3
    if abs(real - 1) <= _INVARIANT_ATOL and abs(second - 3) <= _INVARIANT_ATOL:
        return 0
    if abs(real) <= _INVARIANT_ATOL and abs(second - 1) <= _INVARIANT_ATOL:
        return 1
    return 2


class _Block:
    """A run of gates on two wires as one matrix (qubit 0 is the lower wire).  ``ids`` are the
    ids of the run's nodes and ``at`` maps each wire to the block's position on it."""

    __slots__ = ("at", "changed", "ids", "matrix", "wires")

    def __init__(self, wires, matrix, ids):
        self.wires, self.matrix, self.ids = wires, matrix, ids
        self.at, self.changed = {}, False


class _ResynthesizeBlockPairs(TransformationPass):
    """Resynthesize pairs of two-qubit blocks separated by gates on other qubit pairs in a
    physical circuit.  Pairs are found and rewritten only in the top-level circuit; the
    single-qubit cleanup after synthesis runs on the whole circuit, as in the presets."""

    def __init__(
        self,
        target: Target | None = None,
        basis_gates: list[str] | None = None,
        coupling_map: CouplingMap | None = None,
        approximation_degree: float | None = 1.0,
    ):
        """
        Args:
            target: the target of the circuit.  Costs are CX counts, so its two-qubit gates
                should be ``cx``, ``cz`` or ``ecr``.
            basis_gates: the basis gates, used without a target.
            coupling_map: the coupling map, used without a target.
            approximation_degree: the approximation degree of the synthesis of changed blocks.
        """
        super().__init__()
        self._synthesis = None
        if target is not None or basis_gates:
            edges = set(coupling_map.get_edges()) if coupling_map is not None else set()
            self._synthesis = (target, set(basis_gates or ()), edges, approximation_degree)
            self._optimize_1q = Optimize1qGatesDecomposition(basis=basis_gates, target=target)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        self._synthesized_of, self._pushed_of = {}, {}
        try:
            return self._run(dag)
        finally:
            # The pass manager keeps the pass alive after it runs; do not keep the caches too.
            self._synthesized_of, self._pushed_of = {}, {}

    def _run(self, dag: DAGCircuit) -> DAGCircuit:
        blocks, sequences, outside_blocks = _collect(dag)
        # Most gaps are decided at their first block, where the operators are still the Paulis:
        # push those through every block, a chunk of blocks per call and qubit.
        matrices = {block.matrix.tobytes(): block.matrix for block in blocks}
        keys = list(matrices)
        for start in range(0, len(keys), _PUSH_CHUNK):
            chunk = keys[start : start + _PUSH_CHUNK]
            stack = np.array([matrices[key] for key in chunk]).reshape(-1, 1, 4, 4)
            for slot in (0, 1):
                for key, kept, outs in zip(chunk, *_push(_PAULIS, stack, slot)):
                    self._pushed_of[key, slot, _PAULIS.tobytes()] = kept, outs[kept]
        del matrices, keys
        pairs, last = [], {}
        for block in blocks:
            previous, last[block.wires] = last.get(block.wires), block
            if previous is None or any(
                block.at[w] - previous.at[w] - 1 > _MAX_GAP for w in block.wires
            ):
                continue
            gaps = [sequences[w][previous.at[w] + 1 : block.at[w]] for w in block.wires]
            pairs.append((previous, block, gaps))
        # A rewrite can open the gap of another pair, so sweep over the pairs until a sweep
        # improves none of them.  A pair is tried only if one of its blocks or gap blocks changed
        # in this sweep or the one before: otherwise it was last tried after they all changed.
        changed = set(blocks)  # every block is new to the first sweep
        while changed:
            earlier, changed = changed, set()
            for block, partner, gaps in pairs:
                span = (block, partner, *gaps[0], *gaps[1])
                if earlier.isdisjoint(span) and changed.isdisjoint(span):
                    continue
                if self._improve(block, partner, gaps):
                    changed.update((block, partner))
        written = _write_back(dag, [block for block in blocks if block.changed], self._synthesis)
        if written and _can_optimize_1q(outside_blocks):
            dag = self._optimize_1q.run(dag)
        return dag

    def _improve(self, block, partner, gaps) -> bool:
        """Rewrite the pair with its cheapest helper gate; False when none lowers the cost."""
        # Per wire: the indices of the Paulis that cross the gap and their operators at the partner.
        ends = []
        for gap, wire in zip(gaps, block.wires):
            ends.append(self._carry(gap, wire))
            if not len(ends[-1][0]):
                return False
        best, cost = None, self._cost(block.matrix) + self._cost(partner.matrix)
        if cost == np.inf:
            return False
        # One candidate per choice of a Pauli on each wire, as a table with a row per choice on
        # the lower wire.  It is read row by row, and the first cheapest candidate wins.
        (lows, low_ends), (highs, high_ends) = ends
        firsts = _START_HELPERS[lows][:, highs] @ block.matrix
        seconds = partner.matrix @ _helper(low_ends[:, None], high_ends)
        for pair in zip(firsts.reshape(-1, 4, 4), seconds.reshape(-1, 4, 4)):
            # Skip the syntheses of a candidate that cannot cost less than the best so far.
            if _bound(pair[0]) + _bound(pair[1]) >= cost:
                continue
            if (total := self._cost(pair[0]) + self._cost(pair[1])) < cost:
                best, cost = pair, total
        # Act only on unitary matrices whose syntheses reproduce them.
        if best is None or not all(map(self._verified, (block.matrix, partner.matrix, *best))):
            return False
        block.matrix, partner.matrix = best
        block.changed = partner.changed = True
        return True

    def _carry(self, gap, wire):
        """Push the Paulis on ``wire`` through every block of ``gap``.  Returns the indices of
        those that no block spreads and the operators they end as; none pass a block that
        cannot be read."""
        starts, ops = np.arange(3), _PAULIS
        for block in gap:
            if block is None:
                return starts[:0], ops[:0]
            key = (block.matrix.tobytes(), block.wires.index(wire), ops.tobytes())
            if key not in self._pushed_of:
                kept, outs = _push(ops, block.matrix, key[1])
                self._pushed_of[key] = kept, outs[kept]
            kept, ops = self._pushed_of[key]
            starts = starts[kept]
            if not len(starts):
                break
        return starts, ops

    def _synthesized(self, matrix):
        """The cached CX count and synthesis of ``matrix``, or infinite cost if synthesis failed."""
        key = matrix.tobytes()
        if key not in self._synthesized_of:
            try:
                synthesis = _DECOMPOSER(matrix, use_dag=True)
            except QiskitError:
                # Round-off in a long product can prevent the Weyl decomposition from converging.
                self._synthesized_of[key] = (np.inf, None)
            else:
                self._synthesized_of[key] = (synthesis.count_ops().get("cx", 0), synthesis)
        return self._synthesized_of[key]

    def _cost(self, matrix) -> int | float:
        """The CX count of the synthesis of ``matrix``, or infinity on failure."""
        return self._synthesized(matrix)[0]

    def _verified(self, matrix) -> bool:
        """Whether the synthesis counted by :meth:`_cost` reproduces ``matrix``, and ``matrix`` is
        unitary within the absolute tolerance of ``UnitaryGate``."""
        synthesis = self._synthesized(matrix)[1]
        if synthesis is None:
            return False
        slot_of = {qubit: slot for slot, qubit in enumerate(synthesis.qubits)}
        built = _product(synthesis.topological_op_nodes(), slot_of)
        if built is None:
            return False
        built = np.exp(1j * synthesis.global_phase) * built
        error = _infidelity(built, matrix)
        if error > _INFIDELITY_TOL:
            return False
        # A near-unitary gap or endpoint can yield a replacement close to its synthesis but too
        # far from unitary.  The synthesis is unitary, so a matrix at a Frobenius distance ``d``
        # from it has ``|M†M - I| <= 2 d + d**2``, and ``error`` is ``d**2 / 5``: nearly every
        # matrix is close enough to skip the check.  The Frobenius norm bounds the entry errors
        # of both M†M and MM†, so the matrix and its inverse meet UnitaryGate's tolerance.
        if error <= 0.04 * ATOL_DEFAULT**2:
            return True
        defect = matrix.conj().T.dot(matrix) - _I4
        return bool(np.vdot(defect, defect).real <= ATOL_DEFAULT**2)


def _collect(dag: DAGCircuit) -> tuple[list[_Block], list[list[_Block | None]], list[DAGOpNode]]:
    """The blocks in circuit order, the sequence on each wire, and the nodes outside all blocks.
    A node outside a block appears as None in each of its wires' sequences."""
    wire_of = {qubit: index for index, qubit in enumerate(dag.qubits)}
    # The node ids of all runs end to end, and per pair of wires the bounds of its runs in them.
    # Nothing that outlives the loop is allocated among the nodes being freed, so their memory
    # can go back to the system rather than stay fragmented.
    flat, bounds = array("q"), defaultdict(lambda: array("q"))
    standard = {}  # per pair of wires: whether all gates of its runs are standard gates
    found = dag.collect_2q_runs()
    # Turn each run into ids as it is taken off the list, so its nodes can be freed early.
    found.reverse()
    while found:
        run = found.pop()
        # A run stays on the two wires of its two-qubit gates.
        first = next((node for node in run if node.num_qubits == 2), None)
        if first is not None:
            wires = tuple(sorted(wire_of[qubit] for qubit in first.qargs))
            start = len(flat)
            flat.extend([node._node_id for node in run])
            bounds[wires].extend((start, len(flat)))
            standard[wires] = standard.get(wires, True) and all(
                node.is_standard_gate() for node in run
            )
    del found
    # The node ids of the runs per pair of wires, in circuit order.
    runs = {
        wires: [flat[at[i] : at[i + 1]] for i in range(0, len(at), 2)]
        for wires, at in bounds.items()
    }
    del flat, bounds
    consolidated = _consolidated(
        dag, {wires: on_pair for wires, on_pair in runs.items() if standard[wires]}, wire_of
    )
    made = []
    for wires, on_pair in runs.items():
        matrices = consolidated.pop(wires, None)
        if matrices is None:
            slot_of = {dag.qubits[wire]: slot for slot, wire in enumerate(wires)}
            matrices = [_product(map(dag.node, ids), slot_of) for ids in on_pair]
        made.extend(
            _Block(wires, matrix, ids)
            for ids, matrix in zip(on_pair, matrices)
            if matrix is not None
        )
    del runs, consolidated
    # The index in ``made`` of the block of each node id, or -1.
    size = 1 + max((max(block.ids) for block in made), default=-1)
    block_of = array("l", [-1]) * size
    for index, block in enumerate(made):
        for node_id in block.ids:
            block_of[node_id] = index
    blocks, sequences, outside_blocks = [], [[] for _ in dag.qubits], []
    for node in dag.topological_op_nodes():
        node_id = node._node_id
        index = block_of[node_id] if node_id < size else -1
        block = made[index] if index >= 0 else None
        if block is None:
            outside_blocks.append(node)
        elif len(block.at) == 2:
            continue  # both of its positions are set
        for qubit in node.qargs:
            wire = wire_of[qubit]
            # A block takes one position per wire, at its first gate on that wire.
            if block is None or wire not in block.at:
                if block is not None:
                    if not block.at:
                        blocks.append(block)
                    block.at[wire] = len(sequences[wire])
                sequences[wire].append(block)
    return blocks, sequences, outside_blocks


def _consolidated(dag: DAGCircuit, runs: dict, wire_of: dict) -> dict:
    """The matrices of the runs on pairs of wires, as ``ConsolidateBlocks`` computes them on a
    copy.  It multiplies runs out several times as fast as ``_product``.  ``runs`` gives the
    node ids of the runs per pair of wires, and its runs must hold standard gates alone.

    In the copy a run is one gate named ``unitary`` with the lower wire first, or nothing if it
    multiplies to the identity, or its own gates if one of them supplies no matrix.  So a pair
    of wires is returned only when the circuit has no gate of that name on it and the copy has
    one such gate per run on it: these are then the runs, in order."""
    named = {tuple(sorted(wire_of[q] for q in node.qargs)) for node in dag.named_nodes("unitary")}
    plain = {wires: on_pair for wires, on_pair in runs.items() if wires not in named}
    # A shallow copy is enough: consolidation replaces nodes and leaves their operations alone.
    # The pass itself would also consolidate inside every control-flow operation.
    scratch = copy.copy(dag)
    ids = [run for on_pair in plain.values() for run in on_pair]
    consolidate_blocks(
        scratch, decomposer=None, basis_gate_name="cx", force_consolidate=True, blocks=ids, runs=[]
    )
    made = defaultdict(list)
    for node in scratch.topological_op_nodes():
        if node.name == "unitary":
            wires = tuple(wire_of[qubit] for qubit in node.qargs)
            if wires in plain:
                made[wires].append(node.matrix)
    return {wires: found for wires, found in made.items() if len(found) == len(plain[wires])}


def _can_optimize_1q(nodes: list[DAGOpNode]) -> bool:
    """Check the cleanup's matrix requirement for the gates that no block has read."""
    for node in nodes:
        # The 1q collector admits bound standard gates even when an older QPY file
        # represents their angles as integers and the native gate cannot supply a matrix.
        if (
            node.num_qubits == 1
            and node.is_standard_gate()
            and not node.is_parameterized()
            and node.matrix is None
        ):
            return False
        if node.is_control_flow() and not all(
            _can_optimize_1q(circuit_to_dag(body, copy_operations=False).op_nodes())
            for body in node.op.blocks
        ):
            return False
    return True


def _write_back(dag: DAGCircuit, blocks: list[_Block], synthesis) -> bool:
    """Replace changed blocks, returning whether any synthesis was written."""
    written = False
    for block in blocks:
        wire_pos_map = {dag.qubits[wire]: index for index, wire in enumerate(block.wires)}
        gate = UnitaryGate(block.matrix, check_input=False)
        nodes = [dag.node(node_id) for node_id in block.ids]
        node = dag.replace_block_with_op(nodes, gate, wire_pos_map, cycle_check=False)
        if synthesis is not None:
            target, basis_gates, edges, approximation_degree = synthesis
            # Synthesis reads only the block's own edges; the whole set is copied on every call.
            edges = edges & {block.wires, block.wires[::-1]}
            synthesized = synthesize_unitary_matrix(
                block.matrix, list(block.wires), target, basis_gates, edges, approximation_degree
            )
            dag.substitute_node_with_dag(node, synthesized)
            written = True
    return written
