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

Unlike adjacent-block consolidation, this pass resynthesizes blocks ``B`` and ``P`` on
qubits ``(a, b)`` across a gap of other gates.  An axis is ``n . (X, Y, Z)`` for a unit vector
``n``.  A gate keeps an axis when its image is an axis on the same qubit.  If the gap maps
``s_a, s_b`` to ``t_a, t_b``, then with ``g(u, v) = (1 + u + v - u v) / 2`` (``CZ`` when
``u, v`` are ``Z``), in circuit order::

    B; gap; P    ==    (B; g(s_a, s_b)); gap; (g(t_a, t_b); P)

A single-qubit gate rotates axes; a two-qubit gap block keeps at most one per qubit within
``_COMMUTE_ATOL``, unless it is a product of single-qubit gates.  On an unconstrained wire
the pass tries X, Y and Z.

Costs are CX counts from ``TwoQubitBasisDecomposer``; the first lowest-count improvement wins.
Both original and candidate cost syntheses must reproduce their matrices within
``_SYNTHESIS_ATOL``: counts alone can be too low (https://github.com/Qiskit/qiskit/issues/17443).
Lower bounds from ``two_qubit_local_invariants`` skip candidates that cannot lower the count.

Blocks are collected once with ``DAGCircuit.collect_2q_runs`` and ``ConsolidateBlocks`` on a copy.
A run removed from the copy at average gate infidelity below 1e-12 stays in the circuit;
unless its entries are within ``_IDENTITY_ATOL`` of identity up to phase, neither wire forms pairs.
Rewritten endpoints or gap blocks requeue their pairs.  Each rewrite lowers total CX count,
so the worklist terminates.  Gap axes and candidate gates are cached by matrices.

Changed blocks use the configured ``approximation_degree``, as ``UnitarySynthesis`` does,
followed by ``Optimize1qGatesDecomposition``.  Without a target or basis gates they stay as
``UnitaryGate`` instructions.  A circuit without a rewrite is returned unchanged.
"""

from __future__ import annotations

import copy
from collections import defaultdict, deque

import numpy as np

from qiskit._accelerate.two_qubit_decompose import two_qubit_local_invariants
from qiskit._accelerate.unitary_synthesis import synthesize_unitary_matrix
from qiskit.circuit.library import SwapGate, UnitaryGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.quantum_info import Pauli
from qiskit.synthesis.two_qubit.two_qubit_decompose import two_qubit_cnot_decompose
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.passes import ConsolidateBlocks, Optimize1qGatesDecomposition
from qiskit.transpiler.target import Target

# Allow accumulated round-off above machine precision in two-qubit matrix products.
_COMMUTE_ATOL = 1e-12
# A run that ConsolidateBlocks removes from its copy may be left out of a gap only within this.
_IDENTITY_ATOL = 1e-14
# Gap sizes sum to at most 2 * operations * max coupling degree; the cap bounds all-to-all inputs.
_MAX_GAP = 400
# These gates are locally equivalent to CX, so compare their synthesis costs by CX count.
_CX_EQUIVALENT = frozenset({"cx", "cz", "ecr"})
# Exact two-qubit synthesis has entry errors near 1e-15; allow numerical round-off,
# including global phase, when checking that synthesis reproduces the block.
_SYNTHESIS_ATOL = 1e-10
# A matrix within _SYNTHESIS_ATOL of another has local invariants within about 5e-8 of its own.
_INVARIANT_ATOL = 1e-6
_SWAP = SwapGate().to_matrix()
_SIGMA = np.array([Pauli(letter).to_matrix() for letter in "XYZ"])
_DECOMPOSER = two_qubit_cnot_decompose
# The Paulis on qubit 0 (the low bit) and on qubit 1 of a two-qubit matrix.
_PROBES = np.array(
    [
        [np.kron(np.eye(2), pauli) for pauli in _SIGMA],
        [np.kron(pauli, np.eye(2)) for pauli in _SIGMA],
    ]
)


def _kept_axes(matrices, probes):
    """Per block and qubit: the number of kept axes (0, 1 or 3), the axes as columns, and the maps
    from an axis to the part of its image that is not a single-qubit Pauli and to its image."""
    adjoints = matrices.conj().swapaxes(-1, -2)
    flat_probes = probes.reshape(len(probes), 3, 16)
    # Conjugate X, Y and Z on each selected qubit by each block.
    images = matrices[:, None, None] @ probes @ adjoints[:, None, None]
    flat_images = images.reshape(len(matrices), len(probes), 3, 16)
    components = flat_images @ flat_probes.conj().swapaxes(-1, -2) / 4
    # The identity and Pauli coefficients are the single-qubit part of each image.
    projected = components @ flat_probes
    projected += np.trace(images, axis1=-2, axis2=-1)[..., None] * np.eye(4).reshape(16) / 4
    leakage = flat_images - projected
    # The rest is a real 32x3 matrix with one column per input Pauli.
    leakage = np.concatenate((leakage.real, leakage.imag), axis=-1).swapaxes(-1, -2)
    _, values, right = np.linalg.svd(leakage, full_matrices=False)
    kept = np.count_nonzero(values <= _COMMUTE_ATOL, axis=-1)
    # Two kept axes imply the third, so a count of two is round-off: keep none.
    kept = np.where(kept == 2, 0, kept)
    # SVD orders largest first: put the single kept axis in column zero.
    one = kept == 1
    incoming = np.where(one[..., None, None], right[..., ::-1, :].swapaxes(-1, -2), np.eye(3))
    leak = values[..., :, None] * right
    image = components.real.swapaxes(-1, -2)
    return kept, incoming, leak, image


def _bound(matrix) -> int:
    """A lower bound on the CX count of a synthesis within ``_SYNTHESIS_ATOL`` of ``matrix``.

    With the local invariants ``G1`` and ``G2``, fewer than three CX gates need ``G1`` real and
    nonnegative; one CX gate has ``(G1, G2) = (0, 1)`` and none has ``(1, 3)``.
    """
    real, imaginary, second = two_qubit_local_invariants(matrix)
    if abs(imaginary) > _INVARIANT_ATOL or real < -_INVARIANT_ATOL:
        return 3
    if abs(real - 1) <= _INVARIANT_ATOL and abs(second - 3) <= _INVARIANT_ATOL:
        return 0
    if abs(real) <= _INVARIANT_ATOL and abs(second - 1) <= _INVARIANT_ATOL:
        return 1
    return 2


class _Unit:
    """A block, single-qubit gate or opaque search stop.  ``at`` holds wire positions and
    ``key`` matrix bytes (None for an opaque operation)."""

    __slots__ = ("at", "changed", "cost", "key", "matrix", "nodes", "wires")

    def __init__(self, wires: tuple[int, ...], matrix: np.ndarray | None, nodes: list[DAGOpNode]):
        self.wires, self.matrix, self.nodes = wires, matrix, nodes
        self.at, self.cost, self.changed = (), None, False
        self.key = None if matrix is None else matrix.tobytes()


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
        self._classification_of, self._rotation_of = {}, {}
        self._cost_of, self._certified_of = {}, {}
        self._gap_axes_of, self._candidates_of, self._rewrite_of = {}, {}, {}
        blocks, sequences = _collect_units(dag)
        self._classify(blocks)
        by_pair = defaultdict(list)
        for block in blocks:
            by_pair[block.wires].append(block)
        partners = {
            block: partner for pair in by_pair.values() for block, partner in zip(pair, pair[1:])
        }
        pairs, watchers = [], defaultdict(list)
        for block in blocks:
            partner = partners.get(block)
            if partner is None or any(
                stop - start - 1 > _MAX_GAP for start, stop in zip(block.at, partner.at)
            ):
                continue
            gaps = [
                sequences[wire][start + 1 : stop]
                for wire, start, stop in zip(block.wires, block.at, partner.at)
            ]
            for unit in (block, partner, *gaps[0], *gaps[1]):
                watchers[unit].append(len(pairs))
            pairs.append((block, partner, gaps))
        queue = deque(range(len(pairs)))
        queued = set(queue)
        while queue:
            index = queue.popleft()
            block, partner, gaps = pairs[index]
            carried = []
            for gap, wire in zip(gaps, block.wires):
                carried.append(self._gap_axes(gap, wire))
                if carried[-1] is None:
                    break
            else:
                rewrote = False
                while self._rewrite(block, partner, carried):
                    rewrote = True
                if rewrote:
                    for other in watchers[block] + watchers[partner]:
                        if other not in queued:
                            queue.append(other)
                            queued.add(other)
            queued.discard(index)
        written = _write_back(dag, [block for block in blocks if block.changed], self._synthesis)
        if written:
            dag = self._optimize_1q.run(dag)
        return dag

    def _classify(self, blocks, qubits=(0, 1)):
        """Batch-classify new block matrices on ``qubits`` (0 is the lower wire)."""
        missing = {
            block.key: block.matrix
            for block in blocks
            if any((block.key, qubit) not in self._classification_of for qubit in qubits)
        }
        if missing:
            kept, incoming, leak, image = _kept_axes(
                np.array(list(missing.values())), _PROBES[list(qubits)]
            )
            for index, key in enumerate(missing):
                for position, qubit in enumerate(qubits):
                    count = kept[index, position]
                    axis = 0 if count == 1 else slice(None)
                    self._classification_of[key, qubit] = (
                        count,
                        incoming[index, position][:, axis],
                        leak[index, position],
                        image[index, position],
                    )

    def _gap_axes(self, gap, wire):
        """The axes the gap keeps on ``wire``, as (axis before, axis after) pairs and an id for
        them, or None when it keeps none.  The result depends only on the gap's matrices."""
        # Check the blocks whose axes are known before finding the axes of rewritten blocks.
        unknown = []
        for unit in gap:
            if unit.matrix is None:
                return None
            if len(unit.wires) == 2:
                known = self._classification_of.get((unit.key, unit.wires.index(wire)))
                if known is None:
                    unknown.append(unit)
                elif known[0] == 0:
                    return None
        for unit in unknown:
            qubit = unit.wires.index(wire)
            self._classify([unit], (qubit,))
            if self._classification_of[unit.key, qubit][0] == 0:
                return None
        key = tuple((unit.key, unit.wires[0] == wire) for unit in gap)
        if key not in self._gap_axes_of:
            axes = self._map_axes(gap, wire)
            self._gap_axes_of[key] = axes and (axes, len(self._gap_axes_of))
        return self._gap_axes_of[key]

    def _map_axes(self, gap, wire):
        """Map the axes through each gate of a gap in which every block keeps an axis.  Without
        a block every axis is kept, and X, Y and Z are returned."""
        start, current = np.eye(3), np.eye(3)
        for unit in gap:
            if len(unit.wires) == 1:
                key = unit.key
                if key not in self._rotation_of:
                    self._rotation_of[key] = (
                        np.einsum(
                            "iab,bc,jcd,ad->ij", _SIGMA, unit.matrix, _SIGMA, unit.matrix.conj()
                        ).real
                        / 2
                    )
                current = self._rotation_of[key] @ current
                continue
            kept, incoming, leak, image = self._classification_of[unit.key, unit.wires.index(wire)]
            if current.shape[1] == 3 and kept == 1:
                direction = current.T @ incoming
                direction /= np.linalg.norm(direction)
                start, current = start @ direction[:, None], current @ direction[:, None]
            carried = image @ current
            norms = np.linalg.norm(carried, axis=0)
            if np.linalg.norm(leak @ current) + 2 * np.linalg.norm(norms - 1) > _COMMUTE_ATOL:
                return None
            current = carried / norms
        return list(zip(start.T, current.T))

    def _rewrite(self, block, partner, carried):
        """Replace both blocks using the best gate for these axes; False when none lowers the cost."""
        key = (block.key, partner.key, carried[0][1], carried[1][1])
        if key not in self._rewrite_of:
            self._rewrite_of[key] = self._cheapest_rewrite(block, partner, *carried)
        best = self._rewrite_of[key]
        if best is None:
            return False
        for unit, (matrix, unit_key, cost) in zip((block, partner), best):
            unit.matrix, unit.key, unit.cost = matrix, unit_key, cost
            unit.changed = True
        return True

    def _cheapest_rewrite(self, block, partner, axes_a, axes_b):
        """First lowest-cost improvement as (matrix, key, cost) per block, or None."""
        key = (axes_a[1], axes_b[1])
        if key not in self._candidates_of:
            a = (np.asarray(axes_a[0]) @ _PROBES[0].reshape(3, 16)).reshape(-1, 2, 4, 4)
            b = (np.asarray(axes_b[0]) @ _PROBES[1].reshape(3, 16)).reshape(-1, 2, 4, 4)
            # One candidate per pair of axes, qubit a's axes in the outer loop.
            left, right = a[:, None], b[None, :]
            frames = ((np.eye(4) + left + right - left @ right) / 2).reshape(-1, 2, 4, 4)
            self._candidates_of[key] = frames[:, 0], frames[:, 1]
        # g(s_a, s_b) follows the block; g(t_a, t_b) precedes its partner.
        after_block, before_partner = self._candidates_of[key]
        matrices = list(zip(after_block @ block.matrix, partner.matrix @ before_partner))
        bounds = [_bound(first) + _bound(second) for first, second in matrices]
        units = (block, partner)
        # A block that was not synthesized yet costs at most three.
        if min(bounds) >= sum(3 if unit.cost is None else unit.cost for unit in units):
            return None
        for unit in units:
            if unit.cost is None:
                # A bound of three is the cost: no synthesis uses more.
                bound = _bound(unit.matrix)
                unit.cost = bound if bound == 3 else self._cost(unit.key, unit.matrix)
        cost = block.cost + partner.cost
        candidates = []
        for pair, bound in zip(matrices, bounds):
            if bound < cost:
                keys = [matrix.tobytes() for matrix in pair]
                costs = [self._cost(key, matrix) for key, matrix in zip(keys, pair)]
                candidates.append((sum(costs), pair, keys, costs))
        # Lowest total first; the stable sort keeps the trial order among equals.
        for total, pair, keys, costs in sorted(candidates, key=lambda candidate: candidate[0]):
            if total < cost and all(map(self._certified, keys, pair)):
                if all(self._certified(unit.key, unit.matrix) for unit in units):
                    return tuple(zip(pair, keys, costs))
                break
        return None

    def _cost(self, key, matrix) -> int:
        """CX synthesis count, retaining the synthesis for :meth:`_certified`."""
        if key not in self._cost_of:
            synthesis = _DECOMPOSER(matrix, use_dag=True)
            self._cost_of[key] = (synthesis.count_ops().get("cx", 0), synthesis)
        return self._cost_of[key][0]

    def _certified(self, key, matrix) -> bool:
        """Whether the synthesis counted by :meth:`_cost` reproduces ``matrix``."""
        if key not in self._certified_of:
            self._cost(key, matrix)
            synthesis = self._cost_of[key][1]
            first = synthesis.qubits[0]
            synthesised = np.exp(1j * synthesis.global_phase) * np.eye(4, dtype=complex)
            for node in synthesis.topological_op_nodes():
                gate, qargs = node.matrix, node.qargs
                # A single-qubit gate acts on the rows of its own bit of the row index.
                if len(qargs) == 2:
                    synthesised = (
                        gate if qargs[0] == first else _SWAP @ gate @ _SWAP
                    ) @ synthesised
                elif qargs[0] == first:
                    synthesised = (gate @ synthesised.reshape(2, 2, 4)).reshape(4, 4)
                else:
                    synthesised = (gate @ synthesised.reshape(2, 8)).reshape(4, 4)
            self._certified_of[key] = np.abs(synthesised - matrix).max() <= _SYNTHESIS_ATOL
        return self._certified_of[key]


def _inexact_identity(run, pair, wire_of) -> bool:
    """Whether a removable run on ``pair`` exceeds ``_IDENTITY_ATOL`` from identity up to phase."""
    matrix = np.eye(4, dtype=complex)
    for node in run:
        gate = node.matrix
        if gate is None:
            return True
        wires = [pair.index(wire_of[qubit]) for qubit in node.qargs]
        if wires == [1, 0]:
            gate = _SWAP @ gate @ _SWAP
        elif wires == [0]:
            gate = np.kron(np.eye(2), gate)
        elif wires == [1]:
            gate = np.kron(gate, np.eye(2))
        matrix = gate @ matrix
    trace = np.trace(matrix) / 4
    # ConsolidateBlocks removes a run whose |trace| / 4 is above about 1 - 6e-13.
    if abs(trace) <= 1 - 1e-11:
        return False
    return np.abs(matrix - trace / abs(trace) * np.eye(4)).max() > _IDENTITY_ATOL


def _collect_units(dag: DAGCircuit) -> tuple[list[_Unit], list[list[_Unit]]]:
    """Pairable blocks in topological order and per-wire units, consolidated on a DAG copy."""
    wire_of = {qubit: index for index, qubit in enumerate(dag.qubits)}
    runs, by_pair, mismatched = [], defaultdict(list), set()
    # On each pair the runs and the consolidated blocks appear in the same order.
    for run in dag.collect_2q_runs():
        first = next((node for node in run if len(node.qargs) == 2), None)
        if first is not None:
            pair = tuple(sorted(wire_of[q] for q in first.qargs))
            if not all(node.is_standard_gate() or isinstance(node.op, UnitaryGate) for node in run):
                mismatched.add(pair)
                continue
            runs.append(run)
            by_pair[pair].append(run)
    consolidate = ConsolidateBlocks(force_consolidate=True)
    consolidate.property_set["block_list"] = runs
    consolidate.property_set["run_list"] = []
    scratch = consolidate.run(copy.deepcopy(dag))
    nodes = list(scratch.topological_op_nodes())
    scratch_counts = defaultdict(int)
    for node in nodes:
        if len(node.qargs) == 2 and isinstance(node.op, UnitaryGate):
            scratch_counts[tuple(sorted(wire_of[q] for q in node.qargs))] += 1
    mismatched |= {
        pair
        for pair in by_pair.keys() | scratch_counts.keys()
        if len(by_pair[pair]) != scratch_counts[pair]
    }
    # A run removed from the copy is absent from the sequences of its two wires, at an unknown
    # position.  Unless it is the identity up to phase within ``_IDENTITY_ATOL``, the blocks on
    # those wires form no pairs.
    closed = {
        wire
        for pair in mismatched
        if any(_inexact_identity(run, pair, wire_of) for run in by_pair[pair])
        for wire in pair
    }
    blocks, sequences = [], [[] for _ in dag.qubits]
    seen = defaultdict(int)
    for node in nodes:
        wires = tuple(wire_of[q] for q in node.qargs)
        pair = tuple(sorted(wires))
        matrix, original = None, []
        if len(wires) == 2 and isinstance(node.op, UnitaryGate) and pair not in mismatched:
            matrix = np.asarray(node.matrix)
            if wires != pair:
                matrix = _SWAP @ matrix @ _SWAP
            original = by_pair[pair][seen[pair]]
            seen[pair] += 1
            wires = pair
        elif len(wires) == 1:
            matrix = node.matrix
        unit = _Unit(wires, matrix, original)
        unit.at = tuple(len(sequences[wire]) for wire in wires)
        for wire in wires:
            sequences[wire].append(unit)
        if len(wires) == 2 and matrix is not None and closed.isdisjoint(wires):
            blocks.append(unit)
    return blocks, sequences


def _write_back(dag: DAGCircuit, blocks: list[_Unit], synthesis) -> bool:
    """Replace changed blocks, returning whether any synthesis was written."""
    written = False
    for block in blocks:
        wire_pos_map = {dag.qubits[wire]: index for index, wire in enumerate(block.wires)}
        gate = UnitaryGate(block.matrix, check_input=False)
        node = dag.replace_block_with_op(block.nodes, gate, wire_pos_map, cycle_check=False)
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
