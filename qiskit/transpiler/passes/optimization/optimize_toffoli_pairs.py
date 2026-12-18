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

"""Remove pairs of Toffoli gates or replace them with relative-phase Toffoli gates."""

from __future__ import annotations

from collections import defaultdict
from functools import cache

from qiskit._accelerate.inverse_cancellation import run_inverse_cancellation_standard_gates
from qiskit.circuit import QuantumRegister
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import CXGate, RCCXGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.basis import BasisTranslator
from qiskit.transpiler.target import Target

# The proofs reason about three kinds of standard gates, which are identified by name.
# An X-type gate flips its last qubit if all its other qubits are 1.  An RCCX gate does the
# same as a CCX gate and also changes the phase of some basis states.  A diagonal gate only
# changes phases.
_X_TYPE = frozenset({"x", "cx", "ccx"})
_DIAGONAL = frozenset(
    {"id", "z", "s", "sdg", "t", "tdg", "p", "u1", "rz"}
    | {"cz", "cp", "cu1", "crz", "cs", "csdg", "ccz", "rzz"}
)
_KNOWN = _X_TYPE | _DIAGONAL | {"rccx"}

# Limits that keep the running time linear in the size of the circuit.
_MAX_GAP = 1024  # Gates allowed between the two Toffoli gates of a pair.
_MAX_CANDIDATES = 2  # Unmatched Toffoli gates remembered for each choice of controls and target.
_MAX_CONE_QUBITS = 12  # Qubits in one proof, whose truth tables then have 2**12 rows.
_WORK_PER_GATE = 64  # Gap gates that the whole search may visit, per gate in the circuit.

_REPLACEMENTS = {"cx": CXGate(), "rccx": RCCXGate()}
_REMOVED = None  # Stands in for a Toffoli gate that a rewrite removed.


class OptimizeToffoliPairs(TransformationPass):
    """Remove pairs of Toffoli gates, or replace them with relative-phase Toffoli gates.

    Circuits often compute a value into a qubit with a Toffoli gate (:class:`.CCXGate`), use
    it, and uncompute it with an identical Toffoli gate.  This pass looks for two Toffoli
    gates on the same controls and target, and inspects the gates between them (the *gap*).
    It applies the first of three rewrites that it can prove:

    * Both Toffoli gates are removed, if the gap commutes with the Toffoli gate.

      .. code-block:: text

         ccx(a, b, t); cx(x, t); ccx(a, b, t)   ->   cx(x, t)

    * The first Toffoli gate is removed and the second one becomes a CX gate, if the pair
      acts like the gap followed by that CX gate.

      .. code-block:: text

         ccx(a, b, t); x(a); ccx(a, b, t)   ->   x(a); cx(b, t)

    * Both Toffoli gates become :class:`.RCCXGate` gates, if the gap commutes with the
      phases that distinguish the two kinds of gate.  An RCCX gate needs three CX gates
      where a Toffoli gate needs six.  This rewrite is not used if ``ccx`` is in the given
      basis gates or target.

      .. code-block:: text

         ccx(a, b, t); rz(theta, t); ccx(a, b, t)   ->   rccx(a, b, t); rz(theta, t); rccx(a, b, t)

    Every rewrite preserves the unitary of the circuit exactly, including its global phase.
    When a basis is specified, the pass introduces a CX or RCCX gate only if it is in
    the basis or :class:`.BasisTranslator` can translate it using the session equivalences.

    The proofs cover a limited set of gates, so the pass can miss a rewrite or settle for a
    weaker one.  The first two rewrites are proved only if the gates of the gap that
    interact with the pair are ``x``, ``cx`` and ``ccx`` gates.  The third rewrite also
    handles ``rccx`` gates and the standard gates that are diagonal in the computational
    basis, such as ``z``, ``t``, ``rz`` and ``cz``.  For example, a ``t`` gate on a control
    qubit commutes with the Toffoli gate, but the pair around it becomes two RCCX gates
    and is not removed.  A pair is left unchanged if its rewrite would depend on any other
    operation, including measurements, resets, barriers and control-flow operations.
    Toffoli gates inside control-flow operations or inside the definitions of custom gates
    are not considered.

    Before it searches for pairs, the pass cancels adjacent standard gates that are
    inverses of each other, as :class:`.InverseCancellation` does by default.  Otherwise
    leftovers such as two consecutive Hadamard gates would hide a pair.  A circuit with
    fewer than two Toffoli gates is returned unchanged.

    The work spent searching for pairs is linear in the size of the circuit.
    Each Toffoli gate is tried against the two most recent unmatched Toffoli gates on its
    qubits, and a proof involves at most 12 qubits.  A gap holds at most 1,024 gates, and
    the search stops after visiting 64 gap gates per gate in the circuit.  Gaps are measured
    in the topological order of the circuit, so gates on unrelated qubits count as well.
    Pairs beyond these limits are left unchanged.

    The pass is not part of the preset pass managers.  It has to run before Toffoli gates
    are decomposed, which can be done in the ``pre_init`` stage.  The pass is appended to
    that stage, because the stage usually holds checks that have to be kept.  The stage is
    ``None`` in some preset pass managers, such as the ones for a Clifford+T basis:

    .. code-block:: python

        from qiskit.transpiler import PassManager, generate_preset_pass_manager
        from qiskit.transpiler.passes import OptimizeToffoliPairs

        pass_manager = generate_preset_pass_manager(optimization_level=2, backend=backend)
        if pass_manager.pre_init is None:
            pass_manager.pre_init = PassManager()
        pass_manager.pre_init.append(OptimizeToffoliPairs(target=backend.target))
    """

    def __init__(
        self,
        basis_gates: list[str] | None = None,
        target: Target | None = None,
    ):
        """
        Args:
            basis_gates: The names of the gates that the circuit will be compiled to.  If
                ``ccx`` is one of them, Toffoli gates are not replaced with RCCX gates.
            target: The target that the circuit will be compiled to.  If given, its
                operation names are used in place of ``basis_gates``.
        """
        super().__init__()
        if target is not None:
            basis_gates = target.operation_names
        self._basis_gates = frozenset(basis_gates or ())

    def _can_use(self, name):
        """Check a replacement against the basis before layout, using gate names only."""
        if not self._basis_gates:
            return True
        if name == "rccx" and "ccx" in self._basis_gates:
            return False
        if name in self._basis_gates:
            return True

        # A basis that can implement CCX need not be able to implement CX or RCCX.
        gate = _REPLACEMENTS[name]
        probe = DAGCircuit()
        probe.add_qreg(QuantumRegister(gate.num_qubits, "q"))
        probe.apply_operation_back(gate, probe.qubits)
        try:
            BasisTranslator(SessionEquivalenceLibrary, self._basis_gates).run(probe)
        except TranspilerError:
            return False
        return True

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Run the OptimizeToffoliPairs pass on ``dag``.

        Args:
            dag: The circuit to optimize.

        Returns:
            The optimized circuit.
        """
        if dag.count_ops(recurse=False).get("ccx", 0) < 2:
            return dag
        # Custom gates can also be named "ccx".
        if sum(node.is_standard_gate() for node in dag.named_nodes("ccx")) < 2:
            return dag
        run_inverse_cancellation_standard_gates(dag)

        nodes = list(dag.topological_op_nodes())
        qubit_indices = {qubit: index for index, qubit in enumerate(dag.qubits)}
        gates = [
            (
                node.name if node.is_standard_gate() else None,
                tuple(qubit_indices[qubit] for qubit in node.qargs),
            )
            for node in nodes
        ]
        # Probe each replacement at most once per run. Session equivalences can change
        # between runs of the same pass.
        rewrites = _find_rewrites(gates, cache(self._can_use))
        if not rewrites:
            return dag

        out = dag.copy_empty_like()
        for index, node in enumerate(nodes):
            if index not in rewrites:
                out._apply_op_node_back(node)
            elif rewrites[index] is not _REMOVED:
                name, qubits = rewrites[index]
                out.apply_operation_back(_REPLACEMENTS[name], [dag.qubits[q] for q in qubits])
        return out


def _find_rewrites(gates, can_use):
    """Pair up Toffoli gates and return ``{index: replacement}`` for the rewritten ones.

    ``gates`` lists the circuit in topological order as ``(name, qubits)`` tuples, where
    ``name`` is ``None`` for anything that is not a standard gate.  A replacement is another
    such tuple, or ``_REMOVED``.  ``gates`` is updated in place, so that each proof is about
    the circuit as the earlier rewrites left it.
    """
    rewrites = {}
    last_unknown = {}  # qubit -> index of the last gate on it that the proofs cannot handle
    unmatched = defaultdict(list)  # (control, control, target) -> indices, oldest first
    budget = _WORK_PER_GATE * len(gates)
    for second, (name, qubits) in enumerate(gates):
        if name not in _KNOWN:
            for qubit in qubits:
                last_unknown[qubit] = second
        if name != "ccx":
            continue
        controls, target = sorted(qubits[:2]), qubits[2]
        candidates = unmatched[(*controls, target)]
        replacements = None
        for first in reversed(candidates):
            gap_size = second - first - 1
            # An unknown gate on a qubit of the pair defeats every proof.  Checking for one
            # here saves the walk through the gap and its share of the work budget.
            if gap_size > _MAX_GAP or any(last_unknown.get(q, -1) > first for q in qubits):
                break  # Both conditions then hold for the older candidates as well.
            work = max(gap_size, 1)
            if work > budget:
                return rewrites
            budget -= work
            gap = [gate for gate in gates[first + 1 : second] if gate is not _REMOVED]
            replacements = _rewrite_pair(gap, *controls, target, can_use)
            if replacements is not None:
                candidates.remove(first)
                for index, replacement in zip((first, second), replacements):
                    rewrites[index] = gates[index] = replacement
                break
        if replacements is None:
            candidates.append(second)
            del candidates[:-_MAX_CANDIDATES]
    return rewrites


def _rewrite_pair(gap, a, b, t, can_use):
    """Return the replacements of two ``ccx(a, b, t)`` gates that surround ``gap``.

    The result is ``None`` if no rewrite applies.  Otherwise it holds the replacement of
    the first Toffoli gate and that of the second, each a ``(name, qubits)`` tuple or
    ``_REMOVED``.
    """
    toffoli = (a, b, t)
    # If only X-type gates are involved, compare the action on every basis state of the gap
    # between the two Toffoli gates with that of the gap alone.
    cone = _cone(gap, toffoli, phases=False)
    if cone is not None:
        qubits, cone_gates = cone
        start, ones = _truth_tables(qubits)
        gap_alone = _apply(cone_gates, start, ones)
        gap_in_pair = _apply([toffoli, *cone_gates, toffoli], start, ones)
        if gap_in_pair == gap_alone:
            return _REMOVED, _REMOVED
        for control in (a, b):
            if gap_in_pair == _apply([(control, t)], gap_alone, ones) and can_use("cx"):
                return _REMOVED, ("cx", (control, t))
    if not can_use("rccx"):
        return None
    # RCCX(a, b, t) is CCX(a, b, t) preceded by a diagonal gate, whose phase on a basis state
    # depends only on the values of ``a & b`` and ``a & t``.  Replacing both Toffoli gates is
    # exact if the gap commutes with that diagonal gate, which it does if it leaves these two
    # values unchanged for every basis state.  Either control can take the role of ``a``.
    cone = _cone(gap, toffoli, phases=True)
    if cone is not None:
        qubits, cone_gates = cone
        start, ones = _truth_tables(qubits)
        end = _apply(cone_gates, start, ones)
        if end[a] & end[b] == start[a] & start[b]:
            for control, other in ((a, b), (b, a)):
                if end[control] & end[t] == start[control] & start[t]:
                    rccx = ("rccx", (control, other, t))
                    return rccx, rccx
    return None


def _cone(gap, toffoli, phases):
    """Collect the gates of ``gap`` that a proof about the second Toffoli gate has to include.

    The gap is walked backwards from the second Toffoli gate, while tracking the qubits that
    the proof involves so far.  A gate on other qubits commutes with everything collected so
    far, so it is skipped.

    If ``phases`` is false, the proof compares permutations of basis states, and every other
    gate has to be an X-type gate.  If ``phases`` is true, the proof tracks a diagonal
    operator through the gap.  Diagonal gates commute with it, and so do gates that use the
    tracked qubits only as controls, so only the gates that flip a tracked qubit are
    collected.

    Returns the tracked qubits and the collected gates in circuit order, each gate as its
    tuple of qubits.  Returns ``None`` if the proof would need a gate that it cannot handle,
    or more than ``_MAX_CONE_QUBITS`` qubits.
    """
    tracked = set(toffoli)
    collected = []
    for name, qubits in reversed(gap):
        if tracked.isdisjoint(qubits):
            continue
        if phases:
            if name in _DIAGONAL:
                continue
            if name not in _X_TYPE and name != "rccx":
                return None
            if qubits[-1] not in tracked:
                continue
        elif name not in _X_TYPE:
            return None
        collected.append(qubits)
        tracked.update(qubits)
        if len(tracked) > _MAX_CONE_QUBITS:
            return None
    collected.reverse()
    return tracked, collected


def _truth_tables(qubits):
    """Return the truth table of each qubit before any gate, and the table of all ones.

    The truth table of a qubit is an integer whose bit ``x`` is the value of the qubit when
    the circuit starts in basis state ``x`` of ``qubits``.  One bitwise operation on these
    integers then updates a qubit for all basis states at once.
    """
    return dict(zip(qubits, _input_tables(len(qubits)))), (1 << (1 << len(qubits))) - 1


@cache
def _input_tables(num_qubits):
    """Return the truth tables of ``num_qubits`` qubits before any gate."""
    return tuple(
        sum(1 << state for state in range(1 << num_qubits) if state >> qubit & 1)
        for qubit in range(num_qubits)
    )


def _apply(gates, tables, ones):
    """Apply X-type gates, each given as ``(*controls, target)``, to a copy of ``tables``."""
    tables = dict(tables)
    for *controls, target in gates:
        flip = ones
        for control in controls:
            flip &= tables[control]
        tables[target] ^= flip
    return tables
