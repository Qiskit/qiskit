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

"""Tests of block-pair resynthesis."""

import copy
import io
from itertools import product
from unittest.mock import patch

import numpy as np
from ddt import data, ddt, unpack

from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Barrier, Gate, IfElseOp, Parameter
from qiskit.circuit import library as lib
from qiskit.circuit.library import CXGate, CZGate, UGate, UnitaryGate
from qiskit.circuit.random import random_circuit
from qiskit.converters import circuit_to_dag
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import CouplingMap, PassManager, Target
from qiskit.transpiler import generate_preset_pass_manager as preset
from qiskit.transpiler.passes import ConsolidateBlocks, GatesInBasis, UnitarySynthesis
from qiskit.transpiler.passes import Optimize1qGatesDecomposition as Optimize1q
from qiskit.transpiler.passes import ResynthesizeBlockPairs as BlockPairs
from qiskit.transpiler.passes.optimization import resynthesize_block_pairs as bp
from test import QiskitTestCase


def build(gates, qubits=4, phase=0.37):
    qc = QuantumCircuit(qubits, int(qubits > 2), global_phase=phase)
    for gate, wires, *params in gates:
        if isinstance(gate, Gate):
            qc.append(gate, wires)
        else:
            getattr(qc, gate)(*params, *wires)
    return qc


def qpy_v16_roundtrip(qc):
    buffer = io.BytesIO()
    qpy.dump(qc, buffer, version=16)
    buffer.seek(0)
    return qpy.load(buffer)[0]


def cx_count(qc):
    basis = ["u", "cx"]
    passes = [ConsolidateBlocks(basis_gates=basis, force_consolidate=True), UnitarySynthesis(basis)]
    return PassManager(passes).run(qc).count_ops().get("cx", 0)


SWAP, C01, C02, C03 = ("swap", (0, 1)), ("cx", (0, 1)), ("cx", (0, 2)), ("cx", (0, 3))
C21, C12, C32, C31 = (("cx", pair) for pair in ((2, 1), (1, 2), (3, 2), (3, 1)))
Z23, Z03, Z02, Z12 = (("cz", pair) for pair in ((2, 3), (0, 3), (0, 2), (1, 2)))
S32, S23 = ("swap", (3, 2)), ("swap", (2, 3))
H0 = ("h", (0,))
RZ, RZ_INV = ("rz", (0,), 0.3), ("rz", (0,), -0.3)
PAIR = (SWAP, C02, C01)
# PAIR with its SWAP written as three CX: native gates on qubits 0 and 1, or on 0 and 2.
FIVE_CX = (C01, ("cx", (1, 0)), C01, C02, C01)
FIVE_CX_02 = (C02, ("cx", (2, 0)), C02, C01, C02)
CHAIN = (C21, C12, Z23, C32, C12, S32, Z03, C32, Z03, C01, Z02, Z03, S23, C31, Z12)
TOUCHED = (C01, S23, C02, C01, C02, ("cx", (2, 4)), ("cx", (2, 3)))
ROTATION = UGate(0.2, 0.3, 0.4)


def unitary(gates):
    return UnitaryGate(Operator(build(gates, 2, 0)))


TURNED_CX = unitary(((ROTATION.inverse(), (0,)), C01, (ROTATION, (0,))))
ROTATED_PAIR = tuple(
    (unitary((("ry", (0,), -0.3), (gate, (0, 1)), ("ry", (0,), 0.3))), wires)
    for gate, wires in PAIR
)
GAPS = {
    "z_gap": PAIR,
    "rotated_axis": ROTATED_PAIR,
    "generic_1q": (SWAP, C02, (ROTATION, (0,)), (TURNED_CX, (0, 3)), (TURNED_CX, (0, 1))),
    "noncontrolled": (SWAP, ("swap", (0, 2)), C01),
    "incompatible": (SWAP, C02, ("cx", (3, 0)), C01),
    "measure": (SWAP, ("measure", (0, 0)), C02, C01),
    "barrier": (SWAP, ("barrier", (0,)), C02, C01),
    "whole_run": (("h", (1,)), SWAP, RZ, C02, RZ_INV, C01, ("h", (1,))),
    "several_runs": (SWAP, C02, C01, C03, C01),
    "free_swaps": (SWAP, C02, SWAP),
    "identity_run": (C01, C01, C02, SWAP, C02, C03, C01),
    "chain": CHAIN,
    "touched_merged": TOUCHED,
    "degenerate": (("h", (0,)), ("iswap", (0, 1)), ("ry", (1,), 0.3), C02, C01),
    "weak_entangler": (SWAP, RZ, ("rzz", (0, 2), 1e-3), RZ_INV, C01),
}
UNMODIFIED = {"noncontrolled", "incompatible", "measure", "barrier"}
GAPS = {name: build(gates, 5 if name == "touched_merged" else 4) for name, gates in GAPS.items()}


DISCRETE, MISSING, FIXED, BOUNDED, OPAQUE, MIXED, HETEROGENEOUS = (
    Target(num_qubits=3) for _ in range(7)
)
for target in (DISCRETE, MISSING, HETEROGENEOUS):
    target.add_instruction(UGate(*(Parameter(n) for n in "abc")), {(0,): None, (2,): None})
for target in (DISCRETE, MISSING):
    target.add_instruction(CXGate(), {(0, 1): None, (1, 2): None})
DISCRETE.add_instruction(lib.HGate(), {(1,): None})
DISCRETE.add_instruction(lib.TGate(), {(1,): None})
FIXED.add_instruction(lib.RZGate(0.5))
BOUNDED.add_instruction(lib.RZGate(Parameter("theta")), angle_bounds=[(-0.5, 0.5)])
for target in (FIXED, BOUNDED):
    target.add_instruction(lib.SXGate())
    target.add_instruction(CXGate())
OPAQUE.add_instruction(UGate(*(Parameter(n) for n in "abc")))
OPAQUE.add_instruction(Gate("cx", 2, []))
# MIXED has rz and sx for any rotation, and a u gate that synthesis picks despite its bounds.
MIXED.add_instruction(lib.RZGate(Parameter("theta")))
MIXED.add_instruction(lib.SXGate())
MIXED.add_instruction(UGate(*(Parameter(n) for n in "abc")), angle_bounds=[(-0.01, 0.01)] * 3)
# In HETEROGENEOUS qubit 1 has rz and sx where qubits 0 and 2 have u.
HETEROGENEOUS.add_instruction(lib.RZGate(Parameter("theta")), {(1,): None})
HETEROGENEOUS.add_instruction(lib.SXGate(), {(1,): None})
HETEROGENEOUS.add_instruction(IfElseOp, name="if_else")
for target in (MIXED, HETEROGENEOUS):
    target.add_instruction(CXGate())


def with_conditional(qc, angle=0.4):
    """Append a conditional whose body is native to qubit 1 of HETEROGENEOUS."""
    with qc.if_test((qc.clbits[0], True)):
        qc.sx(1)
        qc.rz(angle, 1)
        qc.sx(1)
    return qc


def without_conditional(qc):
    out = qc.copy()
    out.data = [item for item in qc.data if item.operation.name != "if_else"]
    return out


def entangler(angles, weak=False):
    dress = (
        (lib.RYGate(0.371), lib.RYGate(-0.419))
        if weak
        else (UGate(0.2, 0.3, 0.4), UGate(-0.7, 0.1, -0.2))
    )
    qc = QuantumCircuit(2, global_phase=0.37)
    for wire, gate in enumerate(dress):
        qc.append(gate.inverse() if weak else gate, [wire])
    for gate, angle in zip((qc.rxx, qc.ryy, qc.rzz), angles):
        gate(angle, 0, 1)
    after = dress if weak else (UGate(1.1, -0.5, 0.6), UGate(0.4, 0.9, -1.3))
    for wire, gate in enumerate(after):
        qc.append(gate, [wire])
    return Operator(qc).data


# The matrices of test_captured_matrices, written to the last bit: the round-off in the 0.5
# entries is the test case.  "perturbed" is "unperturbed" times -iYY, plus terms 2**-65 as large.
_RE, _IM, _TINY = 0.5000000000000004, 0.5000000000000001, 2.0**-65
_P, _Q = complex(_RE, _IM), complex(-_IM, _RE)
_TP, _TQ = _TINY * _P, _TINY * _Q
CAPTURED = {
    "unperturbed": np.array([[_P, _Q, 0, 0], [0, 0, _P, _Q], [0, 0, _Q, _P], [-_Q, -_P, 0, 0]]),
    "perturbed": np.array(
        [[-_TP, _TQ, _P, _Q], [-_P, -_Q, -_TP, _TQ], [_Q, _P, _TQ, -_TP], [-_TQ, _TP, _Q, _P]]
    ),
}


@ddt
class TestResynthesizeBlockPairs(QiskitTestCase):
    def setUp(self):
        super().setUp()
        self.pass_ = BlockPairs()
        self.pass_(QuantumCircuit(2))

    @data(
        *product(tuple(n for n in GAPS if n != "weak_entangler"), ("cx", "cz", "ecr")),
        ("weak_entangler", "cx"),
    )
    @unpack
    def test_gaps(self, name, basis):
        qc = GAPS[name].copy()
        target = GenericBackendV2(qc.num_qubits, basis_gates=["u", basis], seed=1).target
        translated = UnitarySynthesis(["u", basis], target=target)(qc)
        out = BlockPairs(target=target)(translated)
        coherent = [circuit.copy() for circuit in (qc, translated, out)]
        for circuit in coherent:
            circuit.data = [item for item in circuit.data if item.operation.name != "measure"]
        self.assertEqual(Operator(coherent[2]), Operator(coherent[0]))
        before, after = (cx_count(circuit) for circuit in coherent[1:])
        self.assertLessEqual(after, before)
        if name in UNMODIFIED:
            self.assertEqual(out, translated)
        elif name != "degenerate":
            self.assertLess(after, before)
            self.assertNotIn("unitary", out.count_ops())
        if name in ("identity_run", "several_runs"):
            blocks, _, _ = bp._collect(circuit_to_dag(translated))
            self.assertEqual(sum(block.wires == (0, 1) for block in blocks), 3)

    def test_captured_matrices(self):
        outputs = []
        # Issue 17443 captures, equal up to -iYY: num_basis_gates gives 2 and 0, both need 2 CX.
        for name, matrix in CAPTURED.items():
            self.assertEqual(self.pass_._cost(matrix), 2)
            self.assertTrue(self.pass_._verified(matrix))
            prefix = (("y", (0,)), ("y", (1,))) if name == "perturbed" else ()
            qc = build((*prefix, (UnitaryGate(matrix), (0, 1)), C02, C01), 3)
            qc.global_phase += np.pi / 2 if prefix else 0
            out = BlockPairs(basis_gates=["u", "cx"])(qc)
            self.assertEqual(Operator(out), Operator(qc))
            outputs.append(out)
        self.assertEqual(outputs[0].num_nonlocal_gates(), outputs[1].num_nonlocal_gates())
        self.assertEqual(Operator(outputs[0]), Operator(outputs[1]))

    @data(*product(("current", "candidate"), (0, 1)))
    @unpack
    def test_inexact_synthesis(self, kind, index):
        qc = GAPS["z_gap"].copy()
        first, second = bp._SWAP, CXGate().to_matrix()
        matrices = (first, second) if kind == "current" else (second @ first, second @ second)
        rejected, decompose = matrices[index].tobytes(), bp._DECOMPOSER
        invalid = circuit_to_dag(build((("x", (0,)),), 2, phase=0))

        def synthesis(matrix, use_dag):
            return invalid if matrix.tobytes() == rejected else decompose(matrix, use_dag=use_dag)

        with patch.object(bp, "_DECOMPOSER", side_effect=synthesis) as mock:
            if kind == "current":
                self.assertEqual(self.pass_(qc), qc)
            else:
                # The cheapest helper gate is CX: the candidates are CX; SWAP and the identity.
                block, partner = (bp._Block((0, 1), m, []) for m in (first, second))
                self.assertFalse(self.pass_._improve(block, partner, ([], [])))
                self.assertFalse(block.changed or partner.changed)
                self.assertIs(block.matrix, first)
        self.assertIn(rejected, [call.args[0].tobytes() for call in mock.call_args_list])

    @data((1e-6, True), (2e-6, False))
    @unpack
    def test_synthesis_phase_boundary(self, phase, verified):
        # The phase-sensitive error of exp(i * phase) I against I is about 0.8 * phase**2.
        synthesis = circuit_to_dag(QuantumCircuit(2, global_phase=phase))
        with patch.object(bp, "_DECOMPOSER", return_value=synthesis):
            self.assertEqual(self.pass_._verified(np.eye(4)), verified)

    @data((2.4e-9, True), (2.6e-9, False))
    @unpack
    def test_synthesis_unitary_boundary(self, excess, verified):
        # (1 + excess) I is about 4 * excess from unitary; UnitaryGate allows 1e-8.
        synthesis = circuit_to_dag(QuantumCircuit(2))
        with patch.object(bp, "_DECOMPOSER", return_value=synthesis):
            self.assertEqual(self.pass_._verified((1 + excess) * np.eye(4)), verified)

    @data(
        (0, 0, 0, 0),
        (np.pi / 4, 0, 0, 1),
        (0.3, 0.2, 0, 2),
        (np.pi / 4, np.pi / 4, 0, 2),
        (0.3, 0.2, 1e-9, 2),
        (np.pi / 8, np.pi / 8, 1.1e-6, 2),  # within 1e-12 of the two-CX case at c = 0
        (0.3, 0.2, 0.1, 3),
        (np.pi / 4, 0.2, 0.1, 3),
        (np.pi / 4, np.pi / 4, np.pi / 4, 3),
    )
    def test_cx_lower_bound(self, case):
        matrix = entangler(tuple(-2 * angle for angle in case[:3]))
        self.assertEqual(bp._bound(matrix), case[3])
        # A count can be below the bound only if its synthesis does not reproduce the matrix.
        if self.pass_._verified(matrix):
            self.assertLessEqual(case[3], self.pass_._cost(matrix))

    def test_lower_bound_skips_candidates(self):
        # Three CX per block bound every candidate of two generic blocks, as much as the pair costs.
        qc = QuantumCircuit(3)
        qc.unitary(random_unitary(4, seed=1), [0, 1])
        qc.rzz(0.4, 1, 2)
        qc.unitary(random_unitary(4, seed=2), [0, 1])
        with patch.object(bp, "_DECOMPOSER", wraps=bp._DECOMPOSER) as decompose:
            self.assertEqual(self.pass_(qc), qc)
        self.assertEqual(decompose.call_count, 2)  # the pair's own blocks alone

    @data(
        *(("weak", (0, 0, angle)) for angle in (0.2, 1e-3, 1e-5, 5e-6)),
        ("local", (0, 0, 0)),
        ("noncontrolled", (0.4, 0.5, 0.6)),
    )
    @unpack
    def test_push(self, kind, angles):
        matrix = entangler(angles, kind == "weak")
        for slot, rotation in enumerate((0.371, -0.419)):
            # A weak entangler keeps one axis per qubit, which is not a Pauli.
            axis = np.sin(rotation) * bp._PAULIS[0] + np.cos(rotation) * bp._PAULIS[2]
            ops = np.array([*bp._PAULIS, axis])
            kept, outs = bp._push(ops, matrix, slot)
            self.assertEqual(kept.tolist(), [kind == "local"] * 3 + [kind != "noncontrolled"])
            for op, out in zip(ops[kept], outs[kept]):
                # These operators cross exactly, so what comes out is their conjugate to round-off.
                residual = matrix @ bp._on(op, slot) @ matrix.conj().T - bp._on(out, slot)
                self.assertLessEqual(np.abs(residual).max(), 1e-12)
            if kind == "weak":
                np.testing.assert_allclose(outs[3], axis, rtol=0, atol=1e-12)
            # One call for several blocks gives each block's own result.
            table = bp._push(ops, np.array([bp._SWAP, matrix])[:, None], slot)
            self.assertEqual(table[0].tolist(), [[False] * 4, kept.tolist()])
            np.testing.assert_array_equal(table[1][1], outs)

    @data("unreadable", "spreads")
    def test_carry_stops(self, kind):
        blocker = (
            None if kind == "unreadable" else bp._Block((0, 1), entangler((0.4, 0.5, 0.6)), [])
        )
        gap = [blocker, bp._Block((0, 2), CXGate().to_matrix(), [])]
        with patch.object(bp, "_push", wraps=bp._push) as push:
            starts, ends = self.pass_._carry(gap, 0)
        self.assertEqual((len(starts), len(ends)), (0, 0))
        self.assertEqual(push.call_count, int(kind == "spreads"))

    def test_consolidated(self):
        def consolidated(qc):
            dag = circuit_to_dag(qc)
            wire_of = {qubit: wire for wire, qubit in enumerate(dag.qubits)}
            runs = {}
            for run in dag.collect_2q_runs():
                first = next(node for node in run if node.num_qubits == 2)
                runs.setdefault(tuple(sorted(wire_of[q] for q in first.qargs)), []).append(run)
            ids = {
                wires: [[node._node_id for node in run] for run in on_pair]
                for wires, on_pair in runs.items()
            }
            return dag, runs, bp._consolidated(dag, ids, wire_of)

        # The run CX; CX on (0, 1) is the identity and leaves the copy, so that pair is read by
        # _product.  The matrices of the other pairs come from the copy and agree with _product.
        dag, runs, matrices_of = consolidated(GAPS["identity_run"])
        self.assertEqual(sorted(matrices_of), [(0, 2), (0, 3)])
        for wires, matrices in matrices_of.items():
            slot_of = {dag.qubits[wire]: slot for slot, wire in enumerate(wires)}
            self.assertEqual(len(matrices), len(runs[wires]))
            for run, matrix in zip(runs[wires], matrices):
                np.testing.assert_allclose(matrix, bp._product(run, slot_of), rtol=0, atol=1e-14)
        blocks, _, _ = bp._collect(dag)
        self.assertEqual([block.wires for block in blocks].count((0, 1)), 3)
        np.testing.assert_array_equal(blocks[0].matrix, np.eye(4))
        # A gate of the circuit named like the copy's blocks keeps its pair of wires out.  Here
        # it is in no run, and with the identity run gone the copy has one such name per run.
        opaque = Gate("unitary", 2, [Parameter("angle")])
        qc = build((C01, C01, (opaque, (0, 1)), C02, C01), 3)
        _, runs, matrices_of = consolidated(qc)
        self.assertEqual((len(runs[0, 1]), sorted(matrices_of)), (2, [(0, 2)]))
        self.assertEqual(self.pass_(qc), qc)

    @data(*product((1, 2), (False, True)))
    @unpack
    def test_custom_gate(self, width, defined):
        gate = Gate("custom", width, [])
        if defined:
            gate = build((("x", (0,)),), width, phase=0).to_gate()
        qc = build((), 3)
        qc.append(gate, [1] if width == 1 else [0, 1])
        qc.unitary(CZGate().to_matrix(), [0, 1])
        qc.cx(1, 2)
        qc.cz(0, 1)
        out = self.pass_(qc)
        self.assertEqual(out, qc)
        if defined:
            self.assertEqual(Operator(out), Operator(qc))

    def test_custom_gate_with_matrix(self):
        # A gate that is neither standard nor a UnitaryGate is not read, even with a matrix:
        # as a CZ it would cancel against the later one.
        class Custom(Gate):
            def __init__(self):
                super().__init__("custom", 2, [])

            def __array__(self, dtype=None, copy=None):
                return CZGate().to_matrix()

        qc = build(((Custom(), (0, 1)), C02, ("cz", (0, 1))), 3)
        self.assertEqual(self.pass_(qc), qc)

    def test_custom_run_does_not_hide_later_pair(self):
        custom = QuantumCircuit(2, name="custom")
        custom.h(0)
        qc = build((C01, (custom.to_gate(), (0, 1)), C02, *PAIR), 3)
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(out.count_ops().get("custom"), 1)
        self.assertNotIn("swap", out.count_ops())
        self.assertLess(cx_count(out), cx_count(qc))

    @data(None, ["u", "cx"])
    def test_bound_integer_in_run(self, basis):
        # QPY v16 stores this bound angle as an integer. The RZ node can then lack a matrix
        # even though collect_2q_runs includes it. The later SWAP/CX pair still improves.
        angle = Parameter("angle")
        qc = build((C01, ("rz", (1,), angle.bind({angle: 1})), C02, *PAIR), 3)
        out = BlockPairs(basis_gates=basis)(qpy_v16_roundtrip(qc))
        self.assertEqual(Operator(out), Operator(qc))
        self.assertLess(cx_count(out), cx_count(qc))

    def test_bound_integer_inside_control_flow(self):
        angle = Parameter("angle")
        qc = build(PAIR)
        with qc.if_test((qc.clbits[0], True)):
            qc.rz(angle.bind({angle: 1}), 3)
        loaded = qpy_v16_roundtrip(qc)
        out = BlockPairs(basis_gates=["u", "cx"])(loaded)
        self.assertNotIn("swap", out.count_ops())
        self.assertEqual(
            out.get_instructions("if_else")[0].operation.blocks,
            loaded.get_instructions("if_else")[0].operation.blocks,
        )

    @data(None, ("u", "cx"))
    def test_chained_rewrites(self, basis):
        qc = GAPS["touched_merged"].copy()
        with (
            patch.object(bp, "_collect", wraps=bp._collect) as collect,
            patch.object(Optimize1q, "run", autospec=True, side_effect=Optimize1q.run) as optimize,
        ):
            out = BlockPairs(basis_gates=None if basis is None else list(basis))(qc)
        self.assertEqual((collect.call_count, optimize.call_count), (1, int(basis is not None)))
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(cx_count(out), 3)

    def test_second_sweep(self):
        # The pair on (1, 2) comes first in a sweep and improves only after the pair on (0, 1).
        qc = build((C02, ("cz", (2, 1)), C21, ("cz", (0, 1)), C21, C01), 3)
        out = self.pass_(qc)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual((cx_count(qc), cx_count(out)), (5, 3))

    @data(bp._MAX_GAP, bp._MAX_GAP + 1)
    def test_gap_limit(self, length):
        qc = build((SWAP, *(("cx", (0, 2 + i % 2)) for i in range(length)), C01))
        original = self.pass_._improve

        def improve(block, partner, gaps):
            return original(block, partner, gaps) if block.wires == (0, 1) else False

        with patch.object(self.pass_, "_improve", side_effect=improve):
            out = self.pass_(qc)
        self.assertEqual(Operator(out), Operator(qc))
        if length == bp._MAX_GAP:
            self.assertLess(cx_count(out), cx_count(qc))
        else:
            self.assertEqual(out, qc)

    def test_near_identity_run(self):
        # The RXX gate has an infidelity of 8e-13, which RemoveIdentityEquivalent would accept,
        # but it moves Z by an infidelity of 3.2e-12, beyond _INFIDELITY_TOL.
        witness = (("cz", (0, 1)), ("rxx", (0, 2), -2e-6), ("cz", (0, 1)))
        qc = build(witness, 3)
        self.assertEqual(self.pass_(qc), qc)
        qc = build((*witness, ("swap", (3, 4)), ("cx", (3, 5)), ("cx", (3, 4))), 6)
        out = self.pass_(qc)
        self.assertEqual(out.count_ops()["cz"], 2)
        self.assertLess(cx_count(out), cx_count(qc))
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-9)

    def test_synthesis_failure_on_single_precision_endpoint(self):
        # UnitaryGate accepts this single-precision CU, but its rounded matrix cannot be priced.
        matrix = lib.CUGate(0.31, 0.41, 0.51, 0).to_matrix().astype(np.complex64)
        qc = build(((UnitaryGate(matrix), (0, 1)), C02, ("cz", (0, 1))), 3)
        self.assertEqual(self.pass_(qc), qc)

    def test_roundoff_in_long_gap(self):
        # The accumulated rotations can make the synthesis of a trial helper fail.
        qc = QuantumCircuit(3)
        qc.cz(0, 1)
        qc.cx(0, 2)
        for _ in range(1600):
            qc.rz(0.1, 0)
        qc.cz(0, 1)
        out = BlockPairs(basis_gates=["u", "cx"])(qc)
        self.assertLessEqual(out.num_nonlocal_gates(), qc.num_nonlocal_gates())
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-10)

    def test_gap_must_preserve_product(self):
        # UnitaryGate accepts this near-unitary U. On wire 0, U X U† = X but U X != X U.
        scale = 1 + 1e-6
        reverse_cx = bp._SWAP @ CXGate().to_matrix() @ bp._SWAP
        gap = UnitaryGate(reverse_cx @ np.kron(np.eye(2), np.diag([scale, 1 / scale])))
        endpoints = ("cx", (1, 0))
        qc = build((endpoints, (gap, (0, 2)), endpoints), 3)
        self.assertEqual(self.pass_(qc), qc)

    def test_near_unitary_gap_preserves_inverse(self):
        # A scaled identity commutes with the helper but scales the projected Pauli.
        # With the final H, the replacement can pass UnitaryGate validation and fail inversion.
        gap = UnitaryGate((1 + 1e-7) * np.eye(4))
        endpoint = ("cz", (0, 1))
        qc = build((endpoint, (gap, (0, 2)), endpoint, ("h", (1,))), 3)
        self.assertEqual(Operator(self.pass_(qc).inverse()), Operator(qc.inverse()))

    def test_near_unitary_endpoint_keeps_valid_gates(self):
        # Combining H with an accepted diagonal scaling can give nonorthogonal columns.
        scale = 1 + 1e-7
        diagonal = UnitaryGate(np.diag([scale, 1 / scale]))
        qc = build((H0, (diagonal, (0,)), C01, C02, C01), 3)
        for instruction in self.pass_(qc).get_instructions("unitary"):
            self.assertTrue(Operator(instruction.operation).is_unitary())

    @data(
        (None, True),
        (2e-15, True),
        (np.sqrt(bp._INFIDELITY_TOL), True),
        (2 * np.sqrt(bp._INFIDELITY_TOL), False),
    )
    @unpack
    def test_near_identity_run_boundary(self, angle, rewritten):
        # The run CX; CX is the identity, and RXX(angle) moves Z by an infidelity of
        # 0.8 angle**2: a gap block near the identity is judged by _INFIDELITY_TOL like any other.
        gap = (C02, C02) if angle is None else (("rxx", (0, 2), angle),)
        qc = build((("cz", (0, 1)), *gap, ("cz", (0, 1))), 3)
        out = self.pass_(qc)
        if not rewritten:
            self.assertEqual(out, qc)
            return
        self.assertLess(cx_count(out), cx_count(qc))
        # Moving the CZ gates across RXX(angle) changes entries by up to the angle.
        tolerance = 1e-9 + (angle or 0)
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=tolerance)

    def test_idle(self):
        dag = circuit_to_dag(GAPS["incompatible"].copy())
        original, sentinel = copy.deepcopy(dag), object()
        self.pass_.property_set["block_list"] = self.pass_.property_set["run_list"] = sentinel
        self.assertIs(self.pass_.run(dag), dag)
        self.assertEqual(dag, original)
        for name in ("block_list", "run_list"):
            self.assertIs(self.pass_.property_set[name], sentinel)

    @data(
        {"target": DISCRETE},  # qubit 1 has only h and t
        {"target": MISSING},  # qubit 1 has no single-qubit gate
        {"target": FIXED},  # rz has a fixed angle
        {"target": BOUNDED},  # rz has angle bounds
        {"target": OPAQUE},  # cx is not the standard gate
        {"basis_gates": ["h", "t", "tdg", "cx"]},  # no Euler basis
        {"basis_gates": ["u"]},  # no two-qubit gate
        {"basis_gates": ["u", "cz", "rzz"]},  # rzz is not cx, cz or ecr
        {"basis_gates": ["u", "iswap"]},  # nor is iswap
        {"basis_gates": ["u", "cx", "custom"]},  # custom is not a standard gate
    )
    def test_unsupported_native_gates(self, config):
        # Without the check, each of these raises or writes gates that the target or basis lacks.
        dag = circuit_to_dag(build(PAIR, 3))
        with patch.object(bp, "_collect", wraps=bp._collect) as collect:
            self.assertIs(BlockPairs(**config).run(dag), dag)
        collect.assert_not_called()
        self.assertEqual(dag, circuit_to_dag(build(PAIR, 3)))

    @data((lib.XGate(), "sx"), (Gate("u", 1, []), "u"))
    @unpack
    def test_target_shadows_euler_gate(self, gate, name):
        target = Target(num_qubits=3)
        target.add_instruction(CXGate())
        target.add_instruction(lib.RZGate(Parameter("theta")))
        if name == "u":
            # A second, valid Euler basis does not prevent synthesis from choosing u.
            target.add_instruction(lib.SXGate())
        target.add_instruction(gate, name=name)
        qc = build(FIVE_CX, 3)
        self.assertEqual(BlockPairs(target)(qc), qc)

    @data((PAIR, ["u", "cx"]), (PAIR, ["u", "cx", "if_else"]), (FIVE_CX, ["u", "cx"]))
    @unpack
    def test_basis_gates(self, gates, basis):
        qc = build(gates, 3)
        out = PassManager([BlockPairs(basis_gates=basis)]).run(qc)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})

    def test_target_takes_precedence(self):
        target = GenericBackendV2(3, basis_gates=["u", "cx"], seed=1).target
        qc = build(FIVE_CX, 3)
        out = BlockPairs(target, basis_gates=["u", "iswap"], coupling_map=CouplingMap([(1, 2)]))(qc)
        self.assertEqual(out, BlockPairs(target)(qc))
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(out.count_ops()["cx"], 3)

    @data(0, None)
    def test_target_without_qubit_count(self, num_qubits):
        # Such a target has its gates on any qubits.
        target = Target(num_qubits=num_qubits)
        target.add_instruction(UGate(*(Parameter(n) for n in "abc")))
        target.add_instruction(CXGate())
        qc = build(FIVE_CX, 3)
        out = BlockPairs(target)(qc)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})

    def test_target_with_two_qubit_barrier(self):
        target = Target(num_qubits=3)
        target.add_instruction(UGate(*(Parameter(n) for n in "abc")))
        target.add_instruction(CXGate())
        target.add_instruction(Barrier(2))
        qc = build(FIVE_CX, 3)
        out = BlockPairs(target)(qc)
        self.assertEqual(out.count_ops()["cx"], 3)
        self.assertEqual(Operator(out), Operator(qc))

    def test_qubit_without_gates(self):
        # A target gives no gates to a faulty qubit, here qubit 0.  Pairs on the other qubits are
        # still rewritten, without the single-qubit cleanup: it fails on the body, whose wire 0 it
        # reads as qubit 0.  A circuit that needs qubit 0 comes back unchanged.
        target = Target(num_qubits=4)
        working = {(qubit,): None for qubit in (1, 2, 3)}
        target.add_instruction(UGate(*(Parameter(n) for n in "abc")), working)
        target.add_instruction(CXGate(), {(1, 2): None, (2, 1): None, (1, 3): None})
        qc = build((C12, C21, C12, ("cx", (1, 3)), C12))
        with qc.if_test((qc.clbits[0], True)):
            qc.u(0.1, 0.2, 0.3, 3)
            qc.u(0.3, 0.2, 0.1, 3)
        out = BlockPairs(target)(qc)
        self.assertEqual(out.count_ops()["cx"], 3)
        self.assertEqual(out.data[-1], qc.data[-1])
        self.assertEqual(Operator(without_conditional(out)), Operator(without_conditional(qc)))
        check = GatesInBasis(target=target)
        check(without_conditional(out))
        self.assertTrue(check.property_set["all_gates_in_basis"])
        self.assertEqual(BlockPairs(target)(build(FIVE_CX)), build(FIVE_CX))

    @data({}, {"basis_gates": []}, {"coupling_map": CouplingMap([(0, 1)])})
    def test_no_native_gates(self, config):
        # With neither a target nor basis gates, the changed blocks stay UnitaryGate instructions.
        qc = build(PAIR, 3)
        out = BlockPairs(**config)(qc)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(out.count_ops(), {"unitary": 2, "cx": 1})

    @data((1.0, 3), (0.0, 1))
    @unpack
    def test_approximation_degree(self, degree, count):
        # The degree does not affect the search, which costs blocks by exact synthesis.  It
        # reaches the synthesis that writes the changed blocks: at 0.0 they keep no CX.
        out = BlockPairs(basis_gates=["u", "cx"], approximation_degree=degree)(build(FIVE_CX, 3))
        self.assertEqual(out.count_ops()["cx"], count)

    @data(([(1, 0), (0, 2)], True), ([(0, 2)], False))
    @unpack
    def test_coupling_map(self, edges, coupled):
        # Without a target, a CX is written only in a direction that the coupling map has.
        # A discarded rewrite leaves the H gate too, which the cleanup would turn into u.
        qc = build((*PAIR, ("h", (2,))), 3)
        out = BlockPairs(basis_gates=["u", "cx"], coupling_map=CouplingMap(edges))(qc)
        if not coupled:
            self.assertEqual(out, qc)
            return
        self.assertEqual(Operator(out), Operator(qc))
        wires = [tuple(out.find_bit(q).index for q in item.qubits) for item in out.data]
        self.assertEqual([pair for pair in wires if len(pair) == 2], [(1, 0), (1, 0), (0, 2)])
        self.assertNotIn("h", out.count_ops())

    def test_angle_bounds_in_synthesis(self):
        # The pair gets cheaper, but synthesis for MIXED writes u gates outside their bounds.
        qc = build(FIVE_CX, 3)
        self.assertEqual(cx_count(self.pass_(qc)), 3)
        self.assertEqual(BlockPairs(target=MIXED)(qc), qc)

    @data(False, True)
    def test_heterogeneous_endpoints(self, integer):
        # Synthesis takes the Euler basis of qubit 0 and writes u on qubit 1, which lacks it.
        # No cleanup may be relied on to repair that: a bound integer from QPY v16 prevents it.
        angle = Parameter("angle")
        qc = with_conditional(build(FIVE_CX, 3), angle.bind({angle: 1}) if integer else 0.4)
        qc = qpy_v16_roundtrip(qc) if integer else qc
        self.assertEqual(BlockPairs(target=HETEROGENEOUS)(qc), qc)

    def test_heterogeneous_cleanup(self):
        # Qubits 0 and 2 both have u, so the rewrite is supported.  The single-qubit cleanup
        # would read wire 0 of the body as physical qubit 0 and write u on qubit 1.
        qc = with_conditional(build(FIVE_CX_02, 3))
        out = BlockPairs(target=HETEROGENEOUS)(qc)
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3, "if_else": 1})
        self.assertEqual(out.data[-1], qc.data[-1])
        self.assertEqual(Operator(without_conditional(out)), Operator(without_conditional(qc)))
        check = GatesInBasis(target=HETEROGENEOUS)
        check(out)
        self.assertTrue(check.property_set["all_gates_in_basis"])

    @data(None, 0)
    def test_cleanup_respects_alias_on_unsized_target(self, num_qubits):
        # The target has no rx gate for any angle, only the one that it names rx_pi2.
        target = Target(num_qubits=num_qubits)
        target.add_instruction(lib.RXGate(np.pi / 2), name="rx_pi2")
        target.add_instruction(lib.RZGate(Parameter("theta")))
        target.add_instruction(lib.SXGate())
        target.add_instruction(CXGate())
        qc = build(FIVE_CX, 3)
        out = BlockPairs(target)(qc)
        self.assertEqual(out.count_ops()["cx"], 3)
        self.assertLessEqual(set(out.count_ops()), set(target.operation_names))
        self.assertEqual(Operator(out), Operator(qc))

    def test_unsupported_block_discards_every_rewrite(self):
        # Both pairs get cheaper, but the target has no two-qubit gate on qubits 3 and 4.
        target = Target(num_qubits=5)
        target.add_instruction(UGate(*(Parameter(n) for n in "abc")))
        target.add_instruction(CXGate(), {(0, 1): None, (0, 2): None, (3, 2): None})
        other = (("swap", (3, 4)), ("cx", (3, 2)), ("cx", (3, 4)))
        supported, both = build(PAIR, 5), build((*PAIR, *other, ("h", (2,))), 5)
        out = BlockPairs(target)(supported)
        self.assertEqual(Operator(out), Operator(supported))
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})
        self.assertEqual(BlockPairs(target)(both), both)

    @data(4, 5, 6)
    def test_routed(self, qubits):
        qc = random_circuit(qubits, 10, max_operands=2, seed=120 + qubits)
        qc.global_phase = 0.37
        coupling = CouplingMap.from_line(qubits)
        manager = preset(2, basis_gates=["u", "cx"], coupling_map=coupling, seed_transpiler=11)
        routed = manager.run(qc)
        out = BlockPairs(basis_gates=["u", "cx"])(routed)
        self.assertEqual(Operator(out), Operator(routed))
        self.assertEqual(Operator.from_circuit(routed), Operator(qc))
        self.assertLessEqual(out.num_nonlocal_gates(), routed.num_nonlocal_gates())
        self.assertNotIn("unitary", out.count_ops())
