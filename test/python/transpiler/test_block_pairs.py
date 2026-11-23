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
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ddt import data, ddt, unpack

from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.circuit import library as lib
from qiskit.circuit.library import CXGate, CZGate, UGate, UnitaryGate
from qiskit.circuit.random import random_circuit
from qiskit.converters import circuit_to_dag
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import CouplingMap, PassManager, Target
from qiskit.transpiler import generate_preset_pass_manager as preset
from qiskit.transpiler.passes import CheckGateDirection, ConsolidateBlocks, UnitarySynthesis
from qiskit.transpiler.passes import CheckMap, Optimize1qGatesDecomposition as Optimize1q
from qiskit.transpiler.preset_passmanagers import _block_pairs as bp
from qiskit.transpiler.preset_passmanagers._block_pairs import _ResynthesizeBlockPairs as BlockPairs
from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePluginManager
from test import QiskitTestCase


def build(gates, qubits=4, phase=0.37):
    qc = QuantumCircuit(qubits, int(qubits > 2), global_phase=phase)
    for gate, wires, *params in gates:
        if isinstance(gate, Gate):
            qc.append(gate, wires)
        else:
            getattr(qc, gate)(*params, *wires)
    return qc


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
UNMODIFIED = {"noncontrolled", "incompatible", "measure", "barrier", "identity_run"}
GAPS = {name: build(gates, 5 if name == "touched_merged" else 4) for name, gates in GAPS.items()}


DISCRETE, MISSING, FIXED, BOUNDED = (Target(num_qubits=3) for _ in range(4))
for target in (DISCRETE, MISSING):
    target.add_instruction(UGate(*(Parameter(n) for n in "abc")), {(0,): None, (2,): None})
DISCRETE.add_instruction(lib.HGate(), {(1,): None})
DISCRETE.add_instruction(lib.TGate(), {(1,): None})
DISCRETE.add_instruction(CXGate(), {(0, 1): None, (1, 2): None})
MISSING.add_instruction(CXGate(), {(0, 2): None})
FIXED.add_instruction(lib.RZGate(0.5))
BOUNDED.add_instruction(lib.RZGate(Parameter("theta")), angle_bounds=[(-0.5, 0.5)])
for target in (FIXED, BOUNDED):
    target.add_instruction(lib.SXGate())
    target.add_instruction(CXGate())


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
            blocks, _ = bp._collect_units(circuit_to_dag(translated))
            self.assertEqual(
                sum(b.wires == (0, 1) for b in blocks), 3 if name == "several_runs" else 0
            )

    def test_captured_matrices(self):
        outputs = []
        # Issue 17443 captures, equal up to -iYY: num_basis_gates gives 2 and 0, both need 2 CX.
        for name in ("unperturbed", "perturbed"):
            matrix = np.load(Path(__file__).parent / "data/block_pairs" / f"{name}.npy")
            key = matrix.tobytes()
            self.assertEqual((self.pass_._cost(key, matrix), bp._bound(matrix)), (2, 2))
            self.assertTrue(self.pass_._certified(key, matrix))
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
                block, partner = (bp._Unit((0, 1), m, []) for m in (first, second))
                block.cost, partner.cost = 3, 1
                z, x = np.eye(3)[2], np.eye(3)[0]
                left, right = ([(z, z)], 1), ([(x, x)], 2)
                self.assertIsNone(self.pass_._cheapest_rewrite(block, partner, left, right))
        self.assertIn(rejected, [call.args[0].tobytes() for call in mock.call_args_list])
        if kind == "candidate":
            self.assertEqual(mock.call_count, 2)

    @data(
        *(("weak", (0, 0, angle), 1) for angle in (0.2, 1e-3, 1e-5, 1e-7)),
        ("local", (0, 0, 0), 3),
        ("noncontrolled", (0.4, 0.5, 0.6), 0),
        ("two_near_axes", (0.4 * bp._COMMUTE_ATOL,) * 2, 0),
    )
    @unpack
    def test_kept_axes(self, kind, angles, count):
        weak = kind == "weak"
        matrix = entangler(angles, weak)
        block = bp._Unit((0, 1), matrix, [])
        for slot, rotation in enumerate((0.371, -0.419)):
            carried = self.pass_._gap_axes([block], slot)
            self.assertEqual(0 if carried is None else len(carried[0]), count)
            if not count:
                continue
            before, after = np.array(carried[0]).transpose(1, 0, 2)
            for axes in (before, after):
                np.testing.assert_allclose(axes @ axes.T, np.eye(count), atol=1e-14, rtol=0)
                if weak:
                    expected = np.array([np.sin(rotation), 0, np.cos(rotation)])
                    self.assertAlmostEqual(abs(axes[0] @ expected), 1, places=12)
            probes = bp._PROBES[slot].reshape(3, 16)
            source, projected = ((axes @ probes).reshape(count, 4, 4) for axes in (before, after))
            residual = matrix @ source @ matrix.conj().T - projected
            self.assertLessEqual(np.linalg.norm(residual), bp._COMMUTE_ATOL)

    @data(
        (0, 0, 0, 0),
        (np.pi / 4, 0, 0, 1),
        (0.3, 0.2, 0, 2),
        (np.pi / 4, np.pi / 4, 0, 2),
        (0.3, 0.2, 1e-9, 2),
        (0.3, 0.2, 0.1, 3),
        (np.pi / 4, 0.2, 0.1, 3),
        (np.pi / 4, np.pi / 4, np.pi / 4, 3),
    )
    def test_invariant_bound(self, case):
        matrix = entangler(tuple(-2 * angle for angle in case[:3]))
        self.assertEqual(bp._bound(matrix), case[3])
        if self.pass_._certified(matrix.tobytes(), matrix):
            self.assertLessEqual(case[3], self.pass_._cost(matrix.tobytes(), matrix))

    def test_bound_skips_synthesis(self):
        qc = QuantumCircuit(3)
        qc.unitary(random_unitary(4, seed=1), [0, 1])
        qc.rzz(0.4, 1, 2)
        qc.unitary(random_unitary(4, seed=2), [0, 1])
        with patch.object(bp, "_DECOMPOSER", side_effect=AssertionError("Unnecessary synthesis")):
            self.assertEqual(self.pass_(qc), qc)

    @data("opaque", "rank_zero", "lazy_zero")
    def test_rank_stops_carry(self, kind):
        local = bp._Unit((0,), UGate(0.2, 0.3, 0.4).to_matrix(), [])
        matrix = None if kind == "opaque" else entangler((0.4, 0.5, 0.6))
        blocker = bp._Unit((0, 1), matrix, [])
        if kind == "rank_zero":
            self.pass_._classify([blocker])
        with patch.object(bp, "_kept_axes", wraps=bp._kept_axes) as classify:
            self.assertIsNone(self.pass_._gap_axes([local, blocker], 0))
        self.assertEqual(self.pass_._rotation_of, {})
        self.assertEqual(classify.call_count, int(kind == "lazy_zero"))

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

    @data(None, ("u", "cx"))
    def test_requeues(self, basis):
        qc = GAPS["touched_merged"].copy()
        with (
            patch.object(bp, "_collect_units", wraps=bp._collect_units) as collect,
            patch.object(Optimize1q, "run", autospec=True, side_effect=Optimize1q.run) as optimize,
        ):
            out = BlockPairs(basis_gates=None if basis is None else list(basis))(qc)
        self.assertEqual((collect.call_count, optimize.call_count), (1, int(basis is not None)))
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual(cx_count(out), 3)

    @data(bp._MAX_GAP, bp._MAX_GAP + 1)
    def test_gap_limit(self, length):
        qc = build((SWAP, *(("cx", (0, 2 + i % 2)) for i in range(length)), C01))
        original = self.pass_._rewrite

        def rewrite(block, partner, axes):
            return original(block, partner, axes) if block.wires == (0, 1) else False

        with patch.object(self.pass_, "_rewrite", side_effect=rewrite):
            out = self.pass_(qc)
        self.assertEqual(Operator(out), Operator(qc))
        if length == bp._MAX_GAP:
            self.assertLess(cx_count(out), cx_count(qc))
        else:
            self.assertEqual(out, qc)

    def test_removed_run(self):
        # ConsolidateBlocks removes the RXX gate (infidelity 5e-14) from its copy only.
        witness = (("cz", (0, 1)), ("rxx", (0, 2), -5e-7), ("cz", (0, 1)))
        qc = build(witness, 3)
        self.assertEqual(self.pass_(qc), qc)
        qc = build((*witness, ("swap", (3, 4)), ("cx", (3, 5)), ("cx", (3, 4))), 6)
        out = self.pass_(qc)
        self.assertEqual(out.count_ops()["cz"], 2)
        self.assertLess(cx_count(out), cx_count(qc))
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-9)

    @data((None, True), (1e-12, False), (2e-15, True))
    @unpack
    def test_removed_run_boundary(self, angle, rewritten):
        # ConsolidateBlocks removes the exact identity CX; CX from its copy, which is no change.
        # ConsolidateBlocks removes RXX(angle) from its copy;
        # entries are angle / 2 from the identity.
        gap = (C02, C02) if angle is None else (("rxx", (0, 2), angle),)
        qc = build((("cz", (0, 1)), *gap, ("cz", (0, 1))), 3)
        out = self.pass_(qc)
        if not rewritten:
            self.assertEqual(out, qc)
            return
        self.assertLess(cx_count(out), cx_count(qc))
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-9)

    def test_idle(self):
        dag = circuit_to_dag(GAPS["identity_run"].copy())
        original, sentinel = copy.deepcopy(dag), object()
        self.pass_.property_set["block_list"] = self.pass_.property_set["run_list"] = sentinel
        self.assertIs(self.pass_.run(dag), dag)
        self.assertEqual(dag, original)
        for name in ("block_list", "run_list"):
            self.assertIs(self.pass_.property_set[name], sentinel)

    @data(*product((2, 3), (None, "cx", "cz", "ecr")))
    @unpack
    def test_preset(self, level, basis):
        qc = GAPS["chain"].copy() if basis else build((H0, C01, ("rz", (1,), 0.3), C12), 3)
        line = CouplingMap.from_line(qc.num_qubits, bidirectional=False)
        backend = GenericBackendV2(qc.num_qubits, ["u", basis or "cx"], coupling_map=line, seed=1)
        target = backend.target
        manager = preset(
            level, target=target, seed_transpiler=11, initial_layout=None if basis else [0, 1, 2]
        )
        trace = []
        out = manager.run(qc, callback=lambda **kw: trace.append(kw["pass_"].name()))
        self.assertEqual(trace.count("_ResynthesizeBlockPairs"), 1)
        self.assertNotIn("CommutativeCancellation", trace[trace.index("_ResynthesizeBlockPairs") :])
        manager.post_optimization = None
        stock = manager.run(qc)
        expected = stock
        if basis:
            expected = BlockPairs(target=target, basis_gates=list(target.operation_names))(stock)
        self.assertEqual((out.data, out.global_phase), (expected.data, expected.global_phase))
        self.assertEqual(Operator.from_circuit(out), Operator(qc))
        self.assertLessEqual(out.num_nonlocal_gates(), stock.num_nonlocal_gates())
        self.assertNotIn("unitary", out.count_ops())
        checks = PassManager([CheckMap(target), CheckGateDirection(None, target)])
        checks.run(out)
        self.assertTrue(checks.property_set["is_swap_mapped"])
        self.assertTrue(checks.property_set["is_direction_mapped"])

    @data(
        {"optimization_level": 1},
        {"basis_gates": ["u", "cz", "rzz"]},
        {"unitary_synthesis_method": "sk"},
        {"translation_method": "external"},
        {"basis_gates": ["cx", "h", "t"]},
        *[{"approximation_degree": degree} for degree in (0.0, 0.9)],
        {"optimization_level": 2, "approximation_degree": 0.9},
        {"target": DISCRETE},
        {"target": MISSING, "optimization_level": 2},
        {"target": MISSING},
        {"target": FIXED},
        {"target": BOUNDED},
        {"optimization_method": "external"},
    )
    def test_disabled(self, config):
        basis = None if "target" in config else ["u", "cx"]
        with patch.object(
            PassManagerStagePluginManager, "get_passmanager_stage", return_value=PassManager()
        ):
            manager = preset(**{"optimization_level": 3, "basis_gates": basis, **config})
        self.assertIsNone(manager.post_optimization)

    @data(4, 5, 6)
    def test_routed(self, qubits):
        qc = random_circuit(qubits, 10, max_operands=2, seed=120 + qubits)
        qc.global_phase = 0.37
        coupling = CouplingMap.from_line(qubits)
        manager = preset(2, basis_gates=["u", "cx"], coupling_map=coupling, seed_transpiler=11)
        manager.post_optimization = None
        routed = manager.run(qc)
        out = BlockPairs(basis_gates=["u", "cx"])(routed)
        self.assertEqual(Operator(out), Operator(routed))
        self.assertEqual(Operator.from_circuit(routed), Operator(qc))
        self.assertLessEqual(out.num_nonlocal_gates(), routed.num_nonlocal_gates())
        self.assertNotIn("unitary", out.count_ops())
