# This code is part of Qiskit.
#
# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test the OptimizeLinearBlocks pass"""

import unittest.mock
from collections import Counter

import numpy as np
from ddt import data, ddt

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import CXGate, UGate, n_local
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, InstructionProperties, Target
from qiskit.transpiler.passes import OptimizeLinearBlocks
from test import QiskitTestCase


def _cx_circuit(num_qubits, pairs):
    qc = QuantumCircuit(num_qubits)
    for pair in pairs:
        qc.cx(*pair)
    return qc


def _full_layer(num_qubits):
    return _cx_circuit(
        num_qubits, [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits)]
    )


def _two_qubit_depth(qc):
    return qc.depth(lambda instruction: len(instruction.qubits) > 1)


def _cx_pairs(qc):
    return Counter(
        tuple(qc.find_bit(qubit).index for qubit in instruction.qubits)
        for instruction in qc.get_instructions("cx")
    )


@ddt
class TestOptimizeLinearBlocks(QiskitTestCase):
    """Test the OptimizeLinearBlocks pass."""

    @data(3, 4, 6, 8)
    def test_full_entanglement_layer(self, num_qubits):
        """A layer with a CX gate for every pair of qubits becomes a ladder."""
        qc = _full_layer(num_qubits)
        out = OptimizeLinearBlocks()(qc)
        self.assertEqual(out.count_ops(), {"cx": num_qubits - 1})
        self.assertEqual(Operator(out), Operator(qc))

    def test_two_qubit_run(self):
        """A run of CX gates on two qubits is reduced, also inside a larger block."""
        qc = _cx_circuit(2, [(0, 1), (1, 0), (0, 1), (1, 0)])
        self.assertEqual(OptimizeLinearBlocks()(qc), _cx_circuit(2, [(1, 0), (0, 1)]))

        qc = _cx_circuit(2, [(0, 1), (0, 1)])
        self.assertEqual(OptimizeLinearBlocks()(qc), QuantumCircuit(2))

        qc = _cx_circuit(3, [(1, 2), (0, 1), (1, 0), (0, 1), (1, 0), (2, 1)])
        out = OptimizeLinearBlocks()(qc)
        self.assertLessEqual(out.count_ops()["cx"], 4)
        self.assertEqual(Operator(out), Operator(qc))

    @data(*range(40))
    def test_random_circuits(self, seed):
        """The pass preserves the circuit and no metric becomes worse."""
        rng = np.random.default_rng(seed)
        num_qubits = int(rng.integers(2, 7))
        qc = QuantumCircuit(num_qubits)
        for _ in range(60):
            kind = rng.random()
            pair = [int(qubit) for qubit in rng.choice(num_qubits, 2, replace=False)]
            if kind < [0.7, 0.85][seed % 2]:
                qc.cx(*pair)
            elif kind < 0.93:
                getattr(qc, ["h", "t"][int(rng.integers(2))])(pair[0])
            elif kind < 0.97:
                qc.cp(0.3, *pair)
            else:
                qc.barrier(pair)
        out = OptimizeLinearBlocks()(qc)
        self.assertEqual(Operator(out), Operator(qc))
        self.assertLessEqual(out.size(), qc.size())
        self.assertLessEqual(out.depth(), qc.depth())
        self.assertLessEqual(_two_qubit_depth(out), _two_qubit_depth(qc))
        self.assertLessEqual(_cx_pairs(out), _cx_pairs(qc))

    def test_does_not_add_qubit_pairs(self):
        """A shorter block is rejected if it uses new pairs of qubits."""
        # This is equal to cx(1, 0) cx(1, 2).
        qc = _cx_circuit(3, [(0, 2), (1, 0), (0, 2)])
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    def test_does_not_add_directions(self):
        """A shorter block is rejected if it uses a new direction."""
        # This is equal to cx(1, 0) cx(2, 1) cx(0, 2) cx(0, 1).
        qc = _cx_circuit(3, [(0, 1), (1, 2), (2, 0), (0, 1), (1, 0)])
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    def test_does_not_increase_two_qubit_depth(self):
        """A shorter block is rejected if it increases the two-qubit depth."""
        qc = _cx_circuit(4, [(1, 2), (0, 3), (0, 2), (1, 0), (3, 2)])
        qc.t(2)
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    def test_does_not_increase_depth(self):
        """A shorter block is rejected if only the total depth increases, even if the block itself
        is not deeper."""
        qc = QuantumCircuit(3)
        qc.cx(2, 0)
        qc.t(1)
        qc.cx(2, 1)
        qc.t(2)
        qc.cx(1, 0)
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    @data("clbit", "var")
    def test_classical_dependencies_count_towards_depth(self, kind):
        """A shorter block is rejected if it increases the depth of a path through classical data."""

        def circuit(connected):
            qc = QuantumCircuit(4, 2)
            conditions = (
                [(0, True), (1, True)]
                if kind == "clbit"
                else [qc.add_var("a", False), qc.add_var("b", False)]
            )
            for _ in range(4):
                qc.t(3)
            with qc.if_test(conditions[0 if connected else 1]):
                qc.x(3)
            with qc.if_test(conditions[0]):
                qc.x(1)
            qc.cx(0, 2)
            qc.cx(0, 1)
            qc.t(0)
            qc.cx(1, 2)
            return qc

        out = OptimizeLinearBlocks()(circuit(connected=False))
        self.assertEqual(out.count_ops()["cx"], 2)
        qc = circuit(connected=True)
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    def test_directives_do_not_count_towards_depth(self):
        """A shorter block is rejected if the original circuit is only deeper due to a barrier."""
        qc = QuantumCircuit(3)
        qc.t(0)
        qc.cx(1, 2)
        qc.cx(1, 0)
        qc.cx(2, 0)
        qc.barrier(0, 2)
        qc.t(1)
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    def test_uses_best_candidate(self):
        """The different ways to synthesize a block need two or three CX gates here."""
        qc = _cx_circuit(3, [(0, 1), (0, 2), (1, 2), (0, 2)])
        out = OptimizeLinearBlocks()(qc)
        self.assertEqual(out.count_ops(), {"cx": 2})
        self.assertEqual(Operator(out), Operator(qc))

    def test_other_gates(self):
        """Only standard CX gates without a label are part of a block."""
        custom = Gate("cx", 2, [])
        custom.definition = QuantumCircuit(2)
        custom.definition.cz(0, 1)
        labelled = CXGate(label="calibrated")
        open_control = CXGate(ctrl_state=0)
        for gate in (custom, labelled, open_control):
            with self.subTest(gate=gate):
                qc = QuantumCircuit(3)
                for pair in ((0, 1), (0, 2), (1, 2)):
                    qc.append(gate, pair)
                self.assertEqual(OptimizeLinearBlocks()(qc), qc)

                qc = _full_layer(3)
                qc.append(gate, (0, 1))
                qc.compose(_full_layer(3), inplace=True)
                out = OptimizeLinearBlocks()(qc)
                self.assertEqual(sum(_cx_pairs(out).values()), 4 + (gate.name == "cx"))
                self.assertIn(gate, [instruction.operation for instruction in out.data])
                self.assertEqual(Operator(out), Operator(qc))

    def test_barriers_and_measurements(self):
        """Blocks do not extend across barriers and measurements."""
        qc = QuantumCircuit(3, 1)
        qc.cx(0, 1)
        qc.barrier()
        qc.cx(0, 2)
        qc.measure(1, 0)
        qc.cx(1, 2)
        self.assertEqual(OptimizeLinearBlocks()(qc), qc)

    def test_control_flow(self):
        """Blocks inside control flow are optimized."""
        qc = QuantumCircuit(4, 1)
        with qc.if_test((0, True)):
            qc.compose(_full_layer(4), inplace=True)
        out = OptimizeLinearBlocks()(qc)
        self.assertEqual(out.data[0].operation.blocks[0].count_ops(), {"cx": 3})

    def test_metadata(self):
        """The pass keeps names, registers, metadata and the global phase."""
        qc = _full_layer(3)
        qc.name = "layer"
        qc.metadata = {"key": "value"}
        qc.global_phase = 0.5
        out = OptimizeLinearBlocks()(qc)
        self.assertEqual(out.count_ops(), {"cx": 2})
        self.assertEqual(out.name, "layer")
        self.assertEqual(out.metadata, {"key": "value"})
        self.assertEqual(out.global_phase, 0.5)
        self.assertEqual(out.qregs, qc.qregs)

    def test_level3_full_entanglement(self):
        """Level 3 reduces full entanglement layers to ladders, also with free parameters."""
        qc = n_local(6, "ry", "cx", entanglement="full", reps=2)
        out = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
        self.assertEqual(out.count_ops()["cx"], 10)
        values = np.linspace(0.1, 2, qc.num_parameters)
        self.assertTrue(
            Operator.from_circuit(out.assign_parameters(values)).equiv(
                Operator(qc.assign_parameters(values))
            )
        )

    @data(0, 1, 2)
    def test_level3_keeps_two_qubit_gate_reduction(self, seed):
        """Level 3 returns the reduced circuit with 4 CX gates. Without the pass it returns 6 CX gates,
        because the two-qubit resynthesis adds single-qubit gates and makes the circuit deeper."""
        qc = QuantumCircuit(3)
        qc.cz(2, 1)
        qc.h(0)
        qc.cx(1, 0)
        qc.t(1)
        qc.cx(2, 0)
        qc.cp(2.6, 1, 0)
        out = transpile(
            qc,
            basis_gates=["cx", "rz", "sx", "x"],
            coupling_map=CouplingMap.from_line(3),
            optimization_level=3,
            seed_transpiler=seed,
        )
        self.assertEqual(out.count_ops()["cx"], 4)
        self.assertLessEqual(out.depth(), 11)
        self.assertTrue(Operator.from_circuit(out).equiv(Operator(qc)))

    def test_level3_keeps_layout(self):
        """Level 3 selects the same qubits as without the pass. If the pass ran before the last
        layout pass, the CX gates on qubits 2 and 3 would not be there anymore, and the search for a
        better layout would fail because of the idle qubits."""
        num_qubits = 9
        errors = {
            pair: 5e-2 if 1 <= min(pair) <= 4 else 1e-3
            for i in range(num_qubits - 1)
            for pair in ((i, i + 1), (i + 1, i))
        }
        target = Target(num_qubits=num_qubits)
        target.add_instruction(
            CXGate(), {pair: InstructionProperties(error=error) for pair, error in errors.items()}
        )
        target.add_instruction(
            UGate(*(Parameter(name) for name in "abc")),
            {(i,): InstructionProperties(error=0) for i in range(num_qubits)},
        )
        qc = QuantumCircuit(7)
        qc.cx(0, 1)
        qc.h(1)
        qc.cx(2, 3)
        qc.h(2)
        qc.cx(2, 3)
        qc.h(3)
        qc.cx(2, 3)
        qc.t(2)
        for _ in range(4):
            qc.cx(4, 5)
            qc.cx(5, 6)
        qc.h([4, 5, 6])

        def without_pass(self, dag):
            return dag

        out = transpile(qc, target=target, optimization_level=3, seed_transpiler=0)
        with unittest.mock.patch.object(OptimizeLinearBlocks, "run", without_pass):
            expected = transpile(qc, target=target, optimization_level=3, seed_transpiler=0)
        self.assertEqual(out.layout, expected.layout)
        self.assertEqual(out, OptimizeLinearBlocks()(expected))
        self.assertLess(out.count_ops()["cx"], expected.count_ops()["cx"])
