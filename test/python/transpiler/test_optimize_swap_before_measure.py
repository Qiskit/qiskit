# This code is part of Qiskit.
#
# (C) Copyright IBM 2017, 2019.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test OptimizeSwapBeforeMeasure pass"""

import unittest

import numpy as np

from qiskit import QuantumRegister, QuantumCircuit, ClassicalRegister
from qiskit.circuit import Qubit
from qiskit.passmanager.flow_controllers import DoWhileController
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, Layout, CouplingMap
from qiskit.transpiler.passes import (
    ApplyLayout,
    BasicSwap,
    DAGFixedPoint,
    ElidePermutations,
    EnlargeWithAncilla,
    FullAncillaAllocation,
    OptimizeSwapBeforeMeasure,
    SabreSwap,
    SetLayout,
    TrivialLayout,
)
from qiskit.converters import circuit_to_dag
from test import QiskitTestCase


class TestOptimizeSwapBeforeMeasure(QiskitTestCase):
    """Test swap-followed-by-measure optimizations."""

    def test_optimize_1swap_1measure(self):
        """Remove a single swap
        qr0:--X--m--       qr0:----
              |  |
        qr1:--X--|--  ==>  qr1:--m-
                 |               |
        cr0:-----.--       cr0:--.-
        """
        qr = QuantumRegister(2, "qr")
        cr = ClassicalRegister(1, "cr")
        circuit = QuantumCircuit(qr, cr)
        circuit.swap(qr[0], qr[1])
        circuit.measure(qr[0], cr[0])
        dag = circuit_to_dag(circuit)

        expected = QuantumCircuit(qr, cr)
        expected.measure(qr[1], cr[0])

        pass_ = OptimizeSwapBeforeMeasure()
        after = pass_.run(dag)

        self.assertEqual(circuit_to_dag(expected), after)

    def test_optimize_1swap_2measure(self):
        """Remove a single swap affecting two measurements
        qr0:--X--m--         qr0:--m----
              |  |                 |
        qr1:--X--|--m   ==>  qr1:--|--m-
                 |  |              |  |
        cr0:-----.--|--      cr0:--|--.-
        cr1:--------.--      cr1:--.----
        """
        qr = QuantumRegister(2, "qr")
        cr = ClassicalRegister(2, "cr")
        circuit = QuantumCircuit(qr, cr)
        circuit.swap(qr[0], qr[1])
        circuit.measure(qr[0], cr[0])
        circuit.measure(qr[1], cr[1])
        dag = circuit_to_dag(circuit)

        expected = QuantumCircuit(qr, cr)
        expected.measure(qr[1], cr[0])
        expected.measure(qr[0], cr[1])

        pass_ = OptimizeSwapBeforeMeasure()
        after = pass_.run(dag)

        self.assertEqual(circuit_to_dag(expected), after)

    def test_optimize_3swap_3measure(self):
        """Remove three swaps affecting three measurements
                ┌─┐         ┌─┐             ┌─┐
        q_0: ─X─┤M├────X──X─┤M├     q_0: ───┤M├───
              │ └╥┘┌─┐ │  │ └╥┘          ┌─┐└╥┘┌─┐
        q_1: ─X──╫─┤M├─┼──┼──╫─     q_1: ┤M├─╫─┤M├
                 ║ └╥┘ │  │  ║  ==>      └╥┘ ║ └╥┘
        q_2: ────╫──╫──X──X──╫─     q_2: ─╫──╫──╫─
                 ║  ║        ║            ║  ║  ║
        c: 2/════╩══╩════════╩═     c: 2/═╩══╩══╩═
                 0  1        0            0  1  0
        """

        qc = QuantumCircuit(3, 2)
        qc.swap(0, 1)
        qc.measure(0, 0)
        qc.swap(0, 2)
        qc.measure(1, 1)
        qc.swap(0, 2)
        qc.measure(0, 0)
        dag = circuit_to_dag(qc)

        expected = QuantumCircuit(3, 2)
        expected.measure(1, 0)
        expected.measure(0, 1)
        expected.measure(1, 0)

        pass_ = OptimizeSwapBeforeMeasure()
        after = pass_.run(dag)

        self.assertEqual(circuit_to_dag(expected), after)

    def test_optimize_nswap_nmeasure(self):
        """Remove severals swap affecting multiple measurements
                            ┌─┐                                                   ┌─┐
        q_0: ─X──X─────X────┤M├─────────────────────────────────       q_0: ──────┤M├───────────────
              │  │     │    └╥┘         ┌─┐                                    ┌─┐└╥┘
        q_1: ─X──X──X──X──X──╫─────X────┤M├─────────────────────       q_1: ───┤M├─╫────────────────
                    │     │  ║     │    └╥┘      ┌─┐                        ┌─┐└╥┘ ║
        q_2: ───────X──X──X──╫──X──X─────╫──X────┤M├────────────       q_2: ┤M├─╫──╫────────────────
                       │     ║  │        ║  │    └╥┘┌─┐                     └╥┘ ║  ║    ┌─┐
        q_3: ─X─────X──X─────╫──X──X──X──╫──X─────╫─┤M├─────────       q_3: ─╫──╫──╫────┤M├─────────
              │     │        ║     │  │  ║        ║ └╥┘┌─┐                   ║  ║  ║    └╥┘      ┌─┐
        q_4: ─X──X──X──X─────╫──X──X──X──╫──X─────╫──╫─┤M├──────  ==>  q_4: ─╫──╫──╫─────╫───────┤M├
                 │     │     ║  │        ║  │     ║  ║ └╥┘┌─┐                ║  ║  ║ ┌─┐ ║       └╥┘
        q_5: ────X──X──X──X──╫──X──X─────╫──X──X──╫──╫──╫─┤M├───       q_5: ─╫──╫──╫─┤M├─╫────────╫─
                    │     │  ║     │     ║     │  ║  ║  ║ └╥┘┌─┐             ║  ║  ║ └╥┘ ║ ┌─┐    ║
        q_6: ─X──X──X──X──X──╫──X──X─────╫─────X──╫──╫──╫──╫─┤M├       q_6: ─╫──╫──╫──╫──╫─┤M├────╫─
              │  │     │     ║  │ ┌─┐    ║        ║  ║  ║  ║ └╥┘             ║  ║  ║  ║  ║ └╥┘┌─┐ ║
        q_7: ─X──X─────X─────╫──X─┤M├────╫────────╫──╫──╫──╫──╫─       q_7: ─╫──╫──╫──╫──╫──╫─┤M├─╫─
                             ║    └╥┘    ║        ║  ║  ║  ║  ║              ║  ║  ║  ║  ║  ║ └╥┘ ║
        c: 8/════════════════╩═════╩═════╩════════╩══╩══╩══╩══╩═       c: 8/═╩══╩══╩══╩══╩══╩══╩══╩═
                             0     7     1        2  3  4  5  6              0  1  2  3  4  5  6  7
        """
        circuit = QuantumCircuit(8, 8)
        circuit.swap(3, 4)
        circuit.swap(6, 7)
        circuit.swap(0, 1)
        circuit.swap(6, 7)
        circuit.swap(4, 5)
        circuit.swap(0, 1)
        circuit.swap(5, 6)
        circuit.swap(3, 4)
        circuit.swap(1, 2)
        circuit.swap(6, 7)
        circuit.swap(4, 5)
        circuit.swap(2, 3)
        circuit.swap(0, 1)
        circuit.swap(5, 6)
        circuit.swap(1, 2)
        circuit.swap(6, 7)
        circuit.swap(4, 5)
        circuit.swap(2, 3)
        circuit.swap(3, 4)
        circuit.swap(3, 4)
        circuit.swap(5, 6)
        circuit.swap(1, 2)
        circuit.swap(4, 5)
        circuit.swap(2, 3)
        circuit.swap(5, 6)
        circuit.measure(range(8), range(8))
        dag = circuit_to_dag(circuit)

        expected = QuantumCircuit(8, 8)
        expected.measure(0, 2)
        expected.measure(1, 1)
        expected.measure(2, 0)
        expected.measure(3, 4)
        expected.measure(4, 7)
        expected.measure(5, 3)
        expected.measure(6, 5)
        expected.measure(7, 6)

        pass_ = OptimizeSwapBeforeMeasure()
        after = pass_.run(dag)

        self.assertEqual(circuit_to_dag(expected), after)

    def test_optimize_nswap_nmeasure_2(self):
        """Remove multiple swaps affecting multiple measurements
                   ┌─┐┌─┐                             ┌─┐┌─┐┌─┐┌─┐┌─┐
        q_0: ─X──X─┤M├┤M├─X──────────────X─      q_0: ┤M├┤M├┤M├┤M├┤M├
              │  │ └╥┘└╥┘ │       ┌─┐    │            └╥┘└╥┘└╥┘└╥┘└╥┘
        q_1: ─X──X──╫──╫──┼─────X─┤M├─X──X─      q_1: ─╫──╫──╫──╫──╫─
                    ║  ║  │ ┌─┐ │ └╥┘ │ ┌─┐  ==>       ║  ║  ║  ║  ║
        q_2: ───────╫──╫──X─┤M├─X──╫──X─┤M├      q_2: ─╫──╫──╫──╫──╫─
                    ║  ║    └╥┘    ║    └╥┘            ║  ║  ║  ║  ║
        c: 1/═══════╩══╩═════╩═════╩═════╩═      c: 1/═╩══╩══╩══╩══╩═
                    0  0     0     0     0             0  0  0  0  0
        """

        qc = QuantumCircuit(3, 1)
        qc.swap(0, 1)
        qc.swap(0, 1)
        qc.measure(0, 0)
        qc.measure(0, 0)
        qc.swap(2, 0)
        qc.measure(2, 0)
        qc.swap(1, 2)
        qc.measure(1, 0)
        qc.swap(1, 2)
        qc.swap(0, 1)
        qc.measure(2, 0)
        dag = circuit_to_dag(qc)

        expected = QuantumCircuit(3, 1)
        expected.measure(0, 0)
        expected.measure(0, 0)
        expected.measure(0, 0)
        expected.measure(0, 0)
        expected.measure(0, 0)

        pass_ = OptimizeSwapBeforeMeasure()
        after = pass_.run(dag)

        self.assertEqual(circuit_to_dag(expected), after)

    def test_cannot_optimize(self):
        """Cannot optimize when swap is not at the end in all of the successors
        qr0:--X-----m--
              |     |
        qr1:--X-[H]-|--
                    |
        cr0:--------.--
        """
        qr = QuantumRegister(2, "qr")
        cr = ClassicalRegister(1, "cr")
        circuit = QuantumCircuit(qr, cr)
        circuit.swap(qr[0], qr[1])
        circuit.h(qr[1])
        circuit.measure(qr[0], cr[0])
        dag = circuit_to_dag(circuit)

        pass_ = OptimizeSwapBeforeMeasure()
        after = pass_.run(dag)

        self.assertEqual(circuit_to_dag(circuit), after)

    def test_if_else(self):
        """Test that the pass does not modify the bodies of a simple if-else."""
        pass_ = OptimizeSwapBeforeMeasure()

        body = QuantumCircuit(2, 1)
        body.swap(0, 1)
        body.measure(0, 0)

        test = QuantumCircuit(2, 1)
        test.if_else((test.clbits[0], True), body.copy(), body.copy(), test.qubits, test.clbits)

        self.assertEqual(pass_(test), test)

    def test_swap_in_if_block_is_semantically_preserved(self):
        """A swap in a block must not be removed if the qubits are used after the block."""
        circuit = QuantumCircuit(2, 3)
        circuit.x(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.swap(0, 1)
            circuit.measure(0, 1)
        circuit.measure(1, 2)

        self.assertEqual(OptimizeSwapBeforeMeasure()(circuit), circuit)

    def test_control_flow_is_not_modified(self):
        """Test that the pass does not recurse into control-flow blocks, where removing a
        swap is not sound because the qubits are used after the block."""
        pass_ = OptimizeSwapBeforeMeasure()

        body = QuantumCircuit(2, 2)
        body.swap(0, 1)
        body.measure(0, 1)

        nested = QuantumCircuit(2, 2)
        nested.for_loop((0,), None, body.copy(), nested.qubits, nested.clbits)

        circuit = QuantumCircuit(2, 2)
        circuit.x(0)
        circuit.measure(0, 0)
        circuit.if_else((circuit.clbits[0], True), body, nested, circuit.qubits, circuit.clbits)
        circuit.while_loop((circuit.clbits[0], True), body, circuit.qubits, circuit.clbits)
        circuit.measure(1, 0)

        self.assertEqual(pass_(circuit), circuit)

    def test_swap_after_control_flow_is_still_removed(self):
        """Test that swaps in the tail of the circuit are removed even if there is control flow
        earlier in the circuit."""
        body = QuantumCircuit(2, 2)
        body.swap(0, 1)
        body.measure(0, 1)

        circuit = QuantumCircuit(2, 2)
        circuit.if_test((circuit.clbits[0], True), body, circuit.qubits, circuit.clbits)
        circuit.swap(0, 1)
        circuit.measure(0, 0)

        expected = QuantumCircuit(2, 2)
        expected.if_test((expected.clbits[0], True), body, expected.qubits, expected.clbits)
        expected.measure(1, 0)

        self.assertEqual(OptimizeSwapBeforeMeasure()(circuit), expected)


class TestOptimizeSwapBeforeMeasureFixedPoint(QiskitTestCase):
    """Test swap-followed-by-measure optimizations in a transpiler, using fixed point."""

    def test_optimize_undone_swap(self):
        """Remove redundant swap
        qr0:--X--X--m--       qr0:--m---
              |  |  |               |
        qr1:--X--X--|--  ==>  qr1:--|--
                    |               |
        cr0:--------.--       cr0:--.--
        """
        qr = QuantumRegister(2, "qr")
        cr = ClassicalRegister(1, "cr")
        circuit = QuantumCircuit(qr, cr)
        circuit.swap(qr[0], qr[1])
        circuit.swap(qr[0], qr[1])
        circuit.measure(qr[0], cr[0])

        expected = QuantumCircuit(qr, cr)
        expected.measure(qr[0], cr[0])

        pass_manager = PassManager()
        pass_manager.append(
            DoWhileController(
                [OptimizeSwapBeforeMeasure(), DAGFixedPoint()],
                do_while=lambda property_set: not property_set["dag_fixed_point"],
            )
        )
        after = pass_manager.run(circuit)

        self.assertEqual(expected, after)

    def test_optimize_overlap_swap(self):
        """Remove two swaps that overlap
        qr0:--X--------       qr0:--m--
              |                     |
        qr1:--X--X-----       qr1:--|--
                 |       ==>        |
        qr2:-----X--m--       qr2:--|--
                    |               |
        cr0:--------.--       cr0:--.--
        """
        qr = QuantumRegister(3, "qr")
        cr = ClassicalRegister(1, "cr")
        circuit = QuantumCircuit(qr, cr)
        circuit.swap(qr[0], qr[1])
        circuit.swap(qr[1], qr[2])
        circuit.measure(qr[2], cr[0])

        expected = QuantumCircuit(qr, cr)
        expected.measure(qr[0], cr[0])

        pass_manager = PassManager()
        pass_manager.append(
            DoWhileController(
                [OptimizeSwapBeforeMeasure(), DAGFixedPoint()],
                do_while=lambda property_set: not property_set["dag_fixed_point"],
            )
        )
        after = pass_manager.run(circuit)

        self.assertEqual(expected, after)

    def test_optimize_swap_with_anonymous_qubit_and_reg(self):
        """Anonymous bit doesn't mess up the indices
        0: ─────────────       0: ────────
                     ┌─┐               ┌─┐
        q_0: ──────X─┤M├     q_0: ─────┤M├
             ┌───┐ │ └╥┘ ==>      ┌───┐└╥┘
        q_1: ┤ X ├─X──╫─     q_1: ┤ X ├─╫─
             └───┘    ║           └───┘ ║
        c: 1/═════════╩═     c: 1/══════╩═
                      0                 0
        """
        loose_q = Qubit()
        qreg = QuantumRegister(2, "q")
        creg = ClassicalRegister(1, "c")

        # Qubit order: [loose_q, qreg[0], qreg[1]]
        circuit = QuantumCircuit([loose_q], qreg, creg)
        circuit.x(qreg[1])
        circuit.swap(qreg[0], qreg[1])
        circuit.measure(qreg[0], creg[0])

        expected = QuantumCircuit([loose_q], qreg, creg)
        expected.x(qreg[1])
        expected.measure(qreg[1], creg[0])

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(expected, after)

    def test_measurement_order_preserved_for_shared_clbit(self):
        """Measurements writing to the same clbit keep their order (gh-17408).

        The circuit has many pairs of measurements sharing a clbit so that an implementation
        depending on set/hash iteration order fails regardless of ``PYTHONHASHSEED``.
        """
        num_clbits = 12
        circuit = QuantumCircuit(2, num_clbits)
        circuit.x(1)
        circuit.swap(0, 1)
        expected = QuantumCircuit(2, num_clbits)
        expected.x(1)
        for clbit in range(num_clbits):
            circuit.measure(0, clbit)
            circuit.measure(1, clbit)
            expected.measure(1, clbit)
            expected.measure(0, clbit)

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(expected, after)

    def test_measurement_on_other_qubit_sharing_clbit(self):
        """A trailing measurement on a qubit outside the swap must not break the pass."""
        circuit = QuantumCircuit(3, 1)
        circuit.swap(0, 1)
        circuit.measure(0, 0)
        circuit.measure(2, 0)

        expected = QuantumCircuit(3, 1)
        expected.measure(1, 0)
        expected.measure(2, 0)

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(expected, after)

    def test_repeated_swaps_and_measurements(self):
        """All swaps in a trailing swap/measure sequence are removed, and a trailing gate
        on a measured qubit blocks the optimization."""
        circuit = QuantumCircuit(2, 1)
        for _ in range(3):
            circuit.swap(0, 1)
            circuit.measure(0, 0)
            circuit.measure(1, 0)

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)
        self.assertNotIn("swap", after.count_ops())
        self.assertEqual(after.count_ops()["measure"], 6)

        circuit.x(1)
        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)
        self.assertEqual(circuit, after)

    def test_output_permutation_is_tracked(self):
        """The permutation of the removed swap is recorded, like ``ElidePermutations`` does."""
        circuit = QuantumCircuit(3, 1)
        circuit.x(1)
        circuit.swap(0, 1)
        circuit.measure(0, 0)

        expected = QuantumCircuit(3, 1)
        expected.x(1)
        expected.measure(1, 0)

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(expected, after)
        self.assertEqual(after.layout.routing_permutation(), [1, 0, 2])

    def test_output_permutation_of_several_swaps(self):
        """Non-involutive permutations are recorded with the correct orientation."""
        circuit = QuantumCircuit(3)
        circuit.swap(0, 1)
        circuit.swap(1, 2)

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(after.size(), 0)
        self.assertEqual(after.layout.routing_permutation(), [1, 2, 0])

    def test_output_permutation_after_layout(self):
        """After a layout is set, the permutation is recorded in the final layout."""
        circuit = QuantumCircuit(3)
        circuit.swap(0, 1)
        circuit.swap(1, 2)
        layout = Layout.generate_trivial_layout(*circuit.qubits)

        after = PassManager([SetLayout(layout), OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(after.layout.routing_permutation(), [1, 2, 0])

    def test_no_permutation_recorded_without_swaps(self):
        """Nothing is recorded if no swap is removed."""
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.measure([0, 1], [0, 1])

        after = PassManager([OptimizeSwapBeforeMeasure()]).run(circuit)

        self.assertEqual(circuit, after)
        self.assertIsNone(after.layout)


class TestOptimizeSwapBeforeMeasureOutputPermutation(QiskitTestCase):
    """Test that the permutation caused by the removed swaps is tracked correctly when the pass is
    combined with other layout and routing passes.

    The circuits have no measurements, so that they have a well-defined unitary. All trailing swaps
    are removed by the pass, which permutes the output state of the circuit, and the recorded
    permutation must make the transpiled circuit equivalent to the original one.
    """

    NUM_CIRCUITS = 25

    @staticmethod
    def _circuit(seed):
        """A small pseudo-random circuit followed by a few trailing swaps."""
        rng = np.random.default_rng(seed)
        num_qubits = int(rng.integers(3, 6))
        circuit = QuantumCircuit(num_qubits)
        for _ in range(int(rng.integers(3, 10))):
            kind = rng.random()
            a, b = (int(x) for x in rng.choice(num_qubits, size=2, replace=False))
            if kind < 0.4:
                circuit.cx(a, b)
            elif kind < 0.6:
                circuit.h(a)
            else:
                circuit.rz(float(rng.random()), a)
        for _ in range(int(rng.integers(1, 4))):
            a, b = (int(x) for x in rng.choice(num_qubits, size=2, replace=False))
            circuit.swap(a, b)
        return circuit

    @staticmethod
    def _layout_passes(coupling_map):
        return [
            TrivialLayout(coupling_map),
            FullAncillaAllocation(coupling_map),
            EnlargeWithAncilla(),
            ApplyLayout(),
        ]

    def _assert_equivalent(self, make_pass_manager):
        """Check that the transpiled circuits are equivalent to the original ones."""
        for seed in range(self.NUM_CIRCUITS):
            circuit = self._circuit(seed)
            coupling_map = CouplingMap.from_line(circuit.num_qubits)
            with self.subTest(seed=seed):
                transpiled = make_pass_manager(coupling_map).run(circuit)
                self.assertTrue(Operator.from_circuit(transpiled).equiv(Operator(circuit)))

    def test_after_routing(self):
        """The permutation is composed into the final layout set by routing."""

        def make_pass_manager(coupling_map):
            return PassManager(
                self._layout_passes(coupling_map)
                + [BasicSwap(coupling_map), OptimizeSwapBeforeMeasure()]
            )

        self._assert_equivalent(make_pass_manager)

    def test_after_sabre_routing(self):
        """The permutation is composed into the final layout set by ``SabreSwap``."""

        def make_pass_manager(coupling_map):
            return PassManager(
                self._layout_passes(coupling_map)
                + [SabreSwap(coupling_map, seed=1), OptimizeSwapBeforeMeasure()]
            )

        self._assert_equivalent(make_pass_manager)

    def test_before_layout(self):
        """The permutation is recorded as a virtual permutation if no layout is set yet."""

        def make_pass_manager(coupling_map):
            return PassManager(
                [OptimizeSwapBeforeMeasure()]
                + self._layout_passes(coupling_map)
                + [BasicSwap(coupling_map)]
            )

        self._assert_equivalent(make_pass_manager)

    def test_before_elide_permutations(self):
        """The recorded permutation composes with the one from a later ``ElidePermutations``."""

        def make_pass_manager(coupling_map):
            return PassManager(
                [OptimizeSwapBeforeMeasure(), ElidePermutations()]
                + self._layout_passes(coupling_map)
                + [BasicSwap(coupling_map)]
            )

        self._assert_equivalent(make_pass_manager)

    def test_repeated_runs(self):
        """Running the pass more than once does not lose the recorded permutation."""

        def make_pass_manager(coupling_map):
            return PassManager(
                self._layout_passes(coupling_map)
                + [
                    BasicSwap(coupling_map),
                    OptimizeSwapBeforeMeasure(),
                    OptimizeSwapBeforeMeasure(),
                ]
            )

        self._assert_equivalent(make_pass_manager)


if __name__ == "__main__":
    unittest.main()
