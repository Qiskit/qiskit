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

"""Test the OptimizeToffoliPairs pass."""

import random
import unittest
from unittest.mock import patch

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import CCXGate, CXGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, Target, generate_preset_pass_manager
from qiskit.transpiler.passes import OptimizeToffoliPairs
from qiskit.transpiler.passes.optimization import optimize_toffoli_pairs
from test import QiskitTestCase


class TestOptimizeToffoliPairs(QiskitTestCase):
    """Test the OptimizeToffoliPairs pass."""

    def assert_rewritten(self, circuit, expected, **pass_arguments):
        """Check the output of the pass, and that it has the same unitary as the input."""
        result = OptimizeToffoliPairs(**pass_arguments)(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(Operator(result), Operator(circuit))

    def assert_unchanged(self, circuit, **pass_arguments):
        """Check that the pass returns the circuit as it is."""
        self.assertEqual(OptimizeToffoliPairs(**pass_arguments)(circuit), circuit)

    # Both Toffoli gates are removed.

    def test_remove_pair_around_gate_on_target(self):
        """A CX gate onto the target commutes with the Toffoli gate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected)

    def test_remove_pair_with_swapped_controls(self):
        """The order of the two controls does not matter."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(1, 0, 2)
        self.assert_rewritten(circuit, QuantumCircuit(3))

    def test_remove_pair_around_restored_control(self):
        """A control may change in the gap if it is restored before the second gate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.cx(0, 3)
        circuit.x(0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.x(0)
        expected.cx(0, 3)
        expected.x(0)
        self.assert_rewritten(circuit, expected)

    def test_remove_pair_after_cancelling_hadamards(self):
        """Adjacent self-inverse gates are cancelled before the search."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.h(2)
        circuit.h(2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected)

    # The pair becomes one CX gate.

    def test_flipped_control_leaves_cx(self):
        """If a control is flipped in the gap, the pair acts as a CX from the other control."""
        for flipped, other in ((0, 1), (1, 0)):
            with self.subTest(flipped=flipped):
                circuit = QuantumCircuit(3)
                circuit.ccx(0, 1, 2)
                circuit.x(flipped)
                circuit.ccx(0, 1, 2)

                expected = QuantumCircuit(3)
                expected.x(flipped)
                expected.cx(other, 2)
                self.assert_rewritten(circuit, expected)

    def test_cx_replaces_second_toffoli_gate(self):
        """The CX gate reads its control after the gap, so it replaces the second Toffoli gate."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 3, 1)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.x(0)
        expected.ccx(0, 3, 1)
        expected.cx(1, 2)
        self.assert_rewritten(circuit, expected)

    def test_control_changed_by_another_qubit(self):
        """The pair acts as a Toffoli gate from the other qubit, which is not a rewrite."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_non_native_cx(self):
        """A non-native CX correction is allowed if it can be translated to the basis."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.x(0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.x(0)
        expected.cx(1, 2)
        for basis, result in ((["ccx", "x"], circuit), (["ccx", "x", "h", "cz"], expected)):
            with self.subTest(basis=basis):
                target = Target.from_configuration(basis_gates=basis, num_qubits=3)
                self.assert_rewritten(circuit, result, basis_gates=basis)
                self.assert_rewritten(circuit, result, target=target)

    # Both Toffoli gates become RCCX gates.

    def test_rccx_around_diagonal_gate(self):
        """A diagonal gate on the target allows RCCX gates, but not removal."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.rz(0.25, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.rz(0.25, 2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_parameterized_diagonal_gate(self):
        """The angle of a diagonal gate does not have to be known."""
        theta = Parameter("θ")
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.cp(theta, 1, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.cp(theta, 1, 2)
        expected.rccx(0, 1, 2)
        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(
            Operator(result.assign_parameters([0.25])), Operator(circuit.assign_parameters([0.25]))
        )

    def test_rccx_around_gates_controlled_by_pair(self):
        """Gates that only use the qubits of the pair as controls do not enter the proof."""
        num_qubits = optimize_toffoli_pairs._MAX_CONE_QUBITS + 4
        circuit = QuantumCircuit(num_qubits)
        expected = QuantumCircuit(num_qubits)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        for other in range(3, num_qubits):
            circuit.cx(2, other)
            expected.cx(2, other)
        circuit.ccx(0, 1, 2)
        expected.rccx(0, 1, 2)
        self.assertEqual(OptimizeToffoliPairs()(circuit), expected)

    def test_rccx_around_gate_outside_proof(self):
        """A gate on a qubit that the proof does not involve is skipped, whatever it is."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.h(3)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.rccx(0, 1, 2)
        expected.cx(2, 3)
        expected.h(3)
        expected.cx(2, 3)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_measurement_outside_proof(self):
        """A measurement of a qubit that the proof does not involve is skipped as well."""
        circuit = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.measure(3, 0)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4, 1)
        expected.rccx(0, 1, 2)
        expected.cx(2, 3)
        expected.measure(3, 0)
        expected.cx(2, 3)
        expected.rccx(0, 1, 2)
        self.assertEqual(OptimizeToffoliPairs()(circuit), expected)

    def test_rccx_around_restored_control(self):
        """A control may change in the gap if it is restored before the second gate."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.cx(3, 1)
        circuit.cx(1, 4)
        circuit.cx(3, 1)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.rccx(0, 1, 2)
        expected.t(2)
        expected.cx(3, 1)
        expected.cx(1, 4)
        expected.cx(3, 1)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_with_second_control_first(self):
        """The controls of the RCCX gates are ordered such that the rewrite is exact."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.x(1)
        circuit.ccx(1, 3, 0)
        circuit.x(1)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.rccx(1, 0, 2)
        expected.t(2)
        expected.x(1)
        expected.ccx(1, 3, 0)
        expected.x(1)
        expected.rccx(1, 0, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_rewritten_pair(self):
        """A proof handles the RCCX gates that an earlier rewrite introduced."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.ccx(2, 3, 4)
        circuit.t(4)
        circuit.ccx(2, 3, 4)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.rccx(0, 1, 2)
        expected.rccx(2, 3, 4)
        expected.t(4)
        expected.rccx(2, 3, 4)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_no_rccx_if_ccx_is_a_basis_gate(self):
        """Toffoli gates are kept if the basis has them, but pairs are still removed."""
        target = Target(num_qubits=4)
        target.add_instruction(CCXGate())
        target.add_instruction(CXGate())
        for arguments in ({"basis_gates": ["ccx", "cx"]}, {"target": target}):
            with self.subTest(arguments=arguments):
                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.t(2)
                circuit.ccx(0, 1, 2)
                self.assert_unchanged(circuit, **arguments)

                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.cx(3, 2)
                circuit.ccx(0, 1, 2)
                expected = QuantumCircuit(4)
                expected.cx(3, 2)
                self.assert_rewritten(circuit, expected, **arguments)

    def test_target_replaces_basis_gates(self):
        """The operation names of a target are used in place of the basis gates."""
        target = Target.from_configuration(basis_gates=["cx", "h", "t", "tdg"], num_qubits=3)
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.t(2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, basis_gates=["ccx"], target=target)

    def test_basis_supports_ccx_decomposition_but_not_rccx(self):
        """CCX has a decomposition using controlled SX that RCCX does not have."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        basis = ["cx", "csx", "z", "sdg"]
        self.assert_unchanged(circuit, basis_gates=basis)
        pm = generate_preset_pass_manager(optimization_level=2, basis_gates=basis)
        pm.pre_init.append(OptimizeToffoliPairs(basis_gates=basis))
        self.assertTrue(Operator(pm.run(circuit)).equiv(circuit))

    # Pairs that must be left alone.

    def test_other_operation_on_pair(self):
        """An operation that the proofs cannot handle separates the two Toffoli gates."""
        opaque = QuantumCircuit(1, name="z")
        opaque.h(0)

        def control_flow(circuit):
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.x(2)

        operations = {
            "hadamard": lambda circuit: circuit.h(2),
            "swap": lambda circuit: circuit.swap(2, 3),
            "open control": lambda circuit: circuit.cx(3, 2, ctrl_state=0),
            "measure": lambda circuit: circuit.measure(0, 0),
            "reset": lambda circuit: circuit.reset(1),
            "barrier": lambda circuit: circuit.barrier(2),
            "delay": lambda circuit: circuit.delay(10, 0),
            "control flow": control_flow,
            "custom gate named as a diagonal gate": lambda circuit: circuit.append(
                opaque.to_gate(), [2]
            ),
        }
        for name, operation in operations.items():
            with self.subTest(operation=name):
                circuit = QuantumCircuit(4, 1)
                circuit.ccx(0, 1, 2)
                operation(circuit)
                circuit.ccx(0, 1, 2)
                self.assert_unchanged(circuit)

    def test_other_operation_in_proof(self):
        """A proof fails if it needs an operation it cannot handle on another qubit."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.h(3)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_different_toffoli_gates(self):
        """Toffoli gates with another target or another control do not pair."""
        for second in ((0, 1, 3), (0, 3, 2), (0, 2, 1)):
            with self.subTest(second=second):
                circuit = QuantumCircuit(4)
                circuit.ccx(0, 1, 2)
                circuit.t(2)
                circuit.ccx(*second)
                self.assert_unchanged(circuit)

    def test_open_control_toffoli_gates(self):
        """Toffoli gates with an open control are neither paired nor allowed in a gap."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2, ctrl_state=1)
        circuit.t(2)
        circuit.ccx(0, 1, 2, ctrl_state=1)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_single_toffoli_gate(self):
        """A circuit with fewer than two Toffoli gates is not modified at all."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.h(0)
        circuit.h(0)
        self.assert_unchanged(circuit)

    def test_custom_gate_named_ccx(self):
        """A custom gate called ccx must not trigger inverse cancellation."""
        custom = QuantumCircuit(1, name="ccx")
        custom.h(0)
        circuit = QuantumCircuit(4)
        circuit.append(custom.to_gate(), [0])
        circuit.ccx(0, 1, 2)
        circuit.h(3)
        circuit.h(3)
        self.assert_unchanged(circuit)

    def test_control_flow_body(self):
        """The body of a control-flow operation is left as it is."""
        circuit = QuantumCircuit(4, 1)
        expected = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        expected.cx(3, 2)
        for each in (circuit, expected):
            with each.if_test((each.clbits[0], True)):
                each.h(3)
                each.h(3)
                each.ccx(0, 1, 2)
                each.cx(3, 2)
                each.ccx(0, 1, 2)
        self.assertEqual(OptimizeToffoliPairs()(circuit), expected)

    # Several pairs.

    def test_older_toffoli_gate_is_tried(self):
        """A Toffoli gate that fails to pair with the nearest candidate tries the one before."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.cx(2, 3)
        expected.ccx(0, 1, 2)
        expected.cx(2, 3)
        self.assert_rewritten(circuit, expected, basis_gates=["ccx", "cx"])

    def test_later_pair_sees_earlier_rewrite(self):
        """Each proof is about the circuit as the earlier rewrites left it."""
        circuit = QuantumCircuit(4)
        for _ in range(3):
            circuit.ccx(0, 1, 2)
            circuit.ccx(3, 1, 0)

        # The first and the last ``ccx(0, 1, 2)`` are removed.  Only then are the last two
        # ``ccx(3, 1, 0)`` adjacent and removed as well.
        expected = QuantumCircuit(4)
        expected.ccx(3, 1, 0)
        expected.ccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, basis_gates=["ccx", "cx"])

    def test_matched_toffoli_gate_is_not_reused(self):
        """Each Toffoli gate takes part in at most one rewrite."""
        circuit = QuantumCircuit(4)
        for _ in range(3):
            circuit.ccx(0, 1, 2)
            circuit.cx(3, 2)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        expected.cx(3, 2)
        expected.ccx(0, 1, 2)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected)

    def test_circuit_data_is_kept(self):
        """Registers, global phase and all other operations survive a rewrite."""
        registers = [QuantumRegister(2, "a"), QuantumRegister(3, "b"), ClassicalRegister(2, "c")]
        circuit = QuantumCircuit(*registers, global_phase=0.5, metadata={"key": "value"})
        circuit.h(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        circuit.measure([2, 4], [0, 1])

        expected = QuantumCircuit(*registers, global_phase=0.5, metadata={"key": "value"})
        expected.h(4)
        expected.cx(3, 2)
        expected.measure([2, 4], [0, 1])
        self.assertEqual(OptimizeToffoliPairs()(circuit), expected)

    # Limits of the search.

    def test_gap_size_limit(self):
        """A pair is not tried if there are too many gates between its Toffoli gates."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.t(3)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        with patch.object(optimize_toffoli_pairs, "_MAX_GAP", 2):
            self.assert_unchanged(circuit)
        with patch.object(optimize_toffoli_pairs, "_MAX_GAP", 3):
            self.assertNotIn("ccx", OptimizeToffoliPairs()(circuit).count_ops())

    def test_candidate_limit(self):
        """Only the most recent unmatched Toffoli gates are tried as partners."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        circuit.cx(4, 0)
        circuit.ccx(0, 1, 2)
        circuit.cx(4, 0)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        # Only the first Toffoli gate sees the same control values as the last one.
        self.assert_unchanged(circuit)
        with patch.object(optimize_toffoli_pairs, "_MAX_CANDIDATES", 3):
            self.assertEqual(OptimizeToffoliPairs()(circuit).count_ops()["ccx"], 2)

    def test_proof_size_limit(self):
        """A proof is abandoned if it involves too many qubits."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.cx(4, 2)
        circuit.ccx(0, 1, 2)
        with patch.object(optimize_toffoli_pairs, "_MAX_CONE_QUBITS", 4):
            self.assert_unchanged(circuit)
        with patch.object(optimize_toffoli_pairs, "_MAX_CONE_QUBITS", 5):
            self.assertNotIn("ccx", OptimizeToffoliPairs()(circuit).count_ops())

    def test_work_limit(self):
        """The search stops when it has visited too many gates."""
        circuit = QuantumCircuit(4)
        for _ in range(2):
            circuit.ccx(0, 1, 2)
            circuit.cx(3, 2)
            circuit.t(3)
            circuit.cx(3, 2)
            circuit.ccx(0, 1, 2)
            circuit.t(2)
        # The circuit holds 12 gates and each gap holds 3, so this budget covers only one pair.
        with patch.object(optimize_toffoli_pairs, "_WORK_PER_GATE", 0.25):
            self.assertEqual(OptimizeToffoliPairs()(circuit).count_ops()["ccx"], 2)
        self.assertNotIn("ccx", OptimizeToffoliPairs()(circuit).count_ops())

    def test_separated_pair_uses_no_work(self):
        """A pair with an operation on its qubits that no proof handles costs no work."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.h(2)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 3)
        circuit.cx(4, 3)
        circuit.ccx(0, 1, 3)
        # The circuit holds 6 gates, so this budget covers one gap of one gate.
        with patch.object(optimize_toffoli_pairs, "_WORK_PER_GATE", 0.25):
            self.assertEqual(OptimizeToffoliPairs()(circuit).count_ops()["ccx"], 2)

    # Whole circuits.

    def test_random_circuits(self):
        """The unitary is preserved on random circuits of gates that the proofs handle or not."""
        gates = [("x", 1), ("cx", 2), ("ccx", 3), ("t", 1), ("cz", 2), ("rccx", 3), ("h", 1)]
        for seed in range(200):
            rng = random.Random(seed)
            circuit = QuantumCircuit(5)
            toffoli_qubits = rng.sample(range(5), 3)
            for _ in range(rng.randint(5, 25)):
                if rng.random() < 0.3:
                    circuit.ccx(*toffoli_qubits)
                else:
                    name, num_qubits = rng.choice(gates)
                    getattr(circuit, name)(*rng.sample(range(5), num_qubits))
            for basis_gates in (None, ["ccx", "cx"]):
                with self.subTest(seed=seed, basis_gates=basis_gates):
                    result = OptimizeToffoliPairs(basis_gates=basis_gates)(circuit)
                    self.assertEqual(Operator(result), Operator(circuit))

    def test_preset_pass_manager(self):
        """The pass reduces the CX count when it is added to a preset pass manager."""
        # A four-controlled X gate that computes and uncomputes two ancilla qubits.
        circuit = QuantumCircuit(7)
        circuit.ccx(0, 1, 4)
        circuit.ccx(2, 4, 5)
        circuit.ccx(3, 5, 6)
        circuit.ccx(2, 4, 5)
        circuit.ccx(0, 1, 4)
        # The pass manager for a Clifford+T basis has no ``pre_init`` stage.
        for basis_gates in (["cx", "rz", "sx", "x"], ["cx", "h", "t", "tdg"]):
            with self.subTest(basis_gates=basis_gates):
                default = generate_preset_pass_manager(
                    optimization_level=2, basis_gates=basis_gates
                )
                optimized = generate_preset_pass_manager(
                    optimization_level=2, basis_gates=basis_gates
                )
                if optimized.pre_init is None:
                    optimized.pre_init = PassManager()
                optimized.pre_init.append(OptimizeToffoliPairs(basis_gates=basis_gates))

                result = optimized.run(circuit)
                self.assertLess(result.count_ops()["cx"], default.run(circuit).count_ops()["cx"])
                self.assertTrue(Operator(result).equiv(circuit))


if __name__ == "__main__":
    unittest.main()
