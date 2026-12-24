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

import io
import random
import unittest

from ddt import data, ddt, unpack

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy
from qiskit.circuit import Barrier, Delay, Measure, Parameter, Reset
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import CCXGate, CXGate, CZGate, HGate, RCCXGate, SwapGate, TGate, XGate
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import PassManager, Target, generate_preset_pass_manager
from qiskit.transpiler.passes import InverseCancellation, OptimizeToffoliPairs
from test import QiskitTestCase


@ddt
class TestOptimizeToffoliPairs(QiskitTestCase):
    """Test the OptimizeToffoliPairs pass."""

    def assert_rewritten(self, circuit, expected, **pass_arguments):
        """Check the output circuit and its unitary, including the global phase."""
        result = OptimizeToffoliPairs(**pass_arguments)(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(Operator(result), Operator(circuit))

    def assert_unchanged(self, circuit, **pass_arguments):
        """Check that the pass returns the circuit as it is."""
        self.assertEqual(OptimizeToffoliPairs(**pass_arguments)(circuit), circuit)

    def test_remove_pair_around_gate_on_target(self):
        """Test that a CX with the same target commutes with the Toffoli pair."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected)

    def test_remove_pair_with_swapped_controls(self):
        """Test cancellation of adjacent Toffoli gates with reversed controls."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(1, 0, 2)
        self.assert_rewritten(circuit, QuantumCircuit(3), max_gap=0)

    def test_remove_pair_around_diagonal_on_control(self):
        """Test that diagonal gates on the controls preserve cancellation for any angle."""
        theta = Parameter("θ")
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.t(0)
        circuit.cp(theta, 1, 3)
        circuit.id(2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(4)
        expected.t(0)
        expected.cp(theta, 1, 3)
        expected.id(2)

        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(
            Operator(result.assign_parameters([0.5])), Operator(circuit.assign_parameters([0.5]))
        )

    @data(False, True)
    def test_independent_input_to_cx(self, leading_x):
        """Test that gates preparing the external CX control do not count toward max_gap."""
        circuit = QuantumCircuit(4)
        if leading_x:
            circuit.x(0)
        expected = circuit.copy()
        circuit.ccx(0, 1, 2)
        circuit.h(3)
        circuit.t(3)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)

        expected.h(3)
        expected.t(3)
        expected.cx(3, 2)
        self.assert_rewritten(circuit, expected, max_gap=1)

    @data((HGate(), []), (Measure(), [0]))
    @unpack
    def test_independent_output_of_cx(self, operation, cargs):
        """Test that the search counts an independent operation it can postpone."""
        circuit = QuantumCircuit(5, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.cx(4, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5, 1)
        expected.cx(3, 2)
        expected.cx(4, 2)
        # The operation on qubit 3 shares a DAG layer with the second CX.
        circuit.append(operation, [3], cargs)
        expected.append(operation, [3], cargs)

        self.assert_unchanged(circuit, max_gap=2)
        self.assertEqual(OptimizeToffoliPairs(max_gap=3)(circuit), expected)

    def test_remove_pair_around_restored_control(self):
        """Test cancellation when the intervening gates restore a control."""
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

    def test_inverse_cancellation_in_pipeline(self):
        """Test that InverseCancellation exposes a pair by removing two Hadamard gates."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.h(2)
        circuit.h(2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

        expected = QuantumCircuit(4)
        expected.cx(3, 2)
        manager = PassManager([InverseCancellation(), OptimizeToffoliPairs()])
        self.assertEqual(manager.run(circuit), expected)

    @data((0, 1), (1, 0))
    @unpack
    def test_flipped_control_leaves_cx(self, flipped, other):
        """Test that a flip on one control leaves a CX from the other control."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.x(flipped)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.x(flipped)
        expected.cx(other, 2)
        self.assert_rewritten(circuit, expected)
        self.assert_rewritten(circuit, expected, basis_gates=["ccx", "x"])

    def test_cx_replaces_second_toffoli_gate(self):
        """Test that the replacement CX uses the final value of its control."""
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
        """Test that a conditional flip on a control prevents a CX replacement."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 0)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_rccx_around_diagonal_gate(self):
        """Test the RCCX rewrite around a diagonal gate on the target."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.rz(0.25, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.rz(0.25, 2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    @data(
        (TGate(), 2, [("rccx", "compute"), ("rccx", "uncompute")]),
        (XGate(), 0, [("cx", "uncompute")]),
    )
    @unpack
    def test_replacement_labels(self, gate, qubit, expected):
        """Test that each replacement keeps the label of its Toffoli gate."""
        circuit = QuantumCircuit(3)
        circuit.append(CCXGate(label="compute"), [0, 1, 2])
        circuit.append(gate, [qubit])
        circuit.append(CCXGate(label="uncompute"), [1, 0, 2])

        result = OptimizeToffoliPairs()(circuit)
        replacements = [(inst.name, inst.label) for inst in result.data if inst.name != gate.name]
        self.assertEqual(replacements, expected)

    def test_phase_on_control_that_depends_on_target(self):
        """Test that a phase on a control can prevent cancellation."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 0)
        circuit.t(0)
        circuit.cx(2, 0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.cx(2, 0)
        expected.t(0)
        expected.cx(2, 0)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_parameterized_diagonal_gate(self):
        """Test the RCCX rewrite with an unbound phase angle."""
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
        """Test that external CX targets do not count toward the RCCX qubit limit."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.cx(2, 4)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.rccx(0, 1, 2)
        expected.cx(2, 3)
        expected.cx(2, 4)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, max_qubits=3)

    def test_rccx_with_indirect_target_dependency(self):
        """Test that qubit 4 still depends on the target after qubit 3 is restored."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.cx(3, 4)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.rccx(0, 1, 2)
        expected.cx(2, 3)
        expected.cx(3, 4)
        expected.cx(2, 3)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_hadamard_on_external_target(self):
        """Test the RCCX rewrite with a Hadamard gate on an external CX target."""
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

    def test_rccx_around_measurement_on_external_target(self):
        """Test that the RCCX rewrite preserves amplitudes for each measurement outcome."""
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
        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)

        def branch_state(qc, outcome):
            state = Statevector.from_label("0r++")
            for inst in qc.data:
                op = inst.operation
                if isinstance(op, Measure):
                    # Keep the branch unnormalized to compare outcome probabilities too.
                    op = Operator.from_label(outcome)
                state = state.evolve(op, [qc.find_bit(q).index for q in inst.qubits])
            return state

        for outcome in ("0", "1"):
            with self.subTest(outcome=outcome):
                self.assertEqual(branch_state(result, outcome), branch_state(circuit, outcome))

    def test_rccx_around_restored_control(self):
        """Test the RCCX rewrite after a temporary change to a control."""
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
        """Test a pair whose phases cancel only with qubit 1 first in both RCCX gates."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.x(1)
        circuit.ccx(1, 3, 0)
        circuit.x(1)
        circuit.ccx(1, 0, 2)

        expected = QuantumCircuit(4)
        expected.rccx(1, 0, 2)
        expected.t(2)
        expected.x(1)
        expected.ccx(1, 3, 0)
        expected.x(1)
        expected.rccx(1, 0, 2)
        self.assert_rewritten(circuit, expected)

    def test_rccx_around_rewritten_pair(self):
        """Test the RCCX rewrite around a previously rewritten pair."""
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
        """Test that a native CCX disables the RCCX rewrite and permits cancellation."""
        target = Target(num_qubits=4)
        target.add_instruction(CCXGate())
        target.add_instruction(CXGate())

        diagonal = QuantumCircuit(4)
        diagonal.ccx(0, 1, 2)
        diagonal.t(2)
        diagonal.ccx(0, 1, 2)

        commuting = QuantumCircuit(4)
        commuting.ccx(0, 1, 2)
        commuting.cx(3, 2)
        commuting.ccx(0, 1, 2)
        expected = QuantumCircuit(4)
        expected.cx(3, 2)

        for arguments in ({"basis_gates": ["ccx", "cx"]}, {"target": target}):
            with self.subTest(arguments=arguments):
                self.assert_unchanged(diagonal, **arguments)
                self.assert_rewritten(commuting, expected, **arguments)

    def test_target_replaces_basis_gates(self):
        """Test that the target takes precedence over the basis gates."""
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

    @data(
        (HGate(), [2], []),
        (SwapGate(), [2, 3], []),
        (CXGate(ctrl_state=0), [3, 2], []),
        (Measure(), [0], [0]),
        (Reset(), [1], []),
        (Barrier(1), [2], []),
        (Delay(10), [0], []),
    )
    @unpack
    def test_unsupported_operation_on_pair(self, operation, qargs, cargs):
        """Test that an unsupported operation on a Toffoli qubit blocks both rules."""
        circuit = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.append(operation, qargs, cargs)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_control_flow_on_target(self):
        """Test that a conditional flip on the target prevents cancellation."""
        circuit = QuantumCircuit(3, 1)
        circuit.ccx(0, 1, 2)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.x(2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    def test_hadamard_on_external_control(self):
        """Test that a Hadamard on a reused CX control prevents cancellation."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.h(3)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    @data(False, True)
    def test_external_measurement_feeds_back(self, through_variable):
        """Test that classical feedback prevents postponement of a measurement."""
        flag = expr.Var.new("flag", types.Bool())
        circuit = QuantumCircuit(5, 1, captures=[flag] if through_variable else [])
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        circuit.measure(3, 0)
        if through_variable:
            circuit.store(flag, circuit.clbits[0])
        with circuit.if_test(flag if through_variable else (circuit.clbits[0], True)):
            circuit.x(4)
        circuit.cx(4, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    @data((0, 1, 3), (0, 3, 2), (0, 2, 1))
    def test_different_toffoli_gates(self, second):
        """Test that a pair must have the same controls and target."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.ccx(*second)
        self.assert_unchanged(circuit)

    def test_single_toffoli_gate(self):
        """Test that the pass leaves a circuit with a single Toffoli gate unchanged."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.h(0)
        circuit.h(0)
        self.assert_unchanged(circuit)

    def test_open_control_toffoli_gates(self):
        """Test that open controls block both the inner and outer matches."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2, ctrl_state=1)
        circuit.t(2)
        circuit.ccx(0, 1, 2, ctrl_state=1)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    @data(("z", [2]), ("ccx", [0]), ("ccx", [0, 1, 2]))
    @unpack
    def test_custom_gate_with_standard_name(self, name, qargs):
        """Test that a custom gate with a standard name blocks the rewrite."""
        custom = QuantumCircuit(len(qargs), name=name)
        custom.h(0)
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.append(custom.to_gate(), qargs)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    @data(False, True)
    def test_control_flow_body(self, flip_control):
        """Test that the pass skips the control-flow body."""
        circuit = QuantumCircuit(4, 1)
        expected = QuantumCircuit(4, 1)
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        expected.cx(3, 2)
        if flip_control:
            circuit.x(0)
            expected.x(0)
            expected.cx(1, 2)
        circuit.ccx(0, 1, 2)
        for each in (circuit, expected):
            with each.if_test((each.clbits[0], True)):
                each.h(3)
                each.h(3)
                each.ccx(0, 1, 2)
                each.cx(3, 2)
                each.ccx(0, 1, 2)
        dag = OptimizeToffoliPairs().run(circuit_to_dag(circuit))
        self.assertEqual(dag, circuit_to_dag(expected))
        dag.remove_op_node(dag.control_flow_op_nodes()[0])
        self.assertEqual(dag.num_blocks(), 0)

    def test_older_toffoli_gate_is_tried(self):
        """Test that cancellation takes priority over a nearer RCCX match."""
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
        self.assert_rewritten(circuit, expected)

    def test_phase_in_middle_toffoli_layer(self):
        """Test that a longer search includes the phase gate parallel to the middle CCX."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)
        circuit.t(3)
        circuit.cx(2, 3)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit, basis_gates=["ccx"])

    def test_rccx_after_middle_pair_cancels(self):
        """Test that the outer pair remains available for RCCX with one candidate per rule."""
        circuit = QuantumCircuit(3)
        for _ in range(2):
            circuit.ccx(0, 1, 2)
            circuit.t(2)
            circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.rccx(0, 1, 2)
        expected.t(2)
        expected.t(2)
        expected.rccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, max_candidates=1)

    def test_later_pair_sees_earlier_rewrite(self):
        """Test that an earlier cancellation exposes another pair."""
        circuit = QuantumCircuit(4)
        for _ in range(3):
            circuit.ccx(0, 1, 2)
            circuit.ccx(3, 1, 0)

        # Removing the outer CCX(0, 1, 2) gates makes the last two CCX(3, 1, 0) gates adjacent.
        expected = QuantumCircuit(4)
        expected.ccx(3, 1, 0)
        expected.ccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    @data(False, True)
    def test_pairs_end_in_same_layer(self, inner_first):
        """Test that the order of parallel CCX gates does not hide a cancellation."""
        outer = (0, 1, 2)
        inner = (3, 4, 5)
        circuit = QuantumCircuit(6)
        circuit.ccx(*outer)
        circuit.cx(3, 2)
        circuit.h(3)
        circuit.ccx(*inner)
        circuit.cx(4, 2)
        for qubits in ((inner, outer) if inner_first else (outer, inner)):
            circuit.ccx(*qubits)

        expected = QuantumCircuit(6)
        expected.cx(3, 2)
        expected.h(3)
        expected.cx(4, 2)
        self.assert_rewritten(circuit, expected)

    def test_cancellation_invalidates_overlapping_rccx_match(self):
        """Test that the RCCX rule sees the effect of a later cancellation."""
        circuit = QuantumCircuit(4)
        circuit.ccx(0, 1, 2)
        circuit.t(2)
        circuit.ccx(0, 3, 2)
        circuit.cx(3, 2)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 3, 2)

        # Without the other CCX pair, the CX can flip the target when qubit 0 is one.
        expected = QuantumCircuit(4)
        expected.ccx(0, 1, 2)
        expected.t(2)
        expected.cx(3, 2)
        expected.ccx(0, 1, 2)
        self.assert_rewritten(circuit, expected)

    def test_inner_cancellation_reduces_tracked_width(self):
        """Test that a previously too-wide gap can match after an inner cancellation."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        for _ in range(2):
            circuit.ccx(0, 1, 3)
            circuit.cx(2, 4)
            circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.cx(2, 4)
        expected.ccx(0, 1, 2)
        expected.cx(2, 4)
        self.assert_rewritten(circuit, expected, max_qubits=4, basis_gates=["ccx"])

    @data(False, True)
    def test_dependency_after_inner_cancellation(self, feedback):
        """Test that a removed CCX preserves dependencies only along each wire."""
        circuit = QuantumCircuit(5)
        expected = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        if feedback:
            expected.ccx(0, 1, 2)
        for each in (circuit, expected):
            if feedback:
                each.cx(2, 3)
            else:
                each.cx(3, 2)
            each.h(3)
        circuit.ccx(3, 4, 0)
        circuit.ccx(3, 4, 0)
        if feedback:
            circuit.cx(2, 3)
            expected.cx(2, 3)
            expected.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        self.assert_rewritten(circuit, expected, basis_gates=["ccx"])

    def test_matched_toffoli_gate_is_not_reused(self):
        """Test that each Toffoli gate takes part in at most one rewrite."""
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

    def test_inner_cx_drops_shared_control(self):
        """Test that an inner CX replacement drops the control shared with the outer pair."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 3, 4)
        circuit.x(0)
        circuit.ccx(0, 3, 4)
        circuit.x(0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.x(0)
        expected.cx(3, 4)
        expected.x(0)
        self.assert_rewritten(circuit, expected, max_qubits=3)

    @data(False, True)
    def test_circuit_data_is_kept(self, flip_control):
        """Test that removal and CX replacement preserve the rest of the circuit."""
        registers = [QuantumRegister(2, "a"), QuantumRegister(3, "b"), ClassicalRegister(2, "c")]
        circuit = QuantumCircuit(*registers, global_phase=0.5, metadata={"key": "value"})
        circuit.h(4)
        expected = circuit.copy()
        circuit.ccx(0, 1, 2)
        circuit.cx(3, 2)
        expected.cx(3, 2)
        if flip_control:
            circuit.x(0)
            expected.x(0)
            expected.cx(1, 2)
        circuit.ccx(0, 1, 2)
        circuit.measure([2, 4], [0, 1])
        expected.measure([2, 4], [0, 1])
        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)
        self.assertEqual(result.metadata, expected.metadata)

    def test_captured_variable_qpy_round_trip(self):
        """Test that a CX rewrite and QPY preserve a captured variable."""
        flag = expr.Var.new("flag", types.Bool())
        circuit = QuantumCircuit(4, 1, captures=[flag])
        expected = circuit.copy_empty_like()
        circuit.ccx(0, 1, 2)
        for each in (circuit, expected):
            each.cx(3, 2)
            each.measure(3, 0)
            each.store(flag, each.clbits[0])
            each.x(2)
            each.x(0)
        circuit.ccx(0, 1, 2)
        expected.cx(1, 2)

        result = OptimizeToffoliPairs()(circuit)
        self.assertEqual(result, expected)
        buffer = io.BytesIO()
        qpy.dump(result, buffer)
        buffer.seek(0)
        (loaded,) = qpy.load(buffer)
        self.assertEqual(loaded, expected)
        self.assertEqual(list(loaded.iter_captured_vars()), [flag])

    @data("max_gap", "max_candidates", "max_qubits")
    def test_negative_limit(self, name):
        """Test that the constructor rejects each negative search limit."""
        with self.assertRaisesRegex(ValueError, name):
            OptimizeToffoliPairs(**{name: -1})

    def test_limits_exclude_all_pairs(self):
        """Test that a match requires at least one candidate and three qubits."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit, max_candidates=0)
        self.assert_unchanged(circuit, max_qubits=2)

    def test_gap_size_limit(self):
        """Test that gates on disjoint wires do not count toward the gap limit."""
        circuit = QuantumCircuit(5)
        circuit.ccx(0, 1, 2)
        circuit.h(3)
        circuit.t(3)
        circuit.cx(4, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(5)
        expected.h(3)
        expected.t(3)
        expected.cx(4, 2)
        self.assert_unchanged(circuit, max_gap=0)
        self.assert_rewritten(circuit, expected, max_gap=1)

    def test_gap_counts_shared_gate_once(self):
        """Test that a CX reached along both control wires counts once."""
        circuit = QuantumCircuit(3)
        circuit.ccx(0, 1, 2)
        circuit.cx(0, 1)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(3)
        expected.cx(0, 1)
        expected.cx(0, 2)
        self.assert_rewritten(circuit, expected, max_gap=1)

    def test_candidate_limit(self):
        """Test that the search needs three candidates to reach the first Toffoli gate."""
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
        expected = QuantumCircuit(5)
        expected.cx(3, 0)
        expected.ccx(0, 1, 2)
        expected.cx(4, 0)
        expected.ccx(0, 1, 2)
        expected.cx(4, 0)
        expected.cx(3, 0)
        self.assert_unchanged(circuit, max_candidates=2)
        self.assert_rewritten(circuit, expected, max_candidates=3)

    def test_qubit_limit(self):
        """Test the qubit limit on a pair that depends on seven qubits."""
        circuit = QuantumCircuit(7)
        circuit.ccx(0, 1, 2)
        circuit.ccx(5, 6, 2)
        circuit.ccx(4, 5, 2)
        circuit.ccx(3, 4, 2)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(7)
        expected.ccx(5, 6, 2)
        expected.ccx(4, 5, 2)
        expected.ccx(3, 4, 2)
        self.assert_unchanged(circuit, max_qubits=6)
        self.assert_rewritten(circuit, expected, max_qubits=7)

    def test_wide_cx_replacement(self):
        """Test that raising the qubit limit permits a wider truth table for a CX match."""
        width = 17
        circuit = QuantumCircuit(width)
        circuit.ccx(0, 1, 2)
        circuit.cx(range(3, width), 2)
        circuit.x(0)
        circuit.ccx(0, 1, 2)

        expected = QuantumCircuit(width)
        expected.cx(range(3, width), 2)
        expected.x(0)
        expected.cx(1, 2)
        self.assert_unchanged(circuit)
        self.assertEqual(OptimizeToffoliPairs(max_qubits=width)(circuit), expected)

    def test_seventh_qubit_changes_control(self):
        """Test that a change to a control when qubit 6 is one prevents cancellation."""
        circuit = QuantumCircuit(7)
        circuit.ccx(0, 1, 2)
        circuit.ccx(3, 4, 2)
        circuit.ccx(4, 5, 2)
        circuit.ccx(5, 6, 0)
        circuit.ccx(0, 1, 2)
        self.assert_unchanged(circuit)

    @data((12, False), (13, False), (12, True), (13, True))
    @unpack
    def test_control_order_in_toffoli_chain(self, width, flip):
        """Test that swapping controls in a wide gap preserves cancellation and CX matches."""
        chain = [0, 1, *range(3, width)]
        for controls in [(8, 10), (10, 8)]:
            with self.subTest(controls=controls):
                expected = QuantumCircuit(width)
                for i in range(len(chain) - 2):
                    expected.ccx(*chain[i : i + 3])
                expected.ccx(width - 2, width - 1, 8)
                expected.ccx(*controls, 2)
                if flip:
                    expected.x(0)

                circuit = QuantumCircuit(width)
                circuit.ccx(0, 1, 2)
                circuit.compose(expected, inplace=True)
                circuit.ccx(0, 1, 2)
                if flip:
                    expected.cx(1, 2)
                result = OptimizeToffoliPairs(max_qubits=width, basis_gates=["ccx"])(circuit)
                self.assertEqual(result, expected)

    @data(64, 65)
    def test_wide_commuting_gap(self, width):
        """Test that a wide gap of commuting gates cancels exactly at the qubit limit."""
        circuit = QuantumCircuit(width)
        expected = QuantumCircuit(width)
        circuit.ccx(0, 1, 2)
        for control in range(3, width):
            circuit.cx(control, 2)
            expected.cx(control, 2)
        circuit.ccx(0, 1, 2)

        options = {"basis_gates": ["ccx"], "max_gap": width - 3}
        self.assert_unchanged(circuit, max_qubits=width - 1, **options)
        self.assertEqual(OptimizeToffoliPairs(max_qubits=width, **options)(circuit), expected)

    def test_random_circuits(self):
        """Test that the pass preserves the unitary of random circuits."""
        gates = [XGate(), CXGate(), CCXGate(), TGate(), CZGate(), RCCXGate(), HGate()]
        for seed in range(200):
            rng = random.Random(seed)
            circuit = QuantumCircuit(5)
            # Repeat one triple so the search has pairs to try.
            toffoli_qubits = rng.sample(range(5), 3)
            for _ in range(rng.randint(5, 25)):
                if rng.random() < 0.3:
                    circuit.ccx(*toffoli_qubits)
                else:
                    gate = rng.choice(gates)
                    circuit.append(gate, rng.sample(range(5), gate.num_qubits))
            original = Operator(circuit)
            for basis_gates in (None, ["ccx", "cx"]):
                with self.subTest(seed=seed, basis_gates=basis_gates):
                    result = OptimizeToffoliPairs(basis_gates=basis_gates)(circuit)
                    self.assertEqual(Operator(result), original)

    @data(["cx", "rz", "sx", "x"], ["cx", "h", "t", "tdg"])
    def test_preset_pass_manager(self, basis_gates):
        """Test that the pass reduces the CX count in a preset pass manager."""
        # A four-controlled X gate that computes and uncomputes two ancilla qubits.
        circuit = QuantumCircuit(7)
        circuit.ccx(0, 1, 4)
        circuit.ccx(2, 4, 5)
        circuit.ccx(3, 5, 6)
        circuit.ccx(2, 4, 5)
        circuit.ccx(0, 1, 4)

        manager = generate_preset_pass_manager(
            optimization_level=2, basis_gates=basis_gates, seed_transpiler=42
        )
        baseline = manager.run(circuit)
        if manager.pre_init is None:
            manager.pre_init = PassManager()
        manager.pre_init.append(OptimizeToffoliPairs(basis_gates=basis_gates))
        result = manager.run(circuit)

        self.assertLess(result.count_ops()["cx"], baseline.count_ops()["cx"])
        self.assertEqual(Operator(result), Operator(circuit))


if __name__ == "__main__":
    unittest.main()
