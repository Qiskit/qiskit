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

"""Tests of the block-pair resynthesis pass."""

import io
from unittest.mock import patch

import numpy as np
from ddt import data, ddt, unpack

from qiskit import QuantumCircuit, generate_preset_pass_manager, qpy
from qiskit.circuit import Barrier, Gate, IfElseOp, Parameter
from qiskit.circuit.library import (
    CUGate,
    CXGate,
    CZGate,
    HGate,
    RXGate,
    RZGate,
    SwapGate,
    SXGate,
    TGate,
    UGate,
    XGate,
)
from qiskit.circuit.random import random_circuit
from qiskit.converters import circuit_to_dag
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import CouplingMap, PassManager, Target
from qiskit.transpiler.passes import (
    ConsolidateBlocks,
    GatesInBasis,
    Optimize1qGatesDecomposition,
    ResynthesizeBlockPairs,
    UnitarySynthesis,
)
from qiskit.transpiler.passes.optimization import resynthesize_block_pairs as bp
from test import QiskitTestCase

BASIS = ["u", "cx"]

# The matrices of issue 17443, written to the last bit: the round-off in the 0.5 entries is
# what the test needs.  "perturbed" is "unperturbed" times -iYY, plus terms 2**-65 as large.
_RE, _IM, _TINY = 0.5000000000000004, 0.5000000000000001, 2.0**-65
_P, _Q = complex(_RE, _IM), complex(-_IM, _RE)
_TP, _TQ = _TINY * _P, _TINY * _Q
CAPTURED = {
    "unperturbed": np.array([[_P, _Q, 0, 0], [0, 0, _P, _Q], [0, 0, _Q, _P], [-_Q, -_P, 0, 0]]),
    "perturbed": np.array(
        [[-_TP, _TQ, _P, _Q], [-_P, -_Q, -_TP, _TQ], [_Q, _P, _TQ, -_TP], [-_TQ, _TP, _Q, _P]]
    ),
}


def cx_cost(circuit):
    """The CX gates ``circuit`` needs when each of its two-qubit blocks is synthesized alone."""
    passes = [ConsolidateBlocks(basis_gates=BASIS, force_consolidate=True), UnitarySynthesis(BASIS)]
    return PassManager(passes).run(circuit).count_ops().get("cx", 0)


def swap_gap_cx(*bits):
    """The example of the pass: ``swap(0, 1)`` and ``cx(0, 1)`` with ``cx(0, 2)`` between them.

    The two CX gates share a control and commute, so the last one can cancel a CX of the
    SWAP: five CX gates become three."""
    qc = QuantumCircuit(*(bits or (3,)))
    qc.swap(0, 1)
    qc.cx(0, 2)
    qc.cx(0, 1)
    return qc


def swap_gap_cx_in_cx(first=0, second=1, other=2, num_clbits=0):
    """The example with its SWAP written as three CX gates, so that it is in the native gates.

    The pair is on ``first`` and ``second``, and the CX in the gap goes to ``other``."""
    qc = QuantumCircuit(3, num_clbits)
    qc.cx(first, second)
    qc.cx(second, first)
    qc.cx(first, second)
    qc.cx(first, other)
    qc.cx(first, second)
    return qc


def qpy_version_16(circuit):
    """``circuit`` after a round trip through QPY version 16."""
    buffer = io.BytesIO()
    qpy.dump(circuit, buffer, version=16)
    buffer.seek(0)
    return qpy.load(buffer)[0]


def without_if_else(circuit):
    """``circuit`` without its ``if_else`` instructions, so that it has an ``Operator``."""
    out = circuit.copy()
    out.data = [item for item in circuit.data if item.operation.name != "if_else"]
    return out


def unsupported_configurations():
    """Targets and basis lists in which the pass cannot write a changed block, each named
    after the rule it breaks."""
    u = UGate(Parameter("a"), Parameter("b"), Parameter("c"))
    discrete, missing, fixed, bounded, opaque, x_as_sx, opaque_u = (
        Target(num_qubits=3) for _ in range(7)
    )
    # Qubit 1 has H and T alone, which no Euler basis is made of.
    discrete.add_instruction(u, {(0,): None, (2,): None})
    discrete.add_instruction(HGate(), {(1,): None})
    discrete.add_instruction(TGate(), {(1,): None})
    discrete.add_instruction(CXGate(), {(0, 1): None, (1, 2): None})
    # Qubit 1 has CX gates and no single-qubit gate.
    missing.add_instruction(u, {(0,): None, (2,): None})
    missing.add_instruction(CXGate(), {(0, 1): None, (1, 2): None})
    # RZ has one angle, or a range of angles.
    fixed.add_instruction(RZGate(0.5))
    bounded.add_instruction(RZGate(Parameter("theta")), angle_bounds=[(-0.5, 0.5)])
    for target in (fixed, bounded):
        target.add_instruction(SXGate())
        target.add_instruction(CXGate())
    # The target gives the name of a standard gate to another operation.
    opaque.add_instruction(u)
    opaque.add_instruction(Gate("cx", 2, []))
    for target in (x_as_sx, opaque_u):
        target.add_instruction(CXGate())
        target.add_instruction(RZGate(Parameter("theta")))
    x_as_sx.add_instruction(XGate(), name="sx")
    # RZ and SX would do, but synthesis prefers U whenever the target has that name.
    opaque_u.add_instruction(SXGate())
    opaque_u.add_instruction(Gate("u", 1, []), name="u")
    return {
        "discrete_gates_on_a_qubit": {"target": discrete},
        "no_single_qubit_gate_on_a_qubit": {"target": missing},
        "fixed_angle": {"target": fixed},
        "bounded_angle": {"target": bounded},
        "opaque_two_qubit_gate": {"target": opaque},
        "other_gate_under_euler_name": {"target": x_as_sx},
        "opaque_gate_under_euler_name": {"target": opaque_u},
        "discrete_basis": {"basis_gates": ["h", "t", "tdg", "cx"]},
        "no_two_qubit_gate": {"basis_gates": ["u"]},
        "rzz": {"basis_gates": ["u", "cz", "rzz"]},
        "iswap": {"basis_gates": ["u", "iswap"]},
        "custom_gate": {"basis_gates": ["u", "cx", "custom"]},
    }


UNSUPPORTED = unsupported_configurations()


class BlockPairTestCase(QiskitTestCase):
    """The two results a test expects of the pass."""

    def assert_improved(self, circuit, before, after, pass_=None):
        """Check that the pass keeps the operator, global phase included, and takes the CX
        cost of ``circuit`` from ``before`` to ``after``.  Returns the output."""
        out = (pass_ or ResynthesizeBlockPairs(basis_gates=BASIS))(circuit)
        np.testing.assert_allclose(Operator(out).data, Operator(circuit).data, rtol=0, atol=1e-9)
        self.assertEqual((cx_cost(circuit), cx_cost(out)), (before, after))
        return out

    def assert_unchanged(self, circuit, pass_=None):
        """Check that the pass returns ``circuit`` as it is."""
        out = (pass_ or ResynthesizeBlockPairs(basis_gates=BASIS))(circuit)
        self.assertEqual(out, circuit)


@ddt
class TestResynthesizeBlockPairs(BlockPairTestCase):
    """The pass through its public interface."""

    # Pairs that improve

    def test_cx_with_shared_control_in_gap(self):
        """The example: the last CX crosses the gap and cancels a CX of the SWAP."""
        out = self.assert_improved(swap_gap_cx(), 5, 3)
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})

    @data("cx", "cz", "ecr")
    def test_native_basis(self, two_qubit_gate):
        """A circuit in the basis of the target is improved and stays in that basis."""
        target = GenericBackendV2(3, basis_gates=["u", two_qubit_gate], seed=1).target
        native = generate_preset_pass_manager(0, target=target).run(swap_gap_cx())
        out = self.assert_improved(native, 5, 3, ResynthesizeBlockPairs(target=target))
        self.assertEqual(set(out.count_ops()), {"u", two_qubit_gate})

    def test_single_qubit_gates_around_gap(self):
        """Single-qubit gates join the block next to them and do not stop the helper gate.

        After the rewrite they are merged with the single-qubit gates of the new blocks."""
        qc = QuantumCircuit(3)
        qc.h(1)
        qc.swap(0, 1)
        qc.rz(0.3, 0)
        qc.cx(0, 2)
        qc.rz(-0.3, 0)
        qc.cx(0, 1)
        qc.h(1)
        out = self.assert_improved(qc, 5, 3)
        self.assertEqual(Optimize1qGatesDecomposition(BASIS)(out), out)

    def test_operator_changes_in_gap(self):
        """Z enters the gap and leaves it as another operator, which need not be a Pauli.

        The partner is a CX controlled by that operator, so it still cancels."""
        rotation = UGate(0.2, 0.3, 0.4)
        turned_cx = QuantumCircuit(2)
        turned_cx.append(rotation.inverse(), [0])
        turned_cx.cx(0, 1)
        turned_cx.append(rotation, [0])
        qc = QuantumCircuit(3)
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.append(rotation, [0])
        qc.unitary(Operator(turned_cx), [0, 1])
        self.assert_improved(qc, 5, 3)

    def test_cheapest_helper_is_chosen(self):
        """The pair on (0, 1) costs three CX gates, and two helper gates improve it.

        The first one tried brings it to two CX gates and the second to one.  Taking the first
        would leave five CX gates in the circuit."""
        qc = QuantumCircuit(3)
        qc.swap(0, 2)
        qc.cx(0, 1)
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.cy(0, 1)
        self.assert_improved(qc, 7, 4)

    def test_run_that_is_the_identity(self):
        """The run CX; CX multiplies to the identity and is a block like any other.

        The SWAP is then the partner of the block before it and of the block after it."""
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.cx(0, 1)
        qc.cx(0, 2)
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.cx(0, 1)
        self.assert_improved(qc, 6, 4)

    def test_run_with_unitary_gate(self):
        """A pair of wires with a ``UnitaryGate`` is multiplied out gate by gate.

        The last CX has its control on the higher wire, so the order of the wires matters."""
        qc = QuantumCircuit(3)
        qc.unitary(SwapGate().to_matrix(), [0, 1])
        qc.cx(2, 0)
        qc.cx(1, 0)
        self.assert_improved(qc, 5, 3)

    def test_second_sweep(self):
        """The pair on (1, 2) comes first in a sweep and improves only after the pair on (0, 1)."""
        qc = QuantumCircuit(3)
        qc.cx(0, 2)
        qc.cz(2, 1)
        qc.cx(2, 1)
        qc.cz(0, 1)
        qc.cx(2, 1)
        qc.cx(0, 1)
        self.assert_improved(qc, 5, 3)

    def test_long_run_in_gap(self):
        """A run of 1600 gates in the gap carries round-off of about 1e-13.

        Round-off can then make the synthesis of a candidate fail, or keep the pair from
        improving on another platform.  The output must be right either way."""
        qc = QuantumCircuit(3)
        qc.cz(0, 1)
        qc.cx(0, 2)
        for _ in range(1600):
            qc.rz(0.1, 0)
        qc.cz(0, 1)
        out = ResynthesizeBlockPairs(basis_gates=BASIS)(qc)
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=1e-10)
        self.assertLessEqual(cx_cost(out), cx_cost(qc))

    def test_matrices_of_issue_17443(self):
        """Two captured matrices that are equal up to -iYY and round-off cost the same.

        ``TwoQubitBasisDecomposer.num_basis_gates`` gives 2 for one and 0 for the other.  The
        pass counts the CX gates of the synthesis instead, which is 2 for both."""
        outputs = []
        for matrix in CAPTURED.values():
            qc = QuantumCircuit(3)
            qc.unitary(matrix, [0, 1])
            qc.cx(0, 2)
            qc.cx(0, 1)
            outputs.append(self.assert_improved(qc, 4, 2))
        with_yy = QuantumCircuit(3, global_phase=np.pi / 2)
        with_yy.y(0)
        with_yy.y(1)
        self.assertEqual(Operator(with_yy.compose(outputs[1])), Operator(outputs[0]))

    @data(4, 6)
    def test_routed_circuit(self, num_qubits):
        """On a routed circuit the output is native and has no more two-qubit gates."""
        qc = random_circuit(num_qubits, 10, max_operands=2, seed=120 + num_qubits)
        manager = generate_preset_pass_manager(
            2, basis_gates=BASIS, coupling_map=CouplingMap.from_line(num_qubits), seed_transpiler=11
        )
        routed = manager.run(qc)
        out = ResynthesizeBlockPairs(basis_gates=BASIS)(routed)
        self.assertEqual(Operator(out), Operator(routed))
        self.assertLessEqual(out.num_nonlocal_gates(), routed.num_nonlocal_gates())
        self.assertEqual(set(out.count_ops()), set(BASIS))

    # Pairs that stay as they are

    def test_swap_in_gap(self):
        """No Pauli of wire 0 stays on wire 0 through a SWAP, so the pair has no helper gate.

        Without a rewrite the pass returns the DAG it was given and sets no property."""
        qc = QuantumCircuit(3)
        qc.swap(0, 1)
        qc.swap(0, 2)
        qc.cx(0, 1)
        dag = circuit_to_dag(qc)
        pass_ = ResynthesizeBlockPairs(basis_gates=BASIS)
        self.assertIs(pass_.run(dag), dag)
        self.assertEqual(dag, circuit_to_dag(qc))
        self.assertEqual(dict(pass_.property_set), {})

    def test_no_pauli_crosses_whole_gap(self):
        """Only Z crosses ``cx(0, 2)`` and only X crosses ``cx(3, 0)``."""
        qc = QuantumCircuit(4)
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.cx(3, 0)
        qc.cx(0, 1)
        self.assert_unchanged(qc)

    def test_measure_or_barrier_in_gap(self):
        """An instruction that is not a gate stops every push that reaches it."""
        measured = QuantumCircuit(3, 1)
        measured.swap(0, 1)
        measured.measure(0, 0)
        measured.cx(0, 1)
        self.assert_unchanged(measured)
        with_barrier = QuantumCircuit(3)
        with_barrier.swap(0, 1)
        with_barrier.barrier(0)
        with_barrier.cx(0, 1)
        self.assert_unchanged(with_barrier)

    def test_tolerance_of_a_push(self):
        """Pushing Z through RXX(angle) has an infidelity of 0.8 angle², and a push allows 1e-12.

        So RXX(1.1e-6) is crossed and the two CZ gates cancel, which moves the output 1.1e-6
        away from the input.  RXX(1.2e-6) is not crossed, though RXX(2e-6) itself is only 8e-13
        away from the identity, which ``RemoveIdentityEquivalent`` would accept."""

        def cz_pair_around_rxx(angle):
            qc = QuantumCircuit(3)
            qc.cz(0, 1)
            qc.rxx(angle, 0, 2)
            qc.cz(0, 1)
            return qc

        qc = cz_pair_around_rxx(1.1e-6)
        out = ResynthesizeBlockPairs(basis_gates=BASIS)(qc)
        self.assertEqual(cx_cost(out), 0)
        np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=0, atol=2e-6)
        self.assert_unchanged(cz_pair_around_rxx(1.2e-6))
        self.assert_unchanged(cz_pair_around_rxx(2e-6))

    def test_gap_must_preserve_product(self):
        """A gap block U that is not quite unitary can have U X U† = X but U X != X U."""
        scale = 1 + 1e-6
        swap = SwapGate().to_matrix()
        reverse_cx = swap @ CXGate().to_matrix() @ swap
        qc = QuantumCircuit(3)
        qc.cx(1, 0)
        qc.unitary(reverse_cx @ np.kron(np.eye(2), np.diag([scale, 1 / scale])), [0, 2])
        qc.cx(1, 0)
        self.assert_unchanged(qc)

    def test_tolerance_of_unitarity(self):
        """A block is rewritten only if it is unitary within the tolerance of ``UnitaryGate``.

        For (1 + excess) SWAP, M†M - I has a Frobenius norm of about 4 excess, and the
        tolerance is 1e-8.  ``UnitaryGate`` itself accepts both matrices."""

        def scaled_swap_gap_cx(excess):
            qc = QuantumCircuit(3)
            qc.unitary((1 + excess) * SwapGate().to_matrix(), [0, 1])
            qc.cx(0, 2)
            qc.cx(0, 1)
            return qc

        out = ResynthesizeBlockPairs(basis_gates=BASIS)(scaled_swap_gap_cx(2.4e-9))
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})
        self.assert_unchanged(scaled_swap_gap_cx(2.6e-9))

    def test_near_unitary_gap(self):
        """A scaled identity in the gap lets every Pauli through but scales what comes out.

        A rewrite would give an output whose inverse is not the inverse of the input."""
        qc = QuantumCircuit(3)
        qc.cz(0, 1)
        qc.unitary((1 + 1e-7) * np.eye(4), [0, 2])
        qc.cz(0, 1)
        qc.h(1)
        out = ResynthesizeBlockPairs()(qc)
        self.assertEqual(Operator(out.inverse()), Operator(qc.inverse()))

    def test_near_unitary_endpoint(self):
        """An H and a diagonal matrix that is not quite unitary make a block whose rewrite
        could have columns that are not orthogonal.  Every block written stays unitary."""
        scale = 1 + 1e-7
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.unitary(np.diag([scale, 1 / scale]), [0])
        qc.cx(0, 1)
        qc.cx(0, 2)
        qc.cx(0, 1)
        for instruction in ResynthesizeBlockPairs()(qc).get_instructions("unitary"):
            self.assertTrue(Operator(instruction.operation).is_unitary())

    def test_single_precision_block(self):
        """``UnitaryGate`` accepts this single-precision CU, whose synthesis fails."""
        matrix = CUGate(0.31, 0.41, 0.51, 0).to_matrix().astype(np.complex64)
        qc = QuantumCircuit(3)
        qc.unitary(matrix, [0, 1])
        qc.cx(0, 2)
        qc.cz(0, 1)
        self.assert_unchanged(qc)

    # Gates the pass does not read

    def test_run_with_custom_gate(self):
        """A run that holds a gate that is neither standard nor a ``UnitaryGate`` is not read.

        Read as the CZ that its matrix is, the last custom gate would cancel the later CZ."""

        class CustomCZ(Gate):
            def __init__(self):
                super().__init__("custom", 2, [])

            def __array__(self, dtype=None, copy=None):
                return CZGate().to_matrix()

        defined = QuantumCircuit(2, name="custom")
        defined.cz(0, 1)
        for gate in (Gate("custom", 2, []), defined.to_gate(), CustomCZ()):
            with self.subTest(gate=gate):
                qc = QuantumCircuit(3)
                qc.append(gate, [0, 1])
                qc.cx(1, 2)
                qc.cz(0, 1)
                self.assert_unchanged(qc)

    def test_custom_gate_does_not_hide_later_pair(self):
        """The run with the custom gate is skipped; the pair after it still improves."""
        custom = QuantumCircuit(2, name="custom")
        custom.h(0)
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.append(custom.to_gate(), [0, 1])
        qc.cx(0, 2)
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.cx(0, 1)
        out = self.assert_improved(qc, 7, 5)
        self.assertEqual(out.count_ops()["custom"], 1)

    def test_angle_without_matrix(self):
        """QPY version 16 stores a bound angle as an integer, and the gate then has no matrix.

        Its run is not read, and the single-qubit cleanup, which needs a matrix, is skipped."""
        angle = Parameter("angle")
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.rz(angle.bind({angle: 1}), 1)
        qc.cx(0, 2)
        qc.swap(0, 1)
        qc.cx(0, 2)
        qc.cx(0, 1)
        out = ResynthesizeBlockPairs(basis_gates=BASIS)(qpy_version_16(qc))
        self.assertEqual(Operator(out), Operator(qc))
        self.assertEqual((cx_cost(qc), cx_cost(out)), (7, 5))

    def test_angle_without_matrix_in_control_flow(self):
        """The same angle inside an ``if`` body also rules out the cleanup, which enters bodies."""
        angle = Parameter("angle")
        qc = swap_gap_cx(4, 1)
        with qc.if_test((qc.clbits[0], True)):
            qc.rz(angle.bind({angle: 1}), 3)
        loaded = qpy_version_16(qc)
        out = ResynthesizeBlockPairs(basis_gates=BASIS)(loaded)
        self.assertNotIn("swap", out.count_ops())
        self.assertEqual(
            out.get_instructions("if_else")[0].operation.blocks,
            loaded.get_instructions("if_else")[0].operation.blocks,
        )

    # Native gates

    @data({}, {"basis_gates": []}, {"coupling_map": CouplingMap([(0, 1)])})
    def test_without_basis(self, options):
        """Without a target or basis gates the changed blocks stay ``UnitaryGate`` instructions.

        A coupling map alone does not count as native gates."""
        out = self.assert_improved(swap_gap_cx(), 5, 3, ResynthesizeBlockPairs(**options))
        self.assertEqual(out.count_ops(), {"unitary": 2, "cx": 1})

    @data(*UNSUPPORTED)
    def test_unsupported_configuration(self, name):
        """Native gates in which the pass could not write a changed block leave the circuit
        as it is.  Each name says which rule the configuration breaks."""
        self.assert_unchanged(swap_gap_cx_in_cx(), ResynthesizeBlockPairs(**UNSUPPORTED[name]))

    def test_control_flow_name_in_basis(self):
        """A basis may list the name of a control-flow operation."""
        pass_ = ResynthesizeBlockPairs(basis_gates=["u", "cx", "if_else"])
        out = self.assert_improved(swap_gap_cx(), 5, 3, pass_)
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})

    def test_target_takes_precedence(self):
        """With a target, the basis gates and coupling map are ignored."""
        target = GenericBackendV2(3, basis_gates=BASIS, seed=1).target
        qc = swap_gap_cx_in_cx()
        pass_ = ResynthesizeBlockPairs(target, ["u", "iswap"], CouplingMap([(1, 2)]))
        out = self.assert_improved(qc, 5, 3, pass_)
        self.assertEqual(out, ResynthesizeBlockPairs(target)(qc))

    @data(0, None)
    def test_target_without_qubit_count(self, num_qubits):
        """The gates of a target without a number of qubits are on any qubits."""
        target = Target(num_qubits=num_qubits)
        target.add_instruction(UGate(Parameter("a"), Parameter("b"), Parameter("c")))
        target.add_instruction(CXGate())
        out = self.assert_improved(swap_gap_cx_in_cx(), 5, 3, ResynthesizeBlockPairs(target))
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})

    def test_target_with_two_qubit_barrier(self):
        """A barrier on two qubits in the target is not taken for a two-qubit gate."""
        target = Target(num_qubits=3)
        target.add_instruction(UGate(Parameter("a"), Parameter("b"), Parameter("c")))
        target.add_instruction(CXGate())
        target.add_instruction(Barrier(2))
        self.assert_improved(swap_gap_cx_in_cx(), 5, 3, ResynthesizeBlockPairs(target))

    @data(None, 0)
    def test_cleanup_on_target_with_alias(self, num_qubits):
        """The target has RX only for one angle, under the name ``rx_pi2``.  The single-qubit
        cleanup must not write RX for other angles."""
        target = Target(num_qubits=num_qubits)
        target.add_instruction(RXGate(np.pi / 2), name="rx_pi2")
        target.add_instruction(RZGate(Parameter("theta")))
        target.add_instruction(SXGate())
        target.add_instruction(CXGate())
        out = self.assert_improved(swap_gap_cx_in_cx(), 5, 3, ResynthesizeBlockPairs(target))
        self.assertLessEqual(set(out.count_ops()), set(target.operation_names))

    def test_approximation_degree(self):
        """The degree reaches the synthesis that writes the changed blocks, not the search.

        At 0 the changed blocks keep no CX gate, so one CX is left, the one in the gap."""
        qc = swap_gap_cx_in_cx()
        exact = ResynthesizeBlockPairs(basis_gates=BASIS, approximation_degree=1.0)(qc)
        self.assertEqual(exact.count_ops()["cx"], 3)
        rough = ResynthesizeBlockPairs(basis_gates=BASIS, approximation_degree=0.0)(qc)
        self.assertEqual(rough.count_ops()["cx"], 1)

    def test_coupling_map(self):
        """Without a target, CX gates are written in the directions of the coupling map."""
        qc = swap_gap_cx()
        coupling_map = CouplingMap([(1, 0), (0, 2)])
        pass_ = ResynthesizeBlockPairs(basis_gates=BASIS, coupling_map=coupling_map)
        out = self.assert_improved(qc, 5, 3, pass_)
        pairs = [[qc.find_bit(qubit).index for qubit in item.qubits] for item in out.data]
        self.assertEqual([pair for pair in pairs if len(pair) == 2], [[1, 0], [1, 0], [0, 2]])

    def test_coupling_map_without_pair(self):
        """A changed block on two qubits that the coupling map does not connect is not written,
        nor is the single-qubit cleanup run, which would turn the H gate into a U gate."""
        qc = swap_gap_cx()
        qc.h(2)
        pass_ = ResynthesizeBlockPairs(basis_gates=BASIS, coupling_map=CouplingMap([(0, 2)]))
        self.assert_unchanged(qc, pass_)

    def test_synthesis_outside_angle_bounds(self):
        """The target has RZ and SX for any angle, and U only for angles up to 0.01.

        Synthesis picks U anyway, so the changed blocks cannot be written."""
        target = Target(num_qubits=3)
        target.add_instruction(RZGate(Parameter("theta")))
        target.add_instruction(SXGate())
        angles = [Parameter("a"), Parameter("b"), Parameter("c")]
        target.add_instruction(UGate(*angles), angle_bounds=[(-0.01, 0.01)] * 3)
        target.add_instruction(CXGate())
        self.assert_unchanged(swap_gap_cx_in_cx(), ResynthesizeBlockPairs(target))

    def test_rewrites_are_all_or_none(self):
        """Two pairs improve, but the target has no two-qubit gate on qubits 3 and 4.

        Then neither pair is rewritten.  Without the second pair, the first one is."""
        target = Target(num_qubits=5)
        target.add_instruction(UGate(Parameter("a"), Parameter("b"), Parameter("c")))
        target.add_instruction(CXGate(), {(0, 1): None, (0, 2): None, (3, 2): None})
        qc = swap_gap_cx(5)
        out = self.assert_improved(qc, 5, 3, ResynthesizeBlockPairs(target))
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3})
        qc.swap(3, 4)
        qc.cx(3, 2)
        qc.cx(3, 4)
        self.assert_unchanged(qc, ResynthesizeBlockPairs(target))


class TestResynthesizeBlockPairsQubitsDiffer(BlockPairTestCase):
    """Targets whose qubits do not all have the same single-qubit gates.

    Synthesis takes the Euler basis of a block from its first qubit, and the single-qubit
    cleanup reads a wire inside a control-flow body as the physical qubit of that index."""

    def target(self):
        """Qubits 0 and 2 have U, and qubit 1 has RZ and SX.  Every pair has CX."""
        target = Target(num_qubits=3)
        target.add_instruction(
            UGate(Parameter("a"), Parameter("b"), Parameter("c")), {(0,): None, (2,): None}
        )
        target.add_instruction(RZGate(Parameter("theta")), {(1,): None})
        target.add_instruction(SXGate(), {(1,): None})
        target.add_instruction(CXGate())
        target.add_instruction(IfElseOp, name="if_else")
        return target

    @staticmethod
    def add_if_on_qubit_1(qc, angle):
        """An ``if`` whose body is native to qubit 1, and is mergeable."""
        with qc.if_test((qc.clbits[0], True)):
            qc.sx(1)
            qc.rz(angle, 1)
            qc.sx(1)
        return qc

    def test_block_on_qubits_with_different_gates(self):
        """The pair on (0, 1) would be written with U on qubit 1, which has none.

        No cleanup may be relied on to repair that: with an angle from QPY version 16 that
        has no matrix, the cleanup does not run."""
        angle = Parameter("angle")
        pass_ = ResynthesizeBlockPairs(self.target())
        qc = self.add_if_on_qubit_1(swap_gap_cx_in_cx(num_clbits=1), 0.4)
        self.assert_unchanged(qc, pass_)
        qc = self.add_if_on_qubit_1(swap_gap_cx_in_cx(num_clbits=1), angle.bind({angle: 1}))
        self.assert_unchanged(qpy_version_16(qc), pass_)

    def test_cleanup_keeps_body_native(self):
        """The pair on (0, 2) is supported.  The cleanup would read wire 0 of the body of the
        ``if`` on qubit 1 as qubit 0, and write U there, so it is not run."""
        qc = self.add_if_on_qubit_1(swap_gap_cx_in_cx(0, 2, 1, num_clbits=1), 0.4)
        target = self.target()
        out = ResynthesizeBlockPairs(target)(qc)
        self.assertEqual(out.count_ops(), {"u": 6, "cx": 3, "if_else": 1})
        self.assertEqual(out.data[-1], qc.data[-1])
        self.assertEqual(Operator(without_if_else(out)), Operator(without_if_else(qc)))
        check = GatesInBasis(target=target)
        check(out)
        self.assertTrue(check.property_set["all_gates_in_basis"])

    def test_qubit_without_gates(self):
        """A target gives no gates to a faulty qubit, here qubit 0.

        Pairs on the other qubits are still rewritten, without the cleanup: it fails on a body
        whose wire 0 it reads as qubit 0.  A circuit that needs qubit 0 is left as it is."""
        target = Target(num_qubits=4)
        working = {(1,): None, (2,): None, (3,): None}
        target.add_instruction(UGate(Parameter("a"), Parameter("b"), Parameter("c")), working)
        target.add_instruction(CXGate(), {(1, 2): None, (2, 1): None, (1, 3): None})
        qc = QuantumCircuit(4, 1)
        qc.cx(1, 2)
        qc.cx(2, 1)
        qc.cx(1, 2)
        qc.cx(1, 3)
        qc.cx(1, 2)
        with qc.if_test((qc.clbits[0], True)):
            qc.u(0.1, 0.2, 0.3, 3)
            qc.u(0.3, 0.2, 0.1, 3)
        out = ResynthesizeBlockPairs(target)(qc)
        self.assertEqual(out.count_ops()["cx"], 3)
        self.assertEqual(out.data[-1], qc.data[-1])
        self.assertEqual(Operator(without_if_else(out)), Operator(without_if_else(qc)))
        check = GatesInBasis(target=target)
        check(without_if_else(out))
        self.assertTrue(check.property_set["all_gates_in_basis"])
        needs_qubit_0 = QuantumCircuit(4)
        needs_qubit_0.compose(swap_gap_cx_in_cx(), inplace=True)
        self.assert_unchanged(needs_qubit_0, ResynthesizeBlockPairs(target))


@ddt
class TestResynthesizeBlockPairsInternals(BlockPairTestCase):
    """Tests that need a private name of the module, because the inputs of the pass cannot set
    up what they check: a synthesis that is wrong or off by a given phase, work that is
    skipped, a gap of 400 blocks, or which of two ways computed a matrix."""

    @data(
        (0, 0, 0, 0),
        (np.pi / 4, 0, 0, 1),
        (0.3, 0.2, 0, 2),
        (np.pi / 4, np.pi / 4, 0, 2),
        (0.3, 0.2, 1e-9, 2),
        (np.pi / 8, np.pi / 8, 1.1e-6, 2),
        (0.3, 0.2, 0.1, 3),
        (np.pi / 4, 0.2, 0.1, 3),
        (np.pi / 4, np.pi / 4, np.pi / 4, 3),
    )
    @unpack
    def test_cx_lower_bound(self, xx, yy, zz, expected):
        """The bound of exp(i(xx XX + yy YY + zz ZZ)) between single-qubit gates.

        The row with zz = 1.1e-6 is within an infidelity of 1e-12 of a two-CX gate."""
        qc = QuantumCircuit(2, global_phase=0.37)
        qc.u(0.2, 0.3, 0.4, 0)
        qc.u(-0.7, 0.1, -0.2, 1)
        qc.rxx(-2 * xx, 0, 1)
        qc.ryy(-2 * yy, 0, 1)
        qc.rzz(-2 * zz, 0, 1)
        qc.u(1.1, -0.5, 0.6, 0)
        qc.u(0.4, 0.9, -1.3, 1)
        self.assertEqual(bp._bound(Operator(qc).data), expected)

    def test_lower_bound_skips_syntheses(self):
        """Every candidate of two generic blocks is bound by six CX, what the pair costs now.

        So only the two blocks themselves are synthesized."""
        qc = QuantumCircuit(3)
        qc.unitary(random_unitary(4, seed=1), [0, 1])
        qc.rzz(0.4, 1, 2)
        qc.unitary(random_unitary(4, seed=2), [0, 1])
        with patch.object(bp, "_DECOMPOSER", wraps=bp._DECOMPOSER) as decompose:
            self.assert_unchanged(qc)
        self.assertEqual(decompose.call_count, 2)

    def test_wrong_synthesis_is_not_used(self):
        """A CX count is used only if its synthesis reproduces the matrix it was counted for.

        The decomposer is made to return a lone X gate, which has no CX, for one matrix: a
        block of the pair, or a block of its cheapest candidate, the one with a CX helper."""
        swap, cx = SwapGate().to_matrix(), CXGate().to_matrix()
        lone_x = QuantumCircuit(2)
        lone_x.x(0)
        decompose = bp._DECOMPOSER
        for wrong in (swap, cx, cx @ swap, cx @ cx):

            def synthesis(matrix, use_dag, wrong=wrong):
                if np.array_equal(matrix, wrong):
                    return circuit_to_dag(lone_x)
                return decompose(matrix, use_dag=use_dag)

            with self.subTest(wrong=wrong), patch.object(bp, "_DECOMPOSER", synthesis):
                self.assert_unchanged(swap_gap_cx())

    def test_tolerance_of_a_synthesis(self):
        """A synthesis may differ from its matrix by an infidelity of 1e-12, global phase
        included.  The synthesis of the SWAP is given an extra phase, which costs about
        0.8 phase²: 8e-13 at 1e-6 and 3.2e-12 at 2e-6."""
        swap = SwapGate().to_matrix()
        decompose = bp._DECOMPOSER

        def synthesis_with_phase(phase):
            def synthesis(matrix, use_dag):
                out = decompose(matrix, use_dag=use_dag)
                if np.array_equal(matrix, swap):
                    out.global_phase += phase
                return out

            return synthesis

        with patch.object(bp, "_DECOMPOSER", synthesis_with_phase(1e-6)):
            self.assert_improved(swap_gap_cx(), 5, 3)
        with patch.object(bp, "_DECOMPOSER", synthesis_with_phase(2e-6)):
            self.assert_unchanged(swap_gap_cx())

    def test_gap_limit(self):
        """A pair is tried only if at most ``_MAX_GAP`` blocks lie between its blocks on a wire."""

        def pair_with_gap(length):
            qc = QuantumCircuit(5)
            qc.swap(0, 1)
            for other in range(2, 2 + length):
                qc.cx(0, other)
            qc.cx(0, 1)
            return qc

        with patch.object(bp, "_MAX_GAP", 2):
            self.assert_improved(pair_with_gap(2), 6, 4)
            self.assert_unchanged(pair_with_gap(3))

    def test_block_matrices_from_consolidation(self):
        """Runs of standard gates get their matrices from ``ConsolidateBlocks`` on a copy."""
        dag = circuit_to_dag(swap_gap_cx())
        with patch.object(bp, "_product", side_effect=AssertionError("multiplied gate by gate")):
            blocks, _, _ = bp._collect(dag)
        self.assertEqual([block.wires for block in blocks], [(0, 1), (0, 2), (0, 1)])
        for block, gate in zip(blocks, (SwapGate(), CXGate(), CXGate())):
            np.testing.assert_allclose(block.matrix, gate.to_matrix(), rtol=0, atol=1e-14)

    def test_gate_named_like_a_consolidated_block(self):
        """An opaque gate named ``unitary`` is not taken for a block of the consolidated copy.

        The run CX; CX is the identity and leaves the copy, so the copy has as many gates of
        that name on (0, 1) as there are runs.  The pair of wires is multiplied out instead."""
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.cx(0, 1)
        qc.append(Gate("unitary", 2, [Parameter("angle")]), [0, 1])
        qc.cx(0, 2)
        qc.cx(0, 1)
        blocks, _, _ = bp._collect(circuit_to_dag(qc))
        self.assertEqual([block.wires for block in blocks], [(0, 1), (0, 2), (0, 1)])
        np.testing.assert_array_equal(blocks[0].matrix, np.eye(4))
        np.testing.assert_array_equal(blocks[2].matrix, CXGate().to_matrix())
        self.assert_unchanged(qc)
