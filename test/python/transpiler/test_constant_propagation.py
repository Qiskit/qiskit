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

"""Tests for the ConstantPropagation transpiler pass."""

import ddt
import numpy as np

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import (
    C3XGate,
    HGate,
    SdgGate,
    SGate,
    UnitaryGate,
    XGate,
    get_standard_gate_name_mapping,
)
from qiskit.quantum_info import Statevector
from qiskit.transpiler.passes import ConstantPropagation

from test import QiskitTestCase

# Gates preparing each of the six single-qubit states from |0>, together with the Pauli axis
# that stabilizes the state.
PREPARATIONS = {
    "0": ([], "Z"),
    "1": ([XGate()], "Z"),
    "+": ([HGate()], "X"),
    "-": ([XGate(), HGate()], "X"),
    "r": ([HGate(), SGate()], "Y"),
    "l": ([HGate(), SdgGate()], "Y"),
}

# Single-qubit standard gates, with the Pauli axis of their eigenstates for generic parameters
# (``None`` if no two of the six states are eigenstates).
SINGLE_QUBIT_GATES = {
    "id": "all",
    "x": "X",
    "sx": "X",
    "sxdg": "X",
    "rx": "X",
    "y": "Y",
    "ry": "Y",
    "z": "Z",
    "s": "Z",
    "sdg": "Z",
    "t": "Z",
    "tdg": "Z",
    "rz": "Z",
    "p": "Z",
    "u1": "Z",
    "h": None,
    "r": None,
    "u": None,
    "u2": None,
    "u3": None,
}

# Generic angles, so that the gates are not accidentally the identity or a Pauli gate.
ANGLES = [0.37, -1.23, 2.9]


def standard_gate(name, params=None):
    """A standard gate with the given name, with ``params`` or generic angles as parameters."""
    gate = get_standard_gate_name_mapping()[name]
    if params is None:
        params = ANGLES[: len(gate.params)]
    return gate.base_class(*params) if gate.params else gate


def prepare(circuit, state, qubit):
    """Appends gates preparing ``state`` (one of the keys of ``PREPARATIONS``) on ``qubit``."""
    for gate in PREPARATIONS[state][0]:
        circuit.append(gate, [qubit])


def scramble(circuit, qubit):
    """Puts ``qubit`` into a state which is not one of the six states tracked by the pass."""
    circuit.h(qubit)
    circuit.t(qubit)


def random_circuit(rng, num_qubits, num_gates):
    """A random circuit of standard gates, biased towards Clifford gates and CCX, so that qubits
    stay in known states for a while and controlled gates often have known controls."""
    frequent = [
        "id",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "cx",
        "cy",
        "cz",
        "swap",
        "ccx",
    ]
    frequent = [name for name in frequent if standard_gate(name).num_qubits <= num_qubits]
    others = [
        name
        for name, gate in get_standard_gate_name_mapping().items()
        if getattr(gate, "_standard_gate", None) is not None
        and 1 <= gate.num_qubits <= min(num_qubits, 3)
    ]
    special_angles = [0.0, np.pi / 2, np.pi, -np.pi / 2, np.pi / 4]
    circuit = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        name = rng.choice(frequent) if rng.random() < 0.5 else rng.choice(others)
        num_params = len(get_standard_gate_name_mapping()[name].params)
        params = [
            rng.choice(special_angles) if rng.random() < 0.5 else rng.uniform(-np.pi, np.pi)
            for _ in range(num_params)
        ]
        gate = standard_gate(name, params)
        qubits = rng.permutation(num_qubits)[: gate.num_qubits].tolist()
        circuit.append(gate, qubits)
    return circuit


@ddt.ddt
class TestConstantPropagation(QiskitTestCase):
    """Test the ConstantPropagation pass."""

    def run_and_check(self, circuit):
        """Runs the pass and checks that the final state (including the global phase) is
        unchanged. Returns the output circuit."""
        out = ConstantPropagation()(circuit)
        self.assertEqual(Statevector(out), Statevector(circuit))
        return out

    # ---------------------------------------------------------------------------------------------
    # Single-qubit gates
    # ---------------------------------------------------------------------------------------------

    @ddt.data(*SINGLE_QUBIT_GATES)
    def test_single_qubit_gate_on_eigenstate_is_removed(self, name):
        """A single-qubit gate is removed exactly when its qubit is in one of its eigenstates."""
        gate = standard_gate(name)
        for state, (_, axis) in PREPARATIONS.items():
            with self.subTest(state=state):
                # Act on qubit 1 rather than on qubit 0, to also exercise the qubit mapping.
                circuit = QuantumCircuit(2)
                prepare(circuit, state, 1)
                circuit.append(gate, [1])
                out = self.run_and_check(circuit)
                removed = circuit.count_ops()[name] - out.count_ops().get(name, 0)
                self.assertEqual(removed, int(SINGLE_QUBIT_GATES[name] in ("all", axis)))

    def test_x_on_minus_is_a_global_phase(self):
        """X on |-> is removed, and only contributes a global phase of pi."""
        circuit = QuantumCircuit(1)
        circuit.x(0)
        circuit.h(0)
        circuit.x(0)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {"x": 1, "h": 1})

    def test_diagonal_gates_on_zero_are_removed(self):
        """Diagonal gates on |0> are removed."""
        circuit = QuantumCircuit(1)
        circuit.z(0)
        circuit.s(0)
        circuit.t(0)
        circuit.rz(0.3, 0)
        circuit.p(0.7, 0)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {})

    def test_parameterized_gate_on_eigenstate(self):
        """A gate with a symbolic parameter on an eigenstate becomes a symbolic global phase."""
        theta = Parameter("θ")
        circuit = QuantumCircuit(1)
        circuit.rz(theta, 0)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out.count_ops(), {})
        self.assertEqual(out.global_phase, -0.5 * theta)

    def test_global_phase_is_kept(self):
        """The global phase of the input circuit is kept."""
        circuit = QuantumCircuit(2, global_phase=0.5)
        circuit.x(0)
        circuit.cx(0, 1)
        out = self.run_and_check(circuit)
        self.assertAlmostEqual(out.global_phase, 0.5)

    # ---------------------------------------------------------------------------------------------
    # Controlled gates
    # ---------------------------------------------------------------------------------------------

    def test_control_in_zero_removes_gate(self):
        """A controlled gate with a control in |0> is removed."""
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.h(2)
        circuit.ccx(0, 1, 2)
        circuit.cry(0.4, 1, 0)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {"h": 2})

    def test_control_in_one_is_dropped(self):
        """A control in |1> is dropped, also when the control is not the first qubit."""
        circuit = QuantumCircuit(2)
        circuit.x(1)
        circuit.cx(1, 0)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {"x": 2})

    def test_controlled_phase_gate_is_symmetric(self):
        """For controlled-phase gates, every qubit acts as a control."""
        theta = Parameter("θ")
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cp(theta, 0, 1)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out.count_ops(), {"h": 1})

    def test_controlled_phase_gate_with_all_qubits_in_one(self):
        """A controlled-phase gate with all qubits in |1> becomes a global phase."""
        circuit = QuantumCircuit(3)
        circuit.x([0, 1, 2])
        circuit.ccz(0, 1, 2)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {"x": 3})
        self.assertAlmostEqual(out.global_phase, np.pi)

    def test_all_controls_in_one_are_dropped_at_once(self):
        """Two of three controls in |1>: C3SX becomes CSX. There is no standard gate for SX
        with two controls, so dropping the controls one at a time would not work."""
        circuit = QuantumCircuit(4)
        circuit.x(0)
        circuit.x(1)
        circuit.h(2)
        circuit.append(standard_gate("c3sx"), [0, 1, 2, 3])
        out = self.run_and_check(circuit)
        self.assertNotIn("c3sx", out.count_ops())
        self.assertEqual(out.count_ops()["csx"], 1)

    def test_rewrites_are_simplified_again(self):
        """Both controls in |1> and the target in |+>: CCX becomes X, which is then removed."""
        circuit = QuantumCircuit(3)
        circuit.x(1)
        circuit.x(2)
        circuit.h(0)
        circuit.ccx(1, 2, 0)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {"x": 2, "h": 1})

    def test_phase_kickback_on_minus_target(self):
        """Control in |+>, target in |->: CX becomes Z on the control."""
        circuit = QuantumCircuit(2)
        circuit.h(0)
        prepare(circuit, "-", 1)
        circuit.cx(0, 1)
        out = self.run_and_check(circuit)
        self.assertNotIn("cx", out.count_ops())
        self.assertEqual(out.count_ops()["z"], 1)

    def test_phase_kickback_with_three_controls(self):
        """Controls in |+>, target in |->: C3X becomes CCZ on the controls."""
        circuit = QuantumCircuit(4)
        circuit.h([0, 1, 2])
        prepare(circuit, "-", 3)
        circuit.append(C3XGate(), [0, 1, 2, 3])
        out = self.run_and_check(circuit)
        self.assertNotIn("mcx", out.count_ops())
        self.assertEqual(out.count_ops()["ccz"], 1)

    def test_open_controls_keep_the_state(self):
        """Gates with open controls are not standard gates; the final state is kept."""
        circuit = QuantumCircuit(3)
        circuit.x(0)
        circuit.mcx([0, 1], 2, ctrl_state="01")
        circuit.cx(2, 0)
        self.run_and_check(circuit)

    # ---------------------------------------------------------------------------------------------
    # SWAP gates
    # ---------------------------------------------------------------------------------------------

    def test_swap_of_equal_known_states_is_removed(self):
        """A SWAP of two qubits in the same known state is removed."""
        circuit = QuantumCircuit(2)
        circuit.h([0, 1])
        circuit.swap(0, 1)
        out = self.run_and_check(circuit)
        self.assertEqual(out.count_ops(), {"h": 2})

    @ddt.idata((s0, s1) for s0 in PREPARATIONS for s1 in PREPARATIONS if s0 != s1)
    @ddt.unpack
    def test_swap_of_known_states_uses_single_qubit_gates(self, s0, s1):
        """A SWAP of two qubits in different known states becomes single-qubit gates."""
        for qubits in ([0, 1], [1, 0]):
            with self.subTest(qubits=qubits):
                circuit = QuantumCircuit(2)
                prepare(circuit, s0, 0)
                prepare(circuit, s1, 1)
                circuit.swap(*qubits)
                out = self.run_and_check(circuit)
                self.assertTrue(all(inst.operation.num_qubits == 1 for inst in out.data))

    @ddt.data(*PREPARATIONS)
    def test_swap_with_one_known_state_uses_two_cx(self, state):
        """A SWAP of a qubit in a known state and a qubit in an unknown state becomes two CX
        gates (and single-qubit gates)."""
        for known, unknown in ((0, 1), (1, 0)):
            with self.subTest(known=known):
                circuit = QuantumCircuit(2)
                prepare(circuit, state, known)
                scramble(circuit, unknown)
                circuit.swap(0, 1)
                out = self.run_and_check(circuit)
                self.assertNotIn("swap", out.count_ops())
                self.assertEqual(out.count_ops()["cx"], 2)

    def test_swap_of_unknown_states_is_kept(self):
        """A SWAP of two qubits in unknown states is kept."""
        circuit = QuantumCircuit(2)
        scramble(circuit, 0)
        scramble(circuit, 1)
        circuit.swap(0, 1)
        out = self.run_and_check(circuit)
        self.assertEqual(out, circuit)

    def test_state_is_kept_through_rewritten_swap(self):
        """Qubit 1 is in |1> and qubit 0 is unknown. The SWAP becomes two CX gates, after which
        qubit 0 is known to be in |1>. Hence the Z gate on qubit 0 is removed, and the CX gate
        controlled on qubit 0 is replaced by an X gate."""
        circuit = QuantumCircuit(3)
        scramble(circuit, 0)
        scramble(circuit, 2)
        circuit.x(1)
        circuit.swap(0, 1)
        circuit.z(0)
        circuit.cx(0, 2)
        out = self.run_and_check(circuit)
        self.assertNotIn("swap", out.count_ops())
        self.assertNotIn("z", out.count_ops())
        self.assertEqual(out.count_ops()["cx"], 2)

    def test_cswap_with_control_in_one_is_simplified_as_swap(self):
        """The control is in |1>, so the CSWAP is a SWAP of |1> and |+>."""
        circuit = QuantumCircuit(3)
        circuit.x(0)
        circuit.x(1)
        circuit.h(2)
        circuit.cswap(0, 1, 2)
        out = self.run_and_check(circuit)
        self.assertTrue(all(inst.operation.num_qubits == 1 for inst in out.data))

    # ---------------------------------------------------------------------------------------------
    # Non-unitary operations and operations unknown to the pass
    # ---------------------------------------------------------------------------------------------

    def test_measure_keeps_computational_basis_states(self):
        """A measurement keeps |0> and |1>, so a later CX controlled on the qubit is removed."""
        circuit = QuantumCircuit(2, 1)
        circuit.measure(0, 0)
        circuit.cx(0, 1)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out.count_ops(), {"measure": 1})

    def test_measure_forgets_other_states(self):
        """A measurement of a qubit in |+> makes its state unknown."""
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.cx(0, 1)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out, circuit)

    def test_reset_in_zero_is_removed(self):
        """A reset of a qubit in |0> is removed."""
        circuit = QuantumCircuit(1)
        circuit.reset(0)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out.count_ops(), {})

    def test_reset_sets_state_to_zero(self):
        """After a reset, the qubit is known to be in |0>."""
        circuit = QuantumCircuit(1)
        circuit.h(0)
        circuit.reset(0)
        circuit.z(0)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out.count_ops(), {"h": 1, "reset": 1})

    def test_barrier_and_delay_keep_the_state(self):
        """Barriers and delays are kept, and do not change the tracked states."""
        circuit = QuantumCircuit(2)
        circuit.barrier()
        circuit.delay(100, 0)
        circuit.cx(0, 1)
        out = ConstantPropagation()(circuit)
        self.assertEqual(out.count_ops(), {"barrier": 1, "delay": 1})

    def test_unknown_operations_make_state_unknown(self):
        """Operations that are not standard gates make the states of their qubits unknown."""
        custom = QuantumCircuit(1, name="custom")
        custom.z(0)
        circuit = QuantumCircuit(3)
        circuit.append(UnitaryGate(np.array([[0, 1], [1, 0]])), [0])
        circuit.append(custom.to_gate(), [1])
        circuit.cx(0, 2)
        circuit.z(1)
        out = self.run_and_check(circuit)
        self.assertEqual(out, circuit)

    def test_control_flow_makes_state_unknown(self):
        """The pass does not look into control-flow operations, and the states of their qubits
        become unknown. Other qubits are not affected."""
        circuit = QuantumCircuit(3, 1)
        circuit.x(0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.cx(1, 2)
        circuit.cx(0, 2)
        circuit.cx(1, 2)
        out = ConstantPropagation()(circuit)
        expected = QuantumCircuit(3, 1)
        expected.x(0)
        with expected.if_test((expected.clbits[0], 1)):
            expected.cx(1, 2)
        expected.x(2)
        expected.cx(1, 2)
        self.assertEqual(out, expected)

    # ---------------------------------------------------------------------------------------------
    # Random circuits
    # ---------------------------------------------------------------------------------------------

    @ddt.data(*range(50))
    def test_random_circuits_keep_the_final_state(self, seed):
        """The pass keeps the final state of random circuits, including the global phase."""
        rng = np.random.default_rng(seed)
        circuit = random_circuit(rng, rng.integers(3, 6), 40)
        self.run_and_check(circuit)
