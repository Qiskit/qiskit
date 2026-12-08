# This code is part of Qiskit.
#
# (C) Copyright IBM 2019, 2023.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Isometry tests."""

import unittest
import numpy as np
from ddt import ddt, data, unpack

from qiskit.quantum_info import random_unitary
from qiskit import QuantumCircuit
from qiskit import QuantumRegister
from qiskit.compiler import transpile
from qiskit.quantum_info import Operator
from qiskit.circuit.library.generalized_gates import Isometry
from qiskit.exceptions import QiskitError
from test import QiskitTestCase


@ddt
class TestIsometry(QiskitTestCase):
    """Qiskit isometry tests."""

    @data(
        np.eye(2, 2),
        random_unitary(2, seed=868540).data,
        np.eye(4, 4),
        random_unitary(4, seed=16785).data[:, 0],
        np.eye(4, 4)[:, 0:2],
        random_unitary(4, seed=660477).data,
        np.eye(4, 4)[:, np.random.RandomState(seed=719010).permutation(4)][:, 0:2],
        np.eye(8, 8)[:, np.random.RandomState(seed=544326).permutation(8)],
        random_unitary(8, seed=247924).data[:, 0:4],
        random_unitary(8, seed=765720).data,
        random_unitary(16, seed=278663).data,
        random_unitary(16, seed=406498).data[:, 0:8],
    )
    def test_isometry(self, iso):
        """Tests for the decomposition of isometries from m to n qubits"""
        if len(iso.shape) == 1:
            iso = iso.reshape((len(iso), 1))
        num_q_output = int(np.log2(iso.shape[0]))
        num_q_input = int(np.log2(iso.shape[1]))
        qc = QuantumCircuit(num_q_output)

        gate = Isometry(iso, num_ancillas_zero=0, num_ancillas_dirty=0)
        qc.append(gate, qc.qubits)

        # Verify the circuit can be decomposed
        self.assertIsInstance(qc.decompose(), QuantumCircuit)

        # Decompose the gate
        qc = transpile(qc, basis_gates=["u1", "u3", "u2", "cx", "id"])

        # Simulate the decomposed gate
        unitary = Operator(qc).data
        iso_from_circuit = unitary[::, 0 : 2**num_q_input]
        iso_desired = iso

        self.assertTrue(np.allclose(iso_from_circuit, iso_desired))

    @data(
        np.eye(2, 2),
        random_unitary(2, seed=99506).data,
        np.eye(4, 4),
        random_unitary(4, seed=673459).data[:, 0],
        np.eye(4, 4)[:, 0:2],
        random_unitary(4, seed=124090).data,
        np.eye(4, 4)[:, np.random.RandomState(seed=889848).permutation(4)][:, 0:2],
        np.eye(8, 8)[:, np.random.RandomState(seed=94795).permutation(8)],
        random_unitary(8, seed=986292).data[:, 0:4],
        random_unitary(8, seed=632121).data,
        random_unitary(16, seed=623107).data,
        random_unitary(16, seed=889326).data[:, 0:8],
    )
    def test_isometry_tolerance(self, iso):
        """Tests for the decomposition of isometries from m to n qubits with a custom tolerance"""
        if len(iso.shape) == 1:
            iso = iso.reshape((len(iso), 1))
        num_q_output = int(np.log2(iso.shape[0]))
        num_q_input = int(np.log2(iso.shape[1]))
        qc = QuantumCircuit(num_q_output)

        # Compute isometry with custom tolerance
        gate = Isometry(iso, num_ancillas_zero=0, num_ancillas_dirty=0, epsilon=1e-3)
        qc.append(gate, qc.qubits)

        # Verify the circuit can be decomposed
        self.assertIsInstance(qc.decompose(), QuantumCircuit)

        # Decompose the gate
        qc = transpile(qc, basis_gates=["u1", "u3", "u2", "cx", "id"])

        # Simulate the decomposed gate
        unitary = Operator(qc).data
        iso_from_circuit = unitary[::, 0 : 2**num_q_input]
        self.assertTrue(np.allclose(iso_from_circuit, iso))

    @data(
        np.eye(2, 2),
        random_unitary(2, seed=272225).data,
        np.eye(4, 4),
        random_unitary(4, seed=592640).data[:, 0],
        np.eye(4, 4)[:, 0:2],
        random_unitary(4, seed=714210).data,
        np.eye(4, 4)[:, np.random.RandomState(seed=719934).permutation(4)][:, 0:2],
        np.eye(8, 8)[:, np.random.RandomState(seed=284469).permutation(8)],
        random_unitary(8, seed=656745).data[:, 0:4],
        random_unitary(8, seed=583813).data,
        random_unitary(16, seed=101363).data,
        random_unitary(16, seed=583429).data[:, 0:8],
    )
    def test_isometry_inverse(self, iso):
        """Tests for the inverse of isometries from m to n qubits"""
        if len(iso.shape) == 1:
            iso = iso.reshape((len(iso), 1))

        num_q_output = int(np.log2(iso.shape[0]))

        q = QuantumRegister(num_q_output)
        qc = QuantumCircuit(q)
        qc.append(Isometry(iso, 0, 0), q)
        qc.append(Isometry(iso, 0, 0).inverse(), q)

        result = Operator(qc)
        np.testing.assert_array_almost_equal(result.data, np.identity(result.dim[0]))

    @data(
        np.eye(2, 2),
        random_unitary(2, seed=297102).data,
        np.eye(4, 4),
        random_unitary(4, seed=123642).data,
        random_unitary(8, seed=568288).data,
    )
    def test_isometry_repeat(self, iso):
        """Tests for the repeat of isometries from n to n qubits"""
        iso_gate = Isometry(iso, 0, 0)

        op = Operator(iso_gate)
        op_double = Operator(iso_gate.repeat(2))
        np.testing.assert_array_almost_equal(op @ op, op_double)

    @data(
        (np.eye(2, 2), 1, 0),
        (np.eye(2, 2), 0, 1),
        (random_unitary(4, seed=55021).data[:, 0:2], 1, 0),
        (random_unitary(4, seed=55022).data[:, 0:2], 0, 1),
        (random_unitary(4, seed=55023).data[:, 0:2], 1, 1),
    )
    @unpack
    def test_isometry_with_ancillas(self, iso, num_ancillas_zero, num_ancillas_dirty):
        """Tests the decomposition with zero and dirty ancilla qubits."""
        num_q_output = int(np.log2(iso.shape[0]))
        num_q_input = int(np.log2(iso.shape[1]))
        total_qubits = num_q_output + num_ancillas_zero + num_ancillas_dirty
        qc = QuantumCircuit(total_qubits)

        gate = Isometry(
            iso, num_ancillas_zero=num_ancillas_zero, num_ancillas_dirty=num_ancillas_dirty
        )
        self.assertEqual(gate.num_qubits, total_qubits)
        qc.append(gate, qc.qubits)

        qc = transpile(qc, basis_gates=["u1", "u3", "u2", "cx", "id"])
        unitary = Operator(qc).data
        iso_from_circuit = unitary[0 : 2**num_q_output, 0 : 2**num_q_input]

        self.assertTrue(np.allclose(iso_from_circuit, iso, atol=1e-7))

    @data(
        (np.ones((3, 2)), "number of rows"),
        (np.eye(4, 4)[:, 0:3], "number of columns"),
        (np.eye(2, 4), "more columns than rows"),
        (2 * np.eye(4, 4)[:, 0:2], "non orthonormal"),
    )
    @unpack
    def test_isometry_invalid_input(self, iso, message):
        """Tests that an input that is not an isometry raises an error"""
        with self.assertRaisesRegex(QiskitError, message):
            Isometry(iso, 0, 0)

    def test_isometry_ancillas_are_untouched(self):
        """Tests that the ancilla qubits are not acted on by the isometry"""
        iso = random_unitary(4, seed=55024).data[:, 0:2]

        # The ancilla qubits are the most significant qubits
        unitary = Operator(Isometry(iso, 1, 1)).data

        self.assertTrue(np.allclose(unitary, np.kron(np.eye(4), unitary[0:4, 0:4]), atol=1e-7))

    def test_isometry_inverse_with_ancillas(self):
        """Tests for the inverse of isometries with zero and dirty ancilla qubits"""
        iso = random_unitary(4, seed=21735).data[:, 0:2]
        gate = Isometry(iso, 1, 1)

        qc = QuantumCircuit(4)
        qc.append(gate, qc.qubits)
        qc.append(gate.inverse(), qc.qubits)

        result = Operator(qc)
        np.testing.assert_array_almost_equal(result.data, np.identity(result.dim[0]))

    def test_isometry_definition_is_flat(self):
        """Tests that the definition holds basic gates and no nested synthesis gates"""
        gate = Isometry(random_unitary(8, seed=31478).data, 0, 0)

        names = set(gate.definition.decompose().count_ops())

        self.assertTrue({"multiplexer", "MCGupDiag", "diagonal"}.isdisjoint(names))

    @data(np.float64, np.complex64, np.int64)
    def test_isometry_iso_data_dtype(self, dtype):
        """Tests that the definition is built when ``iso_data`` is not a complex128 array"""
        iso = np.eye(4, 4)[:, 0:2]
        gate = Isometry(iso, 0, 0)
        gate.iso_data = iso.astype(dtype)

        unitary = Operator(gate).data

        self.assertTrue(np.allclose(unitary[::, 0:2], iso))


if __name__ == "__main__":
    unittest.main()
