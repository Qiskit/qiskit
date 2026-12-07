# This code is part of Qiskit.
#
# (C) Copyright IBM 2023.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


# Since the import is nearly entirely delegated to an external package, most of the testing is done
# there.  Here we need to test our wrapping behavior for base functionality and exceptions.  We
# don't want to get into a situation where updates to `qiskit_qasm3_import` breaks Terra's test
# suite due to too specific tests on the Terra side.

import os
import tempfile
import unittest

from qiskit import qasm3
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import library as lib, annotation
from qiskit.utils import optionals
from test import QiskitTestCase


@unittest.skipUnless(optionals.HAS_QASM3_IMPORT, "need qiskit-qasm3-import for OpenQASM 3 imports")
class TestOldQASM3Import(QiskitTestCase):
    # These tests are for the `qiskit-qasm3-import` hooks, not the native one.

    def test_import_errors_converted(self):
        with self.assertRaises(qasm3.QASM3ImporterError):
            qasm3.loads("OPENQASM 3.0; qubit[2.5] q;")

    def test_loads_can_succeed(self):
        program = """
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] qr;
            bit[2] cr;
            h qr[0];
            cx qr[0], qr[1];
            cr[0] = measure qr[0];
            cr[1] = measure qr[1];
        """
        parsed = qasm3.loads(program)
        expected = QuantumCircuit(QuantumRegister(2, "qr"), ClassicalRegister(2, "cr"))
        expected.h(0)
        expected.cx(0, 1)
        expected.measure(0, 0)
        expected.measure(1, 1)
        self.assertEqual(parsed, expected)

    def test_load_can_succeed(self):
        program = """
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] qr;
            bit[2] cr;
            h qr[0];
            cx qr[0], qr[1];
            cr[0] = measure qr[0];
            cr[1] = measure qr[1];
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, "bell.qasm")
            with open(tmp_path, "w") as fptr:
                fptr.write(program)
            parsed = qasm3.load(tmp_path)
        expected = QuantumCircuit(QuantumRegister(2, "qr"), ClassicalRegister(2, "cr"))
        expected.h(0)
        expected.cx(0, 1)
        expected.measure(0, 0)
        expected.measure(1, 1)
        self.assertEqual(parsed, expected)

    def test_annotations(self):
        # Protected by the class-level `skipUnless`.
        import qiskit_qasm3_import

        if getattr(qiskit_qasm3_import, "VERSION_PARTS", (0, 0, 0)) < (0, 6):
            raise unittest.SkipTest("needs qiskit_qasm3_import>=0.6.0'")
        assert_in = self.assertIn
        assert_equal = self.assertEqual

        class MyStr(annotation.Annotation):
            namespace = "my.str"

            def __init__(self, x):
                self.x = x

            def __eq__(self, other):
                return isinstance(other, MyStr) and self.x == other.x

        class MyInt(annotation.Annotation):
            namespace = "my.int"

            def __init__(self, x):
                self.x = x

            def __eq__(self, other):
                return isinstance(other, MyInt) and self.x == other.x

        class Static(annotation.Annotation):
            namespace = "static"

            def __eq__(self, other):
                return isinstance(other, Static)

        class StaticGlobal(annotation.Annotation):
            namespace = "static.global"

            def __eq__(self, other):
                return isinstance(other, StaticGlobal)

        class MyHandler(annotation.OpenQASM3Serializer):
            def load(self, namespace, payload):
                base, sub = namespace.split(".", 1)
                assert_equal(base, "my")
                assert_in(sub, ("str", "int"))
                if sub == "int":
                    return MyInt(int(payload, 16))
                return MyStr(payload)

            def dump(self, annotation):
                raise NotImplementedError("unused in test")

        skip_triggered = False

        class ExactStaticHandler(annotation.OpenQASM3Serializer):
            def load(self, namespace, payload):
                assert_equal(namespace[:6], "static")
                assert_equal(payload, "")
                if namespace != "static":
                    # This triggers on the `static.global` one.
                    nonlocal skip_triggered
                    skip_triggered = True
                    return NotImplemented
                return Static()

            def dump(self, annotation):
                raise NotImplementedError("unused in test")

        class GlobalHandler(annotation.OpenQASM3Serializer):
            def load(self, namespace, payload):
                # This is registered as the global handler, but should only be called when handling
                # `static.global`.
                assert_equal(namespace, "static.global")
                assert_equal(payload, "")
                return StaticGlobal()

            def dump(self, annotation):
                raise NotImplementedError("unused in test")

        program = """
            OPENQASM 3.0;
            @my.str hello, world
            @my.int 0x0a
            box {
                @static
                @static.global
                box {}
            }
        """
        qc = qasm3.loads(
            program,
            annotation_handlers={
                "my": MyHandler(),
                "static": ExactStaticHandler(),
                "": GlobalHandler(),
            },
        )
        expected = QuantumCircuit()
        with expected.box([MyInt(10), MyStr("hello, world")]):
            with expected.box([StaticGlobal(), Static()]):
                pass
        self.assertEqual(qc, expected)
        self.assertTrue(skip_triggered)

    def test_num_qubits_physical(self):
        """Test num_qubits equal the number of qubits in the loaded circuit
        having only physical qubits
        """
        program = """
            OPENQASM 3.0;
            include "stdgates.inc";
            h $0;
            cx $2, $1;
        """
        out = qasm3.loads(program, num_qubits=5)
        self.assertEqual(out.num_qubits, 5)

    def test_num_qubits_virtual(self):
        """Test num_qubits equal the number of qubits in the loaded circuit
        having only physical qubits
        """
        program = """
            OPENQASM 3.0;
            include "stdgates.inc";
            qubit[2] qr;
            h qr[0];
            cx qr[0], qr[1];
        """
        out = qasm3.loads(program, num_qubits=5)
        self.assertEqual(out.num_qubits, 5)

    def test_loads_virtual_qubits(self):
        """Test circuit equivalence of base circuit with loaded circuit
        from OpenQASM3 string having only virtual qubits
        """
        num_qubits = 10
        qc = QuantumCircuit(num_qubits)
        for i in range(0, num_qubits, 2):
            qc.h(i)
            qc.cx(i, i + 1)
        qc_ser = qasm3.dumps(qc)
        qc_unser = qasm3.loads(qc_ser, num_qubits=num_qubits)
        self.assertEqual(qc_unser, qc)

    def test_num_qubits_less_raises_error(self):
        """Test error is raised when num_qubits less than qubits present in the circuit"""
        num_qubits = 10
        qc = QuantumCircuit(num_qubits)
        for i in range(0, num_qubits, 2):
            qc.h(i)
            qc.cx(i, i + 1)
        qc_ser = qasm3.dumps(qc)
        with self.assertRaisesRegex(ValueError, "Number of qubits cannot .* qubits"):
            qasm3.loads(qc_ser, num_qubits=5)

    def test_custom_gate_inspectable(self):
        """Test that the `CustomGate` object can be inspected programmatically after creation."""
        custom = qasm3.CustomGate(lib.CXGate, "cx", 0, 2)
        self.assertEqual(custom.name, "cx")
        self.assertEqual(custom.num_params, 0)
        self.assertEqual(custom.num_qubits, 2)

        self.assertIsInstance(qasm3.STDGATES_INC_GATES[0], qasm3.CustomGate)
        stdgates = {
            gate.name: (gate.num_params, gate.num_qubits) for gate in qasm3.STDGATES_INC_GATES
        }
        self.assertEqual(stdgates["rx"], (1, 1))
        self.assertEqual(stdgates["cphase"], (1, 2))
