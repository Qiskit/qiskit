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


"""Test the InstructionDurationCheck pass"""

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.transpiler.passes import InstructionDurationCheck
from test import QiskitTestCase
from ddt import ddt, data, unpack


@ddt
class TestInstructionDurationCheck(QiskitTestCase):
    """Test InstructionDurationCheck class"""

    @data((16, 1, 100, True), (16, 1, 112, False), (1, 16, 100, True), (48, 16, 32, True))
    @unpack
    def test_instruction_duration_check_alignment(
        self, acquire_alignment, pulse_alignment, delay, expected
    ):
        """Test alignment check in InstructionDurationCheck"""
        qc = QuantumCircuit(1, 1)
        qc.delay(delay, 0)
        qc.measure(0, 0)

        check = InstructionDurationCheck(acquire_alignment, pulse_alignment)
        check(qc)
        self.assertEqual(check.property_set["reschedule_required"], expected)

    def test_bound_delay_duration(self):
        """An aligned delay in dt remains aligned after parameter binding."""
        theta = Parameter("theta")
        qc = QuantumCircuit(1)
        qc.delay(theta, 0, unit="dt")
        bound = qc.assign_parameters({theta: 32})

        check = InstructionDurationCheck(acquire_alignment=16, pulse_alignment=16)
        check(bound)
        self.assertFalse(check.property_set["reschedule_required"])
