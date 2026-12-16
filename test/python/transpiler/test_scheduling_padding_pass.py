# This code is part of Qiskit.
#
# (C) Copyright IBM 2020.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test the Scheduling/PadDelay passes"""

import unittest

from ddt import ddt, data
from qiskit import QuantumCircuit
from qiskit.circuit import Duration, Measure
from qiskit.circuit.classical import expr
from qiskit.circuit.library import CXGate, HGate
from qiskit.transpiler import PropertySet
from qiskit.transpiler.instruction_durations import InstructionDurations
from qiskit.transpiler.passes import (
    ASAPScheduleAnalysis,
    ALAPScheduleAnalysis,
    ConstrainedReschedule,
    PadDelay,
    TimeUnitConversion,
)
from qiskit.transpiler.passmanager import PassManager
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.target import Target, InstructionProperties
from test import QiskitTestCase


@ddt
class TestSchedulingAndPaddingPass(QiskitTestCase):
    """Tests the Scheduling passes"""

    def test_alap_agree_with_reverse_asap_reverse(self):
        """Test if ALAP schedule agrees with doubly-reversed ASAP schedule."""
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.delay(500, 1)
        qc.cx(0, 1)
        qc.measure_all()

        durations = InstructionDurations(
            [("h", 0, 200), ("cx", [0, 1], 700), ("measure", None, 1000)], dt=1e-7
        )

        pm = PassManager([ALAPScheduleAnalysis(durations), PadDelay(durations=durations)])
        alap_qc = pm.run(qc)

        pm = PassManager([ASAPScheduleAnalysis(durations), PadDelay(durations=durations)])
        new_qc = pm.run(qc.reverse_ops())
        new_qc = new_qc.reverse_ops()
        new_qc.name = new_qc.name

        self.assertEqual(alap_qc, new_qc)

    def test_alap_agree_with_reverse_asap_with_target(self):
        """Test if ALAP schedule agrees with doubly-reversed ASAP schedule."""
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.delay(500, 1)
        qc.cx(0, 1)
        qc.measure_all()

        target = Target(num_qubits=2, dt=3.5555555555555554)
        target.add_instruction(HGate(), {(0,): InstructionProperties(duration=200)})
        target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=700)})
        target.add_instruction(
            Measure(),
            {
                (0,): InstructionProperties(duration=1000),
                (1,): InstructionProperties(duration=1000),
            },
        )

        pm = PassManager([ALAPScheduleAnalysis(target=target), PadDelay(target=target)])
        alap_qc = pm.run(qc)

        pm = PassManager([ASAPScheduleAnalysis(target=target), PadDelay(target=target)])
        new_qc = pm.run(qc.reverse_ops())
        new_qc = new_qc.reverse_ops()
        new_qc.name = new_qc.name

        self.assertEqual(alap_qc, new_qc)

    @data(ALAPScheduleAnalysis, ASAPScheduleAnalysis)
    def test_measure_after_measure(self, schedule_pass):
        """Test if ALAP/ASAP schedules circuits with measure after measure with a common clbit.
        See: https://github.com/Qiskit/qiskit-terra/issues/7654

        (input)
             ┌───┐┌─┐
        q_0: ┤ X ├┤M├───
             └───┘└╥┘┌─┐
        q_1: ──────╫─┤M├
                   ║ └╥┘
        c: 1/══════╩══╩═
                   0  0

        (scheduled)
                    ┌───┐       ┌─┐┌─────────────────┐
        q_0: ───────┤ X ├───────┤M├┤ Delay(1000[dt]) ├
             ┌──────┴───┴──────┐└╥┘└───────┬─┬───────┘
        q_1: ┤ Delay(1200[dt]) ├─╫─────────┤M├────────
             └─────────────────┘ ║         └╥┘
        c: 1/════════════════════╩══════════╩═════════
                                 0          0
        """
        qc = QuantumCircuit(2, 1)
        qc.x(0)
        qc.measure(0, 0)
        qc.measure(1, 0)

        durations = InstructionDurations([("x", None, 200), ("measure", None, 1000)], dt=1e-7)
        pm = PassManager([schedule_pass(durations), PadDelay(durations=durations)])
        scheduled = pm.run(qc)

        expected = QuantumCircuit(2, 1)
        expected.x(0)
        expected.measure(0, 0)
        expected.delay(1200, 1)
        expected.measure(1, 0)
        expected.delay(1000, 0)

        self.assertEqual(expected, scheduled)

    @data(ALAPScheduleAnalysis, ASAPScheduleAnalysis)
    def test_empty_circuit(self, schedule_pass):
        """An empty circuit is trivially scheduled, so we should succeed without error."""
        target = Target(num_qubits=4)
        target.add_instruction(
            CXGate(), {(i, i + 1): InstructionProperties(duration=1e-3) for i in range(3)}
        )
        target.add_instruction(
            Measure(), {(i,): InstructionProperties(duration=1e-3) for i in range(4)}
        )
        qc = QuantumCircuit(4, 4)
        property_set = PropertySet()
        pass_ = schedule_pass(target=target)
        pass_(qc, property_set=property_set)
        self.assertEqual(property_set["node_start_time"], {})

    @data(ALAPScheduleAnalysis, ASAPScheduleAnalysis)
    def test_shorter_measure_after_measure(self, schedule_pass):
        """Test if ALAP/ASAP schedules circuits with shorter measure after measure with a common clbit.

        (input)
             ┌─┐
        q_0: ┤M├───
             └╥┘┌─┐
        q_1: ─╫─┤M├
              ║ └╥┘
        c: 1/═╩══╩═
              0  0

        (scheduled)
                                ┌─┐┌────────────────┐
        q_0: ───────────────────┤M├┤ Delay(700[dt]) ├
             ┌─────────────────┐└╥┘└──────┬─┬───────┘
        q_1: ┤ Delay(1000[dt]) ├─╫────────┤M├────────
             └─────────────────┘ ║        └╥┘
        c: 1/════════════════════╩═════════╩═════════
                                 0         0
        """
        qc = QuantumCircuit(2, 1)
        qc.measure(0, 0)
        qc.measure(1, 0)

        durations = InstructionDurations([("measure", [0], 1000), ("measure", [1], 700)], dt=1e-7)
        pm = PassManager([schedule_pass(durations), PadDelay(durations=durations)])
        scheduled = pm.run(qc)

        expected = QuantumCircuit(2, 1)
        expected.measure(0, 0)
        expected.delay(1000, 1)
        expected.measure(1, 0)
        expected.delay(700, 0)

        self.assertEqual(expected, scheduled)

    def test_parallel_gate_different_length(self):
        """Test circuit having two parallel instruction with different length.

        (input)
             ┌───┐┌─┐
        q_0: ┤ X ├┤M├───
             ├───┤└╥┘┌─┐
        q_1: ┤ X ├─╫─┤M├
             └───┘ ║ └╥┘
        c: 2/══════╩══╩═
                   0  1

        (expected, ALAP)
             ┌────────────────┐┌───┐┌─┐
        q_0: ┤ Delay(200[dt]) ├┤ X ├┤M├
             └─────┬───┬──────┘└┬─┬┘└╥┘
        q_1: ──────┤ X ├────────┤M├──╫─
                   └───┘        └╥┘  ║
        c: 2/════════════════════╩═══╩═
                                 1   0

        (expected, ASAP)
             ┌───┐┌─┐┌────────────────┐
        q_0: ┤ X ├┤M├┤ Delay(200[dt]) ├
             ├───┤└╥┘└──────┬─┬───────┘
        q_1: ┤ X ├─╫────────┤M├────────
             └───┘ ║        └╥┘
        c: 2/══════╩═════════╩═════════
                   0         1

        """
        qc = QuantumCircuit(2, 2)
        qc.x(0)
        qc.x(1)
        qc.measure(0, 0)
        qc.measure(1, 1)

        durations = InstructionDurations(
            [("x", [0], 200), ("x", [1], 400), ("measure", None, 1000)], dt=1e-7
        )
        pm = PassManager([ALAPScheduleAnalysis(durations), PadDelay(durations=durations)])
        qc_alap = pm.run(qc)

        alap_expected = QuantumCircuit(2, 2)
        alap_expected.delay(200, 0)
        alap_expected.x(0)
        alap_expected.x(1)
        alap_expected.measure(0, 0)
        alap_expected.measure(1, 1)

        self.assertEqual(qc_alap, alap_expected)

        pm = PassManager([ASAPScheduleAnalysis(durations), PadDelay(durations=durations)])
        qc_asap = pm.run(qc)

        asap_expected = QuantumCircuit(2, 2)
        asap_expected.x(0)
        asap_expected.x(1)
        asap_expected.measure(0, 0)  # immediately start after X gate
        asap_expected.measure(1, 1)
        asap_expected.delay(200, 0)

        self.assertEqual(qc_asap, asap_expected)

    def test_parallel_gate_different_length_with_barrier(self):
        """Test circuit having two parallel instruction with different length with barrier.

        (input)
             ┌───┐┌─┐
        q_0: ┤ X ├┤M├───
             ├───┤└╥┘┌─┐
        q_1: ┤ X ├─╫─┤M├
             └───┘ ║ └╥┘
        c: 2/══════╩══╩═
                   0  1

        (expected, ALAP)
             ┌────────────────┐┌───┐ ░ ┌─┐
        q_0: ┤ Delay(200[dt]) ├┤ X ├─░─┤M├───
             └─────┬───┬──────┘└───┘ ░ └╥┘┌─┐
        q_1: ──────┤ X ├─────────────░──╫─┤M├
                   └───┘             ░  ║ └╥┘
        c: 2/═══════════════════════════╩══╩═
                                        0  1

        (expected, ASAP)
             ┌───┐┌────────────────┐ ░ ┌─┐
        q_0: ┤ X ├┤ Delay(200[dt]) ├─░─┤M├───
             ├───┤└────────────────┘ ░ └╥┘┌─┐
        q_1: ┤ X ├───────────────────░──╫─┤M├
             └───┘                   ░  ║ └╥┘
        c: 2/═══════════════════════════╩══╩═
                                        0  1
        """
        qc = QuantumCircuit(2, 2)
        qc.x(0)
        qc.x(1)
        qc.barrier()
        qc.measure(0, 0)
        qc.measure(1, 1)

        durations = InstructionDurations(
            [("x", [0], 200), ("x", [1], 400), ("measure", None, 1000)], dt=1e-7
        )
        pm = PassManager([ALAPScheduleAnalysis(durations), PadDelay(durations=durations)])
        qc_alap = pm.run(qc)

        alap_expected = QuantumCircuit(2, 2)
        alap_expected.delay(200, 0)
        alap_expected.x(0)
        alap_expected.x(1)
        alap_expected.barrier()
        alap_expected.measure(0, 0)
        alap_expected.measure(1, 1)

        self.assertEqual(qc_alap, alap_expected)

        pm = PassManager([ASAPScheduleAnalysis(durations), PadDelay(durations=durations)])
        qc_asap = pm.run(qc)

        asap_expected = QuantumCircuit(2, 2)
        asap_expected.x(0)
        asap_expected.delay(200, 0)
        asap_expected.x(1)
        asap_expected.barrier()
        asap_expected.measure(0, 0)
        asap_expected.measure(1, 1)

        self.assertEqual(qc_asap, asap_expected)

    def test_constrained_reschedule_accepts_barrier(self):
        """Test that ConstrainedReschedule allows compiler directives."""
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.barrier(0)

        target = Target(num_qubits=2, dt=1, pulse_alignment=1, acquire_alignment=1)
        target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=100)})

        pm = PassManager(
            [
                TimeUnitConversion(target.durations()),
                ALAPScheduleAnalysis(target=target),
                ConstrainedReschedule(target=target),
            ]
        )

        self.assertEqual(qc, pm.run(qc))

    def test_padding_not_working_without_scheduling(self):
        """Test padding fails when un-scheduled DAG is input."""
        qc = QuantumCircuit(1, 1)
        qc.delay(100, 0)
        qc.x(0)
        qc.measure(0, 0)

        with self.assertRaises(TranspilerError):
            PassManager(PadDelay()).run(qc)

    def test_no_pad_very_end_of_circuit(self):
        """Test padding option that inserts no delay at the very end of circuit.

        This circuit will be unchanged after ASAP-schedule/padding.

             ┌────────────────┐┌─┐
        q_0: ┤ Delay(100[dt]) ├┤M├
             └─────┬───┬──────┘└╥┘
        q_1: ──────┤ X ├────────╫─
                   └───┘        ║
        c: 1/═══════════════════╩═
                                0
        """
        qc = QuantumCircuit(2, 1)
        qc.delay(100, 0)
        qc.x(1)
        qc.measure(0, 0)

        durations = InstructionDurations([("x", None, 160), ("measure", None, 1000)], dt=1e-77)

        scheduled = PassManager(
            [
                ASAPScheduleAnalysis(durations),
                PadDelay(fill_very_end=False, durations=durations),
            ]
        ).run(qc)

        self.assertEqual(scheduled, qc)

    @data(ALAPScheduleAnalysis, ASAPScheduleAnalysis)
    def test_respect_target_instruction_constraints(self, schedule_pass):
        """Test if DD pass does not pad delays for qubits that do not support delay instructions.
        See: https://github.com/Qiskit/qiskit-terra/issues/9993
        """
        qc = QuantumCircuit(3)
        qc.cx(1, 2)

        target = Target(dt=1)
        target.add_instruction(CXGate(), {(1, 2): InstructionProperties(duration=1000)})
        # delays are not supported

        pm = PassManager([schedule_pass(target=target), PadDelay(target=target)])
        scheduled = pm.run(qc)

        self.assertEqual(qc, scheduled)


class TestTimeUnitConversionControlFlow(QiskitTestCase):
    """Tests TimeUnitConversion handling of control-flow blocks."""

    def test_converts_delays_inside_if_else_nested_loop_and_box(self):
        """Test converting delays in both branches of if_else, nested loops, and boxes."""
        qc = QuantumCircuit(1, 1)
        qc.delay(2, 0, unit="ns")
        with qc.if_test((qc.clbits[0], 1)) as else_:
            qc.delay(3, 0, unit="ns")
            with qc.for_loop(range(2)):
                qc.delay(4000, 0, unit="ps")
        with else_:
            qc.delay(5, 0, unit="us")
        with qc.box():
            qc.delay(6, 0, unit="ns")

        pass_ = TimeUnitConversion(InstructionDurations(dt=1e-9))
        out = pass_(qc)

        self.assertEqual(pass_.property_set["time_unit"], "dt")
        top_delay = out.data[0].operation
        self.assertEqual((top_delay.duration, top_delay.unit), (2, "dt"))

        if_op = out.data[1].operation
        true_delay = if_op.blocks[0].data[0].operation
        self.assertEqual((true_delay.duration, true_delay.unit), (3, "dt"))
        nested_loop_delay = if_op.blocks[0].data[1].operation.blocks[0].data[0].operation
        self.assertEqual((nested_loop_delay.duration, nested_loop_delay.unit), (4, "dt"))
        false_delay = if_op.blocks[1].data[0].operation
        self.assertEqual((false_delay.duration, false_delay.unit), (5000, "dt"))

        box_delay = out.data[2].operation.blocks[0].data[0].operation
        self.assertEqual((box_delay.duration, box_delay.unit), (6, "dt"))

    def test_converts_si_delay_only_inside_control_flow_without_dt(self):
        """Test SI-only delays inside control-flow blocks convert to seconds without dt."""
        qc = QuantumCircuit(1, 1)
        with qc.if_test((qc.clbits[0], 1)):
            qc.delay(1000, 0, unit="us")

        pass_ = TimeUnitConversion()
        out = pass_(qc)

        self.assertEqual(pass_.property_set["time_unit"], "s")
        nested = out.data[0].operation.blocks[0].data[0].operation
        self.assertEqual(nested.unit, "s")
        self.assertAlmostEqual(nested.duration, 1e-3)

    def test_converts_duration_expr_inside_control_flow(self):
        """Test Duration expressions inside control-flow blocks evaluate once and convert."""
        qc_dt = QuantumCircuit(1, 1)
        with qc_dt.if_test((qc_dt.clbits[0], 1)):
            qc_dt.delay(expr.lift(Duration.ns(16)), 0)

        with self.assertWarnsRegex(UserWarning, "Duration is rounded") as caught:
            out_dt = TimeUnitConversion(InstructionDurations(dt=1e-8))(qc_dt)
        self.assertEqual(len(caught.warnings), 1)
        nested_dt = out_dt.data[0].operation.blocks[0].data[0].operation
        self.assertEqual((nested_dt.duration, nested_dt.unit), (2, "dt"))

        qc_s = QuantumCircuit(1, 1)
        with qc_s.if_test((qc_s.clbits[0], 1)):
            qc_s.delay(expr.lift(Duration.ms(2)), 0)

        out_s = TimeUnitConversion()(qc_s)
        nested_s = out_s.data[0].operation.blocks[0].data[0].operation
        self.assertEqual(nested_s.unit, "s")
        self.assertAlmostEqual(nested_s.duration, 2e-3)

    def test_rejects_mixed_units_with_control_flow_without_dt(self):
        """Test mixing dt and SI units across top-level and control-flow raises without dt."""
        qc = QuantumCircuit(1, 1)
        qc.delay(10, 0, unit="dt")
        with qc.if_test((qc.clbits[0], 1)):
            qc.delay(10, 0, unit="ns")

        with self.assertRaisesRegex(TranspilerError, "SI units and dt unit must not be mixed"):
            TimeUnitConversion()(qc)

        qc_nested = QuantumCircuit(1, 1)
        with qc_nested.if_test((qc_nested.clbits[0], 1)):
            qc_nested.delay(10, 0, unit="ns")
            with qc_nested.for_loop(range(2)):
                qc_nested.delay(10, 0, unit="dt")

        with self.assertRaisesRegex(TranspilerError, "SI units and dt unit must not be mixed"):
            TimeUnitConversion()(qc_nested)

    def test_stretch_inside_control_flow_bails_out(self):
        """Test a Stretch expression inside a control-flow block leaves delays unchanged."""
        qc = QuantumCircuit(1, 1)
        qc.delay(5, 0, unit="ns")
        with qc.if_test((qc.clbits[0], 1)):
            stretch = qc.add_stretch("a")
            qc.delay(stretch, 0)

        pass_ = TimeUnitConversion(InstructionDurations(dt=1e-9))
        out = pass_(qc)

        self.assertEqual(pass_.property_set["time_unit"], "stretch")
        self.assertEqual((out.data[0].operation.duration, out.data[0].operation.unit), (5, "ns"))

    def test_rejects_negative_duration_expr_inside_control_flow(self):
        """Test negative Duration expressions inside control-flow blocks are rejected."""
        qc = QuantumCircuit(1, 1)
        with qc.if_test((qc.clbits[0], 1)):
            qc.delay(expr.sub(Duration.dt(10), Duration.dt(20)), 0)

        with self.assertRaisesRegex(TranspilerError, "negative duration"):
            TimeUnitConversion()(qc)


if __name__ == "__main__":
    unittest.main()
