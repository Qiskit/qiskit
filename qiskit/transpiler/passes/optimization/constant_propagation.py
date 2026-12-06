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

"""Simplify gates based on the known single-qubit states of the qubits."""

from qiskit.transpiler.basepasses import TransformationPass
from qiskit.dagcircuit import DAGCircuit
from qiskit._accelerate.constant_propagation import run_constant_propagation


class ConstantPropagation(TransformationPass):
    r"""Simplify gates based on the known single-qubit states of the qubits.

    Starting from the all-:math:`|0\rangle` input state, the pass tracks which qubits are in
    known single-qubit Pauli eigenstates (:math:`|0\rangle`, :math:`|1\rangle`,
    :math:`|+\rangle`, :math:`|-\rangle`, :math:`|r\rangle` or :math:`|l\rangle`), and uses
    this information to simplify the circuit. In particular, the pass

    * removes single-qubit gates acting on their eigenstates, updating the global phase;
    * removes controlled gates with a control in :math:`|0\rangle`, removes controls in
      :math:`|1\rangle`, and replaces controlled gates by (controlled) phase gates on the
      controls when the target is in an eigenstate of the base gate (phase kickback);
    * replaces SWAP gates involving a qubit in a known state by cheaper gates;
    * removes resets on qubits in the :math:`|0\rangle` state.

    The resulting circuit produces the same output state as the original circuit on the
    all-:math:`|0\rangle` input, including the global phase.

    .. warning::

        The resulting circuit is equivalent to the original circuit only on the
        all-:math:`|0\rangle` input state, and not as a unitary. Do not use this pass on
        circuits that are later used as subroutines of larger circuits. In the preset pass
        managers, the pass only runs when ``qubits_initially_zero`` is ``True``.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Run the ConstantPropagation pass on ``dag``.

        Args:
            dag: the input DAG. It is modified in place.

        Returns:
            The optimized DAG.
        """
        run_constant_propagation(dag)
        return dag
