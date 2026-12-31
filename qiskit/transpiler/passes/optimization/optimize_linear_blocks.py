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

"""Resynthesis of blocks of CX gates that does not increase the depth."""

from __future__ import annotations

from qiskit._accelerate.optimize_linear_blocks import optimize_linear_blocks
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes.utils import control_flow


class OptimizeLinearBlocks(TransformationPass):
    """Resynthesis of blocks of CX gates that does not increase the depth.

    A block of CX gates implements a linear reversible function, which is an invertible matrix over
    GF(2). This pass collects blocks on up to 256 qubits, and synthesizes their matrices with
    Gaussian elimination.
    For gates on the same two qubits it also uses that ``cx(a, b) cx(b, a) cx(a, b) cx(b, a)`` is
    equal to ``cx(b, a) cx(a, b)``.

    The pass replaces a block only if all of the following conditions hold:

    * The new block has fewer CX gates.
    * The new block uses each CX gate, including its direction, at most as often as the original
      block.
    * Neither the depth of the circuit nor its two-qubit depth increases. These are the largest
      numbers of operations, and of operations on two or more qubits, on a path through the circuit.
      Directives such as barriers do not count, and a control-flow operation counts as one
      operation. In contrast to :meth:`.QuantumCircuit.depth`, a path can also go through a variable
      that is only used inside control-flow operations.

    The second condition implies that the pass keeps the connectivity and the gate directions of a
    circuit, and that the product of the gate fidelities does not decrease. The pass does not
    consider the durations of the gates, so the length of a schedule can increase.

    The pass only changes CX gates. It is intended to run at the end of the optimization of a
    circuit. If it runs before layout or routing, their result can become worse, because a circuit
    with fewer gates can be harder to route.
    """

    @control_flow.trivial_recurse
    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Run the OptimizeLinearBlocks pass on ``dag``."""
        result = optimize_linear_blocks(dag)
        return dag if result is None else result
