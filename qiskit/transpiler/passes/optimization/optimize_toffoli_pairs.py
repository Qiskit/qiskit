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

"""Optimization of Toffoli pairs."""

from __future__ import annotations

from qiskit._accelerate.optimize_toffoli_pairs import optimize_toffoli_pairs
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.target import Target


class OptimizeToffoliPairs(TransformationPass):
    """Optimization of Toffoli pairs with the same controls and target.

    The pass checks intervening X, CX, CCX, RCCX, and diagonal gates.
    It can remove a pair or replace it with one :class:`.CXGate` or two
    :class:`.RCCXGate` instances whose relative phases cancel.
    It preserves global phase and skips control-flow bodies.

    Run this pass before Toffoli decomposition, for example in ``pre_init``.
    Your pipeline must support or translate the replacement gates.
    """

    def __init__(
        self,
        basis_gates: list[str] | None = None,
        target: Target | None = None,
        *,
        max_gap: int = 1024,
        max_candidates: int = 2,
        max_qubits: int = 12,
    ):
        """
        Args:
            basis_gates: Skip the RCCX rule if the basis includes ``ccx``.
            target: Use the target's operation names in place of ``basis_gates``.
            max_gap: Limit on operations visited per pair and rule.
            max_candidates: Number of recent unmatched Toffoli gates to keep
                per rule for each choice of controls and target.
            max_qubits: Limit on tracked qubits per pair and rule, including the
                Toffoli qubits. Each extra qubit doubles the truth table.

        Raises:
            ValueError: If a search limit is negative.
        """
        super().__init__()
        self._limits = {
            "max_gap": max_gap,
            "max_candidates": max_candidates,
            "max_qubits": max_qubits,
        }
        for name, value in self._limits.items():
            if value < 0:
                raise ValueError(f"Expected a nonnegative {name}, got {value}.")
        if target is not None:
            basis_gates = target.operation_names
        self._use_rccx = "ccx" not in (basis_gates or ())

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Optimize Toffoli pairs in ``dag``."""
        optimize_toffoli_pairs(dag, self._use_rccx, **self._limits)
        return dag
