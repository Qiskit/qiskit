# This code is part of Qiskit.
#
# (C) Copyright IBM 2017, 2019.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


"""Remove trailing swaps and remap measurements to preserve circuit semantics."""

from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.layout import Layout
from qiskit._accelerate import optimize_swap_before_measure as optimize_swap_before_measure_rs


class OptimizeSwapBeforeMeasure(TransformationPass):
    """Remove trailing swaps and remap measurements to preserve circuit semantics.

    The pass removes all swaps at the end of the circuit and remaps the measurements
    to the corresponding qubits.

    Removing the swaps permutes the final quantum state. If the resulting permutation is
    nontrivial, the pass records it in the property set:

    * If ``layout`` is not set, the pass sets ``virtual_permutation_layout``,
      ``original_layout``, and ``original_qubit_indices``, in the same way as
      :class:`.ElidePermutations`.
    * If ``layout`` is set, the pass composes the permutation into ``final_layout``, in the same
      way as a routing pass.

    """

    def run(self, dag):
        """Run the OptimizeSwapBeforeMeasure pass on `dag`.

        Args:
            dag (DAGCircuit): the DAG to be optimized.

        Returns:
            DAGCircuit: the optimized DAG.
        """
        qubit_mapping = optimize_swap_before_measure_rs.run(dag)
        self._record_permutation(dag, qubit_mapping)
        return dag

    def _record_permutation(self, dag, qubit_mapping):
        """Record the qubit permutation induced by the removed swaps in the property set."""
        if qubit_mapping is None:
            return
        # This is the same kind of permutation as the one produced by ``ElidePermutations``
        # (before a layout is set) or by routing (after a layout is set), and it is tracked in
        # the same way.
        wire_of = {qubit: dag.qubits[j] for qubit, j in zip(dag.qubits, qubit_mapping)}
        qubit_index = {qubit: index for index, qubit in enumerate(dag.qubits)}
        if all(qubit == wire_of[qubit] for qubit in dag.qubits):
            return
        if self.property_set["layout"] is None:
            # ``virtual_permutation_layout`` uses the opposite convention to ``final_layout``.
            permutation = Layout({wire_of[qubit]: qubit_index[qubit] for qubit in dag.qubits})
            self.property_set["original_layout"] = Layout(qubit_index)
            if self.property_set["original_qubit_indices"] is None:
                self.property_set["original_qubit_indices"] = qubit_index
            if current := self.property_set["virtual_permutation_layout"]:
                permutation = permutation.compose(current, dag.qubits)
            self.property_set["virtual_permutation_layout"] = permutation
        else:
            permutation = Layout({qubit: qubit_index[wire_of[qubit]] for qubit in dag.qubits})
            if current := self.property_set["final_layout"]:
                permutation = current.compose(permutation, dag.qubits)
            self.property_set["final_layout"] = permutation
