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
"""
Circuit synthesis for a stabilizer state preparation circuit.
"""


from __future__ import annotations

from collections.abc import Callable
import numpy as np

from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.synthesis.linear_phase import synth_cz_depth_line_mr
from qiskit.synthesis.clifford.clifford_decompose_layers import _default_cz_synth_func
from qiskit._accelerate.synthesis.stabilizer import (
    calc_pauli_diff_stabilizer as _calc_pauli_diff_stabilizer_rs,
    synth_stabilizer_layers as _synth_stabilizer_layers_rs,
    synth_stabilizer_layers_custom_cz as _synth_stabilizer_layers_custom_cz_rs,
)


def synth_stabilizer_layers(
    stab: StabilizerState,
    cz_synth_func: Callable[[np.ndarray], QuantumCircuit] = _default_cz_synth_func,
    cz_func_reverse_qubits: bool = False,
    validate: bool = False,
) -> QuantumCircuit:
    """Synthesis of a stabilizer state into layers.

    It provides a similar decomposition to the synthesis described in Lemma 8 of reference [1],
    without the initial Hadamard-free sub-circuit which does not affect the stabilizer state.

    For example, a 5-qubit stabilizer state is decomposed into the following layers:

    .. code-block:: text

             ┌─────┐┌─────┐┌─────┐┌─────┐┌────────┐
        q_0: ┤0    ├┤0    ├┤0    ├┤0    ├┤0       ├
             │     ││     ││     ││     ││        │
        q_1: ┤1    ├┤1    ├┤1    ├┤1    ├┤1       ├
             │     ││     ││     ││     ││        │
        q_2: ┤2 H2 ├┤2 S1 ├┤2 CZ ├┤2 H1 ├┤2 Pauli ├
             │     ││     ││     ││     ││        │
        q_3: ┤3    ├┤3    ├┤3    ├┤3    ├┤3       ├
             │     ││     ││     ││     ││        │
        q_4: ┤4    ├┤4    ├┤4    ├┤4    ├┤4       ├
             └─────┘└─────┘└─────┘└─────┘└────────┘

    Args:
        stab: A stabilizer state.
        cz_synth_func: A function to decompose the CZ sub-circuit.
            It gets as input a boolean symmetric matrix, and outputs a :class:`.QuantumCircuit`.
        cz_func_reverse_qubits: ``True`` only if ``cz_synth_func`` is
            :func:`.synth_cz_depth_line_mr`,
            since this function returns a circuit that reverts the order of qubits.
        validate: If ``True``, validates the synthesis process.

    Returns:
        A circuit implementation of the stabilizer state.

    Raises:
        QiskitError: if the input is not a :class:`.StabilizerState`.

    References:
        1. S. Bravyi, D. Maslov, *Hadamard-free circuits expose the
           structure of the Clifford group*,
           `arXiv:2003.09412 [quant-ph] <https://arxiv.org/abs/2003.09412>`_
    """

    if not isinstance(stab, StabilizerState):
        raise QiskitError("The input is not a StabilizerState.")

    cliff = stab.clifford
    num_qubits = cliff.num_qubits
    tableau = cliff.tableau.astype(bool, copy=False)
    qubit_list = list(range(num_qubits))
    layered_circuit = QuantumCircuit(num_qubits)

    if cz_synth_func is _default_cz_synth_func or cz_synth_func is synth_cz_depth_line_mr:
        use_lnn_cz = cz_synth_func is synth_cz_depth_line_mr
        h2_data, s1_data, cz_data, h1_data, pauli_data = _synth_stabilizer_layers_rs(
            tableau,
            use_lnn_cz,
            cz_func_reverse_qubits,
            validate,
        )
        h2_circ = QuantumCircuit._from_circuit_data(h2_data, legacy_qubits=True, name="H2")
        s1_circ = QuantumCircuit._from_circuit_data(s1_data, legacy_qubits=True, name="S1")
        cz_circ = (
            QuantumCircuit._from_circuit_data(cz_data, legacy_qubits=True)
            if use_lnn_cz
            else QuantumCircuit._from_circuit_data(cz_data, legacy_qubits=True, name="CZ")
        )
        h1_circ = QuantumCircuit._from_circuit_data(h1_data, legacy_qubits=True, name="H1")
        pauli_circ = QuantumCircuit._from_circuit_data(
            pauli_data, legacy_qubits=True, name="Pauli"
        )
        layered_circuit.append(h2_circ, qubit_list, copy=False)
        layered_circuit.append(s1_circ, qubit_list, copy=False)
        layered_circuit.append(cz_circ, qubit_list, copy=False)
        layered_circuit.append(h1_circ, qubit_list, copy=False)
        layered_circuit.append(pauli_circ, qubit_list, copy=False)
    else:
        h2_data, s1_data, cz_mat, h1_data = _synth_stabilizer_layers_custom_cz_rs(
            tableau,
            cz_func_reverse_qubits,
            validate,
        )
        h2_circ = QuantumCircuit._from_circuit_data(h2_data, legacy_qubits=True, name="H2")
        s1_circ = QuantumCircuit._from_circuit_data(s1_data, legacy_qubits=True, name="S1")
        cz_circ = cz_synth_func(cz_mat)
        h1_circ = QuantumCircuit._from_circuit_data(h1_data, legacy_qubits=True, name="H1")
        layered_circuit.append(h2_circ, qubit_list, copy=False)
        layered_circuit.append(s1_circ, qubit_list, copy=False)
        layered_circuit.append(cz_circ, qubit_list, copy=False)
        layered_circuit.append(h1_circ, qubit_list, copy=False)

        clifford_target = Clifford(layered_circuit)
        pauli_data = _calc_pauli_diff_stabilizer_rs(
            tableau, clifford_target.tableau.astype(bool, copy=False)
        )
        pauli_circ = QuantumCircuit._from_circuit_data(
            pauli_data, legacy_qubits=True, name="Pauli"
        )
        layered_circuit.append(pauli_circ, qubit_list, copy=False)

    return layered_circuit


def synth_stabilizer_depth_lnn(stab: StabilizerState) -> QuantumCircuit:
    """Synthesis of an n-qubit stabilizer state for linear-nearest neighbor connectivity,
    in 2-qubit depth :math:`2n+2` and two distinct CX layers, using :class:`.CXGate`\\ s and phase gates
    (:class:`.SGate`, :class:`.SdgGate` or :class:`.ZGate`).

    Args:
        stab: A stabilizer state.

    Returns:
        A circuit implementation of the stabilizer state.

    References:
        1. S. Bravyi, D. Maslov, *Hadamard-free circuits expose the
           structure of the Clifford group*,
           `arXiv:2003.09412 [quant-ph] <https://arxiv.org/abs/2003.09412>`_
        2. Dmitri Maslov, Martin Roetteler,
           *Shorter stabilizer circuits via Bruhat decomposition and quantum circuit transformations*,
           `arXiv:1705.09176 <https://arxiv.org/abs/1705.09176>`_.
    """

    circ = synth_stabilizer_layers(
        stab,
        cz_synth_func=synth_cz_depth_line_mr,
        cz_func_reverse_qubits=True,
    )
    return circ
