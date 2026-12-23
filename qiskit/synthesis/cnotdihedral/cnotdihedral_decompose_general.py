# This code is part of Qiskit.
#
# (C) Copyright IBM 2019, 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""
Circuit synthesis for the CNOTDihedral class.
"""

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import CNOTDihedral

from qiskit._accelerate.synthesis.cnotdihedral import (
    synth_cnotdihedral_general as synth_cnotdihedral_general_inner,
)


def _as_mod8_u8(arr) -> np.ndarray:
    """Return a uint8 view or array whose elements match ``arr`` modulo 8."""
    if isinstance(arr, np.ndarray):
        dtype = arr.dtype
        if dtype == np.uint8:
            return arr
        if dtype == np.int8:
            return arr.view(np.uint8)
        if dtype.kind in ("i", "u"):
            return arr.astype(np.uint8)
    return np.mod(np.asarray(arr), 8).astype(np.uint8)


def _dihedral_parts(elem: CNOTDihedral) -> tuple:
    """Unpack a :class:`.CNOTDihedral` element into the arrays expected by Rust synthesis."""
    poly = elem.poly
    return (
        np.asarray(elem.linear, dtype=bool),
        np.asarray(elem.shift, dtype=bool),
        int(poly.weight_0) % 8,
        _as_mod8_u8(poly.weight_1),
        _as_mod8_u8(poly.weight_2),
        _as_mod8_u8(poly.weight_3),
    )


def synth_cnotdihedral_general(elem: CNOTDihedral) -> QuantumCircuit:
    """Decompose a :class:`.CNOTDihedral` element into a :class:`.QuantumCircuit`.

    Decompose a general :class:`.CNOTDihedral` elements.
    The number of CX gates is not necessarily optimal.
    For a decomposition of a 1-qubit or 2-qubit element, call
    :func:`.synth_cnotdihedral_two_qubits`.

    Args:
        elem: A :class:`.CNOTDihedral` element.

    Returns:
        A circuit implementation of the :class:`.CNOTDihedral` element.

    Raises:
        QiskitError: if the element could not be decomposed into a circuit.

    References:
        1. Andrew W. Cross, Easwar Magesan, Lev S. Bishop, John A. Smolin and Jay M. Gambetta,
           *Scalable randomized benchmarking of non-Clifford gates*,
           npj Quantum Inf 2, 16012 (2016).
    """
    return QuantumCircuit._from_circuit_data(
        synth_cnotdihedral_general_inner(*_dihedral_parts(elem)), legacy_qubits=True
    )
