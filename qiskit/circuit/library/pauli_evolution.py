# This code is part of Qiskit.
#
# (C) Copyright IBM 2021, 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""A gate to implement time-evolution of operators."""

from __future__ import annotations
from qiskit.circuit import Parameter
from typing_extensions import override

from typing import TYPE_CHECKING
import numpy as np

from qiskit.circuit.gate import Gate
from qiskit.circuit.quantumcircuit import ParameterValueType
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit._accelerate.circuit_library import PauliEvolution
import qiskit.quantum_info

if TYPE_CHECKING:
    from qiskit.synthesis.evolution import EvolutionSynthesis


class PauliEvolutionGate(Gate):
    r"""Time-evolution of an operator consisting of Paulis.

    For an Hermitian operator :math:`H` consisting of Pauli terms and (real) evolution time :math:`t`
    this gate represents the unitary

    .. math::

        U(t) = e^{-itH}.

    The evolution gates are related to the Pauli rotation gates by a factor of 2. For example
    the time evolution of the Pauli :math:`X` operator is connected to the Pauli :math:`X` rotation
    :math:`R_X` by

    .. math::

        U(t) = e^{-itX} = R_X(2t).

    Compilation:

    This gate represents the exact evolution :math:`U(t)`. Implementing this operation exactly,
    however, generally requires an exponential number of gates. The compiler therefore typically
    implements an *approximation* of the unitary :math:`U(t)`, e.g. using a product formula such
    as defined by :class:`.LieTrotter`. By passing the ``synthesis`` argument, you can specify
    which method the compiler should use, see :mod:`qiskit.synthesis` for the available options.

    Note that the order in which the approximation and methods like :meth:`control` and
    :meth:`power` are called matters. Changing the order can lead to different unitaries.

    Commutation checks:

    Qiskit supports efficient commutation checks of :class:`PauliEvolutionGate` instances
    with other Pauli-based gates, such as :class:`.PauliGate` or :class:`.PauliProductMeasurement`.
    However, these checks require conversion of the operator into :class:`.SparseObservable` format,
    hence we strongly suggest to build operators using this operator class if a large number
    of commutation checks are expected (e.g. if you have a circuit with a large number of
    sequential :class:`PauliEvolutionGate`\ s).

    Examples:

    .. plot::
       :include-source:
       :nofigs:

        from qiskit.circuit import QuantumCircuit
        from qiskit.circuit.library import PauliEvolutionGate
        from qiskit.quantum_info import SparsePauliOp

        X = SparsePauliOp("X")
        Z = SparsePauliOp("Z")
        I = SparsePauliOp("I")

        # build the evolution gate
        operator = (Z ^ Z) - 0.1 * (X ^ I)
        evo = PauliEvolutionGate(operator, time=0.2)

        # plug it into a circuit
        circuit = QuantumCircuit(2)
        circuit.append(evo, range(2))
        print(circuit.draw())

    The above will print (note that the ``-0.1`` coefficient is not printed!):

    .. code-block:: text

             ┌──────────────────────────┐
        q_0: ┤0                         ├
             │  exp(-it (ZZ + XI))(0.2) │
        q_1: ┤1                         ├
             └──────────────────────────┘

    .. warning::

        The transpiler might silently drop the ``synthesis`` strategy during optimization,
        for example, if two Pauli evolution gates are merged.

    References:

    [1] G. Li et al. Paulihedral: A Generalized Block-Wise Compiler Optimization
    Framework For Quantum Simulation Kernels (2021).
    `arXiv:2109.03371 <https://arxiv.org/abs/2109.03371>`__
    """

    def __init__(
        self,
        operator: (
            qiskit.quantum_info.Pauli
            | SparsePauliOp
            | SparseObservable
            | list[qiskit.quantum_info.Pauli | SparsePauliOp | SparseObservable]
        ),
        time: ParameterValueType = 1.0,
        label: str | None = None,
        synthesis: EvolutionSynthesis | None = None,
    ) -> None:
        """
        Args:
            operator: The operator to evolve. Can also be provided as list of non-commuting
                operators where the elements are sums of commuting operators.
                For example: ``[XY + YX, ZZ + ZI + IZ, YY]``.
            time: The evolution time.
            label: A label for the gate to display in visualizations. Per default, the label is
                set to ``exp(-it <operators>)`` where ``<operators>`` is the sum of the Paulis.
                Note that the label does not include any coefficients of the Paulis. See the
                class docstring for an example.
            synthesis: A synthesis strategy. If None, the default synthesis is the Lie-Trotter
                product formula with a single repetition.
        """
        self._target = _infer_target(operator)

        if label is None:
            label = _format_label(operator)

        obs = _map_operator(operator)

        if isinstance(obs, list):
            self._inner = PauliEvolution.non_commuting(obs, time, label)
            num_qubits = obs[0].num_qubits
        else:
            self._inner = PauliEvolution(obs, time, label)
            num_qubits = obs.num_qubits

        if synthesis is None:
            from qiskit.synthesis.evolution import LieTrotter

            self.synthesis = LieTrotter()
        else:
            self.synthesis = synthesis

        super().__init__(name="PauliEvolution", num_qubits=num_qubits, params=[time], label=label)

    @property
    def operator(self) -> SparsePauliOp | SparseObservable | list[SparsePauliOp | SparseObservable]:
        """Return the operator.

        Returns:
            The operator.
        """
        return _map_observable(self._inner.operators, self._target)

    @operator.setter
    def operator(
        self,
        operator: (
            qiskit.quantum_info.Pauli
            | SparsePauliOp
            | SparseObservable
            | list[qiskit.quantum_info.Pauli | SparsePauliOp | SparseObservable]
        ),
    ) -> None:
        """Set the evolution operator.

        Args:
            operator: The evolution operator.

        Raises:
            ValueError: If ``operator`` has complex coefficients.
        """
        self._target = _infer_target(operator)
        obs = _map_operator(operator)

        if not isinstance(obs, list):
            obs = [obs]

        self._inner.operators = obs

    @property
    def time(self) -> ParameterValueType:
        """Return the evolution time as stored in the gate parameters.

        Returns:
            The evolution time.
        """
        return self.params[0]

    @time.setter
    def time(self, time: ParameterValueType) -> None:
        """Set the evolution time.

        Args:
            time: The evolution time.

        Raises:
            ValueError: If ``time`` isn't a float or expression.
        """
        self._inner.time = time
        self._sync_params()

    @override
    @property
    def label(self) -> str:
        """Return the label.

        Returns:
            The label
        """
        return self._inner.label or ""

    @override
    @label.setter
    def label(self, label: str) -> None:
        """Set the label

        Args:
            label: The label.
        """
        self._inner.label = label

    def to_matrix(self) -> np.ndarray:
        """Return the matrix :math:`e^{-it H}` as ``numpy.ndarray``.

        Returns:
            The matrix this gate represents.

        Raises:
            ValueError: If the ``time`` parameters is not numeric.
        """
        self._inner.time = self.params[0]
        return self._inner.to_matrix()

    def inverse(self, annotated: bool = False):
        """Return the inverse, which is obtained by flipping the sign of the evolution time."""
        _ = annotated
        operator = _map_observable(self._inner.operators, self._target)
        inverse = PauliEvolutionGate(operator, self.time, synthesis=self.synthesis)
        inverse._inner.inverse()
        inverse._sync_params()
        return inverse

    def power(self, exponent: float, annotated: bool = False) -> Gate:
        """Raise this gate to the power of ``exponent``.

        The outcome represents :math:`e^{-i tp H}` where :math:`p` equals ``exponent``.

        Args:
            exponent: The power to raise the gate to.
            annotated: Not applicable to this class. Usually, when this is ``True`` we return an
                :class:`.AnnotatedOperation` with a power modifier set instead of a concrete
                :class:`.Gate`. However, we can efficiently represent powers of Pauli evolutions
                as :class:`.PauliEvolutionGate`, which is used here.

        Returns:
            An operation implementing ``gate^exponent``.
        """
        _ = annotated
        operator = _map_observable(self._inner.operators, self._target)
        power = PauliEvolutionGate(operator, self.time, synthesis=self.synthesis)
        power._inner.power(exponent)
        power._sync_params()
        return power

    def control(
        self,
        num_ctrl_qubits: int = 1,
        label: str | None = None,
        ctrl_state: int | str | None = None,
        annotated: bool | None = None,
    ) -> Gate:
        r"""Return the controlled version of itself.

        The outcome is the specified controlled version of :math:`e^{-itH}`.
        The returned gate represents :math:`e^{-it H_C}`, where :math:`H_C` is the original
        operator :math:`H`, tensored with :math:`|0\rangle\langle 0|` and
        :math:`|1\rangle\langle 1|` projectors (depending on the control state).

        The controlled gate is implemented as :class:`.PauliEvolutionGate`,
        regardless of the value of ``annotated``.

        Args:
            num_ctrl_qubits: Number of controls to add. Defaults to ``1``.
            label: A label for the resulting Pauli evolution gate, to display in visualizations.
                Per default, the label is set to ``exp(-it <operators>)`` where ``<operators>``
                is the sum of the Paulis. Note that the label does not include any coefficients
                of the Paulis. See the class docstring for an example.
            ctrl_state: The control state of the gate, specified either as an integer or a bitstring
                (e.g. ``"110"``). If ``None``, defaults to the all-ones state ``2**num_ctrl_qubits - 1``.
            annotated: Ignored.

        Returns:
            A controlled version of this gate.
        """
        _ = annotated

        if ctrl_state is None:
            ctrl_state = "1" * num_ctrl_qubits
        elif isinstance(ctrl_state, int):
            ctrl_state = bin(ctrl_state)[2:].zfill(num_ctrl_qubits)
        elif len(ctrl_state) != num_ctrl_qubits:
            raise ValueError(
                f"Length of ctrl_state ({len(ctrl_state)}) must match "
                f"num_ctrl_qubits ({num_ctrl_qubits})"
            )

        # Implementing the controlled version of an evolution,
        #   |0><0| \otimes 1 + |1><1| \otimes exp(it H),
        # equals the evolution of the Hamiltonian extended by the |1><1| projector,
        #   exp(it |1><1| \otimes H).
        # For open controls, the control states are flipped.
        # We use the projector formalism here, which will result in a
        # circuit that only controls the central Pauli rotation. For example, calling
        # PauliEvolutionGate(Z).control(2) will produce PauliEvolutionGate(11Z).
        control_op = SparseObservable(ctrl_state)
        operators = self._inner.operators
        if isinstance(self._target, list):
            operator = [op ^ control_op for op in operators]
        else:
            operator = operators[0] ^ control_op

        return PauliEvolutionGate(operator, self.time, label, synthesis=self.synthesis)

    def _define(self):
        """Unroll, where the default synthesis is matrix based."""
        self.definition = self.synthesis.synthesize(self)

    def validate_parameter(self, parameter: ParameterValueType) -> ParameterValueType:
        """Gate parameters should be int, float, or ParameterExpression"""
        if isinstance(parameter, int):
            parameter = float(parameter)

        return super().validate_parameter(parameter)

    def _extract_sparse_observable(self) -> SparseObservable:
        """Return the internal operator as single SparseObservable.

        This will sum all operators if given as a list of (potentially non-commuting)
        operators.
        """
        operators = self._inner.operators
        return sum(operators[1:], operators[0])

    def _sync_params(self):
        self.params[0] = self._inner.time


def _infer_target(operator):
    if isinstance(operator, list):
        return [_infer_target_one(o) for o in operator]
    else:
        return _infer_target_one(operator)


def _infer_target_one(operator):
    if isinstance(operator, Pauli):
        return SparsePauliOp
    else:
        return type(operator)


def _map_operator_one(operator):
    match operator:
        case SparseObservable():
            return operator
        case SparsePauliOp():
            try:
                operator.coeffs = [complex(c) for c in operator.coeffs]
            except TypeError:
                raise ValueError("operator has non-numeric coeffs")
            return SparseObservable.from_sparse_pauli_op(operator)
        case Pauli():
            return SparseObservable.from_pauli(operator)
        case _:
            raise TypeError("unsupported operator type")


def _map_operator(operator):
    if isinstance(operator, list):
        operators = []
        for o in operator:
            operators.append(_map_operator_one(o))
        return operators
    else:
        return _map_operator_one(operator)


def _map_observable_one(obs, target):
    if target is SparseObservable:
        return obs
    elif target is SparsePauliOp:
        return SparsePauliOp.from_sparse_observable(obs)
    else:
        raise TypeError("unsupported target operator type")


def _map_observable(obs, target):
    if isinstance(target, list):
        operators = []
        for o, t in zip(obs, target, strict=True):
            operators.append(_map_observable_one(o, t))
        return operators
    else:
        return _map_observable_one(obs[0], target)


def _format_label(operator):
    if isinstance(operator, list):
        return "exp(-it [" + ", ".join(_format_paulis(op) for op in operator) + "])"
    return f"exp(-it {_format_paulis(operator)})"


def _format_paulis(operator):
    if isinstance(operator, SparseObservable):
        if len(operator) == 1:
            return _format_sparse_label(operator[0])

        return "(" + " + ".join(_format_sparse_label(term) for term in operator) + ")"

    if isinstance(operator, Pauli):
        return operator.to_label()

    # else: is a SparsePauliOp
    if len(operator.paulis) == 1:
        return operator.paulis.to_labels()[0]
    return "(" + " + ".join(operator.paulis.to_labels()) + ")"


def _format_sparse_label(term) -> str:
    labels = term.bit_labels()
    indices = term.indices
    return " ".join(f"{label}{idx}" for label, idx in zip(labels, indices))


def _merge_two_pauli_evolutions(
    gate1: PauliEvolutionGate, gate2: PauliEvolutionGate
) -> PauliEvolutionGate | None:
    """
    Attempts to merge two PauliEvolutionGates can be merged.

    Returns:

    * None if the arguments are not of type PauliEvolutionGate or cannot be merged,
    * Combined PauliEvolutionGate otherwise.

    This function is internal (used from within Rust code) and not a part of public API.
    """
    a = gate1._inner.operators
    b = gate2._inner.operators

    match (a, b):
        case ([a], [b]) if a.simplify() == b.simplify():
            return PauliEvolutionGate(a, gate1.time + gate2.time)
        case _:
            return None


def _pauli_rotation_trace_and_dim(gate: PauliEvolutionGate) -> tuple[complex, int] | None:
    """
    For a multi-qubit Pauli rotation, return a tuple ``(Tr(gate) / dim, dim)``.
    For sums of Paulis, parameterized angles, or if projectors are contained, `None` is returned.

    This function is internal (used from within Rust code) and not a part of public API.
    """
    if gate.is_parameterized():
        return None

    operators = gate._inner.operators[0]

    # It should have a single term without projects.
    if len(operators) == 1:
        label = operators[0].bit_labels()
        if any(c in label for c in ["+", "-", "0", "1", "l", "r"]):
            return None
        num_qubits = len(label)
        angle = operators.coeffs[0].real * gate.time
    else:
        return None

    if num_qubits == 0:
        # This is an identity Pauli rotation.
        return (np.exp(-1j * angle), 1)
    else:
        return (np.cos(angle), 2**num_qubits)


def _contains_projectors(gate: PauliEvolutionGate) -> bool:
    """Return whether gate contains any projector terms."""
    operators = gate._inner.operators
    return any(o.contains_projectors() for o in operators)
