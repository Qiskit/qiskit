// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::ffi::{CStr, CString, c_char};
use std::num::NonZero;
use std::ptr;

use crate::ExitCode::CInputError;
use crate::circuit_library::pbc::{CPauliProductMeasurement, CPauliProductRotation};
use crate::classical_expr::{CBigUint, CDurationInfo};
use crate::control_flow::{
    CControlFlowInstruction, CLoopElements, CLoopParamKind, CLoopParamValue, CLoopRange,
    CSwitchCaseBigLabels, CSwitchCaseLabels, CSymbolType,
};
use crate::dag::COperationKind;
use crate::exit_codes::ExitCode;
use crate::pointers::{ExposesOwnedPointers, expose_by_box, try_slice_from_ptr};
use crate::transpiler::target::parse_params;
use crate::util;

use bytemuck::AnyBitPattern;
use nalgebra::{Matrix2, Matrix4};
use ndarray::{Array2, ArrayView2};
use num_bigint::BigUint;
use num_complex::{Complex64, ComplexFloat};

use qiskit_circuit::bit::{ClassicalRegister, QuantumRegister};
use qiskit_circuit::bit::{ShareableClbit, ShareableQubit};
use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
use qiskit_circuit::circuit_drawer::draw_circuit;
use qiskit_circuit::classical::expr::{self, Expr};
use qiskit_circuit::classical::types::Type;
use qiskit_circuit::dag_circuit::DAGCircuit;
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::interner::Interner;
use qiskit_circuit::operations::{
    ArrayType, BoxDuration, BoxedCustomOperation, CaseSpecifier, Condition, ControlFlow,
    ControlFlowInstruction, DelayUnit, ForCollection, LoopParam, Operation, OperationRef, Param,
    PauliBased, PauliProductMeasurement, PauliProductRotation, PyRange, StandardGate,
    StandardInstruction, SwitchTarget, UnitaryGate,
};
use qiskit_circuit::packed_instruction::{PackedInstruction, PackedOperation};
use qiskit_circuit::parameter_table::ParameterTableError;
use qiskit_circuit::var_stretch_container::{StretchType, VarType};
use qiskit_circuit::{BlocksMode, Clbit, Qubit, VarsMode};
use qiskit_transpiler::target::{Target, estimate_fidelity};
use smallvec::smallvec;

// SAFETY: all owned `CircuitData` objects are exposed and freed using `Box`.
const _: () = unsafe { expose_by_box!(CircuitData) };
// SAFETY: all owned `QuantumRegister` objects are exposed and freed using `Box`.
const _: () = unsafe { expose_by_box!(QuantumRegister) };
// SAFETY: all owned `ClassicalRegister` objects are exposed and freed using `Box`.
const _: () = unsafe { expose_by_box!(ClassicalRegister) };

/// @ingroup QkCircuit
/// Construct a new circuit with the given number of qubits and clbits.
///
/// @param num_qubits The number of qubits the circuit contains.
/// @param num_clbits The number of clbits the circuit contains.
///
/// @return A pointer to the created circuit.
///
/// # Example
///
///     QkCircuit *empty = qk_circuit_new(100, 100);
///
#[unsafe(no_mangle)]
pub extern "C" fn qk_circuit_new(num_qubits: u32, num_clbits: u32) -> *mut CircuitData {
    let qubits = if num_qubits > 0 {
        Some(
            (0..num_qubits)
                .map(|_| ShareableQubit::new_anonymous())
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let clbits = if num_clbits > 0 {
        Some(
            (0..num_clbits)
                .map(|_| ShareableClbit::new_anonymous())
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };

    CircuitData::new(qubits, clbits, (0.).into())
        .expect("should have unique shareable bits")
        .into_leaked()
}

/// @ingroup QkQuantumRegister
/// Construct a new owning quantum register with a given number of qubits and name
///
/// @param num_qubits The number of qubits to create the register for
/// @param name The name string for the created register. The name must be comprised of
/// valid UTF-8 characters.
///
/// @return A pointer to the created register or `NULL` if `name` is invalid UTF-8.
///
/// # Example
/// ```c
/// QkQuantumRegister *qr = qk_quantum_register_new(5, "five_qubits");
/// ```
///
/// # Safety
///
/// The `name` parameter must be a pointer to memory that contains a valid
/// nul terminator at the end of the string. It also must be valid for reads of
/// bytes up to and including the nul terminator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_quantum_register_new(
    num_qubits: u32,
    name: *const c_char,
) -> *mut QuantumRegister {
    // SAFETY: Per documentation the pointer for name is a valid CStr pointer
    let name = unsafe { CStr::from_ptr(name) };

    if let Ok(name) = name.to_str() {
        QuantumRegister::new_owning(name, num_qubits).into_leaked()
    } else {
        ptr::null_mut()
    }
}

/// @ingroup QkQuantumRegister
/// Free a quantum register.
///
/// @param reg A pointer to the register to free.
///
/// # Example
/// ```c
/// QkQuantumRegister *qr = qk_quantum_register_new(1024, "qreg");
/// qk_quantum_register_free(qr);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``reg`` is not either null or a valid pointer to a
/// ``QkQuantumRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_quantum_register_free(reg: *mut QuantumRegister) {
    // SAFETY: if `reg` is not null, then per documentation it is an owned pointer.  Per trait
    // documentation, all owned pointers can be given to `steal`.
    _ = (!reg.is_null()).then(|| unsafe { QuantumRegister::steal(reg) });
}

/// @ingroup QkQuantumRegister
/// Get the name of a quantum register.
///
/// Returns a newly allocated C string containing the name of the quantum register.
///
/// @param qreg A pointer to the quantum register.
///
/// @return A pointer to a newly allocated null-terminated string containing the register name.
///         The caller must free this string using `qk_str_free`.
///
/// # Example
/// ```c
/// QkQuantumRegister *qr = qk_quantum_register_new(5, "my_qreg");
/// char *name = qk_quantum_register_name(qr);
/// printf("Register name: %s\n", name);
/// qk_str_free(name);
/// qk_quantum_register_free(qr);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``qreg`` is not a valid, non-null pointer to a ``QkQuantumRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_quantum_register_name(qreg: *const QuantumRegister) -> *mut c_char {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let qreg = unsafe { &*qreg };
    util::cstring_from_utf8_lossy(qreg.name()).into_raw()
}

/// @ingroup QkQuantumRegister
/// Get the number of bits in a quantum register.
///
/// Returns the size (number of bits) of the quantum register.
///
/// @param qreg A pointer to the quantum register.
///
/// @return The number of bits in the register.
///
/// # Example
/// ```c
/// QkQuantumRegister *qr = qk_quantum_register_new(5, "my_qreg");
/// size_t num_qubits = qk_quantum_register_num_bits(qr);
/// printf("Number of qubits: %zu\n", num_qubits);  // Prints: 5
/// qk_quantum_register_free(qr);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``qreg`` is not a valid, non-null pointer to a ``QkQuantumRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_quantum_register_num_bits(qreg: *const QuantumRegister) -> usize {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let qreg = unsafe { &*qreg };

    qreg.len()
}

/// @ingroup QkQuantumRegister
/// Get the circuit bit indices for all qubits in a quantum register.
///
/// Outputs a mapping from each qubit in the quantum register to its corresponding index in the circuit's
/// qubit list. If a qubit from the register is not present in the circuit, its index
/// in the mapping will be ``UINT32_MAX``.
///
/// @param qreg A pointer to the quantum register to map.
/// @param circuit A pointer to the circuit containing the qubits.
/// @param out_bits A pointer to an array where the mapped indices will be written.
///     The array must be pre-allocated with at least `qk_quantum_register_num_bits` elements
///     for ``qreg``. Each element will contain either the circuit bit index or ``UINT32_MAX``
///     if the qubit is not in the circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
/// QkQuantumRegister *qr = qk_quantum_register_new(3, "my_qreg");
/// qk_circuit_add_quantum_register(qc, qr);
///
/// uint32_t bit_indices[3];
///
/// qk_quantum_register_circuit_bits(qr, qc, bit_indices);
///
/// // bit_indices now contains [2, 3, 4] since all qubits are in the circuit
/// // and the circuit has 2 anonymous qubits
///
/// qk_quantum_register_free(qr);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if:
/// - ``qreg`` is not a valid, non-null pointer to a ``QkQuantumRegister``.
/// - ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
/// - ``qreg`` has one or more bits and ``out_bits`` is not an aligned, non-null pointer to an array with at least
///   ``qk_quantum_register_num_bits(qreg)`` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_quantum_register_circuit_bits(
    qreg: *const QuantumRegister,
    circuit: *const CircuitData,
    out_bits: *mut u32,
) {
    // SAFETY: Per documentation, qreg is a valid, non-null pointer.
    let qreg = unsafe { &*qreg };
    // SAFETY: Per documentation, circuit is a valid, non-null pointer.
    let circuit = unsafe { &*circuit };

    qreg.iter().enumerate().for_each(|(i, qubit)| {
        let mapped_qubit = circuit.qubit_index(&qubit).unwrap_or(u32::MAX);
        // SAFETY: Per documentation, out_bits is aligned and has at least qreg.len() elements
        unsafe { out_bits.add(i).write(mapped_qubit) };
    });
}

/// @ingroup QkClassicalRegister
/// Construct a new owning classical register with a given number of clbits and name
///
/// @param num_clbits The number of clbits to create the register for
/// @param name The name string for the created register. The name must be comprised of
/// valid UTF-8 characters.
///
/// @return A pointer to the created register or `NULL` if `name` is invalid UTF-8.
///
/// # Example
/// ```c
/// QkClassicalRegister *cr = qk_classical_register_new(5, "five_qubits");
/// ```
///
/// # Safety
///
/// The `name` parameter must be a pointer to memory that contains a valid
/// nul terminator at the end of the string. It also must be valid for reads of
/// bytes up to and including the nul terminator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_classical_register_new(
    num_clbits: u32,
    name: *const c_char,
) -> *mut ClassicalRegister {
    // SAFETY: Per documentation the pointer for name is a valid CStr pointer
    let name = unsafe { CStr::from_ptr(name) };

    if let Ok(name) = name.to_str() {
        ClassicalRegister::new_owning(name, num_clbits).into_leaked()
    } else {
        ptr::null_mut()
    }
}

/// @ingroup QkClassicalRegister
/// Free a classical register.
///
/// @param reg A pointer to the register to free.
///
/// # Example
/// ```c
/// QkClassicalRegister *cr = qk_classical_register_new(1024, "creg");
/// qk_classical_register_free(cr);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``reg`` is not either null or a valid pointer to a
/// ``QkClassicalRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_classical_register_free(reg: *mut ClassicalRegister) {
    // SAFETY: if `reg` is not null, then per documentation it is an owned pointer.  Per trait
    // documentation, all owned pointers can be given to `steal`.
    _ = (!reg.is_null()).then(|| unsafe { ClassicalRegister::steal(reg) });
}

/// @ingroup QkClassicalRegister
/// Get the name of a classical register.
///
/// Returns a newly allocated C string containing the name of the classical register.
///
/// @param creg A pointer to the classical register.
///
/// @return A pointer to a newly allocated null-terminated string containing the register name.
///         The caller must free this string using `qk_str_free`.
///
/// # Example
/// ```c
/// QkClassicalRegister *cr = qk_classical_register_new(3, "my_creg");
/// char *name = qk_classical_register_name(cr);
/// printf("Register name: %s\n", name);
/// qk_str_free(name);
/// qk_classical_register_free(cr);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``creg`` is not a valid, non-null pointer to a ``QkClassicalRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_classical_register_name(creg: *const ClassicalRegister) -> *mut c_char {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let creg = unsafe { &*creg };
    util::cstring_from_utf8_lossy(creg.name()).into_raw()
}

/// @ingroup QkClassicalRegister
/// Get the number of classical bits in a classical register.
///
/// Returns the size (number of classical bits) of the classical register.
///
/// @param creg A pointer to the classical register.
///
/// @return The number of classical bits in the register.
///
/// # Example
/// ```c
/// QkClassicalRegister *cr = qk_classical_register_new(3, "my_creg");
/// size_t num_clbits = qk_classical_register_num_bits(cr);
/// printf("Number of clbits: %zu\n", num_clbits);  // Prints: 3
/// qk_classical_register_free(cr);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``creg`` is not a valid, non-null pointer to a ``QkClassicalRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_classical_register_num_bits(creg: *const ClassicalRegister) -> usize {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let creg = unsafe { &*creg };

    creg.len()
}

/// @ingroup QkClassicalRegister
/// Get the circuit bit indices for all clbits in a classical register.
///
/// Outputs a mapping from each clbit in the classical register to its corresponding index in the circuit's
/// clbit list. If a clbit from the register is not present in the circuit, its index
/// in the mapping will be ``UINT32_MAX``.
///
/// @param creg A pointer to the classical register to map.
/// @param circuit A pointer to the circuit containing the clbits.
/// @param out_bits A pointer to an array where the mapped indices will be written.
///     The array must be pre-allocated with at least `qk_classical_register_num_bits` elements
///     for ``creg``. Each element will contain either the circuit bit index or ``UINT32_MAX``
///     if the clbit is not in the circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 2);
/// QkClassicalRegister *cr = qk_classical_register_new(3, "my_creg");
/// qk_circuit_add_classical_register(qc, cr);
///
/// uint32_t bit_indices[3];
///
/// qk_classical_register_circuit_bits(cr, qc, bit_indices);
///
/// // bit_indices now contains [2, 3, 4] since all clbits are in the circuit
/// // and the circuit has 2 anonymous clbits
///
/// qk_classical_register_free(cr);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if:
/// - ``creg`` is not a valid, non-null pointer to a ``QkClassicalRegister``.
/// - ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
/// - ``creg`` has one or more bits and ``out_bits`` is not an aligned, non-null pointer to an array with at least
///   ``qk_classical_register_num_bits(creg)`` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_classical_register_circuit_bits(
    creg: *const ClassicalRegister,
    circuit: *const CircuitData,
    out_bits: *mut u32,
) {
    // SAFETY: Per documentation, creg is a valid, non-null pointer.
    let creg = unsafe { &*creg };
    // SAFETY: Per documentation, circuit is a valid, non-null pointer.
    let circuit = unsafe { &*circuit };

    creg.iter().enumerate().for_each(|(i, clbit)| {
        let mapped_clbit = circuit.clbit_index(&clbit).unwrap_or(u32::MAX);
        // SAFETY: Per documentation, out_bits is aligned and has at least creg.len() elements
        unsafe { out_bits.add(i).write(mapped_clbit) };
    });
}

/// @ingroup QkCircuit
/// Add a quantum register to the circuit. No-op if the register name is taken or the qubit count
/// would exceed `INT32_MAX`.
///
/// @param circuit A pointer to the circuit.
/// @param reg A pointer to the quantum register
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkQuantumRegister *qr = qk_quantum_register_new(1024, "my_little_register");
/// qk_circuit_add_quantum_register(qc, qr);
/// qk_quantum_register_free(qr);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit`` and
/// if ``reg`` is not a valid, non-null pointer to a ``QkQuantumRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_add_quantum_register(
    circuit: *mut CircuitData,
    reg: *const QuantumRegister,
) {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    let qreg = unsafe { &*reg };

    let _ = circuit.add_qreg(qreg.clone(), true);
}

/// @ingroup QkCircuit
/// Get the number of quantum registers in the circuit.
///
/// Returns the number of quantum registers that have been added to the circuit.
///
/// @param circuit A pointer to the circuit.
///
/// @return The number of quantum registers in the circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkQuantumRegister *qr1 = qk_quantum_register_new(2, "qr1");
/// QkQuantumRegister *qr2 = qk_quantum_register_new(3, "qr2");
/// qk_circuit_add_quantum_register(qc, qr1);
/// qk_circuit_add_quantum_register(qc, qr2);
///
/// size_t num_qregs = qk_circuit_num_quantum_registers(qc);
/// printf("Number of quantum registers: %zu\n", num_qregs);  // Prints: 2
///
/// qk_quantum_register_free(qr1);
/// qk_quantum_register_free(qr2);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_num_quantum_registers(circuit: *const CircuitData) -> usize {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit.qregs().len()
}

/// @ingroup QkCircuit
/// Returns the quantum register at the specified index.
///
/// Returns a borrowed pointer to the quantum register at the specified index.
/// The returned pointer is valid as long as the circuit exists and is not modified.
/// The caller should not free the returned pointer.
///
/// @param circuit A pointer to the circuit.
/// @param qreg_idx The index of the quantum register to retrieve.
///
/// @return A borrowed pointer to the quantum register at the specified index.
///         Do not free this pointer. Returns `NULL` if `qreg_idx` is out of bounds.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkQuantumRegister *qr1 = qk_quantum_register_new(2, "qr1");
/// qk_circuit_add_quantum_register(qc, qr1);
///
/// const QkQuantumRegister *retrieved = qk_circuit_get_quantum_register(qc, 0);
///
/// qk_quantum_register_free(qr1);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``,
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_get_quantum_register(
    circuit: *const CircuitData,
    qreg_idx: usize,
) -> *const QuantumRegister {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit
        .qregs()
        .get(qreg_idx)
        .map(ptr::from_ref)
        .unwrap_or_default()
}

/// @ingroup QkCircuit
/// Add a classical register to the circuit. No-op if the register name is taken or the bit count
/// would exceed `INT32_MAX`.
///
/// @param circuit A pointer to the circuit.
/// @param reg A pointer to the classical register
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkClassicalRegister *cr = qk_classical_register_new(24, "my_big_register");
/// qk_circuit_add_classical_register(qc, cr);
/// qk_classical_register_free(cr);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit`` and
/// if ``reg`` is not a valid, non-null pointer to a ``QkClassicalRegister``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_add_classical_register(
    circuit: *mut CircuitData,
    reg: *const ClassicalRegister,
) {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    let creg = unsafe { &*reg };

    let _ = circuit.add_creg(creg.clone(), true);
}

/// @ingroup QkCircuit
/// Get the number of classical registers in the circuit.
///
/// Returns the number of classical registers that have been added to the circuit.
///
/// @param circuit A pointer to the circuit.
///
/// @return The number of classical registers in the circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkClassicalRegister *cr1 = qk_classical_register_new(2, "cr1");
/// QkClassicalRegister *cr2 = qk_classical_register_new(3, "cr2");
/// qk_circuit_add_classical_register(qc, cr1);
/// qk_circuit_add_classical_register(qc, cr2);
///
/// size_t num_cregs = qk_circuit_num_classical_registers(qc);
/// printf("Number of classical registers: %zu\n", num_cregs);  // Prints: 2
///
/// qk_classical_register_free(cr1);
/// qk_classical_register_free(cr2);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_num_classical_registers(circuit: *const CircuitData) -> usize {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit.cregs().len()
}

/// @ingroup QkCircuit
/// Returns the classical register at the specified index.
///
/// Returns a borrowed pointer to the classical register at the specified index.
/// The returned pointer is valid as long as the circuit exists and is not modified.
/// The caller should not free the returned pointer.
///
/// @param circuit A pointer to the circuit.
/// @param creg_idx The index of the classical register to retrieve.
///
/// @return A borrowed pointer to the classical register at the specified index.
///         Do not free this pointer. Returns `NULL` if `creg_idx` is out of bounds.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkClassicalRegister *cr1 = qk_classical_register_new(2, "cr1");
/// qk_circuit_add_classical_register(qc, cr1);
///
/// const QkClassicalRegister *retrieved = qk_circuit_get_classical_register(qc, 0);
///
/// qk_classical_register_free(cr1);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``,
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_get_classical_register(
    circuit: *const CircuitData,
    creg_idx: usize,
) -> *const ClassicalRegister {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit
        .cregs()
        .get(creg_idx)
        .map(ptr::from_ref)
        .unwrap_or_default()
}

/// @ingroup QkCircuit
/// Create a copy of a ``QkCircuit``.
///
/// @param circuit A pointer to the circuit to copy.
///
/// @return A new pointer to a copy of the input ``circuit``.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 100);
/// QkCircuit *copy = qk_circuit_copy(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_copy(circuit: *const CircuitData) -> *mut CircuitData {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    unsafe { &*circuit }.clone().into_leaked()
}

/// @ingroup QkCircuit
/// Get the number of qubits the circuit contains.
///
/// @param circuit A pointer to the circuit.
///
/// @return The number of qubits the circuit is defined on.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 100);
/// uint32_t num_qubits = qk_circuit_num_qubits(qc);  // num_qubits==100
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_num_qubits(circuit: *const CircuitData) -> u32 {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit.num_qubits() as u32
}

/// @ingroup QkCircuit
/// Get the number of clbits the circuit contains.
///
/// @param circuit A pointer to the circuit.
///
/// @return The number of clbits the circuit is defined on.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 50);
/// uint32_t num_clbits = qk_circuit_num_clbits(qc);  // num_clbits==50
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_num_clbits(circuit: *const CircuitData) -> u32 {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit.num_clbits() as u32
}

/// @ingroup QkCircuit
/// Get the number of unbound symbols in ``QkParam`` objects in the circuit.
///
/// @param circuit A pointer to the circuit.
///
/// @return The number of unbound ``QkParam`` symbols in the circuit.
///
/// # Example
///
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
/// QkParam *x = qk_param_new_symbol("x");
/// QkParam *y = qk_param_new_symbol("y");
///
/// uint32_t q0[1] = {0};
/// const QkParam *rx_param[1] = {x};
/// const QkParam *ry_param[1] = {y};
///
/// qk_circuit_parameterized_gate(qc, QkGate_RX, q0, rx_param);
/// qk_circuit_parameterized_gate(qc, QkGate_RY, q0, ry_param);
///
/// // check the number of QkParam symbols
/// size_t num_symbols = qk_circuit_num_param_symbols(qc); // == 2
///
/// qk_param_free(x);
/// qk_param_free(y);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_num_param_symbols(circuit: *const CircuitData) -> usize {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    circuit.num_parameters()
}

/// @ingroup QkCircuit
/// Get the global phase of the circuit.
///
/// This function returns a copy of the circuit's global phase
/// and the value must be freed via :c:func:`qk_param_free`
/// after usage.
///
/// @param circuit A pointer to the circuit.
///
/// @return The global phase of the circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 100);
/// QkParam *phase = qk_circuit_global_phase(qc);
/// qk_param_free(phase);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_global_phase(circuit: *const CircuitData) -> *mut Param {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };
    circuit.global_phase().clone().into_leaked()
}

/// @ingroup QkCircuit
/// Set the global phase of the circuit.
///
/// This function copies the new global phase upon setting it,
/// so the caller retains ownership of the ``QkParam`` phase,
/// and the value of the phase must be freed via :c:func:`qk_param_free`
/// after setting.
///
/// @param circuit A pointer to the circuit.
/// @param phase A pointer to the global phase to set.
///
/// @return ``QkExitCode_Success`` upon successful setting of the global phase. Upon failure,
///     ``QkExitCode_ParameterNameConflict`` indicates that a new parameter symbol has a name
///     conflict with an existing one. ``QkExitCode_ParameterError`` describes other generic
///     failures when attempting to track the parameter symbols.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 100);
/// QkParam *new_global_phase = qk_param_from_double(1.23);
/// qk_circuit_set_global_phase(qc, new_global_phase);
/// qk_param_free(new_global_phase);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit`` and
/// if ``phase`` is not a valid, non-null pointer to a ``QkParam``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_set_global_phase(
    circuit: *mut CircuitData,
    phase: *const Param,
) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    let phase = unsafe { &*phase };

    match circuit.set_global_phase_param(phase.clone()) {
        Ok(()) => ExitCode::Success,
        Err(CircuitDataError::ParameterTableError(ParameterTableError::NameConflict(_))) => {
            ExitCode::ParameterNameConflict
        }
        Err(_) => ExitCode::ParameterError,
    }
}

/// @ingroup QkCircuit
/// Free the circuit.
///
/// @param circuit A pointer to the circuit to free.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 100);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not either null or a valid pointer to a
/// ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_free(circuit: *mut CircuitData) {
    // SAFETY: if `circuit` is not null, then per documentation it is an owned pointer.  Per trait
    // documentation, all owned pointers can be given to `steal`.
    _ = (!circuit.is_null()).then(|| unsafe { CircuitData::steal(circuit) });
}

/// @ingroup QkCircuit
/// Append a ``QkGate`` to the circuit.
///
/// @param circuit A pointer to the circuit to add the gate to.
/// @param gate The StandardGate to add to the circuit.
/// @param qubits The pointer to the array of ``uint32_t`` qubit indices to add the gate on. This
///     can be a null pointer if there are no qubits for ``gate`` (e.g. ``QkGate_GlobalPhase``).
/// @param params The pointer to the array of ``double`` values to use for the gate parameters.
///     This can be a null pointer if there are no parameters for ``gate`` (e.g. ``QkGate_H``).
///
/// @return An exit code.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// uint32_t qubit[1] = {0};
/// qk_circuit_gate(qc, QkGate_H, qubit, NULL);
/// ```
///
/// # Safety
///
/// The ``qubits`` and ``params`` types are expected to be a pointer to an array of ``uint32_t``
/// and ``double`` respectively where the length is matching the expectations for the standard
/// gate. If the array is insufficiently long the behavior of this function is undefined as this
/// will read outside the bounds of the array. It can be a null pointer if there are no qubits
/// or params for a given gate. You can check ``qk_gate_num_qubits`` and ``qk_gate_num_params`` to
/// determine how many qubits and params are required for a given gate.
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_gate(
    circuit: *mut CircuitData,
    gate: StandardGate,
    qubits: *const u32,
    params: *const f64,
) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    let qargs: &[Qubit] = if gate.num_qubits() == 0 {
        &[]
    } else {
        // SAFETY: Per documentation, qubits is readable for num_qubits elements of type u32
        unsafe { ::std::slice::from_raw_parts(qubits as *const Qubit, gate.num_qubits() as usize) }
    };

    // SAFETY: Per documentation, the params points is compatible with the gate and safe to read.
    let params = unsafe { parse_params(gate, params) };

    circuit.push_standard_gate(gate, &params, qargs).unwrap();
    ExitCode::Success
}

/// @ingroup QkCircuit
/// Append a ``QkGate`` with ``QkParam*`` parameters to the circuit.
///
/// @param circuit A pointer to the circuit to add the gate to.
/// @param gate The ``QkGate`` to add to the circuit.
/// @param qubits The pointer to the array of ``uint32_t`` qubit indices to add the gate on. This
/// can be a null pointer if there are no qubits for ``gate`` (e.g. ``QkGate_GlobalPhase``).
/// @param params The pointer to the array of ``QkParam*`` parameters to use for the gate parameters.
/// This can be a null pointer if there are no parameters for ``gate`` (e.g. ``QkGate_H``).
///
/// @return ``QkExitCode_Success`` upon successful append. Upon failure,
///     ``QkExitCode_ParameterNameConflict`` indicates that a new parameter symbol has a name
///     conflict with an existing one. ``QkExitCode_ParameterError`` describes other generic
///     failures when attempting to track the parameter symbols.
///
/// # Example
///
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// QkParam *theta = qk_param_new_symbol("theta");
/// uint32_t qubit[1] = {0};
/// const QkParam* params[1] = {theta};
/// qk_circuit_parameterized_gate(qc, QkGate_RX, qubit, params); // add RX(theta) to the circuit
/// ```
///
/// # Safety
///
/// The ``qubits`` and ``params`` types are expected to be a pointer to an array of ``uint32_t``
/// and ``QkParam*`` respectively where the length is matching the expectations for the standard
/// gate. If the array is insufficiently long the behavior of this function is undefined as this
/// will read outside the bounds of the array. It can be a null pointer if there are no qubits
/// or params for a given gate. You can check ``qk_gate_num_qubits`` and ``qk_gate_num_params`` to
/// determine how many qubits and params are required for a given gate.
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``,
/// or if any of the elements in the ``params`` array is not a valid, non-null pointer to a
/// ``QkParam``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_parameterized_gate(
    circuit: *mut CircuitData,
    gate: StandardGate,
    qubits: *const u32,
    params: *const *const Param,
) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per the documentation the qubits pointer is an array of num_qubits() elements.
    let qargs: &[Qubit] = unsafe {
        match gate.num_qubits() {
            0 => &[],
            1 => &[Qubit(*qubits.wrapping_add(0))],
            2 => &[
                Qubit(*qubits.wrapping_add(0)),
                Qubit(*qubits.wrapping_add(1)),
            ],
            3 => &[
                Qubit(*qubits.wrapping_add(0)),
                Qubit(*qubits.wrapping_add(1)),
                Qubit(*qubits.wrapping_add(2)),
            ],
            4 => &[
                Qubit(*qubits.wrapping_add(0)),
                Qubit(*qubits.wrapping_add(1)),
                Qubit(*qubits.wrapping_add(2)),
                Qubit(*qubits.wrapping_add(3)),
            ],
            // There are no ``QkGate``s > 4 qubits
            _ => unreachable!(),
        }
    };

    // SAFETY: Per documentation, the params pointer is an array of num_params() elements, and
    // each element is a valid, non-null pointer to a Param.
    let params: Vec<Param> =
        unsafe { ::std::slice::from_raw_parts(params, gate.num_params() as usize) }
            .iter()
            .map(|&ptr| unsafe { &*ptr }.clone())
            .collect();

    match circuit.push_standard_gate(gate, &params, qargs) {
        Ok(()) => ExitCode::Success,
        Err(CircuitDataError::ParameterTableError(ParameterTableError::NameConflict(_))) => {
            ExitCode::ParameterNameConflict
        }
        Err(_) => ExitCode::ParameterError,
    }
}

/// @ingroup QkCircuit
/// Get the number of qubits for a ``QkGate``.
///
/// @param gate The ``QkGate`` to get the number of qubits for.
///
/// @return The number of qubits the gate acts on.
///
/// # Example
/// ```c
/// uint32_t num_qubits = qk_gate_num_qubits(QkGate_CCX);
/// ```
///
#[unsafe(no_mangle)]
pub extern "C" fn qk_gate_num_qubits(gate: StandardGate) -> u32 {
    gate.num_qubits()
}

/// @ingroup QkCircuit
/// Get the number of parameters for a ``QkGate``.
///
/// @param gate The ``QkGate`` to get the number of qubits for.
///
/// @return The number of parameters the gate has.
///
/// # Example
/// ```c
/// uint32_t num_params = qk_gate_num_params(QkGate_R);
/// ```
///
#[unsafe(no_mangle)]
pub extern "C" fn qk_gate_num_params(gate: StandardGate) -> u32 {
    gate.num_params()
}

/// @ingroup QkCircuit
/// Append a measurement to the circuit
///
/// @param circuit A pointer to the circuit to add the measurement to
/// @param qubit The ``uint32_t`` for the qubit to measure
/// @param clbit The ``uint32_t`` for the clbit to store the measurement outcome in
///
/// @return An exit code.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 1);
/// qk_circuit_measure(qc, 0, 0);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_measure(
    circuit: *mut CircuitData,
    qubit: u32,
    clbit: u32,
) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    circuit
        .push_packed_operation(
            PackedOperation::from_standard_instruction(StandardInstruction::Measure),
            None,
            &[Qubit(qubit)],
            &[Clbit(clbit)],
        )
        .unwrap();
    ExitCode::Success
}

/// @ingroup QkCircuit
/// Append a reset to the circuit.
///
/// @param circuit A pointer to the circuit to add the reset to
/// @param qubit The ``uint32_t`` for the qubit to reset
///
/// @return An exit code.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// qk_circuit_reset(qc, 0);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_reset(circuit: *mut CircuitData, qubit: u32) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    circuit
        .push_packed_operation(
            PackedOperation::from_standard_instruction(StandardInstruction::Reset),
            None,
            &[Qubit(qubit)],
            &[],
        )
        .expect("shouldn't track new parameters");

    ExitCode::Success
}

/// @ingroup QkCircuit
/// Append a barrier to the circuit.
///
/// If `qubits` is `NULL`, then `num_qubits` is ignored and the barrier is applied to all qubits in
/// the circuit.  This is a convenience; it is more efficient to allocate your own all-qubits buffer
/// and re-use it, if you need multiple full-width barriers.
///
/// @param circuit A pointer to the circuit to add the barrier to.
/// @param qubits The pointer to the array of ``uint32_t`` qubit indices to add the barrier on.
/// @param num_qubits The number of qubits wide the barrier is.  Ignored if `qubits` is null.
///
/// @return An exit code.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 1);
/// uint32_t qubits[5] = {0, 1, 2, 3, 4};
/// qk_circuit_barrier(qc, qubits, 5);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
/// If `qubits` is not `NULL`, it must be aligned and point to `num_qubits` valid initialized
/// values that have no duplicates and are all in-bounds for the circuit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_barrier(
    circuit: *mut CircuitData,
    qubits: *const u32,
    mut num_qubits: u32,
) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    let qubits_base;
    let qubits: &[Qubit] = if qubits.is_null() {
        num_qubits = circuit.num_qubits() as u32;
        qubits_base = (0..num_qubits).map(Qubit).collect::<Vec<_>>();
        bytemuck::cast_slice(qubits_base.as_slice())
    } else {
        // SAFETY: since it is not null, then per documentation `qubits` is aligned and valid for
        // `num_qubits` reads of initialized data.
        let as_u32 = unsafe { std::slice::from_raw_parts(qubits, num_qubits as usize) };
        bytemuck::cast_slice(as_u32)
    };

    circuit
        .push_packed_operation(
            PackedOperation::from_standard_instruction(StandardInstruction::Barrier(num_qubits)),
            None,
            qubits,
            &[],
        )
        .expect("shouldn't track new parameters");

    ExitCode::Success
}

/// An individual operation count represented by the operation name
/// and the number of instances in the circuit.
#[repr(C)]
pub struct OpCount {
    /// A nul terminated string representing the operation name
    name: *const c_char,
    /// The number of instances of this operation in the circuit
    count: usize,
}

/// An array of ``OpCount`` objects representing the total counts of all
/// the operation types in a circuit.
#[repr(C)]
pub struct OpCounts {
    /// A array of size ``len`` containing ``OpCount`` objects for each
    /// type of operation in the circuit
    data: *mut OpCount,
    /// The number of elements in ``data``
    len: usize,
}

#[inline]
fn conjugate(matrix: ArrayView2<Complex64>) -> Array2<Complex64> {
    Array2::from_shape_fn((matrix.nrows(), matrix.ncols()), |(i, j)| {
        matrix[(j, i)].conj()
    })
}

/// Check an [ArrayType] represents a unitary matrix. Uses an element-wise check; if
/// any element in ``conjugate(matrix) * matrix`` differs from the identity by more than ``tol``
/// (in magnitude), the matrix is not considered unitary.
fn is_unitary(matrix: &ArrayType, tol: f64) -> bool {
    let not_unitary = match matrix {
        ArrayType::OneQ(mat) => (mat.adjoint() * mat - Matrix2::identity())
            .iter()
            .any(|val| val.abs() > tol),
        ArrayType::TwoQ(mat) => (mat.adjoint() * mat - Matrix4::identity())
            .iter()
            .any(|val| val.abs() > tol),
        ArrayType::NDArray(mat) => {
            let product = mat.dot(&conjugate(mat.view()));
            product.indexed_iter().any(|((row, col), value)| {
                if row == col {
                    (value - Complex64::ONE).abs() > tol
                } else {
                    value.abs() > tol
                }
            })
        }
    };
    !not_unitary // using double negation to use ``any`` (faster) instead of ``all``
}

/// Create a unitary matrix `ArrayType` from a pointer to a row-major contiguous matrix of the
/// correct dimensions.
///
/// If `tol` is `Some`, the unitary matrix is checked for tolerance against the given value.  If the
/// tolerance check fails, no array is returned.
///
/// The data is copied out of `matrix`.
///
/// # Safety
///
/// `matrix` must be aligned and valid for `4 ** num_qubits` reads.
pub(crate) unsafe fn unitary_from_pointer(
    matrix: *const Complex64,
    num_qubits: u32,
    tol: Option<f64>,
) -> Option<ArrayType> {
    let dim = 1 << num_qubits;
    // SAFETY: per documentation, `matrix` is aligned and valid for `4**num_qubits` reads.
    let raw = unsafe { ::std::slice::from_raw_parts(matrix, dim * dim) };
    let mat = match num_qubits {
        1 => ArrayType::OneQ(Matrix2::from_fn(|i, j| raw[i * dim + j])),
        2 => ArrayType::TwoQ(Matrix4::from_fn(|i, j| raw[i * dim + j])),
        _ => ArrayType::NDArray(Array2::from_shape_fn((dim, dim), |(i, j)| raw[i * dim + j])),
    };
    match tol {
        Some(tol) => is_unitary(&mat, tol).then_some(mat),
        None => Some(mat),
    }
}

/// @ingroup QkCircuit
/// Append an arbitrary unitary matrix to the circuit.
///
/// @param circuit A pointer to the circuit to append the unitary to.
/// @param matrix A pointer to the ``QkComplex64`` array representing the unitary matrix.
///     This must be a row-major, unitary matrix of dimension ``2 ^ num_qubits x 2 ^ num_qubits``.
///     More explicitly: the ``(i, j)``-th element is given by ``matrix[i * 2^n + j]``.
///     The contents of ``matrix`` are copied inside this function before being added to the circuit,
///     so caller keeps ownership of the original memory that ``matrix`` points to and can reuse it
///     after the call and the caller is responsible for freeing it.
/// @param qubits A pointer to array of qubit indices, of length ``num_qubits``.
/// @param num_qubits The number of qubits the unitary acts on.
/// @param check_input When true, the function verifies that the matrix is unitary.
///     If set to False the caller is responsible for ensuring the matrix is unitary, if
///     the matrix is not unitary this is undefined behavior and will result in a corrupt
///     circuit.
///
/// @return An exit code.
///
/// # Example
/// ```c
/// QkComplex64 c0 = {0, 0};  // 0+0i
/// QkComplex64 c1 = {1, 0};  // 1+0i
///
/// const uint32_t num_qubits = 1;
/// QkComplex64 unitary[2*2] = {c0, c1,  // row 0
///                             c1, c0}; // row 1
///
/// QkCircuit *circuit = qk_circuit_new(1, 0);  // 1 qubit circuit
/// uint32_t qubit[1] = {0};  // qubit to apply the unitary on
/// qk_circuit_unitary(circuit, unitary, qubit, num_qubits, true);
/// ```
///
/// # Safety
///
/// Behavior is undefined if any of the following is violated:
///
/// * ``circuit`` is a valid, non-null pointer to a ``QkCircuit``
/// * ``matrix`` is an aligned pointer to ``4**num_qubits`` initialized ``QkComplex64`` values
/// * ``qubits`` is an aligned pointer to ``num_qubits`` initialized ``uint32_t`` values
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_unitary(
    circuit: *mut CircuitData,
    matrix: *const Complex64,
    qubits: *const u32,
    num_qubits: u32,
    check_input: bool,
) -> ExitCode {
    // SAFETY: Caller guarantees pointer validation, alignment
    let circuit = unsafe { &mut *circuit };
    let mat = unsafe { unitary_from_pointer(matrix, num_qubits, check_input.then_some(1e-12)) };
    let Some(mat) = mat else {
        return ExitCode::ExpectedUnitary;
    };
    let qubits = if num_qubits == 0 {
        // This handles the case of C passing us a null pointer for the qubits; Rust slices
        // can't be backed by the null pointer even when empty.
        &[]
    } else {
        // SAFETY: per documentation, `qubits` is aligned and valid for `num_qubits` reads.  Per
        // previous check, `num_qubits` is nonzero so `qubits` cannot be null.
        unsafe { ::std::slice::from_raw_parts(qubits as *const Qubit, num_qubits as usize) }
    };

    // Create PackedOperation -> push to circuit_data
    let u_gate = Box::new(UnitaryGate { array: mat });
    let op = PackedOperation::from_unitary(u_gate);
    circuit
        .push_packed_operation(op, None, qubits, &[])
        .expect("shouldn't track new parameters");

    ExitCode::Success
}

/// @ingroup QkCircuit
/// Copy out the unitary matrix for a given instruction in the circuit. No-op if `index` is out of
/// bounds or references a non-unitary instruction.
///
/// After this function, `out` will always point to initialized data.  However, if the Qiskit
/// instruction is in an inconsistent state (e.g. the matrix parameter does not match the stated
/// instruction size), then the buffer will be filled with `nan`.
///
/// @param circuit A pointer to the circuit to get the unitary from.
/// @param index The index of the instruction to get the unitary for.
/// @param out Allocated and aligned pointer to write the unitary matrix to.
///
/// # Safety
///
/// Behavior is undefined if any of the following is violated:
/// if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``,
/// if ``index`` is out of bounds for the number of instructions in the circuit,
/// if `out` is not valid for `4**num_qubits` writes of `QkComplex64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_inst_unitary(
    circuit: *const CircuitData,
    index: usize,
    out: *mut Complex64,
) {
    // SAFETY: Per documentation the pointer is to a valid, non-null QkCircuit.
    let circuit = unsafe { &*circuit };

    let Some(instr) = &circuit.data().get(index) else {
        return;
    };

    let OperationRef::Unitary(unitary) = instr.op.view() else {
        return;
    };

    // It is possible in safe Rust to create a `PackedInstruction` whose array object is
    // inconsistent with the stated number of qubits.  Our `unsafe` code must not overwrite a buffer
    // if so, but we can write nonsense, because clearly there is a bug in Qiskit if that happens.
    // This `num_qubits` is what the user expects.
    let num_qubits = circuit.get_qargs(instr.qubits).len();
    // If `usize` overflows or saturates, then the caller can't possibly have allocated the matrix
    // safely anyway, so it'd be UB from their side.
    let size = 1usize.unbounded_shl(num_qubits.saturating_mul(2) as u32);
    let poison = || {
        const POISON: Complex64 = Complex64::new(f64::NAN, f64::NAN);
        for i in 0..size {
            // SAFETY: per documentation, `out` is valid for `4 ** num_qubits` (= `size`) writes.
            unsafe { out.add(i).write(POISON) };
        }
    };
    match &unitary.array {
        ArrayType::OneQ(array) => {
            if num_qubits != 1 {
                return poison();
            }
            let dim = 2;
            for row in 0..dim {
                for col in 0..dim {
                    // SAFETY: per documentation, `out` is aligned and valid for 4 writes.
                    unsafe { out.add(dim * row + col).write(array[(row, col)]) };
                }
            }
        }
        ArrayType::TwoQ(array) => {
            if num_qubits != 2 {
                return poison();
            }
            let dim = 4;
            for row in 0..dim {
                for col in 0..dim {
                    // SAFETY: per documentation, `out` is aligned and valid for 16 writes.
                    unsafe { out.add(dim * row + col).write(array[(row, col)]) };
                }
            }
        }
        ArrayType::NDArray(array) => {
            if array.len() != size {
                return poison();
            }
            for (i, val) in array.iter().enumerate() {
                // SAFETY: per documentation, `out` is aligned and valid for `4 ** num_qubits` ( =
                // `size` consecutive writes.
                unsafe { out.add(i).write(*val) };
            }
        }
    }
}

/// @ingroup QkCircuit
/// Get the "kind" of circuit instruction.
///
/// @param circuit A pointer to the circuit to get the instruction kind from.
/// @param index The index of the instruction to get the kind for.
///
/// @return A ``QkOperationKind`` enum value representing the kind of instruction at the given
/// index. Returns `QkOperationKind_Unknown` if `index` is out of bounds.
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_instruction_kind(
    circuit: *const CircuitData,
    index: usize,
) -> COperationKind {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    let operation = circuit.data().get(index).map(|i| i.op.view());

    match operation {
        Some(OperationRef::StandardGate(_)) => COperationKind::Gate,
        Some(OperationRef::StandardInstruction(instr)) => match instr {
            StandardInstruction::Barrier(_) => COperationKind::Barrier,
            StandardInstruction::Delay(_) => COperationKind::Delay,
            StandardInstruction::Measure => COperationKind::Measure,
            StandardInstruction::Reset => COperationKind::Reset,
        },
        Some(OperationRef::Unitary(_)) => COperationKind::Unitary,
        Some(OperationRef::PauliProductMeasurement(_)) => COperationKind::PauliProductMeasurement,
        Some(OperationRef::PauliProductRotation(_)) => COperationKind::PauliProductRotation,
        Some(OperationRef::ControlFlow(_)) => COperationKind::ControlFlow,
        None
        | Some(OperationRef::PyCustom(_))
        | Some(OperationRef::CustomOperation(_))
        | Some(OperationRef::Store(_)) => COperationKind::Unknown,
    }
}

/// @ingroup QkCircuit
/// Return a list of string names for instructions in a circuit and their counts.
///
/// To properly free the memory allocated by the struct, you should call ``qk_opcounts_clear``.
/// Dropping the ``QkOpCounts`` struct without doing so will leave the stored array of ``QkOpCount``
/// allocated and produce a memory leak.
///
/// @param circuit A pointer to the circuit to get the counts for.
///
/// @return An ``QkOpCounts`` struct containing the circuit operation counts.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// uint32_t qubits[1] = {0};
/// qk_circuit_gate(qc, QkGate_H, qubits, NULL);
/// QkOpCounts counts = qk_circuit_count_ops(qc);
/// // .. once done
/// qk_opcounts_clear(&counts);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_count_ops(circuit: *const CircuitData) -> OpCounts {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };
    let count_ops = circuit.count_ops();
    let output = {
        let vec: Vec<OpCount> = count_ops
            .into_iter()
            .map(|(name, count)| OpCount {
                name: util::cstring_from_utf8_lossy(name).into_raw(),
                count,
            })
            .collect();
        vec.into_boxed_slice()
    };
    let len = output.len();
    let data = Box::into_raw(output) as *mut OpCount;
    OpCounts { data, len }
}

/// @ingroup QkCircuit
/// Return the total number of instructions in the circuit.
///
/// @param circuit A pointer to the circuit to get the total number of instructions for.
///
/// @return The total number of instructions in the circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// uint32_t qubit[1] = {0};
/// qk_circuit_gate(qc, QkGate_H, qubit, NULL);
/// size_t num = qk_circuit_num_instructions(qc); // 1
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_num_instructions(circuit: *const CircuitData) -> usize {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };
    circuit.len()
}

/// A circuit instruction representation.
///
/// This struct represents the data contained in an individual instruction in a ``QkCircuit``.
/// It is not a pointer to the underlying object, but contains a copy of the properties of the
/// instruction for inspection.
#[repr(C)]
#[derive(Debug, Default)]
pub struct CInstruction {
    /// The instruction name
    name: *mut c_char,
    /// A pointer to an array of qubit indices this instruction operates on.
    qubits: *mut u32,
    /// A pointer to an array of clbit indices this instruction operates on.
    clbits: *mut u32,
    /// A pointer to an array of parameter values for this instruction.
    params: *mut *mut Param,
    /// The number of qubits for this instruction.
    num_qubits: u32,
    /// The number of clbits for this instruction.
    num_clbits: u32,
    /// The number of parameters for this instruction.
    num_params: u32,
}
impl CInstruction {
    /// Create a `CInstruction` that owns pointers to copies of the information in the given
    /// `PackedInstruction`.
    ///
    /// This must be cleared by a call to `qk_circuit_instruction_clear` to avoid leaking its
    /// allocations.
    ///
    /// Panics if the instruction has a Python object parameter.
    pub(crate) fn from_packed_instruction_with_numeric(
        packed: &PackedInstruction,
        qargs_interner: &Interner<[Qubit]>,
        cargs_interner: &Interner<[Clbit]>,
    ) -> Self {
        let name = util::cstring_from_utf8_lossy(packed.op.name()).into_raw();
        let qargs = qargs_interner.get(packed.qubits);
        let cargs = cargs_interner.get(packed.clbits);
        let params = packed
            .params_view()
            .iter()
            .map(|p| match p {
                Param::Float(_) | Param::ParameterExpression(_) | Param::Int(_) => {
                    Some(Box::into_raw(Box::new(p.clone())))
                }
                Param::Obj(_) => None,
            })
            .collect::<Option<Box<[*mut Param]>>>()
            .expect("caller is responsible for ensuring all parameters are numeric");

        Self {
            name,
            num_qubits: qargs.len() as u32,
            qubits: Box::leak(qargs.iter().map(|q| q.0).collect::<Box<[u32]>>()).as_mut_ptr(),
            num_clbits: cargs.len() as u32,
            clbits: Box::leak(cargs.iter().map(|c| c.0).collect::<Box<[u32]>>()).as_mut_ptr(),
            num_params: params.len() as u32,
            params: Box::leak(params).as_mut_ptr(),
        }
    }
}

/// @ingroup QkCircuit
/// Return the instruction details for an instruction in the circuit.
///
/// This function is used to get the instruction details for a given instruction in
/// the circuit.
///
/// This function allocates memory internally for the provided ``QkCircuitInstruction``
/// and thus you are responsible for calling ``qk_circuit_instruction_clear`` to
/// free it.
///
/// See also [`qk_circuit_view_instruction`], which is the non-allocating version of this function.
///
/// @param circuit A pointer to the circuit to get the instruction details for.
/// @param index The instruction index to get the instruction details of.
/// @param instruction A pointer to write out the ``QkCircuitInstruction``. The output is
///     invalid if `index` is out of bounds.
///
///
/// # Example
/// ```c
/// QkCircuitInstruction inst;
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// uint32_t qubit[1] = {0};
/// qk_circuit_gate(qc, QkGate_H, qubit, NULL);
/// qk_circuit_get_instruction(qc, 0, &inst);
/// qk_circuit_instruction_clear(&inst);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
/// Behavior is undefined if ``instruction`` is not a valid, non-null pointer to a memory
/// allocation with sufficient space for a ``QkCircuitInstruction``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_get_instruction(
    circuit: *const CircuitData,
    index: usize,
    instruction: *mut CInstruction,
) {
    // SAFETY: Per documentation, `circuit` is a pointer to valid data.
    let circuit = unsafe { &*circuit };

    let inst = if let Some(packed_instruction) = circuit.data().get(index) {
        CInstruction::from_packed_instruction_with_numeric(
            packed_instruction,
            circuit.qargs_interner(),
            circuit.cargs_interner(),
        )
    } else {
        CInstruction::default()
    };

    // SAFETY: per documentation, `instruction` is a pointer to a sufficient allocation.
    unsafe { instruction.write(inst) };
}

/// A non-owning view of a `QkCircuit` or `QkDag` instruction.
///
/// This represents all the same information as a `QkCircuitInstruction`, but all the pointer-typed
/// fields are raw views onto data borrowed from the respective `QkCircuit` or `QkDag`.  All
/// pointers are invalidated by any mutation or freeing of the underlying object.
///
/// As the data is all borrowed from the native Rust representations without allocation, there are
/// various complications to accessing the data from C.  See the "Usage notes" section below for
/// detail.
///
/// This is typically created by `qk_circuit_view_instruction` and `qk_dag_view_instruction`.
///
/// It is undefined behavior to mutate any data pointed to by this struct.
///
/// # Usage notes
///
/// The `name` field is *not* nul-terminated, unlike normal C strings.  It may also include
/// arbitrary UTF-8 encoded data.  You cannot safely use this member with most C string functions.
/// To do string comparisons, consider using `strncmp` with `name_len` as the limit.  To use the
/// string in `printf`-like format specifiers, you must use the variable-width specifier form, such
/// as:
///
/// ```c
/// QkCircuitInstructionView view;
/// qk_circuit_view_instruction(qc, 0, &view);
/// printf("name: '%*s'\n", view.name_len, view.name);
/// ```
///
///
/// In order to iterate through the `params` field, you must call `qk_param_stride` at runtime to
/// discover the width of the `QkParam` field, and then offset the pointer by a byte offset.  For
/// example:
///
/// ```c
/// QkCircuitInstructionView view;
/// qk_circuit_view_instruction(qc, 0, &view);
/// size_t el_size = qk_param_stride();
/// for (size_t i=0; i < view.num_params; i++) {
///     const QkParam *p = (const QkParam *)((const char *)view.params + i*el_size);
///     // ... do something with `p` ...
/// }
/// ```
#[repr(C)]
#[derive(Debug, Default)]
pub struct CInstructionView {
    /// The `name_len` UTF-8 encoded bytes that represent the instruction name.  This is not
    /// nul-terminated; you must take care to use functions like `strncmp` bounded by `name_len`
    pub name: *const c_char,
    /// The qubits used by the instruction.
    pub qubits: *const u32,
    /// The clbits used by the instruction.
    pub clbits: *const u32,
    /// An array of `num_params` `QkParam` instances. Offset the pointer by `qk_param_stride` bytes
    /// to iterate through valid `*const QkParam` instances; you cannot use regular pointer
    /// arithmetic because the size of `QkParam` is not specified in the compile-time API.
    pub params: *const Param,
    /// How many bytes the non-nul-terminated UTF-8 string in `name` is.
    pub name_len: usize,
    /// The number of elements of `qubits`.
    pub num_qubits: u32,
    /// The number of elements of `clbits`.
    pub num_clbits: u32,
    /// The number of elements of `params`.
    pub num_params: usize,
}
impl CInstructionView {
    /// Create a new instruction from a [`PackedInstruction`].
    ///
    /// The result directly views onto data owned by the instruction and the two interners; from
    /// Rust, logically its lifetime is tied to the lifetimes of the input.
    pub(crate) fn from_packed_instruction(
        packed: &PackedInstruction,
        qargs_interner: &Interner<[Qubit]>,
        cargs_interner: &Interner<[Clbit]>,
    ) -> Self {
        let name = packed.op.name().as_bytes();
        // `c_char` is either `i8` or `u8` on all supported platforms.
        let name = bytemuck::cast_slice::<u8, c_char>(name);
        let qargs = qargs_interner.get(packed.qubits);
        let cargs = cargs_interner.get(packed.clbits);
        let params = packed.params_view();
        Self {
            name: name.as_ptr(),
            name_len: name.len(),
            qubits: bytemuck::cast_slice(qargs).as_ptr(),
            num_qubits: qargs
                .len()
                .try_into()
                .expect("qargs are unique and each qubit is u32"),
            clbits: bytemuck::cast_slice(cargs).as_ptr(),
            num_clbits: cargs
                .len()
                .try_into()
                .expect("cargs are unique and each qubit is u32"),
            params: params.as_ptr(),
            num_params: params.len(),
        }
    }
}

/// @ingroup QkCircuit
/// Write out direct views for an instruction in the circuit.
///
/// See `QkCircuitInstructionView` for details on the stored information.  All pointers in the
/// `QkCircuitInstructionView` are borrowed from `circuit`, and are invalidated by mutating or
/// freeing the circuit in any way.
///
/// You typically allocate space for this view in the calling stack, and must not free or mutate any
/// of the pointers or the data they point to.
///
/// See also [`qk_circuit_get_instruction`] which allocates owned versions of the output of this
/// function.
///
/// @param circuit The circuit to get the instruction from.
/// @param index The index of the instruction in `circuit`.
/// @param[out] out The memory location to write the result to.
///
/// # Example
///
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 1);
/// qk_circuit_measure(qc, 0, 0);
///
/// QkCircuitInstructionView view;
/// qk_circuit_view_instruction(qc, 0, &view);
/// printf("name: '%.*s'\n", view.name_len, view.name);
/// ```
///
/// This prints "name: 'measure'" to standard output.
///
/// # Safety
///
/// Behavior is undefined in any of the follow situations:
///
/// - `circuit` is not an aligned pointer to a valid `QkCircuit`.
/// - `index` is not a valid instruction index in the circuit.
/// - `out` is misaligned or not valid for a single write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_view_instruction(
    circuit: *const CircuitData,
    index: usize,
    out: *mut CInstructionView,
) {
    // SAFETY: per documentation, `circuit` points to valid initialized data.
    let circuit = unsafe { &*circuit };
    // SAFETY: per documentation, `index` is within bounds of the circuit.
    let inst = unsafe { &circuit.data().get_unchecked(index) };
    let inst = CInstructionView::from_packed_instruction(
        inst,
        circuit.qargs_interner(),
        circuit.cargs_interner(),
    );
    // SAFETY: per documentation, `out` is aligned and valid for a single write.
    unsafe { out.write(inst) };
}

/// @ingroup QkCircuit
/// Apply a ``QkPauliProductRotation`` to a circuit.
///
/// The `circuit` becomes invalid if the `rotation` parameter has a name conflict.
///
/// @param circuit The circuit to apply the operation to.
/// @param rotation A pointer to the ``QkPauliProductRotation`` to apply.
/// @param qubits A pointer to the qubit array.
///
///
/// # Example
///
/// ```c
/// // build a IXYZ Pauli rotation
/// bool x[4] = {false, true, true, false};
/// bool z[4] = {false, false, true, true};
/// QkParam *angle = qk_param_from_double(1.0);
/// QkPauliProductRotation rotation = {x, z, 4, angle};
/// // append it to a circuit
/// QkCircuit *circuit = qk_circuit_new(10, 1);
/// uint32_t qubits[4] = {0, 1, 2, 3};
/// qk_circuit_pauli_product_rotation(circuit, &rotation, qubits);
/// // do something with the circuit... and then free it
/// qk_param_free(angle);
/// qk_circuit_free(circuit);
/// ```
///
/// # Safety
///
/// Behavior is undefined if any of the following is violated:
/// * ``circuit`` is a valid, non-null pointer to a ``QkCircuit``
/// * ``rotation`` is a valid, non-null pointer to a coherent ``QkPauliProductRotation``.
///   Specifically, the ``rotation->z`` and ``rotation->x`` data arrays must be readable for
///   ``rotation->len`` elements.
/// * ``qubits`` is an aligned pointer to ``rotation->len`` initialized ``uint32_t`` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_pauli_product_rotation(
    circuit: *mut CircuitData,
    rotation: *const CPauliProductRotation,
    qubits: *const u32,
) {
    // SAFETY: The user guarantees the circuit pointer is valid.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: The user guarantees the rotation pointer is valid and the data
    // is coherent. This allows us reading the Z and X arrays.
    let c_data = unsafe { &*rotation };
    let angle = unsafe { &*c_data.angle };
    let pbc_rotation = PauliProductRotation {
        z: unsafe { ::std::slice::from_raw_parts(c_data.z, c_data.len) }.to_vec(),
        x: unsafe { ::std::slice::from_raw_parts(c_data.x, c_data.len) }.to_vec(),
        angle: angle.clone(),
    };

    // SAFETY: The user guarantees the qubit
    let qubits = unsafe {
        ::std::slice::from_raw_parts(qubits as *const Qubit, pbc_rotation.num_qubits() as usize)
    };
    let params = Some(Parameters::Params(smallvec![angle.clone()]));

    let pbc = PauliBased::PauliProductRotation(pbc_rotation);
    let packed = PackedOperation::from_pauli_based(Box::new(pbc));
    let _ = circuit.push_packed_operation(packed, params, qubits, &[]);
}

/// @ingroup QkCircuit
/// Get the ``QkPauliProductRotation`` data from a circuit instruction.
///
/// For a circuit with a ``QkPauliProductRotation`` instruction at index ``index``, this function
/// will populate the ``instruction`` pointer with a copy of ``QkPauliProductRotation`` data. Note that
/// this data lives independently of the circuit and must be freed manually with
/// ``qk_pauli_product_rotation_clear``.
///
/// If the instruction at the provided ``index`` **is not** a ``QkPauliProductRotation``, this function
/// will return ``QkExitCode_InvalidOperationKind`` error. You can verify that the instruction has the
/// right kind using ``qk_circuit_instruction_kind``.
///
/// @param circuit A pointer to the circuit to retrieve the instruction details from.
/// @param index The circuit instruction index.
/// @param instruction A pointer to an allocated ``QkPauliProductRotation`` to store the data.
///
/// @return An exit code. `QkExitCode_IndexError` if `index` is out of bounds.
///     `QkExitCode_InvalidOperationKind` if the instruction isn't a `QkPauliProductRotation`.
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
/// Behavior is undefined if ``instruction`` is not a valid, non-null pointer to a memory
/// allocation with sufficient space for a ``QkPauliProductRotation``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_inst_pauli_product_rotation(
    circuit: *const CircuitData,
    index: usize,
    instruction: *mut CPauliProductRotation,
) -> ExitCode {
    // SAFETY: The user guarantees the circuit pointer is valid to read.
    let circuit = unsafe { &*circuit };

    let Some(inst) = circuit.data().get(index) else {
        return ExitCode::IndexError;
    };

    // Ensure the operation has the correct type, otherwise return early
    let OperationRef::PauliProductRotation(rotation) = inst.op.view() else {
        return ExitCode::InvalidOperationKind;
    };

    // We clone the internal data and then leak the box to give C access to the memory.
    // This means the user has to manually free the allocated memory in the Pauli rotation.
    let len = rotation.x.len();
    let x = rotation.x.clone().into_boxed_slice();
    let z = rotation.z.clone().into_boxed_slice();
    let angle = Box::into_raw(Box::new(rotation.angle.clone()));
    let out = CPauliProductRotation {
        x: Box::into_raw(x) as *mut bool,
        z: Box::into_raw(z) as *mut bool,
        len,
        angle,
    };

    // SAFETY: The user guarantees `instruction` points to sufficiently allocated memory.
    unsafe { instruction.write(out) };

    ExitCode::Success
}

/// @ingroup QkCircuit
/// Apply a ``QkPauliProductMeasurement`` to a circuit.
///
/// @param circuit The circuit to apply the operation to.
/// @param measurement A pointer to the ``QkPauliProductMeasurement`` to apply.
/// @param qubits A pointer to the qubit array.
/// @param clbit A single ``uint32_t`` specifying the measurement qubit.
///
/// # Example
///
/// ```c
/// // build a XZ Pauli measurement
/// bool x[2] = {true, false};
/// bool z[2] = {false, true};
/// QkPauliProductMeasurement measure = {x, z, 2, false};
/// // append it to a circuit
/// QkCircuit *circuit = qk_circuit_new(10, 1);
/// uint32_t qubits[2] = {0, 2};
/// uint32_t clbit = 0;
/// qk_circuit_pauli_product_measurement(circuit, &measure, qubits, clbit);
/// // do something with the circuit... and then free it
/// qk_circuit_free(circuit);
/// ```
///
/// # Safety
///
/// Behavior is undefined if any of the following is violated:
/// * ``circuit`` is a valid, non-null pointer to a ``QkCircuit``
/// * ``measurement`` is a valid, non-null pointer to a coherent ``QkPauliProductMeasurement``.
///   Specifically, the ``measurement->z`` and ``measurement->x`` data arrays must be readable for
///   ``measurement->len`` elements.
/// * ``qubits`` is an aligned pointer to ``rotation->len`` initialized ``uint32_t`` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_pauli_product_measurement(
    circuit: *mut CircuitData,
    measurement: *const CPauliProductMeasurement,
    qubits: *const u32,
    clbit: u32,
) {
    // SAFETY: The user guarantees the circuit pointer is valid.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: The user guarantees the rotation pointer is valid and the data
    // is coherent. This allows us reading the Z and X arrays.
    let c_data = unsafe { &*measurement };
    let pbc_measure = PauliProductMeasurement {
        z: unsafe { ::std::slice::from_raw_parts(c_data.z, c_data.len) }.to_vec(),
        x: unsafe { ::std::slice::from_raw_parts(c_data.x, c_data.len) }.to_vec(),
        neg: c_data.flip_outcome,
    };

    // SAFETY: The user guarantees the qubit
    let qubits = unsafe {
        ::std::slice::from_raw_parts(qubits as *const Qubit, pbc_measure.num_qubits() as usize)
    };
    let clbits = &[Clbit(clbit)];

    let pbc = PauliBased::PauliProductMeasurement(pbc_measure);
    let packed = PackedOperation::from_pauli_based(Box::new(pbc));
    circuit
        .push_packed_operation(packed, None, qubits, clbits)
        .expect("shouldn't track new parameters");
}

/// @ingroup QkCircuit
/// Get the ``QkPauliProductMeasurement`` data from a circuit instruction.
///
/// For a circuit with a ``QkPauliProductMeasurement`` instruction at index ``index``, this function
/// will populate the ``instruction`` pointer with a copy of ``QkPauliProductMeasurement`` data.
/// Note that this data lives independently of the circuit must be freed manually with
/// ``qk_pauli_product_measurement_clear``.
///
/// If the instruction at the provided ``index`` **is not** a ``QkPauliProductMeasurement``, this
/// function will return ``QkExitCode_InvalidOperationKind`` error. Verify that the instruction is
/// of the correct kind using ``qk_circuit_instruction_kind``.
///
/// @param circuit A pointer to the circuit to retrieve the instruction details from.
/// @param index The circuit instruction index.
/// @param instruction A pointer to an allocated ``QkPauliProductMeasurement`` to store the data.
///
/// @return ``QkExitCode_Success`` if the data was written into the instruction,
///     ``QkExitCode_InvalidOperationKind`` if the index did not point to a
///     ``QkPauliProductMeasurement``, or ``QkExitCode_IndexError`` if `index` is out of bounds.
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
/// Behavior is undefined if ``instruction`` is not a valid, non-null pointer to a memory
/// allocation with sufficient space for a ``QkPauliProductMeasurement``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_inst_pauli_product_measurement(
    circuit: *const CircuitData,
    index: usize,
    instruction: *mut CPauliProductMeasurement,
) -> ExitCode {
    // SAFETY: The user guarantees the circuit pointer is valid to read.
    let circuit = unsafe { &*circuit };

    let Some(operation) = circuit.data().get(index).map(|i| i.op.view()) else {
        return ExitCode::IndexError;
    };

    // Ensure the operation has the correct type, otherwise return early
    let OperationRef::PauliProductMeasurement(measure) = operation else {
        return ExitCode::InvalidOperationKind;
    };

    // We clone the internal data and then leak the box to give C access to the memory.
    // This means the user has to manually free the allocated memory in the Pauli rotation.
    let len = measure.x.len();
    let x = measure.x.clone().into_boxed_slice();
    let z = measure.z.clone().into_boxed_slice();
    let out = CPauliProductMeasurement {
        x: Box::into_raw(x) as *mut bool,
        z: Box::into_raw(z) as *mut bool,
        len,
        flip_outcome: measure.neg,
    };

    // SAFETY: The user guarantees `instruction` points to sufficiently allocated memory.
    unsafe { instruction.write(out) };

    ExitCode::Success
}

/// @ingroup QkCircuit
/// Clear the data in circuit instruction object.
///
/// This function doesn't free the allocation for the provided ``QkCircuitInstruction`` pointer, it
/// only frees the internal allocations for the data contained in the instruction. You are
/// responsible for allocating and freeing the actual allocation used to store a
/// ``QkCircuitInstruction``.
///
/// @param inst A pointer to the instruction to free.
///
/// # Example
/// ```c
/// QkCircuitInstruction *inst = malloc(sizeof(QkCircuitInstruction));
/// QkCircuit *qc = qk_circuit_new(100, 0);
/// uint32_t q0[1] = {0};
/// qk_circuit_gate(qc, QkGate_H, q0, NULL);
/// qk_circuit_get_instruction(qc, 0, inst);
/// qk_circuit_instruction_clear(inst); // clear internal allocations
/// free(inst); // free struct
/// qk_circuit_free(qc); // free the circuit
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``inst`` is not a valid, non-null pointer to a ``QkCircuitInstruction``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_instruction_clear(inst: *mut CInstruction) {
    // SAFETY: Loading the data from pointers contained in a CInstruction. These should only be
    // created by Rust code and are constructed from Vecs internally or CStrings.
    // This safety comment holds for all unsafe instructions in this function.
    let inst = unsafe { &mut *inst };
    if inst.num_qubits > 0 && !inst.qubits.is_null() {
        let qubits =
            unsafe { std::slice::from_raw_parts_mut(inst.qubits, inst.num_qubits as usize) };
        let _: Box<[u32]> = unsafe { Box::from_raw(qubits as *mut [u32]) };
        inst.qubits = std::ptr::null_mut();
    }
    inst.num_qubits = 0;
    if inst.num_clbits > 0 && !inst.clbits.is_null() {
        let clbits =
            unsafe { std::slice::from_raw_parts_mut(inst.clbits, inst.num_clbits as usize) };
        let _: Box<[u32]> = unsafe { Box::from_raw(clbits as *mut [u32]) };
        inst.clbits = std::ptr::null_mut();
    }
    inst.num_clbits = 0;
    if inst.num_params > 0 && !inst.params.is_null() {
        let params =
            unsafe { std::slice::from_raw_parts_mut(inst.params, inst.num_params as usize) };
        for param in params.iter() {
            let _ = unsafe { Box::from_raw(*param) };
        }
        let _ = unsafe { Box::from_raw(params) };
        inst.params = std::ptr::null_mut();
    }
    inst.num_params = 0;
    if !inst.name.is_null() {
        let _ = unsafe { CString::from_raw(inst.name) };
        inst.name = std::ptr::null_mut();
    }
}

/// @ingroup QkCircuit
/// Clear the content in a circuit operation count list.
///
/// @param op_counts The returned op count list from ``qk_circuit_count_ops``.
///
/// # Safety
///
/// Behavior is undefined if ``op_counts`` is not the object returned by ``qk_circuit_count_ops``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_opcounts_clear(op_counts: *mut OpCounts) {
    // SAFETY: The user guarantees the input is a valid OpCounts pointer.
    let op_counts = unsafe { &mut *op_counts };

    if op_counts.len > 0 && !op_counts.data.is_null() {
        // SAFETY: We load the box from a slice pointer created from
        // the raw parts from the OpCounts::data attribute.
        let slice: Box<[OpCount]> = unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                op_counts.data,
                op_counts.len,
            ))
        };
        // free the allocated strings in each OpCount
        for count in slice.iter() {
            if !count.name.is_null() {
                // SAFETY: Rust constructed this string, so we are fine to free it here
                let _ = unsafe { CString::from_raw(count.name as *mut c_char) };
            }
        }
        // the variable vec goes out of bounds and is freed too
    }
    op_counts.len = 0;
    op_counts.data = std::ptr::null_mut();
}

#[cfg(feature = "python_binding")]
mod py {
    use pyo3::prelude::*;
    use qiskit_circuit::bit::{
        ClassicalRegister, PyClassicalRegister, PyQuantumRegister, QuantumRegister,
    };
    use qiskit_circuit::circuit_data::{CircuitData, PyCircuitData};

    /// @ingroup QkCircuit
    /// Pass ownership of a `QkCircuit` object to Python.
    ///
    /// The resulting Python object is *not* `QuantumCircuit`, it is the inner `CircuitData`, which
    /// is typically accessed as `QuantumCircuit._data`.  You can use `qk_circuit_to_python_full` to
    /// produce a complete `QuantumCircuit` object.
    ///
    /// It is not safe to use the `QkCircuit` pointer after calling this function.  In particular,
    /// you should not attempt to clear or free it.  The caller must own the `QkCircuit`, not hold a
    /// borrowed reference (for example, a `QkCircuit *` retrieved from
    /// `qk_circuit_borrow_from_python` is not owned).
    ///
    /// @param qc The owned object.
    /// @return An owned Python reference to the object.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `circuit` is not
    /// a valid non-null pointer to an initialized and owned `QkCircuit`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn qk_circuit_to_python(
        qc: *mut CircuitData,
    ) -> *mut ::pyo3::ffi::PyObject {
        // SAFETY: per documentation, we are attached to a Python interpreter.
        let py = unsafe { Python::assume_attached() };
        // SAFETY: per documentation, `dag` points to owned and valid data.
        let qc = unsafe { Box::from_raw(&mut *qc) };
        match Bound::new(py, PyCircuitData::from(*qc)) {
            Ok(ob) => ob.into_ptr(),
            Err(e) => {
                e.restore(py);
                ::std::ptr::null_mut()
            }
        }
    }

    /// @ingroup QkCircuit
    /// Pass ownership of a `QkCircuit` object to Python and create a complete `QuantumCircuit`.
    ///
    /// This includes additional Python-space logic to produce the complete `QuantumCircuit`, since
    /// `QkCircuit` corresponds only to the internal `QuantumCircuit._data` field.
    ///
    /// It is not safe to use the `QkCircuit` pointer after calling this function.  In particular,
    /// you should not attempt to clear or free it.  The caller must own the `QkCircuit`, not hold a
    /// borrowed reference (for example, a `QkCircuit *` retrieved from
    /// `qk_circuit_borrow_from_python` is not owned).
    ///
    /// @param qc The owned object.
    /// @return An owned Python reference to the object.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `circuit` is not
    /// a valid non-null pointer to an initialized and owned `QkCircuit`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn qk_circuit_to_python_full(
        qc: *mut CircuitData,
    ) -> *mut ::pyo3::ffi::PyObject {
        // SAFETY: per documentation, we are attached to a Python interpreter.
        let py = unsafe { Python::assume_attached() };
        // SAFETY: per documentation, `dag` points to owned and valid data.
        let qc = unsafe { Box::from_raw(&mut *qc) };
        match PyCircuitData::from(*qc).into_py_quantum_circuit(py) {
            Ok(ob) => ob.into_ptr(),
            Err(e) => {
                e.restore(py);
                ::std::ptr::null_mut()
            }
        }
    }

    /// @ingroup QkCircuit
    /// Retrieve a `QkCircuit` pointer from a Python object.
    ///
    /// Note that the input to this function should _not_ be `QuantumCircuit`, but the output of
    /// `QuantumCircuit._data`.  This is necessary to enforce correct reference-counting semantics.
    ///
    /// This borrows a Python reference and extracts the `QkCircuit` pointer for it, if it is of
    /// the correct type.  The returned pointer is borrowed from the `ob` pointer.  If the
    /// ``PyObject`` is not the correct type, the return value is ``NULL`` and the exception
    /// state of the Python interpreter is set.
    ///
    /// You must be attached to a Python interpreter to call this function.
    ///
    /// You can also use `qk_circuit_convert_from_python`, which is logically the exact same as this
    /// function, but can be directly used as a "converter" function for the `PyArg_Parse*`
    /// family of Python converter functions.
    ///
    /// @param ob A borrowed Python object.
    /// @return A pointer to the native object, or `NULL` if the Python object is the wrong type.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `ob` is
    /// not a valid non-null pointer to a Python object.
    #[unsafe(no_mangle)]
    #[cfg(feature = "python_binding")]
    pub unsafe extern "C" fn qk_circuit_borrow_from_python(
        ob: *mut pyo3::ffi::PyObject,
    ) -> *mut CircuitData {
        // SAFETY: per documentation, we are attached to a Python interpreter, and `ob` points to a
        // valid PyObject.
        unsafe {
            crate::py::borrow_map_mut::<PyCircuitData, CircuitData>(
                Python::assume_attached(),
                ob,
                // If in the future we change `PyCircuitData` to store an `Arc<RwLock>`, look at
                // `QkObs`/`SparseObservable` for how to change this Python-space function and the
                // new ones to be added.
                |_py, qc| Ok(&mut qc.inner),
            )
        }
    }

    /// @ingroup QkCircuit
    /// Retrieve a `QkCircuit` pointer from a Python object.
    ///
    /// Note that the input to this function should _not_ be `QuantumCircuit`, but the output of
    /// `QuantumCircuit._data`.  This is necessary to enforce correct reference-counting semantics.
    ///
    /// This borrows a Python reference and extracts the `QkCircuit` pointer for it into
    /// ``address``, if it is of the correct type.  The returned pointer is borrowed from the
    /// `object` pointer.  If the `PyObject` is not the correct type, the return value is 0, the
    /// exception state of the Python interpreter is set, and `address` is unchanged.
    ///
    /// You must be attached to a Python interpreter to call this function.
    ///
    /// You can also use `qk_circuit_borrow_from_python`, which is logically the exact same as this,
    /// but with a more natural signature for direct usage.
    ///
    /// @param object A borrowed Python object.
    /// @param address The location to write the output to.
    /// @return 1 on success, 0 on failure.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `object`
    /// is not a valid non-null pointer to a Python object, or if `address` is not a pointer to
    /// writeable data of the correct type.
    #[unsafe(no_mangle)]
    #[cfg(feature = "python_binding")]
    pub unsafe extern "C" fn qk_circuit_convert_from_python(
        object: *mut ::pyo3::ffi::PyObject,
        address: *mut ::std::ffi::c_void,
    ) -> ::std::ffi::c_int {
        // SAFETY: per documentation, we are attached to a Python interpreter, `object` is a valid
        // pointer to a PyObject, and `address` points to enough space to write a pointer.
        unsafe {
            crate::py::convert_map_mut::<PyCircuitData, CircuitData>(
                Python::assume_attached(),
                object,
                address,
                |_py, qc| Ok(&mut qc.inner),
            )
        }
    }

    /// @ingroup QkCircuit
    /// Pass ownership of a `QkQuantumRegister` object to Python.
    ///
    /// It is not safe to use the `QkQuantumRegister` pointer after calling this function.  In
    /// particular, you should not attempt to clear or free it.  The caller must own the
    /// `QkQuantumRegister`, not hold a borrowed reference (for example, a `QkQuantumRegister *`
    /// retrieved from `qk_quantum_register_borrow_from_python` is not owned).
    ///
    /// @param qr The owned object.
    /// @return An owned Python reference to the object.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `qr` is not
    /// a valid non-null pointer to an initialized and owned `QkQuantumRegister`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn qk_quantum_register_to_python(
        qr: *mut QuantumRegister,
    ) -> *mut ::pyo3::ffi::PyObject {
        // SAFETY: per documentation, we are attached to a Python interpreter.
        let py = unsafe { Python::assume_attached() };
        // SAFETY: per documentation, `dag` points to owned and valid data.
        let qreg = unsafe { Box::from_raw(&mut *qr) };
        match qreg.into_pyobject(py) {
            Ok(ob) => ob.into_ptr(),
            Err(e) => {
                e.restore(py);
                ::std::ptr::null_mut()
            }
        }
    }

    /// @ingroup QkCircuit
    /// Retrieve a `QkQuantumRegister` pointer from a Python object.
    ///
    /// This borrows a Python reference and extracts the `QkQuantumRegister` pointer for it, if it
    /// is of the correct type.  The returned pointer is borrowed from the `ob` pointer.  If the
    /// `PyObject` is not the correct type, the return value is `NULL` and the exception state of
    /// the Python interpreter is set.
    ///
    /// You must be attached to a Python interpreter to call this function.
    ///
    /// You can also use `qk_quantum_register_convert_from_python`, which is logically the exact
    /// same as this function, but can be directly used as a "converter" function for the
    /// `PyArg_Parse*` family of Python converter functions.
    ///
    /// @param ob A borrowed Python object.
    /// @return A pointer to the native object, or `NULL` if the Python object is the wrong type.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `ob` is
    /// not a valid non-null pointer to a Python object.
    #[unsafe(no_mangle)]
    #[cfg(feature = "python_binding")]
    pub unsafe extern "C" fn qk_quantum_register_borrow_from_python(
        ob: *mut pyo3::ffi::PyObject,
    ) -> *const QuantumRegister {
        // SAFETY: per documentation, we are attached to a Python interpreter, and `ob` points to a
        // valid PyObject.
        unsafe {
            crate::py::borrow_map::<PyQuantumRegister, QuantumRegister>(
                Python::assume_attached(),
                ob,
                |_py, qr| Ok(qr),
            )
        }
    }

    /// @ingroup QkCircuit
    /// Retrieve a `QkQuantumRegister` pointer from a Python object.
    ///
    /// This borrows a Python reference and extracts the `QkQuantumRegister` pointer for it into
    /// `address`, if it is of the correct type.  The returned pointer is borrowed from the
    /// `object` pointer.  If the `PyObject` is not the correct type, the return value is 0, the
    /// exception state of the Python interpreter is set, and `address` is unchanged.
    ///
    /// You must be attached to a Python interpreter to call this function.
    ///
    /// You can also use `qk_quantum_register_borrow_from_python`, which is logically the exact same
    /// as this, but with a more natural signature for direct usage.
    ///
    /// @param object A borrowed Python object.
    /// @param address The location to write the output to.
    /// @return 1 on success, 0 on failure.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `object`
    /// is not a valid non-null pointer to a Python object, or if `address` is not a pointer to
    /// writeable data of the correct type.
    #[unsafe(no_mangle)]
    #[cfg(feature = "python_binding")]
    pub unsafe extern "C" fn qk_quantum_register_convert_from_python(
        object: *mut ::pyo3::ffi::PyObject,
        address: *mut ::std::ffi::c_void,
    ) -> ::std::ffi::c_int {
        // SAFETY: per documentation, we are attached to a Python interpreter, `object` is a valid
        // pointer to a PyObject, and `address` points to enough space to write a pointer.
        unsafe {
            crate::py::convert_map::<PyQuantumRegister, QuantumRegister>(
                Python::assume_attached(),
                object,
                address,
                |_py, qr| Ok(qr),
            )
        }
    }

    /// @ingroup QkCircuit
    /// Pass ownership of a `QkClassicalRegister` object to Python.
    ///
    /// It is not safe to use the `QkClassicalRegister` pointer after calling this function.  In
    /// particular, you should not attempt to clear or free it.  The caller must own the
    /// `QkClassicalRegister`, not hold a borrowed reference (for example, a `QkClassicalRegister *`
    /// retrieved from `qk_classical_register_borrow_from_python` is not owned).
    ///
    /// @param cr The owned object.
    /// @return An owned Python reference to the object.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `cr` is not
    /// a valid non-null pointer to an initialized and owned `QkClassicalRegister`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn qk_classical_register_to_python(
        cr: *mut ClassicalRegister,
    ) -> *mut ::pyo3::ffi::PyObject {
        // SAFETY: per documentation, we are attached to a Python interpreter.
        let py = unsafe { Python::assume_attached() };
        // SAFETY: per documentation, `dag` points to owned and valid data.
        let cr = unsafe { Box::from_raw(&mut *cr) };
        match cr.into_pyobject(py) {
            Ok(ob) => ob.into_ptr(),
            Err(e) => {
                e.restore(py);
                ::std::ptr::null_mut()
            }
        }
    }

    /// @ingroup QkCircuit
    /// Retrieve a `QkClassicalRegister` pointer from a Python object.
    ///
    /// This borrows a Python reference and extracts the `QkClassicalRegister` pointer for it, if it
    /// is of the correct type.  The returned pointer is borrowed from the `ob` pointer.  If the
    /// `PyObject` is not the correct type, the return value is `NULL` and the exception
    /// state of the Python interpreter is set.
    ///
    /// You must be attached to a Python interpreter to call this function.
    ///
    /// You can also use `qk_classical_register_convert_from_python`, which is logically the exact
    /// same as this function, but can be directly used as a "converter" function for the
    /// `PyArg_Parse*` family of Python converter functions.
    ///
    /// @param ob A borrowed Python object.
    /// @return A pointer to the native object, or `NULL` if the Python object is the wrong type.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `ob` is
    /// not a valid non-null pointer to a Python object.
    #[unsafe(no_mangle)]
    #[cfg(feature = "python_binding")]
    pub unsafe extern "C" fn qk_classical_register_borrow_from_python(
        ob: *mut pyo3::ffi::PyObject,
    ) -> *const ClassicalRegister {
        // SAFETY: per documentation, we are attached to a Python interpreter, and `ob` points to a
        // valid PyObject.
        unsafe {
            crate::py::borrow_map::<PyClassicalRegister, ClassicalRegister>(
                Python::assume_attached(),
                ob,
                |_py, cr| Ok(cr),
            )
        }
    }

    /// @ingroup QkCircuit
    /// Retrieve a `QkClassicalRegister` pointer from a Python object.
    ///
    /// This borrows a Python reference and extracts the `QkClassicalRegister` pointer for it into
    /// `address`, if it is of the correct type.  The returned pointer is borrowed from the
    /// `object` pointer.  If the `PyObject` is not the correct type, the return value is 0, the
    /// exception state of the Python interpreter is set, and `address` is unchanged.
    ///
    /// You must be attached to a Python interpreter to call this function.
    ///
    /// You can also use `qk_classical_register_borrow_from_python`, which is logically the exact same as this,
    /// but with a more natural signature for direct usage.
    ///
    /// @param object A borrowed Python object.
    /// @param address The location to write the output to.
    /// @return 1 on success, 0 on failure.
    ///
    /// # Safety
    ///
    /// The caller must be attached to a Python interpreter.  Behavior is undefined if `object`
    /// is not a valid non-null pointer to a Python object, or if `address` is not a pointer to
    /// writeable data of the correct type.
    #[unsafe(no_mangle)]
    #[cfg(feature = "python_binding")]
    pub unsafe extern "C" fn qk_classical_register_convert_from_python(
        object: *mut ::pyo3::ffi::PyObject,
        address: *mut ::std::ffi::c_void,
    ) -> ::std::ffi::c_int {
        // SAFETY: per documentation, we are attached to a Python interpreter, `object` is a valid
        // pointer to a PyObject, and `address` points to enough space to write a pointer.
        unsafe {
            crate::py::convert_map::<PyClassicalRegister, ClassicalRegister>(
                Python::assume_attached(),
                object,
                address,
                |_py, cr| Ok(cr),
            )
        }
    }
}
#[cfg(feature = "python_binding")]
pub use py::*;

/// @ingroup QkCircuit
///
/// Units for circuit delays.
#[repr(u8)]
pub enum CDelayUnit {
    /// Seconds.
    S = 0,
    /// Milliseconds.
    MS = 1,
    /// Microseconds.
    US = 2,
    /// Nanoseconds.
    NS = 3,
    /// Picoseconds.
    PS = 4,
    /// Dt
    DT = 5,
    /// Classical Expression
    EXPR = 6,
    /// Unknown
    Unknown = 7,
}

impl From<DelayUnit> for CDelayUnit {
    fn from(value: DelayUnit) -> Self {
        match value {
            DelayUnit::S => CDelayUnit::S,
            DelayUnit::MS => CDelayUnit::MS,
            DelayUnit::US => CDelayUnit::US,
            DelayUnit::NS => CDelayUnit::NS,
            DelayUnit::PS => CDelayUnit::PS,
            DelayUnit::DT => CDelayUnit::DT,
            DelayUnit::EXPR => CDelayUnit::EXPR,
        }
    }
}

impl TryFrom<CDelayUnit> for DelayUnit {
    type Error = CDelayUnit;
    fn try_from(value: CDelayUnit) -> Result<Self, Self::Error> {
        let res = match value {
            CDelayUnit::S => DelayUnit::S,
            CDelayUnit::MS => DelayUnit::MS,
            CDelayUnit::US => DelayUnit::US,
            CDelayUnit::NS => DelayUnit::NS,
            CDelayUnit::PS => DelayUnit::PS,
            CDelayUnit::DT => DelayUnit::DT,
            CDelayUnit::EXPR => DelayUnit::EXPR,
            CDelayUnit::Unknown => return Err(value),
        };
        Ok(res)
    }
}

/// @ingroup QkCircuit
/// Append a delay instruction to the circuit.
///
/// Some ``QkDelayUnit`` variants are not supported in this function:
///
/// - ``QkDelayUnit_DT`` : Returns ``QkExitCode_IncorrectDelayUnit``,
///   use ``qk_circuit_delay_dt`` instead.
/// - ``QkDelayUnit_EXPR`` : Returns ``QkExitCode_IncorrectDelayUnit``,
///   not supported for inserting delays.
/// - ``QkDelayUnit_Unknown`` : Invalid input, Returns ``QkExitCode_CInputError``.
///
/// @param circuit A pointer to the circuit to add the delay to.
/// @param qubit The ``uint32_t`` index of the qubit to apply the delay to.
/// @param duration The duration of the delay.
/// @param unit An enum representing the unit of the duration.
///
/// @return An exit code.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 0);
/// qk_circuit_delay(qc, 0, 100.0, QkDelayUnit_NS);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_delay(
    circuit: *mut CircuitData,
    qubit: u32,
    duration: f64,
    unit: CDelayUnit,
) -> ExitCode {
    let delay_unit_variant: DelayUnit = match unit.try_into() {
        Ok(val) => match val {
            DelayUnit::DT | DelayUnit::EXPR => return ExitCode::IncorrectDelayUnit,
            _ => val,
        },
        Err(_) => return CInputError,
    };

    let delay_instruction = StandardInstruction::Delay(delay_unit_variant);

    // SAFETY: Per documentation, the pointer is non-null and aligned.
    unsafe { circuit_delay_inner(circuit, qubit, duration.into(), delay_instruction) }
        .expect("param is float");

    ExitCode::Success
}

/// @ingroup QkCircuit
/// Append a delay instruction to the circuit with a duration in units of
/// dt.
///
/// As expected with all duration, this value should be positive. Otherwise,
/// the function will return with an input error.
///
/// @param circuit A pointer to the circuit to add the delay to.
/// @param qubit The ``uint32_t`` index of the qubit to apply the delay to.
/// @param duration The duration of the delay as an integer.
///
/// @return An exit code. If the duration is negative, it will return
/// ``ExitCode_CInputError``.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 0);
/// qk_circuit_delay_dt(qc, 0, 100);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is `NULL` or unaligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_delay_dt(
    circuit: *mut CircuitData,
    qubit: u32,
    duration: i64,
) -> ExitCode {
    // Fast path to error if a negative duration is found.
    if duration.is_negative() {
        return ExitCode::CInputError;
    }

    let delay_unit_variant = DelayUnit::DT;

    let duration_param: Param = Param::Int(duration);
    let delay_instruction = StandardInstruction::Delay(delay_unit_variant);

    // SAFETY: Per documentation, the circuit pointer is non-null and aligned.
    unsafe { circuit_delay_inner(circuit, qubit, duration_param, delay_instruction) }
        .expect("param is integer");

    ExitCode::Success
}

/// Adds a delay to a ``QkCircuit`` pointer.
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is `NULL` or unaligned.
unsafe fn circuit_delay_inner(
    circuit: *mut CircuitData,
    qubit: u32,
    duration_param: Param,
    delay_instruction: StandardInstruction,
) -> Result<(), CircuitDataError> {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    let params = Parameters::Params(smallvec![duration_param]);
    circuit.push_packed_operation(
        PackedOperation::from_standard_instruction(delay_instruction),
        Some(params),
        &[Qubit(qubit)],
        &[],
    )
}

/// @ingroup QkCircuit
/// Retrieves the duration unit of a delay instruction.
///
/// Users should make sure that the instruction being accessed here
/// is a delay instruction by using ``qk_circuit_instruction_kind``.
///
/// @param circuit A pointer to the circuit to add the delay to.
/// @param index The instruction index to get the delay details of.
///     If the index is not within the circuit range it can lead to
///     undefined behavior. Please use ``qk_circuit_num_instructions``
///     to check the circuit's current length.
///
/// @return The duration unit of the delay.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 0);
/// qk_circuit_delay_dt(qc, 0, 100);
/// QkDelayUnit unit = qk_circuit_delay_unit(qc, 0);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is `NULL`, ``circuit`` is unaligned, or ``index`` is out of bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_delay_unit(
    circuit: *const CircuitData,
    index: usize,
) -> CDelayUnit {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    // SAFETY: Per documentation the index has been checked to be in range
    // of the circuit, via `qk_circuit_num_instructions`.
    let inst = unsafe { circuit.data().get_unchecked(index) };

    let OperationRef::StandardInstruction(StandardInstruction::Delay(unit)) = inst.op.view() else {
        return CDelayUnit::Unknown;
    };

    CDelayUnit::from(unit)
}

/// @ingroup QkCircuit
/// Append a box control-flow instruction with no duration to a circuit.
///
/// A box is a control-flow construct that is entered unconditionally; its body is executed
/// exactly once, as a single atomic unit from the perspective of the containing circuit. To give
/// the box a duration, use ``qk_circuit_box_duration_info`` or ``qk_circuit_box_duration_expr``.
///
/// This function takes ownership of ``body``. The caller must not use or free ``body`` afterwards.
///
/// If the instruction index of the box is needed later, it is
/// ``qk_circuit_num_instructions(circuit) - 1`` right after this call.
///
/// @param circuit A pointer to the circuit to append the box to.
/// @param body A pointer to the circuit to use as the body of the box.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
///
/// @return ``QkExitCode_Success`` if the box was appended or
///     ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///     parameter names.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
///
/// QkCircuit *body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {1, 0};
/// qk_circuit_box(qc, body, qubits, NULL);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_box(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    let control_flow = ControlFlow::Box {
        duration: None,
        annotations: vec![],
    };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a box control-flow instruction with a concrete duration to a circuit.
///
/// This is ``qk_circuit_box`` with the duration of the box given as a ``QkDurationInfo``.
///
/// This function takes ownership of ``body``. The caller must not use or free ``body`` afterwards.
///
/// @param circuit A pointer to the circuit to append the box to.
/// @param body A pointer to the circuit to use as the body of the box.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param duration A pointer to the ``QkDurationInfo`` describing the duration of the box.
///
/// @return ``QkExitCode_Success`` if the box was appended or
///     ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///     parameter names.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
///
/// QkCircuit *body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {1, 0};
/// QkDurationInfo duration = {QkDurationType_S, {.time = 0.1}};
/// qk_circuit_box_duration_info(qc, body, qubits, NULL, &duration);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``duration`` must be a valid, non-null pointer to a ``QkDurationInfo``.
/// Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_box_duration_info(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    duration: *const CDurationInfo,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    // SAFETY: Per documentation, duration is a valid, non-null, aligned pointer to a QkDurationInfo.
    let info = unsafe { *duration };
    let duration = Some(BoxDuration::Duration(info.into()));

    let control_flow = ControlFlow::Box {
        duration,
        annotations: vec![],
    };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a box control-flow instruction with an expression duration to a circuit.
///
/// This is ``qk_circuit_box`` with the duration of the box given as a ``QkExprNode``.
///
/// This function takes ownership of ``body`` and ``duration``. The caller must not use or free
/// either afterwards.
///
/// @param circuit A pointer to the circuit to append the box to.
/// @param body A pointer to the circuit to use as the body of the box.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param duration A pointer to the ``QkExprNode`` defining the duration of the box.
///
/// @return ``QkExitCode_Success`` if the box was appended or
///     ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///     parameter names.
///
/// # Example
/// ```c
/// QkExprNode *duration = ...; // Assume an owned expression of duration type
///
/// QkCircuit *qc = qk_circuit_new(2, 0);
///
/// QkCircuit *body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {1, 0};
/// qk_circuit_box_duration_expr(qc, body, qubits, NULL, duration);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``duration`` must be a valid, non-null pointer to a ``QkExprNode`` owned by the caller.
/// Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_box_duration_expr(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    duration: *mut Expr,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    // SAFETY: Per documentation, duration is non-null, aligned, and owned by the caller.
    let duration = unsafe { Box::from_raw(duration) };
    let duration = Some(BoxDuration::Expr(*duration));

    let control_flow = ControlFlow::Box {
        duration,
        annotations: vec![],
    };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a while loop with a classical-bit condition to a circuit.
///
/// A while loop executes its body repeatedly for as long as its condition holds, checking the
/// condition before each iteration. Here the condition is that the clbit at index ``clbit`` in
/// ``circuit`` has the value ``value``. To condition on a register or an expression instead, use
/// ``qk_circuit_while_loop_reg`` or ``qk_circuit_while_loop_expr``.
///
/// This function takes ownership of ``body``, even on failure. The caller must not use or free
/// ``body`` afterwards.
///
/// @param circuit A pointer to the circuit to append the loop to.
/// @param body A pointer to the circuit to use as the body of the loop.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param clbit The index of the clbit in ``circuit`` that the condition tests.
/// @param value The value of the clbit for which the loop continues.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_IndexError`` indicates a ``clbit`` that is not a valid clbit index in
///   ``circuit``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///   parameter names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 1);
///
/// QkCircuit *body = qk_circuit_new(1, 1);
/// uint32_t body_qubits[1] = {0};
/// qk_circuit_gate(body, QkGate_H, body_qubits, NULL);
/// qk_circuit_measure(body, 0, 0);
///
/// uint32_t qubits[1] = {0};
/// uint32_t clbits[1] = {0};
/// qk_circuit_while_loop_bit(qc, body, qubits, clbits, 0, true);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_while_loop_bit(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    clbit: u32,
    value: bool,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    let Some(clbit) = circuit.clbits().get(Clbit::from(clbit)) else {
        return ExitCode::IndexError;
    };
    let condition = Condition::Bit(clbit.clone(), value);

    let control_flow = ControlFlow::While { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a while loop with a classical-register condition to a circuit.
///
/// This is ``qk_circuit_while_loop_bit`` with the condition that the value of ``creg`` equals
/// ``value``. ``creg`` must have been added to ``circuit``, for example with
/// ``qk_circuit_add_classical_register``. For values that do not fit in ``uint64_t``, use
/// ``qk_circuit_while_loop_reg_biguint``.
///
/// This function takes ownership of ``body``, even on failure. The caller must not use or free
/// ``body`` afterwards. ``creg`` is copied, so the caller keeps ownership of it.
///
/// @param circuit A pointer to the circuit to append the loop to.
/// @param body A pointer to the circuit to use as the body of the loop.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param creg A pointer to the ``QkClassicalRegister`` that the condition tests.
/// @param value The value of the register for which the loop continues.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_RegisterNotFound`` indicates a ``creg`` that is not a register of ``circuit``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///   parameter names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
/// QkClassicalRegister *creg = qk_classical_register_new(2, "c");
/// qk_circuit_add_classical_register(qc, creg);
///
/// QkCircuit *body = qk_circuit_new(2, 2);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
/// qk_circuit_measure(body, 0, 0);
/// qk_circuit_measure(body, 1, 1);
///
/// uint32_t qubits[2] = {0, 1};
/// uint32_t clbits[2] = {0, 1};
/// qk_circuit_while_loop_reg(qc, body, qubits, clbits, creg, 0);
///
/// qk_classical_register_free(creg);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``creg`` must be a valid, non-null pointer to a ``QkClassicalRegister``. Behavior is undefined
/// otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_while_loop_reg(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    creg: *const ClassicalRegister,
    value: u64,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let creg = unsafe { &*creg };

    if !circuit.cregs().contains(creg) {
        return ExitCode::RegisterNotFound;
    }

    let value = BigUint::from(value);

    let condition = Condition::Register(creg.clone(), value);

    let control_flow = ControlFlow::While { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a while loop with a classical-register condition to a circuit.
///
/// This is ``qk_circuit_while_loop_bit`` with the condition that the value of ``creg`` equals
/// ``value``. ``creg`` must have been added to ``circuit``, for example with
/// ``qk_circuit_add_classical_register``.
///
/// This function takes ownership of ``body``, even on failure. The caller must not use or free
/// ``body`` afterwards. ``creg`` and ``value`` are copied, so the caller keeps ownership of them.
///
/// @param circuit A pointer to the circuit to append the loop to.
/// @param body A pointer to the circuit to use as the body of the loop.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param creg A pointer to the ``QkClassicalRegister`` that the condition tests.
/// @param value A pointer to the ``QkBigUint`` value of the register for which the loop
///     continues.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_RegisterNotFound`` indicates a ``creg`` that is not a register of ``circuit``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///   parameter names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
/// QkClassicalRegister *creg = qk_classical_register_new(2, "c");
/// qk_circuit_add_classical_register(qc, creg);
///
/// QkCircuit *body = qk_circuit_new(2, 2);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
/// qk_circuit_measure(body, 0, 0);
/// qk_circuit_measure(body, 1, 1);
///
/// uint32_t qubits[2] = {0, 1};
/// uint32_t clbits[2] = {0, 1};
/// uint64_t limbs[1] = {0};
/// QkBigUint value = {limbs, 1};
/// qk_circuit_while_loop_reg_biguint(qc, body, qubits, clbits, creg, &value);
///
/// qk_classical_register_free(creg);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``creg`` must be a valid, non-null pointer to a ``QkClassicalRegister``, and ``value`` a
/// valid, non-null pointer to a ``QkBigUint``. Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_while_loop_reg_biguint(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    creg: *const ClassicalRegister,
    value: *const CBigUint,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let creg = unsafe { &*creg };

    if !circuit.cregs().contains(creg) {
        return ExitCode::RegisterNotFound;
    }

    // SAFETY: Per documentation, value is a valid, non-null pointer to a QkBigUint.
    let value = unsafe { (*value).to_biguint() };

    let condition = Condition::Register(creg.clone(), value);

    let control_flow = ControlFlow::While { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a while loop with an expression condition to a circuit.
///
/// This is ``qk_circuit_while_loop_bit`` with the condition given as a ``QkExprNode``, which
/// must have the ``Bool`` type.
///
/// This function takes ownership of ``body`` and ``expr``, even on failure. The caller must not
/// use or free either afterwards.
///
/// @param circuit A pointer to the circuit to append the loop to.
/// @param body A pointer to the circuit to use as the body of the loop.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param expr A pointer to the ``QkExprNode`` defining the condition of the loop. Any
///     variables in it must belong to ``circuit``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_IncompatibleTypes`` indicates an ``expr`` that does not have the ``Bool`` type
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///   parameter names
///
/// # Example
/// ```c
/// QkExprNode *expr = ...; // Assume an owned expression of Bool type
///
/// QkCircuit *qc = qk_circuit_new(2, 0);
///
/// QkCircuit *body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {1, 0};
/// qk_circuit_while_loop_expr(qc, body, qubits, NULL, expr);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``expr`` must be a valid, non-null pointer to a ``QkExprNode`` owned by the caller.
/// Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_while_loop_expr(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    expr: *mut Expr,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    // SAFETY: Per documentation, expr is non-null, aligned, and owned by the caller.
    let expr = unsafe { Box::from_raw(expr) };
    if expr.ty() != Type::Bool {
        return ExitCode::IncompatibleTypes;
    }
    let condition = Condition::Expr(*expr);

    let control_flow = ControlFlow::While { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append an if/else with a classical-bit condition to a circuit.
///
/// This function takes ownership of ``true_body`` and, if it is not null, ``false_body``, even on
/// failure. The caller must not use or free them afterwards.
///
/// @param circuit A pointer to the circuit to append the if/else to.
/// @param true_body A pointer to the circuit to execute when the condition holds.
/// @param false_body A pointer to the circuit to execute when the condition does not hold, or a
///     null pointer for no else branch. It must have the same number of qubits and clbits as
///     ``true_body``.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(true_body)``, mapping the bodies' qubits onto ``circuit``'s
///     qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(true_body)``, mapping the bodies' clbits onto ``circuit``'s
///     clbits. This can be a null pointer if the bodies have no clbits.
/// @param clbit The index of the clbit in ``circuit`` that the condition tests.
/// @param value The value of the clbit for which ``true_body`` is executed.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_IndexError`` indicates a ``clbit`` that is not a valid clbit index in
///   ``circuit``
/// * ``QkExitCode_MismatchedQubits`` if ``false_body`` does not have the same number of qubits
///   and clbits as ``true_body``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 1);
/// qk_circuit_measure(qc, 0, 0);
///
/// uint32_t body_qubits[1] = {0};
/// QkCircuit *true_body = qk_circuit_new(1, 0);
/// qk_circuit_gate(true_body, QkGate_X, body_qubits, NULL);
/// QkCircuit *false_body = qk_circuit_new(1, 0);
/// qk_circuit_gate(false_body, QkGate_H, body_qubits, NULL);
///
/// uint32_t qubits[1] = {0};
/// qk_circuit_if_else_bit(qc, true_body, false_body, qubits, NULL, 0, true);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``true_body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``true_body`` is not owned by the caller.
///
/// ``false_body`` must be a null pointer, or a valid pointer to a ``QkCircuit`` that is owned by
/// the caller and distinct from ``true_body``. Behavior is undefined otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(true_body)`` and ``qk_circuit_num_clbits(true_body)`` respectively,
/// containing valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_if_else_bit(
    circuit: *mut CircuitData,
    true_body: *mut CircuitData,
    false_body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    clbit: u32,
    value: bool,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, true_body is non-null, aligned, and owned by the caller.
    let true_body = unsafe { Box::from_raw(true_body) };
    let mut bodies = vec![*true_body];
    if !false_body.is_null() {
        // SAFETY: Per documentation, a non-null false_body is aligned, owned by the caller, and
        // distinct from true_body.
        bodies.push(*unsafe { Box::from_raw(false_body) });
    }

    let Some(clbit) = circuit.clbits().get(Clbit::from(clbit)) else {
        return ExitCode::IndexError;
    };
    let condition = Condition::Bit(clbit.clone(), value);

    let control_flow = ControlFlow::IfElse { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, bodies, qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append an if/else with a classical-register condition to a circuit.
///
/// This function takes ownership of ``true_body`` and, if it is not null, ``false_body``, even on
/// failure. The caller must not use or free them afterwards. ``creg`` is copied, so the caller
/// keeps ownership of it.
///
/// @param circuit A pointer to the circuit to append the if/else to.
/// @param true_body A pointer to the circuit to execute when the condition holds.
/// @param false_body A pointer to the circuit to execute when the condition does not hold, or a
///     null pointer for no else branch. It must have the same number of qubits and clbits as
///     ``true_body``.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(true_body)``, mapping the bodies' qubits onto ``circuit``'s
///     qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(true_body)``, mapping the bodies' clbits onto ``circuit``'s
///     clbits. This can be a null pointer if the bodies have no clbits.
/// @param creg A pointer to the ``QkClassicalRegister`` that the condition tests. ``creg`` must exist in ``circuit``.
/// @param value The value of the register for which ``true_body`` is executed. For values that do not fit in
///     ``uint64_t``, use ``qk_circuit_if_else_reg_biguint``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_RegisterNotFound`` indicates a ``creg`` that is not a register of ``circuit``
/// * ``QkExitCode_MismatchedQubits`` if ``false_body`` does not have the same number of qubits
///   and clbits as ``true_body``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
/// QkClassicalRegister *creg = qk_classical_register_new(2, "c");
/// qk_circuit_add_classical_register(qc, creg);
/// qk_circuit_measure(qc, 0, 0);
/// qk_circuit_measure(qc, 1, 1);
///
/// QkCircuit *true_body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(true_body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {0, 1};
/// qk_circuit_if_else_reg(qc, true_body, NULL, qubits, NULL, creg, 3);
///
/// qk_classical_register_free(creg);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``true_body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``true_body`` is not owned by the caller.
///
/// ``false_body`` must be a null pointer, or a valid pointer to a ``QkCircuit`` that is owned by
/// the caller and distinct from ``true_body``. Behavior is undefined otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(true_body)`` and ``qk_circuit_num_clbits(true_body)`` respectively,
/// containing valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``creg`` must be a valid, non-null pointer to a ``QkClassicalRegister``. Behavior is undefined
/// otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_if_else_reg(
    circuit: *mut CircuitData,
    true_body: *mut CircuitData,
    false_body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    creg: *const ClassicalRegister,
    value: u64,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, true_body is non-null, aligned, and owned by the caller.
    let true_body = unsafe { Box::from_raw(true_body) };
    let mut bodies = vec![*true_body];
    if !false_body.is_null() {
        // SAFETY: Per documentation, a non-null false_body is aligned, owned by the caller, and
        // distinct from true_body.
        bodies.push(*unsafe { Box::from_raw(false_body) });
    }

    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let creg = unsafe { &*creg };

    if !circuit.cregs().contains(creg) {
        return ExitCode::RegisterNotFound;
    }

    let value = BigUint::from(value);
    let condition = Condition::Register(creg.clone(), value);
    let control_flow = ControlFlow::IfElse { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, bodies, qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append an if/else with a classical-register condition to a circuit.
///
/// This function takes ownership of ``true_body`` and, if it is not null, ``false_body``, even on
/// failure. The caller must not use or free them afterwards. ``creg`` and ``value`` are copied,
/// so the caller keeps ownership of them.
///
/// @param circuit A pointer to the circuit to append the if/else to.
/// @param true_body A pointer to the circuit to execute when the condition holds.
/// @param false_body A pointer to the circuit to execute when the condition does not hold, or a
///     null pointer for no else branch. It must have the same number of qubits and clbits as
///     ``true_body``.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(true_body)``, mapping the bodies' qubits onto ``circuit``'s
///     qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(true_body)``, mapping the bodies' clbits onto ``circuit``'s
///     clbits. This can be a null pointer if the bodies have no clbits.
/// @param creg A pointer to the ``QkClassicalRegister`` that the condition tests.
/// @param value A pointer to the ``QkBigUint`` value of the register for which ``true_body`` is
///     executed.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_RegisterNotFound`` indicates a ``creg`` that is not a register of ``circuit``
/// * ``QkExitCode_MismatchedQubits`` if ``false_body`` does not have the same number of qubits
///   and clbits as ``true_body``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
/// QkClassicalRegister *creg = qk_classical_register_new(2, "c");
/// qk_circuit_add_classical_register(qc, creg);
/// qk_circuit_measure(qc, 0, 0);
/// qk_circuit_measure(qc, 1, 1);
///
/// QkCircuit *true_body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(true_body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {0, 1};
/// uint64_t limbs[1] = {3};
/// QkBigUint value = {limbs, 1};
/// qk_circuit_if_else_reg_biguint(qc, true_body, NULL, qubits, NULL, creg, &value);
///
/// qk_classical_register_free(creg);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``true_body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``true_body`` is not owned by the caller.
///
/// ``false_body`` must be a null pointer, or a valid pointer to a ``QkCircuit`` that is owned by
/// the caller and distinct from ``true_body``. Behavior is undefined otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(true_body)`` and ``qk_circuit_num_clbits(true_body)`` respectively,
/// containing valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``creg`` must be a valid, non-null pointer to a ``QkClassicalRegister``, and ``value`` a
/// valid, non-null pointer to a ``QkBigUint``. Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_if_else_reg_biguint(
    circuit: *mut CircuitData,
    true_body: *mut CircuitData,
    false_body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    creg: *const ClassicalRegister,
    value: *const CBigUint,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, true_body is non-null, aligned, and owned by the caller.
    let true_body = unsafe { Box::from_raw(true_body) };
    let mut bodies = vec![*true_body];
    if !false_body.is_null() {
        // SAFETY: Per documentation, a non-null false_body is aligned, owned by the caller, and
        // distinct from true_body.
        bodies.push(*unsafe { Box::from_raw(false_body) });
    }

    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let creg = unsafe { &*creg };

    if !circuit.cregs().contains(creg) {
        return ExitCode::RegisterNotFound;
    }

    // SAFETY: Per documentation, value is a valid, non-null pointer to a QkBigUint.
    let value = unsafe { (*value).to_biguint() };

    let condition = Condition::Register(creg.clone(), value);
    let control_flow = ControlFlow::IfElse { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, bodies, qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append an if/else with an expression condition to a circuit.
///
/// This is ``qk_circuit_if_else_bit`` with the condition given as a ``QkExprNode``, which must
/// have the ``Bool`` type.
///
/// This function takes ownership of ``true_body``, ``expr`` and, if it is not null,
/// ``false_body``, even on failure. The caller must not use or free them afterwards.
///
/// @param circuit A pointer to the circuit to append the if/else to.
/// @param true_body A pointer to the circuit to execute when the condition holds.
/// @param false_body A pointer to the circuit to execute when the condition does not hold, or a
///     null pointer for no else branch. It must have the same number of qubits and clbits as
///     ``true_body``.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(true_body)``, mapping the bodies' qubits onto ``circuit``'s
///     qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(true_body)``, mapping the bodies' clbits onto ``circuit``'s
///     clbits. This can be a null pointer if the bodies have no clbits.
/// @param expr A pointer to the ``QkExprNode`` defining the condition. Any variables in it must
///     belong to ``circuit``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_IncompatibleTypes`` indicates an ``expr`` that does not have the ``Bool`` type
/// * ``QkExitCode_MismatchedQubits`` if ``false_body`` does not have the same number of qubits
///   and clbits as ``true_body``
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkExprNode *expr = ...; // Assume an owned expression of Bool type
///
/// QkCircuit *qc = qk_circuit_new(1, 0);
///
/// uint32_t body_qubits[1] = {0};
/// QkCircuit *true_body = qk_circuit_new(1, 0);
/// qk_circuit_gate(true_body, QkGate_X, body_qubits, NULL);
/// QkCircuit *false_body = qk_circuit_new(1, 0);
/// qk_circuit_gate(false_body, QkGate_H, body_qubits, NULL);
///
/// uint32_t qubits[1] = {0};
/// qk_circuit_if_else_expr(qc, true_body, false_body, qubits, NULL, expr);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``true_body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``true_body`` is not owned by the caller.
///
/// ``false_body`` must be a null pointer, or a valid pointer to a ``QkCircuit`` that is owned by
/// the caller and distinct from ``true_body``. Behavior is undefined otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(true_body)`` and ``qk_circuit_num_clbits(true_body)`` respectively,
/// containing valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// ``expr`` must be a valid, non-null pointer to a ``QkExprNode`` owned by the caller.
/// Behavior is undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_if_else_expr(
    circuit: *mut CircuitData,
    true_body: *mut CircuitData,
    false_body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    expr: *mut Expr,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, true_body is non-null, aligned, and owned by the caller.
    let true_body = unsafe { Box::from_raw(true_body) };
    let mut bodies = vec![*true_body];
    if !false_body.is_null() {
        // SAFETY: Per documentation, a non-null false_body is aligned, owned by the caller, and
        // distinct from true_body.
        bodies.push(*unsafe { Box::from_raw(false_body) });
    }

    // SAFETY: Per documentation, expr is non-null, aligned, and owned by the caller.
    let expr = unsafe { Box::from_raw(expr) };
    if expr.ty() != Type::Bool {
        return ExitCode::IncompatibleTypes;
    }
    let condition = Condition::Expr(*expr);
    let control_flow = ControlFlow::IfElse { condition };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, bodies, qubits, clbits) }
}

/// @ingroup QkCircuit
/// Append a for loop over a range of values to a circuit.
///
/// If ``kind`` is ``QkLoopParamKind_Parameter``, ``loop_param`` names the parameter of ``body`` to
/// bind to the current value, matched by name and, for a vector element, index.
///
/// If ``kind`` is ``QkLoopParamKind_Variable``, the variable must be a ``Uint``-typed ``QkVar``
/// and ``body`` must declare exactly that variable as its single input variable.
///
/// This function takes ownership of ``body``, even on failure. The caller must not use or free
/// ``body`` afterwards. ``loop_param`` is borrowed.
///
/// @param circuit A pointer to the circuit to append the loop to.
/// @param body A pointer to the circuit to use as the body of the loop.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param range The range of values. ``range.start`` is the first value, ``range.stop`` the value
///     the range stops before, and ``range.step`` the difference between successive values. The
///     step may be negative, but must not be zero.
/// @param kind The kind of loop variable, which selects the active member of ``loop_param``.
/// @param loop_param A pointer to the loop variable, or ``NULL`` if ``kind`` is
///     ``QkLoopParamKind_NoLoopParam``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_ZeroLoopStep`` indicates a zero ``range.step``
/// * ``QkExitCode_InvalidLoopVariable`` indicates a ``QkVar`` that is not ``Uint``-typed
/// * ``QkExitCode_LoopVariableMismatch`` indicates a ``loop_param`` that does not match
///   ``body``'s input variable
/// * ``QkExitCode_ParameterError`` indicates a parameter that ``body`` does not use
/// * ``QkExitCode_CInputError`` indicates a ``range`` value that is not representable as
///   ``ptrdiff_t``, or a parameter name that is not valid UTF-8
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///   parameter names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
///
/// QkCircuit *body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
///
/// uint32_t qubits[2] = {0, 1};
/// QkLoopRange range = {.start = 0, .stop = 5, .step = 1};
/// qk_circuit_for_loop_range(qc, body, qubits, NULL, range, QkLoopParamKind_NoLoopParam, NULL);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// Unless ``kind`` is ``QkLoopParamKind_NoLoopParam``, ``loop_param`` must be a valid, aligned
/// pointer whose member selected by ``kind`` is a valid, non-null pointer to a ``QkSymbolInfo``
/// with a null-terminated ``name``, or to a ``QkVar``, respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_for_loop_range(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    range: CLoopRange,
    kind: CLoopParamKind,
    loop_param: *const CLoopParamValue,
) -> ExitCode {
    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    let (Ok(start), Ok(stop), Ok(step)) = (
        isize::try_from(range.start),
        isize::try_from(range.stop),
        isize::try_from(range.step),
    ) else {
        return ExitCode::CInputError;
    };
    let Some(step) = NonZero::new(step) else {
        return ExitCode::ZeroLoopStep;
    };

    let collection = ForCollection::PyRange(PyRange { start, stop, step });

    // SAFETY: Per documentation, the pointers are valid for their documented lengths and
    // the kind correctly discriminates the union.
    unsafe { append_for_loop(circuit, body, qubits, clbits, collection, kind, loop_param) }
}

/// @ingroup QkCircuit
/// Append a for loop over an explicit list of values to a circuit.
///
/// The body is executed once for every value in ``elements``, in order. An empty ``elements``
/// is valid, appending a loop whose body never executes.
///
/// If ``kind`` is ``QkLoopParamKind_Parameter``, ``loop_param`` names the parameter of ``body`` to
/// bind to the current value, matched by name and, for a vector element, index.
///
/// If ``kind`` is ``QkLoopParamKind_Variable``, the variable must be a ``Uint``-typed ``QkVar``
/// and ``body`` must declare exactly that variable as its single input variable.
///
/// This function takes ownership of ``body``, even on failure. The caller must not use or free
/// ``body`` afterwards. The ``elements`` array and ``loop_param`` are borrowed.
///
/// @param circuit A pointer to the circuit to append the loop to.
/// @param body A pointer to the circuit to use as the body of the loop.
/// @param qubits A pointer to an array of ``uint32_t`` qubit indices in ``circuit``, of length
///     ``qk_circuit_num_qubits(body)``, mapping the body's qubits onto ``circuit``'s qubits.
/// @param clbits A pointer to an array of ``uint32_t`` clbit indices in ``circuit``, of length
///     ``qk_circuit_num_clbits(body)``, mapping the body's clbits onto ``circuit``'s clbits. This
///     can be a null pointer if ``body`` has no clbits.
/// @param elements The values to iterate over.
/// @param kind The kind of loop variable, which selects the active member of ``loop_param``.
/// @param loop_param A pointer to the loop variable, or ``NULL`` if ``kind`` is
///     ``QkLoopParamKind_NoLoopParam``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_NullPointerError`` if ``elements.elements`` is null while ``elements.len`` > 0
/// * ``QkExitCode_AlignmentError`` indicates an invalid ``elements.elements``
/// * ``QkExitCode_InvalidLoopVariable`` indicates a ``QkVar`` that is not ``Uint``-typed
/// * ``QkExitCode_LoopVariableMismatch`` indicates a ``loop_param`` that does not match
///   ``body``'s input variable
/// * ``QkExitCode_ParameterError`` indicates a parameter that ``body`` does not use
/// * ``QkExitCode_CInputError`` indicates a parameter name that is not valid UTF-8
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and ``body`` have conflicting
///   parameter names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(2, 0);
///
/// QkCircuit *body = qk_circuit_new(2, 0);
/// uint32_t body_qubits[2] = {0, 1};
/// qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);
///
/// ptrdiff_t values[3] = {1, 3, 7};
/// QkLoopElements elements = {values, 3};
/// uint32_t qubits[2] = {0, 1};
/// qk_circuit_for_loop_elements(qc, body, qubits, NULL, elements, QkLoopParamKind_NoLoopParam,
///                              NULL);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``body`` is not a valid, non-null pointer to a
/// ``QkCircuit``, or if ``body`` is not owned by the caller.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, containing
/// valid qubit/clbit indices into ``circuit``. Behavior is undefined otherwise.
///
/// If not null, ``elements.elements`` must be an array of at least ``elements.len``
/// ``ptrdiff_t`` values.
///
/// Unless ``kind`` is ``QkLoopParamKind_NoLoopParam``, ``loop_param`` must be a valid, aligned
/// pointer whose member selected by ``kind`` is a valid, non-null pointer to a ``QkSymbolInfo``
/// with a null-terminated ``name``, or to a ``QkVar``, respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_for_loop_elements(
    circuit: *mut CircuitData,
    body: *mut CircuitData,
    qubits: *const u32,
    clbits: *const u32,
    elements: CLoopElements,
    kind: CLoopParamKind,
    loop_param: *const CLoopParamValue,
) -> ExitCode {
    // SAFETY: Per documentation, body is non-null, aligned, and owned by the caller.
    let body = unsafe { Box::from_raw(body) };

    // SAFETY: Per documentation, a non-null elements.elements is valid for elements.len reads.
    let elements = match unsafe { try_slice_from_ptr(elements.elements, elements.len) } {
        Ok(elements) => elements,
        Err(err) => return err.into(),
    };

    let collection = ForCollection::List(elements.to_vec());

    // SAFETY: Per documentation, the pointers are valid for their documented lengths and
    // the kind correctly discriminates the union.
    unsafe { append_for_loop(circuit, body, qubits, clbits, collection, kind, loop_param) }
}

/// A single case of a switch statement, as passed to ``qk_circuit_switch_bit``,
/// ``qk_circuit_switch_reg`` and ``qk_circuit_switch_expr`` constructors.
///
/// Set at least one label or ``is_default`` and a ``body`` before using it.
///
/// The entry only borrows the label arrays, so they must remain valid for the duration of the
/// call. The ownership of ``body`` is moved to the constructor.
#[repr(C)]
pub struct CSwitchCaseEntry {
    /// The labels that fit in a ``uint64_t``. The ``labels`` pointer can be null if
    /// ``num_labels`` is zero.
    labels: CSwitchCaseLabels,
    /// The labels that do not fit in a ``uint64_t``. The ``labels`` pointer can be null if
    /// ``num_labels`` is zero. A label that fits in a ``uint64_t`` is also accepted here.
    big_labels: CSwitchCaseBigLabels,
    /// Whether this case is also the default case.
    is_default: bool,
    /// The circuit to execute when this case is matched.
    body: *mut CircuitData,
}

/// @ingroup QkCircuit
/// Append a switch statement on a classical bit to a circuit.
///
/// This function takes ownership of the ``body`` of every entry in ``case_entries``, even on
/// failure. The label arrays of the entries are borrowed and are not freed.
///
/// All bodies must have the same number of qubits and clbits. These are the numbers of elements
/// read from ``qubits`` and ``clbits``. The bodies must be distinct from each other.
///
/// The labels and the order of the cases are not validated. The caller is responsible for
/// ensuring that no label appears twice, that every label can be represented by the target,
/// and that the default case, if any, is last.
///
/// @param circuit A pointer to the circuit to append the switch to.
/// @param case_entries A pointer to an array of ``num_cases`` ``QkSwitchCaseEntry`` elements,
///     one for each case, in order. Must not be null.
/// @param num_cases The number of cases. Must be at least one.
/// @param qubits A pointer to an array of qubit indices of ``circuit``, one per qubit of the
///     bodies. This can be a null pointer if the bodies have no qubits.
/// @param clbits A pointer to an array of clbit indices of ``circuit``, one per clbit of the
///     bodies. This can be a null pointer if the bodies have no clbits.
/// @param target_bit The index of the clbit of ``circuit`` to switch on.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_CInputError`` if ``num_cases`` is zero
/// * ``QkExitCode_NullPointerError`` or ``QkExitCode_AlignmentError`` if ``case_entries`` is
///   invalid
/// * ``QkExitCode_IndexError`` if ``target_bit`` is not a clbit of ``circuit``
/// * ``QkExitCode_MismatchedQubits`` if the bodies do not all have the same number of qubits and
///   clbits
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 1);
///
/// // case 0: X on qubit 0
/// QkCircuit *body0 = qk_circuit_new(1, 0);
/// qk_circuit_gate(body0, QkGate_X, (uint32_t[]){0}, NULL);
/// // case 1: H on qubit 0
/// QkCircuit *body1 = qk_circuit_new(1, 0);
/// qk_circuit_gate(body1, QkGate_H, (uint32_t[]){0}, NULL);
///
/// uint64_t zero[] = {0};
/// uint64_t one[] = {1};
/// QkSwitchCaseEntry cases[2] = {0};
/// cases[0].labels.labels = zero;
/// cases[0].labels.num_labels = 1;
/// cases[0].body = body0;
/// cases[1].labels.labels = one;
/// cases[1].labels.num_labels = 1;
/// cases[1].body = body1;
///
/// qk_circuit_switch_bit(qc, cases, 2, (uint32_t[]){0}, NULL, 0);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
///
/// ``case_entries`` must point to ``num_cases`` initialized entries. Every ``body`` must be a
/// valid, non-null pointer to a ``QkCircuit`` that is owned by the caller and distinct from every
/// other body. For each entry, ``labels.labels`` and ``big_labels.labels`` must be null or valid
/// for ``num_labels`` reads, and every ``QkBigUint`` must be valid. Behavior is undefined
/// otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, where ``body``
/// is any of the bodies, containing valid qubit/clbit indices into ``circuit``. Behavior is
/// undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_switch_bit(
    circuit: *mut CircuitData,
    case_entries: *const CSwitchCaseEntry,
    num_cases: usize,
    qubits: *const u32,
    clbits: *const u32,
    target_bit: u32,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    let Some(target_bit) = circuit.clbits().get(Clbit::from(target_bit)) else {
        // SAFETY: Per documentation, case_entries is valid for num_cases entries, and every body is
        // a valid, distinct allocation owned by the caller.
        return unsafe { drop_case_bodies(case_entries, num_cases) }
            .err()
            .unwrap_or(ExitCode::IndexError);
    };

    let switch_target = SwitchTarget::Bit(target_bit.clone());

    // SAFETY: Per documentation, the pointers satisfy the requirements of append_switch_case.
    unsafe {
        append_switch_case(
            circuit,
            switch_target,
            case_entries,
            num_cases,
            qubits,
            clbits,
        )
    }
}

/// @ingroup QkCircuit
/// Append a switch statement on a classical register to a circuit.
///
/// This function takes ownership of the ``body`` of every entry in ``case_entries``, even on
/// failure. The label arrays of the entries are borrowed and are not freed. ``target_reg``
/// is copied, so the caller keeps ownership of it.
///
/// All bodies must have the same number of qubits and clbits. These are the numbers of elements
/// read from ``qubits`` and ``clbits``. The bodies must be distinct from each other.
///
/// The labels and the order of the cases are not validated. The caller is responsible for
/// ensuring that no label appears twice, that every label can be represented by the target,
/// and that the default case, if any, is last.
///
/// @param circuit A pointer to the circuit to append the switch to.
/// @param case_entries A pointer to an array of ``num_cases`` ``QkSwitchCaseEntry`` elements,
///     one for each case, in order. Must not be null if ``num_cases`` is greater than zero.
/// @param num_cases The number of cases. Must be at least one.
/// @param qubits A pointer to an array of qubit indices of ``circuit``, one per qubit of the
///     bodies. This can be a null pointer if the bodies have no qubits.
/// @param clbits A pointer to an array of clbit indices of ``circuit``, one per clbit of the
///     bodies. This can be a null pointer if the bodies have no clbits.
/// @param target_reg A pointer to the classical register to switch on. It must be a register
///     of ``circuit``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_CInputError`` if ``num_cases`` is zero
/// * ``QkExitCode_NullPointerError`` or ``QkExitCode_AlignmentError`` if ``case_entries`` is
///   invalid
/// * ``QkExitCode_RegisterNotFound`` if ``target_reg`` is not a register of ``circuit``
/// * ``QkExitCode_MismatchedQubits`` if the bodies do not all have the same number of qubits and
///   clbits
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(1, 0);
/// QkClassicalRegister *cr = qk_classical_register_new(2, "cr");
/// qk_circuit_add_classical_register(qc, cr);
///
/// // case(1): X on qubit 0
/// QkCircuit *body = qk_circuit_new(1, 2);
/// qk_circuit_gate(body, QkGate_X, (uint32_t[]){0}, NULL);
///
/// QkSwitchCaseEntry cases[1] = {0};
/// cases[0].labels.labels = (uint64_t[]){1};
/// cases[0].labels.num_labels = 1;
/// cases[0].body = body;
///
/// qk_circuit_switch_reg(qc, cases, 1, (uint32_t[]){0}, (uint32_t[]){0, 1}, cr);
///
/// qk_classical_register_free(cr);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` or ``target_reg`` is not a valid, non-null pointer to a
/// ``QkCircuit`` or ``QkClassicalRegister``, respectively.
///
/// ``case_entries`` must point to ``num_cases`` initialized entries. Every ``body`` must be a
/// valid, non-null pointer to a ``QkCircuit`` that is owned by the caller and distinct from every
/// other body. For each entry, ``labels.labels`` and ``big_labels.labels`` must be null or valid
/// for ``num_labels`` reads, and every ``QkBigUint`` must be valid. Behavior is undefined
/// otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, where ``body``
/// is any of the bodies, containing valid qubit/clbit indices into ``circuit``. Behavior is
/// undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_switch_reg(
    circuit: *mut CircuitData,
    case_entries: *const CSwitchCaseEntry,
    num_cases: usize,
    qubits: *const u32,
    clbits: *const u32,
    target_reg: *const ClassicalRegister,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, target_reg is non-null and aligned.
    let target_reg = unsafe { &*target_reg };

    if !circuit.cregs().contains(target_reg) {
        // SAFETY: Per documentation, case_entries is valid for num_cases entries, and every body is
        // a valid, distinct allocation owned by the caller.
        return unsafe { drop_case_bodies(case_entries, num_cases) }
            .err()
            .unwrap_or(ExitCode::RegisterNotFound);
    }

    let switch_target = SwitchTarget::Register(target_reg.clone());

    // SAFETY: Per documentation, the pointers satisfy the requirements of append_switch_case.
    unsafe {
        append_switch_case(
            circuit,
            switch_target,
            case_entries,
            num_cases,
            qubits,
            clbits,
        )
    }
}

/// @ingroup QkCircuit
/// Append a switch statement on a classical expression to a circuit.
///
/// The switch matches the value of ``expr``, read as an unsigned integer, against the labels of
/// each case, and runs the body of the matching case. The expression must have the ``Bool`` or a
/// ``Uint`` type. Labels wider than 64 bits are passed through
/// ``QkSwitchCaseEntry.big_labels``.
///
/// This function takes ownership of ``expr`` and of the ``body`` of every entry in
/// ``case_entries``, even on failure.  The label arrays of the entries are borrowed and
/// are not freed.
///
/// All bodies must have the same number of qubits and clbits. These are the numbers of elements
/// read from ``qubits`` and ``clbits``. The bodies must be distinct from each other.
///
/// The labels and the order of the cases are not validated. The caller is responsible for
/// ensuring that no label appears twice, that every label can be represented by the type of
/// ``expr``, and that the default case, if any, is last.
///
/// @param circuit A pointer to the circuit to append the switch to.
/// @param case_entries A pointer to an array of ``num_cases`` ``QkSwitchCaseEntry`` elements,
///     one for each case, in order. Must not be null if ``num_cases`` is greater than zero.
/// @param num_cases The number of cases. Must be at least one.
/// @param qubits A pointer to an array of qubit indices of ``circuit``, one per qubit of the
///     bodies. This can be a null pointer if the bodies have no qubits.
/// @param clbits A pointer to an array of clbit indices of ``circuit``, one per clbit of the
///     bodies. This can be a null pointer if the bodies have no clbits.
/// @param expr A pointer to the ``QkExprNode`` to switch on. Any variables in it must belong to
///     ``circuit``.
///
/// @return An exit code.
/// * ``QkExitCode_Success`` upon successful append
/// * ``QkExitCode_CInputError`` if ``num_cases`` is zero
/// * ``QkExitCode_NullPointerError`` or ``QkExitCode_AlignmentError`` if ``case_entries`` is
///   invalid
/// * ``QkExitCode_IncompatibleTypes`` if ``expr`` does not have the ``Bool`` or a ``Uint`` type
/// * ``QkExitCode_MismatchedQubits`` if the bodies do not all have the same number of qubits and
///   clbits
/// * ``QkExitCode_ParameterNameConflict`` if ``circuit`` and a body have conflicting parameter
///   names
///
/// # Example
/// ```c
/// QkExprNode *expr = ...; // Assume an owned expression of Uint or Bool type
///
/// QkCircuit *qc = qk_circuit_new(1, 2);
///
/// // DEFAULT: Y on qubit 0
/// QkCircuit *body = qk_circuit_new(1, 2);
/// qk_circuit_gate(body, QkGate_Y, (uint32_t[]){0}, NULL);
///
/// QkSwitchCaseEntry cases[1] = {0};
/// cases[0].is_default = true;
/// cases[0].body = body;
///
/// qk_circuit_switch_expr(qc, cases, 1, (uint32_t[]){0}, (uint32_t[]){0, 1}, expr);
///
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``, or
/// if ``expr`` is not a valid, non-null pointer to a ``QkExprNode`` owned by the caller.
///
/// ``case_entries`` must point to ``num_cases`` initialized entries. Every ``body`` must be a
/// valid, non-null pointer to a ``QkCircuit`` that is owned by the caller and distinct from every
/// other body. For each entry, ``labels.labels`` and ``big_labels.labels`` must be null or valid
/// for ``num_labels`` reads, and every ``QkBigUint`` must be valid. Behavior is undefined
/// otherwise.
///
/// ``qubits`` and ``clbits`` must be arrays of ``uint32_t`` of length
/// ``qk_circuit_num_qubits(body)`` and ``qk_circuit_num_clbits(body)`` respectively, where ``body``
/// is any of the bodies, containing valid qubit/clbit indices into ``circuit``. Behavior is
/// undefined otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_switch_expr(
    circuit: *mut CircuitData,
    case_entries: *const CSwitchCaseEntry,
    num_cases: usize,
    qubits: *const u32,
    clbits: *const u32,
    expr: *mut Expr,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    // SAFETY: Per documentation, expr is non-null, aligned, and owned by the caller.
    let expr = unsafe { *Box::from_raw(expr) };

    if !matches!(expr.ty(), Type::Bool | Type::Uint(_)) {
        // SAFETY: Per documentation, case_entries is valid for num_cases entries, and every body is
        // a valid, distinct allocation owned by the caller.
        return unsafe { drop_case_bodies(case_entries, num_cases) }
            .err()
            .unwrap_or(ExitCode::IncompatibleTypes);
    }

    let switch_target = SwitchTarget::Expr(expr);

    // SAFETY: Per documentation, the pointers satisfy the requirements of append_switch_case.
    unsafe {
        append_switch_case(
            circuit,
            switch_target,
            case_entries,
            num_cases,
            qubits,
            clbits,
        )
    }
}

/// Drop the body of every case entry, for use on an error path before the bodies are taken.
///
/// Returns an error, without dropping anything, if ``entries`` is invalid.
///
/// # Safety
///
/// ``entries`` must point to ``num_entries`` initialized entries, unless ``num_entries`` is zero.
/// Every ``body`` must be a valid, non-null pointer to a ``CircuitData`` that is owned by the caller
/// and distinct from every other body, and it must not be used afterwards.
unsafe fn drop_case_bodies(
    entries: *const CSwitchCaseEntry,
    num_entries: usize,
) -> Result<(), ExitCode> {
    // SAFETY: Per the safety contract, entries is valid for num_entries reads.
    let case_entries = unsafe { try_slice_from_ptr(entries, num_entries)? };

    for entry in case_entries {
        // SAFETY: Per the safety contract, each body is a valid allocation that is uniquely owned,
        // so this takes ownership of it exactly once.
        drop(unsafe { Box::from_raw(entry.body) });
    }

    Ok(())
}

/// Append a switch instruction with the given target and cases to ``circuit``.
///
/// This takes ownership of every case body, even on failure, unless ``case_entries`` is invalid.
///
/// # Safety
///
/// ``circuit`` must be a valid, non-null pointer to a ``CircuitData``. ``case_entries`` must satisfy
/// the requirements of ``drop_case_bodies``, and in addition, the label arrays of each entry must
/// be null or valid for their ``num_labels`` reads and every ``CBigUint`` in them must be valid.
/// ``qubits`` and ``clbits`` must satisfy the requirements of ``append_control_flow``.
unsafe fn append_switch_case(
    circuit: *mut CircuitData,
    target: SwitchTarget,
    case_entries: *const CSwitchCaseEntry,
    num_cases: usize,
    qubits: *const u32,
    clbits: *const u32,
) -> ExitCode {
    let mut bodies = Vec::new();
    let mut label_spec = Vec::new();
    let mut cases = 0u32;

    // SAFETY: Per the safety contract, case_entries is valid for num_cases reads.
    let case_entries = match unsafe { try_slice_from_ptr(case_entries, num_cases) } {
        Ok(entries) => entries,
        Err(err) => return err.into(),
    };

    for entry in case_entries {
        // SAFETY: Per the safety contract, each body is a valid allocation that is uniquely owned.
        bodies.push(unsafe { *Box::from_raw(entry.body) });
        let labels = if !entry.labels.labels.is_null() {
            // SAFETY: Per the safety contract, a non-null labels pointer is valid for num_labels
            // reads.
            unsafe { std::slice::from_raw_parts(entry.labels.labels, entry.labels.num_labels) }
        } else {
            &[]
        };
        let big_labels = if !entry.big_labels.labels.is_null() {
            // SAFETY: Per the safety contract, a non-null big_labels pointer is valid for
            // num_labels reads.
            unsafe {
                std::slice::from_raw_parts(entry.big_labels.labels, entry.big_labels.num_labels)
            }
        } else {
            &[]
        };

        let mut label_specs = labels
            .iter()
            .map(|l| CaseSpecifier::Uint(BigUint::from(*l)))
            .chain(
                big_labels
                    .iter()
                    // SAFETY: Per the safety contract, every CBigUint is valid.
                    .map(|l| CaseSpecifier::Uint(unsafe { l.to_biguint() })),
            )
            .collect::<Vec<_>>();
        if entry.is_default {
            label_specs.push(CaseSpecifier::Default);
        }
        label_spec.push(label_specs);
        cases += 1;
    }

    let switch_case = ControlFlow::Switch {
        target,
        label_spec,
        cases,
    };

    // SAFETY: Per the safety contract, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };
    // SAFETY: Per the safety contract, qubits and clbits satisfy the requirements of
    // append_control_flow.
    unsafe { append_control_flow(circuit, switch_case, bodies, qubits, clbits) }
}

/// Append a for loop over ``collection`` to ``circuit``, with ``body`` as its body.
///
/// # Safety
///
/// The pointer arguments must satisfy the safety requirements of
/// ``qk_circuit_for_loop_range`` and ``qk_circuit_for_loop_elements``.
unsafe fn append_for_loop(
    circuit: *mut CircuitData,
    body: Box<CircuitData>,
    qubits: *const u32,
    clbits: *const u32,
    collection: ForCollection,
    kind: CLoopParamKind,
    loop_param: *const CLoopParamValue,
) -> ExitCode {
    // SAFETY: Per documentation, circuit is non-null and aligned.
    let circuit = unsafe { &mut *circuit };

    let loop_param = match kind {
        CLoopParamKind::NoLoopParam => None,
        CLoopParamKind::Parameter => {
            // SAFETY: Per documentation, loop_param is not null for this kind and its symbol pointer
            // is valid.
            let symbol_info = unsafe { &*(*loop_param).symbol };
            // SAFETY: Per documentation, the symbol's name is a valid, null-terminated C string.
            let Ok(param_name) = unsafe { CStr::from_ptr(symbol_info.name) }.to_str() else {
                return ExitCode::CInputError;
            };

            let fullname = match symbol_info.ty {
                CSymbolType::Standalone => param_name.to_string(),
                CSymbolType::Element => format!("{param_name}[{}]", symbol_info.index),
            };
            let Some(symbol) = body.parameter_by_name(&fullname) else {
                return ExitCode::ParameterError;
            };

            Some(LoopParam::Parameter(symbol.clone()))
        }
        CLoopParamKind::Variable => {
            // SAFETY: Per documentation, loop_param is not null for this kind and its variable pointer
            // is valid.
            let var = unsafe { &*(*loop_param).variable };
            if !matches!(var.ty(), Type::Uint(_)) {
                return ExitCode::InvalidLoopVariable;
            }

            Some(LoopParam::Variable(var.clone()))
        }
    };

    // If there is a loop variable, it must be the body's only input variable. Otherwise, the body
    // must have no input variables. Captured and declared variables are not restricted.
    if let Some(LoopParam::Variable(loop_var)) = &loop_param {
        if !body
            .vars_stretches_view()
            .iter_vars(VarType::Input)
            .eq([loop_var])
        {
            return ExitCode::LoopVariableMismatch;
        }
    } else if body.vars_stretches_view().num_vars(VarType::Input) > 0 {
        return ExitCode::LoopVariableMismatch;
    }

    let control_flow = ControlFlow::ForLoop {
        collection,
        loop_param,
    };

    // SAFETY: Per documentation, the pointers are non-null and aligned.
    unsafe { append_control_flow(circuit, control_flow, vec![*body], qubits, clbits) }
}

/// Appends a control-flow instruction with ``bodies`` as its blocks to ``circuit``.
///
/// Returns ``ExitCode::MismatchedQubits`` if the bodies differ in their numbers of qubits or clbits.
///
/// # Safety
///
/// Behavior is undefined if ``qubits`` and ``clbits`` are not arrays of ``u32`` of length
/// ``bodies[0].num_qubits()`` and ``bodies[0].num_clbits()`` respectively.
unsafe fn append_control_flow(
    circuit: &mut CircuitData,
    control_flow: ControlFlow,
    bodies: Vec<CircuitData>,
    qubits: *const u32,
    clbits: *const u32,
) -> ExitCode {
    if bodies.is_empty() {
        return ExitCode::CInputError;
    }

    let num_qubits = bodies[0].num_qubits();
    let num_clbits = bodies[0].num_clbits();

    if bodies
        .iter()
        .any(|body| body.num_qubits() != num_qubits || body.num_clbits() != num_clbits)
    {
        return ExitCode::MismatchedQubits;
    }

    // SAFETY: Per documentation, qubits is an array of num_qubits uint32_t elements.
    let qargs = unsafe { cast_to_bit_slice(qubits, num_qubits) };
    // SAFETY: Per documentation, clbits is an array of num_clbits uint32_t elements.
    let cargs = unsafe { cast_to_bit_slice(clbits, num_clbits) };

    let blocks = bodies
        .into_iter()
        .map(|body| circuit.add_block(body))
        .collect();
    let operation = PackedOperation::from(ControlFlowInstruction {
        control_flow,
        num_qubits: num_qubits as u32,
        num_clbits: num_clbits as u32,
    });

    let ret =
        circuit.push_packed_operation(operation, Some(Parameters::Blocks(blocks)), qargs, cargs);
    // The body's parameters may clash by name with the outer circuit's, so this can fail.
    match ret {
        Ok(()) => {}
        Err(CircuitDataError::ParameterTableError(ParameterTableError::NameConflict(_))) => {
            return ExitCode::ParameterNameConflict;
        }
        Err(_) => return ExitCode::ParameterError,
    }

    ExitCode::Success
}

/// The configuration options for the ``qk_circuit_draw`` function.
#[repr(C)]
pub struct CircuitDrawerConfig {
    /// If `true`, bundles classical registers into single wires.
    bundle_cregs: bool,
    /// If `true`, merges the bottom and top lines of adjacent wires.
    merge_wires: bool,
    /// Sets the line length for wrapping the rendered text. Use 0
    /// to auto-detect console width. Use `SIZE_MAX` to effectively skip
    /// wrapping altogether.
    fold: usize,
    /// Sets the number of characters to display for barrier labels. If
    /// this number is exceeded, the label is truncated at that number and
    /// '...' is appended. Use 0 to apply the default of 16 characters.
    barrier_label_len: usize,
    /// If `false`, removes unused wires from the circuit
    idle_wires: bool,
    /// If `true`, reverses the order of the qubit and classical bit wires. This is ignored when
    /// either wire-order field points to a non-empty array.
    reverse_bits: bool,
    /// An optional permutation of all qubit indices. This must point to an array with
    /// ``qk_circuit_num_qubits(circuit)`` entries. Set to NULL when unused.
    qubit_wire_order: *const u32,
    /// An optional permutation of all classical-bit indices. This must point to an array with
    /// ``qk_circuit_num_clbits(circuit)`` entries. Set to NULL when unused.
    clbit_wire_order: *const u32,
}

/// @ingroup QkCircuit
/// Draw the circuit as text.
///
/// @param circuit A pointer to the circuit to draw.
/// @param config A pointer to the ``QkCircuitDrawerConfig`` structure or NULL. If NULL,
///     the drawer will use these defaults:
///     * ``bundle_cregs = true``
///     * ``merge_wires = true``
///     * ``fold = 0``
///     * ``barrier_label_len = 16``
///     * ``idle_wires = true``
///     * ``reverse_bits = false``
///     * ``qubit_wire_order = NULL``
///     * ``clbit_wire_order = NULL``
///
/// @return A pointer to a null-terminated string containing the circuit representation, or NULL
///     if either wire order is invalid. You must use ``qk_str_free`` to release a non-NULL string
///     when done.
///
/// # Example
/// ```c
/// QkCircuit *circuit = qk_circuit_new(2, 1);
///
/// qk_circuit_gate(circuit, QkGate_H, (uint32_t[]){0}, NULL);
/// qk_circuit_gate(circuit, QkGate_CX, (uint32_t[]){0, 1}, NULL);
/// qk_circuit_measure(circuit, 0, 0);
/// qk_circuit_measure(circuit, 1, 0);
///
/// QkCircuitDrawerConfig config = {false, true, 0, 16, false, false, NULL, NULL};
///
/// char *circ_str = qk_circuit_draw(circuit, &config);
///
/// printf("%s", circ_str);
///
/// qk_str_free(circ_str);
/// qk_circuit_free(circuit);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``, or
/// if ``config`` is not NULL and a non-valid pointer to a ``QkCircuitDrawerConfig`` struct.
/// If ``qubit_wire_order`` or ``clbit_wire_order`` is non-NULL, it must be valid for reads of
/// ``qk_circuit_num_qubits(circuit)`` or ``qk_circuit_num_clbits(circuit)`` entries, respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_draw(
    circuit: *const CircuitData,
    config: *const CircuitDrawerConfig,
) -> *mut c_char {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    let (
        bundle_cregs,
        merge_wires,
        fold,
        barrier_label_len,
        idle_wires,
        reverse_bits,
        qubit_wire_order,
        clbit_wire_order,
    ) = if !config.is_null() {
        // SAFETY: Per documentation, the pointer is to a valid QkCircuitDrawerConfig struct.
        let config = unsafe { &*config };
        let qubit_wire_order = if config.qubit_wire_order.is_null() {
            None
        } else {
            // SAFETY: Per documentation, the pointer is valid for `num_qubits` reads.
            match unsafe { try_slice_from_ptr(config.qubit_wire_order, circuit.num_qubits()) } {
                Ok(order) => Some(order),
                Err(_) => return ptr::null_mut(),
            }
        };
        let clbit_wire_order = if config.clbit_wire_order.is_null() {
            None
        } else {
            // SAFETY: Per documentation, the pointer is valid for `num_clbits` reads.
            match unsafe { try_slice_from_ptr(config.clbit_wire_order, circuit.num_clbits()) } {
                Ok(order) => Some(order),
                Err(_) => return ptr::null_mut(),
            }
        };
        (
            config.bundle_cregs,
            config.merge_wires,
            if config.fold != 0 {
                Some(config.fold)
            } else {
                None
            },
            config.barrier_label_len,
            config.idle_wires,
            config.reverse_bits,
            qubit_wire_order,
            clbit_wire_order,
        )
    } else {
        (true, true, None, 0, true, false, None, None)
    };

    let qubit_wire_order: Option<Vec<usize>> =
        qubit_wire_order.map(|order| order.iter().map(|&idx| idx as usize).collect());
    let clbit_wire_order: Option<Vec<usize>> =
        clbit_wire_order.map(|order| order.iter().map(|&idx| idx as usize).collect());

    let Ok(circuit_str) = draw_circuit(
        circuit,
        bundle_cregs,
        merge_wires,
        fold,
        barrier_label_len,
        idle_wires,
        reverse_bits,
        qubit_wire_order.as_deref(),
        clbit_wire_order.as_deref(),
    ) else {
        return ptr::null_mut();
    };

    util::cstring_from_utf8_lossy(circuit_str).into_raw()
}

/// @ingroup QkCircuit
/// Convert a given circuit to a DAG.
///
/// The new DAG is copied from the circuit; the original ``circuit`` reference is still owned by the
/// caller and still required to be freed with `qk_circuit_free`.  You must free the returned DAG
/// with ``qk_dag_free`` when done with it.
///
/// @param circuit A pointer to the circuit from which to create the DAG.
///
/// @return A pointer to the new DAG.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkQuantumRegister *qr = qk_quantum_register_new(3, "qr");
/// qk_circuit_add_quantum_register(qc, qr);
/// qk_quantum_register_free(qr);
///
/// QkDag *dag = qk_circuit_to_dag(qc);
///
/// qk_dag_free(dag);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_to_dag(circuit: *const CircuitData) -> *mut DAGCircuit {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let circuit = unsafe { &*circuit };

    let dag = DAGCircuit::from_circuit_data(circuit, true, None, None)
        .expect("Error occurred while converting CircuitData to DAGCircuit");

    Box::into_raw(Box::new(dag))
}

/// @ingroup QkCircuit
///
/// The mode to copy the classical variables, for operations that create a new
/// circuit based on an existing one.
#[repr(u8)]
pub enum CVarsMode {
    /// Each variable has the same type it had in the input.
    Alike = 0,
    /// Each variable becomes a "capture".
    Captures = 1,
    /// Do not copy the variable data.
    Drop = 2,
}

impl From<CVarsMode> for VarsMode {
    fn from(value: CVarsMode) -> Self {
        match value {
            CVarsMode::Alike => VarsMode::Alike,
            CVarsMode::Captures => VarsMode::Captures,
            CVarsMode::Drop => VarsMode::Drop,
        }
    }
}

/// @ingroup QkCircuit
///
/// The mode to use to copy blocks in control-flow instructions, for operations that
/// create a new circuit based on an existing one.
#[repr(u8)]
pub enum CBlocksMode {
    /// Drop the blocks.
    Drop = 0,
    /// Keep the blocks.
    Keep = 1,
}

impl From<CBlocksMode> for BlocksMode {
    fn from(value: CBlocksMode) -> Self {
        match value {
            CBlocksMode::Drop => BlocksMode::Drop,
            CBlocksMode::Keep => BlocksMode::Keep,
        }
    }
}

/// @ingroup QkCircuit
///
/// The scope of a classical variable within a circuit.
#[repr(u8)]
pub enum CVarScope {
    /// An unknown variable scope. A valid stored variable will never have this scope.
    /// ``qk_circuit_var_scope`` may return it as an error marker.
    Unknown = 0,
    /// An input variable, whose value is provided when the circuit is run.
    Input = 1,
    /// A variable captured from an enclosing scope.
    Capture = 2,
    /// A variable declared locally within the circuit.
    Declare = 3,
}

impl TryFrom<CVarScope> for VarType {
    type Error = CVarScope;
    fn try_from(value: CVarScope) -> Result<Self, Self::Error> {
        match value {
            CVarScope::Input => Ok(VarType::Input),
            CVarScope::Capture => Ok(VarType::Capture),
            CVarScope::Declare => Ok(VarType::Declare),
            CVarScope::Unknown => Err(value),
        }
    }
}

/// @ingroup QkCircuit
///
/// The scope of a stretch within a circuit.
#[repr(u8)]
pub enum CStretchScope {
    /// An unknown stretch scope. A valid stored variable will never have this scope.
    /// ``qk_circuit_stretch_scope`` may return it as an error marker.
    Unknown = 0,
    /// A stretch captured from an enclosing scope.
    Capture = 1,
    /// A stretch declared locally within the circuit.
    Declare = 2,
}

impl TryFrom<CStretchScope> for StretchType {
    type Error = CStretchScope;
    fn try_from(value: CStretchScope) -> Result<Self, Self::Error> {
        match value {
            CStretchScope::Capture => Ok(StretchType::Capture),
            CStretchScope::Declare => Ok(StretchType::Declare),
            CStretchScope::Unknown => Err(value),
        }
    }
}

/// @ingroup QkCircuit
/// Add a classical variable to the circuit.
///
/// The circuit stores its own copy of ``var``, so the caller keeps ownership of ``var``.
///
/// @param circuit A pointer to the circuit. It must be a standalone variable, i.e.
///     not one wrapping a classical bit or register.
/// @param var A pointer to the variable to add.
/// @param scope The scope of the variable within the circuit. ``QkVarScope_Unknown`` is not a valid
///     value for this function.
/// @param out_var_idx An output parameter that will be set to the index of the added variable
///     on success, or ``NULL`` if the index is not needed.
///
/// @return An exit code. Failures include:
/// * `QkExitCode_CInputError` if ``scope`` is `QkVarScope_Unknown`
/// * `QkExitCode_DuplicateIdentifier` if ``var`` is already in the circuit
/// * `QkExitCode_NameConflict` if another variable or stretch has the same name
/// * `QkExitCode_IncompatibleVarScope` if input and captured variables or stretches would be mixed
/// * `QkExitCode_InvalidVarKind` if ``var`` is not a standalone variable
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkExprTypeInfo ty = {QkExprType_Bool, 0};
/// QkVar *var = qk_var_new("a", ty);
/// qk_circuit_add_var(qc, var, QkVarScope_Declare, NULL);
/// qk_var_free(var);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a `QkCircuit`,
/// ``var`` is not a valid, non-null pointer to a `QkVar`, ``scope`` is not a valid
/// `QkVarScope`, or ``out_var_idx`` is neither ``NULL`` nor a valid pointer to a ``uint32_t``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_add_var(
    circuit: *mut CircuitData,
    var: *const expr::Var,
    scope: CVarScope,
    out_var_idx: *mut u32,
) -> ExitCode {
    // SAFETY: Per documentation, the pointers are valid.
    let circuit = unsafe { &mut *circuit };
    let var = unsafe { &*var };
    let Ok(scope) = VarType::try_from(scope) else {
        return ExitCode::CInputError;
    };

    match circuit.add_var(var.clone(), scope) {
        Ok(var_idx) => {
            if !out_var_idx.is_null() {
                // SAFETY: Per documentation, a non-null `out_var_idx` is valid for writes.
                unsafe { out_var_idx.write(u32::from(var_idx)) };
            }
            ExitCode::Success
        }
        Err(CircuitDataError::VarStretchContainerError(err)) => err.into(),
        Err(_) => ExitCode::CircuitError,
    }
}

/// @ingroup QkCircuit
/// Add a stretch to the circuit.
///
/// The circuit stores its own copy of ``stretch``, so the caller keeps ownership of ``stretch``.
///
/// @param circuit A pointer to the circuit.
/// @param stretch A pointer to the stretch to add.
/// @param scope The scope of the stretch within the circuit. ``QkStretchScope_Unknown`` is not a valid
///     value for this function.
/// @param out_stretch_idx An output parameter that will be set to the index of the added
///     stretch on success, or ``NULL`` if the index is not needed.
///
/// @return An exit code. Failures include:
/// * `QkExitCode_DuplicateIdentifier` if ``stretch`` is already in the circuit
/// * `QkExitCode_NameConflict` if another variable or stretch has the same name
/// * `QkExitCode_IncompatibleVarScope` if ``scope`` is `QkStretchScope_Capture` and the circuit
///   has input variables
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(0, 0);
/// QkStretch *stretch = qk_stretch_new("s");
/// qk_circuit_add_stretch(qc, stretch, QkStretchScope_Declare, NULL);
/// qk_stretch_free(stretch);
/// qk_circuit_free(qc);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a `QkCircuit`,
/// ``stretch`` is not a valid, non-null pointer to a `QkStretch`, ``scope`` is not a
/// valid `QkStretchScope`, or ``out_stretch_idx`` is neither ``NULL`` nor a valid pointer to a
/// ``uint32_t``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_add_stretch(
    circuit: *mut CircuitData,
    stretch: *const expr::Stretch,
    scope: CStretchScope,
    out_stretch_idx: *mut u32,
) -> ExitCode {
    // SAFETY: Per documentation, the pointers are valid.
    let circuit = unsafe { &mut *circuit };
    let stretch = unsafe { &*stretch };
    let Ok(scope) = StretchType::try_from(scope) else {
        return ExitCode::CInputError;
    };

    match circuit.add_stretch(stretch.clone(), scope) {
        Ok(stretch_idx) => {
            if !out_stretch_idx.is_null() {
                // SAFETY: Per documentation, a non-null `out_stretch_idx` is valid for writes.
                unsafe { out_stretch_idx.write(u32::from(stretch_idx)) };
            }
            ExitCode::Success
        }
        Err(CircuitDataError::VarStretchContainerError(err)) => err.into(),
        Err(_) => ExitCode::CircuitError,
    }
}

/// @ingroup QkCircuit
/// Return a copy of self with the same structure but empty.
///
/// That structure includes:
/// * global phase
/// * all the qubits and clbits, including the registers.
///
/// @param circuit A pointer to the circuit to copy.
/// @param vars_mode The mode for handling classical variables.
/// @param blocks_mode The mode for handling blocks.
///
/// @return The pointer to the copied circuit.
///
/// # Example
/// ```c
/// QkCircuit *qc = qk_circuit_new(10, 10);
/// for (int i = 0; i < 10; i++) {
///     qk_circuit_measure(qc, i, i);
///     uint32_t qubits[1] = {i};
///     qk_circuit_gate(qc, QkGate_H, qubits, NULL);
/// }
///
/// // As the circuit does not contain any control-flow instructions,
/// // vars_mode and blocks_mode do not have any effect.
/// QkCircuit *copy = qk_circuit_copy_empty_like(qc, QkVarsMode_Alike, QkBlocksMode_Drop);
///
/// size_t num_copy_instructions = qk_circuit_num_instructions(copy); // 0
///
/// // do something with the copy
///
/// qk_circuit_free(qc);
/// qk_circuit_free(copy);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_copy_empty_like(
    circuit: *const CircuitData,
    vars_mode: CVarsMode,
    blocks_mode: CBlocksMode,
) -> *mut CircuitData {
    // SAFETY: Per documentation, the pointer is to valid data.
    let circuit = unsafe { &*circuit };
    let vars_mode = vars_mode.into();
    let blocks_mode = blocks_mode.into();

    let copied_circuit = circuit
        .copy_empty_like(vars_mode, blocks_mode)
        .expect("should be infallible");

    Box::into_raw(Box::new(copied_circuit))
}

/// @ingroup QkCircuit
/// Estimate the fidelity of a physical circuit.
///
/// This function will compute the product of the error rates for each
/// gate in the circuit to estimate the fidelity of the circuit. This method is not
/// intended to compute a realistic simulation of the fidelity of execution on real hardware. It is
/// designed to provide an estimate of how the transpiler would work with the fidelity for various
/// heuristics in its operation. It is typically only useful for comparing different compilation
/// outputs against each other to estimate which one would produce a better quality execution on
/// hardware.
///
/// @param circuit A pointer to the circuit to estimate the fidelity of.
/// @param target A pointer to the target that the circuit will be executed on. This is
///     used to get the error rates for the instructions in the circuit.
///
/// @return The computed fidelity of the circuit. This will return NaN if the circuit is not
///     physical, meaning there are instructions in `circuit` not supported by `target`.
///
/// # Safety
///
/// Behavior is undefined if `circuit` and `target` are not a valid, non-null pointer to a
/// `QkCircuit` and `QkTarget` respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_estimate_fidelity(
    circuit: *const CircuitData,
    target: *const Target,
) -> f64 {
    // SAFETY: Per documentation, the pointer is to valid data.
    let circuit = unsafe { &*circuit };
    // SAFETY: Per documentation, the pointer is to valid data.
    let target = unsafe { &*target };
    estimate_fidelity(circuit, target).unwrap_or(f64::NAN)
}

/// @ingroup QkCircuit
/// Get a control flow instruction from a circuit at the specified index.
///
/// This function returns a pointer to an opaque ``QkControlFlowInstruction`` struct, which holds
/// information about a control flow instruction at the specified index. The instruction at
/// ``inst_idx`` must be a control flow instruction (e.g. IfElse, ForLoop etc.).
///
/// @param circuit A pointer to the circuit containing the control flow instruction.
/// @param inst_idx The index of the instruction in the circuit's instruction list.
/// @param parent_cf A pointer to the enclosing control flow instruction, or ``NULL`` if this
/// instruction is at the top level of the circuit. This is used to compute the correct qubit
/// and clbit mappings relative to the top-level circuit.
///
/// @return A pointer to a newly allocated ``QkControlFlowInstruction`` object.
///
/// # Example
/// ```c
/// QkCircuit *circuit = ...; // Assume circuit contains a control flow instruction at index 0
/// QkControlFlowInstruction *cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
/// QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
/// qk_control_flow_instruction_free(cf_inst);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``circuit`` is not a valid pointer to a ``QkCircuit`` object,
/// or if ``inst_idx`` is not a valid index within the circuit's instruction list, or if the
/// instruction at ``inst_idx`` is not a control flow instruction. If ``parent_cf`` is not null,
/// it must be a valid pointer to a ``QkControlFlowInstruction``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_get_control_flow_instruction(
    circuit: *const CircuitData,
    inst_idx: usize,
    parent_cf: *const CControlFlowInstruction,
) -> *mut CControlFlowInstruction {
    // SAFETY: Per documentation, circuit is a valid pointer to a QkCircuit object.
    let circuit = unsafe { &*circuit };

    let inst = &circuit.data()[inst_idx];

    // Mapping is done already here, since we need the circuit context
    let (qubit_map, clbit_map) = if parent_cf.is_null() {
        (
            // No enclosing block, use the trivial mapping
            circuit
                .get_qargs(inst.qubits)
                .iter()
                .map(|q| q.index() as u32)
                .collect(),
            circuit
                .get_cargs(inst.clbits)
                .iter()
                .map(|c| c.index() as u32)
                .collect(),
        )
    } else {
        // SAFETY: Per documentation, parent_cf is a valid pointer to a QkControlFlowInstruction.
        let parent_cf = unsafe { &*parent_cf };
        (
            circuit
                .get_qargs(inst.qubits)
                .iter()
                .map(|q| parent_cf.qubit_map[q.index()])
                .collect(),
            circuit
                .get_cargs(inst.clbits)
                .iter()
                .map(|c| parent_cf.clbit_map[c.index()])
                .collect(),
        )
    };

    // Per documentation, we assume that this is a control flow instruction
    Box::into_raw(Box::new(CControlFlowInstruction::new(
        circuit, inst_idx, qubit_map, clbit_map,
    )))
}

/// @ingroup QkCircuit
/// Free a `QkControlFlowInstruction` object.
///
/// @param cf_inst A pointer to the control flow instruction to free.
///
/// # Example
/// ```c
/// QkCircuit *circuit = ...; // Assume circuit contains a control flow instruction at index 0
/// QkControlFlowInstruction *cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
/// qk_control_flow_instruction_free(cf_inst);
/// ```
///
/// # Safety
///
/// Behavior is undefined if ``cf_inst`` is not either null or a valid pointer that was
/// returned by ``qk_circuit_get_control_flow_instruction``, or if this function is called
/// more than once on the same pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_control_flow_instruction_free(cf_inst: *mut CControlFlowInstruction) {
    if !cf_inst.is_null() {
        // SAFETY: per documentation, `cf_inst` is an owned pointer that was returned by
        // `qk_circuit_get_control_flow_instruction`.
        unsafe { drop(Box::from_raw(cf_inst)) };
    }
}

/// @ingroup QkCircuit
/// Adds a `QkCustomOp` into the circuit. Consuming the instance in the process.
///
/// The addition of this `QkCustomOp` depends on its validity and can be rejected.
/// If the operation's vtable points to a null pointer due to any errors during construction,
/// or invalid input being received by ``qk_custom_operation_vtable_new``, the operation will be
/// rejected and an `ExitCode` will be returned due to an unexpected null pointer.
///
/// @param circuit A pointer to the circuit object.
/// @param operation The `QkCustomOp` object.
/// @param qubits The pointer to the array of ``uint32_t`` qubit indices to add the operation on. This
///     can be a null pointer if there are no qubits for ``operation`` (e.g. ``QkGate_GlobalPhase``).
/// @param clbits The pointer to the array of ``uint32_t`` qubit indices to add the operation on. This
///     can be a null pointer if there are no qubits for ``operation`` (e.g. ``QkGate_GlobalPhase``).
/// @param params The pointer to the array of ``QkParam`` values to use for the operation parameters.
///     This can be a null pointer if there are no parameters for ``operation`` (e.g. ``QkGate_H``).
///
/// @return an ExitCode.
///
/// # Safety
///
/// The ``qubits``, ``clbits``, and ``params`` types are expected to be a pointer to an
/// array of ``uint32_t`` (for ``qubits``, ``clbits``) or  ``QkParam`` (for ``params``)
/// where the length is matching the expectations for the standard operation. If the array is
/// insufficiently long the behavior of this function is undefined as this will read
/// outside the bounds of the array. It can be a null pointer if there are no qubits
/// or params for a given operation.
///
/// Behavior is undefined if ``circuit`` is not a valid, non-null pointer to a ``QkCircuit``.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qk_circuit_custom_operation(
    circuit: *mut CircuitData,
    operation: *mut BoxedCustomOperation,
    qubits: *const u32,
    clbits: *const u32,
    params: *mut *mut Param,
) -> ExitCode {
    // SAFETY: This pointer is non-null and aligned.
    let boxed: Box<BoxedCustomOperation> = unsafe { Box::from_raw(operation) };
    let op: PackedOperation = boxed.into();

    let circ = unsafe { &mut *circuit };

    // SAFETY: The pointer is either null or non-null and alligned.
    let qargs = unsafe { cast_to_bit_slice(qubits, op.num_qubits() as usize) };
    // SAFETY: The pointer is either null or non-null and alligned.
    let cargs = unsafe { cast_to_bit_slice(clbits, op.num_clbits() as usize) };

    // SAFETY: The pointer is either null or non-null and alligned.
    let params = unsafe { ptr_to_params_owned(params, op.num_params() as usize) };

    let ret = circ.push_packed_operation(op, params, qargs, cargs);
    match ret {
        Ok(()) => ExitCode::Success,
        Err(CircuitDataError::ParameterTableError(ParameterTableError::NameConflict(_))) => {
            ExitCode::ParameterNameConflict
        }
        Err(_) => ExitCode::ParameterError,
    }
}

/// Casts a pointer of u32s to a slace of circuit bits.
pub(crate) unsafe fn cast_to_bit_slice<'a, T: From<u32> + AnyBitPattern>(
    bits: *const u32,
    len: usize,
) -> &'a [T] {
    let bits = if !bits.is_null() {
        unsafe { std::slice::from_raw_parts(bits, len) }
    } else {
        Default::default()
    };
    bytemuck::cast_slice(bits)
}

/// Clones a list of parameters from a raw pointer to a [`Param`] array.
pub(crate) unsafe fn ptr_to_params_owned<B>(
    params: *mut *mut Param,
    len: usize,
) -> Option<Parameters<B>> {
    if params.is_null() || len == 0 {
        None
    } else {
        let params = unsafe { std::slice::from_raw_parts(params, len) };
        Some(Parameters::Params(
            params
                .iter()
                .map(|param| unsafe { &**param }.clone())
                .collect(),
        ))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::classical_expr::qk_biguint_clear;
    use crate::control_flow::CSymbolInfo;
    use qiskit_circuit::parameter::parameter_expression::ParameterExpression;
    use qiskit_circuit::parameter::symbol_expr::Symbol;
    use qiskit_circuit::{
        bit::{ClassicalRegister, QuantumRegister, ShareableClbit, ShareableQubit},
        circuit_data::CircuitData,
        classical::expr::{Value, Var},
        duration::Duration,
        operations::Param,
    };
    use std::mem::MaybeUninit;
    use std::sync::Arc;

    #[test]
    fn test_register_circuit_bits() {
        let qubits = vec![ShareableQubit::new_anonymous()];
        let clbits = vec![ShareableClbit::new_anonymous()];
        let mut circuit = CircuitData::new(Some(qubits), Some(clbits), Param::Float(0.0)).unwrap();

        let qr1 = QuantumRegister::new_owning("QR1", 2);
        let _ = circuit.add_qubit(qr1.get(0).unwrap(), false);

        let mut out_bits = vec![MaybeUninit::<u32>::uninit(), MaybeUninit::<u32>::uninit()];
        unsafe {
            qk_quantum_register_circuit_bits(&qr1, &circuit, out_bits.as_mut_ptr() as *mut u32)
        };
        let out_bits = unsafe {
            out_bits
                .into_iter()
                .map(|b| b.assume_init())
                .collect::<Vec<u32>>()
        };

        assert_eq!(out_bits[0], 1); // Bit was explicitly added to the circuit
        assert_eq!(out_bits[1], u32::MAX); // Bit was not added to the circuit

        let cr1 = ClassicalRegister::new_owning("CR1", 2);
        let _ = circuit.add_clbit(cr1.get(1).unwrap(), false);

        let mut out_bits = vec![MaybeUninit::<u32>::uninit(), MaybeUninit::<u32>::uninit()];
        unsafe {
            qk_classical_register_circuit_bits(&cr1, &circuit, out_bits.as_mut_ptr() as *mut u32)
        };
        let out_bits = unsafe {
            out_bits
                .into_iter()
                .map(|b| b.assume_init())
                .collect::<Vec<u32>>()
        };

        assert_eq!(out_bits[1], 1); // Bit was explicitly added to the circuit
        assert_eq!(out_bits[0], u32::MAX); // Bit was not added to the circuit
    }

    #[test]
    fn test_free_control_flow_instruction_null() {
        // A null pointer must be a no-op, not undefined behavior.
        unsafe { qk_control_flow_instruction_free(std::ptr::null_mut()) };
    }

    // Goes through `append_control_flow`, so this also covers the unsafe code it shares with other
    // control-flow constructors.
    #[test]
    fn test_box_duration_expr() {
        let circuit = qk_circuit_new(1, 0);
        let body = qk_circuit_new(1, 0);
        let qubits = [0_u32];
        let duration = Box::into_raw(Box::new(Expr::Value(Value::Duration(Duration::ns(100.0)))));

        let exit_code = unsafe {
            qk_circuit_box_duration_expr(circuit, body, qubits.as_ptr(), ptr::null(), duration)
        };
        assert_eq!(exit_code, ExitCode::Success);

        unsafe {
            qk_circuit_free(circuit);
        }
    }

    // Covers the unsafe code of `append_for_loop` for a loop parameter.
    #[test]
    fn test_circuit_for_loop_range() {
        let mut circuit = CircuitData::with_capacity(3, 0, 0, Param::Float(0.0)).unwrap();
        let name = c"i";
        let symbol = CSymbolInfo {
            ty: CSymbolType::Standalone,
            name: name.as_ptr().cast_mut(),
            index: 0,
        };

        let param = Param::ParameterExpression(Arc::new(ParameterExpression::from_symbol(
            Symbol::standalone("i".to_owned(), None),
        )));

        let mut body = CircuitData::with_capacity(2, 0, 2, Param::Float(0.0)).unwrap();
        body.push_standard_gate(StandardGate::RX, &[param], &[Qubit(0)])
            .unwrap();
        body.push_standard_gate(StandardGate::CX, &[], &[Qubit(0), Qubit(1)])
            .unwrap();

        let qubits = [2_u32, 0];
        let exit_code = unsafe {
            qk_circuit_for_loop_range(
                &mut circuit,
                Box::into_raw(Box::new(body)),
                qubits.as_ptr(),
                ptr::null(),
                CLoopRange {
                    start: 0,
                    stop: 5,
                    step: 1,
                },
                CLoopParamKind::Parameter,
                &CLoopParamValue { symbol: &symbol },
            )
        };
        assert_eq!(exit_code, ExitCode::Success);
    }

    // Covers the elements array and the unsafe code of `append_for_loop` for a loop variable.
    #[test]
    fn test_circuit_for_loop_elements() {
        let mut circuit = CircuitData::with_capacity(3, 0, 0, Param::Float(0.0)).unwrap();
        let var = Var::Standalone {
            uuid: 1,
            name: "v".to_owned(),
            ty: Type::Uint(8),
        };

        let mut body = CircuitData::with_capacity(2, 0, 1, Param::Float(0.0)).unwrap();
        body.push_standard_gate(StandardGate::Y, &[], &[Qubit(0)])
            .unwrap();
        body.add_var(var.clone(), VarType::Input).unwrap();

        let qubits = [2_u32, 0];
        let values = [1_isize, 3, 7];
        let elements = CLoopElements {
            elements: values.as_ptr(),
            len: values.len(),
        };
        let exit_code = unsafe {
            qk_circuit_for_loop_elements(
                &mut circuit,
                Box::into_raw(Box::new(body)),
                qubits.as_ptr(),
                ptr::null(),
                elements,
                CLoopParamKind::Variable,
                &CLoopParamValue { variable: &var },
            )
        };
        assert_eq!(exit_code, ExitCode::Success);
    }

    #[test]
    fn unitary_must_not_overwrite_from_safe_input() {
        fn case(matrix_qubits: u32, instr_qubits: u32) -> Result<(), ()> {
            let mut qc = CircuitData::with_capacity(5, 0, 1, Param::Float(0.0)).unwrap();
            // The safety guarantees are based on `instr_qubits`, so writes must not exceed this.
            let valid_size = 1usize << (2 * instr_qubits);
            let qubits = (0..instr_qubits).map(Qubit).collect::<Vec<_>>();
            let qubits = qc.add_qargs(&qubits);
            let array = match matrix_qubits {
                1 => ArrayType::OneQ(Matrix2::identity()),
                2 => ArrayType::TwoQ(Matrix4::identity()),
                n => ArrayType::NDArray(Array2::eye(n as usize)),
            };
            // If we change the safe interfaces to make the mismatched array/qubits impossible to
            // represent in a circuit (without `unsafe`), then the test can be removed as it is
            // trivially satisfied.
            qc.push(PackedInstruction {
                op: UnitaryGate { array }.into(),
                qubits,
                clbits: Default::default(),
                params: None,
                label: None,
                #[cfg(feature = "cache_pygates")]
                py_op: Default::default(),
            })
            .unwrap();

            // In order for the test not to invoke UB, we need to ensure the pointer we use is
            // aligned the same as `Complex64`.  Miri will (correctly) complain if not.
            #[repr(align(8))]
            #[repr(C)]
            #[derive(Copy, Clone, PartialEq, Eq)]
            struct AlignedU8(u8);
            // Any byte that doesn't appear in 1.0, 0.0, or the implementation-detail poison.
            const SENTINEL: AlignedU8 = AlignedU8(0b1010_1010);
            let mut buf = vec![SENTINEL; 16 * 4096];
            unsafe { qk_circuit_inst_unitary(&qc, 0, buf.as_mut_ptr().cast()) };
            if buf[16 * valid_size..].iter().all(|&v| v == SENTINEL) {
                Ok(())
            } else {
                Err(())
            }
        }

        let failures = (0..4)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .filter(|&(i, j)| case(i, j).is_err())
            .collect::<Vec<_>>();
        assert_eq!(failures, vec![], "no case should overwrite the vector")
    }

    #[test]
    fn test_circuit_while_loop_bit() {
        let mut circuit = CircuitData::with_capacity(1, 1, 0, Param::Float(0.0)).unwrap();
        let body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let qubits = [0_u32];

        let exit_code = unsafe {
            qk_circuit_while_loop_bit(
                &mut circuit,
                Box::into_raw(Box::new(body)),
                qubits.as_ptr(),
                ptr::null(),
                0,
                true,
            )
        };
        assert_eq!(exit_code, ExitCode::Success);
    }

    #[test]
    fn test_circuit_while_loop_reg_biguint() {
        let mut circuit = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let qubits = [0_u32];
        let creg = ClassicalRegister::new_owning("my_reg", 2);
        circuit.add_creg(creg.clone(), true).unwrap();
        let mut value = CBigUint::from_biguint(&BigUint::from(3u32));
        let exit_code = unsafe {
            qk_circuit_while_loop_reg_biguint(
                &mut circuit,
                Box::into_raw(Box::new(body)),
                qubits.as_ptr(),
                ptr::null(),
                &creg,
                &value,
            )
        };
        assert_eq!(exit_code, ExitCode::Success);

        unsafe {
            qk_biguint_clear(&mut value);
        }
    }

    #[test]
    fn test_circuit_while_loop_expr() {
        let mut circuit = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let qubits = [0_u32];
        let expr = Expr::Value(Value::Uint {
            raw: BigUint::from(1u32),
            ty: Type::Bool,
        });

        let expr = Box::into_raw(Box::new(expr));
        let exit_code = unsafe {
            qk_circuit_while_loop_expr(
                &mut circuit,
                Box::into_raw(Box::new(body)),
                qubits.as_ptr(),
                ptr::null(),
                expr,
            )
        };
        assert_eq!(exit_code, ExitCode::Success);
    }

    #[test]
    fn test_circuit_if_else_bit() {
        let mut circuit = CircuitData::with_capacity(1, 1, 0, Param::Float(0.0)).unwrap();
        let true_body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let qubits = [0_u32];

        let exit_code = unsafe {
            qk_circuit_if_else_bit(
                &mut circuit,
                Box::into_raw(Box::new(true_body)),
                ptr::null_mut(),
                qubits.as_ptr(),
                ptr::null(),
                0,
                true,
            )
        };
        assert_eq!(exit_code, ExitCode::Success);
    }

    #[test]
    fn test_circuit_if_else_reg_biguint() {
        let mut circuit = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let true_body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let false_body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let qubits = [0_u32];
        let creg = ClassicalRegister::new_owning("my_reg", 2);
        circuit.add_creg(creg.clone(), true).unwrap();
        let mut value = CBigUint::from_biguint(&BigUint::from(3u32));
        let exit_code = unsafe {
            qk_circuit_if_else_reg_biguint(
                &mut circuit,
                Box::into_raw(Box::new(true_body)),
                Box::into_raw(Box::new(false_body)),
                qubits.as_ptr(),
                ptr::null(),
                &creg,
                &value,
            )
        };
        assert_eq!(exit_code, ExitCode::Success);

        unsafe {
            qk_biguint_clear(&mut value);
        }
    }

    #[test]
    fn test_circuit_if_else_expr() {
        let mut circuit = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let true_body = CircuitData::with_capacity(1, 0, 0, Param::Float(0.0)).unwrap();
        let qubits = [0_u32];
        let expr = Expr::Value(Value::Uint {
            raw: BigUint::from(1u32),
            ty: Type::Bool,
        });

        let expr = Box::into_raw(Box::new(expr));
        let exit_code = unsafe {
            qk_circuit_if_else_expr(
                &mut circuit,
                Box::into_raw(Box::new(true_body)),
                ptr::null_mut(),
                qubits.as_ptr(),
                ptr::null(),
                expr,
            )
        };
        assert_eq!(exit_code, ExitCode::Success);
    }
}
