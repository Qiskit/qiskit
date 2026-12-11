// This code is part of Qiskit.
//
// (C) Copyright IBM 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! A whole computation: the dataflow graphs it is made of, and the entry point a caller reaches it
//! through.

mod program_function;
mod quantum_program;
mod resolve;

pub use program_function::{
    FunctionError, FunctionEvalError, InstructionId, InstructionIdType, InstructionRef,
    InstructionRole, InstructionView, MAX_NDIM, ProgramFunction, Signature, Slot, Value,
};
pub use quantum_program::{
    FunctionId, FunctionIdType, ProgramError, ProgramEvalError, QuantumProgram,
};
pub use resolve::{ResolveError, resolve};
