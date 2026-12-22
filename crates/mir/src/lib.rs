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

//! Qiskit middle-end intermediate representation (MIR) for fault-tolerant quantum programs.
//!
//! This is the base crate that defines the IR, its data structures and built-in operations and
//! algorithms.

// The `MemDbg` derive emits `#[cfg(feature = "offset_of_enum")]` in this crate for every enum it is
// applied to.  That is an optional `mem_dbg` feature (padding and `DbgFlags::RUST_LAYOUT` for enums)
// which needs a nightly compiler. At this point we use stable, so we don't declare it and allow the unexpected cfg instead.
// In addition, we done use `DbgFlags::RUST_LAYOUT` for structs containing eunms (otherwise it would panic).
#![cfg_attr(feature = "mem_dbg", allow(unexpected_cfgs))]

pub mod instruction;
pub mod line_graph;
pub mod mir;
pub mod ops;
pub mod pauli_string;
pub mod qid;
pub mod symbol_table;

#[cfg(feature = "py")]
pub mod py;

/// A prelude module intended to be used as `use qiskit_mir::prelude::*;` as an import shortcut.
///
/// The criteria for being in this prelude are:
///
/// * it's a `struct` or `enum` that is almost always necessary when dealing with `Mir` (e.g. `Mir`,
///   `Qid`), or
///
/// * it's a `trait` providing methods that users will almost always want access to, or to implement
///   (e.g.  `MirCustomOp`), or
///
/// * it's a module with a MIR-specific name that grants access to less commonly used names (e.g.
///   `qid` for `qid::BitLayout`), or
///
/// * it's a `struct` or `enum` that's relatively commonly but not always necessary, and its name
///   is highly MIR-specific and unlikely to collide with anything (e.g. `QidSpace`).
///
/// Mostly, each name has to be somewhere reasonable on the Pareto frontier between "extremely
/// common" and "extremely MIR-specific name".
pub mod prelude {
    pub use super::instruction::MirInstruction;
    pub use super::line_graph::Index;
    pub use super::mir::{self, Mir};
    pub use super::ops::{GenericMirOp, MirCustomOp, MirOp};
    pub use super::qid::{self, Qid, QidInfo, QidList, QidSpace, ResourceTable};
    pub use super::symbol_table::{Symbol, SymbolId, SymbolIdList, SymbolTable, SymbolType};
}
