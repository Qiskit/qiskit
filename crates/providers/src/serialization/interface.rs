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

use std::io::{Read, Seek, Write};

use binrw::{BinRead, BinWrite};

use super::format::ProgramHeader;
use super::reader::{QuantumProgramReadError, read_program_pack};
use super::writer::{ProgramWriteError, program_writer};
use crate::QuantumProgram;

pub fn write_program<W: Write + Seek>(
    program: &QuantumProgram,
    writer: &mut W,
    qpy_version: Option<u8>,
) -> Result<(), ProgramWriteError> {
    let prog_data = program_writer(program, qpy_version)?;
    prog_data.write_be(writer)?;
    Ok(())
}

pub fn read_program<R: Read + Seek>(
    reader: &mut R,
) -> Result<QuantumProgram, QuantumProgramReadError> {
    let program_data = ProgramHeader::read_be(reader)?;
    read_program_pack(program_data)
}
