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

use pyo3::prelude::*;
use qiskit_circuit::dag_circuit::DAGError;
use rustworkx_core::petgraph::stable_graph::NodeIndex;

use crate::QiskitError;
use crate::equivalence::EquivalenceLibrary;
use crate::target::Target;
use qiskit_circuit::dag_circuit::{DAGCircuit, PyDAGCircuit};
use qiskit_circuit::operations::{DynError, Operation};
use thiserror::Error;

const BASIC_INSTRS: [&str; 6] = ["measure", "reset", "barrier", "snapshot", "delay", "store"];

#[derive(Error, Debug)]
pub enum Unroll3qError {
    #[error("Cannot unroll gate. No rule to expand {0}")]
    NoDefinition(String),
    #[error("Failed to build the definition of {name}: {error}")]
    DefinitionError { name: String, error: Box<DynError> },
    #[error("Failed to substitute the definition")]
    SubstitutionError(#[from] DAGError),
}

#[pyfunction]
#[pyo3(name = "unroll_3q_or_more")]
pub fn py_unroll_3q_or_more(dag: &mut PyDAGCircuit, target: Option<&Target>) -> PyResult<()> {
    run_unroll_3q_or_more(dag.try_write()?, target).map_err(|err| match err {
        Unroll3qError::NoDefinition(e) => QiskitError::new_err(format!(
            "Cannot unroll all 3q or more gates. No rule to expand {}",
            e
        )),
        Unroll3qError::DefinitionError {
            name,
            error: dyn_err,
        } => match dyn_err.downcast::<PyErr>() {
            Ok(err) => *err,
            Err(error) => {
                QiskitError::new_err(Unroll3qError::DefinitionError { name, error }.to_string())
            }
        },
        Unroll3qError::SubstitutionError(e) => e.into(),
    })
}

pub fn run_unroll_3q_or_more(
    dag: &mut DAGCircuit,
    target: Option<&Target>,
) -> Result<(), Unroll3qError> {
    run_unroll_custom_definitions(dag, target, None, 3)
}

pub fn run_unroll_custom_definitions(
    dag: &mut DAGCircuit,
    target: Option<&Target>,
    equiv_lib: Option<&EquivalenceLibrary>,
    min_qubits: u32,
) -> Result<(), Unroll3qError> {
    let remove_list: Result<Vec<(NodeIndex, DAGCircuit)>, Unroll3qError> = dag
        .op_nodes(false)
        .filter_map(
            |(idx, inst)| -> Option<Result<(NodeIndex, DAGCircuit), Unroll3qError>> {
                if inst.op.num_qubits() < min_qubits || inst.op.try_control_flow().is_some() {
                    return None;
                }
                if BASIC_INSTRS.contains(&inst.op.name()) {
                    return None;
                }
                if let Some(target) = target
                    && target.contains_key(inst.op.name())
                {
                    return None;
                }
                if let Some(equiv_lib) = equiv_lib
                    && equiv_lib.has_entry(&inst.op)
                {
                    return None;
                }
                let definition = match inst.try_definition() {
                    Ok(Some(def)) => def,
                    Ok(None) => {
                        return Some(Err(Unroll3qError::NoDefinition(inst.op.name().to_string())));
                    }
                    Err(error) => {
                        return Some(Err(Unroll3qError::DefinitionError {
                            name: inst.op.name().to_string(),
                            error,
                        }));
                    }
                };
                let mut decomp_dag =
                    match DAGCircuit::from_circuit_data(&definition, false, None, None) {
                        Ok(dag) => dag,
                        Err(e) => return Some(Err(Unroll3qError::SubstitutionError(e))),
                    };
                if let Err(e) =
                    run_unroll_custom_definitions(&mut decomp_dag, target, equiv_lib, min_qubits)
                {
                    return Some(Err(e));
                }
                Some(Ok((idx, decomp_dag)))
            },
        )
        .collect();
    for (idx, decomp_dag) in remove_list? {
        dag.substitute_node_with_dag(idx, &decomp_dag, None, None, None, None)
            .map_err(Unroll3qError::SubstitutionError)?;
    }
    Ok(())
}

#[pymodule(submodule, module = "qiskit._accelerate", name = "unroll_3q_or_more")]
pub mod unroll_3q_or_more_mod {
    #[pymodule_export]
    use super::py_unroll_3q_or_more;
}
