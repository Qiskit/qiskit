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

use rustworkx_core::petgraph::prelude::*;

use crate::angle_bound_registry::{PyWrapAngleRegistry, WrapAngleRegistry};
use crate::target::Target;
use qiskit_circuit::PhysicalQubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, PyDAGCircuit};
use qiskit_circuit::operations::{Operation, Param};

#[pyfunction]
#[pyo3(name = "wrap_angles", signature = (dag, target, bounds_registry, qubit_map=None))]
pub fn py_run_wrap_angles(
    dag: &mut PyDAGCircuit,
    target: &Target,
    bounds_registry: &PyWrapAngleRegistry,
    qubit_map: Option<Vec<PhysicalQubit>>,
) -> PyResult<()> {
    wrap_angles_inner(
        dag.try_write()?,
        target,
        bounds_registry.get_inner(),
        qubit_map.as_deref(),
    )
}

pub fn run_wrap_angles(
    dag: &mut DAGCircuit,
    target: &Target,
    bounds_registry: &WrapAngleRegistry,
) -> PyResult<()> {
    wrap_angles_inner(dag, target, bounds_registry, None)
}

/// Wrap the angles in `dag`. If `dag` is a control-flow block, `qubit_map` gives the physical qubit
/// of each of its qubits.
fn wrap_angles_inner(
    dag: &mut DAGCircuit,
    target: &Target,
    bounds_registry: &WrapAngleRegistry,
    qubit_map: Option<&[PhysicalQubit]>,
) -> PyResult<()> {
    if !target.has_angle_bounds() {
        return Ok(());
    }
    let nodes_to_sub: Vec<NodeIndex> = dag
        .op_nodes(false)
        .filter_map(|(index, inst)| {
            if target.gate_has_angle_bounds(inst.op.name()) && !inst.is_parameterized() {
                Some(index)
            } else {
                None
            }
        })
        .collect();
    for node in nodes_to_sub {
        let inst = dag[node].unwrap_operation();
        let params: Vec<_> = inst
            .params_view()
            .iter()
            .map(|param| {
                let Param::Float(param) = param else {
                    unreachable!()
                };
                *param
            })
            .collect();
        if !target.gate_supported_angle_bound(inst.op.name(), &params) {
            let qargs: Vec<_> = dag
                .get_qargs(inst.qubits)
                .iter()
                .map(|x| qubit_map.map_or(PhysicalQubit(x.0), |map| map[x.index()]))
                .collect();
            let new_dag =
                bounds_registry.substitute_angle_bounds(inst.op.name(), &params, &qargs)?;
            if let Some(new_dag) = new_dag {
                dag.substitute_node_with_dag(node, &new_dag, None, None, None, None)?;
            }
        }
    }
    Ok(())
}

#[pymodule(submodule, module = "qiskit._accelerate", name = "wrap_angles")]
pub mod wrap_angles_mod {
    #[pymodule_export]
    use super::py_run_wrap_angles;
}
