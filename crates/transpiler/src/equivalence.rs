// This code is part of Qiskit.
//
// (C) Copyright IBM 2024
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use hashbrown::HashSet;
use itertools::Itertools;

#[cfg(feature = "py")]
use pyo3::exceptions::PyTypeError;
use qiskit_circuit::parameter::symbol_expr::Symbol;
#[cfg(feature = "py")]
use qiskit_circuit::parameter_table::ParameterUuid;
#[cfg(feature = "py")]
use rustworkx_core::petgraph::csr::IndexType;
use rustworkx_core::petgraph::stable_graph::StableDiGraph;
#[cfg(feature = "py")]
use rustworkx_core::petgraph::visit::IntoEdgeReferences;

use smallvec::SmallVec;
#[cfg(feature = "py")]
use smallvec::smallvec;
#[cfg(feature = "py")]
use std::collections::hash_map::DefaultHasher;
use std::fmt::Display;
use std::hash::Hash;
#[cfg(feature = "py")]
use std::hash::Hasher;
use thiserror::Error;

#[cfg(feature = "py")]
use exceptions::CircuitError;

#[cfg(feature = "py")]
use pyo3::prelude::*;
#[cfg(feature = "py")]
use pyo3::sync::PyOnceLock;
#[cfg(feature = "py")]
use pyo3::types::{PyDict, PyList, PyString};
use qiskit_util::{IndexMap, IndexSet};

use rustworkx_core::petgraph::{
    graph::{EdgeIndex, NodeIndex},
    visit::EdgeRef,
};

#[cfg(feature = "py")]
use qiskit_circuit::NoBlocks;
#[cfg(feature = "py")]
use qiskit_circuit::circuit_data::PyCircuitData;
use qiskit_circuit::circuit_data::{CircuitData, CircuitDataError};
#[cfg(feature = "py")]
use qiskit_circuit::circuit_instruction::OperationFromPython;
#[cfg(feature = "py")]
use qiskit_circuit::imports::QUANTUM_CIRCUIT;
#[cfg(feature = "py")]
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::operations::Param;
use qiskit_circuit::operations::{Operation, OperationRef};
use qiskit_circuit::packed_instruction::PackedOperation;
#[cfg(feature = "py")]
use qiskit_util::py::ImportOnceCell;

#[cfg(feature = "py")]
use crate::standard_equivalence_library::generate_standard_equivalence_library;

#[cfg(feature = "py")]
mod exceptions {
    use pyo3::import_exception;
    import_exception! {qiskit.circuit.exceptions, CircuitError}
}
#[cfg(feature = "py")]
pub static PYDIGRAPH: ImportOnceCell = ImportOnceCell::new("rustworkx", "PyDiGraph");

// Custom Structs

#[cfg_attr(
    feature = "py",
    pyclass(
        frozen,
        sequence,
        module = "qiskit._accelerate.equivalence",
        from_py_object,
        get_all
    )
)]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key {
    pub name: String,
    pub num_qubits: u32,
}

#[cfg(feature = "py")]
#[pymethods]
impl Key {
    #[new]
    #[pyo3(signature = (name, num_qubits))]
    fn new(name: String, num_qubits: u32) -> Self {
        Self { name, num_qubits }
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        (self.name.to_string(), self.num_qubits).hash(&mut hasher);
        hasher.finish()
    }

    fn __repr__(slf: PyRef<Self>) -> String {
        slf.to_string()
    }

    fn __getnewargs__(slf: PyRef<Self>) -> (Bound<PyString>, u32) {
        (PyString::new(slf.py(), slf.name.as_str()), slf.num_qubits)
    }

    // Ord methods for Python
    fn __lt__(&self, other: &Self) -> bool {
        self.lt(other)
    }
    fn __le__(&self, other: &Self) -> bool {
        self.le(other)
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.eq(other)
    }
    fn __ne__(&self, other: &Self) -> bool {
        self.ne(other)
    }
    fn __ge__(&self, other: &Self) -> bool {
        self.ge(other)
    }
    fn __gt__(&self, other: &Self) -> bool {
        self.gt(other)
    }
}
impl Key {
    fn from_operation(operation: &PackedOperation) -> Self {
        let op_ref: OperationRef = operation.view();
        Key {
            name: op_ref.name().to_string(),
            num_qubits: op_ref.num_qubits(),
        }
    }
}

impl Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Key(name=\'{}\', num_qubits={})",
            self.name, self.num_qubits
        )
    }
}

#[cfg_attr(
    feature = "py",
    pyclass(
        frozen,
        sequence,
        module = "qiskit._accelerate.equivalence",
        from_py_object
    )
)]
#[derive(Debug, Clone)]
pub struct Equivalence {
    pub params: SmallVec<[Param; 3]>,
    pub circuit: CircuitData,
}

#[cfg(feature = "py")]
#[pymethods]
impl Equivalence {
    #[new]
    #[pyo3(signature = (params, circuit))]
    fn new(params: SmallVec<[Param; 3]>, circuit: CircuitFromPython) -> Self {
        Self {
            circuit: circuit.0,
            params,
        }
    }

    fn __repr__(&self) -> String {
        self.to_string()
    }

    fn __eq__(slf: &Bound<Self>, other: &Bound<PyAny>) -> PyResult<bool> {
        let other_params = other.getattr("params")?;
        let other_circuit = other.getattr("circuit")?;
        Ok(other_params.eq(&slf.getattr("params")?)?
            && other_circuit.eq(&slf.getattr("circuit")?)?)
    }

    #[getter]
    fn get_circuit(&self) -> CircuitFromPython {
        CircuitFromPython(self.circuit.clone())
    }

    #[getter]
    fn get_params(&self) -> SmallVec<[Param; 3]> {
        self.params.clone()
    }

    fn __getnewargs__<'py>(
        slf: &'py Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        Ok((slf.getattr("params")?, slf.getattr("circuit")?))
    }
}

impl Display for Equivalence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Equivalence(params=[{}], circuit={:?})",
            self.params
                .iter()
                .map(|param| format!("{param:?}"))
                .format(", "),
            self.circuit
        )
    }
}

#[cfg_attr(
    feature = "py",
    pyclass(
        frozen,
        sequence,
        module = "qiskit._accelerate.equivalence",
        from_py_object,
        get_all
    )
)]
#[derive(Debug, Clone)]
pub struct NodeData {
    pub key: Key,
    pub equivs: Vec<Equivalence>,
}

#[cfg(feature = "py")]
#[pymethods]
impl NodeData {
    #[new]
    #[pyo3(signature = (key, equivs))]
    fn new(key: Key, equivs: Vec<Equivalence>) -> Self {
        Self { key, equivs }
    }

    fn __repr__(&self) -> String {
        self.to_string()
    }

    fn __eq__(slf: &Bound<Self>, other: &Bound<PyAny>) -> PyResult<bool> {
        Ok(slf.getattr("key")?.eq(other.getattr("key")?)?
            && slf.getattr("equivs")?.eq(other.getattr("equivs")?)?)
    }

    fn __getnewargs__<'py>(
        slf: &'py Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        Ok((slf.getattr("key")?, slf.getattr("equivs")?))
    }
}

impl Display for NodeData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "NodeData(key={}, equivs=[{}])",
            self.key,
            self.equivs.iter().format(", ")
        )
    }
}

#[cfg_attr(
    feature = "py",
    pyclass(
        frozen,
        sequence,
        module = "qiskit._accelerate.equivalence",
        from_py_object,
        get_all,
    )
)]
#[derive(Debug, Clone)]
pub struct EdgeData {
    pub index: usize,
    pub num_gates: usize,
    pub rule: Equivalence,
    pub source: Key,
}

#[cfg(feature = "py")]
#[pymethods]
impl EdgeData {
    #[new]
    #[pyo3(signature = (index, num_gates, rule, source))]
    fn new(index: usize, num_gates: usize, rule: Equivalence, source: Key) -> Self {
        Self {
            index,
            num_gates,
            rule,
            source,
        }
    }

    fn __repr__(&self) -> String {
        self.to_string()
    }

    fn __eq__(slf: &Bound<Self>, other: &Bound<Self>) -> PyResult<bool> {
        let other_borrowed = other.borrow();
        let slf_borrowed = slf.borrow();
        Ok(slf_borrowed.index == other_borrowed.index
            && slf_borrowed.num_gates == other_borrowed.num_gates
            && slf_borrowed.source == other_borrowed.source
            && other.getattr("rule")?.eq(slf.getattr("rule")?)?)
    }

    fn __getnewargs__(slf: PyRef<Self>) -> (usize, usize, Equivalence, Key) {
        (
            slf.index,
            slf.num_gates,
            slf.rule.clone(),
            slf.source.clone(),
        )
    }
}

impl Display for EdgeData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "EdgeData(index={}, num_gates={}, rule={}, source={})",
            self.index, self.num_gates, self.rule, self.source
        )
    }
}

/// Enum that helps extract the Operation and Parameters on a Gate.
/// It is highly derivative of [PackedOperation] while also tracking the specific
/// parameter objects.
#[cfg(feature = "py")]
#[derive(Debug, Clone)]
pub struct GateOper {
    operation: PackedOperation,
    params: SmallVec<[Param; 3]>,
}

#[cfg(feature = "py")]
impl<'a, 'py> FromPyObject<'a, 'py> for GateOper {
    type Error = PyErr;

    #[cfg(feature = "type_stubs")]
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr =
        <OperationFromPython<NoBlocks> as FromPyObject<'a, 'py>>::INPUT_TYPE;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        let op_struct: OperationFromPython<NoBlocks> = ob.extract()?;
        Ok(Self {
            operation: op_struct.operation,
            params: match op_struct.params {
                None => smallvec![],
                Some(Parameters::Params(params)) => params,
                Some(Parameters::Blocks(_)) => panic!("expected params"),
            },
        })
    }
}

/// Used to extract an instance of [CircuitData] from a [`QuantumCircuit`].
/// It also ensures seamless conversion back to [`QuantumCircuit`] once sent
/// back to Python.
///
/// TODO: Remove this implementation once the [EquivalenceLibrary] is no longer
/// called from Python, or once the API is able to seamlessly accept instances
/// of [CircuitData].
///
/// [`QuantumCircuit`]: https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.QuantumCircuit
#[derive(Debug, Clone)]
#[cfg(feature = "py")]
pub struct CircuitFromPython(pub CircuitData);

#[cfg(feature = "py")]
impl<'py> IntoPyObject<'py> for CircuitFromPython {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    #[cfg(feature = "type_stubs")]
    const OUTPUT_TYPE: pyo3::inspect::PyStaticExpr =
        pyo3::type_hint_identifier!("qiskit.circuit", "QuantumCircuit");

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.0.into_py_quantum_circuit(py)
    }
}

#[cfg(feature = "py")]
impl<'a, 'py> FromPyObject<'a, 'py> for CircuitFromPython {
    type Error = PyErr;

    #[cfg(feature = "type_stubs")]
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr =
        pyo3::type_hint_identifier!("qiskit.circuit", "QuantumCircuit");

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        if ob.is_instance(QUANTUM_CIRCUIT.get_bound(ob.py()))? {
            let data = ob.getattr("_data")?.cast_into::<PyCircuitData>()?;
            Ok(Self(data.borrow().inner.clone()))
        } else {
            Err(PyTypeError::new_err(
                "Provided object was not an instance of QuantumCircuit",
            ))
        }
    }
}

// Custom Types
type GraphType = StableDiGraph<NodeData, Option<EdgeData>>;
type KTIType = IndexMap<Key, NodeIndex>;

/// A library providing a one-way mapping of gates to their equivalent
/// implementations as [CircuitData] instances.
///
/// This is the Rust-native representation and holds no Python state. Python
/// access goes through the [PyEquivalenceLibrary] wrapper.
#[derive(Debug, Clone, Default)]
pub struct EquivalenceLibrary {
    graph: GraphType,
    key_to_node_index: KTIType,
    rule_id: usize,
}

/// A library providing a one-way mapping of gates to their equivalent
/// implementations as :class:`.QuantumCircuit` instances.
#[cfg(feature = "py")]
#[pyclass(
    subclass,
    name = "BaseEquivalenceLibrary",
    module = "qiskit._accelerate.equivalence"
)]
pub struct PyEquivalenceLibrary {
    inner: EquivalenceLibrary,
    /// Lazily-built ``rustworkx.PyDiGraph`` view of `inner`'s graph.
    /// All mutation of `inner` must go through [Self::inner_mut], which clears it.
    graph_cache: PyOnceLock<Py<PyAny>>,
}

#[cfg(feature = "py")]
impl PyEquivalenceLibrary {
    /// Immutable access to the native library.
    pub fn inner(&self) -> &EquivalenceLibrary {
        &self.inner
    }

    /// Mutable access to the native library.
    ///
    /// Any mutable borrow may change the graph, so this always invalidates the
    /// cached Python graph; it is rebuilt lazily on the next ``graph`` access.
    pub fn inner_mut(&mut self) -> &mut EquivalenceLibrary {
        self.graph_cache.take();
        &mut self.inner
    }
}

#[cfg(feature = "py")]
impl From<EquivalenceLibrary> for PyEquivalenceLibrary {
    fn from(inner: EquivalenceLibrary) -> Self {
        Self {
            inner,
            graph_cache: PyOnceLock::new(),
        }
    }
}

#[cfg(feature = "py")]
#[pymethods]
impl PyEquivalenceLibrary {
    /// Create a new equivalence library.
    ///
    /// Args:
    ///     base (Optional[EquivalenceLibrary]):  Base equivalence library to
    ///         be referenced if an entry is not found in this library.
    #[new]
    #[pyo3(signature= (base=None))]
    fn py_new(base: Option<PyRef<PyEquivalenceLibrary>>) -> Self {
        let mut inner = EquivalenceLibrary::new();
        if let Some(base) = base {
            inner.clone_from(&base.inner);
        }
        // The cached graph is never shared with `base`: it starts out empty.
        inner.into()
    }

    /// Add a new equivalence to the library. Future queries for the Gate
    /// will include the given circuit, in addition to all existing equivalences
    /// (including those from base).
    ///
    /// Parameterized Gates (those including `qiskit.circuit.Parameters` in their
    /// `Gate.params`) can be marked equivalent to parameterized circuits,
    /// provided the parameters match.
    ///
    /// Args:
    ///     gate (Gate): A Gate instance.
    ///     equivalent_circuit (QuantumCircuit): A circuit equivalently
    ///         implementing the given Gate.
    #[pyo3(name = "add_equivalence")]
    fn py_add_equivalence(
        &mut self,
        gate: GateOper,
        equivalent_circuit: CircuitFromPython,
    ) -> PyResult<()> {
        Ok(self
            .inner_mut()
            .add_equivalence(&gate.operation, &gate.params, equivalent_circuit.0)?)
    }

    /// Check if a library contains any decompositions for gate.
    ///
    /// Args:
    ///     gate (Gate): A Gate instance.
    ///
    /// Returns:
    ///     Bool: True if gate has a known decomposition in the library.
    ///         False otherwise.
    #[pyo3(name = "has_entry")]
    fn py_has_entry(&self, gate: GateOper) -> bool {
        self.inner.has_entry(&gate.operation)
    }

    /// Set the equivalence record for a Gate. Future queries for the Gate
    /// will return only the circuits provided.
    ///
    /// Parameterized Gates (those including `qiskit.circuit.Parameters` in their
    /// `Gate.params`) can be marked equivalent to parameterized circuits,
    /// provided the parameters match.
    ///
    /// Args:
    ///     gate (Gate): A Gate instance.
    ///     entry (List['QuantumCircuit']) : A list of :class:`.QuantumCircuit` instances, each
    ///         equivalently implementing the given Gate.
    #[pyo3(name = "set_entry")]
    fn py_set_entry(&mut self, gate: GateOper, entry: Vec<CircuitFromPython>) -> PyResult<()> {
        Ok(self.inner_mut().set_entry(
            &gate.operation,
            &gate.params,
            entry.into_iter().map(|circ| circ.0).collect(),
        )?)
    }

    /// Gets the set of :class:`.QuantumCircuit` instances circuits from the
    /// library which equivalently implement the given :class:`.Gate`.
    ///
    /// Parameterized circuits will have their parameters replaced with the
    /// corresponding entries from Gate.params.
    ///
    /// Args:
    ///     gate (Gate): A Gate instance.
    ///
    /// Returns:
    ///     List[QuantumCircuit]: A list of equivalent :class:`.QuantumCircuit` instances.
    ///         If empty, library contains no known decompositions of Gate.
    ///
    ///         Returned circuits will be ordered according to their insertion in
    ///         the library, from earliest to latest, from top to base. The
    ///         ordering of the StandardEquivalenceLibrary will not generally be
    ///         consistent across Qiskit versions.
    fn get_entry(&self, py: Python, gate: GateOper) -> PyResult<Py<PyList>> {
        let key = Key::from_operation(&gate.operation);
        let query_params = gate.params;

        let bound_equivalencies = self
            .inner
            .get_equivalences(&key)
            .iter()
            .filter_map(|equivalence| rebind_equiv(equivalence, &query_params).ok());
        let return_list = PyList::empty(py);
        for equiv in bound_equivalencies {
            return_list.append(CircuitFromPython(equiv))?;
        }
        Ok(return_list.unbind())
    }

    // TODO: Remove once BasisTranslator is in Rust.
    /// Return graph representing the equivalence library data.
    ///
    /// This property should be treated as read-only as it provides
    /// a reference to the internal state of the :class:`~.EquivalenceLibrary` object.
    /// If the graph returned by this property is mutated it could corrupt the
    /// the contents of the object. If you need to modify the output ``PyDiGraph``
    /// be sure to make a copy prior to any modification.
    ///
    /// Returns:
    ///     PyDiGraph: A graph object with equivalence data in each node.
    #[getter]
    fn get_graph(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.graph_cache
            .get_or_try_init(py, || to_pygraph(py, &self.inner.graph))
            .map(|graph| graph.clone_ref(py))
    }

    /// Get all the equivalences for the given key
    fn _get_equivalences(&self, key: &Key) -> Vec<Equivalence> {
        self.inner.get_equivalences(key).to_vec()
    }

    /// Return list of keys to key to node index map.
    ///
    /// Returns:
    ///     List: Keys to the key to node index map.
    #[pyo3(name = "keys")]
    fn py_keys(slf: PyRef<Self>) -> PyResult<Py<PyAny>> {
        let py_dict = PyDict::new(slf.py());
        for key in slf.inner.keys() {
            py_dict.set_item(key.clone(), slf.py().None())?;
        }
        Ok(py_dict.as_any().call_method0("keys")?.into())
    }

    /// Return node index for a given key.
    ///
    /// Args:
    ///     key (Key): Key to an equivalence.
    ///
    /// Returns:
    ///     Int: Index to the node in the graph for the given key.
    #[pyo3(name = "node_index")]
    fn py_node_index(&self, key: &Key) -> usize {
        self.inner.node_index(key).index()
    }

    fn __getstate__(slf: PyRef<Self>) -> PyResult<Bound<PyDict>> {
        let inner = &slf.inner;
        let ret = PyDict::new(slf.py());
        ret.set_item("rule_id", inner.rule_id)?;
        let key_to_usize_node: Bound<PyDict> = PyDict::new(slf.py());
        for (key, val) in inner.key_to_node_index.iter() {
            key_to_usize_node.set_item(key.clone(), val.index())?;
        }
        ret.set_item("key_to_node_index", key_to_usize_node)?;
        let graph_nodes: Bound<PyList> = PyList::empty(slf.py());
        for weight in inner.graph.node_weights() {
            graph_nodes.append(weight.clone())?;
        }
        ret.set_item("graph_nodes", graph_nodes.unbind())?;
        let edges = inner.graph.edge_references().map(|edge| {
            (
                edge.source().index(),
                edge.target().index(),
                edge.weight().clone().into_pyobject(slf.py()).unwrap(),
            )
        });
        let graph_edges = PyList::empty(slf.py());
        for edge in edges {
            graph_edges.append(edge)?;
        }
        ret.set_item("graph_edges", graph_edges.unbind())?;
        Ok(ret)
    }

    fn __setstate__(mut slf: PyRefMut<Self>, state: &Bound<PyDict>) -> PyResult<()> {
        let rule_id = state.get_item("rule_id")?.unwrap().extract()?;
        let graph_nodes_ref: Bound<PyAny> = state.get_item("graph_nodes")?.unwrap();
        let graph_nodes: &Bound<PyList> = graph_nodes_ref.cast()?;
        let graph_edge_ref: Bound<PyAny> = state.get_item("graph_edges")?.unwrap();
        let graph_edges: &Bound<PyList> = graph_edge_ref.cast()?;
        let mut graph = GraphType::new();
        for node_weight in graph_nodes {
            graph.add_node(node_weight.extract()?);
        }
        for edge in graph_edges {
            let (source_node, target_node, edge_weight) = edge.extract()?;
            graph.add_edge(
                NodeIndex::new(source_node),
                NodeIndex::new(target_node),
                edge_weight,
            );
        }
        let key_to_node_index = state
            .get_item("key_to_node_index")?
            .unwrap()
            .extract::<IndexMap<Key, usize>>()?
            .into_iter()
            .map(|(key, val)| (key, NodeIndex::new(val)))
            .collect();
        slf.inner = EquivalenceLibrary {
            graph,
            key_to_node_index,
            rule_id,
        };
        slf.graph_cache.take();
        Ok(())
    }
}

// Rust native methods
impl EquivalenceLibrary {
    /// Create a new, empty equivalence library.
    pub fn new() -> Self {
        Self::default()
    }

    /// Get all the equivalences for the given key.
    pub fn get_equivalences(&self, key: &Key) -> &[Equivalence] {
        self.key_to_node_index
            .get(key)
            .map(|index| self.graph[*index].equivs.as_slice())
            .unwrap_or_default()
    }

    /// Add a new equivalence to the library. Future queries for the Gate
    /// will include the given circuit, in addition to all existing equivalences
    /// (including those from base).
    pub fn add_equivalence(
        &mut self,
        gate: &PackedOperation,
        params: &[Param],
        equivalent_circuit: CircuitData,
    ) -> Result<(), EquivalenceError> {
        raise_if_shape_mismatch(gate, &equivalent_circuit)?;
        raise_if_param_mismatch(params, &equivalent_circuit)?;
        let key: Key = Key::from_operation(gate);
        let equiv = Equivalence {
            circuit: equivalent_circuit.clone(),
            params: params.into(),
        };

        let target = self.set_default_node(key);
        if let Some(node) = self.graph.node_weight_mut(target) {
            node.equivs.push(equiv.clone());
        }
        let sources: IndexSet<Key> = IndexSet::from_iter(
            equivalent_circuit
                .iter()
                .map(|inst| Key::from_operation(&inst.op)),
        );
        let edges = Vec::from_iter(sources.iter().map(|source| {
            (
                self.set_default_node(source.clone()),
                target,
                EdgeData {
                    index: self.rule_id,
                    num_gates: sources.len(),
                    rule: equiv.clone(),
                    source: source.clone(),
                },
            )
        }));
        for edge in edges {
            self.graph.add_edge(edge.0, edge.1, Some(edge.2));
        }
        self.rule_id += 1;
        Ok(())
    }

    /// Set the equivalence record for a [PackedOperation]. Future queries for the Gate
    /// will return only the circuits provided.
    pub fn set_entry(
        &mut self,
        gate: &PackedOperation,
        params: &[Param],
        entry: Vec<CircuitData>,
    ) -> Result<(), EquivalenceError> {
        for equiv in entry.iter() {
            raise_if_shape_mismatch(gate, equiv)?;
            raise_if_param_mismatch(params, equiv)?;
        }
        let key = Key::from_operation(gate);
        let node_index = self.set_default_node(key);

        if let Some(graph_ind) = self.graph.node_weight_mut(node_index) {
            graph_ind.equivs.clear();
        }

        let edges: Vec<EdgeIndex> = self
            .graph
            .edges_directed(node_index, rustworkx_core::petgraph::Direction::Incoming)
            .map(|x| x.id())
            .collect();
        for edge in edges {
            self.graph.remove_edge(edge);
        }
        for equiv in entry {
            self.add_equivalence(gate, params, equiv)?
        }
        Ok(())
    }

    /// Check if the [EquivalenceLibrary] instance contains any decompositions for gate.
    pub fn has_entry(&self, operation: &PackedOperation) -> bool {
        let key = Key::from_operation(operation);
        self.key_to_node_index.contains_key(&key)
    }

    /// Returns an iterator with all the [Key] instances in the [EquivalenceLibrary].
    pub fn keys(&self) -> impl Iterator<Item = &Key> {
        self.key_to_node_index.keys()
    }

    /// Create a new node if key not found
    pub fn set_default_node(&mut self, key: Key) -> NodeIndex {
        if let Some(value) = self.key_to_node_index.get(&key) {
            *value
        } else {
            let node = self.graph.add_node(NodeData {
                key: key.clone(),
                equivs: vec![],
            });
            self.key_to_node_index.insert(key, node);
            node
        }
    }

    /// Retrieve the [NodeIndex] that represents a [Key].
    pub fn node_index(&self, key: &Key) -> NodeIndex {
        self.key_to_node_index[key]
    }

    /// Expose an immutable view of the inner graph.
    pub fn graph(&self) -> &GraphType {
        &self.graph
    }

    /// Expose a mutable view of the inner graph.
    pub fn graph_mut(&mut self) -> &mut GraphType {
        &mut self.graph
    }
}

fn raise_if_param_mismatch(
    gate_params: &[Param],
    circuit: &CircuitData,
) -> Result<(), EquivalenceError> {
    let parsed_gate_params: HashSet<Symbol> = gate_params
        .iter()
        .filter_map(|param| match param {
            Param::ParameterExpression(parameter_expression) => {
                parameter_expression.try_to_symbol().ok()
            }
            _ => None,
        })
        .collect();
    if circuit.iter_parameters().enumerate().any(|(idx, symbol)| {
        idx >= parsed_gate_params.len() || !parsed_gate_params.contains(symbol)
    }) {
        return Err(EquivalenceError::ParameterMismatch {
            gate_params: gate_params.to_vec(),
            circuit_params: circuit.iter_parameters().cloned().collect(),
        });
    }
    Ok(())
}

fn raise_if_shape_mismatch(
    gate: &PackedOperation,
    circuit: &CircuitData,
) -> Result<(), EquivalenceError> {
    let op_ref = gate.view();
    if op_ref.num_qubits() != circuit.num_qubits() as u32
        || op_ref.num_clbits() != circuit.num_clbits() as u32
    {
        return Err(EquivalenceError::ShapeMismatch {
            gate_qubits: op_ref.num_qubits(),
            gate_clbits: op_ref.num_clbits(),
            circuit_qubits: circuit.num_qubits() as u32,
            circuit_clbits: circuit.num_clbits() as u32,
        });
    }
    Ok(())
}

#[cfg(feature = "py")]
fn rebind_equiv(
    equiv: &Equivalence,
    query_params: &[Param],
) -> Result<CircuitData, EquivalenceError> {
    let param_mapping = equiv
        .params
        .iter()
        .zip(query_params)
        .filter_map(|(param_x, param_y)| match param_x {
            // we know this expression represents a symbol
            Param::ParameterExpression(param) => Some(
                param
                    .try_to_symbol_ref()
                    .map(|symbol| (ParameterUuid::from_symbol(symbol), param_y)),
            ),
            _ => None,
        })
        .collect::<Result<IndexMap<ParameterUuid, &Param>, _>>()
        .map_err(CircuitDataError::from)?;
    let mut equiv_circuit = equiv.circuit.clone();
    equiv_circuit.assign_parameters_from_mapping(param_mapping)?;
    Ok(equiv_circuit)
}

// Errors

#[derive(Debug, Error)]
pub enum EquivalenceError {
    #[error(
        "Cannot add equivalence between circuit and gate of different shapes. \
        Gate: {gate_qubits} qubits and {gate_clbits} clbits. \
        Circuit: {circuit_qubits} qubits and {circuit_clbits} clbits."
    )]
    ShapeMismatch {
        gate_qubits: u32,
        gate_clbits: u32,
        circuit_qubits: u32,
        circuit_clbits: u32,
    },
    #[error(
        "Cannot add equivalence between circuit and gate of different parameters. \
        Gate params: {gate_params:?}. Circuit params: {circuit_params:?}."
    )]
    ParameterMismatch {
        gate_params: Vec<Param>,
        circuit_params: Vec<Symbol>,
    },
    #[error(transparent)]
    CircuitData(#[from] CircuitDataError),
}

#[cfg(feature = "py")]
impl From<EquivalenceError> for PyErr {
    fn from(error: EquivalenceError) -> Self {
        match error {
            EquivalenceError::CircuitData(err) => err.into(),
            err @ (EquivalenceError::ShapeMismatch { .. }
            | EquivalenceError::ParameterMismatch { .. }) => CircuitError::new_err(err.to_string()),
        }
    }
}

// Conversion helpers

#[cfg(feature = "py")]
fn to_pygraph<'py, N, E>(
    py: Python<'py>,
    pet_graph: &'py StableDiGraph<N, E>,
) -> PyResult<Py<PyAny>>
where
    N: IntoPyObject<'py> + Clone,
    E: IntoPyObject<'py> + Clone,
{
    let graph = PYDIGRAPH.get_bound(py).call0()?;
    let node_weights: Vec<N> = pet_graph.node_weights().cloned().collect();
    graph.call_method1("add_nodes_from", (node_weights,))?;
    let edge_weights: Vec<(usize, usize, E)> = pet_graph
        .edge_references()
        .map(|edge| {
            (
                edge.source().index(),
                edge.target().index(),
                edge.weight().clone(),
            )
        })
        .collect();
    graph.call_method1("add_edges_from", (edge_weights,))?;
    Ok(graph.unbind())
}

#[cfg(feature = "py")]
#[pyfunction]
#[pyo3(name = "get_standard_equivalence_library")]
fn py_get_standard_equivalence_library() -> PyEquivalenceLibrary {
    generate_standard_equivalence_library().into()
}

#[cfg(feature = "py")]
#[pymodule(submodule, module = "qiskit._accelerate")]
pub mod equivalence {
    #[pymodule_export]
    use super::{
        EdgeData, Equivalence, Key, NodeData, PyEquivalenceLibrary,
        py_get_standard_equivalence_library,
    };
}
