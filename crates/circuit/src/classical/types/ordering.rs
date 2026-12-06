// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use crate::classical::types::types::Type;

#[cfg(feature = "py")]
use pyo3::exceptions::PyTypeError;
#[cfg(feature = "py")]
use pyo3::sync::PyOnceLock;
#[cfg(feature = "py")]
use pyo3::types::PyType;
#[cfg(feature = "py")]
use pyo3::{IntoPyObjectExt, prelude::*};
#[cfg(feature = "py")]
use std::ffi::CString;

#[cfg(feature = "py")]
static ORD_LESS: PyOnceLock<Py<PyOrdering>> = PyOnceLock::new();
#[cfg(feature = "py")]
static ORD_EQUAL: PyOnceLock<Py<PyOrdering>> = PyOnceLock::new();
#[cfg(feature = "py")]
static ORD_GREATER: PyOnceLock<Py<PyOrdering>> = PyOnceLock::new();
#[cfg(feature = "py")]
static ORD_NONE: PyOnceLock<Py<PyOrdering>> = PyOnceLock::new();

#[cfg(feature = "py")]
static CK_EQUAL: PyOnceLock<Py<PyCastKind>> = PyOnceLock::new();
#[cfg(feature = "py")]
static CK_IMPLICIT: PyOnceLock<Py<PyCastKind>> = PyOnceLock::new();
#[cfg(feature = "py")]
static CK_LOSSLESS: PyOnceLock<Py<PyCastKind>> = PyOnceLock::new();
#[cfg(feature = "py")]
static CK_DANGEROUS: PyOnceLock<Py<PyCastKind>> = PyOnceLock::new();
#[cfg(feature = "py")]
static CK_NONE: PyOnceLock<Py<PyCastKind>> = PyOnceLock::new();

/// The Rust-side enum indicating a [Ordering] expression's kind.
///
/// WARNING: If you add more, **be sure to update**
/// the implementations of [ALL_ORDERINGS], [register_python],
/// and [::bytemuck::CheckedBitPattern] below.
///
/// Enumeration listing the possible relations between two types.  Types only have a partial
/// ordering, so it's possible for two types to have no sub-typing relationship.
///
/// Note that the sub-/supertyping relationship is not the same as whether a type can be explicitly
/// cast from one to another.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Hash, PartialEq)]
pub enum Ordering {
    /// The left type is a strict subtype of the right type.
    Less = 1,
    /// The two types are equal.
    Equal = 2,
    /// The left type is a strict supertype of the right type.
    Greater = 3,
    /// There is no typing relationship between the two types.
    None = 4,
}

// Used to construct iterators for Python
#[cfg(feature = "py")]
const ALL_ORDERINGS: &[Ordering] = &[
    Ordering::Less,
    Ordering::Equal,
    Ordering::Greater,
    Ordering::None,
];

unsafe impl ::bytemuck::CheckedBitPattern for Ordering {
    type Bits = u8;

    fn is_valid_bit_pattern(bits: &Self::Bits) -> bool {
        *bits > 0 && *bits < 5
    }
}

/// Get the ordering relationship between the two types as an enumeration value.
pub fn order(left: Type, right: Type) -> Ordering {
    match(left, right) {
        // Bool <-> Bool
        (Type::Bool, Type::Bool) |
        // Float <-> Float
        (Type::Float, Type::Float) |
        // Duration <-> Duration
        (Type::Duration, Type::Duration) => Ordering::Equal,

        // Uint(w1) <-> Uint(w2)
        // replaces _order_uint_uint in Python implementation
        (Type::Uint(w1), Type::Uint(w2)) if w1 < w2 => Ordering::Less,
        (Type::Uint(w1), Type::Uint(w2)) if w1 > w2 => Ordering::Greater,
        (Type::Uint(_), Type::Uint(_)) => Ordering::Equal,

        // Remainder unordered
        _ => Ordering::None,
    }
}

/// Does the relation :math:`\text{left} \le \text{right}` hold?  If there is no ordering
/// relation between the two types, then this returns ``False``.  If ``strict``, then the equality
/// is also forbidden.
pub fn is_subtype(left: Type, right: Type, strict: bool) -> bool {
    let ord = order(left, right);
    ord == Ordering::Less || (ord == Ordering::Equal && !strict)
}

/// Does the relation :math:`\text{left} \ge \text{right}` hold?  If there is no ordering
/// relation between the two types, then this returns ``False``.  If ``strict``, then the equality
/// is also forbidden.
pub fn is_supertype(left: Type, right: Type, strict: bool) -> bool {
    let ord = order(left, right);
    ord == Ordering::Greater || (ord == Ordering::Equal && !strict)
}

/// Get the greater of the two types, assuming that there is an ordering relation between them.
/// Technically, this is a slightly restricted version of the concept of the 'meet' of the two
/// types in that the return value must be one of the inputs. In practice in the type system there
/// is no concept of a 'sum' type, so the 'meet' exists if and only if there is an ordering between
// the two types, and is equal to the greater of the two types.
#[cfg(feature = "py")]
pub fn greater(left: Type, right: Type) -> PyResult<Type> {
    match order(left, right) {
        Ordering::Less => Ok(right),
        Ordering::Equal => Ok(right),
        Ordering::Greater => Ok(left),
        Ordering::None => Err(PyTypeError::new_err(format!(
            "no ordering exists between '{:?}' and '{:?}'",
            left, right
        ))),
    }
}

#[cfg(feature = "py")]
impl<'py> IntoPyObject<'py> for Ordering {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self {
            Ordering::Less => Ordering::Less.into_bound_py_any(py),
            Ordering::Equal => Ordering::Equal.into_bound_py_any(py),
            Ordering::Greater => Ordering::Greater.into_bound_py_any(py),
            Ordering::None => Ordering::None.into_bound_py_any(py),
        }
    }
}

#[cfg(feature = "py")]
impl<'a, 'py> FromPyObject<'a, 'py> for Ordering {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let ord: PyRef<'_, PyOrdering> = ob.cast()?.borrow();
        match ord.inner {
            Ordering::Less => Ok(Ordering::Less),
            Ordering::Equal => Ok(Ordering::Equal),
            Ordering::Greater => Ok(Ordering::Greater),
            Ordering::None => Ok(Ordering::None),
        }
        // is this faster / better?
        // let val = ob.getattr(intern!(ob.py(), "int"))?;
        // Ok(bytemuck::checked::cast(val.extract::<u8>()?))
    }
}

#[cfg(feature = "py")]
#[pyclass(
    module = "qiskit._accelerate.circuit.classical.types.ordering",
    name = "Ordering",
    eq,
    hash,
    frozen,
    subclass
)]
#[derive(PartialEq, Debug, Hash)]
struct PyOrdering {
    inner: Ordering,
}

#[cfg(feature = "py")]
#[pymethods]
#[cfg(feature = "py")]
impl PyOrdering {
    #[getter]
    fn name(&self) -> &'static str {
        match self.inner {
            Ordering::Less => "LESS",
            Ordering::Equal => "EQUAL",
            Ordering::Greater => "GREATER",
            Ordering::None => "NONE",
        }
    }

    #[getter]
    fn value(&self) -> usize {
        self.inner as usize
    }

    #[getter]
    fn _name_(&self) -> &'static str {
        self.name()
    }

    #[getter]
    fn _value_(&self) -> usize {
        self.value()
    }

    fn __repr__(&self) -> String {
        format!("Ordering.{}", self.name())
    }

    fn __str__(&self) -> String {
        format!("<Ordering.{}: {}>", self.name(), self.value())
    }

    fn __format__(&self, _spec: &str) -> String {
        self.__str__()
    }

    // fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyOrderingIter>> {
    //     let ords: Vec<Py<PyOrdering>> = ALL_ORDERINGS
    //         .iter()
    //         .map(|&ord| PyOrdering::get_singleton(slf.py(), ord))
    //         .collect();

    //     Py::new(
    //         slf.py(),
    //         PyOrderingIter {
    //             items: ords.into_iter(),
    //         },
    //     )
    // }
}

#[cfg(feature = "py")]
impl PyOrdering {
    fn get_singleton(py: Python<'_>, ord: Ordering) -> Py<PyOrdering> {
        match ord {
            Ordering::Less => ORD_LESS
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyOrdering {
                            inner: Ordering::Less,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            Ordering::Equal => ORD_EQUAL
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyOrdering {
                            inner: Ordering::Equal,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            Ordering::Greater => ORD_GREATER
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyOrdering {
                            inner: Ordering::Greater,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            Ordering::None => ORD_NONE
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyOrdering {
                            inner: Ordering::None,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
        }
    }
}

#[cfg(feature = "py")]
#[pyclass(
    module = "qiskit._accelerate.circuit.classical.types.ordering",
    name = "OrderingIter"
)]
struct PyOrderingIter {
    items: std::vec::IntoIter<Py<PyOrdering>>,
}

#[cfg(feature = "py")]
#[pymethods]
impl PyOrderingIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<Py<PyOrdering>> {
        slf.items.next()
    }
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ord_iter(py: Python<'_>) -> PyResult<Py<PyOrderingIter>> {
    let ords: Vec<Py<PyOrdering>> = ALL_ORDERINGS
        .iter()
        .map(|&ord| PyOrdering::get_singleton(py, ord))
        .collect();

    Py::new(
        py,
        PyOrderingIter {
            items: ords.into_iter(),
        },
    )
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ord_len() -> usize {
    ALL_ORDERINGS.len()
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ord_contains(py: Python<'_>, obj: Bound<'_, PyAny>) -> PyResult<bool> {
    // Accept PyOrdering member
    if obj.is_instance(&<PyOrdering as pyo3::PyTypeInfo>::type_object(py))? {
        return Ok(true);
    }

    // Accept raw integer
    if let Ok(v) = obj.extract::<u8>() {
        return Ok(bytemuck::checked::try_cast::<u8, Ordering>(v).is_ok());
    }

    // Anything with a `.value` attribute
    if let Ok(val) = obj.getattr("value") {
        if let Ok(v) = val.extract::<u8>() {
            return Ok(bytemuck::checked::try_cast::<u8, Ordering>(v).is_ok());
        }
    }

    Ok(false)
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ord_instancecheck(
    py: Python<'_>,
    cls: Bound<'_, PyAny>,
    obj: Bound<'_, PyAny>,
) -> PyResult<bool> {
    let cls_ty: &Bound<'_, PyType> = cls.cast()?; // the 'Ordering' class
    let obj_ty: Bound<'_, PyType> = obj.get_type(); // type(obj)

    let base_ty = <PyOrdering as pyo3::PyTypeInfo>::type_object(py);
    if obj_ty.is(&base_ty) && cls_ty.is_subclass(&base_ty)? {
        return Ok(true);
    }

    Ok(false)
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ord_subclasscheck(
    py: Python<'_>,
    cls: Bound<'_, PyAny>,
    obj: Bound<'_, PyAny>,
) -> PyResult<bool> {
    _py_ord_instancecheck(py, cls, obj)
}

/// Get the ordering relationship between the two types as an enumeration value.
///
///      Examples:
///          Compare two :class:`Uint` types of different widths::
///
///              >>> from qiskit.circuit.classical import types
///              >>> types.order(types.Uint(8), types.Uint(16))
///              Ordering.LESS
///
///          Compare two types that have no ordering between them::
///
///              >>> types.order(types.Uint(8), types.Bool())
///              Ordering.NONE
#[cfg(feature = "py")]
#[pyfunction(name = "order")]
#[pyo3(signature=(left, right))]
fn py_order(py: Python<'_>, left: Type, right: Type) -> Py<PyOrdering> {
    let order = order(left, right);
    PyOrdering::get_singleton(py, order)
}

/// Does the relation :math:`\text{left} \le \text{right}` hold?  If there is no ordering
///     relation between the two types, then this returns ``False``.  If ``strict``, then the equality
///     is also forbidden.
///
///     Examples:
///         Check if one type is a subclass of another::
///
///             >>> from qiskit.circuit.classical import types
///             >>> types.is_subtype(types.Uint(8), types.Uint(16))
///             True
///
///         Check if one type is a strict subclass of another::
///
///             >>> types.is_subtype(types.Bool(), types.Bool())
///             True
///             >>> types.is_subtype(types.Bool(), types.Bool(), strict=True)
///             False
#[cfg(feature = "py")]
#[pyfunction(name = "is_subtype")]
#[pyo3(signature=(left, right, strict=false))]
fn py_is_subtype(left: Type, right: Type, strict: bool) -> bool {
    is_subtype(left, right, strict)
}

/// Does the relation :math:`\text{left} \ge \text{right}` hold?  If there is no ordering
///     relation between the two types, then this returns ``False``.  If ``strict``, then the equality
///     is also forbidden.
///
///     Examples:
///         Check if one type is a superclass of another::
///
///             >>> from qiskit.circuit.classical import types
///             >>> types.is_supertype(types.Uint(8), types.Uint(16))
///             False
///
///         Check if one type is a strict superclass of another::
///
///             >>> types.is_supertype(types.Bool(), types.Bool())
///             True
///             >>> types.is_supertype(types.Bool(), types.Bool(), strict=True)
///             False
#[cfg(feature = "py")]
#[pyfunction(name = "is_supertype")]
#[pyo3(signature=(left, right, strict=false))]
fn py_is_supertype(left: Type, right: Type, strict: bool) -> bool {
    is_supertype(left, right, strict)
}

/// Get the greater of the two types, assuming that there is an ordering relation between them.
///     Technically, this is a slightly restricted version of the concept of the 'meet' of the two
///     types in that the return value must be one of the inputs. In practice in the type system there
///     is no concept of a 'sum' type, so the 'meet' exists if and only if there is an ordering between
///     the two types, and is equal to the greater of the two types.
///
///     Returns:
///         The greater of the two types.
///
///     Raises:
///         TypeError: if there is no ordering relation between the two types.
///
///     Examples:
///         Find the greater of two :class:`Uint` types::
///
///             >>> from qiskit.circuit.classical import types
///             >>> types.greater(types.Uint(8), types.Uint(16))
///             types.Uint(16)
#[cfg(feature = "py")]
#[pyfunction(name = "greater")]
#[pyo3(signature=(left, right))]
fn py_greater(left: Type, right: Type) -> PyResult<Type> {
    greater(left, right).map_err(|msg| PyTypeError::new_err(msg))
}

/// The Rust-side enum indicating a [CastKind] expression's kind.
///
/// WARNING: If you add more, **be sure to update**
/// the implementations of [ALL_CAST_KINDS], [register_python],
/// and [::bytemuck::CheckedBitPattern] below.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Hash)]
pub enum CastKind {
    /// The two types are equal; no cast node is required at all.
    Equal = 1,
    /// The 'from' type can be cast to the 'to' type implicitly.  A :class:`~.expr.Cast` node with
    /// ``implicit==True`` is the minimum required to specify this.
    Implicit = 2,
    /// The 'from' type can be cast to the 'to' type explicitly, and the cast will be lossless.  This
    /// requires a :class:`~.expr.Cast`` node with ``implicit=False``, but there's no danger from
    /// inserting one.
    Lossless = 3,
    /// The 'from' type has a defined cast to the 'to' type, but depending on the value, it may lose
    /// data.  A user would need to manually specify casts.
    Dangerous = 4,
    /// There is no casting permitted from the 'from' type to the 'to' type.
    None = 5,
}

// Used to construct iterators for Python
#[cfg(feature = "py")]
const ALL_CAST_KINDS: &[CastKind] = &[
    CastKind::Equal,
    CastKind::Implicit,
    CastKind::Lossless,
    CastKind::Dangerous,
    CastKind::None,
];

unsafe impl ::bytemuck::CheckedBitPattern for CastKind {
    type Bits = u8;

    fn is_valid_bit_pattern(bits: &Self::Bits) -> bool {
        *bits > 0 && *bits < 6
    }
}

/// Determine the sort of cast that is required to move from the left type to the right type.
pub fn cast_kind(from: Type, to: Type) -> CastKind {
    match (from, to) {
        // Bool -> Bool
        (Type::Bool, Type::Bool) => CastKind::Equal,
        // Bool -> Uint
        (Type::Bool, Type::Uint(_)) => CastKind::Lossless,
        // Bool -> Float
        (Type::Bool, Type::Float) => CastKind::Lossless,
        // Uint -> Bool
        (Type::Uint(_), Type::Bool) => CastKind::Implicit,
        // Uint -> Uint
        (Type::Uint(w1), Type::Uint(w2)) => {
            if w1 == w2 {
                CastKind::Equal
            } else if w1 < w2 {
                CastKind::Lossless
            } else {
                CastKind::Dangerous
            }
        }
        // Uint -> Float
        (Type::Uint(_), Type::Float) => CastKind::Dangerous,
        // Float -> Float
        (Type::Float, Type::Float) => CastKind::Equal,
        // Float -> Uint
        (Type::Float, Type::Uint(_)) => CastKind::Dangerous,
        // Float -> Bool
        (Type::Float, Type::Bool) => CastKind::Dangerous,
        // Duration -> Duration
        (Type::Duration, Type::Duration) => CastKind::Equal,
        // Remainder unordered
        _ => CastKind::None,
    }
}

#[cfg(feature = "py")]
impl<'py> IntoPyObject<'py> for CastKind {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self {
            CastKind::Equal => CastKind::Equal.into_bound_py_any(py),
            CastKind::Implicit => CastKind::Implicit.into_bound_py_any(py),
            CastKind::Lossless => CastKind::Lossless.into_bound_py_any(py),
            CastKind::Dangerous => CastKind::Dangerous.into_bound_py_any(py),
            CastKind::None => CastKind::None.into_bound_py_any(py),
        }
    }
}

#[cfg(feature = "py")]
impl<'a, 'py> FromPyObject<'a, 'py> for CastKind {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let cc: PyRef<'_, PyCastKind> = ob.cast()?.borrow();
        match cc.inner {
            CastKind::Equal => Ok(CastKind::Equal),
            CastKind::Implicit => Ok(CastKind::Implicit),
            CastKind::Lossless => Ok(CastKind::Lossless),
            CastKind::Dangerous => Ok(CastKind::Dangerous),
            CastKind::None => Ok(CastKind::None),
        }
        // is this faster / better?
        // let val = ob.getattr(intern!(ob.py(), "int"))?;
        // Ok(bytemuck::checked::cast(val.extract::<u8>()?))
    }
}

#[cfg(feature = "py")]
#[pyclass(
    module = "qiskit._accelerate.circuit.classical.types.ordering",
    name = "CastKind",
    eq,
    hash,
    frozen,
    subclass
)]
#[derive(Debug, Hash, PartialEq)]
struct PyCastKind {
    inner: CastKind,
}

#[cfg(feature = "py")]
#[pymethods]
#[cfg(feature = "py")]
impl PyCastKind {
    #[getter]
    fn name(&self) -> &'static str {
        match self.inner {
            CastKind::Equal => "EQUAL",
            CastKind::Implicit => "IMPLICIT",
            CastKind::Lossless => "LOSSLESS",
            CastKind::Dangerous => "DANGEROUS",
            CastKind::None => "NONE",
        }
    }

    #[getter]
    fn value(&self) -> usize {
        self.inner as usize
    }

    #[getter]
    fn _name_(&self) -> &'static str {
        self.name()
    }

    #[getter]
    fn _value_(&self) -> usize {
        self.value()
    }

    fn __repr__(&self) -> String {
        format!("CastKind.{}", self.name())
    }

    fn __str__(&self) -> String {
        format!("<CastKind.{}: {}>", self.name(), self.value())
    }

    fn __format__(&self, _spec: &str) -> String {
        self.__str__()
    }

    // fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyCastKindIter>> {
    //     let cks: Vec<Py<PyCastKind>> = ALL_CAST_KINDS
    //         .iter()
    //         .map(|&kind| PyCastKind::get_singleton(slf.py(), kind))
    //         .collect();

    //     Py::new(
    //         slf.py(),
    //         PyCastKindIter {
    //             items: cks.into_iter(),
    //         },
    //     )
    // }
}

#[cfg(feature = "py")]
impl PyCastKind {
    fn get_singleton(py: Python<'_>, kind: CastKind) -> Py<PyCastKind> {
        match kind {
            CastKind::Equal => CK_EQUAL
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyCastKind {
                            inner: CastKind::Equal,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            CastKind::Implicit => CK_IMPLICIT
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyCastKind {
                            inner: CastKind::Implicit,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            CastKind::Lossless => CK_LOSSLESS
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyCastKind {
                            inner: CastKind::Lossless,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            CastKind::Dangerous => CK_DANGEROUS
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyCastKind {
                            inner: CastKind::Dangerous,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
            CastKind::None => CK_NONE
                .get_or_init(py, || {
                    Py::new(
                        py,
                        PyCastKind {
                            inner: CastKind::None,
                        },
                    )
                    .unwrap()
                })
                .clone_ref(py),
        }
    }
}

#[cfg(feature = "py")]
#[pyclass(
    module = "qiskit._accelerate.circuit.classical.types.ordering",
    name = "CastKindIter"
)]
struct PyCastKindIter {
    items: std::vec::IntoIter<Py<PyCastKind>>,
}

#[cfg(feature = "py")]
#[pymethods]
impl PyCastKindIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<Py<PyCastKind>> {
        slf.items.next()
    }
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ck_iter(py: Python<'_>) -> PyResult<Py<PyCastKindIter>> {
    let cks: Vec<Py<PyCastKind>> = ALL_CAST_KINDS
        .iter()
        .map(|&k| PyCastKind::get_singleton(py, k))
        .collect();
    Py::new(
        py,
        PyCastKindIter {
            items: cks.into_iter(),
        },
    )
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ck_len() -> usize {
    ALL_CAST_KINDS.len()
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ck_contains(py: Python<'_>, obj: Bound<'_, PyAny>) -> PyResult<bool> {
    // Accept PyCastKind member
    if obj.is_instance(&<PyCastKind as pyo3::PyTypeInfo>::type_object(py))? {
        return Ok(true);
    }

    // Accept raw integer
    if let Ok(v) = obj.extract::<u8>() {
        return Ok(bytemuck::checked::try_cast::<u8, CastKind>(v).is_ok());
    }

    // Anything with a `.value` attribute
    if let Ok(val) = obj.getattr("value") {
        if let Ok(v) = val.extract::<u8>() {
            return Ok(bytemuck::checked::try_cast::<u8, CastKind>(v).is_ok());
        }
    }

    Ok(false)
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ck_instancecheck(
    py: Python<'_>,
    cls: Bound<'_, PyAny>,
    obj: Bound<'_, PyAny>,
) -> PyResult<bool> {
    let cls_ty: &Bound<'_, PyType> = cls.cast()?; // the 'CastKind' class
    let obj_ty: Bound<'_, PyType> = obj.get_type(); // type(obj)

    let base_ty = <PyCastKind as pyo3::PyTypeInfo>::type_object(py); //cls.py());
    if obj_ty.is(&base_ty) && cls_ty.is_subclass(&base_ty)? {
        return Ok(true);
    }

    Ok(false)
}

#[cfg(feature = "py")]
#[pyfunction]
fn _py_ck_subclasscheck(
    py: Python<'_>,
    cls: Bound<'_, PyAny>,
    obj: Bound<'_, PyAny>,
) -> PyResult<bool> {
    _py_ck_instancecheck(py, cls, obj)
}

/// Determine the sort of cast that is required to move from the left type to the right type.
///
///     Examples:
///
///         .. plot::
///            :include-source:
///            :nofigs:
///
///
///             >>> from qiskit.circuit.classical import types
///             >>> types.cast_kind(types.Bool(), types.Bool())
///             <CastKind.EQUAL: 1>
///             >>> types.cast_kind(types.Uint(8), types.Bool())
///             <CastKind.IMPLICIT: 2>
///             >>> types.cast_kind(types.Bool(), types.Uint(8))
///             <CastKind.LOSSLESS: 3>
///            >>> types.cast_kind(types.Uint(16), types.Uint(8))
///             <CastKind.DANGEROUS: 4>
#[cfg(feature = "py")]
#[pyfunction(name = "cast_kind")]
#[pyo3(signature=(from, to))]
fn py_cast_kind(py: Python<'_>, from: Type, to: Type) -> Py<PyCastKind> {
    let kind = cast_kind(from, to);
    PyCastKind::get_singleton(py, kind)
}

#[cfg(feature = "py")]
pub(crate) fn register_python(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyOrdering>()?;
    m.add_function(wrap_pyfunction!(py_order, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_subtype, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_supertype, m)?)?;
    m.add_function(wrap_pyfunction!(py_greater, m)?)?;

    let ordering_class = m.getattr("Ordering")?;
    // Add singleton instances as class attributes
    ordering_class.setattr("LESS", PyOrdering::get_singleton(m.py(), Ordering::Less))?;
    ordering_class.setattr("EQUAL", PyOrdering::get_singleton(m.py(), Ordering::Equal))?;
    ordering_class.setattr(
        "GREATER",
        PyOrdering::get_singleton(m.py(), Ordering::Greater),
    )?;
    ordering_class.setattr("NONE", PyOrdering::get_singleton(m.py(), Ordering::None))?;

    m.add_class::<PyOrderingIter>()?;
    m.add_function(wrap_pyfunction!(_py_ord_iter, m)?)?;
    m.add_function(wrap_pyfunction!(_py_ord_len, m)?)?;
    m.add_function(wrap_pyfunction!(_py_ord_contains, m)?)?;
    m.add_function(wrap_pyfunction!(_py_ord_instancecheck, m)?)?;
    m.add_function(wrap_pyfunction!(_py_ord_subclasscheck, m)?)?;

    // create a metaclass: subclass of `type`
    // !! the whitespace in meta_src is critical and cannot be      !!
    // !! modified or Python gets angry about incorrect indentation !!
    let ord_meta_src = r#"
def _ord_make_meta(iter_impl, len_impl, contains_impl, instancecheck_impl, subclasscheck_impl):
  class OrderingMeta(type):
    def __iter__(cls):
      return iter_impl()
    def __len__(cls):
      return len_impl()
    def __contains__(cls, x):
      return contains_impl(x)
    def __instancecheck__(cls, inst):
      return instancecheck_impl(cls, inst)
    def __subclasscheck__(cls, subcls):
      return subclasscheck_impl(cls, subcls)
  return OrderingMeta
"#;
    let ord_filename = CString::new("ordering_meta.py").unwrap();
    let ord_module_name = CString::new("ordering_meta").unwrap();
    let ord_meta_mod = PyModule::from_code(
        m.py(),
        CString::new(ord_meta_src).unwrap().as_c_str(),
        ord_filename.as_c_str(),
        ord_module_name.as_c_str(),
    )?;
    let ord_meta = ord_meta_mod.getattr("_ord_make_meta")?.call1((
        m.getattr("_py_ord_iter")?,
        m.getattr("_py_ord_len")?,
        m.getattr("_py_ord_contains")?,
        m.getattr("_py_ord_instancecheck")?,
        m.getattr("_py_ord_subclasscheck")?,
    ))?;

    // Build `Ordering` as a subclass of PyOrdering, with that metaclass
    let types = PyModule::import(m.py(), "types")?;
    let bases = pyo3::types::PyTuple::new(
        m.py(),
        [<PyOrdering as pyo3::PyTypeInfo>::type_object(m.py())],
    )?;
    let kwargs = pyo3::types::PyDict::new(m.py());
    kwargs.set_item("metaclass", ord_meta)?;
    let ord_cls = types
        .getattr("new_class")?
        .call(("Ordering", bases, kwargs), None)?;

    // nice repr/pickling
    ord_cls.setattr("__module__", m.name()?)?;

    // re-export
    m.add("Ordering", ord_cls)?;

    m.add_class::<PyCastKind>()?;
    m.add_function(wrap_pyfunction!(py_cast_kind, m)?)?;

    let cast_kind_class = m.getattr("CastKind")?;
    // Add singleton instances as class attributes
    cast_kind_class.setattr("EQUAL", PyCastKind::get_singleton(m.py(), CastKind::Equal))?;
    cast_kind_class.setattr(
        "IMPLICIT",
        PyCastKind::get_singleton(m.py(), CastKind::Implicit),
    )?;
    cast_kind_class.setattr(
        "LOSSLESS",
        PyCastKind::get_singleton(m.py(), CastKind::Lossless),
    )?;
    cast_kind_class.setattr(
        "DANGEROUS",
        PyCastKind::get_singleton(m.py(), CastKind::Dangerous),
    )?;
    cast_kind_class.setattr("NONE", PyCastKind::get_singleton(m.py(), CastKind::None))?;

    m.add_class::<PyCastKindIter>()?;
    m.add_function(pyo3::wrap_pyfunction!(_py_ck_iter, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(_py_ck_len, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(_py_ck_contains, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(_py_ck_instancecheck, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(_py_ck_subclasscheck, m)?)?;

    // create a metaclass: subclass of `type`
    // !! the whitespace in meta_src is critical and cannot be      !!
    // !! modified or Python gets angry about incorrect indentation !!
    let ck_meta_src = r#"
def _ck_make_meta(iter_impl, len_impl, contains_impl, instancecheck_impl, subclasscheck_impl):
  class CastKindMeta(type):
    def __iter__(cls):
      return iter_impl()
    def __len__(cls):
      return len_impl()
    def __contains__(cls, x):
      return contains_impl(x)
    def __instancecheck__(cls, inst):
      return instancecheck_impl(cls, inst)
    def __subclasscheck__(cls, subcls):
      return subclasscheck_impl(cls, subcls)
  return CastKindMeta
"#;
    let ck_filename = CString::new("castkind_meta.py").unwrap();
    let ck_module_name = CString::new("castkind_meta").unwrap();
    let ck_meta_mod = PyModule::from_code(
        m.py(),
        CString::new(ck_meta_src).unwrap().as_c_str(),
        ck_filename.as_c_str(),
        ck_module_name.as_c_str(),
    )?;
    let ck_meta = ck_meta_mod.getattr("_ck_make_meta")?.call1((
        m.getattr("_py_ck_iter")?,
        m.getattr("_py_ck_len")?,
        m.getattr("_py_ck_contains")?,
        m.getattr("_py_ck_instancecheck")?,
        m.getattr("_py_ck_subclasscheck")?,
    ))?;

    // Build `CastKind` as a subclass of PyCastKind, with that metaclass
    // let types = PyModule::import(m.py(), "types")?;
    let bases = pyo3::types::PyTuple::new(
        m.py(),
        [<PyCastKind as pyo3::PyTypeInfo>::type_object(m.py())],
    )?;
    let kwargs = pyo3::types::PyDict::new(m.py());
    kwargs.set_item("metaclass", ck_meta)?;
    let ck_cls = types
        .getattr("new_class")?
        .call(("CastKind", bases, kwargs), None)?;

    // nice repr/pickling
    ck_cls.setattr("__module__", m.name()?)?;

    // re-export
    m.add("CastKind", ck_cls)?;

    Ok(())
}
