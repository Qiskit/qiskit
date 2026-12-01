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

//! Python bindings for the quantum program's tensor domain.

use std::borrow::Cow;

use ndarray::{ArrayD, ArrayViewD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyIterator, PyList, PyNone, PyString, PyTuple, PyType};
use pyo3::{PyTypeInfo, intern};

use crate::tensor::{BitTensor, TensorError};

static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
static NORMALIZE_AXIS_TUPLE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static TABLES: PyOnceLock<Tables> = PyOnceLock::new();

fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    NUMPY
        .get_or_try_init(py, || py.import("numpy").map(Bound::unbind))
        .map(|module| module.bind(py))
}

fn value_error(err: TensorError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn immutable_error() -> PyErr {
    PyTypeError::new_err("a BitTensor is immutable, so it cannot be written to")
}

/// An elementwise ufunc on `bool` that has a packed implementation.
#[derive(Clone, Copy)]
enum Elementwise {
    Not,
    And,
    Or,
    Xor,
    Xnor,
    Less,
    Greater,
    LessEqual,
    GreaterEqual,
}

impl Elementwise {
    fn arity(self) -> usize {
        if matches!(self, Self::Not) { 1 } else { 2 }
    }

    fn apply(self, operands: &[Cow<'_, BitTensor>]) -> Result<BitTensor, TensorError> {
        use Elementwise::*;
        match (self, operands) {
            (Not, [a]) => Ok(a.not()),
            (And, [a, b]) => a.and(b),
            (Or, [a, b]) => a.or(b),
            (Xor, [a, b]) => a.xor(b),
            (Xnor, [a, b]) => Ok(a.xor(b)?.not()),
            (Less, [a, b]) => a.not().and(b),
            (Greater, [a, b]) => a.and(&b.not()),
            (LessEqual, [a, b]) => a.not().or(b),
            (GreaterEqual, [a, b]) => a.or(&b.not()),
            _ => unreachable!("the operand count is the arity of the ufunc"),
        }
    }
}

/// A ufunc reduction on `bool` that has a packed implementation.
#[derive(Clone, Copy)]
enum Reduction {
    Parity,
    Count,
}

/// A NumPy function that has a packed implementation.
#[derive(Clone, Copy)]
enum Function {
    ArrayEqual,
    BroadcastTo,
    CountNonzero,
    Sum,
}

/// A NumPy dispatch table.
struct Tables {
    ndarray: Py<PyAny>,
    ndarray_array_ufunc: Py<PyAny>,
    elementwise: Vec<(Py<PyAny>, Elementwise)>,
    reductions: Vec<(Py<PyAny>, Reduction)>,
    functions: Vec<(Py<PyAny>, Function)>,
}

fn tables(py: Python<'_>) -> PyResult<&Tables> {
    TABLES.get_or_try_init(py, || {
        let np = numpy(py)?;
        fn table<T: Copy>(
            np: &Bound<'_, PyModule>,
            entries: &[(&str, T)],
        ) -> PyResult<Vec<(Py<PyAny>, T)>> {
            entries
                .iter()
                .map(|&(name, op)| Ok((np.getattr(name)?.unbind(), op)))
                .collect()
        }
        use Elementwise::*;
        let ndarray = np.getattr("ndarray")?;
        Ok(Tables {
            ndarray_array_ufunc: ndarray.getattr("__array_ufunc__")?.unbind(),
            ndarray: ndarray.unbind(),
            // On `bool`, NumPy defines `add` as `or`, `multiply` as `and`, and so on.
            elementwise: table(
                np,
                &[
                    ("invert", Not),
                    ("logical_not", Not),
                    ("bitwise_and", And),
                    ("logical_and", And),
                    ("multiply", And),
                    ("minimum", And),
                    ("fmin", And),
                    ("bitwise_or", Or),
                    ("logical_or", Or),
                    ("add", Or),
                    ("maximum", Or),
                    ("fmax", Or),
                    ("bitwise_xor", Xor),
                    ("logical_xor", Xor),
                    ("not_equal", Xor),
                    ("equal", Xnor),
                    ("less", Less),
                    ("greater", Greater),
                    ("less_equal", LessEqual),
                    ("greater_equal", GreaterEqual),
                ],
            )?,
            // `not_equal` is absent because it has no identity, so NumPy refuses an empty axis.
            reductions: table(
                np,
                &[
                    ("bitwise_xor", Reduction::Parity),
                    ("logical_xor", Reduction::Parity),
                    ("add", Reduction::Count),
                ],
            )?,
            functions: table(
                np,
                &[
                    ("array_equal", Function::ArrayEqual),
                    ("broadcast_to", Function::BroadcastTo),
                    ("count_nonzero", Function::CountNonzero),
                    ("sum", Function::Sum),
                ],
            )?,
        })
    })
}

fn lookup<T: Copy>(table: &[(Py<PyAny>, T)], func: &Bound<'_, PyAny>) -> Option<T> {
    table.iter().find(|(f, _)| func.is(f)).map(|&(_, op)| op)
}

/// Return `array` packed.
///
/// The byte format is that of `numpy.packbits(array, axis=-1, bitorder="little")`, which does the
/// packing.
fn pack(array: &Bound<'_, PyArrayDyn<bool>>) -> PyResult<BitTensor> {
    let py = array.py();
    let shape = array.shape().to_vec();
    if shape.is_empty() {
        let bit = *array
            .readonly()
            .as_array()
            .first()
            .expect("a 0-d array has one element");
        return BitTensor::from_bools([bit], &[]).map_err(value_error);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "axis"), -1)?;
    kwargs.set_item(intern!(py, "bitorder"), intern!(py, "little"))?;
    let np = numpy(py)?;
    let packed = np.call_method(intern!(py, "packbits"), (array,), Some(&kwargs))?;
    // `packbits` keeps the memory order of its input, and the bytes are needed in C order.
    let packed = np
        .call_method1(intern!(py, "ascontiguousarray"), (packed,))?
        .cast_into::<PyArrayDyn<u8>>()?;
    let bytes = packed.readonly().as_slice()?.to_vec();
    Ok(BitTensor::new(bytes, shape))
}

/// Return `other` as a [`BitTensor`], or `None` if it is neither one nor array-like over `bool`.
///
/// A `BitTensor` is borrowed, and anything else is packed.
fn coerce<'a>(other: &'a Bound<'_, PyAny>) -> PyResult<Option<Cow<'a, BitTensor>>> {
    if let Ok(other) = other.cast::<PyBitTensor>() {
        return Ok(Some(Cow::Borrowed(&other.get().0)));
    }
    let array = numpy(other.py())?.call_method1(intern!(other.py(), "asarray"), (other,))?;
    match array.cast::<PyArrayDyn<bool>>() {
        Ok(array) => Ok(Some(Cow::Owned(pack(array)?))),
        Err(_) => Ok(None),
    }
}

/// Return `bits` as a Python object, which is a NumPy `bool` scalar if it has no axes.
///
/// This matches NumPy, whose ufuncs and reductions return a scalar rather than a 0-d array.
fn wrap(py: Python<'_>, bits: BitTensor) -> PyResult<Bound<'_, PyAny>> {
    if bits.shape().is_empty() {
        let bit = bits.to_bool_vec()[0];
        return numpy(py)?.getattr(intern!(py, "bool_"))?.call1((bit,));
    }
    Ok(Bound::new(py, PyBitTensor(bits))?.into_any())
}

/// Return `axis` as a list of distinct axes of a tensor of `ndim` axes, where `None` is all of
/// them.
///
/// Raises NumPy's `AxisError` for an axis out of bounds, and `ValueError` for a repeated one.
fn normalize_axes(axis: &Bound<'_, PyAny>, ndim: usize) -> PyResult<Vec<usize>> {
    if axis.is_none() {
        return Ok((0..ndim).collect());
    }
    NORMALIZE_AXIS_TUPLE
        .import(axis.py(), "numpy.lib.array_utils", "normalize_axis_tuple")?
        .call1((axis, ndim))?
        .extract()
}

/// An `axis` argument, which is an index or anything else NumPy accepts, such as a tuple or `None`.
#[derive(FromPyObject)]
enum AxisArg<'py> {
    Index(isize),
    Other(Bound<'py, PyAny>),
}

/// Return `shape` as a list of sizes, or `None` if it is neither a size nor a sequence of them.
fn shape_arg(shape: &Bound<'_, PyAny>) -> Option<Vec<usize>> {
    shape
        .extract::<usize>()
        .map(|size| vec![size])
        .or_else(|_| shape.extract())
        .ok()
}

/// Return the XOR-reduction of `bits` over `axes`, with those axes removed.
fn parity(bits: &BitTensor, axes: &[usize]) -> BitTensor {
    let mut axes = axes.to_vec();
    // Reduce from the last axis down so that removing one does not shift the rest.
    axes.sort_unstable_by(|a, b| b.cmp(a));
    axes.into_iter()
        .fold(bits.clone(), |reduced, axis| reduced.parity(axis))
}

/// Return the number of set bits in `bits` over `axes`, or `None` unless `axes` is every axis or
/// only the last one.
///
/// The result has NumPy's dtype for a count, `int64`, and is a scalar if no axes remain.
fn count<'py>(
    py: Python<'py>,
    bits: &BitTensor,
    axes: &[usize],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let ndim = bits.shape().len();
    if axes.len() == ndim {
        let total: u64 = bits.popcount().map(u64::from).sum();
        return Ok(Some(
            numpy(py)?.getattr(intern!(py, "int64"))?.call1((total,))?,
        ));
    }
    if axes == [ndim - 1] {
        let counts: Vec<i64> = bits.popcount().map(i64::from).collect();
        let counts = ArrayD::from_shape_vec(IxDyn(&bits.shape()[..ndim - 1]), counts)
            .expect("one count per row");
        return Ok(Some(counts.into_pyarray(py).into_any()));
    }
    Ok(None)
}

/// Return the result of a packed reduction, or `None` if it needs NumPy's implementation.
fn reduce<'py>(
    reduction: Reduction,
    inputs: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = inputs.py();
    if inputs.len() != 1 {
        return Ok(None);
    }
    let input = inputs.get_item(0)?;
    let Ok(input) = input.cast::<PyBitTensor>() else {
        return Ok(None);
    };
    let bits = &input.get().0;
    // NumPy accepts an integer axis of 0 or -1 for a 0-d array, so 0-d arrays are left to it.
    if bits.shape().is_empty() {
        return Ok(None);
    }
    // NumPy's default axis for a ufunc reduction is the first.
    let mut axis = 0usize.into_pyobject(py)?.into_any();
    for (key, value) in kwargs.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "axis" => axis = value,
            "dtype" | "out" if value.is_none() => {}
            "keepdims" if !value.is_truthy()? => {}
            _ => return Ok(None),
        }
    }
    let axes = normalize_axes(&axis, bits.shape().len())?;
    match reduction {
        Reduction::Parity => wrap(py, parity(bits, &axes)).map(Some),
        Reduction::Count => count(py, bits, &axes),
    }
}

/// Return whether `x` is of a foreign type that overrides ufuncs itself, so that this class should
/// defer to it.
fn overrides_ufuncs(x: &Bound<'_, PyAny>, tables: &Tables) -> PyResult<bool> {
    if x.is_instance_of::<PyBitTensor>() {
        return Ok(false);
    }
    Ok(x.get_type()
        .getattr_opt(intern!(x.py(), "__array_ufunc__"))?
        .is_some_and(|attr| !attr.is(&tables.ndarray_array_ufunc)))
}

/// Return `x` with every `BitTensor` in it unpacked to a `bool` array.
///
/// Lists and tuples are searched, since NumPy functions take a sequence of arrays as one of those.
fn unpack<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    if x.is_instance_of::<PyBitTensor>() {
        return numpy(py)?.call_method1(intern!(py, "asarray"), (x,));
    }
    let items = |seq: Bound<'py, PyIterator>| -> PyResult<Vec<Bound<'py, PyAny>>> {
        seq.map(|item| unpack(&item?)).collect()
    };
    if let Ok(list) = x.cast::<PyList>() {
        return Ok(PyList::new(py, items(list.try_iter()?)?)?.into_any());
    }
    if let Ok(tuple) = x.cast::<PyTuple>() {
        return Ok(PyTuple::new(py, items(tuple.try_iter()?)?)?.into_any());
    }
    Ok(x.clone())
}

/// Return `kwargs` with every `BitTensor` in its values unpacked, as [`unpack`] does.
fn unpack_kwargs<'py>(kwargs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let unpacked = PyDict::new(kwargs.py());
    for (key, value) in kwargs.iter() {
        unpacked.set_item(key, unpack(&value)?)?;
    }
    Ok(unpacked)
}

/// Bind `args` and `kwargs` to the parameters `names`, or return `None` if they do not fit.
///
/// A call that does not fit goes to NumPy's own implementation, which reports the error.
fn bind<'py, const N: usize>(
    names: [&str; N],
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
) -> PyResult<Option<[Option<Bound<'py, PyAny>>; N]>> {
    if args.len() > N {
        return Ok(None);
    }
    let mut bound: [Option<Bound<'py, PyAny>>; N] = std::array::from_fn(|_| None);
    for (slot, arg) in bound.iter_mut().zip(args.iter()) {
        *slot = Some(arg);
    }
    for (key, value) in kwargs.iter() {
        let key = key.extract::<String>()?;
        let Some(index) = names.iter().position(|name| *name == key) else {
            return Ok(None);
        };
        if bound[index].replace(value).is_some() {
            return Ok(None);
        }
    }
    Ok(Some(bound))
}

/// A dense array of bits, stored packed eight to a byte along the last axis.
///
/// Bit ``i`` of a row is bit ``i % 8`` of byte ``i // 8`` of that row, least significant first,
/// which is ``numpy.packbits(..., axis=-1, bitorder="little")``. Each row starts on a byte
/// boundary, and the padding bits of a row's final byte are zero.
///
/// This class behaves as a read-only NumPy ``bool`` array. Every operator, and every NumPy ufunc
/// and function, gives the result NumPy gives for the unpacked bools. Where a packed
/// implementation exists, it runs on the packed bytes and returns a ``BitTensor``. Otherwise the
/// tensor is unpacked and NumPy's own implementation runs, returning an ``ndarray``.
///
/// The packed implementations are:
///
/// * ``&``, ``|``, ``^``, ``~``, ``==``, ``!=``, ``<``, ``<=``, ``>`` and ``>=``, and on
///   ``bool``, ``+`` and ``*``, which are ``or`` and ``and``.
/// * The ufuncs behind those operators, their ``logical_*`` forms, and ``minimum``,
///   ``maximum``, ``fmin`` and ``fmax``.
/// * ``numpy.bitwise_xor.reduce`` and ``numpy.logical_xor.reduce`` over any axes, which is
///   :meth:`parity`.
/// * ``numpy.sum``, ``numpy.add.reduce`` and ``numpy.count_nonzero`` over every axis or the last
///   one.
/// * ``numpy.broadcast_to`` and ``numpy.array_equal``.
///
/// The other operand of a packed operation is a ``BitTensor`` or anything ``numpy.asarray``
/// makes a ``bool`` array of, which is packed first. A result with no axes is a NumPy ``bool``
/// scalar, as it is for an ``ndarray``.
///
/// ``numpy.asarray`` unpacks to a ``bool`` array, which is always a copy. The packed bytes are
/// available without a copy through :attr:`packed`.
#[pyclass(
    name = "BitTensor",
    module = "qiskit._accelerate.quantum_program",
    frozen
)]
#[derive(Clone, Debug)]
pub struct PyBitTensor(pub BitTensor);

impl PyBitTensor {
    /// Return the NumPy ufunc `name` applied to this tensor and `other`, in the order the
    /// operator was written.
    fn binary<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        name: &Bound<'py, PyString>,
        reflected: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        // An operand that opts out of ufuncs handles the operator itself.
        if other
            .getattr_opt(intern!(py, "__array_ufunc__"))?
            .is_some_and(|attr| attr.is_none())
        {
            return Ok(py.NotImplemented().into_bound(py));
        }
        let ufunc = numpy(py)?.getattr(name)?;
        if reflected {
            ufunc.call1((other, slf))
        } else {
            ufunc.call1((slf, other))
        }
    }

    /// Return the NumPy ufunc `name` applied to this tensor.
    fn unary<'py>(
        slf: &Bound<'py, Self>,
        name: &Bound<'py, PyString>,
    ) -> PyResult<Bound<'py, PyAny>> {
        numpy(slf.py())?.getattr(name)?.call1((slf,))
    }
}

#[pymethods]
impl PyBitTensor {
    /// Pack an array-like of ``bool``.
    ///
    /// Args:
    ///     array: The bits, of any shape. The last axis is the one packed.
    ///
    /// Returns:
    ///     A tensor of the same shape as ``array``.
    ///
    /// Raises:
    ///     TypeError: If ``numpy.asarray(array)`` does not have dtype ``bool``.
    #[staticmethod]
    fn from_bools(array: &Bound<'_, PyAny>) -> PyResult<Self> {
        match coerce(array)? {
            Some(bits) => Ok(Self(bits.into_owned())),
            None => Err(PyTypeError::new_err(
                "BitTensor.from_bools takes an array-like of bool",
            )),
        }
    }

    /// The logical shape, whose last axis counts bits rather than bytes.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.shape())
    }

    /// The number of axes.
    #[getter]
    fn ndim(&self) -> usize {
        self.0.shape().len()
    }

    /// The number of bits.
    #[getter]
    fn size(&self) -> usize {
        self.0.shape().iter().product()
    }

    /// The dtype of the unpacked array, ``bool``.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        numpy(py)?.call_method1(intern!(py, "dtype"), ("bool",))
    }

    /// The number of bits in one row, which is the size of the last axis.
    #[getter]
    fn num_bits(&self) -> usize {
        self.0.num_bits()
    }

    /// The number of bytes the packed bits occupy.
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.as_bytes().len()
    }

    /// A read-only ``uint8`` view of the packed bytes, shaped ``(*shape[:-1], bytes_per_row)``.
    ///
    /// The view shares memory with this tensor and keeps it alive.
    #[getter]
    fn packed<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArrayDyn<u8>> {
        let bits = &slf.get().0;
        let mut shape = bits.shape().to_vec();
        if let Some(axis) = shape.last_mut() {
            *axis = bits.bytes_per_row();
        }
        let view = ArrayViewD::from_shape(IxDyn(&shape), bits.as_bytes())
            .expect("the packed bytes fill the packed shape");
        // SAFETY: the bytes belong to the `BitTensor` inside `slf`, which becomes the base of the
        // array. The class is frozen, so the `BitTensor` is never mutated or moved out, and its
        // buffer is neither reallocated nor freed while the base is alive.
        let array = unsafe { PyArrayDyn::borrow_from_array(&view, slf.clone().into_any()) };
        let array = array.readwrite().make_nonwriteable();
        (*array).clone()
    }

    /// Return the XOR-reduction over ``axis``, with those axes removed.
    ///
    /// This is ``numpy.bitwise_xor.reduce(self, axis=axis)``.
    ///
    /// Args:
    ///     axis: An axis, a tuple of axes, or ``None`` for every axis. The default is the last
    ///         axis, which gives the parity of each row.
    ///
    /// Returns:
    ///     A ``BitTensor``, or a NumPy ``bool`` scalar if no axes remain.
    #[pyo3(signature = (axis=AxisArg::Index(-1)))]
    fn parity<'py>(slf: &Bound<'py, Self>, axis: AxisArg<'py>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let axis = match axis {
            AxisArg::Index(index) => index.into_pyobject(py)?.into_any(),
            AxisArg::Other(axis) => axis,
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "axis"), axis)?;
        numpy(py)?.getattr(intern!(py, "bitwise_xor"))?.call_method(
            intern!(py, "reduce"),
            (slf,),
            Some(&kwargs),
        )
    }

    /// Return this tensor broadcast to ``shape``, right aligning the shapes.
    ///
    /// Args:
    ///     shape: A size, or a sequence of sizes.
    ///
    /// Returns:
    ///     A tensor of shape ``shape``.
    ///
    /// Raises:
    ///     ValueError: If this tensor cannot be broadcast to ``shape``.
    fn broadcast_to(&self, shape: &Bound<'_, PyAny>) -> PyResult<Self> {
        let shape = shape_arg(shape)
            .ok_or_else(|| PyValueError::new_err("a shape is a size or a sequence of sizes"))?;
        self.0.broadcast_to(&shape).map(Self).map_err(value_error)
    }

    /// Unpack to a ``bool`` array of the logical shape.
    ///
    /// Args:
    ///     dtype: The dtype of the returned array, ``bool`` if ``None``.
    ///     copy: Must not be ``False``, since unpacking always allocates.
    ///
    /// Returns:
    ///     A new array of shape :attr:`shape`.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        slf: &Bound<'py, Self>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "a BitTensor is packed, so unpacking it to an array is always a copy",
            ));
        }
        let bits = &slf.get().0;
        let unpacked = if bits.shape().is_empty() {
            ArrayD::from_shape_vec(IxDyn(&[]), bits.to_bool_vec())
                .expect("a 0-d tensor has one bit")
                .into_pyarray(py)
                .into_any()
        } else {
            // `unpackbits` reads the documented byte format, and its `uint8` output of zeros and
            // ones is reinterpreted as `bool` without a copy.
            let np = numpy(py)?;
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "axis"), -1)?;
            kwargs.set_item(intern!(py, "count"), bits.num_bits())?;
            kwargs.set_item(intern!(py, "bitorder"), intern!(py, "little"))?;
            np.call_method(
                intern!(py, "unpackbits"),
                (Self::packed(slf.clone()),),
                Some(&kwargs),
            )?
            .call_method1(intern!(py, "view"), (np.getattr(intern!(py, "bool_"))?,))?
        };
        match dtype {
            None => Ok(unpacked),
            Some(dtype) => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("copy", false)?;
                unpacked.call_method("astype", (dtype,), Some(&kwargs))
            }
        }
    }

    /// Run a NumPy ufunc on the packed bytes if there is a packed implementation, and on the
    /// unpacked bools otherwise.
    #[pyo3(signature = (ufunc, method, *inputs, **kwargs))]
    fn __array_ufunc__<'py>(
        &self,
        ufunc: &Bound<'py, PyAny>,
        method: &str,
        inputs: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = ufunc.py();
        let tables = tables(py)?;
        let out = match kwargs {
            Some(kwargs) => kwargs.get_item(intern!(py, "out"))?,
            None => None,
        };
        let outputs = match &out {
            Some(out) => out.try_iter()?.collect::<PyResult<Vec<_>>>()?,
            None => vec![],
        };
        for x in inputs.iter().chain(outputs.iter().cloned()) {
            if overrides_ufuncs(&x, tables)? {
                return Ok(py.NotImplemented().into_bound(py));
            }
        }
        // `at` writes into its first input, as `out` writes into its outputs.
        if outputs.iter().any(|x| x.is_instance_of::<PyBitTensor>())
            || (method == "at" && inputs.get_item(0)?.is_instance_of::<PyBitTensor>())
        {
            return Err(immutable_error());
        }

        if method == "__call__"
            && kwargs.is_none_or(|kwargs| kwargs.is_empty())
            && let Some(op) = lookup(&tables.elementwise, ufunc)
            && inputs.len() == op.arity()
        {
            let inputs: Vec<_> = inputs.iter().collect();
            let operands = inputs
                .iter()
                .map(|x| coerce(x))
                .collect::<PyResult<Option<Vec<_>>>>()?;
            if let Some(operands) = operands {
                return wrap(py, op.apply(&operands).map_err(value_error)?);
            }
        }
        if method == "reduce"
            && let Some(reduction) = lookup(&tables.reductions, ufunc)
            && let Some(result) = reduce(reduction, inputs, kwargs)?
        {
            return Ok(result);
        }
        ufunc
            .getattr(method)?
            .call(unpack(inputs)?.cast_into::<PyTuple>()?, kwargs)
    }

    /// Run a NumPy function on the packed bytes if there is a packed implementation, and on the
    /// unpacked bools otherwise.
    fn __array_function__<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        types: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = func.py();
        let tables = tables(py)?;
        let ours = PyBitTensor::type_object(py);
        for ty in types.try_iter()? {
            let ty = ty?;
            let ty = ty.cast::<PyType>()?;
            if !(ty.is_subclass(ours.as_any())? || ty.is_subclass(tables.ndarray.bind(py))?) {
                return Ok(py.NotImplemented().into_bound(py));
            }
        }
        match lookup(&tables.functions, func) {
            Some(Function::ArrayEqual) => {
                if let Some([Some(a1), Some(a2), _]) =
                    bind(["a1", "a2", "equal_nan"], args, kwargs)?
                    && let (Some(a1), Some(a2)) = (coerce(&a1)?, coerce(&a2)?)
                {
                    return Ok(PyBool::new(py, a1 == a2).to_owned().into_any());
                }
            }
            Some(Function::BroadcastTo) => {
                if let Some([Some(array), Some(shape), _]) =
                    bind(["array", "shape", "subok"], args, kwargs)?
                    && let Ok(array) = array.cast::<PyBitTensor>()
                    && let Some(shape) = shape_arg(&shape)
                {
                    let bits = array.get().0.broadcast_to(&shape).map_err(value_error)?;
                    return Ok(Bound::new(py, Self(bits))?.into_any());
                }
            }
            Some(Function::CountNonzero) => {
                if let Some([Some(a), axis, keepdims]) =
                    bind(["a", "axis", "keepdims"], args, kwargs)?
                    && let Ok(a) = a.cast::<PyBitTensor>()
                    && !a.get().0.shape().is_empty()
                    && !keepdims
                        .map(|k| k.is_truthy())
                        .transpose()?
                        .unwrap_or(false)
                {
                    let bits = &a.get().0;
                    let axes = match axis {
                        Some(axis) => normalize_axes(&axis, bits.shape().len())?,
                        None => (0..bits.shape().len()).collect(),
                    };
                    if let Some(result) = count(py, bits, &axes)? {
                        return Ok(result);
                    }
                }
            }
            Some(Function::Sum) => {
                let names = ["a", "axis", "dtype", "out", "keepdims", "initial", "where"];
                if let Some([Some(a), axis, rest @ ..]) = bind(names, args, kwargs)? {
                    // `reduce` takes the arguments of `numpy.add.reduce`, and refuses any it has
                    // no packed implementation for.
                    let reduce_kwargs = PyDict::new(py);
                    let axis = axis.unwrap_or_else(|| PyNone::get(py).to_owned().into_any());
                    reduce_kwargs.set_item(intern!(py, "axis"), axis)?;
                    for (name, value) in names[2..].iter().zip(rest) {
                        if let Some(value) = value {
                            reduce_kwargs.set_item(name, value)?;
                        }
                    }
                    let inputs = PyTuple::new(py, [a])?;
                    if let Some(result) = reduce(Reduction::Count, &inputs, Some(&reduce_kwargs))? {
                        return Ok(result);
                    }
                }
            }
            None => {}
        }
        // Some of NumPy's implementations index or call methods on an argument that has `ndim`,
        // so every tensor is unpacked before the call rather than left to `__array__`.
        func.getattr(intern!(py, "_implementation"))?.call(
            unpack(args)?.cast_into::<PyTuple>()?,
            Some(&unpack_kwargs(kwargs)?),
        )
    }

    /// Return the truth value of a tensor of one bit.
    ///
    /// Raises:
    ///     ValueError: If this tensor does not have exactly one bit, as for an ``ndarray``.
    fn __bool__(&self) -> PyResult<bool> {
        match self.size() {
            1 => Ok(self.0.to_bool_vec()[0]),
            0 => Err(PyValueError::new_err(
                "The truth value of an empty array is ambiguous. Use `array.size > 0` to check \
                 that an array is not empty.",
            )),
            _ => Err(PyValueError::new_err(
                "The truth value of an array with more than one element is ambiguous. Use \
                 numpy.any or numpy.all.",
            )),
        }
    }

    /// Return the size of the first axis.
    ///
    /// Raises:
    ///     TypeError: If this tensor has no axes.
    fn __len__(&self) -> PyResult<usize> {
        self.0
            .shape()
            .first()
            .copied()
            .ok_or_else(|| PyTypeError::new_err("len() of unsized object"))
    }

    /// Return the size of this object in bytes, including the packed buffer.
    ///
    /// The buffer is counted in full even when another tensor shares it.
    fn __sizeof__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        let base: usize = PyAny::type_object(slf.py())
            .call_method1("__sizeof__", (slf,))?
            .extract()?;
        Ok(base + slf.get().0.as_bytes().len())
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let bits = &slf.get().0;
        if bits.shape().iter().product::<usize>() == 0 {
            return Ok(format!(
                "BitTensor([], shape={})",
                slf.getattr(intern!(py, "shape"))?.repr()?
            ));
        }
        let np = numpy(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("separator", ", ")?;
        kwargs.set_item("prefix", "BitTensor(")?;
        let unpacked = np.call_method1(intern!(py, "asarray"), (slf,))?;
        let body = np.call_method("array2string", (unpacked,), Some(&kwargs))?;
        Ok(format!("BitTensor({body})"))
    }

    // Comparisons. `==` is elementwise, as for an `ndarray`, so this class is unhashable.

    fn __eq__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "equal"), false)
    }

    fn __ne__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "not_equal"), false)
    }

    fn __lt__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "less"), false)
    }

    fn __le__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "less_equal"), false)
    }

    fn __gt__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "greater"), false)
    }

    fn __ge__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "greater_equal"), false)
    }

    // Binary operators, each the NumPy ufunc of the same name. The class is immutable, so there
    // are no in-place operators, and Python rebinds the name to the result instead.

    fn __and__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "bitwise_and"), false)
    }

    fn __rand__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "bitwise_and"), true)
    }

    fn __or__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "bitwise_or"), false)
    }

    fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "bitwise_or"), true)
    }

    fn __xor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "bitwise_xor"), false)
    }

    fn __rxor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "bitwise_xor"), true)
    }

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "add"), false)
    }

    fn __radd__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "add"), true)
    }

    fn __sub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "subtract"), false)
    }

    fn __rsub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "subtract"), true)
    }

    fn __mul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "multiply"), false)
    }

    fn __rmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "multiply"), true)
    }

    fn __matmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "matmul"), false)
    }

    fn __rmatmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "matmul"), true)
    }

    fn __truediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "true_divide"), false)
    }

    fn __rtruediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "true_divide"), true)
    }

    fn __floordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "floor_divide"), false)
    }

    fn __rfloordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "floor_divide"), true)
    }

    fn __mod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "remainder"), false)
    }

    fn __rmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "remainder"), true)
    }

    fn __divmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "divmod"), false)
    }

    fn __rdivmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "divmod"), true)
    }

    fn __pow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        modulo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !modulo.is_none() {
            return Ok(slf.py().NotImplemented().into_bound(slf.py()));
        }
        Self::binary(slf, other, intern!(slf.py(), "power"), false)
    }

    fn __rpow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        modulo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !modulo.is_none() {
            return Ok(slf.py().NotImplemented().into_bound(slf.py()));
        }
        Self::binary(slf, other, intern!(slf.py(), "power"), true)
    }

    fn __lshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "left_shift"), false)
    }

    fn __rlshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "left_shift"), true)
    }

    fn __rshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "right_shift"), false)
    }

    fn __rrshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Self::binary(slf, other, intern!(slf.py(), "right_shift"), true)
    }

    // Unary operators.

    fn __invert__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::unary(slf, intern!(slf.py(), "invert"))
    }

    fn __neg__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::unary(slf, intern!(slf.py(), "negative"))
    }

    fn __pos__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::unary(slf, intern!(slf.py(), "positive"))
    }

    fn __abs__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::unary(slf, intern!(slf.py(), "absolute"))
    }
}

#[pymodule(submodule, module = "qiskit._accelerate", name = "quantum_program")]
pub mod quantum_program_mod {
    #[pymodule_export]
    use super::PyBitTensor;
}
