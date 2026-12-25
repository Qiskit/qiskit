.. _capi-classical-expressions:

=====================
Classical Expressions
=====================

The Qiskit C API provides functions to inspect classical expressions, such as conditions
retrieved from the control-flow API. Use :c:func:`qk_expr_from_clbit` or
:c:func:`qk_expr_from_register` to create a variable expression that wraps a classical
bit or register. Free expressions created by these constructors with :c:func:`qk_expr_free`.

Variables within an expression come in two forms: standalone variables, which own their storage and have a name, and legacy type variables,
which wrap a classical bit or a classical register of a containing circuit. Use :c:func:`qk_var_kind` to tell them apart, and
:c:func:`qk_var_clbit` or :c:func:`qk_var_register` to trace an old-style variable back to its source.

Accessors that return pointers to nodes within an expression tree return borrowed pointers.
These are valid for the lifetime of the parent expression and must not be freed by the caller.

Data Types
==========

.. doxygenenum:: QkExprNodeKind

.. doxygenenum:: QkExprType

.. doxygenenum:: QkVarKind

.. doxygenstruct:: QkExprTypeInfo
    :members:

.. doxygenenum:: QkUnaryOpType

.. doxygenstruct:: QkUnaryExprInfo
    :members:

.. doxygenenum:: QkBinaryOpType

.. doxygenstruct:: QkBinaryExprInfo
    :members:

.. doxygenstruct:: QkCastExprInfo
    :members:

.. doxygenstruct:: QkIndexExprInfo
    :members:

.. doxygenenum:: QkDurationType

.. doxygenunion:: QkDurationValue

.. doxygenstruct:: QkDurationInfo
    :members:

.. doxygenstruct:: QkBigUint
    :members:


Functions
=========

.. doxygengroup:: QkClassicalExpressions
    :members:
    :content-only:



