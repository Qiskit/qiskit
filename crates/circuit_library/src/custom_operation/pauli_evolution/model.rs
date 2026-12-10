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

use std::{result, sync::Arc};

use nalgebra::DMatrix;
use ndarray::Array2;
use num_complex::Complex64;
use qiskit_circuit::{
    operations::Param,
    parameter::{parameter_expression::ParameterExpression, symbol_expr::Value},
};
use qiskit_quantum_info::sparse_observable::{MatrixError, SparseObservable};
use thiserror::Error;

/// A specialized [`Result`](result::Result) type for [`PauliEvolution`] operations.
pub type Result<T> = result::Result<T, PauliEvolutionError>;

/// The error type for [`PauliEvolution`] operations.
#[derive(Debug, Error)]
pub enum PauliEvolutionError {
    #[error("operator list is empty")]
    OperatorEmpty,
    #[error("operator has mismatched qubit count")]
    OperatorMismatch,
    #[error("operator has complex coefficients")]
    OperatorComplex,
    #[error("time param is missing")]
    TimeMissing,
    #[error("time param not float or expression")]
    TimeInvalid,
    #[error("time param not evaluated")]
    TimeNotEvaluated,
    #[error("matrix error")]
    Matrix(#[from] MatrixError),
}

/// Time-evolution of an operator.
///
/// For an operator **H** and time **t**, this gate represents the unitary
/// **U(t) = e<sup>-itH</sup>**.
#[derive(Debug, Clone, PartialEq)]
pub struct PauliEvolution {
    operators: Vec<SparseObservable>,
    time: ComparableParam,
    label: Option<String>,
}

impl PauliEvolution {
    /// Construct a [`PauliEvolution`] with an `operator` and `time` parameter.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///     - `operator` has complex coefficients.
    ///     - `time` isn't a float or expression.
    pub fn new(operator: SparseObservable, time: Param) -> Result<Self> {
        Self::builder().operator(operator).time(time).build()
    }

    /// Create a [`PauliEvolutionBuilder`].
    pub fn builder() -> PauliEvolutionBuilder {
        PauliEvolutionBuilder::default()
    }

    /// Returns a reference to the list of operators.
    pub fn operators(&self) -> &[SparseObservable] {
        &self.operators
    }

    /// Set the list of non-commuting `operators`.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///     - `operators` contains complex coefficients.
    ///     - `operators` has mismatched qubit counts.
    ///     - `operators` is empty.
    pub fn set_operators(
        &mut self,
        operators: impl IntoIterator<Item = SparseObservable>,
    ) -> Result<()> {
        let operators: Vec<_> = operators.into_iter().collect();
        validate_operators(&operators)?;
        self.operators = operators;
        Ok(())
    }

    /// Returns a reference to the time parameter.
    pub fn time(&self) -> &Param {
        &self.time.0
    }

    /// Set the `time` parameter.
    ///
    /// # Errors
    ///
    /// Returns an error if `time` isn't a float or expression.
    pub fn set_time(&mut self, time: Param) -> Result<()> {
        validate_time(&time)?;
        self.time = ComparableParam(time);
        Ok(())
    }

    /// Returns a reference to the label if present.
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Set the `label`.
    pub fn set_label(&mut self, label: Option<String>) {
        self.label = label
    }

    /// Inverse the evolution by negating `time` parameter.
    pub fn inverse(&mut self) {
        match &mut self.time.0 {
            Param::ParameterExpression(time) => {
                *time = Arc::new(time.neg());
            }
            Param::Float(time) => {
                *time *= -1.0;
            }
            _ => {
                unreachable!();
            }
        }
    }

    /// Raise the evolution to the `exponent` power.
    pub fn power(&mut self, exponent: f64) {
        match &mut self.time.0 {
            Param::ParameterExpression(time) => {
                let exponent = ParameterExpression::from_f64(exponent);
                let raised = time.mul(&exponent).expect("exponent has empty name map");
                *time = Arc::new(raised);
            }
            Param::Float(time) => {
                *time *= exponent;
            }
            _ => {
                unreachable!()
            }
        }
    }

    /// Expand the [`PauliEvolution`] into its dense matrix form.
    ///
    /// See [`SparseObservable::to_matrix`].
    ///
    /// # Errors
    ///
    /// Returns an error if `time` isn't evaluated or the `operator` can't be
    /// expanded into its dense matrix form.
    pub fn to_matrix(&self) -> Result<Array2<Complex64>> {
        dbg!(&self.time);
        let time = evaluate_time(self.time())?;

        let first = self
            .operators()
            .first()
            .expect("should have an operator")
            .clone();

        let sum = self
            .operators()
            .iter()
            .skip(1)
            .fold(first, |sum, o| sum + o);

        let matrix = sum.to_matrix().map_err(PauliEvolutionError::from)?;
        let matrix = evolve_matrix(&matrix, time);
        Ok(matrix)
    }

    /// Decomposes `PauliEvolution` into its owned components.
    pub fn into_parts(self) -> PauliEvolutionParts {
        PauliEvolutionParts {
            operators: self.operators,
            time: self.time.0,
            label: self.label,
        }
    }
}

#[derive(Debug, Clone)]
struct ComparableParam(Param);

impl PartialEq for ComparableParam {
    fn eq(&self, other: &Self) -> bool {
        let Self(a) = self;
        let Self(b) = other;

        match (a, b) {
            (Param::Float(a), Param::Float(b)) => a == b,
            (Param::ParameterExpression(a), Param::ParameterExpression(b)) => a == b,
            _ => false,
        }
    }
}

/// Builder for [`PauliEvolution`].
#[derive(Debug, Default, Clone)]
pub struct PauliEvolutionBuilder {
    operators: Vec<SparseObservable>,
    time: Option<Param>,
    label: Option<String>,
}

impl PauliEvolutionBuilder {
    /// Create a new, empty [`PauliEvolutionBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an `operator` to the list of non-commuting operators.
    pub fn operator(mut self, operator: SparseObservable) -> Self {
        self.operators.push(operator);
        self
    }

    /// Set the `time` parameter.
    pub fn time(mut self, param: Param) -> Self {
        self.time = Some(param);
        self
    }

    /// Set the `label`.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Build the [`PauliEvolution`].
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///     - the operator list is empty.
    ///     - the operator list has mixed qubit counts.
    ///     - the operator list has complex coefficients.
    ///     - the time param is missing.
    ///     - the time param is not a float or expression.
    pub fn build(self) -> Result<PauliEvolution> {
        validate_operators(&self.operators)?;

        let Some(time) = self.time else {
            return Err(PauliEvolutionError::TimeMissing);
        };

        validate_time(&time)?;
        let time = ComparableParam(time);

        Ok(PauliEvolution {
            operators: self.operators,
            time,
            label: self.label,
        })
    }
}

fn validate_operators(operators: &[SparseObservable]) -> Result<()> {
    if operators.is_empty() {
        Err(PauliEvolutionError::OperatorEmpty)
    } else if has_mismatch(operators) {
        Err(PauliEvolutionError::OperatorMismatch)
    } else if has_complex(operators) {
        Err(PauliEvolutionError::OperatorComplex)
    } else {
        Ok(())
    }
}

fn has_mismatch(operators: &[SparseObservable]) -> bool {
    operators
        .windows(2)
        .any(|w| w[0].num_qubits() != w[1].num_qubits())
}

fn has_complex(operators: &[SparseObservable]) -> bool {
    operators
        .iter()
        .any(|o| o.coeffs().iter().any(|c| c.im != 0.0))
}

fn validate_time(time: &Param) -> Result<()> {
    if matches!(time, Param::Float(_) | Param::ParameterExpression(_)) {
        Ok(())
    } else {
        Err(PauliEvolutionError::TimeInvalid)
    }
}

/// The owned components of a [`PauliEvolution`].
#[derive(Debug, Clone)]
pub struct PauliEvolutionParts {
    /// The list of non-commuting operators.
    pub operators: Vec<SparseObservable>,
    /// The time parameter.
    pub time: Param,
    /// The label, if present.
    pub label: Option<String>,
}

fn evaluate_time(time: &Param) -> Result<f64> {
    match time {
        Param::ParameterExpression(time) => evaluate_time_expr(time),
        Param::Float(time) => Ok(*time),
        _ => Err(PauliEvolutionError::TimeNotEvaluated),
    }
}

fn evaluate_time_expr(time: &ParameterExpression) -> Result<f64> {
    match time.try_to_value(false) {
        Ok(Value::Real(time)) => Ok(time),
        Ok(Value::Int(time)) => Ok(time as f64),
        _ => Err(PauliEvolutionError::TimeNotEvaluated),
    }
}

fn evolve_matrix(matrix: &Array2<Complex64>, time: f64) -> Array2<Complex64> {
    debug_assert!(matrix.is_square());

    let minus_i_time = Complex64::new(0.0, -time);
    let row_major_elems = matrix.iter().map(|element| element * minus_i_time);

    let dim = matrix.nrows();
    let matrix = DMatrix::from_row_iterator(dim, dim, row_major_elems);

    let matrix = matrix.exp();
    Array2::from_shape_fn((dim, dim), |(row, col)| matrix[(row, col)])
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use ndarray::ArrayView2;
    use num_complex::c64;
    use qiskit_circuit::{
        operations::StandardGate, parameter::parameter_expression::ParameterExpression,
    };
    use qiskit_quantum_info::sparse_observable::BitTerm;

    use super::*;

    #[test]
    fn test_build_ok() {
        let result = PauliEvolution::builder()
            .operator(SparseObservable::zero(1))
            .time(Param::Float(3.0))
            .build();
        assert!(result.is_ok())
    }

    #[test]
    fn test_build_operator_empty() {
        let result = PauliEvolution::builder().time(Param::Float(3.0)).build();
        assert!(matches!(result, Err(PauliEvolutionError::OperatorEmpty)));
    }

    #[test]
    fn test_build_operator_complex() {
        let mut complex_obs = SparseObservable::identity(1);
        complex_obs.coeffs_mut()[0] = Complex64::i();

        let result = PauliEvolution::builder()
            .operator(complex_obs)
            .time(Param::Float(3.0))
            .build();

        assert!(matches!(result, Err(PauliEvolutionError::OperatorComplex)));
    }

    #[test]
    fn test_build_operator_mismatch() {
        let result = PauliEvolution::builder()
            .operator(SparseObservable::zero(1))
            .operator(SparseObservable::zero(2))
            .operator(SparseObservable::zero(1))
            .time(Param::Float(3.0))
            .build();

        assert!(matches!(result, Err(PauliEvolutionError::OperatorMismatch)));
    }

    #[test]
    fn test_build_time_missing() {
        let result = PauliEvolution::builder()
            .operator(SparseObservable::zero(1))
            .build();
        assert!(matches!(result, Err(PauliEvolutionError::TimeMissing)));
    }

    #[test]
    fn test_build_time_invalid() {
        let result = PauliEvolution::builder()
            .operator(SparseObservable::zero(1))
            .time(Param::Int(3))
            .build();

        assert!(matches!(result, Err(PauliEvolutionError::TimeInvalid)));
    }

    #[test]
    fn test_inverse_float() {
        let obs = xy();
        let mut evolution = PauliEvolution::new(obs, Param::Float(3.0)).unwrap();
        evolution.inverse();

        assert!(matches!(
            evolution.time(),
            Param::Float(time) if *time == -3.0
        ));
    }

    #[test]
    fn test_inverse_param() {
        let obs = xy();
        let time = Arc::new(ParameterExpression::from_f64(3.0));
        let mut evolution = PauliEvolution::new(obs, Param::ParameterExpression(time)).unwrap();
        evolution.inverse();

        let expected = ParameterExpression::from_f64(-3.0);
        assert!(matches!(
            evolution.time(),
            Param::ParameterExpression(expr) if expr.as_ref() == &expected
        ));
    }

    #[test]
    fn test_power_float() {
        let obs = xy();
        let mut evolution = PauliEvolution::new(obs, Param::Float(3.0)).unwrap();
        evolution.power(3.0);

        assert!(matches!(
            evolution.time(),
            Param::Float(time) if *time == 9.0,
        ));
    }

    #[test]
    fn test_power_param() {
        let obs = xy();
        let time = Arc::new(ParameterExpression::from_f64(3.0));
        let mut evolution = PauliEvolution::new(obs, Param::ParameterExpression(time)).unwrap();
        evolution.power(3.0);

        let expected = ParameterExpression::from_f64(9.0);
        assert!(matches!(
            evolution.time(),
            Param::ParameterExpression(expr) if expr.as_ref() == &expected
        ));
    }

    #[test]
    fn test_to_matrix_xy() {
        let obs = xy();
        let evolution = PauliEvolution::new(obs, Param::Float(3.0)).unwrap();
        let matrix = evolution.to_matrix().unwrap();

        let data = &[
            // Row 1
            c64(f64::cos(3.0), 0.0),
            c64(0.0, 0.0),
            c64(0.0, 0.0),
            c64(-f64::sin(3.0), 0.0),
            // Row 2
            c64(0.0, 0.0),
            c64(f64::cos(3.0), 0.0),
            c64(f64::sin(3.0), 0.0),
            c64(0.0, 0.0),
            // Row 3
            c64(0.0, 0.0),
            c64(-f64::sin(3.0), 0.0),
            c64(f64::cos(3.0), 0.0),
            c64(0.0, 0.0),
            // Row 4
            c64(f64::sin(3.0), 0.0),
            c64(0.0, 0.0),
            c64(0.0, 0.0),
            c64(f64::cos(3.0), 0.0),
        ];

        let expected = ArrayView2::from_shape((4, 4), data).expect("shape fits data");
        assert_abs_diff_eq!(matrix, expected, epsilon = 1e-8);
    }

    #[test]
    fn test_to_matrix_xy_plus_xy() {
        let evolution = PauliEvolution::builder()
            .operator(xy())
            .operator(xy())
            .time(Param::Float(3.0))
            .build()
            .unwrap();
        let matrix = evolution.to_matrix().unwrap();

        let data = &[
            // Row 1
            c64(f64::cos(6.0), 0.0),
            c64(0.0, 0.0),
            c64(0.0, 0.0),
            c64(-f64::sin(6.0), 0.0),
            // Row 2
            c64(0.0, 0.0),
            c64(f64::cos(6.0), 0.0),
            c64(f64::sin(6.0), 0.0),
            c64(0.0, 0.0),
            // Row 3
            c64(0.0, 0.0),
            c64(-f64::sin(6.0), 0.0),
            c64(f64::cos(6.0), 0.0),
            c64(0.0, 0.0),
            // Row 4
            c64(f64::sin(6.0), 0.0),
            c64(0.0, 0.0),
            c64(0.0, 0.0),
            c64(f64::cos(6.0), 0.0),
        ];

        let expected = ArrayView2::from_shape((4, 4), data).expect("shape fits data");
        assert_abs_diff_eq!(matrix, expected, epsilon = 1e-8);
    }

    #[test]
    fn test_to_matrix_ry() {
        let obs = SparseObservable::new(1, vec![1.0.into()], vec![BitTerm::Y], vec![0], vec![0, 1])
            .expect("should be coherent");

        for time in [1.0, 3.0, 5.0] {
            let evolution = PauliEvolution::new(obs.clone(), Param::Float(time * 0.5)).unwrap();
            let matrix = evolution.to_matrix().unwrap();

            let ry = StandardGate::RY;
            let expected = ry.matrix(&[Param::Float(time)]).unwrap();
            assert_abs_diff_eq!(matrix, expected, epsilon = 1e-8);
        }
    }

    #[test]
    fn test_to_matrix_rx() {
        let obs = SparseObservable::new(1, vec![1.0.into()], vec![BitTerm::X], vec![0], vec![0, 1])
            .expect("should be coherent");

        for time in [1.0, 3.0, 5.0] {
            let evolution = PauliEvolution::new(obs.clone(), Param::Float(time * 0.5)).unwrap();
            let matrix = evolution.to_matrix().unwrap();

            let ry = StandardGate::RX;
            let expected = ry.matrix(&[Param::Float(time)]).unwrap();
            assert_abs_diff_eq!(matrix, expected, epsilon = 1e-8);
        }
    }

    #[test]
    fn test_to_matrix_rz() {
        let obs = SparseObservable::new(1, vec![1.0.into()], vec![BitTerm::Z], vec![0], vec![0, 1])
            .expect("should be coherent");

        for time in [1.0, 3.0, 5.0] {
            let evolution = PauliEvolution::new(obs.clone(), Param::Float(time * 0.5)).unwrap();
            let matrix = evolution.to_matrix().unwrap();

            let rz = StandardGate::RZ;
            let expected = rz.matrix(&[Param::Float(time)]).unwrap();
            assert_abs_diff_eq!(matrix, expected, epsilon = 1e-8);
        }
    }

    fn xy() -> SparseObservable {
        SparseObservable::new(
            2,
            vec![1.0.into()],
            vec![BitTerm::Y, BitTerm::X],
            vec![0, 1],
            vec![0, 2],
        )
        .expect("should be coherent")
    }
}
