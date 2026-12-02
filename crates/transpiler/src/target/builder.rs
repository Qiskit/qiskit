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

use qiskit_circuit::PhysicalQubit;

use super::{QubitProperties, Target, TargetError};

/// Builder used to construct a new [`Target`] from its specifications.
///
/// Every setter only stores its value, so they can be called in any order. All
/// validation is deferred to [`TargetBuilder::build`]. The builder does not handle
/// instructions; add them to the built [`Target`] using [`Target::add_instruction`].
///
/// # Examples
///
/// ```rust
/// use qiskit_circuit::PhysicalQubit;
/// use qiskit_transpiler::target::{Target, QubitProperties};
///
/// let target = Target::builder()
///     .description("New Target")
///     .dt(1e-9)
///     .granularity(2)
///     .qubit_properties(vec![QubitProperties::default(); 3])
///     .concurrent_measurements(vec![vec![PhysicalQubit(0), PhysicalQubit(1)]])
///     .build()
///     .expect("The specifications should be valid.");
///
/// // The number of qubits is inferred from the qubit properties.
/// assert_eq!(target.num_qubits, Some(3));
/// assert_eq!(target.granularity, 2);
/// ```
#[derive(Debug, Clone)]
pub struct TargetBuilder {
    pub(super) description: Option<String>,
    pub(super) num_qubits: Option<u32>,
    pub(super) dt: Option<f64>,
    pub(super) granularity: u32,
    pub(super) min_length: u32,
    pub(super) pulse_alignment: u32,
    pub(super) acquire_alignment: u32,
    pub(super) qubit_properties: Option<Vec<QubitProperties>>,
    pub(super) concurrent_measurements: Option<Vec<Vec<PhysicalQubit>>>,
}

impl Default for TargetBuilder {
    fn default() -> Self {
        Self {
            description: None,
            num_qubits: None,
            dt: None,
            granularity: 1,
            min_length: 1,
            pulse_alignment: 1,
            acquire_alignment: 1,
            qubit_properties: None,
            concurrent_measurements: None,
        }
    }
}

impl TargetBuilder {
    /// Creates a new [`TargetBuilder`] with no specifications set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets a string to describe the [`Target`].
    pub fn description<S>(mut self, description: S) -> Self
    where
        S: Into<String>,
    {
        self.description = Some(description.into());
        self
    }

    /// Sets the number of qubits the [`Target`] has.
    ///
    /// If not set, it is inferred from [`TargetBuilder::qubit_properties`] when those are
    /// given. Otherwise it is left unset and is implicitly set based on the qargs when
    /// [`Target::add_instruction`] is called. Note this must be set if the target is for a
    /// noiseless simulator that doesn't have constraints on the instructions, so the
    /// transpiler knows how many qubits are available.
    ///
    /// A value of `0` is treated as unspecified when [`TargetBuilder::qubit_properties`]
    /// are also given, matching the behavior of the Python constructor.
    pub fn num_qubits(mut self, num_qubits: u32) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }

    /// Sets the system time resolution of input signals, in seconds.
    pub fn dt(mut self, dt: f64) -> Self {
        self.dt = Some(dt);
        self
    }

    /// Sets the minimum pulse gate resolution in units of `dt`. A user-defined pulse gate
    /// should have a duration that is a multiple of this value. Defaults to `1`.
    pub fn granularity(mut self, granularity: u32) -> Self {
        self.granularity = granularity;
        self
    }

    /// Sets the minimum pulse gate length in units of `dt`. A user-defined pulse gate should
    /// be longer than this length. Defaults to `1`.
    pub fn min_length(mut self, min_length: u32) -> Self {
        self.min_length = min_length;
        self
    }

    /// Sets the time resolution of gate instruction starting times. Gate instructions should
    /// start at a time which is a multiple of this value. Defaults to `1`.
    pub fn pulse_alignment(mut self, pulse_alignment: u32) -> Self {
        self.pulse_alignment = pulse_alignment;
        self
    }

    /// Sets the time resolution of measure instruction starting times. Measure instructions
    /// should start at a time which is a multiple of this value. Defaults to `1`.
    pub fn acquire_alignment(mut self, acquire_alignment: u32) -> Self {
        self.acquire_alignment = acquire_alignment;
        self
    }

    /// Sets the characteristics of each qubit on the [`Target`] device.
    ///
    /// The index in the list matches the qubit the properties are defined for. If some
    /// qubits don't have properties available, use [`QubitProperties::default`] for that
    /// entry. The length of this list must match [`TargetBuilder::num_qubits`] when both
    /// are set; this is checked by [`TargetBuilder::build`].
    pub fn qubit_properties<T: IntoIterator<Item = QubitProperties>>(
        mut self,
        qubit_properties: T,
    ) -> Self {
        self.qubit_properties = Some(qubit_properties.into_iter().collect());
        self
    }

    /// Adds a group of qubits in the [`Target`] that must be measured together
    /// to the list of concurrent measurements e.g. `[[0, 1], [2, 3, 4]]`.
    pub fn concurrent_measurements<T: IntoIterator<Item = PhysicalQubit>>(
        mut self,
        concurrent_measurements: T,
    ) -> Self {
        let group = concurrent_measurements.into_iter().collect();

        if let Some(groups) = &mut self.concurrent_measurements {
            groups.push(group);
        } else {
            let groups = vec![group];
            self.concurrent_measurements = Some(groups);
        }

        self
    }

    /// Builds the [`Target`] from the given specifications.
    ///
    /// # Returns
    ///
    /// * `Ok`: the newly constructed [`Target`], with no instructions.
    /// * `Err`: [`TargetError::NumQubitsMismatch`] if a non-zero number of qubits and a
    ///   list of qubit properties were both specified and their lengths differ.
    pub fn build(self) -> Result<Target, TargetError> {
        let num_qubits = match (self.num_qubits, self.qubit_properties.as_ref()) {
            (Some(num_qubits), Some(props)) if num_qubits > 0 => {
                if num_qubits as usize != props.len() {
                    return Err(TargetError::NumQubitsMismatch(num_qubits, props.len()));
                }
                Some(num_qubits)
            }
            (_, Some(props)) => Some(props.len() as u32),
            (num_qubits, None) => num_qubits,
        };
        Ok(Target {
            description: self.description,
            num_qubits,
            dt: self.dt,
            granularity: self.granularity,
            min_length: self.min_length,
            pulse_alignment: self.pulse_alignment,
            acquire_alignment: self.acquire_alignment,
            qubit_properties: self.qubit_properties,
            concurrent_measurements: self.concurrent_measurements,
            ..Default::default()
        })
    }
}
