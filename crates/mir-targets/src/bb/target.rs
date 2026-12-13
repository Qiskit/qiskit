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

//! Target-like objects for the gross and two-gross code.

use std::array;
use std::sync::Arc;

use hashbrown::HashMap;
use qiskit_mir::qid::{self, Qid};
use qiskit_util::IndexMap;

use super::MeasurementTable;

/// Simple data class storing per-module information.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GrossModule {
    /// Which [`MeasurementTable`] in the containing [`GrossTarget`] this module uses.
    table_id: usize,
    /// All twelve individual logical qubits.
    qubits: [Qid; 12],
    /// A qid representing both directly measurable qubits in the code.
    measures: Qid,
    /// A qid representing the eleven data qubits, in index order.
    data: Qid,
    /// A qid representing all twelve logical qubits, in index order.
    module: Qid,
}
impl GrossModule {
    /// The index of the [`MeasurementTable`] in relevant [`GrossTarget::measurement_tables`].
    #[inline]
    pub const fn table_id(&self) -> usize {
        self.table_id
    }

    /// The qids of each individual logical qubit, in index order (so 0 is the intermodule pivot).
    ///
    /// [`Self::module`] is the single qid that addresses the same logical qubits in the same order,
    /// as an atom.
    #[inline]
    pub const fn all_qubits(&self) -> [Qid; 12] {
        self.qubits
    }
    /// The qids of the individual data qubits, in index order.
    ///
    /// [`Self::data`] is the single qid that addresses the same logical qubits in the same order,
    /// as an atom.
    #[inline]
    pub const fn data_qubits(&self) -> [Qid; 11] {
        *self.qubits.split_last_chunk::<11>().unwrap().1
    }
    /// The qids of the two logical qubits that can be used for direct measurements.
    ///
    /// [`Self::measures`] is the single qid that addresses the same logical qubits in the same
    /// order, as an atom.
    #[inline]
    pub const fn measure_qubits(&self) -> [Qid; 2] {
        [self.qubits[0], self.qubits[6]]
    }
    /// The qid of the intermodule pivot (in-module index 0).
    #[inline]
    pub const fn pivot(&self) -> Qid {
        self.qubits[0]
    }

    /// A single qid that represents the two directly measurable qubits.
    ///
    /// For the explicit-list form, see [`Self::measure_qubits`].
    #[inline]
    pub const fn measures(&self) -> Qid {
        self.measures
    }
    /// A single qid that represents the eleven data qubits in order.
    ///
    /// For the explicit-list form, see [`Self::data_qubits`].
    #[inline]
    pub const fn data(&self) -> Qid {
        self.data
    }
    /// A single qid that represents all twelve logical qubits in order.
    ///
    /// For the explicit-list form, see [`Self::all_qubits`].
    #[inline]
    pub const fn module(&self) -> Qid {
        self.module
    }

    /// All the contained qids as an iterator.
    #[inline]
    pub fn all_qids(&self) -> impl ExactSizeIterator<Item = Qid> {
        [
            self.qubits[0],
            self.qubits[1],
            self.qubits[2],
            self.qubits[3],
            self.qubits[4],
            self.qubits[5],
            self.qubits[6],
            self.qubits[7],
            self.qubits[8],
            self.qubits[9],
            self.qubits[10],
            self.qubits[11],
            self.measures,
            self.data,
            self.module,
        ]
        .into_iter()
    }
}

/// A simple configuration for what the kind of a code module is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GrossModuleConfig {
    Gross,
    TwoGross,
    // TODO: in theory we can put a `Custom` variant on this, presumably parametrised by the `ax`
    // and `ay` binary matrices?  Doing so probably needs a couple of tweaks to the
    // measurement-table generation code to detect invalid matrices / handle the case of the degree
    // of the set of distinct automorphisms having order other than 36.
}
impl GrossModuleConfig {
    /// Generate a measurement table for this configuration.
    pub fn table(&self) -> MeasurementTable {
        match self {
            Self::Gross => MeasurementTable::from_automorphisms(&super::SHIFT_AUTOMORPHISMS_G),
            Self::TwoGross => MeasurementTable::from_automorphisms(&super::SHIFT_AUTOMORPHISMS_2G),
        }
    }
}

/// Errors produced while building a [`GrossTarget`].
#[derive(thiserror::Error, Debug, Clone, Copy)]
pub enum TargetBuildError {
    #[error("building this target requires too many qids")]
    TooLarge,
    // This is likely to expand in the future if/when we make the target more complex, or allow
    // user-defined gross-like codes.
}

/// A compiler backend target representing a gross-code-like quantum computer.
// TODO: presumably at some point we'll need to include information about intermodule connectivity,
// factory-module connectivity, _what_ factories are available, etc etc.
// TODO: presumably we'll also define at some point some sort of abstract "target" interface for MIR
// compilations, and this will need to implement it.  At the moment, it's a completely
// one-specific-use object that compiler passes simply have to know about and handle concretely.
#[derive(Clone, Debug)]
pub struct GrossTarget {
    /// The underlying resource table.
    ///
    /// This is stored as an `Arc` so that various compiler passes, which may not be
    /// bicycle-specific, can hold their own owning references.  This may change in the future; it
    /// depends what abstractions/interfaces we choose to build around general "target" objects, and
    /// how MIR / pipelines use and store them.
    qids: Arc<qid::ResourceTable>,
    tables: Vec<MeasurementTable>,
    modules: Vec<GrossModule>,
    /// Mapping from qids in the table to the index into `modules` it's owned by.
    module_from_qid: HashMap<Qid, usize>,
}
impl GrossTarget {
    // 12 qubit qids, then one each for the measures, data and module.
    const QIDS_PER_MODULE: usize = 15;

    /// Create a target from a sequence of individual module configurations.
    pub fn from_configs(configs: &[GrossModuleConfig]) -> Result<Self, TargetBuildError> {
        if configs.len() > (1usize << Qid::WIDTH) / Self::QIDS_PER_MODULE {
            return Err(TargetBuildError::TooLarge);
        }
        let num_qids = configs.len() * Self::QIDS_PER_MODULE;
        let mut module_from_qid = HashMap::with_capacity(num_qids);
        let mut kinds = IndexMap::default();
        for config in configs {
            kinds.entry(*config).or_insert_with(|| config.table());
        }

        // For debug convenience, we arrange that the logical-qubit qids are numbered sequentially
        // and grouped by module.
        let mut qids = qid::ResourceTable::with_capacity(
            qid::QidSpace::Physical,
            num_qids,
            (12 + 11 + 2) * configs.len(),
        );
        for module in 0..configs.len() {
            for _ in 0..12 {
                let qid = qids
                    .add_qid(qid::QidInfo::base(1))
                    .expect("length was checked and base qids cannot introduce cycles");
                module_from_qid.insert(qid, module);
            }
        }
        let modules = configs
            .iter()
            .enumerate()
            .map(|(i, config)| {
                let qubit_qid = |qubit| Qid::phys((i * 12 + qubit) as u32);
                let as_bit = |qubit| Some(qubit_qid(qubit).bit(0));
                let module = qids
                    .add_qid(qid::QidInfo::new(qid::BitLayout::Alias(
                        (0..12).map(as_bit).collect(),
                    )))
                    .expect("length was checked and this layout is complete and acyclic");
                let data = qids
                    .add_qid(qid::QidInfo::new(qid::BitLayout::Alias(
                        (1..12).map(as_bit).collect(),
                    )))
                    .expect("length was checked and this layout is complete and acyclic");
                let measures = qids
                    .add_qid(qid::QidInfo::new(qid::BitLayout::Alias(
                        [0, 6].iter().copied().map(as_bit).collect(),
                    )))
                    .expect("length was checked and this layout is complete and acyclic");
                module_from_qid.insert(module, i);
                module_from_qid.insert(data, i);
                module_from_qid.insert(measures, i);
                // We don't need to explicitly `mark_contains` the various qids against each other;
                // the implicit relationships via their bit layouts will do it.
                GrossModule {
                    table_id: kinds
                        .get_index_of(config)
                        .expect("we just added all the configs"),
                    qubits: array::from_fn(|qubit| Qid::phys((i * 12 + qubit) as u32)),
                    measures,
                    module,
                    data,
                }
            })
            .collect();

        Ok(Self {
            qids: Arc::new(qids),
            tables: kinds.into_values().collect(),
            modules,
            module_from_qid,
        })
    }

    /// The qid resource table for all the modules.
    #[inline]
    pub fn resource_table(&self) -> &qid::ResourceTable {
        &self.qids
    }
    /// Get a new handle to the underlying resource table.
    #[inline]
    pub fn resource_table_handle(&self) -> Arc<qid::ResourceTable> {
        self.qids.clone()
    }

    /// Get the array of measurement tables.
    ///
    /// The keys in [`GrossModule::table_id`] are indices into this.
    #[inline]
    pub fn measurement_tables(&self) -> &[MeasurementTable] {
        &self.tables
    }

    /// Get all the code modules in this target.
    #[inline]
    pub fn modules(&self) -> &[GrossModule] {
        &self.modules
    }

    /// Get the module index that owns the given qid, if it is present.
    ///
    /// The result is an index into [`Self::modules`].
    #[inline]
    pub fn module_from_qid(&self, qid: Qid) -> Option<usize> {
        // In theory we don't actually need to store a hashmap; we could arrange things such that
        // it's recalculable from the value.  It's less error-prone to have a look-up, though, and
        // can be changed in the future if there are memory/performance motivations.
        self.module_from_qid.get(&qid).copied()
    }
}

// Skipped on Miri because building the measurement tables would take forever.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use std::iter;
    use std::sync::LazyLock;

    // Building a `GrossTarget` involves building a measurement table, and tests run in debug...
    static TARGET: LazyLock<GrossTarget> = LazyLock::new(|| {
        GrossTarget::from_configs(&[
            GrossModuleConfig::Gross,
            GrossModuleConfig::Gross,
            GrossModuleConfig::TwoGross,
            GrossModuleConfig::TwoGross,
            GrossModuleConfig::Gross,
            GrossModuleConfig::TwoGross,
        ])
        .unwrap()
    });

    #[test]
    fn expected_qid_structure() {
        let table = TARGET.resource_table();
        let ([first, second], _) = &TARGET.modules().split_first_chunk::<2>().unwrap();
        assert!(
            first
                .all_qubits()
                .iter()
                .all(|q| table.info(*q).is_some_and(|info| info.width() == Some(1)))
        );
        assert_eq!(table.info(first.measures()).unwrap().width(), Some(2));
        assert_eq!(table.info(first.data()).unwrap().width(), Some(11));
        assert_eq!(table.info(first.module()).unwrap().width(), Some(12));

        assert!(!table.overlap(first.all_qubits()));
        assert!(table.overlap([first.data(), first.module()]));
        assert!(table.overlap([first.measures(), first.data()]));
        assert!(table.overlap([first.module(), first.measures()]));

        assert!(!table.overlap(iter::chain(first.all_qubits(), second.all_qubits())));
        assert!(!table.overlap([first.module(), second.module()]));
    }

    #[test]
    fn table_id_consistency() {
        let expected = vec![vec![0, 1, 4], vec![2, 3, 5]];
        let mut actual = vec![vec![], vec![]];
        for (i, module) in TARGET.modules().iter().enumerate() {
            actual[module.table_id()].push(i);
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn can_lookup_all_qids() {
        for (i, module) in TARGET.modules().iter().enumerate() {
            let actual = module
                .all_qids()
                .map(|q| TARGET.module_from_qid(q))
                .collect::<Vec<_>>();
            let expected = vec![Some(i); module.all_qids().len()];
            assert_eq!(actual, expected);
        }
    }
}
