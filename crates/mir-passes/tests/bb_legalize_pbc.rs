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

use std::sync::{Arc, LazyLock};
use std::{array, iter};

use anyhow::{anyhow, bail, ensure};
use fixedbitset::FixedBitSet;
use itertools::Itertools as _;

use qiskit_mir::{
    instruction::InstructionVerificationError,
    line_graph::Node,
    ops::pbc::{self, AngleType, Pauli},
    prelude::*,
};
use qiskit_mir_passes::bb::LegalizePbc;
use qiskit_mir_targets::bb::{
    self, GrossModule, GrossModuleConfig, GrossTarget, measurement_table::PackedData,
};
use qiskit_passmanager::StaticPass as _;

static TARGET: LazyLock<Arc<GrossTarget>> = LazyLock::new(|| {
    Arc::new(
        GrossTarget::from_configs(&[GrossModuleConfig::Gross, GrossModuleConfig::TwoGross])
            .unwrap(),
    )
});

/// Dummy node we use to separate out sections we care about in a `Mir` object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Barrier;
impl MirCustomOp for Barrier {
    fn namespace(&self) -> &str {
        "fixture"
    }
    fn name(&self) -> &str {
        "barrier"
    }
    fn qid_width(&self) -> u32 {
        1
    }
    fn verify(
        &self,
        _instruction: &MirInstruction,
        _resources: &ResourceTable,
        _symbols: &SymbolTable,
    ) -> Result<(), InstructionVerificationError> {
        Ok(())
    }
}

struct Native {
    measures: [FixedBitSet; 4],
    rotations: FixedBitSet,
}
impl Native {
    fn from_config(config: GrossModuleConfig) -> Self {
        let automorphisms = match config {
            GrossModuleConfig::Gross => bb::SHIFT_AUTOMORPHISMS_G,
            GrossModuleConfig::TwoGross => bb::SHIFT_AUTOMORPHISMS_2G,
        };
        let mut measures =
            array::from_fn(|_| FixedBitSet::with_capacity(PackedData::MASK as usize + 1));
        for m in bb::native_measures(&automorphisms) {
            measures[m[0].at(0) as u8 as usize].put(PackedData::pack(m).index());
        }
        let rotations = bb::native_rotations(&automorphisms)
            .map(|m| PackedData::pack(m).index())
            .collect();
        Self {
            measures,
            rotations,
        }
    }
}

/// Verify that the decomposition of the PPM given by `(pivot, expected)` is correct.
///
/// The exact verification in this is overly strict; there can easily be valid implementations of
/// the pass that _don't_ pass this.  It's near enough impossible to write a general-purpose
/// verifier, though, so this is somewhat coupled to the actual implementation of the pass.  That
/// means it can change a bit, if needed.
fn verify_decomposition<'a>(
    chunk: impl Iterator<Item = &'a Node<MirInstruction>>,
    module: &GrossModule,
    native: &Native,
    pivot: Pauli,
    expected: PackedData,
) -> anyhow::Result<()> {
    let mut rotations = Vec::new();
    let pack_paulis = |paulis: &[Pauli]| {
        ensure!(paulis.len() == 11, "bad pauli length: {}", paulis.len());
        let mut out = 0u32;
        for (i, p) in paulis.iter().enumerate() {
            let p = *p as u8 as u32;
            out |= ((p & 0b1) | ((p & 0b10) << 10)) << i;
        }
        Ok(PackedData::from_index_unmasked(out as usize))
    };
    let mut rots = usize::MAX;
    let mut measure = None;
    for node in chunk {
        let inst = node.weight();
        match inst.op() {
            MirOp::PauliRotation(rot) => {
                ensure!(
                    AngleType::new(rot.angle().get().abs()) == AngleType::S_LIKE,
                    "incorrect rotation angle: {}",
                    rot.angle()
                );
                ensure!(
                    inst.qids().inner() == [module.data()],
                    "bad rotation qids: {:?}",
                    inst.qids()
                );
                let packed = pack_paulis(rot.paulis().as_slice())?;
                ensure!(
                    native.rotations[packed.index()],
                    "non-native rotation: {packed}"
                );
                if measure.is_none() {
                    rotations.push((packed, rot.angle()));
                } else {
                    rots = rots
                        .checked_sub(1)
                        .ok_or_else(|| anyhow!("too many trailing rotations"))?;
                    // This assertion may be weakened in the future; if we swap the pass to trackign
                    // a Clifford frame, it may never emit trailing rotations.  In that case, the
                    // assertion here should be updated.
                    ensure!(
                        rotations[rots] == (packed, -rot.angle()),
                        "bad inverse rotation: {}({})",
                        packed,
                        rot.angle()
                    );
                }
            }
            MirOp::PauliMeasure(ppm) => {
                ensure!(measure.is_none(), "encountered more than one measure");
                rots = rotations.len();
                let paulis = ppm.paulis().as_slice();
                match paulis.len() {
                    11 => {
                        measure = Some((Pauli::I, pack_paulis(paulis)?));
                        ensure!(
                            inst.qids().inner() == [module.data()],
                            "bad measurement qids: {:?}",
                            inst.qids()
                        );
                    }
                    12 => {
                        measure = Some((paulis[0], pack_paulis(&paulis[1..])?));
                        ensure!(
                            inst.qids().inner() == [module.module()],
                            "bad measurement qids: {:?}",
                            inst.qids()
                        );
                    }
                    _ => bail!("invalid measurement: {:?}", paulis),
                };
            }
            _ => bail!("unexpected operation in output"),
        }
    }
    ensure!(rots == 0, "more preceding rotations than succeeding");
    let (actual_pivot, mut measure) = measure.ok_or_else(|| anyhow!("didn't find a measure"))?;
    ensure!(actual_pivot == pivot, "modified pivot: {actual_pivot}");
    ensure!(
        native.measures[pivot as u8 as usize][measure.index()],
        "non-native measure: {measure}"
    );
    let mut flipped = false;
    for (rotation, angle) in rotations.into_iter().rev() {
        let phase = iter::zip(rotation.to_paulis(), measure.to_paulis()).fold(
            if angle.get() < 0.0 { 1u8 } else { 3 },
            |phase, (a, b)| {
                use Pauli::*;
                match (a, b) {
                    (X, Y) | (Y, Z) | (Z, X) => phase + 3,
                    (X, Z) | (Y, X) | (Z, Y) => phase + 1,
                    _ => phase,
                }
            },
        );
        ensure!(
            phase.is_multiple_of(2),
            "a rotation commuted with the measurement"
        );
        flipped ^= (phase % 4) == 2;
        measure = measure.evolve_pi_2(rotation);
    }
    ensure!(measure == expected, "measurement was changed: {measure}");
    ensure!(!flipped, "measurement was flipped");
    Ok(())
}

fn ppm_inmodule_test_case<I: Iterator<Item = PackedData>>(
    mut paulis: impl FnMut() -> I,
    mut measure_fn: impl FnMut(PackedData) -> pbc::PauliString,
    pivot: Pauli,
    qid: Qid,
    module: &GrossModule,
    native: &Native,
) {
    let mut mir = Mir::new();
    let sym = mir
        .symbol_table_mut()
        .add(Symbol::new("mes".to_owned(), SymbolType::Bool))
        .unwrap();

    for p in paulis() {
        mir.instructions_mut().push_back(MirInstruction::new(
            MirOp::PauliMeasure(pbc::PauliMeasure::new(measure_fn(p))),
            QidList::new(vec![qid]),
            Default::default(),
            SymbolIdList::new(vec![sym]),
        ));
        mir.instructions_mut().push_back(MirInstruction::new(
            MirOp::CustomOperation(Box::new(Barrier)),
            QidList::new(vec![qid]),
            Default::default(),
            Default::default(),
        ));
    }
    let (mir, _) = LegalizePbc::new(Arc::clone(&TARGET))
        .into_passmanager()
        .run::<_, Mir>(mir)
        .unwrap();
    let chunks = mir
        .instructions()
        .iter_main()
        .chunk_by(|n| !matches!(n.weight().op(), MirOp::CustomOperation(_)));
    let chunks = chunks.into_iter().filter_map(|(k, v)| k.then_some(v));

    let fails = chunks
        .zip_eq(paulis())
        .filter_map(|(chunk, meas)| {
            verify_decomposition(chunk, module, native, pivot, meas)
                .err()
                .map(|e| (meas, e))
        })
        .collect::<Vec<(PackedData, anyhow::Error)>>();
    assert!(
        fails.is_empty(),
        "Found {} fails.  First 20:\n{}",
        fails.len(),
        fails
            .into_iter()
            .take(20)
            .map(|(meas, e)| format!("* {meas}: {e:?}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn ppm_inmodule_data() {
    let module = &TARGET.modules()[0];
    let native = Native::from_config(GrossModuleConfig::Gross);
    ppm_inmodule_test_case(
        // All Paulis, except the identity which is meaningless.
        || (1..=PackedData::MASK).map(|p| PackedData::from_index(p as usize)),
        |p| pbc::PauliString::new(p.to_paulis().to_vec()),
        Pauli::I,
        module.data(),
        module,
        &native,
    )
}

macro_rules! inmodule_data_case {
    ($name:ident, $pivot:expr) => {
        #[test]
        fn $name() {
            let module = &TARGET.modules()[1];
            let native = Native::from_config(GrossModuleConfig::TwoGross);
            let start = 2 + ($pivot as u8 as u32);
            ppm_inmodule_test_case(
                || {
                    (start..=PackedData::MASK)
                        .step_by(29)
                        .map(|p| PackedData::from_index(p as usize))
                },
                |p| {
                    let mut v = vec![$pivot];
                    v.extend(p.to_paulis().to_vec());
                    pbc::PauliString::new(v)
                },
                $pivot,
                module.module(),
                module,
                &native,
            )
        }
    };
}

inmodule_data_case!(ppm_inmodule_module_i, Pauli::I);
inmodule_data_case!(ppm_inmodule_module_x, Pauli::X);
inmodule_data_case!(ppm_inmodule_module_y, Pauli::Y);
inmodule_data_case!(ppm_inmodule_module_z, Pauli::Z);
