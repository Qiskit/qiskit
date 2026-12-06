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

use fixedbitset::FixedBitSet;
use rayon::prelude::*;
use std::{array, fmt, mem};

use super::gf2;
use super::pauli::{Pauli, SinglePauli};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(transparent)]
struct Successor([u8; 3]);
impl Successor {
    // The all-identity Pauli is a no-op, so it can't even be anything's parent.  It's safe to
    // use as the marker of "native" measurements.
    const NATIVE: Self = Self([0x0, 0x0, 0x0]);
    const INDEX_MASK: u32 = 0x003f_ffff;

    #[inline]
    const fn from_packed_data(p: PackedData) -> Self {
        let b = p.0.to_le_bytes();
        Self([b[0], b[1], b[2]])
    }
    #[inline]
    const fn to_packed_data(self) -> PackedData {
        PackedData::from_index_unmasked(self.index())
    }

    #[inline]
    const fn to_u32(self) -> u32 {
        u32::from_le_bytes([self.0[0], self.0[1], self.0[2], 0])
    }

    /// The index of the next value.
    #[inline]
    pub const fn index(self) -> usize {
        (self.to_u32() & Self::INDEX_MASK) as usize
    }
}

/// A bitpacked representation of the 11 data qubits.
///
/// This is stored as
///
/// ```text
/// 0b00ZZZZZZ_ZZZZZXXX_XXXXXXXX
///     a98765_43210a98_76543210
///     |-----z----||-----x----|
/// ```
///
/// The exact representation is observable through [`Self::index`] and similar methods.
///
/// This is stored completely phaseless; we don't distinguish `Y`, `-iY`, `-Y` and `iY`.  The high
/// bits should always be zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct PackedData(u32);
impl PackedData {
    pub const MASK: u32 = (1 << 22) - 1;

    /// Iterate over all valid Paulis.
    #[inline]
    pub fn all() -> impl ExactSizeIterator<Item = Self> {
        (0..Self::MASK + 1).map(Self)
    }

    /// Pack the low and high components into one Pauli string, storing only the data qubits.
    #[inline]
    pub const fn pack([low, high]: [Pauli<6>; 2]) -> Self {
        Self(
            ((low.x.get() as u32) >> 1)
                | (((high.x.get()) as u32) << 5)
                | (((low.z.get() & 0xfe) as u32) << 10)
                | (((high.z.get()) as u32) << 16),
        )
    }
    /// Unpack the data qubits into the two `[low, high]` components.  This cannot fully
    /// reconstruct the output of [`pack`](Self::pack) beacuse that throws away the pivot Pauli.
    #[inline]
    pub const fn unpack(self) -> [Pauli<6>; 2] {
        [
            Pauli::new((self.0 << 1) as u8 & 0x3e, (self.0 >> 10) as u8 & 0x3e),
            Pauli::new((self.0 >> 5) as u8 & 0x3f, (self.0 >> 16) as u8 & 0x3f),
        ]
    }

    /// Get the (phaseless) Pauli evolution of `self` by the pi/2 rotation `rotation`.
    #[inline]
    pub const fn evolve_pi_2(self, rotation: Self) -> Self {
        let s = self.0;
        let r = rotation.0;
        let anticommute_mask = u32::MAX * self.anticommutes(rotation) as u32;
        Self(s ^ (r & anticommute_mask))
    }

    /// Get the operator composition `self * other`; that is, multiply the two Paulis together,
    /// with no interpretation or tracking of phase.
    #[inline]
    pub const fn compose(self, other: Self) -> Self {
        // Up to phase, `X.Z == Z.X == Y`, so for bit vectors `x_l`, `z_l` (etc), we have
        // `X^{x_l}Z^{z_l} . X^{x_r}Z^{z_r} == X^{x_l+x_r}Z^{z_l+z_r}`.
        Self(self.0 ^ other.0)
    }

    /// True iff `self` anticommutes (in total) with `other`.
    #[inline]
    pub const fn anticommutes(self, other: Self) -> bool {
        let a = self.0;
        let b = other.0;
        //(|-- x0 --| & |-- z1 -|) ^ (|-- z0 -| & |-- x1 ---|)
        (((a & 0x7ff) & (b >> 11)) ^ ((a >> 11) & (b & 0x7ff))).count_ones() & 1 != 0
    }

    /// Convert to an index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
    /// Convert to the inner bit-packed value.
    #[inline]
    pub const fn value(self) -> u32 {
        self.0
    }

    /// Read in from an index.  Masks to only the valid bits.
    #[inline]
    pub const fn from_index(val: usize) -> Self {
        Self::from_index_unmasked(val & Self::MASK as usize)
    }
    /// Read in from an index.  Does not mask; this can result in nonsense if the `index` is out
    /// of range.
    #[inline]
    pub const fn from_index_unmasked(val: usize) -> Self {
        Self(val as u32)
    }
    /// Parse an ASCII string into a [`PackedData`].
    #[inline]
    pub const fn from_ascii(v: &[u8]) -> Option<Self> {
        if v.len() != 11 {
            return None;
        }
        let mut out = 0u32;
        let mut i = 0;
        while i < 11 {
            out <<= 1;
            match v[i] {
                b'I' => (),
                b'X' => out |= 0b1,
                b'Y' => out |= 0b1000_0000_0001,
                b'Z' => out |= 0b1000_0000_0000,
                _ => return None,
            }
            i += 1;
        }
        Some(Self(out))
    }

    /// Unpack this data into literal [`Pauli`](qiskit_mir::ops::pbc::Pauli) objects.
    #[inline]
    pub fn to_paulis(self) -> [SinglePauli; 11] {
        let mut index = self.0;
        array::from_fn(|_| {
            let p = SinglePauli::from_u8(((index & 0b1) | ((index >> 10) & 0b10)) as u8);
            index >>= 1;
            p
        })
    }
}
impl fmt::Display for PackedData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [low, high] = self.unpack();
        write!(f, "{high}{low}")
    }
}

struct MeasurementTableBuilder<'a> {
    automorphisms: &'a [[gf2::Mat<6>; 2]],
    rotations: qiskit_util::IndexSet<PackedData>,
    /// Primary tracker for if we've handled a Pauli.
    visited: FixedBitSet,
    /// During the reverse BFS step, we need to update a generation all at once, or we
    /// risk finding chains out of order, making them longer.
    backwards_visited: FixedBitSet,
    cur_generation: Vec<PackedData>,
    next_generation: Vec<PackedData>,
    first_use: bool,
}
impl<'a> MeasurementTableBuilder<'a> {
    #[inline]
    fn new(automorphisms: &'a [[gf2::Mat<6>; 2]]) -> Self {
        Self {
            automorphisms,
            rotations: super::native_rotations(automorphisms)
                .map(PackedData::pack)
                .collect(),
            visited: FixedBitSet::with_capacity(MeasurementTable::NUM_DATA_PAULIS),
            backwards_visited: FixedBitSet::with_capacity(MeasurementTable::NUM_DATA_PAULIS),
            cur_generation: Vec::new(),
            next_generation: Vec::new(),
            first_use: true,
        }
    }
}
impl MeasurementTableBuilder<'_> {
    #[inline]
    fn reset(&mut self) {
        if !self.first_use {
            self.visited.clear();
            self.backwards_visited.clear();
            self.cur_generation.clear();
            self.next_generation.clear();
        }
        self.first_use = false;
        // The all-identity rotation is trivially "native" (it's a no-op).
        self.visited.insert(0);
    }

    /// Make a single table for the given `pivot` Pauli value.
    ///
    /// This writes into the relevant nibbles of each `lens` (low bits for I, high bits for Y, etc)
    /// and leaves the other nibbles untouched.
    ///
    /// Assumes that the relevant nibbles of `lens` start off zeroed.
    fn make_table(&mut self, pivot: SinglePauli, lens: &mut [u16]) -> Box<[Successor]> {
        self.reset();
        let mut table =
            vec![Successor::NATIVE; MeasurementTable::NUM_DATA_PAULIS].into_boxed_slice();
        for meas in super::native_measures(self.automorphisms)
            .filter(|m| m[0].at(0) == pivot)
            .map(PackedData::pack)
        {
            self.next_generation.push(meas);
            self.visited.insert(meas.index());
        }

        let mut num_generation = 0u16;
        let mut tot_visited = 0;
        // Forwards BFS: for each Pauli that was discovered in the prior generation, see
        // where we can reach from it.
        while !self.next_generation.is_empty() {
            tot_visited += self.next_generation.len();
            mem::swap(&mut self.cur_generation, &mut self.next_generation);
            if self.cur_generation.len() > MeasurementTable::NUM_DATA_PAULIS - tot_visited {
                // Swap from forwards BFS to reverse BFS.
                break;
            }
            num_generation += 1;
            for s in self.cur_generation.drain(..) {
                for &rotation in self.rotations.iter() {
                    let meas = s.evolve_pi_2(rotation);
                    if !self.visited.contains(meas.index()) {
                        table[meas.index()] = Successor::from_packed_data(s);
                        self.visited.insert(meas.index());
                        lens[meas.index()] |= (num_generation & 0xF) << (4 * (pivot as u32));
                        self.next_generation.push(meas)
                    }
                }
            }
        }
        // Reverse BFS: the forwards BFS typically will get to a point where the next
        // generation is much larger than the number of Paulis left to find.  That means
        // it's much more efficient to search "backwards" through all the Paulis we
        // haven't yet found.  The rotations are self-inverse in terms of Pauli mapping,
        // so finding a rotation that goes from "unvisited -> visited" is equivalent to
        // the reverse.
        self.next_generation
            .extend(self.visited.zeroes().map(PackedData::from_index_unmasked));
        while !self.next_generation.is_empty() {
            num_generation += 1;
            self.next_generation.retain(|&s| {
                for &rotation in self.rotations.iter() {
                    let meas = s.evolve_pi_2(rotation);
                    if self.visited.contains(meas.index()) {
                        table[s.index()] = Successor::from_packed_data(meas);
                        self.backwards_visited.insert(s.index());
                        lens[s.index()] |= (num_generation & 0xF) << (4 * (pivot as u32));
                        return false;
                    }
                }
                true
            });
            self.visited |= &self.backwards_visited;
        }
        table
    }
}

/// A measurement- and rotation-nativization table for the 11q in-module PBC operations for some
/// gross/two-gross code.
///
/// This is stored as a set of prefix trees, one per pivot Pauli.  To read the chain, you first
/// select the table you care about (indexed by [`SinglePauli`]), then follow chain of
/// [`Successor::index`] until you reach [`Successor::NATIVE`] (which is 0: the identity), which
/// indicates the measurement is native.
#[derive(Clone, Debug)]
pub struct MeasurementTable {
    /// One prefix tree per pivot Pauli in the resulting native measurement (so index 0 all have
    /// `I` in the pivot Pauli, then `123->XZY`).  You start from the result of
    /// [`PackedData::index`], then follow the chain of [`Successor::index`] until you reach the
    /// identity (0), which marks a native measurement.
    table: [Box<[Successor]>; 4],
    /// Bitpacked lengths of the chains in `table`.  The low 4 bits correspond to the length of
    /// the `I` chain, the next 4 to `X`, the next to `Z` and the most-significant four to `Y`.
    lens: Box<[u16]>,
}
impl MeasurementTable {
    const NUM_DATA_PAULIS: usize = 1 << 22;

    /// Generate a measurement-nativization table for the 11q in-module PBC operations for the
    /// gross and two-gross codes.
    pub fn from_automorphisms(automorphisms: &[[gf2::Mat<6>; 2]]) -> Self {
        if rayon::current_num_threads() == 1 {
            let mut lens = vec![0u16; Self::NUM_DATA_PAULIS].into_boxed_slice();
            let mut state = MeasurementTableBuilder::new(automorphisms);
            Self {
                table: SinglePauli::INDEX_ORDER.map(|pivot| state.make_table(pivot, &mut lens)),
                lens,
            }
        } else {
            let mut lens: [_; 4] =
                array::from_fn(|_| vec![0u16; Self::NUM_DATA_PAULIS].into_boxed_slice());
            let table: [Box<[Successor]>; 4] = lens
                .par_iter_mut()
                .zip(SinglePauli::INDEX_ORDER)
                .map(|(lens, pivot)| {
                    MeasurementTableBuilder::new(automorphisms).make_table(pivot, lens)
                })
                .collect::<Vec<_>>()
                .try_into()
                .expect("iterator is a 4-length array");
            // This is a Clippy false positive, and rewriting it into zipped iterators to
            // satisfy it properly is illegibly ugly.
            #[allow(clippy::needless_range_loop)]
            for i in 0..Self::NUM_DATA_PAULIS {
                // Each table already does the shifts.
                lens[0][i] |= lens[1][i] | lens[2][i] | lens[3][i];
            }
            let [lens, ..] = lens;
            Self { table, lens }
        }
    }

    fn chain_lengths(&self, pauli: PackedData) -> [(u8, SinglePauli); 4] {
        let p = self.lens[pauli.index()];
        [
            ((p & 0x0f) as u8, SinglePauli::I),
            (((p >> 4) & 0x0f) as u8, SinglePauli::X),
            (((p >> 8) & 0x0f) as u8, SinglePauli::Z),
            (((p >> 12) & 0x0f) as u8, SinglePauli::Y),
        ]
    }

    /// Get the `(length, pivot)` of the best chain for which `pivot` is anything.  Will
    /// preferentially return an identity pivot, if that's the fewest rotations.
    #[inline]
    pub fn best_chain_any(&self, pauli: PackedData) -> (u8, SinglePauli) {
        self.chain_lengths(pauli)
            .into_iter()
            .min()
            .expect("the iterator has 4 elements")
    }

    /// Get the `(length, pivot)` of the best chain for which `pivot` is not the identity.
    #[inline]
    pub fn best_chain_pauli(&self, pauli: PackedData) -> (u8, SinglePauli) {
        self.chain_lengths(pauli)
            .into_iter()
            .skip(1)
            .min()
            .expect("the iterator has 3 elements")
    }

    /// Get the length of the chain for the given `pauli`, if the `pivot` in the native
    /// measurement uses the given Pauli.
    #[inline]
    pub fn chain_len(&self, pauli: PackedData, pivot: SinglePauli) -> u8 {
        (self.lens[pauli.index()] >> (4 * pivot as u32)) as u8 & 0x0F
    }

    /// Get the next item in the chain, if any.
    #[inline]
    pub fn next(&self, cur: PackedData, pivot: SinglePauli) -> Option<PackedData> {
        let next = self.table[pivot as usize][cur.index()];
        (next != Successor::NATIVE).then_some(next.to_packed_data())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bb::{SHIFT_AUTOMORPHISMS_2G, SHIFT_AUTOMORPHISMS_G};
    use hashbrown::HashSet;

    #[test]
    fn packed_data_anticommutes() {
        let msg = [
            ((b"IIIIIIIIIII", b"XYZIXYZIXYZ"), false),
            ((b"XYZIXYZIXYZ", b"XYZIXYZIXYZ"), false),
            ((b"IIIIIIIIIIX", b"IIIIIIIIIIZ"), true),
            ((b"XIIIIIIIIII", b"ZIIIIIIIIII"), true),
            ((b"IIIIIIIIIIY", b"XIIIIIIIIII"), false),
            ((b"IIIIIYIIIII", b"IIIIIXIIIII"), true),
            ((b"IIIIIYIIIII", b"IIIIIYIIIII"), false),
            ((b"XIIIIIIIIIX", b"ZIIIIIIIIIZ"), false),
            ((b"XXXXXXXXXXX", b"ZZZZZZZZZZZ"), true),
            ((b"YYYYYYYYYYY", b"XXXXXXXXXXX"), true),
            ((b"ZZZZZZZZZZZ", b"ZZZZZZZZZZZ"), false),
            ((b"XXIIIIIIIZZ", b"ZYIIIIIIIXY"), false),
            ((b"YYZYYIXXXXX", b"XYXZIYZZYZY"), false),
            ((b"XZYIXYZXIXY", b"YZXYXYZYYIY"), true),
            ((b"IYIXXXXZIXZ", b"IZZXIYXYZIY"), false),
            ((b"YXXIZIZIIII", b"ZZYYYXYYIZX"), true),
            ((b"XZIIZYZZZYI", b"XZIYYYXIIIX"), false),
            ((b"YZYYZYIYYYY", b"YXYXZIIYYXY"), true),
            ((b"ZZXZZYZIZIZ", b"IIIYZIXZYXY"), false),
            ((b"ZYYYYYXXZZI", b"YIXYIIYIYXX"), true),
        ]
        .into_iter()
        .filter_map(|((left, right), expected)| {
            let left = PackedData::from_ascii(left).unwrap();
            let right = PackedData::from_ascii(right).unwrap();
            let actual = left.anticommutes(right);
            (actual != expected).then(|| {
                format!("anticommutes({left}, {right}) -> {actual}, but should be {expected}")
            })
        })
        .collect::<Vec<_>>()
        .join("\n");
        assert!(msg.is_empty(), "{msg}");
    }

    #[test]
    fn packed_data_compose() {
        let msg = [
            ((b"IIIIIIIIIII", b"XYZIXYZIXYZ"), b"XYZIXYZIXYZ"),
            ((b"XYZIXYZIXYZ", b"XYZIXYZIXYZ"), b"IIIIIIIIIII"),
            ((b"IIIIIIIIIIX", b"IIIIIIIIIIZ"), b"IIIIIIIIIIY"),
            ((b"XIIIIIIIIII", b"ZIIIIIIIIII"), b"YIIIIIIIIII"),
            ((b"IIIIIIIIIIY", b"XIIIIIIIIII"), b"XIIIIIIIIIY"),
            ((b"IIIIIYIIIII", b"IIIIIXIIIII"), b"IIIIIZIIIII"),
            ((b"IIIIIYIIIII", b"IIIIIYIIIII"), b"IIIIIIIIIII"),
            ((b"XIIIIIIIIIX", b"ZIIIIIIIIIZ"), b"YIIIIIIIIIY"),
            ((b"XXXXXXXXXXX", b"ZZZZZZZZZZZ"), b"YYYYYYYYYYY"),
            ((b"YYYYYYYYYYY", b"XXXXXXXXXXX"), b"ZZZZZZZZZZZ"),
            ((b"ZZZZZZZZZZZ", b"ZZZZZZZZZZZ"), b"IIIIIIIIIII"),
            ((b"XXIIIIIIIZZ", b"ZYIIIIIIIXY"), b"YZIIIIIIIYX"),
            ((b"YYZYYIXXXXX", b"XYXZIYZZYZY"), b"ZIYXYYYYZYZ"),
            ((b"XZYIXYZXIXY", b"YZXYXYZYYIY"), b"ZIZYIIIZYXI"),
            ((b"IYIXXXXZIXZ", b"IZZXIYXYZIY"), b"IXZIXZIXZXX"),
            ((b"YXXIZIZIIII", b"ZZYYYXYYIZX"), b"XYZYXXXYIZX"),
            ((b"XZIIZYZZZYI", b"XZIYYYXIIIX"), b"IIIYXIYZZYX"),
            ((b"YZYYZYIYYYY", b"YXYXZIIYYXY"), b"IYIZIYIIIZI"),
            ((b"ZZXZZYZIZIZ", b"IIIYZIXZYXY"), b"ZZXXIYYZXXX"),
            ((b"ZYYYYYXXZZI", b"YIXYIIYIYXX"), b"XYZIYYZXXYX"),
        ]
        .into_iter()
        .filter_map(|((left, right), expected)| {
            let left = PackedData::from_ascii(left).unwrap();
            let right = PackedData::from_ascii(right).unwrap();
            let expected = PackedData::from_ascii(expected).unwrap();
            let actual = left.compose(right);
            (actual != expected)
                .then(|| format!("compose({left}, {right}) -> {actual}, but should be {expected}"))
        })
        .collect::<Vec<_>>()
        .join("\n");
        assert!(msg.is_empty(), "{msg}");
    }
    #[test]
    fn packed_data_evolve_pi_2() {
        let msg = [
            ((b"IIIIIIIIIII", b"XYZIXYZIXYZ"), b"IIIIIIIIIII"),
            ((b"XYZIXYZIXYZ", b"XYZIXYZIXYZ"), b"XYZIXYZIXYZ"),
            ((b"IIIIIIIIIIX", b"IIIIIIIIIIZ"), b"IIIIIIIIIIY"),
            ((b"XIIIIIIIIII", b"ZIIIIIIIIII"), b"YIIIIIIIIII"),
            ((b"IIIIIIIIIIY", b"XIIIIIIIIII"), b"IIIIIIIIIIY"),
            ((b"IIIIIYIIIII", b"IIIIIXIIIII"), b"IIIIIZIIIII"),
            ((b"IIIIIYIIIII", b"IIIIIYIIIII"), b"IIIIIYIIIII"),
            ((b"XIIIIIIIIIX", b"ZIIIIIIIIIZ"), b"XIIIIIIIIIX"),
            ((b"XXXXXXXXXXX", b"ZZZZZZZZZZZ"), b"YYYYYYYYYYY"),
            ((b"YYYYYYYYYYY", b"XXXXXXXXXXX"), b"ZZZZZZZZZZZ"),
            ((b"ZZZZZZZZZZZ", b"ZZZZZZZZZZZ"), b"ZZZZZZZZZZZ"),
            ((b"XXIIIIIIIZZ", b"ZYIIIIIIIXY"), b"XXIIIIIIIZZ"),
            ((b"YYZYYIXXXXX", b"XYXZIYZZYZY"), b"YYZYYIXXXXX"),
            ((b"XZYIXYZXIXY", b"YZXYXYZYYIY"), b"ZIZYIIIZYXI"),
            ((b"IYIXXXXZIXZ", b"IZZXIYXYZIY"), b"IYIXXXXZIXZ"),
            ((b"YXXIZIZIIII", b"ZZYYYXYYIZX"), b"XYZYXXXYIZX"),
            ((b"XZIIZYZZZYI", b"XZIYYYXIIIX"), b"XZIIZYZZZYI"),
            ((b"YZYYZYIYYYY", b"YXYXZIIYYXY"), b"IYIZIYIIIZI"),
            ((b"ZZXZZYZIZIZ", b"IIIYZIXZYXY"), b"ZZXZZYZIZIZ"),
            ((b"ZYYYYYXXZZI", b"YIXYIIYIYXX"), b"XYZIYYZXXYX"),
        ]
        .into_iter()
        .filter_map(|((left, right), expected)| {
            let left = PackedData::from_ascii(left).unwrap();
            let right = PackedData::from_ascii(right).unwrap();
            let expected = PackedData::from_ascii(expected).unwrap();
            let actual = left.evolve_pi_2(right);
            (actual != expected).then(|| {
                format!("evolve_pi_2({left}, {right}) -> {actual}, but should be {expected}")
            })
        })
        .collect::<Vec<_>>()
        .join("\n");
        assert!(msg.is_empty(), "{msg}");
    }

    // #[test]
    // fn validate_basic_paulis() {
    //     let sample_paulis = [
    //         // XIIIIIIIIII: X on slot 11 -> high bit 5
    //         PackedData::pack([Pauli::<6>::I, Pauli::<6>::new(0b100000, 0)]),
    //         // IIIIIIIIIIY:
    //         PackedData::pack([Pauli::<6>::I, Pauli::<6>::new(0b100000, 0b100000)]),
    //         PackedData::pack([Pauli::<6>::I, Pauli::<6>::new(0, 0b110000)]),
    //         // ZXIIIIIIIII
    //         PackedData::pack([Pauli::<6>::I, Pauli::<6>::new(0b010000, 0b100000)]),
    //         // XZXZXZXZXZX
    //         PackedData::pack([Pauli::<6>::new(0, 0b111110), Pauli::<6>::new(0, 0b111111)]),
    //     ];

    //     for automorpishms in [&SHIFT_AUTOMORPHISMS_G, &SHIFT_AUTOMORPHISMS_2G] {
    //         let table = MeasurementTable::from_automorphisms(automorpishms);
    //         let (native_rotations, native_measures) = generate_native_sets(automorpishms);

    //         for p in sample_paulis.iter() {
    //             validate_chain(&table, &native_rotations, &native_measures, *p);
    //         }
    //     }
    // }

    /// validate a chain of instructions genereated for a general 12-qubit pauli using the measurement table is valid
    /// for each of the four pivot paulies.
    /// For each step cur, get next() from the table:
    /// Since next = `cur.evolve_pi_2(r_data)` Then `next = cur ^ r_data` when `cur` anticommutes with `r_data`
    /// - compute `r_data` directly as `r_data = cur ^ next`
    ///    - verify that `cur` anticommutes with `r_data`
    ///    - assert there exist a 12-qubit pauli in the native rotations set `r` whose data qubits match `r_data`
    /// - assert last instruction is a native measurement with the pivot pauli
    /// - assert number of hops is not very long (should be 2-4 hops)
    fn validate_chain(
        table: &MeasurementTable,
        native_rotations: &HashSet<PackedData>,
        native_measures: &HashSet<(SinglePauli, PackedData)>,
        p: PackedData,
    ) {
        let mut hops_per_pivot = Vec::new();

        for pivot in SinglePauli::INDEX_ORDER {
            let expected = table.chain_len(p, pivot);

            let mut cur = p;
            let mut hops = 0u8;

            while let Some(next) = table.next(cur, pivot) {
                //compute r_data of the required rotation
                let r_data = PackedData::from_index_unmasked(cur.index() ^ next.index());

                //cur and r_data mush anticommute and r_data should belong to a native rotation
                let anticommutes = cur.anticommutes(r_data);
                assert!(
                    anticommutes,
                    "rotation {r_data} does not anticommute with current step {cur} for pauli {p}, pivot {pivot}, hop {hops}"
                );
                assert!(
                    native_rotations.contains(&r_data),
                    "rotation {r_data} is not native: pauli {p}, pivot {pivot}, hop {hops}"
                );
                hops += 1;
                cur = next;
                assert!(hops <= 10, "chain length is too large - {hops}");
            }

            // last pauli is the measurement, should be a native with this pivot letter.
            assert!(
                native_measures.contains(&(pivot, cur)),
                "chain from pauli {p} ends at {cur}, not a native measurement with pivot {pivot}"
            );

            // number of hops should be as expected
            assert_eq!(
                hops, expected,
                "pauli {p}, pivot {pivot} path is {hops} while measurement table expected {expected}"
            );
            hops_per_pivot.push((hops, pivot));
        }

        // compare best_chain_pauli to hops
        let expected_best_pauli = Some(table.best_chain_pauli(p));
        let computed_best_pauli = hops_per_pivot.iter().skip(1).copied().min();
        assert_eq!(
            expected_best_pauli, computed_best_pauli,
            "expected {expected_best_pauli:?} but computed length {computed_best_pauli:?} for pauli {p}"
        );

        // compare best_chain_* to the min over (hops, pivot)
        let expected_best_any = Some(table.best_chain_any(p));
        let computed_best_any = hops_per_pivot.iter().copied().min();
        assert_eq!(
            expected_best_any, computed_best_any,
            "expected {expected_best_any:?} but computed best chain length {computed_best_any:?}"
        );
    }

    // Generate Measurement table, and hadhsets of Native rotations (data part only) and native measurements (pivot letter + data part).
    fn generate_native_sets(
        automorphisms: &[[gf2::Mat<6>; 2]],
    ) -> (HashSet<PackedData>, HashSet<(SinglePauli, PackedData)>) {
        let rotations = crate::bb::native_rotations(automorphisms)
            .map(PackedData::pack)
            .collect();
        let measures = crate::bb::native_measures(automorphisms)
            .map(|m| (m[0].at(0), PackedData::pack(m)))
            .collect();
        (rotations, measures)
    }

    #[test]
    fn test_validate_all_gross() {
        validate_all(&SHIFT_AUTOMORPHISMS_G);
    }

    #[test]
    fn test_validate_all_two_gross() {
        validate_all(&SHIFT_AUTOMORPHISMS_2G);
    }

    fn validate_all(automorphisms: &[[gf2::Mat<6>; 2]]) {
        let t0 = std::time::Instant::now();
        let table = MeasurementTable::from_automorphisms(automorphisms);
        println!("TIMING table build: {:?}", t0.elapsed());
        let t1 = std::time::Instant::now();
        let (native_rotations, native_measures) = generate_native_sets(automorphisms);

        println!("TIMING native sets: {:?}", t1.elapsed());
        let t2 = std::time::Instant::now();
        // Index 0 (identity) is the table's end-of-chain marker, not a measurable Pauli.
        (1..=PackedData::MASK as usize)
            .into_par_iter()
            .for_each(|i| {
                validate_chain(
                    &table,
                    &native_rotations,
                    &native_measures,
                    PackedData::from_index(i),
                );
            });
        println!("TIMING loop: {:?}", t2.elapsed());
    }
}
