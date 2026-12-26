//! The seeded generator of test values: uniforms, normals (Box-Muller), integers and coin flips
//! from Marsaglia's xorshift64.

/// Marsaglia's xorshift64 (13, 7, 17).
#[derive(Clone, Debug)]
pub struct XorShift64(u64);

impl XorShift64 {
    /// Generator from `seed`, mixed by splitmix64. A zero mixed state (which xorshift never leaves)
    /// is replaced by a fixed one.
    #[must_use]
    pub fn new(seed: u64) -> XorShift64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        XorShift64(if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z })
    }

    /// Stream `tag` of `seed`: the two combined by XOR.
    #[must_use]
    pub fn stream(seed: u64, tag: u64) -> XorShift64 {
        XorShift64::new(seed ^ tag)
    }

    /// The next state, which is also the output.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A uniform value in `[0, 1)` (53 random bits).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A uniform value in `[-1, 1)`.
    pub fn signed(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }

    /// A uniform value in `[a, b)`.
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }

    /// `n` uniform values in `[a, b)`.
    pub fn uniforms(&mut self, n: usize, a: f64, b: f64) -> Vec<f64> {
        (0..n).map(|_| self.uniform(a, b)).collect()
    }

    /// A standard normal value.
    pub fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.unit();
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// `n` standard normal values.
    pub fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal()).collect()
    }

    /// An integer in `lo..hi`, which must not be empty.
    ///
    /// # Panics
    /// When `lo >= hi`.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(lo < hi, "XorShift64::int: empty range {lo}..{hi}");
        lo.wrapping_add_unsigned(self.next_u64() % hi.abs_diff(lo))
    }

    /// `true` with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    /// One of `items` (non-empty), at `int(0, items.len())`.
    ///
    /// # Panics
    /// When `items` is empty.
    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        assert!(!items.is_empty(), "XorShift64::choose: nothing to choose from");
        &items[(self.next_u64() % items.len() as u64) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::XorShift64;

    #[test]
    fn neighbouring_seeds_start_different_streams() {
        let first = |seed: u64| XorShift64::new(seed).next_u64();
        // Seeds that differ only in the lowest bit start different streams.
        for k in 0..64 {
            assert_ne!(first(2 * k), first(2 * k + 1), "seeds {} and {}", 2 * k, 2 * k + 1);
        }
        // The first splitmix64 outputs of seed 0 (Vigna's reference values).
        assert_eq!(XorShift64::new(0).0, 0xE220_A839_7B1D_CDAF);
        assert_eq!(XorShift64::new(0x9E37_79B9_7F4A_7C15).0, 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn a_seed_has_a_stream_for_each_tag() {
        let first = |seed: u64, tag: u64| XorShift64::stream(seed, tag).next_u64();
        let streams: std::collections::BTreeSet<u64> =
            (1..=20).flat_map(|seed| [0, 0x5151_5151, 0x7373_7373].map(|tag| first(seed, tag))).collect();
        assert_eq!(streams.len(), 60);
        assert_eq!(first(7, 0), XorShift64::new(7).next_u64());
    }

    #[test]
    fn a_choice_is_one_of_the_items() {
        let mut g = XorShift64::new(5);
        let picked: std::collections::BTreeSet<u8> = (0..200).map(|_| *g.choose(&[3, 5, 8])).collect();
        assert_eq!(picked, [3, 5, 8].into());
        let (mut a, mut b) = (XorShift64::new(9), XorShift64::new(9));
        assert!((0..50).all(|_| *a.choose(&[0, 1, 2]) == b.int(0, 3)), "as `int(0, len)` picks an index");
    }

    #[test]
    fn integers_stay_in_their_half_open_range() {
        let mut g = XorShift64::new(5);
        for (lo, hi) in [(0, 1), (-7, 3), (i64::MIN, i64::MAX)] {
            assert!((0..200).map(|_| g.int(lo, hi)).all(|v| (lo..hi).contains(&v)), "{lo}..{hi}");
        }
    }

    #[test]
    #[should_panic(expected = "empty range")]
    fn an_empty_range_has_no_integer() {
        XorShift64::new(5).int(3, 3);
    }

    #[test]
    #[should_panic(expected = "empty range")]
    fn a_reversed_range_has_no_integer() {
        XorShift64::new(5).int(3, -3);
    }
}
