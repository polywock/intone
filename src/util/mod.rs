//! Small helpers: arenas, clamped indexing, fork-join threads, atomic file writes and hashing.

pub(crate) mod arena;
pub(crate) mod fs;
pub(crate) mod index;
pub(crate) mod par;

pub(crate) use arena::{Arena, Id};

use sha2::{Digest, Sha256};
use std::fmt::Write;

/// The SHA-256 of `bytes` as 64 lowercase hex digits.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().fold(String::with_capacity(64), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}

/// A value in `[0, 1)` fixed by `key` and `stream`: the same in every run, unrelated between
/// keys and between streams (`SplitMix64`'s finalizer).
pub(crate) fn unit_hash(key: u64, stream: u64) -> f64 {
    let mut z = key.wrapping_add(stream.wrapping_mul(0xD1B5_4A32_D192_ED03)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    #[test]
    fn unit_hashes_are_fixed_spread_and_unrelated_between_streams() {
        let values: Vec<f64> = (0..10_000).map(|k| super::unit_hash(k, 0)).collect();
        assert!(values.iter().all(|v| (0.0..1.0).contains(v)));
        assert_eq!(super::unit_hash(7, 3), super::unit_hash(7, 3));
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!((mean - 0.5).abs() < 0.01, "{mean}");
        let both = (0..10_000).filter(|&k| super::unit_hash(k, 0) < 0.5 && super::unit_hash(k, 1) < 0.5).count();
        assert!((2300..2700).contains(&both), "streams 0 and 1 agree on {both} of about 2500");
    }

    #[test]
    fn sha256_hex_is_the_lowercase_digest() {
        assert_eq!(super::sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
