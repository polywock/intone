//! Signed timeline positions meeting buffer indices.
//!
//! The crate's convention: a sample or grid position on the timeline, and a length or offset
//! measured on it, is an `i64`, because windows and offsets reach before the audio and lengths
//! combine with positions (`start + len`). A count of items or an index into a buffer is a
//! `usize`. A signed position becomes an index only through the helpers here, which say what
//! happens outside the buffer: [`index_of`] asserts it is inside, [`get_signed`] and
//! [`clamped_range`] / [`clamped_slice`] handle the outside.

use std::ops::Range;

/// `i` as an index; `i` must not be negative.
///
/// # Panics
///
/// When `i` is negative.
#[inline]
#[track_caller]
pub(crate) fn index_of(i: i64) -> usize {
    usize::try_from(i).expect("a signed position used as an index is not negative")
}

/// `len` as a signed length or position.
///
/// # Panics
///
/// When `len` is past `i64::MAX` (no buffer is).
#[inline]
#[track_caller]
pub(crate) fn signed(len: usize) -> i64 {
    i64::try_from(len).expect("a buffer length fits an i64")
}

/// `i` clamped to `0..=len`.
#[inline]
pub(crate) fn clamp_to_len(i: i64, len: usize) -> usize {
    i.clamp(0, signed(len)) as usize
}

/// `a..b` with both bounds clamped to `0..=len`, and empty when `b <= a`.
#[inline]
pub(crate) fn clamped_range(a: i64, b: i64, len: usize) -> Range<usize> {
    let lo = clamp_to_len(a, len);
    lo..clamp_to_len(b, len).max(lo)
}

/// `v[a..b]` with both bounds clamped to the slice, and empty when `b <= a`.
#[inline]
pub(crate) fn clamped_slice<T>(v: &[T], a: i64, b: i64) -> &[T] {
    &v[clamped_range(a, b, v.len())]
}

/// The element of `v` at signed position `i`, if `i` is inside `v`.
#[inline]
pub(crate) fn get_signed<T>(v: &[T], i: i64) -> Option<&T> {
    usize::try_from(i).ok().and_then(|i| v.get(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamped_slices_stay_inside_the_slice() {
        let v = [0, 1, 2, 3, 4];
        assert_eq!(clamped_slice(&v, 1, 3), &[1, 2]);
        assert_eq!(clamped_slice(&v, 2, 99), &[2, 3, 4]);
        assert_eq!(clamped_slice(&v, 3, 1), &[] as &[i32]);
        assert_eq!(clamped_slice(&v, -2, 2), &[0, 1]);
        assert_eq!(clamped_slice(&v, 0, -1), &[] as &[i32]);
        assert_eq!(clamp_to_len(-3, 5), 0);
        assert_eq!(clamp_to_len(7, 5), 5);
        assert_eq!(clamped_range(-4, 2, 5), 0..2);
        assert_eq!(clamped_range(4, 2, 5), 4..4);
    }

    #[test]
    fn signed_positions_index_only_inside() {
        let v = [10, 11, 12];
        assert_eq!(
            (get_signed(&v, -1), get_signed(&v, 0), get_signed(&v, 2), get_signed(&v, 3)),
            (None, Some(&10), Some(&12), None)
        );
        assert_eq!((index_of(2), signed(3)), (2, 3));
    }

    #[test]
    #[should_panic(expected = "not negative")]
    fn a_negative_index_panics() {
        index_of(-1);
    }
}
