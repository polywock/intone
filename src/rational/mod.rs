//! Exact 32-bit fractions for tempo-map quarter positions.
//!
//! [`Rational32`] is always in lowest terms with a positive denominator. Operators panic on
//! overflow; the `checked_*` methods return `None` instead.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use serde::{Deserialize, Serialize};

mod parse;
mod round;
pub use parse::ParseRationalError;
pub(crate) use round::RoundMode;

/// An exact fraction `num / den` of two `i32`s, in lowest terms with a positive denominator.
///
/// Ordered and compared by value. Parses and displays as `"n/d"` or `"n"`. Serializes as `num` and
/// `den`; deserializing rejects fractions not in lowest terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawRational32")]
pub struct Rational32 {
    num: i32,
    den: i32,
}

/// Serialized fields of a [`Rational32`], before checking.
#[derive(Deserialize)]
#[serde(rename = "Rational32")]
struct RawRational32 {
    num: i32,
    den: i32,
}

/// Why deserialized fields are not a [`Rational32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
enum BadFraction {
    #[error("fraction {num}/0 has a zero denominator")]
    ZeroDenominator { num: i32 },
    #[error("fraction {num}/{den} is not in lowest terms with a positive denominator")]
    NotReduced { num: i32, den: i32 },
}

impl TryFrom<RawRational32> for Rational32 {
    type Error = BadFraction;
    fn try_from(RawRational32 { num, den }: RawRational32) -> Result<Rational32, BadFraction> {
        if den == 0 {
            return Err(BadFraction::ZeroDenominator { num });
        }
        let r = Rational32 { num, den };
        if Rational32::reduced(num.into(), den.into()) == Some(r) {
            Ok(r)
        } else {
            Err(BadFraction::NotReduced { num, den })
        }
    }
}

/// The greatest common divisor (Stein's binary algorithm); `gcd(0, b)` is `b`.
const fn gcd(mut a: u64, mut b: u64) -> u64 {
    if a == 0 || b == 0 {
        return a | b;
    }
    let twos = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << twos;
        }
    }
}

impl Rational32 {
    /// 0/1.
    pub const ZERO: Rational32 = Rational32 { num: 0, den: 1 };
    /// 1/1.
    pub const ONE: Rational32 = Rational32 { num: 1, den: 1 };

    /// Reduced `num / den`, or `None` if it does not fit `i32`s.
    const fn reduced(num: i64, den: i64) -> Option<Rational32> {
        debug_assert!(den != 0);
        // `|num| < 2⁶³` and `|den| <= 2⁶²`, so the gcd (at most `|den|`) and both negations fit.
        let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i64;
        let (num, den) = if den < 0 { (-num / g, -den / g) } else { (num / g, den / g) };
        // The denominator is positive now, so only its upper end can overflow.
        if num < i32::MIN as i64 || num > i32::MAX as i64 || den > i32::MAX as i64 {
            return None;
        }
        Some(Rational32 { num: num as i32, den: den as i32 })
    }

    /// `n / d` in lowest terms, with the sign on the numerator.
    ///
    /// # Panics
    ///
    /// If `d` is zero, or the reduced fraction does not fit `i32`s (`1 / i32::MIN`, or
    /// `i32::MIN / -1`).
    #[must_use]
    pub const fn new(n: i32, d: i32) -> Rational32 {
        assert!(d != 0, "Rational32::new: zero denominator");
        Rational32::reduced(n as i64, d as i64).expect("Rational32::new: the fraction does not fit 32 bits")
    }

    /// The integer `n`.
    #[must_use]
    pub const fn int(n: i32) -> Rational32 {
        Rational32 { num: n, den: 1 }
    }

    /// The numerator, signed.
    #[must_use]
    pub const fn num(self) -> i32 {
        self.num
    }

    /// The denominator, always positive.
    #[must_use]
    pub const fn den(self) -> i32 {
        self.den
    }

    /// A whole number.
    #[must_use]
    pub const fn is_integer(self) -> bool {
        self.den == 1
    }

    /// The value as `f64`.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// `self + rhs`, or `None` on overflow.
    #[must_use]
    pub fn checked_add(self, rhs: Rational32) -> Option<Rational32> {
        let (a, b) = (self.wide(), rhs.wide());
        Rational32::reduced(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
    }

    /// `self - rhs`, or `None` on overflow.
    #[must_use]
    pub fn checked_sub(self, rhs: Rational32) -> Option<Rational32> {
        let (a, b) = (self.wide(), rhs.wide());
        Rational32::reduced(a.0 * b.1 - b.0 * a.1, a.1 * b.1)
    }

    /// `self * rhs`, or `None` on overflow.
    #[must_use]
    pub fn checked_mul(self, rhs: Rational32) -> Option<Rational32> {
        let (a, b) = (self.wide(), rhs.wide());
        Rational32::reduced(a.0 * b.0, a.1 * b.1)
    }

    /// `self / rhs`, or `None` if `rhs` is zero or on overflow.
    #[must_use]
    pub fn checked_div(self, rhs: Rational32) -> Option<Rational32> {
        let (a, b) = (self.wide(), rhs.wide());
        if b.0 == 0 {
            return None;
        }
        Rational32::reduced(a.0 * b.1, a.1 * b.0)
    }

    /// `-self`, or `None` on overflow (for `i32::MIN`).
    #[must_use]
    pub fn checked_neg(self) -> Option<Rational32> {
        Some(Rational32 { num: self.num.checked_neg()?, den: self.den })
    }

    /// Numerator and denominator widened to `i64`.
    fn wide(self) -> (i64, i64) {
        (self.num.into(), self.den.into())
    }

    /// Rounds to an integer by `mode`, exactly. The result always fits an `i32`.
    pub(crate) fn round(self, mode: RoundMode) -> i32 {
        let (n, d) = self.wide();
        let r = match mode {
            RoundMode::Floor => n.div_euclid(d),
            RoundMode::Ceil => -(-n).div_euclid(d),
            RoundMode::Trunc => n / d,
            RoundMode::HalfUp => (2 * n + d).div_euclid(2 * d),
            RoundMode::HalfAway => n.signum() * ((2 * n.abs() + d) / (2 * d)),
        };
        i32::try_from(r).expect("an i32 fraction rounds to an i32")
    }

    /// The largest integer at or below the value.
    pub(crate) fn floor(self) -> Rational32 {
        Rational32::int(self.round(RoundMode::Floor))
    }

    /// The smallest integer at or above the value.
    pub(crate) fn ceil(self) -> Rational32 {
        Rational32::int(self.round(RoundMode::Ceil))
    }

    /// `x` rounded to a multiple of `grid` (division in `f64`); `None` if non-finite or out of
    /// range.
    pub(crate) fn round_to_grid(x: f64, grid: Rational32, mode: RoundMode) -> Option<Rational32> {
        let steps = mode.round((f64::from(grid.den) * x) / f64::from(grid.num));
        // The exclusive upper end is 2³¹ (`i32::MAX + 1` is exact in f64, `i32::MAX` itself fits).
        if !(f64::from(i32::MIN)..-f64::from(i32::MIN)).contains(&steps) {
            return None;
        }
        grid.checked_mul(Rational32::int(steps as i32))
    }
}

impl From<i32> for Rational32 {
    fn from(n: i32) -> Rational32 {
        Rational32::int(n)
    }
}

impl fmt::Display for Rational32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 { write!(f, "{}", self.num) } else { write!(f, "{}/{}", self.num, self.den) }
    }
}

/// Cross products of two `i32` fractions are exact in `i64`.
impl Ord for Rational32 {
    fn cmp(&self, other: &Self) -> Ordering {
        let (a, b) = (self.wide(), other.wide());
        (a.0 * b.1).cmp(&(b.0 * a.1))
    }
}

impl PartialOrd for Rational32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Binary operators (also with an `i32` operand) that panic where `checked_*` returns `None`.
macro_rules! checked_ops {
    ($($tr:ident $m:ident $assign_tr:ident $assign_m:ident $checked:ident $what:literal),*) => {$(
        impl $tr for Rational32 {
            type Output = Rational32;
            #[track_caller]
            fn $m(self, rhs: Rational32) -> Rational32 {
                self.$checked(rhs).expect($what)
            }
        }
        impl $tr<i32> for Rational32 {
            type Output = Rational32;
            #[track_caller]
            fn $m(self, rhs: i32) -> Rational32 {
                self.$checked(Rational32::int(rhs)).expect($what)
            }
        }
        impl $tr<Rational32> for i32 {
            type Output = Rational32;
            #[track_caller]
            fn $m(self, rhs: Rational32) -> Rational32 {
                Rational32::int(self).$checked(rhs).expect($what)
            }
        }
        impl $assign_tr for Rational32 {
            #[track_caller]
            fn $assign_m(&mut self, rhs: Rational32) {
                *self = self.$checked(rhs).expect($what);
            }
        }
        impl $assign_tr<i32> for Rational32 {
            #[track_caller]
            fn $assign_m(&mut self, rhs: i32) {
                *self = self.$checked(Rational32::int(rhs)).expect($what);
            }
        }
    )*};
}
checked_ops!(
    Add add AddAssign add_assign checked_add "Rational32: attempt to add with overflow",
    Sub sub SubAssign sub_assign checked_sub "Rational32: attempt to subtract with overflow",
    Mul mul MulAssign mul_assign checked_mul "Rational32: attempt to multiply with overflow",
    Div div DivAssign div_assign checked_div "Rational32: attempt to divide by zero or with overflow"
);

impl Neg for Rational32 {
    type Output = Rational32;
    #[track_caller]
    fn neg(self) -> Rational32 {
        self.checked_neg().expect("Rational32: attempt to negate with overflow")
    }
}

#[cfg(test)]
mod tests;
