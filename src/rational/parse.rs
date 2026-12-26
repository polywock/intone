//! Parsing a [`Rational32`] from `"n/d"` or integer text.

use super::Rational32;
use std::str::FromStr;
use thiserror::Error;

/// Why text is not a [`Rational32`]. Each error carries the trimmed text.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ParseRationalError {
    /// Not `n/d` or `n`.
    #[error("{0:?} is not a fraction")]
    Malformed(String),
    /// The denominator is zero.
    #[error("{0:?}: zero denominator")]
    ZeroDenominator(String),
    /// A part does not fit an `i32` other than `i32::MIN`.
    #[error("{0:?}: numerator and denominator must lie in -2147483647..=2147483647 (32-bit quarters)")]
    OutOfRange(String),
}

/// The digits of an optionally signed integer, with `_` separators removed.
fn integer_digits(x: &str) -> Option<String> {
    let x = x.trim();
    let body = x.strip_prefix(['+', '-']).unwrap_or(x);
    let ok = body.starts_with(|c: char| c.is_ascii_digit()) && body.chars().all(|c| c.is_ascii_digit() || c == '_');
    ok.then(|| x.chars().filter(|&c| c != '_').collect())
}

/// Parses `"n/d"` or `"n"` (spaces, signs and `_` separators allowed) and reduces it.
impl FromStr for Rational32 {
    type Err = ParseRationalError;
    fn from_str(s: &str) -> Result<Rational32, ParseRationalError> {
        let text = s.trim();
        let (n, d) = text.split_once('/').unwrap_or((text, "1"));
        let digits = |x: &str| integer_digits(x).ok_or_else(|| ParseRationalError::Malformed(text.to_string()));
        let (n, d) = (digits(n)?, digits(d)?);
        if d.trim_start_matches(['+', '-']).bytes().all(|c| c == b'0') {
            return Err(ParseRationalError::ZeroDenominator(text.to_string()));
        }
        let int = |x: &str| {
            x.parse::<i32>()
                .ok()
                .filter(|&v| v != i32::MIN)
                .ok_or_else(|| ParseRationalError::OutOfRange(text.to_string()))
        };
        Ok(Rational32::new(int(&n)?, int(&d)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_str_parses_fractions_and_integers() {
        let f = |s: &str| s.parse::<Rational32>().map(|q| q.to_string()).map_err(|e| e.to_string());
        assert_eq!(f(" 6 / 4 "), Ok("3/2".into()));
        assert_eq!(f("1_0/+4"), Ok("5/2".into()));
        assert_eq!(f("3/-4"), Ok("-3/4".into()));
        assert_eq!(f("_1"), Err("\"_1\" is not a fraction".into()));
        assert_eq!(f("5/-0_0"), Err("\"5/-0_0\": zero denominator".into()));
        assert!(matches!("-2147483648".parse::<Rational32>(), Err(ParseRationalError::OutOfRange(_))));
    }

    #[test]
    fn parsing_reduces_and_reports_each_kind_of_bad_text() {
        let f = |s: &str| s.parse::<Rational32>().map(|q| q.to_string()).map_err(|e| e.to_string());
        assert_eq!(f("17/4"), Ok("17/4".into()));
        assert_eq!(f("-007"), Ok("-7".into()));
        assert_eq!(f("2147483647/-2147483647"), Ok("-1".into()));
        assert_eq!(f("+-1"), Err("\"+-1\" is not a fraction".into()));
        assert_eq!(f("99999999999/x"), Err("\"99999999999/x\" is not a fraction".into()));
        assert_eq!(f("99999999999/0"), Err("\"99999999999/0\": zero denominator".into()));
        for s in ["2147483648", "-2147483648", "1/-2147483648", "1/4294967297", "99999999999999999999999"] {
            let range =
                format!("{s:?}: numerator and denominator must lie in -2147483647..=2147483647 (32-bit quarters)");
            assert_eq!(f(s), Err(range), "{s}");
        }
    }
}
