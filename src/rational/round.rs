//! How the tempo code rounds to whole beats and grid steps.

/// How a value is rounded to an integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoundMode {
    /// To nearest, halves away from zero (`f64::round`).
    HalfAway,
    /// Toward negative infinity.
    Floor,
    /// Toward positive infinity.
    Ceil,
    /// Toward zero.
    Trunc,
    /// To nearest, halves up: `floor(x + 0.5)`.
    HalfUp,
}

impl RoundMode {
    /// `x` rounded to an integer by this mode (NaN and the infinities as they are).
    pub(crate) fn round(self, x: f64) -> f64 {
        match self {
            RoundMode::HalfAway => x.round(),
            RoundMode::Floor => x.floor(),
            RoundMode::Ceil => x.ceil(),
            RoundMode::Trunc => x.trunc(),
            RoundMode::HalfUp => (x + 0.5).floor(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RoundMode::*;

    #[test]
    fn rounding_a_double_follows_the_mode() {
        for (x, want) in [(0.5, 1.0), (1.5, 2.0), (2.5, 3.0), (-0.5, -1.0), (-2.5, -3.0)] {
            assert_eq!(HalfAway.round(x), want, "{x}");
        }
        assert_eq!(Floor.round(-2.5), -3.0);
        assert_eq!(Ceil.round(-2.5), -2.0);
        assert_eq!(Trunc.round(-2.5), -2.0);
        assert_eq!(HalfUp.round(-2.5), -2.0);
        for m in [HalfAway, Floor, Ceil, Trunc, HalfUp] {
            assert!(m.round(f64::NAN).is_nan());
            assert_eq!(m.round(f64::INFINITY), f64::INFINITY);
        }
    }
}
