//! Pitch in cents above MIDI note 0: `1200 * log2(f / f0)` with `f0` = 8.1758 Hz, so A440 is 6900.

/// Cents per natural-log unit of frequency ratio.
pub(crate) const CENTS_PER_LN: f64 = 1200.0 / std::f64::consts::LN_2;

/// The reciprocal of MIDI note 0's frequency, `2^(69/12) / 440` per hertz.
pub(crate) const INV_MIDI0_HZ: f64 = 0.122_312_205_855_085_75;

/// The pitch in cents of a `period`-sample period at sample rate `sr`.
#[inline]
pub(crate) fn period_cents(sr: f64, period: f64) -> f64 {
    (sr / period * INV_MIDI0_HZ).ln() * CENTS_PER_LN
}

/// [`period_cents`] of each period, at sample rate `sr`.
pub(crate) fn cents_of_period(sr: f64, period: &[f64]) -> Vec<f64> {
    period.iter().map(|&p| period_cents(sr, p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;

    #[test]
    fn a440_is_6900_cents() {
        let c = cents_of_period(44100.0, &[44100.0 / 440.0, 44100.0 / 220.0]);
        assert!((c[0] - 6900.0).abs() < 1e-9 && (c[1] - 5700.0).abs() < 1e-9, "{c:?}");
        assert!((period_cents(44100.0, 44100.0 / 440.0) - 6900.0).abs() < 1e-9);
    }

    #[test]
    fn cents_of_period_is_1200_log2_of_the_frequency_over_midi_0() {
        let midi0_hz = 440.0 * 2f64.powf(-69.0 / 12.0);
        let mut g = XorShift64::new(20_261_126);
        let period = g.uniforms(4000, 20.0, 2000.0);
        for sr in [44100.0, 48000.0, 22050.0] {
            let c = cents_of_period(sr, &period);
            assert_eq!(c.len(), period.len());
            for (&p, &got) in period.iter().zip(&c) {
                let want = 1200.0 * (sr / p / midi0_hz).log2();
                assert!((got - want).abs() < 1e-9, "sr {sr} period {p}: {got} vs {want}");
            }
            let doubled: Vec<f64> = period.iter().map(|&p| 2.0 * p).collect();
            for (lo, hi) in cents_of_period(sr, &doubled).iter().zip(&c) {
                assert!((hi - lo - 1200.0).abs() < 1e-9, "an octave per doubled period");
            }
        }
    }
}
