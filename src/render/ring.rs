//! Ring modulation locked to the rendered pitch ([`Ring`]).

use super::point_curve::{Ends, PointCurve};
use super::settings::Ring;
use crate::dsp::INV_MIDI0_HZ;
use std::f64::consts::{FRAC_PI_2, TAU};

/// Time constant (s) of the power the ringed signal is matched to the dry one's over.
const LEVEL_MATCH_S: f64 = 0.05;
/// The most the ringed signal is raised to match.
const MAX_MATCH_GAIN: f64 = 4.0;

/// Power over `samples` (frames of `n_channels`), smoothed both ways by a one-pole of
/// [`LEVEL_MATCH_S`], per frame.
fn smoothed_power(samples: &[f32], n_channels: usize, rate: f64) -> Vec<f64> {
    let a = (-1.0 / (LEVEL_MATCH_S * rate)).exp();
    let mut power: Vec<f64> =
        samples.chunks_exact(n_channels).map(|f| f.iter().map(|&v| f64::from(v).powi(2)).sum()).collect();
    for pass in 0..2 {
        let mut state = 0.0;
        let mut smooth = |p: &mut f64| {
            state = a * state + (1.0 - a) * *p;
            *p = state;
        };
        if pass == 0 { power.iter_mut().for_each(&mut smooth) } else { power.iter_mut().rev().for_each(&mut smooth) }
    }
    power
}

/// Ring-modulates interleaved `samples` (`n_channels` channels at `rate` Hz, frame 0 at output
/// time 0) by a sine at `ring.ratio` times `pitch` (absolute cents over output time, held past its
/// ends). The ringed signal keeps the dry one's level (matched over [`LEVEL_MATCH_S`]), and the two
/// mix at equal power.
pub(crate) fn ring_modulate(samples: &mut [f32], n_channels: usize, rate: f64, pitch: &PointCurve, ring: Ring) {
    let angle = ring.mix_pct / 100.0 * FRAC_PI_2;
    let (dry, wet) = (angle.cos(), angle.sin());
    if wet == 0.0 {
        return;
    }
    let mut phase = 0.0f64;
    let carrier: Vec<f64> = (0..samples.len() / n_channels)
        .map(|i| {
            let c = phase.cos();
            let hz = ring.ratio * (pitch.at(i as f64 / rate, Ends::Hold) / 1200.0).exp2() / INV_MIDI0_HZ;
            phase = (phase + TAU * hz / rate) % TAU;
            c
        })
        .collect();
    let ringed: Vec<f32> = samples
        .chunks_exact(n_channels)
        .zip(&carrier)
        .flat_map(|(f, &c)| f.iter().map(move |&v| (f64::from(v) * c) as f32))
        .collect();
    let (dry_power, ringed_power) =
        (smoothed_power(samples, n_channels, rate), smoothed_power(&ringed, n_channels, rate));
    for (k, (frame, wet_frame)) in samples.chunks_exact_mut(n_channels).zip(ringed.chunks_exact(n_channels)).enumerate()
    {
        let matched = ((dry_power[k] + 1e-20) / (ringed_power[k] + 1e-20)).sqrt().min(MAX_MATCH_GAIN);
        for (v, &w) in frame.iter_mut().zip(wet_frame) {
            *v = (dry * f64::from(*v) + wet * matched * f64::from(w)) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One second of a stereo sine at `hz`, at 8 kHz.
    fn tone(hz: f64) -> Vec<f32> {
        (0..8000).flat_map(|i| [(TAU * hz * f64::from(i) / 8000.0).sin() as f32; 2]).collect()
    }

    /// Absolute cents of `hz`.
    fn cents(hz: f64) -> f64 {
        1200.0 * (hz * INV_MIDI0_HZ).log2()
    }

    /// The amplitude of `samples` (left channel) at `hz`.
    fn amplitude_at(samples: &[f32], hz: f64) -> f64 {
        let (re, im) = samples.iter().step_by(2).enumerate().fold((0.0, 0.0), |(re, im), (i, &v)| {
            let w = TAU * hz * i as f64 / 8000.0;
            (re + f64::from(v) * w.cos(), im + f64::from(v) * w.sin())
        });
        2.0 * (re * re + im * im).sqrt() / 8000.0
    }

    #[test]
    fn a_sine_splits_into_two_at_the_ratio_of_the_pitch() {
        let pitch = PointCurve::new(vec![0.0], vec![cents(200.0)]);
        let mut ringed = tone(500.0);
        ring_modulate(&mut ringed, 2, 8000.0, &pitch, Ring { ratio: 1.5, mix_pct: 100.0 });
        // 500 Hz times a 300 Hz sine: 200 and 800 Hz, nothing left at 500.
        for (hz, want) in [(200.0, 0.707), (800.0, 0.707), (500.0, 0.0)] {
            let got = amplitude_at(&ringed, hz);
            assert!((got - want).abs() < 0.01, "{hz} Hz: {got}");
        }
        assert!(ringed.as_chunks::<2>().0.iter().all(|[l, r]| l == r), "both channels alike");
        // Mixed at 0 % it is left as it is; halfway, both are there at equal power.
        let mut dry = tone(500.0);
        ring_modulate(&mut dry, 2, 8000.0, &pitch, Ring { ratio: 1.5, mix_pct: 0.0 });
        assert_eq!(dry, tone(500.0));
        let mut half = tone(500.0);
        ring_modulate(&mut half, 2, 8000.0, &pitch, Ring { ratio: 1.5, mix_pct: 50.0 });
        let power: f64 = [200.0, 500.0, 800.0].iter().map(|&hz| amplitude_at(&half, hz).powi(2)).sum();
        assert!((power - 1.0).abs() < 0.02, "{power}");
    }
}
