//! The beats of a full mix: drums, chords and voices together, where [`detect`](crate::detect)
//! hears one melody. It goes by where energy rises and never by pitch, so nothing has to be
//! told apart first.

mod novelty;
mod track;

use crate::audio::Audio;
use serde::Serialize;

/// Under this the rises don't repeat, as in a drone or rain, and there's no beat to go by: fifty stretches of narration were
/// all under 0.16, and of the songs of GTZAN that are, two beats in five were right.
const STEADY: f64 = 0.16;

/// Where the beats of a recording fall.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Beats {
    /// Beats a minute, by the middle distance between them; `None` without a steady beat.
    pub bpm: Option<f64>,
    /// Each beat's time in seconds, none without a steady beat.
    pub beats: Vec<f64>,
    /// How surely the rises repeat, from 0 to 1.
    pub confidence: f64,
}

/// The beats of `audio`, whatever plays in it.
#[must_use]
pub fn find_beats(audio: &Audio) -> Beats {
    let tracked = novelty::novelty(audio.mono(), f64::from(audio.sr())).and_then(|n| track::track(&n));
    let none = |confidence| Beats { bpm: None, beats: Vec::new(), confidence };
    let Some(tracked) = tracked else { return none(0.0) };
    if tracked.confidence < STEADY || tracked.beats.len() < 4 {
        return none(tracked.confidence);
    }
    let mut apart: Vec<f64> = tracked.beats.windows(2).map(|w| w[1] - w[0]).collect();
    apart.sort_unstable_by(f64::total_cmp);
    Beats { bpm: Some(60.0 / apart[apart.len() / 2]), beats: tracked.beats, confidence: tracked.confidence }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Interleaved;

    const SR: u32 = 44_100;

    /// A band at `times`: a kick or a snare, a hat between, and a chord held from beat to beat.
    fn band(times: &[f64], seconds: f64) -> Audio {
        let sr = f64::from(SR);
        let mut rng = notebend_testkit::XorShift64::new(3);
        let mut out = vec![0.0f64; (seconds * sr) as usize];
        let mut hit = |at: f64, long: f64, level: f64, pitch: Option<f64>| {
            for (k, v) in out.iter_mut().skip((at * sr) as usize).take((long * 6.0 * sr) as usize).enumerate() {
                let t = k as f64 / sr;
                let wave = pitch.map_or_else(|| rng.uniform(-1.0, 1.0), |hz| (std::f64::consts::TAU * hz * t).sin());
                *v += level * (t / 0.003).min(1.0) * (-t / long).exp() * wave;
            }
        };
        for (i, pair) in times.windows(2).enumerate() {
            if i % 2 == 0 {
                hit(pair[0], 0.08, 0.6, Some(55.0));
            } else {
                hit(pair[0], 0.05, 0.3, None);
            }
            hit((pair[0] + pair[1]) / 2.0, 0.015, 0.08, None);
            for hz in [220.0, 277.2, 329.6] {
                hit(pair[0], 0.3, 0.08, Some(hz * if i % 8 < 4 { 1.0 } else { 0.89 }));
            }
        }
        Interleaved::new(SR, 1, out.into_iter().map(|v| v as f32).collect()).unwrap().into()
    }

    /// Of `truth`, the share with a beat within `off` seconds, and the beats that are no such one.
    fn right(found: &[f64], truth: &[f64], off: f64) -> (f64, usize) {
        let near = |a: f64, all: &[f64]| all.iter().any(|b| (a - b).abs() <= off);
        let hit = truth.iter().filter(|&&t| near(t, found)).count();
        (hit as f64 / truth.len() as f64, found.iter().filter(|&&f| !near(f, truth)).count())
    }

    #[test]
    fn a_band_in_even_time_has_each_beat_to_a_hundredth() {
        for bpm in [72.0, 100.0, 128.0, 150.0] {
            let times: Vec<f64> = (0..60).map(|k| 0.37 + 60.0 / bpm * f64::from(k)).take_while(|t| *t < 19.0).collect();
            let found = find_beats(&band(&times, 20.0));
            assert!((found.bpm.unwrap() - bpm).abs() < 0.3, "{bpm}: {found:?}");
            let (share, extra) = right(&found.beats, &times[..times.len() - 1], 0.012);
            assert!(share > 0.99 && extra <= 1, "{bpm}: {share} right, {extra} extra");
            assert!(found.confidence > 0.5, "{bpm}: {}", found.confidence);
        }
    }

    #[test]
    fn a_band_that_speeds_up_is_followed() {
        let mut times = vec![0.4];
        while times[times.len() - 1] < 23.0 {
            let t = times[times.len() - 1];
            times.push(t + 60.0 / (96.0 + 1.5 * t));
        }
        let found = find_beats(&band(&times, 24.0));
        let (share, extra) = right(&found.beats, &times[..times.len() - 1], 0.03);
        assert!(share > 0.95 && extra <= 2, "{share} right, {extra} extra: {found:?}");
    }

    #[test]
    fn what_repeats_nowhere_has_no_beat() {
        // Hits at uneven times, a held chord, silence and next to nothing at all.
        let mut rng = notebend_testkit::XorShift64::new(11);
        let mut uneven = vec![0.2];
        while uneven[uneven.len() - 1] < 23.0 {
            uneven.push(uneven[uneven.len() - 1] + rng.uniform(0.12, 1.1));
        }
        for (what, audio) in [
            ("uneven", band(&uneven, 24.0)),
            ("held", band(&[0.1, 23.0], 24.0)),
            ("silent", band(&[], 5.0)),
            ("short", band(&[], 0.01)),
        ] {
            let found = find_beats(&audio);
            assert_eq!((found.bpm, found.beats.len()), (None, 0), "{what}: {}", found.confidence);
        }
    }

    #[test]
    fn two_channels_and_another_rate_are_the_same_beats() {
        let times: Vec<f64> = (0..36).map(|k| 0.25 + 0.5 * f64::from(k)).collect();
        let one = band(&times, 18.5);
        let both: Vec<f32> = one.mono().iter().flat_map(|&v| [v, v]).collect();
        assert_eq!(find_beats(&Interleaved::new(SR, 2, both).unwrap().into()), find_beats(&one));
        let half: Vec<f32> = one.mono().as_chunks::<2>().0.iter().map(|p| f32::midpoint(p[0], p[1])).collect();
        let found = find_beats(&Interleaved::new(SR / 2, 1, half).unwrap().into());
        assert!(right(&found.beats, &times[..35], 0.012).0 > 0.99, "{found:?}");
    }
}
