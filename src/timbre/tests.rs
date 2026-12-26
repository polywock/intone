use super::*;
use crate::analysis::PostInfo;
use crate::util::index::signed;
use notebend_testkit::XorShift64;
use std::f64::consts::TAU;

/// Formant (frequency, bandwidth) pairs in Hz of three vowels.
const AH: [(f64, f64); 5] = [(730.0, 70.0), (1090.0, 90.0), (2440.0, 120.0), (3400.0, 150.0), (4300.0, 200.0)];
const EE: [(f64, f64); 5] = [(280.0, 70.0), (2250.0, 90.0), (2900.0, 120.0), (3500.0, 150.0), (4300.0, 200.0)];
const OO: [(f64, f64); 5] = [(310.0, 70.0), (870.0, 90.0), (2240.0, 120.0), (3300.0, 150.0), (4300.0, 200.0)];

/// The gain at `hz` of a cascade of two-pole resonances (unity at 0 Hz).
fn formant_gain(hz: f64, formants: &[(f64, f64)]) -> f64 {
    formants
        .iter()
        .map(|&(f, bandwidth)| {
            let h = bandwidth / 2.0;
            (f * f + h * h) / (((hz - f).powi(2) + h * h) * ((hz + f).powi(2) + h * h)).sqrt()
        })
        .product()
}

/// `len` samples of a voice at `f0` Hz singing the vowel `formants`: harmonics below 8 kHz with a
/// -6 dB/octave tilt, at about -20 dBFS.
fn vowel(sr: f64, len: usize, f0: f64, formants: &[(f64, f64)]) -> Vec<f32> {
    #[expect(clippy::maybe_infinite_iter, reason = "the harmonics end below 8 kHz")]
    let harmonics: Vec<(f64, f64)> = (1..)
        .map(|k| f64::from(k) * f0)
        .take_while(|&hz| hz < 8000.0f64.min(0.45 * sr))
        .map(|hz| (hz, formant_gain(hz, formants) * f0 / hz))
        .collect();
    let peak = harmonics.iter().map(|h| h.1).sum::<f64>();
    (0..len)
        .map(|i| {
            let t = i as f64 / sr;
            (harmonics.iter().map(|&(hz, gain)| gain * (TAU * hz * t).sin()).sum::<f64>() * 0.3 / peak) as f32
        })
        .collect()
}

/// `len` samples of white noise of RMS `level`.
fn noise(rng: &mut XorShift64, len: usize, level: f64) -> Vec<f32> {
    rng.normals(len).into_iter().map(|v| (v * level) as f32).collect()
}

/// A sung note over `start..start + len` with sibilant parts `sibilance`.
fn note(start: i64, len: i64, sibilance: Sibilance) -> Note {
    Note {
        start,
        len,
        separation: None,
        silent: false,
        pitch_center: Some(6000.0),
        quick_pitch_center: Some(6000.0),
        anchor: 0,
        release: len,
        pitch_onset: 0,
        attack: None,
        approach: None,
        split: crate::analysis::Split::default(),
        post: PostInfo { sibilance, ..PostInfo::unrefined() },
    }
}

fn assert_near(got: Option<f64>, want: f64, tolerance: f64, what: &str) {
    let got = got.unwrap_or_else(|| panic!("{what}: none"));
    assert!((got - want).abs() <= tolerance, "{what}: {got} vs {want}");
}

#[test]
fn formants_of_a_sung_vowel_are_the_vowels_at_every_sample_rate() {
    for sr in [16_000u32, 44_100, 48_000, 96_000] {
        let rate = f64::from(sr);
        let mut analyzer = Analyzer::new(sr);
        for (name, formants) in [("ah", &AH), ("ee", &EE), ("oo", &OO)] {
            // Harmonics sample the formants at multiples of the pitch: lower pitch, closer.
            for (f0, tolerance) in [(98.0, 0.07), (131.0, 0.10), (196.0, 0.16)] {
                let len = (0.5 * rate) as usize;
                let mono = vowel(rate, len, f0, formants);
                let got = analyzer.measure(&mono, &note(0, signed(len), Sibilance::None));
                let found = got.formants.unwrap_or_else(|| panic!("{name} at {f0} Hz, {sr} Hz: no formants"));
                for (i, (g, (want, _))) in found.iter().zip(formants).enumerate() {
                    assert!(
                        (g - want).abs() <= tolerance * want + 0.5,
                        "{name} at {f0} Hz, {sr} Hz: F{} {g} vs {want} ({found:?})",
                        i + 1
                    );
                    assert_eq!(g.fract(), 0.0, "whole Hz");
                }
                assert_eq!((got.head_centroid, got.tail_centroid, got.whole_centroid), (None, None, None));
            }
        }
    }
}

#[test]
fn formants_are_those_of_the_voiced_part_at_its_loudest() {
    let (sr, rate) = (44_100u32, 44_100.0);
    let mut rng = XorShift64::new(0x5eed_71b0);
    let mut analyzer = Analyzer::new(sr);
    // An "s", then a quiet "ee" (40 dB down) that swells into an "ah", then an "s" again.
    let part = (0.2 * rate) as usize;
    let quiet: Vec<f32> = vowel(rate, part, 110.0, &EE).iter().map(|v| v * 0.01).collect();
    let mono =
        [noise(&mut rng, part, 0.05), quiet, vowel(rate, part, 110.0, &AH), noise(&mut rng, part, 0.05)].concat();
    let p = signed(part);
    let whole = analyzer.measure(&mono, &note(0, 4 * p, Sibilance::edges(Some(p), Some(3 * p))));
    let ah = analyzer.measure(&mono, &note(2 * p, p, Sibilance::None)).formants.unwrap();
    let found = whole.formants.expect("formants");
    for (g, w) in found.iter().zip(ah) {
        assert!((g - w).abs() <= 0.03 * w, "{found:?} vs the ah alone, {ah:?}");
    }
    // Read as voiced, the same span holds the noise too.
    let unmarked = analyzer.measure(&mono, &note(0, 4 * p, Sibilance::None));
    assert_eq!((unmarked.head_centroid, unmarked.tail_centroid), (None, None));
    assert!(whole.head_centroid.is_some() && whole.tail_centroid.is_some() && whole.whole_centroid.is_none());
}

#[test]
fn notes_without_a_voiced_part_have_no_formants() {
    let (sr, rate) = (44_100u32, 44_100.0);
    let mut analyzer = Analyzer::new(sr);
    let len = (0.3 * rate) as usize;
    let mono = vowel(rate, len, 110.0, &AH);
    let n = signed(len);
    let silent = Note { silent: true, pitch_center: None, quick_pitch_center: None, ..note(0, n, Sibilance::None) };
    assert_eq!(analyzer.measure(&mono, &silent), Timbre::default());
    let whole = analyzer.measure(&mono, &note(0, n, Sibilance::Whole));
    assert!(whole.formants.is_none() && whole.whole_centroid.is_some());
    // A head reaching or passing the note's end leaves nothing voiced.
    for head in [n, n + 500] {
        let covered = analyzer.measure(&mono, &note(0, n, Sibilance::edges(Some(head), None)));
        assert!(covered.formants.is_none() && covered.head_centroid.is_some(), "head {head}");
        assert_eq!((covered.tail_centroid, covered.whole_centroid), (None, None));
    }
    // Under half a frame (20 ms): too short.
    let brief = analyzer.measure(&mono, &note(0, n, Sibilance::edges(Some(n - 800), None)));
    assert!(brief.formants.is_none());
    assert!(analyzer.measure(&mono, &note(0, 1000, Sibilance::None)).formants.is_some(), "23 ms is enough");
    // Silence has no resonances; a note outside the audio has nothing.
    assert_eq!(analyzer.measure(&vec![0.0; len], &note(0, n, Sibilance::None)), Timbre::default());
    assert_eq!(analyzer.measure(&mono, &note(10 * n, n, Sibilance::edges(Some(n / 2), None))), Timbre::default());
    // Too low a rate for three formants; the centroid still works.
    let mut low = Analyzer::new(4000);
    assert!(low.measure(&vowel(4000.0, 4000, 110.0, &AH), &note(0, 4000, Sibilance::None)).formants.is_none());
    assert!(low.measure(&vowel(4000.0, 4000, 110.0, &AH), &note(0, 4000, Sibilance::Whole)).whole_centroid.is_some());
}

#[test]
fn the_centroid_is_the_power_weighted_mean_frequency() {
    for sr in [16_000u32, 44_100, 48_000] {
        let rate = f64::from(sr);
        let mut analyzer = Analyzer::new(sr);
        let len = (0.1 * rate) as usize;
        let tone = |hz: f64, gain: f64| -> Vec<f32> {
            (0..len).map(|i| (gain * (TAU * hz * i as f64 / rate).sin()) as f32).collect()
        };
        let mix = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
        let whole = |analyzer: &mut Analyzer, mono: &[f32]| {
            analyzer.measure(mono, &note(0, signed(mono.len()), Sibilance::Whole)).whole_centroid
        };
        let bin = rate / 2048.0;
        assert_near(whole(&mut analyzer, &tone(6000.0, 0.1)), 6000.0, bin, "a tone");
        assert_near(whole(&mut analyzer, &mix(&tone(3000.0, 0.1), &tone(7000.0, 0.1))), 5000.0, bin, "two tones");
        // Twice the amplitude is four times the power: (3000 + 4 * 7000) / 5.
        assert_near(whole(&mut analyzer, &mix(&tone(3000.0, 0.1), &tone(7000.0, 0.2))), 6200.0, bin, "louder");
        // Below 500 Hz does not count, but a frame's window leaks some of it.
        assert_near(whole(&mut analyzer, &mix(&tone(200.0, 0.1), &tone(4000.0, 0.05))), 4000.0, 25.0, "hum");
        // White noise: the middle of the band.
        let mut rng = XorShift64::new(0x5eed_71b1);
        let top = 11_000.0f64.min(rate / 2.0);
        let white = noise(&mut rng, (0.5 * rate) as usize, 0.05);
        assert_near(whole(&mut analyzer, &white), (500.0 + top) / 2.0, 0.03 * top, "white noise");
    }
}

#[test]
fn each_sibilant_part_has_its_own_centroid() {
    let (sr, rate) = (44_100u32, 44_100.0);
    let mut analyzer = Analyzer::new(sr);
    let tone = |hz: f64, len: usize| -> Vec<f32> {
        (0..len).map(|i| (0.1 * (TAU * hz * i as f64 / rate).sin()) as f32).collect()
    };
    let part = 4410usize;
    let lead = 1000usize;
    let mono = [vec![0.0; lead], tone(7000.0, part), vowel(rate, 3 * part, 110.0, &AH), tone(3500.0, part)].concat();
    let (p, start) = (signed(part), signed(lead));
    let got = analyzer.measure(&mono, &note(start, 5 * p, Sibilance::edges(Some(p), Some(4 * p))));
    assert_near(got.head_centroid, 7000.0, 30.0, "head");
    assert_near(got.tail_centroid, 3500.0, 30.0, "tail");
    assert_eq!(got.whole_centroid, None);
    assert_near(got.formants.map(|f| f[0]), 730.0, 60.0, "F1 between them");
    // 5 ms is the shortest part with a centroid.
    let short = |analyzer: &mut Analyzer, head: i64| {
        analyzer.measure(&mono, &note(start, 5 * p, Sibilance::edges(Some(head), None))).head_centroid
    };
    assert_near(short(&mut analyzer, 221), 7000.0, 150.0, "5 ms");
    assert_eq!(short(&mut analyzer, 220), None, "under 5 ms");
    // A pause (under -80 dBFS, or silence) has none.
    let hiss: Vec<f32> = tone(7000.0, part).iter().map(|v| v * 5e-4).collect();
    assert_eq!(analyzer.measure(&hiss, &note(0, p, Sibilance::Whole)).whole_centroid, None, "-89 dBFS");
    assert_eq!(analyzer.measure(&vec![0.0; part], &note(0, p, Sibilance::Whole)).whole_centroid, None);
    assert_eq!(analyzer.measure(&vec![f32::NAN; 4410], &note(0, p, Sibilance::Whole)).whole_centroid, None);
    // A part running past the audio is measured up to its end.
    let cut = analyzer.measure(&mono[..lead + part / 2], &note(start, 5 * p, Sibilance::edges(Some(p), None)));
    assert_near(cut.head_centroid, 7000.0, 30.0, "cut off");
}

#[test]
fn frames_are_spread_over_the_span() {
    let starts = |from, to, window, hop, most| frame_starts(from..to, window, hop, most).collect::<Vec<i64>>();
    assert_eq!(starts(100, 200, 40, 20, 99), [100, 120, 140, 160]);
    assert_eq!(starts(100, 190, 40, 20, 99), [100, 125, 150], "the last frame ends with the span");
    assert_eq!(starts(100, 200, 40, 20, 3), [100, 130, 160], "fewer, as far apart");
    assert_eq!(starts(100, 150, 40, 20, 99), [105], "one frame is centred");
    assert_eq!(starts(100, 130, 40, 20, 99), [95], "also when it is longer than the span");
    assert_eq!(starts(100, 120, 40, 20, 99), [90], "down to half a frame");
    assert_eq!(starts(100, 119, 40, 20, 99), [0i64; 0]);
    assert_eq!(starts(100, 100, 40, 20, 99), [0i64; 0]);
    assert_eq!(starts(200, 100, 40, 20, 99), [0i64; 0], "an empty span");
}
