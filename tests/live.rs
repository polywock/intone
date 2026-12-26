//! The live path measured on audio, independently of its pitch detector.
use notebend::live::{LiveError, Processor, Settings};
use notebend::settings::RetuneMode;
use notebend_testkit::stats::percentile;
use notebend_testkit::{synth, yin};
use std::f64::consts::TAU;

fn tone(sr: u32, duration: f64, cents: impl Fn(f64) -> f64) -> Vec<f32> {
    let mut phase = 0.0;
    let sr = f64::from(sr);
    (0..(duration * sr) as usize)
        .map(|i| {
            let t = i as f64 / sr;
            phase += TAU * yin::cents_to_hz(cents(t)) / sr;
            (0.4 * phase.sin() + 0.15 * (2.0 * phase).sin() + 0.09 * (3.0 * phase).sin()) as f32
        })
        .collect()
}

fn process(p: &mut Processor, input: &[f32], block: usize) -> Vec<f32> {
    let mut output = input.to_vec();
    for chunk in output.chunks_mut(block) {
        p.process(chunk).unwrap();
    }
    output
}

fn hard() -> Settings {
    Settings { retune_ms: 0.0, ..Settings::default() }
}

fn pitches(samples: &[f32], sr: u32, start: f64, end: f64) -> Vec<f64> {
    let track = yin::track(samples, sr);
    let frames: Vec<_> = track.iter().filter(|f| (start..end).contains(&f.t)).collect();
    let result: Vec<_> = frames.iter().filter_map(|f| f.f0.map(yin::hz_to_cents)).collect();
    assert!(result.len() as f64 > 0.92 * frames.len() as f64, "only {} voiced of {}", result.len(), frames.len());
    result
}

#[test]
fn latency_is_fixed_on_transients_and_bypass_and_reset_clears_the_line() {
    for sr in [8000, 44100, 48000, 96000, 192_000] {
        let mut p = Processor::new(sr, 2, hard()).unwrap();
        let delay = (0.012 * f64::from(sr)).round() as usize;
        assert_eq!(p.latency_frames(), delay);
        let mut stereo = vec![0.0; delay * 6];
        stereo[0] = 1.0;
        stereo[1] = -0.5;
        let out = process(&mut p, &stereo, 62);
        assert_eq!(&out[2 * delay..], &stereo[..4 * delay]);
        assert!(out[..2 * delay].iter().all(|&x| x == 0.0));
        let audio = tone(sr, 0.25, |_| 5730.0);
        let _ = process(&mut p, &audio[..audio.len() & !1], 256);
        p.reset();
        assert_eq!(p.input_hz(), None);
        assert_eq!(p.correction_cents(), 0.0);
        let silence = vec![0.0; delay * 6];
        assert_eq!(process(&mut p, &silence, 66), silence);
        p.set_settings(Settings { bypass: true, ..hard() }).unwrap();
        let dual: Vec<_> = audio.iter().flat_map(|&x| [x, x * 0.25]).collect();
        let out = process(&mut p, &dual, 64);
        assert_eq!(&out[2 * delay..], &dual[..dual.len() - 2 * delay]);
    }
}

#[test]
fn arbitrary_block_boundaries_and_stereo_keep_the_same_pitch_and_phase() {
    let sr = 48000;
    let input = tone(sr, 1.0, |t| 5730.0 + 35.0 * (TAU * 5.0 * t).sin());
    let mut p = Processor::new(sr, 1, hard()).unwrap();
    let one = process(&mut p, &input, input.len());
    for block in [1, 31, 64, 257, 4096] {
        p.reset();
        assert_eq!(one, process(&mut p, &input, block), "block {block}");
    }
    let mut stereo = Processor::new(sr, 2, hard()).unwrap();
    for gain in [-1.0, -0.5, 0.0, 1.0] {
        stereo.reset();
        let two: Vec<_> = input.iter().flat_map(|&x| [x, gain * x]).collect();
        let out = process(&mut stereo, &two, 90);
        for (frame, mono) in out.as_chunks::<2>().0.iter().zip(&one) {
            assert!((frame[0] - mono).abs() < 1e-6);
            assert_eq!(frame[1], gain * frame[0]);
        }
    }
}

#[test]
fn steady_pitches_land_on_the_scale_and_follow_changes_during_playback() {
    for sr in [16000, 44100, 48000, 96000] {
        let mut p = Processor::new(sr, 1, hard()).unwrap();
        p.process(&mut []).unwrap();
        for (pitch, expected) in [(4535.0, 4500.0), (5765.0, 5800.0), (6928.0, 6900.0), (8067.0, 8100.0)] {
            let input = tone(sr, 0.6, |_| pitch);
            let out = process(&mut p, &input, 64);
            let errors: Vec<_> = pitches(&out, sr, 0.15, 0.55).iter().map(|x| (x - expected).abs()).collect();
            let p95 = percentile(&errors, 95.0).unwrap();
            assert!(p95 < 5.0, "{sr} Hz: {pitch} to {expected}, p95 error {p95:.1} cents");
        }
        let mut key = hard();
        key.set_key("C:major".parse().unwrap());
        p.set_settings(key).unwrap();
        let input = tone(sr, 0.6, |_| 6070.0);
        let out = process(&mut p, &input, 132);
        let mid = percentile(&pitches(&out, sr, 0.2, 0.55), 50.0).unwrap();
        assert!((mid - 6000.0).abs() < 4.0, "{mid} vs C4");
        p.set_settings(Settings { tuning_anchor: 6030.0, ..key }).unwrap();
        let out = process(&mut p, &input, 128);
        let mid = percentile(&pitches(&out, sr, 0.2, 0.55), 50.0).unwrap();
        assert!((mid - 6030.0).abs() < 4.0, "{mid} vs C4 +30");
    }
}

#[test]
fn live_modes_and_expression_on_a_vibrating_vowel() {
    let mut s = synth::scenario("long_sustain").unwrap();
    s.tuning_cents = 30.0;
    s.drift_cents = 0.0;
    s.notes.truncate(1);
    s.notes[0].vibrato = Some(synth::Vibrato { rate_hz: 5.0, depth_cents: 35.0, delay_s: 0.1 });
    let start = s.notes[0].start_s;
    s.duration_s = start + 4.2;
    let input = synth::render(&s).audio.mono();
    let stats = |settings| {
        let mut p = Processor::new(s.sr, 1, settings).unwrap();
        let out = process(&mut p, &input, 128);
        let pitches = pitches(&out, s.sr, start + 1.0, start + 3.8);
        let mean = pitches.iter().sum::<f64>() / pitches.len() as f64 - 5700.0;
        let spread = percentile(&pitches, 90.0).unwrap() - percentile(&pitches, 10.0).unwrap();
        (mean, spread)
    };
    let (mean, spread) = stats(hard());
    assert!(mean.abs() < 4.0 && spread < 15.0, "modern: {mean:.1} ± {:.1}", spread / 2.0);
    let (_, spread) = stats(Settings { mode: RetuneMode::Classic, ..hard() });
    assert!(spread > 85.0, "classic: {spread:.1} cents");
    for setting in [Settings { preserve_vibrato: 100.0, ..hard() }, Settings { humanize: 100.0, ..hard() }] {
        let (mean, spread) = stats(setting);
        assert!(mean.abs() < 4.0 && (55.0..78.0).contains(&spread), "{setting:?}: {mean:.1} ± {:.1}", spread / 2.0);
    }
    let (mean, _) = stats(Settings { flex_tune: 100.0, ..hard() });
    assert!((mean - 30.0).abs() < 2.0);
}

#[test]
fn invalid_updates_and_incomplete_blocks_leave_the_stream_unchanged() {
    for (sr, channels) in [(0, 1), (192_001, 1), (44100, 0), (48000, 3)] {
        assert!(Processor::new(sr, channels, hard()).is_err());
    }
    let mut p = Processor::new(48000, 2, hard()).unwrap();
    for bad in [
        Settings { retune_ms: f64::NAN, ..hard() },
        Settings { amount: f64::NAN, ..hard() },
        Settings { transpose_cents: 2401.0, ..hard() },
        Settings { ensemble: -1.0, ..hard() },
        Settings { mode: RetuneMode::Classic, humanize: -0.1, ..hard() },
        Settings { retune_confidence: 101.0, ..hard() },
        Settings { flex_tune: f64::INFINITY, ..hard() },
        Settings { preserve_vibrato: 101.0, ..hard() },
        Settings { scale: [false; 12], ..hard() },
        Settings { tuning_anchor: f64::NEG_INFINITY, ..hard() },
    ] {
        assert!(p.set_settings(bad).is_err());
    }
    let mut partial = [0.2, 0.5, 0.7];
    assert_eq!(p.process(&mut partial), Err(LiveError::PartialFrame));
    assert_eq!(partial, [0.2, 0.5, 0.7]);
    let mut good = Processor::new(48000, 2, hard()).unwrap();
    let samples = tone(48000, 0.3, |_| 5730.0);
    assert_eq!(process(&mut p, &samples, 128), process(&mut good, &samples, 128));
}

#[test]
fn a_legato_change_restarts_the_attack_and_a_held_new_pitch_can_cross_the_margin() {
    let sr = 48000;
    // Move down continuously over 35 ms. No individual detector update spans
    // a semitone, so a jump threshold alone would leave Humanize at 150 ms.
    for (new_pitch, expected, after) in [(5630.0, 5600.0, 0.09), (5767.0, 5800.0, 0.25)] {
        let mut p = Processor::new(sr, 1, Settings { humanize: 100.0, ..hard() }).unwrap();
        let input = tone(sr, 1.6, |t| 5730.0 + (new_pitch - 5730.0) * ((t - 1.0) / 0.035).clamp(0.0, 1.0));
        let output = process(&mut p, &input, 113);
        let landed = pitches(&output, sr, 1.0 + after, 1.0 + after + 0.10);
        let error = percentile(&landed, 50.0).unwrap() - expected;
        assert!(error.abs() < 4.0, "{new_pitch} to {expected}: off by {error} cents");
    }
}

#[test]
fn uneven_vibrato_on_a_vocal_holds_its_tone_and_keeps_its_movement_on_request() {
    use notebend_testkit::cases::{audio_path, input};
    // This A4 changes both speed and depth and includes a brief interruption.
    // Measure the rendered sound with YIN, independently of the live detector.
    let clip = notebend::load(audio_path(input("music_vibrato_wide"))).unwrap();
    let sr = clip.sr();
    let input = &clip.mono()[..5 * sr as usize];
    let measure = |keep| {
        let settings = Settings { preserve_vibrato: keep, ..hard() };
        let mut p = Processor::new(sr, 1, settings).unwrap();
        let output = process(&mut p, input, 127);
        let errors: Vec<_> = pitches(&output, sr, 1.2, 4.5).iter().map(|c| (c - 6900.0).abs()).collect();
        let p90 = percentile(&errors, 90.0).unwrap();
        let far = errors.iter().filter(|&&e| e > 50.0).count() as f64 / errors.len() as f64;
        (p90, far)
    };
    let (locked, far) = measure(0.0);
    let (kept, _) = measure(100.0);
    assert!(locked < 20.0 && far < 0.065, "p90 {locked:.1} cents, {far:.3} past the midpoint");
    assert!((35.0..75.0).contains(&kept), "preserved p90 {kept:.1} cents");
}

#[test]
fn confidence_reduces_the_requested_shift_on_a_voice_in_noise() {
    let mut clear = Processor::new(48000, 1, hard()).unwrap();
    let mut weighted = Processor::new(48000, 1, Settings { retune_confidence: 100.0, ..hard() }).unwrap();
    let mut rng = notebend_testkit::XorShift64::new(47);
    let mut weights = Vec::new();
    for k in 0..400 {
        let mut block = [0.0f32; 240];
        for (j, x) in block.iter_mut().enumerate() {
            let t = (240 * k + j) as f64 / 48000.0;
            let noise = if k < 200 { 0.0 } else { 0.2 * rng.normal() };
            *x = (0.1 * (TAU * 224.0 * t).sin() + noise) as f32;
        }
        let mut other = block;
        clear.process(&mut block).unwrap();
        weighted.process(&mut other).unwrap();
        assert_eq!(clear.input_hz(), weighted.input_hz());
        if (50..200).contains(&k) {
            assert!((clear.correction_cents() - weighted.correction_cents()).abs() < 0.1);
        } else if k > 210 && clear.correction_cents().abs() > 10.0 {
            weights.push(weighted.correction_cents() / clear.correction_cents());
        }
    }
    assert!(weights.len() > 80);
    let median = percentile(&weights, 50.0).unwrap();
    assert!((0.4..0.85).contains(&median), "fraction of correction left in noise: {median}");
}

#[test]
fn voice_pitch_and_correction_strength_are_independent() {
    let input = tone(44100, 0.75, |_| 5730.0);
    for (amount, transpose_cents, want) in [(0.0, 500.0, 6230.0), (50.0, -200.0, 5515.0), (100.0, 300.0, 6000.0)] {
        let mut p = Processor::new(44100, 1, Settings { amount, transpose_cents, ..hard() }).unwrap();
        let out = process(&mut p, &input, 128);
        let mid = percentile(&pitches(&out, 44100, 0.2, 0.65), 50.0).unwrap();
        assert!((mid - want).abs() < 6.0, "{mid} vs {want}");
    }
}

#[test]
fn octave_down_does_not_wrap_back_to_unison() {
    for sr in [8000, 44100, 48000] {
        for cents in [3900.0, 5700.0] {
            let input = tone(sr, 0.8, |_| cents);
            let settings = Settings { transpose_cents: -1200.0, amount: 0.0, ..hard() };
            let mut p = Processor::new(sr, 1, settings).unwrap();
            let out = process(&mut p, &input, 128);
            let hz = yin::cents_to_hz(cents - 1200.0);
            let amplitude = |f: f64| {
                let mut c = 0.0;
                let mut s = 0.0;
                for (i, &x) in out.iter().enumerate().skip(sr as usize / 5) {
                    let phase = TAU * f * i as f64 / f64::from(sr);
                    c += f64::from(x) * phase.cos();
                    s += f64::from(x) * phase.sin();
                }
                c.hypot(s) / f64::from(sr)
            };
            assert!(amplitude(hz) > 0.05 && amplitude(hz) > amplitude(2.0 * hz), "{sr} Hz, {hz}");
        }
    }
}
