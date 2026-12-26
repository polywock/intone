//! Effects measured on synthetic scenarios with exact ground truth: each effect must do what it
//! claims on the material it claims it for, and leave the rest alone.

use notebend::settings::{
    ApproachMode, Edits, Harmony, MacroSettings, NoteEdit, Scatter, TempoGrid, TempoSpec, ToolSettings, Vibrato, Wobble,
};
use notebend_testkit::ScratchDir;
use notebend_testkit::stats::percentile;
use notebend_testkit::synth::{self, GroundTruth, NoiseKind, Scenario};
use notebend_testkit::wav;
use notebend_testkit::yin::{self, YinFrame};
use std::f64::consts::TAU;

/// A detected scenario, with its ground truth.
struct Voice {
    name: &'static str,
    scenario: Scenario,
    analysis: notebend::Analysis,
    truth: GroundTruth,
}

impl Voice {
    fn new(name: &'static str) -> Voice {
        Self::from_scenario(synth::scenario(name).unwrap_or_else(|| panic!("no scenario {name}")))
    }

    fn from_scenario(scenario: Scenario) -> Voice {
        let name = scenario.name;
        let rendered = synth::render(&scenario);
        let dir = ScratchDir::new(&format!("effects-{name}"));
        let path = dir.join(format!("{name}.wav"));
        std::fs::write(&path, wav::encode_f32(&rendered.audio)).unwrap();
        let analysis = notebend::detect_file(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        Voice { name, scenario, analysis, truth: rendered.truth }
    }

    fn sr(&self) -> f64 {
        f64::from(self.truth.sr)
    }

    /// Mono mix rendered with `tools` at the scenario's rate.
    fn render(&self, tools: ToolSettings) -> Vec<f32> {
        self.render_edited(&Edits::default(), tools)
    }

    /// [`render`](Self::render) with note edits.
    fn render_edited(&self, edits: &Edits, tools: ToolSettings) -> Vec<f32> {
        self.render_with(edits, &MacroSettings { tools, ..MacroSettings::default() })
    }

    /// Mono mix rendered with `edits` and `settings`.
    fn render_with(&self, edits: &Edits, settings: &MacroSettings) -> Vec<f32> {
        let (detection, context) = (&self.analysis.detection, &self.analysis.context);
        let out = notebend::render(detection, edits, settings, Some(context), self.truth.sr)
            .unwrap_or_else(|e| panic!("{}: {e}", self.name));
        let channels = out.n_channels();
        out.samples().chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32).collect()
    }

    /// Each note's pitch in `samples`, absolute cents: median f0 over its middle half, by an
    /// independent tracker.
    fn note_cents(&self, samples: &[f32]) -> Vec<f64> {
        let frames = yin::track(samples, self.truth.sr);
        let notes = self.truth.notes.iter();
        notes
            .map(|n| {
                let quarter = 0.25 * (n.end_s - n.start_s);
                let sung = frames.iter().filter(|f| (n.start_s + quarter..n.end_s - quarter).contains(&f.t));
                let cents: Vec<f64> = sung.filter_map(|f| f.f0).map(yin::hz_to_cents).collect();
                percentile(&cents, 50.0).unwrap_or_else(|| panic!("{}: no pitch at {} s", self.name, n.start_s))
            })
            .collect()
    }

    /// Each note's pitch in `alone` less its pitch in `lead`, cents.
    fn detunes(&self, alone: &[f32], lead: &[f32]) -> Vec<f64> {
        self.note_cents(alone).iter().zip(self.note_cents(lead)).map(|(d, l)| d - l).collect()
    }

    /// Shift of each note's spectral envelope in `samples`, in cents (positive: higher, a smaller
    /// voice). The partials below 3.5 kHz at the note's pitch are fitted to the known envelope
    /// ([`Scenario::spectral_envelope`]) moved by a shift.
    fn envelope_shifts(&self, samples: &[f32]) -> Vec<f64> {
        let pitches = self.note_cents(samples);
        let notes = self.truth.notes.iter().zip(pitches);
        notes.map(|(n, cents)| self.envelope_shift_at(samples, n.vowel, cents, 0.5 * (n.start_s + n.end_s))).collect()
    }

    /// [`envelope_shifts`](Self::envelope_shifts) of one note of `vowel` sung at `cents`, over
    /// 0.1 s about `middle` (s).
    fn envelope_shift_at(&self, samples: &[f32], vowel: synth::Vowel, cents: f64, middle: f64) -> f64 {
        let sr = self.sr();
        let f0 = yin::cents_to_hz(cents);
        // 0.1 s under a Hann window (20 Hz partials, which hold the drift).
        let (from, len) = (((middle - 0.05) * sr) as usize, (0.1 * sr) as usize);
        let partials = partial_levels(&samples[from..from + len], f0, sr);
        // Spread of the partials about the envelope shifted by `shift`.
        let misfit = |shift: f64| {
            let ratio = (shift / 1200.0).exp2();
            let off: Vec<f64> = partials
                .iter()
                .map(|&(hz, db)| db - 20.0 * self.scenario.spectral_envelope(vowel, hz / ratio).log10())
                .collect();
            let mean = off.iter().sum::<f64>() / off.len() as f64;
            off.iter().map(|d| (d - mean).powi(2)).sum::<f64>()
        };
        let shifts = (-600..=600).map(|step| f64::from(step) * 2.0);
        shifts.min_by(|a, b| misfit(*a).total_cmp(&misfit(*b))).expect("a shift")
    }

    /// RMS level in dB of the middle 60 % of `start_s..end_s`.
    fn level_db(&self, samples: &[f32], start_s: f64, end_s: f64) -> f64 {
        let margin = 0.2 * (end_s - start_s);
        let at = |t: f64| ((t * self.sr()).round() as usize).min(samples.len());
        let span = &samples[at(start_s + margin)..at(end_s - margin)];
        assert!(!span.is_empty(), "{}: nothing rendered at {start_s} to {end_s} s", self.name);
        let mean_square = span.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / span.len() as f64;
        10.0 * mean_square.max(1e-20).log10()
    }
}

/// Tools that change nothing but plan the render as any tool does: what a tool's render is
/// compared with.
fn planned() -> ToolSettings {
    ToolSettings { sibilant_level: Some(0.0), ..ToolSettings::default() }
}

/// The pitch `track` adds to `plain`, frame by frame: (time, cents).
fn added_cents(track: &[YinFrame], plain: &[YinFrame]) -> Vec<(f64, f64)> {
    track
        .iter()
        .zip(plain)
        .filter_map(|(a, b)| Some((a.t_frame, yin::hz_to_cents(a.f0?) - yin::hz_to_cents(b.f0?))))
        .collect()
}

/// The largest difference between `a` and `b`, value by value.
fn largest_move(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// `(Hz, dB)` of each partial of `f0` below 3.5 kHz in `frame`, under a Hann window.
#[expect(clippy::maybe_infinite_iter, reason = "the partials end at 3.5 kHz for any `f0` > 0")]
fn partial_levels(frame: &[f32], f0: f64, sr: f64) -> Vec<(f64, f64)> {
    let len = frame.len();
    let level = |hz: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in frame.iter().enumerate() {
            let window = 0.5 - 0.5 * (TAU * i as f64 / len as f64).cos();
            let phase = TAU * hz * i as f64 / sr;
            re += f64::from(v) * window * phase.cos();
            im += f64::from(v) * window * phase.sin();
        }
        10.0 * (re * re + im * im).max(1e-30).log10()
    };
    (1..).map(|k| f64::from(k) * f0).take_while(|&hz| hz < 3500.0).map(|hz| (hz, level(hz))).collect()
}

/// `--de-ess`: the "s" sounds get quieter by the strength asked for, and nothing else changes.
#[test]
fn de_essing_turns_down_the_s_and_leaves_the_sh_and_the_notes() {
    let voice = Voice::new("sibilant_words");
    // Compared with a plain render: no de-essing.
    let plain = voice.render(planned());
    // How much quieter each truth span is in `render` than `plain`, in dB.
    let drops = |render: &[f32], kind: NoiseKind| -> Vec<f64> {
        let spans = voice.truth.sibilants.iter().filter(|s| s.kind == kind);
        spans.map(|s| voice.level_db(&plain, s.start_s, s.end_s) - voice.level_db(render, s.start_s, s.end_s)).collect()
    };
    let note_drops = |render: &[f32]| -> Vec<f64> {
        let notes = voice.truth.notes.iter();
        notes.map(|n| voice.level_db(&plain, n.start_s, n.end_s) - voice.level_db(render, n.start_s, n.end_s)).collect()
    };
    assert!(drops(&plain, NoiseKind::S).len() >= 5 && drops(&plain, NoiseKind::Sh).len() >= 2, "the scenario's sounds");

    let within = |values: &[f64], range: std::ops::RangeInclusive<f64>, what: &str| {
        assert!(values.iter().all(|v| range.contains(v)), "{what}: {values:?} not all in {range:?} dB");
    };

    // At full strength an "s" loses all its sibilant energy, except the lows of one that leads
    // into a note.
    let full = voice.render(ToolSettings { de_ess: Some(100.0), ..ToolSettings::default() });
    within(&drops(&full, NoiseKind::S), 20.0..=f64::INFINITY, "s at 100 %");
    within(&drops(&full, NoiseKind::Sh), -0.1..=0.1, "sh at 100 %");
    within(&note_drops(&full), -0.1..=0.1, "notes at 100 %");
    // Half strength: half the amplitude, 6 dB.
    let half = voice.render(ToolSettings { de_ess: Some(50.0), ..ToolSettings::default() });
    within(&drops(&half, NoiseKind::S), 5.5..=6.6, "s at 50 %");
    within(&drops(&half, NoiseKind::Sh), -0.1..=0.1, "sh at 50 %");
    // The centroid decides harshness: from 3 kHz "sh" goes too, from 11 kHz nothing does.
    let from =
        |hz: f64| voice.render(ToolSettings { de_ess: Some(100.0), de_ess_above: Some(hz), ..Default::default() });
    let low = from(3000.0);
    within(&drops(&low, NoiseKind::S), 20.0..=f64::INFINITY, "s from 3 kHz");
    within(&drops(&low, NoiseKind::Sh), 4.0..=f64::INFINITY, "sh from 3 kHz");
    let high = from(11_000.0);
    within(&drops(&high, NoiseKind::S), -0.1..=0.1, "s from 11 kHz");
    within(&note_drops(&low), -0.1..=0.1, "notes from 3 kHz");
}

/// `--contour`: each note keeps the asked share of its distance from the median pitch, or from a
/// centre given.
#[test]
fn the_contour_scales_each_notes_distance_from_the_median_pitch() {
    // E major scale up and down from E2: 15 notes, median A2.
    let voice = Voice::new("bass_scale");
    let truth: Vec<f64> = voice.truth.notes.iter().map(|n| n.cents).collect();
    let median = 4500.0;
    assert_eq!(percentile(&truth.iter().map(|c| (c / 100.0).round() * 100.0).collect::<Vec<_>>(), 50.0), Some(median));
    // Kept, monotone, mirrored, exaggerated, halved; then about a centre given (C3 and E2).
    let cases = [
        (100.0, None),
        (0.0, None),
        (-100.0, None),
        (150.0, None),
        (50.0, None),
        (0.0, Some("C3")),
        (150.0, Some("E2")),
    ];
    for (percent, center) in cases {
        let factor = percent / 100.0;
        let text = center.map_or(format!("{percent}"), |c| format!("{percent}:{c}"));
        let render = voice.render(ToolSettings { contour: Some(text.parse().unwrap()), ..ToolSettings::default() });
        let about = center.map_or(median, |c| notebend::pitch::note_cents(c).unwrap());
        let errors: Vec<f64> = voice
            .note_cents(&render)
            .iter()
            .zip(&truth)
            .map(|(got, sung)| got - (about + (sung - about) * factor))
            .collect();
        // Pitch-centre error (up to 4 cents) stays at 100 %; the rest scales with `1 - factor`.
        let limit = 1.0 + 5.5 * (1.0 - factor).abs();
        assert!(errors.iter().all(|e| e.abs() <= limit), "{text}: {errors:.1?} ct, limit {limit}");
    }
}

/// `--formant-follow`: each note's formants move by the asked share of its distance from the
/// median pitch; its pitch stays.
#[test]
fn the_formants_follow_each_notes_distance_from_the_median_pitch() {
    let voice = Voice::new("bass_scale");
    let truth: Vec<f64> = voice.truth.notes.iter().map(|n| n.cents).collect();
    let median = 4500.0;
    // Compared with renders the tools planned too.
    let plain = voice.render(planned());
    let plain_cents = voice.note_cents(&plain);
    // Same shifts asked note by note, as shares of the median detected pitch distance.
    let notes = voice.analysis.detection.notes();
    let sung = |n: &notebend::Note| n.pitch_center.filter(|_| n.post.sibilance != notebend::Sibilance::Whole);
    let mut pitches: Vec<(f64, i64)> = notes.iter().filter_map(|n| Some((sung(n)?, n.len))).collect();
    pitches.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = pitches.iter().map(|p| p.1).sum::<i64>() / 2;
    let mut below = 0;
    let detected_median = pitches.iter().find(|p| (below += p.1, below > half).1).expect("a sung note").0;
    assert!((detected_median - median).abs() < 5.0, "the detected median, {detected_median} ct");
    for percent in [100.0, -100.0, 50.0] {
        let render = voice.render(ToolSettings { formant_follow: Some(percent), ..ToolSettings::default() });
        let by_note = notes.iter().map(|n| {
            let formant_cents = sung(n).map_or(0.0, |pitch| (pitch - detected_median) * percent / 100.0);
            Some(NoteEdit { formant_cents, ..NoteEdit::default() })
        });
        let edited = voice.render_edited(&Edits::PerNote(by_note.collect()), planned());
        assert!(render == edited, "{percent} %: not the render of the same formant shifts given note by note");
        assert!(render != plain, "{percent} %: nothing changed");
        // Upward shift moves the envelope that far; downward is not measurable (partial spacing).
        for ((shift, sung), n) in voice.envelope_shifts(&render).iter().zip(&truth).zip(&voice.truth.notes) {
            let want = (sung - median) * percent / 100.0;
            let ok = want <= 0.0 || (shift - want).abs() <= 80.0 + 0.2 * want;
            assert!(ok, "{percent} %: the note at {} s is shifted {shift} ct, not {want}", n.start_s);
        }
        // The pitch stays.
        let moved = largest_move(&voice.note_cents(&render), &plain_cents);
        assert!(moved <= 0.5, "{percent} %: a pitch moved {moved} ct");
    }
    // The measure itself: the plain render reads as unshifted.
    let unshifted = voice.envelope_shifts(&plain);
    assert!(unshifted.iter().all(|s| s.abs() <= 40.0), "the plain render: {unshifted:?} ct");
}

/// `--pitch-transition`: the shift change between notes takes the asked share of its usual time.
#[test]
fn the_pitch_transition_sets_how_long_a_change_of_pitch_shift_takes() {
    let voice = Voice::new("baritone_legato");
    let sr = voice.sr();
    let notes = voice.analysis.detection.notes();
    let sung = |n: &notebend::Note| n.pitch_center.is_some() && n.post.sibilance != notebend::Sibilance::Whole;
    // Every other note a tone up: each join is a 200 cent step.
    let step = 200.0;
    let shifted = |k: usize| k % 2 == 1;
    let edits = Edits::PerNote(
        (0..notes.len())
            .map(|k| Some(NoteEdit { pitch_cents: if shifted(k) { step } else { 0.0 }, ..NoteEdit::default() }))
            .collect(),
    );
    let plain = yin::track(&voice.render(planned()), voice.truth.sr);
    // Rise time (s) from 10 % to 90 % of the step, at joins of notes of 0.3 s or more, with the
    // shorter note's length.
    let rise_times = |percent: f64| -> Vec<(f64, f64)> {
        let render =
            voice.render_edited(&edits, ToolSettings { pitch_transition: Some(percent), ..ToolSettings::default() });
        let shift = added_cents(&yin::track(&render, voice.truth.sr), &plain);
        let joins = notes.windows(2).enumerate().filter(|(_, w)| sung(&w[0]) && sung(&w[1]));
        joins
            .filter_map(|(k, w)| {
                let shorter = w[0].len.min(w[1].len) as f64 / sr;
                let at = w[1].start as f64 / sr;
                if shorter < 0.3 {
                    return None;
                }
                // Share of the step done; rises across the join, whichever note is shifted.
                let done = |cents: f64| if shifted(k) { 1.0 - cents / step } else { cents / step };
                let near: Vec<(f64, f64)> =
                    shift.iter().filter(|(t, _)| (t - at).abs() < 0.5 * shorter).map(|&(t, c)| (t, done(c))).collect();
                let first = near.iter().find(|(_, d)| *d > 0.1)?.0;
                let last = near.iter().rev().find(|(_, d)| *d < 0.9)?.0;
                Some((last - first, shorter))
            })
            .collect()
    };
    // Transition: raised cosine over 30 % of the shorter note; 0.205 of it is the 10-90 % rise.
    for percent in [50.0, 100.0, 200.0, 300.0] {
        let shares: Vec<f64> = rise_times(percent).iter().map(|(rise, shorter)| rise / shorter).collect();
        assert!(shares.len() >= 8, "{percent} %: {} joins", shares.len());
        let (median, want) = (percentile(&shares, 50.0).unwrap(), 0.205 * percent / 100.0);
        assert!((median - want).abs() <= 0.15 * want, "{percent} %: {median:.3} of the shorter note, not {want:.3}");
    }
    // Without a transition the shift changes within what the pitch tracker resolves.
    let at_once = rise_times(0.0);
    assert!(at_once.iter().all(|(rise, _)| rise.abs() <= 0.06), "0 %: {at_once:?}");
    // 100 % is the transition a render has anyway.
    let usual = |tools: ToolSettings| voice.render_edited(&edits, tools);
    assert_eq!(usual(ToolSettings { pitch_transition: Some(100.0), ..ToolSettings::default() }), usual(planned()));
}

/// `--vibrato`: a held note gets vibrato of the asked depth and rate after a delay.
#[test]
fn vibrato_is_added_to_held_notes_at_the_depth_and_rate_asked_for() {
    // Three notes of four seconds.
    let voice = Voice::new("long_sustain");
    let plain = yin::track(&voice.render(planned()), voice.truth.sr);
    for (depth_cents, rate_hz) in [(40.0, 5.5), (25.0, 7.0), (80.0, 4.0)] {
        let vibrato = Some(Vibrato { depth_cents, rate_hz });
        let track = yin::track(&voice.render(ToolSettings { vibrato, ..ToolSettings::default() }), voice.truth.sr);
        let added = added_cents(&track, &plain);
        for n in &voice.truth.notes {
            let within = |from: f64, to: f64| -> Vec<(f64, f64)> {
                added.iter().copied().filter(|(t, _)| (n.start_s + from..n.start_s + to).contains(t)).collect()
            };
            let early = within(0.03, 0.17).iter().map(|(_, c)| c.abs()).fold(0.0, f64::max);
            let held = within(0.6, n.end_s - n.start_s - 0.3);
            let rms = (held.iter().map(|(_, c)| c * c).sum::<f64>() / held.len() as f64).sqrt();
            let crossings = held.windows(2).filter(|w| (w[0].1 < 0.0) != (w[1].1 < 0.0)).count();
            let rate = crossings as f64 / 2.0 / (held.last().unwrap().0 - held[0].0);
            // The tracker's window smooths the depth: tolerances allow for it.
            let what = format!("{depth_cents} ct at {rate_hz} Hz, the note at {} s", n.start_s);
            assert!(early <= 2.0, "{what}: {early:.1} ct in its first 0.17 s");
            let depth = rms * 2f64.sqrt();
            assert!((depth / depth_cents - 1.0).abs() <= 0.08, "{what}: a depth of {depth:.1} ct");
            assert!((rate / rate_hz - 1.0).abs() <= 0.05, "{what}: a rate of {rate:.2} Hz");
        }
    }
}

/// `--vibrato`: staccato notes of 0.1 s are too short for vibrato.
#[test]
fn vibrato_leaves_short_notes_alone() {
    let short = Voice::new("staccato");
    let plain = short.note_cents(&short.render(planned()));
    let vibrato = Some(Vibrato { depth_cents: 80.0, rate_hz: 5.5 });
    let with = short.note_cents(&short.render(ToolSettings { vibrato, ..ToolSettings::default() }));
    let moved = largest_move(&with, &plain);
    assert!(moved <= 0.5, "a staccato note moved {moved} ct");
}

/// `--gate`: on the grid of the tempo, the off share of each step goes down by the depth asked
/// for, and the rest keeps the level.
#[test]
fn the_gate_chops_the_level_on_the_grid() {
    let voice = Voice::new("long_sustain");
    // Quarters of 0.5 s from 0: eighths of 0.25 s.
    let settings = |gate: Option<&str>| MacroSettings {
        tools: ToolSettings { gate: gate.map(|g| g.parse().unwrap()), ..planned() },
        tempo: Some(TempoSpec::Grid(TempoGrid::new(0.0, 0.5, 2).unwrap())),
        ..MacroSettings::default()
    };
    let render = |gate| voice.render_with(&Edits::default(), &settings(gate));
    let (plain, half, partial, short) =
        (render(None), render(Some("1/8:100:50")), render(Some("1/8:60:50")), render(Some("1/8")));
    for n in &voice.truth.notes {
        // The steps well inside the note: half a second in to half a second before its end.
        let first = (n.start_s / 0.25).ceil() as i64 + 2;
        let last = (n.end_s / 0.25).floor() as i64 - 2;
        for step in first..last {
            let (on, off) = (step as f64 * 0.25, step as f64 * 0.25 + 0.125);
            // The middle 60 % of each half.
            let level = |x: &[f32], from: f64| voice.level_db(x, from, from + 0.125);
            assert!((level(&half, on) - level(&plain, on)).abs() <= 0.5, "on at {on} s");
            assert!(level(&plain, off) - level(&half, off) >= 40.0, "off at {off} s");
            let down = level(&plain, off) - level(&partial, off);
            assert!((down - 7.96).abs() <= 0.5, "60 % leaves 40 %, 8 dB down, at {off} s: {down:.2} dB");
            // By default only the last 30 % (75 ms) is off.
            let span = |x: &[f32], from: f64, to: f64| voice.level_db(x, from, to);
            let (kept, cut) = (on + 0.175, on + 0.25);
            assert!((span(&short, on, kept) - span(&plain, on, kept)).abs() <= 0.5, "on to {kept} s");
            assert!(span(&plain, kept, cut) - span(&short, kept, cut) >= 40.0, "off from {kept} s");
        }
    }
}

/// `--wobble`: the formants follow a sine of the depth and rate asked for, and the pitch stays.
#[test]
fn the_wobble_sweeps_the_formants_and_leaves_the_pitch() {
    // Notes every 0.5 s; at 0.37 Hz their middles fall all over the sine.
    let voice = Voice::new("bass_scale");
    let (depth, rate) = (300.0, 0.37);
    let plain = voice.render(planned());
    let wobbled =
        voice.render(ToolSettings { wobble: Some(Wobble { depth_cents: depth, rate_hz: rate }), ..planned() });
    let moved = largest_move(&voice.note_cents(&wobbled), &voice.note_cents(&plain));
    assert!(moved <= 0.5, "the pitch moved {moved:.1} ct");
    let shifts = voice
        .envelope_shifts(&wobbled)
        .iter()
        .zip(voice.envelope_shifts(&plain))
        .map(|(w, p)| w - p)
        .collect::<Vec<f64>>();
    let (mut up, mut down) = (0, 0);
    for (n, got) in voice.truth.notes.iter().zip(shifts) {
        let middle = 0.5 * (n.start_s + n.end_s);
        let want = depth * (TAU * rate * middle).sin();
        // Upward shifts are measured as for `--formant-follow`; downward ones only point down
        // (the partials are too far apart to say how far).
        if want >= 100.0 {
            assert!((got - want).abs() <= 80.0 + 0.2 * want, "the note at {middle:.2} s: {got:.0} ct, not {want:.0}");
            up += 1;
        } else if want <= -100.0 {
            assert!(got < 0.0, "the note at {middle:.2} s: {got:.0} ct, not down");
            down += 1;
        }
    }
    assert!(up >= 4 && down >= 4, "{up} notes up and {down} down");
}

/// `--ring`: the sine follows the rendered pitch: half of it adds the octave below, twice it keeps
/// the note, and the level stays.
#[test]
fn ring_modulation_follows_the_rendered_pitch() {
    let voice = Voice::new("long_sustain");
    let ring = |r: &str| ToolSettings { ring: Some(r.parse().unwrap()), ..planned() };
    let plain = voice.render(planned());
    assert_eq!(voice.render(ring("1.5:0")), plain, "mixed in at 0 %, nothing changes");
    let pitch = voice.note_cents(&plain);
    let moved = |rendered: &[f32], from: &[f64]| -> Vec<f64> {
        voice.note_cents(rendered).iter().zip(from).map(|(r, p)| r - p).collect()
    };
    let half = voice.render(ring("0.5"));
    let down = moved(&half, &pitch);
    assert!(down.iter().all(|d| (d + 1200.0).abs() <= 10.0), "half the pitch: an octave under, {down:.1?} ct");
    let twice = moved(&voice.render(ring("2")), &pitch);
    assert!(twice.iter().all(|d| d.abs() <= 5.0), "twice the pitch: on the note, {twice:.1?} ct");
    // After the other edits: a minor third up, and the octave under that.
    let up = Edits::All(NoteEdit { pitch_cents: 300.0, ..NoteEdit::default() });
    let shifted = voice.note_cents(&voice.render_edited(&up, planned()));
    let under_shifted = moved(&voice.render_edited(&up, ring("0.5")), &shifted);
    assert!(under_shifted.iter().all(|d| (d + 1200.0).abs() <= 10.0), "on the edited pitch: {under_shifted:.1?} ct");
    for n in &voice.truth.notes {
        let level = |x: &[f32]| voice.level_db(x, n.start_s, n.end_s);
        assert!((level(&half) - level(&plain)).abs() <= 1.0, "the level at {} s", n.start_s);
    }
}

/// `--freeze`: a held note plays as sung, then holds one moment, vibrato and all, as a steady
/// drone, and ends as sung, at its own length.
#[test]
fn freezing_holds_a_moment_of_each_long_note() {
    let voice = Voice::new("long_sustain");
    let plain = voice.render(planned());
    let frozen = voice.render(ToolSettings { freeze: Some(0.5), ..planned() });
    assert_eq!(frozen.len(), plain.len(), "the same length");
    let (plain_track, frozen_track) = (yin::track(&plain, voice.truth.sr), yin::track(&frozen, voice.truth.sr));
    let pitches = |track: &[YinFrame], from: f64, to: f64| -> Vec<f64> {
        track.iter().filter(|f| (from..to).contains(&f.t)).filter_map(|f| f.f0).map(yin::hz_to_cents).collect()
    };
    let range = |v: &[f64]| percentile(v, 95.0).unwrap() - percentile(v, 5.0).unwrap();
    for n in &voice.truth.notes {
        let (start, end) = (n.start_s, n.end_s);
        // Before the freeze, as sung.
        let (sung, kept) =
            (pitches(&plain_track, start + 0.1, start + 0.4), pitches(&frozen_track, start + 0.1, start + 0.4));
        let moved = largest_move(&sung, &kept);
        assert!(moved <= 1.0, "before the freeze at {start} s, the pitch moved {moved:.1} ct");
        // The drone: the vibrato and drift of the sung note stop.
        let (moving, still) =
            (pitches(&plain_track, start + 1.6, end - 0.4), pitches(&frozen_track, start + 1.6, end - 0.4));
        assert!(range(&moving) >= 30.0, "the note at {start} s moves {:.0} ct as sung", range(&moving));
        assert!(range(&still) <= 2.0, "the drone at {start} s moves {:.1} ct", range(&still));
        let levels: Vec<f64> =
            (0..20).map(|k| start + 0.7 + 0.12 * f64::from(k)).map(|t| voice.level_db(&frozen, t, t + 0.1)).collect();
        let spread = levels.iter().fold(f64::NEG_INFINITY, |m, &l| m.max(l))
            - levels.iter().fold(f64::INFINITY, |m, &l| m.min(l));
        assert!(spread <= 0.5, "the drone's level at {start} s varies by {spread:.2} dB");
        // And it ends as sung.
        let ending = |x: &[f32]| voice.level_db(x, end - 0.14, end - 0.04);
        assert!((ending(&frozen) - ending(&plain)).abs() <= 3.0, "the release at {end} s");
    }
}

/// Grid step of the arpeggio tests, seconds: an eighth at 120 BPM.
const ARPEGGIO_STEP_S: f64 = 0.25;

/// `tools` on the arpeggio tests' grid (120 BPM from time 0), in A major.
fn arpeggio_settings(tools: ToolSettings) -> MacroSettings {
    MacroSettings {
        tools,
        tempo: Some(TempoSpec::Grid(TempoGrid::new(0.0, 2.0 * ARPEGGIO_STEP_S, 2).unwrap())),
        key: Some("A:major".parse().unwrap()),
        ..MacroSettings::default()
    }
}

/// `--arpeggio`: a held note changes tone at each grid line, through the triad of the key's scale
/// on it.
#[test]
fn the_arpeggio_steps_held_notes_through_the_scale_on_the_grid() {
    // A3, C#4, E4 for four seconds each: A major, with thirds and fifths (C#, E), (E, G#), (G#, B).
    let voice = Voice::new("long_sustain");
    let plain = yin::track(&voice.render_with(&Edits::default(), &arpeggio_settings(planned())), voice.truth.sr);
    // Tones of each pattern on each of the three notes, in cents from the note.
    let patterns: [(&str, [&[f64]; 3]); 3] = [
        ("up", [&[0.0, 400.0, 700.0], &[0.0, 300.0, 700.0], &[0.0, 400.0, 700.0]]),
        ("down", [&[0.0, -300.0, -700.0], &[0.0, -400.0, -700.0], &[0.0, -300.0, -700.0]]),
        ("updown", [&[0.0, 400.0, 700.0, 400.0], &[0.0, 300.0, 700.0, 300.0], &[0.0, 400.0, 700.0, 400.0]]),
    ];
    for (pattern, tones) in patterns {
        let arpeggio = Some(format!("1/8:{pattern}").parse().unwrap());
        let tools = arpeggio_settings(ToolSettings { arpeggio, ..ToolSettings::default() });
        let added = added_cents(&yin::track(&voice.render_with(&Edits::default(), &tools), voice.truth.sr), &plain);
        for (n, tones) in voice.truth.notes.iter().zip(tones) {
            // Grid lines where the note changes tone: inside it, at least half a step from either
            // end.
            let mut changes: Vec<f64> = (0..)
                .map(|i| f64::from(i) * ARPEGGIO_STEP_S)
                .skip_while(|&line| line <= n.start_s)
                .take_while(|&line| line < n.end_s)
                .collect();
            let half_step = 0.5 * ARPEGGIO_STEP_S;
            changes.retain(|&line| line - n.start_s >= half_step && n.end_s - line >= half_step);
            assert!(changes.len() >= 14, "{} changes", changes.len());
            // Each step, away from its edges, sings the tone of its turn.
            let edges = [&[n.start_s][..], &changes, &[n.end_s][..]].concat();
            for (step, span) in edges.windows(2).enumerate() {
                let inside = added.iter().filter(|(t, _)| (span[0] + 0.05..span[1] - 0.05).contains(t));
                let cents: Vec<f64> = inside.map(|x| x.1).collect();
                let (got, want) = (percentile(&cents, 50.0).expect("a step with pitch"), tones[step % tones.len()]);
                assert!(
                    (got - want).abs() <= 8.0,
                    "{pattern}: step {step} of the note at {} s is at {got:.0} ct, not {want}",
                    n.start_s
                );
            }
        }
    }
}

/// `--arpeggio`: staccato notes are shorter than a step, and none changes.
#[test]
fn the_arpeggio_leaves_notes_shorter_than_a_step_alone() {
    let short = Voice::new("staccato");
    let plain = short.note_cents(&short.render_with(&Edits::default(), &arpeggio_settings(planned())));
    let tools = arpeggio_settings(ToolSettings { arpeggio: Some("1/8".parse().unwrap()), ..ToolSettings::default() });
    let with = short.note_cents(&short.render_with(&Edits::default(), &tools));
    let moved = largest_move(&with, &plain);
    assert!(moved <= 0.5, "a staccato note moved {moved} ct");
}

/// The added voices alone: render with `tools` minus the same tools without voices, sample by
/// sample.
fn voices_alone(voice: &Voice, key: &str, tools: ToolSettings) -> (Vec<f32>, Vec<f32>) {
    let settings = |tools: ToolSettings| MacroSettings { tools, key: Some(key.parse().unwrap()), ..Default::default() };
    // Planned by the tools too, whatever else is on.
    let without = ToolSettings {
        harmony: None,
        double: None,
        sub: None,
        sibilant_level: tools.sibilant_level.or(Some(0.0)),
        ..tools.clone()
    };
    let lead = voice.render_with(&Edits::default(), &settings(without));
    let mix = voice.render_with(&Edits::default(), &settings(tools));
    assert_eq!(mix.len(), lead.len(), "the lead's length");
    (mix.iter().zip(&lead).map(|(m, l)| m - l).collect(), lead)
}

/// `--harmony`: each voice sings the scale tone of its degree from the lead's note, at its level,
/// without the lead's sibilants.
#[test]
fn harmony_voices_sing_the_scale_degrees_of_each_note() {
    // E major up and down from E2; a third above each tone, and one below, in cents.
    let voice = Voice::new("bass_scale");
    let third_above = |midi: i64| if [4, 9, 11].contains(&midi.rem_euclid(12)) { 400.0 } else { 300.0 };
    let third_below = |midi: i64| if [8, 1, 3].contains(&midi.rem_euclid(12)) { -400.0 } else { -300.0 };
    let midi: Vec<i64> = voice.truth.notes.iter().map(|n| (n.nominal_cents / 100.0).round() as i64).collect();
    let harmony = |degrees: &[i64], level: f64| ToolSettings {
        harmony: Some(Harmony { degrees: degrees.to_vec(), level }),
        ..ToolSettings::default()
    };
    let (above, lead) = voices_alone(&voice, "E:major", harmony(&[3], 100.0));
    let lead_cents = voice.note_cents(&lead);
    let intervals = |alone: &[f32]| -> Vec<f64> {
        voice.note_cents(alone).iter().zip(&lead_cents).map(|(voice, lead)| voice - lead).collect()
    };
    for (got, &m) in intervals(&above).iter().zip(&midi) {
        assert!((got - third_above(m)).abs() <= 5.0, "a third above midi {m}: {got:.0} ct");
    }
    let (below, _) = voices_alone(&voice, "E:major", harmony(&[-3], 100.0));
    for (got, &m) in intervals(&below).iter().zip(&midi) {
        assert!((got - third_below(m)).abs() <= 5.0, "a third below midi {m}: {got:.0} ct");
    }
    // Half the amplitude is 6 dB down, note for note; two voices are more than one.
    let (half, _) = voices_alone(&voice, "E:major", harmony(&[3], 50.0));
    let (both, _) = voices_alone(&voice, "E:major", harmony(&[3, 5], 100.0));
    for n in &voice.truth.notes {
        let level = |x: &[f32]| voice.level_db(x, n.start_s, n.end_s);
        assert!((level(&above) - level(&half) - 6.02).abs() <= 0.1, "half level at {} s", n.start_s);
        assert!(level(&both) > level(&above) + 1.0, "two voices at {} s", n.start_s);
        // A voice at the lead's level is about as loud as the lead.
        assert!((level(&above) - level(&lead)).abs() <= 3.0, "{} dB at {} s", level(&above) - level(&lead), n.start_s);
    }
    // The voice does not sing the lead's sibilants: silent where the lead has one.
    let words = Voice::new("sibilant_words");
    let (alone, lead) = voices_alone(&words, "C:major", harmony(&[3], 100.0));
    for s in &words.truth.sibilants {
        let below = words.level_db(&lead, s.start_s, s.end_s) - words.level_db(&alone, s.start_s, s.end_s);
        assert!(below >= 60.0, "the sibilant at {} s: {below:.0} dB below the lead", s.start_s);
    }
    for n in &words.truth.notes {
        let below = words.level_db(&lead, n.start_s, n.end_s) - words.level_db(&alone, n.start_s, n.end_s);
        assert!(below.abs() <= 3.0, "the note at {} s: {below:.0} dB below the lead", n.start_s);
    }
}

/// `--double`: a copy of the lead a few cents sharp, at its level.
#[test]
fn the_double_is_a_copy_a_few_cents_sharp_at_its_level() {
    let voice = Voice::new("bass_scale");
    let double = |percent: f64| ToolSettings { double: Some(percent), ..ToolSettings::default() };
    let (alone, lead) = voices_alone(&voice, "E:major", double(100.0));
    let (quiet, _) = voices_alone(&voice, "E:major", double(30.0));
    let detunes = voice.detunes(&alone, &lead);
    // A few cents sharp on every note, with some spread.
    assert!(detunes.iter().all(|d| (1.0..=15.0).contains(d)), "{detunes:.1?} ct");
    let spread =
        detunes.iter().fold(f64::NEG_INFINITY, |m, d| m.max(*d)) - detunes.iter().fold(f64::INFINITY, |m, d| m.min(*d));
    assert!(spread >= 3.0, "the same on every note: {detunes:.1?} ct");
    for n in &voice.truth.notes {
        let level = |x: &[f32]| voice.level_db(x, n.start_s, n.end_s);
        assert!((level(&alone) - level(&lead)).abs() <= 1.0, "as loud as the lead at {} s", n.start_s);
        assert!((level(&alone) - level(&quiet) - 10.46).abs() <= 0.1, "30 % at {} s", n.start_s);
    }
}

/// `--sub`: a voice one or two octaves under the lead, at its level, with the lead's formants.
#[test]
fn the_sub_voice_sings_octaves_under_with_the_leads_formants() {
    let voice = Voice::new("long_sustain");
    let sub = |sub: &str| ToolSettings { sub: Some(sub.parse().unwrap()), ..ToolSettings::default() };
    let (alone, lead) = voices_alone(&voice, "C:major", sub("100"));
    let under = voice.detunes(&alone, &lead);
    assert!(under.iter().all(|d| (d + 1200.0).abs() <= 5.0), "an octave under: {under:.1?} ct");
    let (two, _) = voices_alone(&voice, "C:major", sub("100:2"));
    let under = voice.detunes(&two, &lead);
    // At 55 to 80 Hz the tracker holds two or three periods: it reads within 15 cents.
    assert!(under.iter().all(|d| (d + 2400.0).abs() <= 15.0), "two octaves under: {under:.1?} ct");
    let (quiet, _) = voices_alone(&voice, "C:major", sub("30"));
    let (sub_shifts, lead_shifts) = (voice.envelope_shifts(&alone), voice.envelope_shifts(&lead));
    for (k, n) in voice.truth.notes.iter().enumerate() {
        let level = |x: &[f32]| voice.level_db(x, n.start_s, n.end_s);
        // Grain density varies with the period: within 3 dB, as for the harmony voices.
        assert!((level(&alone) - level(&lead)).abs() <= 3.0, "about as loud as the lead at {} s", n.start_s);
        assert!((level(&alone) - level(&quiet) - 10.46).abs() <= 0.1, "30 % at {} s", n.start_s);
        // A tape slowed down an octave would move them 1200 cents; the grains brighten them by
        // about 50.
        let moved = sub_shifts[k] - lead_shifts[k];
        assert!(moved.abs() <= 80.0, "the formants stay at {} s: moved {moved} ct", n.start_s);
    }
}

/// `--bloom`: the added voices keep out of short notes and fade in on held ones.
#[test]
fn bloom_holds_the_added_voices_back_to_held_notes() {
    let voices = |bloom: Option<f64>| ToolSettings { double: Some(100.0), bloom, ..ToolSettings::default() };
    // Staccato notes of 0.1 s. Bloom follows detected lengths: notes up to 0.25 s lose the double.
    let short = Voice::new("staccato");
    let (alone, lead) = voices_alone(&short, "D:major", voices(Some(100.0)));
    let (unheld, _) = voices_alone(&short, "D:major", voices(None));
    let sr = short.sr();
    let detected_length = |start_s: f64, end_s: f64| {
        let shared = |n: &notebend::Note| (end_s.min(n.end() as f64 / sr) - start_s.max(n.start as f64 / sr)).max(0.0);
        let notes = short.analysis.detection.notes().iter().filter(|n| n.pitch_center.is_some());
        notes.max_by(|a, b| shared(a).total_cmp(&shared(b))).expect("a note").len as f64 / sr
    };
    let brief: Vec<_> = short.truth.notes.iter().filter(|n| detected_length(n.start_s, n.end_s) <= 0.25).collect();
    assert!(brief.len() >= 12, "{} of the staccato notes are detected as short", brief.len());
    for n in &brief {
        let level = |x: &[f32]| short.level_db(x, n.start_s, n.end_s);
        assert!(level(&alone) <= level(&lead) - 60.0, "the short note at {} s: {} dB", n.start_s, level(&alone));
        assert!((level(&unheld) - level(&lead)).abs() <= 3.0, "without bloom it is doubled");
    }
    // Notes of four seconds: the double is all there, fading in over 0.35 s.
    let held = Voice::new("long_sustain");
    let (bloomed, _) = voices_alone(&held, "A:major", voices(Some(100.0)));
    let (unbloomed, _) = voices_alone(&held, "A:major", voices(None));
    for n in &held.truth.notes {
        let lost = |from: f64, to: f64| {
            held.level_db(&unbloomed, n.start_s + from, n.start_s + to)
                - held.level_db(&bloomed, n.start_s + from, n.start_s + to)
        };
        assert!(lost(0.5, 3.9).abs() <= 0.2, "the held note at {} s: {} dB lost", n.start_s, lost(0.5, 3.9));
        assert!(lost(0.02, 0.12) >= 10.0, "the start of the note at {} s: {} dB lost", n.start_s, lost(0.02, 0.12));
    }
    // Half the bloom is half way: the short notes at half their level.
    let (half, _) = voices_alone(&short, "D:major", voices(Some(50.0)));
    for n in &brief {
        let lost = short.level_db(&unheld, n.start_s, n.end_s) - short.level_db(&half, n.start_s, n.end_s);
        assert!((lost - 6.02).abs() <= 0.1, "50 % at {} s: {lost} dB lost", n.start_s);
    }
}

/// Largest sample-wise difference between two renders.
fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "renders of one length");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// `(note index, pitch in cents, formants in Hz, length in s)` of each note with a pitch and
/// formants.
fn measured_notes(voice: &Voice) -> Vec<(usize, f64, [f64; 3], f64)> {
    let doc = notebend::notes_doc::notes_document(&voice.analysis.detection, &voice.analysis.context, "", "", None);
    let sung = doc.notes.iter().filter(|n| !n.sibilant.wholly_sibilant);
    sung.filter_map(|n| {
        let f = n.formants?;
        Some((n.index, n.pitch_cents?, [f.f1_hz, f.f2_hz, f.f3_hz], n.duration_s))
    })
    .collect()
}

/// `--voice-size`: every sung note's formants move from the voice's own vocal tract length to the
/// one asked for.
#[test]
fn the_voice_size_shifts_the_formants_from_the_voices_own_tract_length() {
    let voice = Voice::new("bass_scale");
    let notes = measured_notes(&voice);
    assert_eq!(notes.len(), voice.truth.notes.len(), "every note of the scale has formants");
    // Tract length (uniform tube fitting a note's formants best), median over notes, weighted by
    // length.
    let mut lengths: Vec<(f64, f64)> = notes
        .iter()
        .map(|(_, _, f, seconds)| (35_000.0 * 35.0 / (4.0 * (f[0] + 3.0 * f[1] + 5.0 * f[2])), *seconds))
        .collect();
    lengths.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * lengths.iter().map(|l| l.1).sum::<f64>();
    let mut below = 0.0;
    let own = lengths.iter().find(|l| (below += l.1, below > half).1).expect("a note").0;
    // A bass singing "oh", a back vowel: a long tract.
    assert!((17.0..=25.0).contains(&own), "the voice's own tract: {own} cm");
    let plain = voice.render(planned());
    for target in [own / 1.26, own, 25.0] {
        let cents = 1200.0 * (own / target).log2();
        let render = voice.render(ToolSettings { voice_size: Some(target), ..ToolSettings::default() });
        // The same shift asked on every sung note.
        let mut by_note = vec![None; voice.analysis.detection.notes().len()];
        for (k, ..) in &notes {
            by_note[*k] = Some(NoteEdit { formant_cents: cents, ..NoteEdit::default() });
        }
        let edited = voice.render_edited(&Edits::PerNote(by_note), planned());
        let difference = largest_difference(&render, &edited);
        assert!(difference <= 1e-4, "{target} cm: {difference} from the render of {cents} ct on every sung note");
        assert_eq!(largest_difference(&render, &plain) <= 1e-4, target == own, "{target} cm changes the voice");
        // Upward shift (400 cents, a tract 1.26 times shorter): each envelope moves that far.
        if cents > 0.0 {
            for (shift, n) in voice.envelope_shifts(&render).iter().zip(&voice.truth.notes) {
                assert!(
                    (shift - cents).abs() <= 80.0 + 0.2 * cents,
                    "{target} cm: {shift} ct at {} s, not {cents}",
                    n.start_s
                );
            }
        }
    }
}

/// `--vowel-guard`: a note past its first formant gets its formants raised until the first is at
/// the pitch; no other note changes.
#[test]
fn the_vowel_guard_lifts_the_formants_of_notes_whose_pitch_passes_their_first_formant() {
    // Bass scale two octaves up, E4 (330 Hz) to E5 (659 Hz), on "oh" with first formant near 525
    // Hz.
    let voice = Voice::new("bass_scale");
    let up = 2400.0;
    let notes = measured_notes(&voice);
    let hz = |cents: f64| 440.0 * ((cents - 6900.0) / 1200.0).exp2();
    let lift = |pitch: f64, f1: f64| (1200.0 * (hz(pitch + up) / f1).log2()).max(0.0);
    let lifted = notes.iter().filter(|(_, pitch, f, _)| lift(*pitch, f[0]) > 0.0).count();
    assert!((3..=8).contains(&lifted), "{lifted} of the fifteen notes are past their first formant");
    let all_up = |formant_cents: &dyn Fn(usize) -> f64| {
        let n = voice.analysis.detection.notes().len();
        Edits::PerNote(
            (0..n)
                .map(|k| Some(NoteEdit { pitch_cents: up, formant_cents: formant_cents(k), ..NoteEdit::default() }))
                .collect(),
        )
    };
    let guarded = voice.render_edited(&all_up(&|_| 0.0), ToolSettings { vowel_guard: true, ..ToolSettings::default() });
    let by_note = |k: usize| notes.iter().find(|n| n.0 == k).map_or(0.0, |(_, pitch, f, _)| lift(*pitch, f[0]));
    let edited = voice.render_edited(&all_up(&by_note), planned());
    let difference = largest_difference(&guarded, &edited);
    assert!(difference <= 1e-4, "{difference} from the render of the same lifts asked for note by note");
    let unguarded = voice.render_edited(&all_up(&|_| 0.0), planned());
    assert!(largest_difference(&guarded, &unguarded) > 1e-2, "the guard changes the render");
    // Where no note is past its first formant, nothing changes: the scale as sung.
    let low = voice.render(ToolSettings { vowel_guard: true, ..ToolSettings::default() });
    assert!(largest_difference(&low, &voice.render(planned())) <= 1e-6, "the guard at the sung pitch");
}

/// `--retune` of `ms` milliseconds alone.
fn retune(ms: f64) -> ToolSettings {
    ToolSettings { retune: Some(ms), ..ToolSettings::default() }
}

/// Distance of a pitch from the nearest semitone of the A 440 Hz grid, in cents.
fn off_grid(cents: f64) -> f64 {
    (cents + 50.0).rem_euclid(100.0) - 50.0
}

/// One sustained A3. The upper part of each oscillation can be nearer A# than A.
fn held_a(offset: f64, depth: f64) -> Voice {
    let mut s = synth::scenario("long_sustain").unwrap();
    s.notes.truncate(1);
    s.notes[0].vibrato = Some(synth::Vibrato { rate_hz: 5.0, depth_cents: depth, delay_s: 0.1 });
    s.duration_s = s.notes[0].start_s + 4.2;
    s.tuning_cents = offset;
    s.drift_cents = 0.0;
    Voice::from_scenario(s)
}

/// Independent pitch measurements over exactly 15 vibrato cycles, relative to A3.
fn held_offsets(voice: &Voice, tools: ToolSettings) -> Vec<f64> {
    let start = voice.truth.notes[0].start_s + 0.5;
    let frames = yin::track(&voice.render(tools), voice.truth.sr);
    let pitches: Vec<_> = frames
        .iter()
        .filter(|f| (start..start + 3.0).contains(&f.t))
        .filter_map(|f| Some(yin::hz_to_cents(f.f0?) - 5700.0))
        .collect();
    assert!(pitches.len() > 570, "at least 95% voiced: {} frames", pitches.len());
    pitches
}

#[test]
fn retuning_holds_the_intended_note_through_vibrato_across_a_midpoint() {
    for (offset, depth) in [(30.0, 35.0), (-30.0, 35.0), (0.0, 105.0)] {
        let voice = held_a(offset, depth);
        let pitches = held_offsets(&voice, retune(0.0));
        let peak = pitches.iter().map(|c| c.abs()).fold(0.0, f64::max);
        assert!(peak < 10.0, "{offset} ± {depth}: retuned as far as {peak} cents from A3");
    }
}

/// `--retune`: slides of 5 to 7 semitones over 0.25 s are pulled onto the semitones as they move,
/// and with a key onto its scale.
#[test]
fn retuning_steps_slides_onto_the_semitones_or_the_scale() {
    // Pitches an independent tracker reads within 100 ms of each slide's middle, in cents.
    let slides = Voice::new("portamento");
    let middles: Vec<f64> = slides.truth.notes.iter().filter(|n| n.legato).map(|n| n.start_s).collect();
    assert_eq!(middles.len(), 4, "the scenario's slides");
    let sliding = |samples: &[f32]| -> Vec<f64> {
        let frames = yin::track(samples, slides.truth.sr);
        let near = frames.iter().filter(|f| middles.iter().any(|m| (f.t - m).abs() < 0.1));
        near.filter_map(|f| f.f0).map(yin::hz_to_cents).collect()
    };
    let on_grid =
        |pitches: &[f64]| pitches.iter().filter(|c| off_grid(**c).abs() <= 10.0).count() as f64 / pitches.len() as f64;
    let (sung, stepped) = (sliding(&slides.render(planned())), sliding(&slides.render(retune(0.0))));
    assert!(on_grid(&sung) <= 0.3, "{} of the slides as sung is on a semitone", on_grid(&sung));
    assert!(on_grid(&stepped) >= 0.45, "{} of the retuned slides is on a semitone", on_grid(&stepped));
    // With a key, steps follow the key: few pitches fall off C major.
    let off_scale = |pitches: &[f64]| {
        let on: Vec<i64> =
            pitches.iter().filter(|c| off_grid(**c).abs() <= 10.0).map(|c| (c / 100.0).round() as i64).collect();
        on.iter().filter(|s| [1, 3, 6, 8, 10].contains(&s.rem_euclid(12))).count() as f64 / on.len() as f64
    };
    let c_major =
        MacroSettings { tools: retune(0.0), key: Some("C:major".parse().unwrap()), ..MacroSettings::default() };
    let in_key = sliding(&slides.render_with(&Edits::default(), &c_major));
    assert!(off_scale(&in_key) <= 0.1, "{} of the steps in C major are off it", off_scale(&in_key));
    assert!(off_scale(&stepped) >= 0.2, "{} of the semitone steps are off C major", off_scale(&stepped));
}

/// `--retune 0 --approach`: corrected, a slide into a note climbs in semitone steps; kept, it stays
/// a slide into the corrected note. Either way the held notes are on their tones; `auto` corrects
/// at once and keeps the approach from 20 ms.
#[test]
fn a_kept_approach_slides_into_the_retuned_note() {
    let slides = Voice::new("portamento");
    let retuned = |ms: f64, approach: ApproachMode| slides.render(ToolSettings { approach, ..retune(ms) });
    // Median distance (cents) from a semitone over 20 to 80 ms into each slide's second half (the
    // next note's approach), and the 90th percentile over the middle half of every note.
    let off = |samples: &[f32]| {
        let frames = yin::track(samples, slides.truth.sr);
        let within = |t0: f64, t1: f64| -> Vec<f64> {
            let inside = frames.iter().filter(|f| (t0..t1).contains(&f.t));
            inside.filter_map(|f| f.f0).map(|hz| off_grid(yin::hz_to_cents(hz)).abs()).collect()
        };
        let notes = &slides.truth.notes;
        let sliding: Vec<f64> =
            notes.iter().filter(|n| n.legato).flat_map(|n| within(n.start_s + 0.02, n.start_s + 0.08)).collect();
        let held: Vec<f64> = notes
            .iter()
            .flat_map(|n| {
                let quarter = 0.25 * (n.end_s - n.start_s);
                within(n.start_s + quarter, n.end_s - quarter)
            })
            .collect();
        (percentile(&sliding, 50.0).unwrap(), percentile(&held, 90.0).unwrap())
    };
    let (kept, kept_held) = off(&retuned(0.0, ApproachMode::Keep));
    let (corrected, corrected_held) = off(&retuned(0.0, ApproachMode::Correct));
    assert!(kept >= 20.0, "a kept slide passes between the semitones: median {kept:.1} ct off");
    assert!(corrected <= 12.0, "a corrected slide steps on them: median {corrected:.1} ct off");
    assert!(
        kept_held <= 5.0 && corrected_held <= 5.0,
        "held notes on their tones: {kept_held:.1}, {corrected_held:.1} ct"
    );
    assert_eq!(retuned(0.0, ApproachMode::Auto), retuned(0.0, ApproachMode::Correct), "auto corrects at once");
    assert_eq!(retuned(50.0, ApproachMode::Auto), retuned(50.0, ApproachMode::Keep), "and keeps it from 20 ms");
}

/// `--scatter`: notes jump by whole steps of the key's scale, as many notes as asked, and the
/// same in every render.
#[test]
fn scatter_moves_notes_by_steps_of_the_scale() {
    let melody = Voice::new("rhythmic_grid");
    let in_f = |scatter: Option<Scatter>| MacroSettings {
        tools: ToolSettings { scatter, ..planned() },
        key: Some("F:major".parse().unwrap()),
        ..MacroSettings::default()
    };
    let plain = melody.note_cents(&melody.render_with(&Edits::default(), &in_f(None)));
    let scattered = |scatter: &str| melody.render_with(&Edits::default(), &in_f(Some(scatter.parse().unwrap())));
    let all = scattered("2");
    assert_eq!(all, scattered("2"), "the same jumps in every render");
    let moves: Vec<f64> = melody.note_cents(&all).iter().zip(&plain).map(|(s, p)| s - p).collect();
    let f_major = [0, 2, 4, 5, 7, 9, 11].map(|pc| (pc + 5) % 12);
    for (n, (&moved, pitch)) in moves.iter().zip(melody.note_cents(&all)).enumerate() {
        assert!((100.0 - 5.0..=400.0 + 5.0).contains(&moved.abs()), "note {n} moved {moved:.1} ct");
        assert!(off_grid(moved).abs() <= 5.0, "note {n}: by whole semitones, {moved:.1} ct");
        let semitone = (pitch / 100.0).round() as i64;
        assert!(f_major.contains(&semitone.rem_euclid(12)), "note {n} lands on F major: {pitch:.0} ct");
    }
    let some: Vec<f64> = melody.note_cents(&scattered("2:40")).iter().zip(&plain).map(|(s, p)| s - p).collect();
    let moved = some.iter().filter(|m| m.abs() > 50.0).count();
    assert!((3..=11).contains(&moved), "{moved} of 16 notes jumped at 40 %");
}

/// `--retune`: a melody sung 35 cents sharp ends up on the grid, at once or in 200 ms.
#[test]
fn retuning_pulls_a_sharp_melody_onto_the_grid() {
    let sharp = Voice::new("sharp_tuning");
    let offsets = |tools: ToolSettings| -> Vec<f64> {
        sharp.note_cents(&sharp.render(tools)).iter().map(|c| off_grid(*c)).collect()
    };
    assert!(offsets(planned()).iter().all(|o| (30.0..=40.0).contains(o)), "as sung: {:.1?}", offsets(planned()));
    for ms in [0.0, 200.0] {
        assert!(
            offsets(retune(ms)).iter().all(|o| o.abs() <= 6.0),
            "{ms} ms: {:.1?} ct off the grid",
            offsets(retune(ms))
        );
    }
}

/// `--retune`: vibrato is kept by how slow the correction is. One-pole correction of time T keeps
/// `w T / sqrt(1 + (w T)^2)` of a movement at `w = 2 pi f`.
#[test]
fn retuning_keeps_the_vibrato_a_slow_correction_lets_through() {
    let held = Voice::new("long_sustain");
    let vibrato_depths = |tools: ToolSettings| -> Vec<f64> {
        let frames = yin::track(&held.render(tools), held.truth.sr);
        let notes = held.truth.notes.iter();
        notes
            .map(|n| {
                let span = n.start_s + 2.2..n.start_s + 3.8;
                let pitch: Vec<(f64, f64)> = frames
                    .iter()
                    .filter(|f| span.contains(&f.t))
                    .filter_map(|f| Some((f.t, yin::hz_to_cents(f.f0?))))
                    .collect();
                let mean = pitch.iter().map(|p| p.1).sum::<f64>() / pitch.len() as f64;
                // The amplitude of the pitch's movement at the vibrato's rate.
                let (re, im) = pitch.iter().fold((0.0, 0.0), |(re, im), (t, c)| {
                    (re + (c - mean) * (TAU * 5.4 * t).cos(), im + (c - mean) * (TAU * 5.4 * t).sin())
                });
                2.0 * (re * re + im * im).sqrt() / pitch.len() as f64
            })
            .collect()
    };
    let sung = vibrato_depths(planned());
    assert!(sung.iter().all(|d| (25.0..=35.0).contains(d)), "the vibrato as sung: {sung:.1?} ct");
    for (ms, kept) in [(0.0, 0.0..=0.1), (30.0, 0.55..=0.8), (200.0, 0.9..=1.05)] {
        for (depth, sung) in vibrato_depths(retune(ms)).iter().zip(&sung) {
            assert!(kept.contains(&(depth / sung)), "{ms} ms keeps {:.2} of the vibrato", depth / sung);
        }
    }
}

/// `--retune`: a double stays off the retuned lead by its own few cents.
#[test]
fn a_double_stays_off_the_retuned_lead() {
    let scale = Voice::new("bass_scale");
    let doubled = ToolSettings { double: Some(100.0), ..retune(0.0) };
    let (alone, lead) = voices_alone(&scale, "E:major", doubled);
    let detunes = scale.detunes(&alone, &lead);
    assert!(detunes.iter().all(|d| (1.0..=15.0).contains(d)), "{detunes:.1?} ct");
}

#[test]
fn retuning_preserves_the_sung_vibrato_independently_of_speed() {
    let voice = held_a(30.0, 35.0);
    // The 90th percentile of a sinusoid's excursions is 95% of its peak.
    for (ms, keep, depth) in [(0.0, 50.0, 17.5), (0.0, 100.0, 35.0), (200.0, 100.0, 35.0)] {
        let offsets = held_offsets(&voice, ToolSettings { preserve_vibrato: Some(keep), ..retune(ms) });
        let mean = offsets.iter().sum::<f64>() / offsets.len() as f64;
        let measured = (percentile(&offsets, 90.0).unwrap() - percentile(&offsets, 10.0).unwrap()) / 1.90;
        assert!(mean.abs() < 2.0, "{ms} ms / {keep}%: mean {mean:.1} cents off A3");
        assert!((measured - depth).abs() < 2.0, "{ms} ms / {keep}%: depth {measured:.1} cents");
    }
    let straight = held_offsets(&held_a(30.0, 0.0), ToolSettings { preserve_vibrato: Some(100.0), ..retune(0.0) });
    assert!(straight.iter().all(|c| c.abs() < 4.0), "no vibrato invented");
}

#[test]
fn humanize_slows_the_sustain_even_at_zero_retune_time() {
    let human = ToolSettings { humanize: Some(100.0), ..retune(0.0) };
    let voice = held_a(25.0, 30.0);
    let offsets = held_offsets(&voice, human.clone());
    let spread = percentile(&offsets, 90.0).unwrap() - percentile(&offsets, 10.0).unwrap();
    assert!((50.0..62.0).contains(&spread), "sustained vibrato spans {spread} cents");
    let mean = offsets.iter().sum::<f64>() / offsets.len() as f64;
    assert!(mean.abs() < 2.0, "mean {mean} cents off A3");
    let short = Voice::new("staccato");
    assert_eq!(short.render(human), short.render(retune(0.0)), "short notes stay tight");
}

#[test]
fn flex_tune_corrects_near_the_tone_and_releases_a_bend() {
    let flex = |percent| ToolSettings { flex_tune: Some(percent), ..retune(0.0) };
    for (offset, want) in [(12.0, 0.0), (35.0, 35.0)] {
        let pitches = held_offsets(&held_a(offset, 0.0), flex(50.0));
        assert!((percentile(&pitches, 50.0).unwrap() - want).abs() < 2.0);
    }
    let slides = Voice::new("portamento");
    assert_eq!(slides.render(flex(0.0)), slides.render(retune(0.0)));
    assert_eq!(slides.render(flex(100.0)), slides.render(planned()));
    let gentle = ToolSettings { retune: Some(100.0), ..flex(100.0) };
    assert_eq!(slides.render(gentle), slides.render(planned()), "kept approaches also pass through");
}

#[test]
fn classic_retune_steps_between_neighbors_at_each_vibrato_peak() {
    let voice = held_a(30.0, 35.0);
    let classic = ToolSettings { retune_mode: Some(notebend::settings::RetuneMode::Classic), ..retune(0.0) };
    let offsets = held_offsets(&voice, classic);
    let edges = offsets.windows(2).filter(|p| (p[0] > 50.0) != (p[1] > 50.0)).count();
    assert!((29..=31).contains(&edges), "{edges} transitions in 15 cycles");
    assert!(percentile(&offsets, 90.0).unwrap() > 95.0);
    assert!(percentile(&offsets, 10.0).unwrap().abs() < 5.0);
}

/// `start_s` and `end_s`: a note sounds where it was sent, for as long as it did, and every other
/// note stays where it was sung.
#[test]
fn a_moved_note_sounds_where_it_was_sent_and_the_rest_stay() {
    /// The first time (s) after `from` that `x` is within 20 dB of its loudest, in 2 ms pieces.
    fn onset(x: &[f32], sr: f64, from: f64, to: f64) -> f64 {
        let piece = (0.002 * sr) as usize;
        let levels: Vec<f64> = x[(from * sr) as usize..((to * sr) as usize).min(x.len())]
            .chunks(piece)
            .map(|c| c.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / c.len() as f64)
            .collect();
        let least = levels.iter().copied().fold(0.0, f64::max) * 0.01;
        from + levels.iter().position(|&l| l > least).unwrap() as f64 * piece as f64 / sr
    }
    let voice = Voice::new("staccato");
    let sr = voice.sr();
    let truth = &voice.truth.notes;
    let k = truth.len() / 2;
    let (note, next) = (&truth[k], &truth[k + 1]);
    let detected = voice.analysis.detection.notes();
    let index = detected
        .iter()
        .position(|n| !n.silent && (n.start as f64 / sr - note.start_s).abs() < 0.05)
        .expect("the note is detected");
    let render = |by: f64| {
        let mut edits = vec![None; detected.len()];
        edits[index] = Some(NoteEdit { start_s: by, end_s: by, ..NoteEdit::default() });
        voice.render_edited(&Edits::PerNote(edits), ToolSettings::default())
    };
    let plain = render(0.0);
    for by in [-0.04, 0.04] {
        let out = render(by);
        assert_eq!(out.len(), plain.len(), "the same length");
        let (from, to) = (note.start_s - 0.05, note.end_s + 0.045);
        let landed = onset(&out, sr, from, to) - onset(&plain, sr, from, to);
        assert!((landed - by).abs() <= 0.006, "sent {by} s, landed {landed:.3} s on");
        for other in [&truth[k - 1], next] {
            let at = |x: &[f32]| onset(x, sr, other.start_s - 0.02, other.end_s);
            assert!((at(&out) - at(&plain)).abs() <= 0.01, "the note at {} s stays", other.start_s);
            let level = |x: &[f32]| voice.level_db(x, other.start_s, other.end_s);
            assert!((level(&out) - level(&plain)).abs() <= 0.5, "its level too");
        }
    }
}
