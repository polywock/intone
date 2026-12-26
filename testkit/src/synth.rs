//! Deterministic synthetic singing with exact ground truth, for checking note detection and
//! rendering. A harmonic voice with formants, vibrato, drift and glides, plus coloured noise
//! events. Computed in `f64` from a seeded [`XorShift64`], so it is deterministic per platform.

use crate::XorShift64;
use crate::wav::Audio;
use serde_json::{Value, json};
use std::f64::consts::PI;

/// A vowel, by its formants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vowel {
    /// "ah"
    A,
    /// "eh"
    E,
    /// "ee"
    I,
    /// "oh"
    O,
    /// "oo"
    U,
}

impl Vowel {
    /// Formant (Hz, bandwidth) pairs, before [`Scenario::formant_scale`].
    fn formants(self) -> [(f64, f64); 5] {
        let f = match self {
            Vowel::A => [730.0, 1090.0, 2440.0, 3400.0, 4300.0],
            Vowel::E => [530.0, 1840.0, 2480.0, 3450.0, 4300.0],
            Vowel::I => [280.0, 2250.0, 2900.0, 3500.0, 4300.0],
            Vowel::O => [570.0, 840.0, 2410.0, 3350.0, 4300.0],
            Vowel::U => [310.0, 870.0, 2240.0, 3300.0, 4300.0],
        };
        let b = [70.0, 90.0, 120.0, 150.0, 200.0];
        [(f[0], b[0]), (f[1], b[1]), (f[2], b[2]), (f[3], b[3]), (f[4], b[4])]
    }

    /// The vowel's name, `"a"` to `"u"`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Vowel::A => "a",
            Vowel::E => "e",
            Vowel::I => "i",
            Vowel::O => "o",
            Vowel::U => "u",
        }
    }
}

/// The kind of an unvoiced sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    /// "s": energy above 4.5 kHz.
    S,
    /// "sh": energy around 2 to 5 kHz.
    Sh,
    /// An inhalation: soft broadband noise around 1.2 kHz.
    Breath,
}

impl NoiseKind {
    /// The kind's name in the ground truth.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            NoiseKind::S => "s",
            NoiseKind::Sh => "sh",
            NoiseKind::Breath => "breath",
        }
    }
}

/// Vibrato of a note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vibrato {
    /// Rate, Hz.
    pub rate_hz: f64,
    /// Peak deviation, cents.
    pub depth_cents: f64,
    /// Delay (s) before the fade-in; the fade takes 0.25 s.
    pub delay_s: f64,
}

/// One sung note of a [`Scenario`].
#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    /// Start, seconds (for a legato note, the centre of its glide).
    pub start_s: f64,
    /// Length, seconds.
    pub dur_s: f64,
    /// Pitch, fractional MIDI note (before tuning).
    pub midi: f64,
    /// Vowel.
    pub vowel: Vowel,
    /// RMS level of the voiced sound, dBFS.
    pub level_db: f64,
    /// Joined to the previous note by a glide ([`glide_s`](Self::glide_s)).
    pub legato: bool,
    /// Glide length into a legato note, seconds.
    pub glide_s: f64,
    /// Attack length at chain start, seconds.
    pub attack_s: f64,
    /// Release length at chain end, seconds.
    pub release_s: f64,
    /// Vibrato, if any.
    pub vibrato: Option<Vibrato>,
}

/// An unvoiced event of a [`Scenario`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseEvent {
    /// What it sounds like.
    pub kind: NoiseKind,
    /// Start, seconds.
    pub start_s: f64,
    /// Length, seconds.
    pub dur_s: f64,
    /// RMS level, dBFS.
    pub level_db: f64,
}

/// A synthetic recording: notes, unvoiced events and the voice's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Scenario {
    /// Unique name; also the WAV file stem.
    pub name: &'static str,
    /// What it exercises.
    pub description: &'static str,
    /// Sample rate, Hz.
    pub sr: u32,
    /// Two channels instead of one.
    pub stereo: bool,
    /// RNG seed.
    pub seed: u64,
    /// Total length, seconds.
    pub duration_s: f64,
    /// Offset from A4 = 440 Hz, cents.
    pub tuning_cents: f64,
    /// Peak of the slow drift, cents.
    pub drift_cents: f64,
    /// Multiplier of every formant frequency (1 = adult male).
    pub formant_scale: f64,
    /// Source tilt exponent: harmonic `k` has amplitude `k^-tilt`.
    pub tilt: f64,
    /// Aspiration level relative to the voiced level, dB.
    pub breathiness_db: f64,
    /// Noise floor RMS, dBFS, if any.
    pub noise_floor_db: Option<f64>,
    /// The notes, in time order, not overlapping.
    pub notes: Vec<Note>,
    /// Unvoiced sounds.
    pub noises: Vec<NoiseEvent>,
    /// The tempo the notes were written at, if they follow a beat grid.
    pub bpm: Option<f64>,
    /// Key as Notebend names it (`"A# Major"`), if clearly in one.
    pub key: Option<&'static str>,
}

impl Scenario {
    /// Envelope of `vowel` at `hz`: source tilt times formants, up to a shared factor.
    #[must_use]
    pub fn spectral_envelope(&self, vowel: Vowel, hz: f64) -> f64 {
        hz.powf(-self.tilt) * formant_gain(hz, &self.formants(vowel))
    }

    /// Formant (Hz, bandwidth) pairs of `vowel` in this voice.
    fn formants(&self, vowel: Vowel) -> [(f64, f64); 5] {
        let mut formants = vowel.formants();
        for formant in &mut formants {
            formant.0 *= self.formant_scale;
        }
        formants
    }
}

/// A time span with a label.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    /// Start, seconds.
    pub start_s: f64,
    /// End, seconds.
    pub end_s: f64,
    /// What it sounds like.
    pub kind: NoiseKind,
}

/// A sung note. Same-pitch legato notes (a vowel change) are one truth note.
#[derive(Clone, Debug, PartialEq)]
pub struct TruthNote {
    /// Start, seconds.
    pub start_s: f64,
    /// End, seconds.
    pub end_s: f64,
    /// Mean pitch of the stable part, absolute cents with tuning, vibrato and drift.
    pub cents: f64,
    /// Written pitch, absolute cents with tuning.
    pub nominal_cents: f64,
    /// RMS level, dBFS, before the final gain.
    pub level_db: f64,
    /// The vowel.
    pub vowel: Vowel,
    /// Joined to the previous note by a glide.
    pub legato: bool,
    /// The note's vibrato.
    pub vibrato: Option<Vibrato>,
    /// Consonant ending where the note starts, if any.
    pub consonant: Option<Span>,
}

/// Everything known about a rendered [`Scenario`].
#[derive(Clone, Debug, PartialEq)]
pub struct GroundTruth {
    /// The scenario's name.
    pub scenario: String,
    /// Sample rate, Hz.
    pub sr: u32,
    /// Channels.
    pub channels: u16,
    /// Length, seconds.
    pub duration_s: f64,
    /// Tuning offset from A4 = 440 Hz, cents.
    pub tuning_cents: f64,
    /// The tempo the notes follow, if any.
    pub bpm: Option<f64>,
    /// The key, if any.
    pub key: Option<String>,
    /// The sung notes, in time order.
    pub notes: Vec<TruthNote>,
    /// Sibilant ("s", "sh") spans, in time order.
    pub sibilants: Vec<Span>,
    /// Breath spans, in time order.
    pub breaths: Vec<Span>,
    /// Gain applied to the mix to keep its peak below -1 dBFS, dB.
    pub gain_db: f64,
    /// f0 in absolute cents on a 1 ms grid; `None` where unvoiced.
    f0_cents: Vec<Option<f64>>,
    /// Steady within 1 cent over ±25 ms of each step.
    steady: Vec<bool>,
}

/// The time step of the ground-truth f0 track.
const TRACK_STEP_S: f64 = 0.001;

impl GroundTruth {
    fn grid(&self, t: f64) -> Option<usize> {
        let i = (t / TRACK_STEP_S).round();
        (i >= 0.0 && (i as usize) < self.f0_cents.len()).then_some(i as usize)
    }

    /// f0 in Hz at `t` seconds, if voiced.
    pub fn f0_at(&self, t: f64) -> Option<f64> {
        self.f0_cents[self.grid(t)?].map(crate::yin::cents_to_hz)
    }

    /// Absolute cents at `t`, if voiced.
    #[must_use]
    pub fn cents_at(&self, t: f64) -> Option<f64> {
        self.f0_cents[self.grid(t)?]
    }

    /// Whether the pitch is steady around `t`.
    #[must_use]
    pub fn is_steady_at(&self, t: f64) -> bool {
        self.grid(t).is_some_and(|i| self.steady[i])
    }

    /// Truth as JSON (f0 track at 10 ms steps).
    #[must_use]
    pub fn to_json(&self) -> Value {
        let span = |s: &Span| json!({"start_s": s.start_s, "end_s": s.end_s, "kind": s.kind.name()});
        let notes: Vec<Value> = self
            .notes
            .iter()
            .map(|n| {
                json!({
                    "start_s": n.start_s, "end_s": n.end_s, "cents": n.cents, "nominal_cents": n.nominal_cents,
                    "level_db": n.level_db, "vowel": n.vowel.name(), "legato": n.legato,
                    "vibrato": n.vibrato.map(|v| json!({"rate_hz": v.rate_hz, "depth_cents": v.depth_cents, "delay_s": v.delay_s})),
                    "consonant": n.consonant.as_ref().map(span),
                })
            })
            .collect();
        let track: Vec<Option<f64>> = self.f0_cents.iter().step_by(10).copied().collect();
        json!({
            "scenario": self.scenario, "sr": self.sr, "channels": self.channels, "duration_s": self.duration_s,
            "tuning_cents": self.tuning_cents, "bpm": self.bpm, "key": self.key, "gain_db": self.gain_db,
            "notes": notes,
            "sibilants": self.sibilants.iter().map(span).collect::<Vec<_>>(),
            "breaths": self.breaths.iter().map(span).collect::<Vec<_>>(),
            "f0_cents_10ms": track,
        })
    }
}

/// A rendered scenario.
#[derive(Clone, Debug)]
pub struct Synth {
    /// The audio.
    pub audio: Audio,
    /// What is in it.
    pub truth: GroundTruth,
}

/// 0 below 0, 1 above 1, smooth S between.
fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Raised-cosine ramp from 0 to 1 over `x` in [0, 1].
fn raised(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * x).cos()
}

/// Linear amplitude of `db` decibels.
fn db_to_amp(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Voice state at one instant.
#[derive(Clone, Copy)]
struct VoiceState {
    /// Absolute cents.
    cents: f64,
    /// Linear RMS amplitude.
    amp: f64,
    /// Formants (Hz, bandwidth).
    formants: [(f64, f64); 5],
    /// Envelope alone (0 to 1).
    env: f64,
    /// No glide, vibrato or envelope ramp active.
    steady: bool,
}

/// Voice of a scenario, evaluated at any time.
struct Voice<'a> {
    sc: &'a Scenario,
    phases: (f64, f64),
}

impl Voice<'_> {
    fn drift(&self, t: f64) -> f64 {
        let (p1, p2) = self.phases;
        self.sc.drift_cents * (0.6 * (2.0 * PI * 0.13 * t + p1).sin() + 0.4 * (2.0 * PI * 0.31 * t + p2).sin())
    }

    /// Pitch of note `j` at `t` (with vibrato, no drift), and whether vibrato is active.
    fn note_cents(&self, j: usize, t: f64) -> (f64, bool) {
        let n = &self.sc.notes[j];
        let mut c = 100.0 * n.midi + self.sc.tuning_cents;
        let mut vib = false;
        if let Some(v) = n.vibrato {
            let ramp = smoothstep((t - n.start_s - v.delay_s) / 0.25);
            if ramp > 0.0 {
                vib = true;
                c += ramp * v.depth_cents * (2.0 * PI * v.rate_hz * (t - n.start_s - v.delay_s)).sin();
            }
        }
        (c, vib)
    }

    /// The note that note `j` blends with at `t` across a glide, and its weight (0: `j` alone).
    fn glide_partner(&self, j: usize, t: f64) -> (usize, f64) {
        let notes = &self.sc.notes;
        let n = &notes[j];
        if n.legato && t < n.start_s + n.glide_s / 2.0 {
            return (j - 1, 1.0 - smoothstep((t - (n.start_s - n.glide_s / 2.0)) / n.glide_s));
        }
        if let Some(m) = notes.get(j + 1).filter(|m| m.legato) {
            let end = n.start_s + n.dur_s;
            if t >= end - m.glide_s / 2.0 {
                return (j + 1, smoothstep((t - (end - m.glide_s / 2.0)) / m.glide_s));
            }
        }
        (j, 0.0)
    }

    /// Envelope at `t` of the legato chain holding note `j`: its attack times its release.
    fn chain_envelope(&self, j: usize, t: f64) -> f64 {
        let notes = &self.sc.notes;
        let mut first = j;
        while notes[first].legato && first > 0 {
            first -= 1;
        }
        let mut last = j;
        while notes.get(last + 1).is_some_and(|m| m.legato) {
            last += 1;
        }
        let (fs, l) = (&notes[first], &notes[last]);
        let chain_end = l.start_s + l.dur_s;
        let a = if fs.attack_s > 0.0 { raised((t - fs.start_s) / fs.attack_s) } else { 1.0 };
        let r = if l.release_s > 0.0 { raised((chain_end - t) / l.release_s) } else { 1.0 };
        a * r
    }

    /// State at `t`; `j` is the note whose span contains `t`.
    fn state(&self, j: usize, t: f64) -> VoiceState {
        let notes = &self.sc.notes;
        let (other, w) = self.glide_partner(j, t);
        let (ca, va) = self.note_cents(j, t);
        let (cb, vb) = self.note_cents(other, t);
        let cents = (1.0 - w) * ca + w * cb + self.drift(t);
        let level = (1.0 - w) * db_to_amp(notes[j].level_db) + w * db_to_amp(notes[other].level_db);
        let (fa, fb) = (self.sc.formants(notes[j].vowel), self.sc.formants(notes[other].vowel));
        let formants = std::array::from_fn(|i| ((1.0 - w) * fa[i].0 + w * fb[i].0, (1.0 - w) * fa[i].1 + w * fb[i].1));
        let env = self.chain_envelope(j, t);
        let steady = w == 0.0 && !va && !(other != j && vb) && env == 1.0;
        VoiceState { cents, amp: level * env, formants, env, steady }
    }

    /// First note from `from` on that does not end by `t`.
    fn skip_ended(&self, t: f64, from: usize) -> usize {
        let notes = &self.sc.notes;
        from + notes[from..].iter().take_while(|n| n.start_s + n.dur_s <= t).count()
    }

    /// State at `t`, searching from `from`; also returns where a later search starts.
    fn state_at(&self, t: f64, from: usize) -> (Option<VoiceState>, usize) {
        let j = self.skip_ended(t, from);
        let sounding = self.sc.notes.get(j).is_some_and(|n| n.start_s <= t);
        (sounding.then(|| self.state(j, t)), j)
    }

    /// `n` samples of the voiced source, and the amplitude at each.
    /// Harmonics are set at 1 ms block ends and summed by Chebyshev recurrence.
    fn sing(&self, n: usize) -> (Vec<f64>, Vec<f64>) {
        let sc = self.sc;
        let sr = f64::from(sc.sr);
        let limit = (0.45 * sr).min(16000.0);
        let block = ((sr / 1000.0).round() as usize).max(16);
        let mut voiced = vec![0.0f64; n];
        let mut amp = vec![0.0f64; n];
        let (mut a0, mut a1) = (Vec::new(), Vec::new());
        let mut phase = 0.0f64;
        // Where the search for the note at the current block's start begins.
        let mut cursor = 0;
        let mut start = 0;
        while start < n {
            let end = (start + block).min(n);
            let (t0, t1) = (start as f64 / sr, end as f64 / sr);
            let (s0, at_start) = self.state_at(t0, cursor);
            let (s1, _) = self.state_at(t1, at_start);
            if let Some(either) = s0.or(s1) {
                let silent = VoiceState { amp: 0.0, env: 0.0, ..either };
                harmonic_amps(&s0.unwrap_or(silent), sc.tilt, limit, &mut a0);
                harmonic_amps(&s1.unwrap_or(silent), sc.tilt, limit, &mut a1);
                let k_max = a0.len().max(a1.len());
                a0.resize(k_max, 0.0);
                a1.resize(k_max, 0.0);
                let mut at = at_start;
                for (i, (v, e)) in voiced[start..end].iter_mut().zip(&mut amp[start..end]).enumerate() {
                    let t = (start + i) as f64 / sr;
                    let (st, next) = self.state_at(t, at);
                    at = next;
                    let Some(st) = st else { continue };
                    phase += 2.0 * PI * crate::yin::cents_to_hz(st.cents) / sr;
                    if phase > 2.0 * PI {
                        phase -= 2.0 * PI;
                    }
                    *v = harmonic_sum(&a0, &a1, i as f64 / (end - start) as f64, phase);
                    *e = st.amp;
                }
            }
            cursor = at_start;
            start = end;
        }
        (voiced, amp)
    }

    /// Truth f0 (absolute cents, `None` where unvoiced) and steadiness, on a [`TRACK_STEP_S`] grid.
    fn truth_track(&self) -> (Vec<Option<f64>>, Vec<bool>) {
        let steps = (self.sc.duration_s / TRACK_STEP_S).floor() as usize + 1;
        let mut f0_cents = vec![None; steps];
        let mut steady_raw = vec![false; steps];
        let mut at = 0;
        for (i, (c, s)) in f0_cents.iter_mut().zip(&mut steady_raw).enumerate() {
            let t = i as f64 * TRACK_STEP_S;
            let (st, next) = self.state_at(t, at);
            at = next;
            // Voiced where the envelope is within 20 dB of the note level.
            if let Some(st) = st.filter(|st| st.env >= 0.1) {
                *c = Some(st.cents);
                *s = st.steady;
            }
        }
        // Steady: all steps within ±25 ms voiced, within 1 cent.
        let r = (0.025 / TRACK_STEP_S) as usize;
        let steady = (0..steps)
            .map(|i| {
                if i < r || i + r >= steps || !steady_raw[i - r..=i + r].iter().all(|&s| s) {
                    return false;
                }
                let w = &f0_cents[i - r..=i + r];
                if w.iter().any(Option::is_none) {
                    return false;
                }
                let (lo, hi) =
                    w.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &c| (lo.min(c), hi.max(c)));
                hi - lo <= 1.0
            })
            .collect();
        (f0_cents, steady)
    }
}

/// Magnitude of the formant envelope at `f` Hz (unity at DC).
fn formant_gain(f: f64, formants: &[(f64, f64); 5]) -> f64 {
    let mut g = 1.0;
    for &(fc, bw) in formants {
        let h = bw / 2.0;
        let num = fc * fc + h * h;
        let den = (((f - fc) * (f - fc) + h * h) * ((f + fc) * (f + fc) + h * h)).sqrt();
        g *= num / den;
    }
    g
}

/// `sum_k a_k sin(k phase)`, with `a_k` a fraction `frac` of the way from `a0[k]` to `a1[k]`, by
/// Chebyshev recurrence.
fn harmonic_sum(a0: &[f64], a1: &[f64], frac: f64, phase: f64) -> f64 {
    let (c2, mut prev, mut cur) = (2.0 * phase.cos(), 0.0, phase.sin());
    let mut acc = 0.0;
    for (x, y) in a0.iter().zip(a1) {
        acc += (x + (y - x) * frac) * cur;
        (prev, cur) = (cur, c2 * cur - prev);
    }
    acc
}

/// Normalized harmonic amplitudes of `s` (unit RMS times `s.amp`) into `out`.
fn harmonic_amps(s: &VoiceState, tilt: f64, limit: f64, out: &mut Vec<f64>) {
    out.clear();
    let f0 = crate::yin::cents_to_hz(s.cents);
    let mut power = 0.0;
    let mut k = 1;
    while f64::from(k) * f0 < limit {
        let fk = f64::from(k) * f0;
        let taper = if fk > 0.8 * limit { raised((limit - fk) / (0.2 * limit)) } else { 1.0 };
        let a = f64::from(k).powf(-tilt) * formant_gain(fk, &s.formants) * taper;
        power += a * a / 2.0;
        out.push(a);
        k += 1;
    }
    let norm = if power > 0.0 { s.amp / power.sqrt() } else { 0.0 };
    for a in out.iter_mut() {
        *a *= norm;
    }
}

/// Pass band of a [`Biquad`].
#[derive(Clone, Copy)]
enum Pass {
    Low,
    High,
    /// Band-pass, 0 dB peak.
    Band,
}

/// RBJ-cookbook biquad.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn new(pass: Pass, f: f64, q: f64, sr: f64) -> Biquad {
        let w = 2.0 * PI * f / sr;
        let (cw, sw) = (w.cos(), w.sin());
        let alpha = sw / (2.0 * q);
        let (b, a0, a) = match pass {
            Pass::Low => ([(1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0], 1.0 + alpha, [-2.0 * cw, 1.0 - alpha]),
            Pass::High => ([(1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0], 1.0 + alpha, [-2.0 * cw, 1.0 - alpha]),
            Pass::Band => ([alpha, 0.0, -alpha], 1.0 + alpha, [-2.0 * cw, 1.0 - alpha]),
        };
        Biquad { b: [b[0] / a0, b[1] / a0, b[2] / a0], a: [a[0] / a0, a[1] / a0], z: [0.0; 2] }
    }

    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Filters colouring white noise into `kind`.
fn noise_filters(kind: NoiseKind, sr: f64) -> Vec<Biquad> {
    let top = (0.45 * sr).min(11000.0);
    match kind {
        NoiseKind::S => vec![
            Biquad::new(Pass::High, 4500.0, 0.707, sr),
            Biquad::new(Pass::High, 4500.0, 0.707, sr),
            Biquad::new(Pass::Low, top, 0.707, sr),
        ],
        NoiseKind::Sh => vec![
            Biquad::new(Pass::Band, 3000.0, 1.2, sr),
            Biquad::new(Pass::High, 1800.0, 0.707, sr),
            Biquad::new(Pass::Low, 6000f64.min(top), 0.707, sr),
        ],
        NoiseKind::Breath => vec![
            Biquad::new(Pass::Band, 1200.0, 0.6, sr),
            Biquad::new(Pass::High, 300.0, 0.707, sr),
            Biquad::new(Pass::Low, 4000.0, 0.707, sr),
        ],
    }
}

/// Coloured noise of `kind`, `n` samples at unit RMS.
fn coloured_noise(kind: NoiseKind, n: usize, sr: f64, rng: &mut XorShift64) -> Vec<f64> {
    let mut f = noise_filters(kind, sr);
    // Let the filters settle before the samples that are kept.
    let warm = (0.02 * sr) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n + warm {
        let mut x = rng.signed();
        for b in &mut f {
            x = b.run(x);
        }
        if i >= warm {
            out.push(x);
        }
    }
    let rms = (out.iter().map(|x| x * x).fold(0.0, |a, b| a + b) / n.max(1) as f64).sqrt();
    if rms > 0.0 {
        for x in &mut out {
            *x /= rms;
        }
    }
    out
}

/// Aspiration noise, `breathiness_db` below the voice, added to `voiced`.
fn aspirated(voiced: &[f64], amp: &[f64], sc: &Scenario, rng: &mut XorShift64) -> Vec<f64> {
    let mut hp = Biquad::new(Pass::High, 1500.0, 0.707, f64::from(sc.sr));
    // Uniform noise has RMS 1/sqrt(3).
    let gain = db_to_amp(sc.breathiness_db) * 3f64.sqrt();
    voiced.iter().zip(amp).map(|(v, e)| v + hp.run(rng.signed()) * e * gain).collect()
}

/// Adds unvoiced events to `mix`; returns the sibilant and breath spans.
fn add_noise_events(mix: &mut [f64], sc: &Scenario) -> (Vec<Span>, Vec<Span>) {
    let sr = f64::from(sc.sr);
    let mut sibilants = Vec::new();
    let mut breaths = Vec::new();
    for (idx, ev) in sc.noises.iter().enumerate() {
        let i0 = (ev.start_s * sr).round() as usize;
        let len = (ev.dur_s * sr).round() as usize;
        let mut rng = XorShift64::stream(sc.seed, 0xA5A5_0000_0000 + idx as u64 * 0x1234_5678_9ABC);
        let noise = coloured_noise(ev.kind, len, sr, &mut rng);
        let g = db_to_amp(ev.level_db);
        let fade = (0.008 * sr).min(len as f64 / 2.0);
        for (k, x) in noise.iter().enumerate() {
            let pos = k as f64;
            let e = match ev.kind {
                NoiseKind::Breath => (PI * pos / len as f64).sin().powi(2),
                _ => raised(pos / fade) * raised((len as f64 - pos) / fade),
            };
            if let Some(m) = mix.get_mut(i0 + k) {
                *m += x * g * e;
            }
        }
        let span = Span { start_s: ev.start_s, end_s: ev.start_s + ev.dur_s, kind: ev.kind };
        if ev.kind == NoiseKind::Breath { breaths.push(span) } else { sibilants.push(span) }
    }
    (sibilants, breaths)
}

/// Mean of the voiced steps of `f0_cents` from `lo` to before `hi` seconds, if any.
fn mean_cents(f0_cents: &[Option<f64>], lo: f64, hi: f64) -> Option<f64> {
    let (mut sum, mut cnt) = (0.0, 0usize);
    let mut t = lo;
    while t < hi {
        if let Some(c) = f0_cents.get((t / TRACK_STEP_S).round() as usize).copied().flatten() {
            sum += c;
            cnt += 1;
        }
        t += TRACK_STEP_S;
    }
    (cnt > 0).then_some(sum / cnt as f64)
}

/// Truth notes from `f0_cents`. A same-pitch legato note continues the previous note; its
/// consonant is the sibilant that ends where it starts.
fn truth_notes(sc: &Scenario, f0_cents: &[Option<f64>], sibilants: &[Span]) -> Vec<TruthNote> {
    let mut notes = Vec::new();
    let mut j = 0;
    while j < sc.notes.len() {
        let mut last = j;
        while sc.notes.get(last + 1).is_some_and(|m| m.legato && m.midi == sc.notes[j].midi) {
            last += 1;
        }
        let (first, end_note) = (&sc.notes[j], &sc.notes[last]);
        let next_legato = sc.notes.get(last + 1).is_some_and(|m| m.legato);
        // The stable part: after the attack or glide in, before the release or glide out.
        let lo = first.start_s + if first.legato { first.glide_s / 2.0 } else { first.attack_s };
        let end = end_note.start_s + end_note.dur_s;
        let hi = end - if next_legato { sc.notes[last + 1].glide_s / 2.0 } else { end_note.release_s };
        let nominal = 100.0 * first.midi + sc.tuning_cents;
        let consonant = sibilants.iter().find(|s| (s.end_s - first.start_s).abs() < 0.0015 && !first.legato).cloned();
        notes.push(TruthNote {
            start_s: first.start_s,
            end_s: end,
            cents: mean_cents(f0_cents, lo, hi).unwrap_or(nominal),
            nominal_cents: nominal,
            level_db: first.level_db,
            vowel: first.vowel,
            legato: first.legato,
            vibrato: first.vibrato,
            consonant,
        });
        j = last + 1;
    }
    notes
}

/// `mix` as channels (right: delayed and quieter), each with its noise floor, peaking at
/// most -1 dBFS. Returns the audio and the linear gain.
fn mix_channels(mix: &[f64], sc: &Scenario) -> (Audio, f64) {
    let sr = f64::from(sc.sr);
    let channels: u16 = if sc.stereo { 2 } else { 1 };
    let delay = (0.0003 * sr).round() as usize;
    let mut l = mix.to_vec();
    let mut r: Vec<f64> = if sc.stereo {
        (0..mix.len()).map(|i| if i >= delay { 0.89 * mix[i - delay] } else { 0.0 }).collect()
    } else {
        Vec::new()
    };
    if let Some(floor) = sc.noise_floor_db.map(db_to_amp) {
        // Uniform white noise has RMS 1/sqrt(3).
        let g = floor * 3f64.sqrt();
        for (x, channel) in [(&mut l, 0x5151_5151), (&mut r, 0x7373_7373)] {
            let mut rng = XorShift64::stream(sc.seed, channel);
            for x in x.iter_mut() {
                *x += g * rng.signed();
            }
        }
    }
    let peak = l.iter().chain(&r).fold(0.0f64, |m, x| m.max(x.abs()));
    let target = db_to_amp(-1.0);
    let gain = if peak > target { target / peak } else { 1.0 };
    let data: Vec<f32> = if sc.stereo {
        l.iter().zip(&r).flat_map(|(a, b)| [(a * gain) as f32, (b * gain) as f32]).collect()
    } else {
        l.iter().map(|a| (a * gain) as f32).collect()
    };
    (Audio { sr: sc.sr, channels, data }, gain)
}

/// Renders `sc` to audio and its ground truth.
///
/// # Panics
///
/// If the first note is legato: it has no note to glide from.
pub fn render(sc: &Scenario) -> Synth {
    assert!(
        !sc.notes.first().is_some_and(|n| n.legato),
        "{}: the first note is legato, with no note to glide from",
        sc.name
    );
    let n = (sc.duration_s * f64::from(sc.sr)).round() as usize;
    let mut rng = XorShift64::new(sc.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let voice = Voice { sc, phases: (rng.uniform(0.0, 2.0 * PI), rng.uniform(0.0, 2.0 * PI)) };
    let (voiced, amp) = voice.sing(n);
    let mut mix = aspirated(&voiced, &amp, sc, &mut rng);
    let (sibilants, breaths) = add_noise_events(&mut mix, sc);
    let (f0_cents, steady) = voice.truth_track();
    let notes = truth_notes(sc, &f0_cents, &sibilants);
    let (audio, gain) = mix_channels(&mix, sc);
    let truth = GroundTruth {
        scenario: sc.name.to_string(),
        sr: sc.sr,
        channels: audio.channels,
        duration_s: n as f64 / f64::from(sc.sr),
        tuning_cents: sc.tuning_cents,
        bpm: sc.bpm,
        key: sc.key.map(str::to_string),
        notes,
        sibilants,
        breaths,
        gain_db: 20.0 * gain.log10(),
        f0_cents,
        steady,
    };
    Synth { audio, truth }
}

/// Writes notes and noises left to right from 0.3 s, each taking the vowel, level, attack,
/// release and vibrato in force.
struct Score {
    name: &'static str,
    description: &'static str,
    sr: u32,
    seed: u64,
    notes: Vec<Note>,
    noises: Vec<NoiseEvent>,
    /// Next note or noise start, seconds.
    t: f64,
    vowel: Vowel,
    level_db: f64,
    attack_s: f64,
    release_s: f64,
    vibrato: Option<Vibrato>,
}

impl Score {
    fn new(name: &'static str, description: &'static str, sr: u32, seed: u64) -> Score {
        Score {
            name,
            description,
            sr,
            seed,
            notes: Vec::new(),
            noises: Vec::new(),
            t: 0.3,
            vowel: Vowel::A,
            level_db: -20.0,
            attack_s: 0.04,
            release_s: 0.05,
            vibrato: None,
        }
    }

    /// A note, legato when it has a `glide` (seconds) in from the previous one.
    fn push(&mut self, midi: f64, dur: f64, glide: Option<f64>) {
        self.notes.push(Note {
            start_s: self.t,
            dur_s: dur,
            midi,
            vowel: self.vowel,
            level_db: self.level_db,
            legato: glide.is_some(),
            glide_s: glide.unwrap_or(0.0),
            attack_s: self.attack_s,
            release_s: self.release_s,
            vibrato: self.vibrato,
        });
        self.t += dur;
    }

    /// Detached note.
    fn note(&mut self, midi: f64, dur: f64) {
        self.push(midi, dur, None);
    }

    /// Note joined to the previous one by a glide.
    fn legato(&mut self, midi: f64, dur: f64, glide: f64) {
        self.push(midi, dur, Some(glide));
    }

    /// Holds the last note `extra` seconds more.
    fn lengthen_last(&mut self, extra: f64) {
        self.notes.last_mut().expect("a note to lengthen").dur_s += extra;
        self.t += extra;
    }

    fn gap(&mut self, dur: f64) {
        self.t += dur;
    }

    /// Moves to `t` seconds.
    fn at(&mut self, t: f64) {
        self.t = t;
    }

    fn noise(&mut self, kind: NoiseKind, dur: f64, level_db: f64) {
        self.noises.push(NoiseEvent { kind, start_s: self.t, dur_s: dur, level_db });
        self.t += dur;
    }

    /// Consonant, then a detached note.
    fn word(&mut self, kind: NoiseKind, cdur: f64, midi: f64, dur: f64) {
        let level = self.level_db - 4.0;
        self.noise(kind, cdur, level);
        self.note(midi, dur);
    }

    /// Detached notes on a beat grid: `(midi, beats)`, `gap_beats` of silence after each.
    fn melody(&mut self, bpm: f64, notes: &[(f64, f64)], gap_beats: f64) {
        let beat = 60.0 / bpm;
        for &(m, b) in notes {
            self.note(m, (b - gap_beats) * beat);
            self.gap(gap_beats * beat);
        }
    }

    /// The scenario, `tail` seconds after the last sound: a mono adult male voice at A 440 Hz,
    /// with little drift and breath over a -80 dBFS floor.
    fn finish(self, tail: f64) -> Scenario {
        Scenario {
            name: self.name,
            description: self.description,
            sr: self.sr,
            stereo: false,
            seed: self.seed,
            duration_s: self.t + tail,
            tuning_cents: 0.0,
            drift_cents: 3.0,
            formant_scale: 1.0,
            tilt: 1.0,
            breathiness_db: -38.0,
            noise_floor_db: Some(-80.0),
            notes: self.notes,
            noises: self.noises,
            bpm: None,
            key: None,
        }
    }
}

fn vib(rate_hz: f64, depth_cents: f64, delay_s: f64) -> Vibrato {
    Vibrato { rate_hz, depth_cents, delay_s }
}

fn bass_scale() -> Scenario {
    let mut s = Score::new("bass_scale", "bass E2 major scale up and down, detached notes, 'oh'", 44100, 1);
    s.vowel = Vowel::O;
    for m in [40, 42, 44, 45, 47, 49, 51, 52, 51, 49, 47, 45, 44, 42, 40] {
        s.note(f64::from(m), 0.42);
        s.gap(0.08);
    }
    Scenario { formant_scale: 0.92, key: Some("E Major"), ..s.finish(0.4) }
}

fn baritone_legato() -> Scenario {
    let mut s = Score::new("baritone_legato", "baritone legato phrase with 60 ms glides and light vibrato", 48000, 2);
    s.vibrato = Some(vib(5.2, 25.0, 0.25));
    s.note(43.0, 0.6);
    for m in [47, 50, 52, 50, 48, 47, 45, 43] {
        s.legato(f64::from(m), 0.6, 0.06);
    }
    s.gap(0.4);
    s.note(50.0, 0.8);
    s.legato(55.0, 1.0, 0.08);
    s.legato(54.0, 0.8, 0.06);
    s.finish(0.4)
}

fn tenor_vibrato_stereo() -> Scenario {
    let mut s =
        Score::new("tenor_vibrato_stereo", "tenor long notes with 5.5 Hz ±50 ct vibrato, stereo, breaths", 48000, 3);
    s.vibrato = Some(vib(5.5, 50.0, 0.3));
    for (i, m) in [60, 64, 67, 65, 62, 60].into_iter().enumerate() {
        s.vowel = if i % 2 == 0 { Vowel::A } else { Vowel::E };
        s.note(f64::from(m), 1.2);
        if i == 2 {
            s.gap(0.1);
            s.noise(NoiseKind::Breath, 0.45, -42.0);
            s.gap(0.1);
        } else {
            s.gap(0.15);
        }
    }
    Scenario { stereo: true, ..s.finish(0.4) }
}

fn alto_phrase_22k() -> Scenario {
    use NoiseKind::{S, Sh};
    let mut s =
        Score::new("alto_phrase_22k", "alto A minor phrase mixing legato and detached notes, 's' onsets", 22050, 4);
    s.vibrato = Some(vib(5.8, 30.0, 0.35));
    s.word(S, 0.1, 57.0, 0.5);
    s.legato(60.0, 0.5, 0.05);
    s.legato(64.0, 0.7, 0.05);
    s.gap(0.12);
    s.note(62.0, 0.5);
    s.gap(0.1);
    s.word(S, 0.12, 60.0, 0.6);
    s.legato(59.0, 0.4, 0.05);
    s.legato(57.0, 0.9, 0.05);
    s.gap(0.3);
    s.note(69.0, 0.6);
    s.legato(76.0, 0.9, 0.1);
    s.gap(0.15);
    s.word(Sh, 0.12, 72.0, 0.8);
    Scenario { formant_scale: 1.12, key: Some("A Minor"), ..s.finish(0.4) }
}

fn soprano_high_96k() -> Scenario {
    let mut s = Score::new("soprano_high_96k", "soprano up to C6 (~1 kHz) with 6 Hz vibrato at 96 kHz", 96000, 5);
    s.vibrato = Some(vib(6.0, 40.0, 0.3));
    for (i, m) in [72, 76, 79, 81, 83, 84, 81, 77, 72].into_iter().enumerate() {
        s.vowel = if i % 3 == 2 { Vowel::O } else { Vowel::A };
        s.note(f64::from(m), 0.7);
        s.gap(0.12);
    }
    Scenario { formant_scale: 1.18, tilt: 0.8, ..s.finish(0.4) }
}

fn fast_run() -> Scenario {
    let mut s = Score::new("fast_run", "melisma: legato 16th-note D major runs at 132 BPM", 44100, 6);
    let sixteenth = 60.0 / 132.0 / 4.0;
    let run = [62, 64, 66, 67, 69, 71, 73, 74, 73, 71, 69, 67, 66, 64, 62];
    for rep in 0..2 {
        s.note(f64::from(run[0]), sixteenth * 2.0);
        for &m in &run[1..] {
            s.legato(f64::from(m), sixteenth, 0.025);
        }
        s.lengthen_last(sixteenth * 2.0);
        if rep == 0 {
            s.gap(sixteenth * 3.0);
        }
    }
    Scenario { formant_scale: 1.1, bpm: Some(132.0), key: Some("D Major"), ..s.finish(0.4) }
}

fn wide_vibrato_32k() -> Scenario {
    let mut s = Score::new("wide_vibrato_32k", "very wide (±110 ct) 6.2 Hz vibrato on long notes, 32 kHz", 32000, 7);
    s.vibrato = Some(vib(6.2, 110.0, 0.15));
    for m in [53, 57, 60, 57] {
        s.note(f64::from(m), 1.5);
        s.gap(0.25);
    }
    s.finish(0.4)
}

fn repeated_consonants() -> Scenario {
    use NoiseKind::{S, Sh};
    let mut s = Score::new("repeated_consonants", "the same pitch repeated, separated only by 's' and 'sh'", 44100, 8);
    s.attack_s = 0.02;
    s.release_s = 0.015;
    // Vibrato: Notebend ignores sibilants when a file's pitch is very steady.
    s.vibrato = Some(vib(5.5, 35.0, 0.08));
    s.note(55.0, 0.35);
    for i in 0..7 {
        let kind = if i % 2 == 0 { S } else { Sh };
        s.word(kind, 0.09, 55.0, 0.35);
    }
    s.gap(0.3);
    s.note(57.0, 0.35);
    for _ in 0..4 {
        s.word(S, 0.08, 57.0, 0.3);
    }
    s.finish(0.4)
}

fn soft_notes() -> Scenario {
    let mut s = Score::new("soft_notes", "very soft notes (-45 dBFS) over a -72 dBFS noise floor", 48000, 9);
    s.level_db = -18.0;
    s.note(62.0, 0.8);
    s.gap(0.3);
    s.level_db = -45.0;
    for m in [64, 65, 67, 69, 67] {
        s.note(f64::from(m), 0.6);
        s.gap(0.2);
    }
    s.level_db = -38.0;
    s.note(62.0, 1.0);
    Scenario { noise_floor_db: Some(-72.0), ..s.finish(0.5) }
}

fn long_sustain() -> Scenario {
    let mut s = Score::new("long_sustain", "4 s sustained notes with slow drift and late vibrato", 44100, 10);
    s.vibrato = Some(vib(5.4, 30.0, 1.5));
    s.vowel = Vowel::O;
    for m in [57, 61, 64] {
        s.note(f64::from(m), 4.0);
        s.gap(0.3);
    }
    Scenario { drift_cents: 12.0, ..s.finish(0.3) }
}

fn octave_leaps() -> Scenario {
    let mut s = Score::new("octave_leaps", "octave leaps A2 / A3 / A4, detached and legato", 48000, 11);
    for m in [45, 57, 69, 57, 45, 57] {
        s.note(f64::from(m), 0.5);
        s.gap(0.15);
    }
    s.note(45.0, 0.5);
    s.legato(57.0, 0.5, 0.06);
    s.legato(69.0, 0.5, 0.06);
    s.legato(57.0, 0.6, 0.06);
    s.finish(0.4)
}

fn portamento() -> Scenario {
    let mut s = Score::new("portamento", "slow legato slides of 5 to 7 semitones over 250 ms", 44100, 12);
    s.vowel = Vowel::U;
    s.note(55.0, 0.8);
    s.legato(62.0, 0.8, 0.25);
    s.legato(57.0, 0.8, 0.25);
    s.legato(64.0, 1.0, 0.25);
    s.gap(0.3);
    s.note(60.0, 0.7);
    s.legato(53.0, 0.9, 0.3);
    s.finish(0.4)
}

fn staccato() -> Scenario {
    let mut s = Score::new("staccato", "short staccato 8th notes with silences at 150 BPM", 48000, 13);
    s.attack_s = 0.012;
    s.release_s = 0.02;
    let mel: Vec<(f64, f64)> = [62, 66, 69, 66, 62, 69, 74, 69, 66, 62, 66, 69, 74, 73, 71, 69]
        .into_iter()
        .map(|m| (f64::from(m), 0.5))
        .collect();
    s.melody(150.0, &mel, 0.27);
    Scenario { bpm: Some(150.0), key: Some("D Major"), ..s.finish(0.4) }
}

fn breathy_stereo() -> Scenario {
    let mut s =
        Score::new("breathy_stereo", "breathy voice, phrases separated by breaths, stereo, -65 dB floor", 44100, 14);
    s.vowel = Vowel::E;
    for phrase in 0..3 {
        let base = [64.0, 62.0, 60.0][phrase];
        s.note(base, 0.5);
        s.legato(base + 2.0, 0.5, 0.05);
        s.legato(base + 4.0, 0.8, 0.05);
        s.gap(0.15);
        if phrase < 2 {
            s.noise(NoiseKind::Breath, 0.4, -40.0);
            s.gap(0.15);
        }
    }
    Scenario { stereo: true, noise_floor_db: Some(-65.0), breathiness_db: -24.0, formant_scale: 1.1, ..s.finish(0.4) }
}

fn sharp_tuning() -> Scenario {
    let mut s = Score::new("sharp_tuning", "C major melody tuned +35 ct, quarter notes at 100 BPM", 44100, 15);
    let mel: Vec<(f64, f64)> =
        [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72].into_iter().map(|m| (f64::from(m), 1.0)).collect();
    s.melody(100.0, &mel, 0.15);
    Scenario { tuning_cents: 35.0, drift_cents: 2.0, bpm: Some(100.0), key: Some("C Major"), ..s.finish(0.3) }
}

fn flat_tuning_16k() -> Scenario {
    let mut s = Score::new("flat_tuning_16k", "G major melody tuned -28 ct at 16 kHz, 90 BPM", 16000, 16);
    s.vowel = Vowel::O;
    let mel: Vec<(f64, f64)> = [55, 59, 62, 59, 57, 60, 64, 62, 59, 55]
        .into_iter()
        .zip([1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0])
        .map(|(m, b)| (f64::from(m), b))
        .collect();
    s.melody(90.0, &mel, 0.2);
    Scenario { tuning_cents: -28.0, drift_cents: 2.0, bpm: Some(90.0), key: Some("G Major"), ..s.finish(0.3) }
}

/// A beat grid with known timing offsets, for quantizing.
fn rhythmic_grid() -> Scenario {
    let mut s =
        Score::new("rhythmic_grid", "F major 8th notes at 120 BPM pushed off the grid by ±10 to 30 ms", 48000, 17);
    s.attack_s = 0.015;
    let offsets =
        [0.0, 0.02, -0.015, 0.03, -0.01, 0.025, -0.03, 0.012, 0.0, -0.02, 0.028, -0.012, 0.018, -0.025, 0.01, 0.0];
    let pitches = [65, 67, 69, 70, 72, 70, 69, 67, 65, 69, 72, 77, 76, 74, 72, 65];
    let eighth = 0.25;
    let t0 = 0.5;
    for (i, (&m, &off)) in pitches.iter().zip(&offsets).enumerate() {
        s.at(t0 + i as f64 * eighth + off);
        s.note(f64::from(m), 0.18);
    }
    s.at(t0 + pitches.len() as f64 * eighth);
    Scenario { bpm: Some(120.0), key: Some("F Major"), ..s.finish(0.4) }
}

fn sibilant_words() -> Scenario {
    use NoiseKind::{S, Sh};
    let mut s = Score::new("sibilant_words", "alto words with 's' and 'sh' onsets, and lone 's' bursts", 44100, 18);
    s.vibrato = Some(vib(5.8, 40.0, 0.1));
    s.word(S, 0.12, 62.0, 0.5);
    s.legato(64.0, 0.6, 0.05);
    s.gap(0.15);
    s.noise(S, 0.2, -28.0);
    s.gap(0.2);
    s.word(Sh, 0.13, 65.0, 0.6);
    s.gap(0.1);
    s.word(S, 0.1, 67.0, 0.5);
    s.legato(65.0, 0.5, 0.05);
    s.gap(0.2);
    s.noise(Sh, 0.25, -30.0);
    s.gap(0.15);
    s.word(S, 0.11, 64.0, 0.9);
    s.gap(0.2);
    s.noise(S, 0.15, -26.0);
    Scenario { formant_scale: 1.12, ..s.finish(0.4) }
}

fn low_bass_16k() -> Scenario {
    let mut s = Score::new("low_bass_16k", "low bass D2 to A2 (73 to 110 Hz), 'oo' and 'oh', at 16 kHz", 16000, 19);
    for (i, m) in [38, 40, 43, 45, 43, 40, 38].into_iter().enumerate() {
        s.vowel = if i % 2 == 0 { Vowel::U } else { Vowel::O };
        s.note(f64::from(m), 0.7);
        s.gap(0.15);
    }
    Scenario { formant_scale: 0.9, tilt: 1.2, ..s.finish(0.4) }
}

fn vowels_drift_22k() -> Scenario {
    let mut s = Score::new("vowels_drift_22k", "held notes changing vowel a-i-u, ±20 ct drift, 22.05 kHz", 22050, 20);
    for m in [59.0, 62.0, 66.0] {
        s.vowel = Vowel::A;
        s.note(m, 0.7);
        s.vowel = Vowel::I;
        s.legato(m, 0.7, 0.12);
        s.vowel = Vowel::U;
        s.legato(m, 0.7, 0.12);
        s.gap(0.25);
    }
    Scenario { drift_cents: 20.0, ..s.finish(0.4) }
}

/// Named scenarios: registers from bass (~80 Hz) to soprano (~1 kHz), rates 16 to 96 kHz, mono
/// and stereo, and the hard cases of note detection.
#[must_use]
pub fn scenarios() -> Vec<Scenario> {
    vec![
        bass_scale(),
        baritone_legato(),
        tenor_vibrato_stereo(),
        alto_phrase_22k(),
        soprano_high_96k(),
        fast_run(),
        wide_vibrato_32k(),
        repeated_consonants(),
        soft_notes(),
        long_sustain(),
        octave_leaps(),
        portamento(),
        staccato(),
        breathy_stereo(),
        sharp_tuning(),
        flat_tuning_16k(),
        rhythmic_grid(),
        sibilant_words(),
        low_bass_16k(),
        vowels_drift_22k(),
    ]
}

/// The scenario called `name`.
#[must_use]
pub fn scenario(name: &str) -> Option<Scenario> {
    scenarios().into_iter().find(|s| s.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenarios_are_unique_and_well_formed() {
        let all = scenarios();
        assert!(all.len() >= 20);
        let mut names: Vec<_> = all.iter().map(|s| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all.len());
        let rates: std::collections::BTreeSet<u32> = all.iter().map(|s| s.sr).collect();
        for sr in [16000, 22050, 32000, 44100, 48000, 96000] {
            assert!(rates.contains(&sr), "no scenario at {sr} Hz");
        }
        assert!(all.iter().any(|s| s.stereo) && all.iter().any(|s| !s.stereo));
        for s in &all {
            for w in s.notes.windows(2) {
                assert!(w[1].start_s >= w[0].start_s + w[0].dur_s - 1e-9, "{}: notes overlap", s.name);
                if w[1].legato {
                    assert!((w[1].start_s - w[0].start_s - w[0].dur_s).abs() < 1e-9, "{}: legato gap", s.name);
                }
            }
            let last = s.notes.last().unwrap();
            assert!(last.start_s + last.dur_s < s.duration_s, "{}", s.name);
        }
        let lo = all.iter().flat_map(|s| s.notes.iter().map(|n| n.midi)).fold(f64::INFINITY, f64::min);
        let hi = all.iter().flat_map(|s| s.notes.iter().map(|n| n.midi)).fold(f64::NEG_INFINITY, f64::max);
        assert!(lo <= 40.0 && hi >= 83.0, "register {lo}..{hi}");
    }

    #[test]
    fn rendering_is_deterministic_and_matches_the_truth() {
        let sc = scenario("alto_phrase_22k").unwrap();
        let a = render(&sc);
        let b = render(&sc);
        assert_eq!(a.audio, b.audio);
        assert_eq!(a.truth, b.truth);
        assert_eq!(a.audio.sr, 22050);
        assert_eq!(a.audio.frames(), (sc.duration_s * 22050.0).round() as usize);
        let peak = a.audio.data.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak > 0.05 && peak <= 0.9, "peak {peak}");
        assert_eq!(a.truth.notes.len(), sc.notes.len());
        assert_eq!(a.truth.sibilants.len(), 3);
        assert_eq!(a.truth.notes[0].consonant.as_ref().map(|c| c.kind), Some(NoiseKind::S));
        // Silence before the first sound, and voicing in the middle of the first note.
        assert!(a.truth.f0_at(0.1).is_none());
        let n0 = &a.truth.notes[0];
        let mid = (n0.start_s + n0.end_s) / 2.0;
        let hz = a.truth.f0_at(mid).unwrap();
        assert!((crate::yin::hz_to_cents(hz) - 5700.0).abs() < 60.0);
        // Means of the stable part stay near the written pitch.
        for n in &a.truth.notes {
            assert!((n.cents - n.nominal_cents).abs() < 15.0, "{n:?}");
        }
    }

    #[test]
    fn levels_and_stereo_follow_the_scenario() {
        let sc = scenario("tenor_vibrato_stereo").unwrap();
        let s = render(&sc);
        assert_eq!(s.audio.channels, 2);
        let (l, r) = (s.audio.channel(0), s.audio.channel(1));
        assert_ne!(l, r);
        let rms = |x: &[f32]| {
            (x.iter().map(|v| f64::from(*v) * f64::from(*v)).fold(0.0, |a, b| a + b) / x.len() as f64).sqrt()
        };
        let ratio = 20.0 * (rms(&r) / rms(&l)).log10();
        assert!((ratio + 1.0).abs() < 0.2, "R/L {ratio} dB");
        // A note's RMS is its level (plus the final gain).
        let n = &s.truth.notes[0];
        let (i0, i1) = (((n.start_s + 0.2) * 48000.0) as usize, ((n.end_s - 0.1) * 48000.0) as usize);
        let lvl = 20.0 * rms(&l[i0..i1]).log10();
        assert!((lvl - (n.level_db + s.truth.gain_db)).abs() < 0.5, "{lvl} vs {}", n.level_db + s.truth.gain_db);
    }

    #[test]
    #[should_panic(expected = "the first note is legato")]
    fn a_first_note_cannot_be_legato() {
        let mut sc = scenario("alto_phrase_22k").unwrap();
        (sc.notes[0].legato, sc.notes[0].glide_s) = (true, 0.1);
        render(&sc);
    }

    #[test]
    fn every_scenario_renders_at_its_rate() {
        for sc in scenarios() {
            let s = render(&sc);
            assert_eq!(s.audio.sr, sc.sr);
            assert!(s.audio.data.iter().all(|x| x.is_finite() && x.abs() < 1.0), "{}", sc.name);
            assert!(s.truth.notes.iter().all(|n| n.end_s > n.start_s));
        }
    }
}
