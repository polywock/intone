//! Render vs intent: whether an edit did what it asks for, measured on the output alone with YIN,
//! against the unedited render (the `identity` case), or the generator's exact f0 for synthetic
//! inputs.
//!
//! | case | check |
//! |---|---|
//! | `--pitch N` | per frame, `cents(out) − cents(base) − 100·N`: its median ≈ 0, and most notes' own median within 10 ct |
//! | identity, formant, leveling | the same with `N = 0`: f0 is preserved |
//! | `--modulation 0` | vibrato depth (median \|cents − slow pitch\| inside notes) shrinks |
//! | `--drift 0` | drift (median \|slow pitch − the note's median\|) shrinks |
//! | `--pitch-center 100 --snap-to-key` | each note's median pitch is close to the semitone grid |
//! | `--quantize 1/16:100` | notes' rhythmic anchors (located through YIN onsets) move toward 1/16 grid lines of the detected tempo |
//! | leveling | the spread (std. dev.) of note levels shrinks |
//!
//! Notes are trimmed by 15 % at each end, so attacks and glides do not count. A candidate also
//! passes if it is no worse than the reference by a small margin.

use crate::notes::{Detection, TempoMap};
use crate::stats::median;
use crate::thresholds::{Op, Thresholds};
use notebend::settings::MacroSettings;
use notebend_testkit::synth::GroundTruth;
use notebend_testkit::wav::Audio;
use notebend_testkit::yin::{Yin, YinConfig, YinFrame, hz_to_cents};
use serde::{Deserialize, Serialize};

/// What a render case asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Intent {
    /// Shift every note by this many cents.
    Shift(f64),
    Preserve,
    NoVibrato,
    NoDrift,
    /// Pull notes to the semitone grid.
    Center,
    Quantize,
    /// Even out note levels (f0 must be preserved too).
    Leveling,
}

/// What the checks need of one audio file.
#[derive(Clone, Debug)]
pub(crate) struct Analysis {
    pub(crate) yin: Vec<YinFrame>,
    /// Mean square of the channel average per 10 ms block, linear.
    pub(crate) power_10ms: Vec<f64>,
}

impl Analysis {
    pub(crate) fn of(a: &Audio) -> Analysis {
        let mono = a.mono();
        let yin = Yin::new(a.sr, YinConfig::default()).track(&mono);
        let block = (f64::from(a.sr) * 0.01).round() as usize;
        let power_10ms = mono
            .chunks(block.max(1))
            .map(|c| c.iter().fold(0.0, |s, &x| s + f64::from(x) * f64::from(x)) / c.len() as f64)
            .collect();
        Analysis { yin, power_10ms }
    }

    /// Seconds of voiced frames.
    fn voiced_s(&self) -> f64 {
        // Hop from `t_frame`: `t` moves with the period found.
        let hop = match (self.yin.first(), self.yin.last()) {
            (Some(a), Some(b)) if self.yin.len() > 1 => (b.t_frame - a.t_frame) / (self.yin.len() - 1) as f64,
            _ => 0.0,
        };
        self.yin.iter().filter(|f| f.f0.is_some()).count() as f64 * hop
    }

    /// Cents of the frame centred nearest `t_frame` ([`YinFrame::t_frame`]), if voiced.
    fn cents_at_frame(&self, t_frame: f64) -> Option<f64> {
        let i = self.yin.partition_point(|f| f.t_frame < t_frame);
        let best = [i.saturating_sub(1), i]
            .into_iter()
            .filter(|&k| k < self.yin.len())
            .min_by(|&a, &b| (self.yin[a].t_frame - t_frame).abs().total_cmp(&(self.yin[b].t_frame - t_frame).abs()))?;
        let f = &self.yin[best];
        if (f.t_frame - t_frame).abs() > SAME_FRAME_S {
            return None;
        }
        f.f0.map(hz_to_cents)
    }

    /// `(t, cents)` of voiced frames in `[a, b)`.
    fn voiced_in(&self, a: f64, b: f64) -> Vec<(f64, f64)> {
        let i = self.yin.partition_point(|f| f.t < a);
        self.yin[i..].iter().take_while(|f| f.t < b).filter_map(|f| Some((f.t, hz_to_cents(f.f0?)))).collect()
    }
}

/// Largest gap (s) between frame centres taken as the same frame: just over half the 5 ms hop.
const SAME_FRAME_S: f64 = 0.0026;

/// What an intent check measures; records use `snake_case` names (`drift_ratio`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentMetric {
    /// |Median f0 error| over the voiced frames, against the base render, cents.
    MedianErrorCents,
    /// Fraction of notes whose median f0 error is within 10 cents.
    #[serde(rename = "notes_within_10ct")]
    NotesWithin10ct,
    /// [`MedianErrorCents`](Self::MedianErrorCents) against the generator's exact f0.
    TruthMedianErrorCents,
    /// [`NotesWithin10ct`](Self::NotesWithin10ct) against the generator's exact f0.
    #[serde(rename = "truth_notes_within_10ct")]
    TruthNotesWithin10ct,
    /// Level spread, after over before.
    LevelSpreadRatio,
    /// Vibrato depth, after over before.
    VibratoRatio,
    /// Drift, after over before.
    DriftRatio,
    /// Notes' median distance to the semitone grid, cents.
    MedianGridDeviationCents,
    /// Anchors' median distance to the 1/16 grid after quantizing, grid units.
    AnchorGridDistance,
    /// [`AnchorGridDistance`](Self::AnchorGridDistance), after over before.
    GridDistanceRatio,
}

crate::named_by_serde!(IntentMetric);

/// One measured quantity with its limit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Metric {
    pub(crate) name: IntentMetric,
    pub(crate) value: f64,
    pub(crate) limit: f64,
    /// Side of the limit the value must stay on.
    pub(crate) op: Op,
}

impl Metric {
    fn le(name: IntentMetric, value: f64, limit: f64) -> Metric {
        Metric { name, value, limit, op: Op::AtMost }
    }
    fn ge(name: IntentMetric, value: f64, limit: f64) -> Metric {
        Metric { name, value, limit, op: Op::AtLeast }
    }

    pub(crate) fn pass(&self) -> bool {
        self.op.within(self.value, self.limit)
    }

    /// Within the limit, or no worse than `reference` by `eps × |limit|`.
    pub(crate) fn pass_relative(&self, reference: Option<f64>, eps: f64) -> bool {
        let margin = eps * self.limit.abs().max(1e-9);
        self.pass()
            || reference.is_some_and(|r| match self.op {
                Op::AtMost => self.value <= r + margin,
                Op::AtLeast => self.value >= r - margin,
            })
    }
}

/// The outcome of one intent check.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(from = "IntentRecord", into = "IntentRecord")]
pub enum IntentScore {
    /// Why the check did not run.
    Skipped(String),
    /// The check ran.
    Applied(Applied),
}

/// What an intent check that ran measured.
#[derive(Clone, Debug, Default)]
pub struct Applied {
    pub(crate) metrics: Vec<Metric>,
    /// The quantity the edit changes, before and after, in the check's unit.
    pub change: Option<Change>,
    /// Frames for a shift, notes for quantizing.
    pub count: Option<usize>,
}

/// A quantity before and after an edit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Change {
    /// Before.
    pub before: f64,
    /// After.
    pub after: f64,
}

impl IntentScore {
    /// What the check measured, if it ran.
    #[must_use]
    pub fn applied(&self) -> Option<&Applied> {
        match self {
            IntentScore::Applied(a) => Some(a),
            IntentScore::Skipped(_) => None,
        }
    }

    /// Whether the check ran and every metric passes.
    #[cfg(test)]
    pub(crate) fn pass(&self) -> bool {
        self.applied().is_some_and(|a| a.metrics.iter().all(Metric::pass))
    }
}

impl Applied {
    /// Value of metric `name`, if measured.
    #[must_use]
    pub fn metric(&self, name: IntentMetric) -> Option<f64> {
        self.metrics.iter().find(|m| m.name == name).map(|m| m.value)
    }
}

/// [`IntentScore`] as `report.json` records it.
#[derive(Clone, Serialize, Deserialize)]
struct IntentRecord {
    applicable: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    reason: String,
    #[serde(default)]
    metrics: Vec<Metric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    change: Option<Change>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    count: Option<usize>,
}

impl From<IntentRecord> for IntentScore {
    fn from(r: IntentRecord) -> IntentScore {
        if r.applicable {
            IntentScore::Applied(Applied { metrics: r.metrics, change: r.change, count: r.count })
        } else {
            IntentScore::Skipped(r.reason)
        }
    }
}

impl From<IntentScore> for IntentRecord {
    fn from(s: IntentScore) -> IntentRecord {
        match s {
            IntentScore::Skipped(reason) => {
                IntentRecord { applicable: false, reason, metrics: Vec::new(), change: None, count: None }
            }
            IntentScore::Applied(a) => IntentRecord {
                applicable: true,
                reason: String::new(),
                metrics: a.metrics,
                change: a.change,
                count: a.count,
            },
        }
    }
}

/// Per voiced output frame: `(time, cents(out) − cents(base) − expected)`.
fn shift_errors(base: &Analysis, out: &Analysis, expected: f64) -> Vec<(f64, f64)> {
    out.yin
        .iter()
        .filter_map(|f| {
            let c = hz_to_cents(f.f0?);
            Some((f.t_frame, c - base.cents_at_frame(f.t_frame)? - expected))
        })
        .collect()
}

/// Shift metrics: |median| error over frames, and the fraction of notes (`spans`) whose median is
/// within 10 cents. Per-note medians, as vibrato phase moves single frames by tens of cents.
fn shift_metrics(
    errs: &[(f64, f64)],
    spans: &[(f64, f64)],
    th: &Thresholds,
    limit: f64,
    [median_error, within_10ct]: [IntentMetric; 2],
) -> Vec<Metric> {
    let e: Vec<f64> = errs.iter().map(|x| x.1).collect();
    let med = median(&e).unwrap_or(f64::NAN).abs();
    let notes: Vec<f64> = spans
        .iter()
        .filter_map(|&(a, b)| {
            let v: Vec<f64> = errs.iter().filter(|x| x.0 >= a && x.0 < b).map(|x| x.1).collect();
            (v.len() >= 5).then(|| median(&v)).flatten()
        })
        .collect();
    let within = notes.iter().filter(|x| x.abs() <= 10.0).count() as f64 / notes.len().max(1) as f64;
    let mut m = vec![Metric::le(median_error, med, limit)];
    if !notes.is_empty() {
        m.push(Metric::ge(within_10ct, within, th.pitch_notes_within_min));
    }
    m
}

/// Notes at least `min_len` long, trimmed by 15 % at each end: `(start, end)`.
fn note_spans(det: &Detection, min_len: f64) -> Vec<(f64, f64)> {
    det.voiced()
        .filter(|n| n.end - n.voiced_start() >= min_len)
        .map(|n| {
            let (a, b) = (n.voiced_start(), n.end);
            let trim = (0.15 * (b - a)).max(0.03);
            (a + trim, b - trim)
        })
        .collect()
}

/// Centred moving average of `v` over `window` seconds.
fn moving_average(v: &[(f64, f64)], window: f64) -> Vec<f64> {
    let (mut lo, mut hi, mut sum) = (0usize, 0usize, 0.0f64);
    v.iter()
        .map(|&(t, _)| {
            while hi < v.len() && v[hi].0 <= t + window / 2.0 {
                sum += v[hi].1;
                hi += 1;
            }
            while v[lo].0 < t - window / 2.0 {
                sum -= v[lo].1;
                lo += 1;
            }
            sum / (hi - lo) as f64
        })
        .collect()
}

/// `(vibrato, drift)` over the frames of `spans`: medians of |cents − slow| and
/// |slow − note median|, where `slow` is the pitch through 300 ms then 400 ms moving averages
/// (passing drift, cutting vibrato).
fn vibrato_and_drift(a: &Analysis, spans: &[(f64, f64)]) -> (Option<f64>, Option<f64>) {
    let (mut vib, mut drift) = (Vec::new(), Vec::new());
    for &(s, e) in spans {
        let v = a.voiced_in(s, e);
        if v.len() < 20 {
            continue;
        }
        let first: Vec<(f64, f64)> = v.iter().map(|p| p.0).zip(moving_average(&v, 0.3)).collect();
        let slow = moving_average(&first, 0.4);
        let m = median(&slow).unwrap_or(0.0);
        for (x, s) in v.iter().zip(&slow) {
            vib.push((x.1 - s).abs());
            drift.push((s - m).abs());
        }
    }
    (median(&vib), median(&drift))
}

/// Starts of voiced runs at least 80 ms long, after at least 30 ms unvoiced.
fn onsets(a: &Analysis) -> Vec<f64> {
    let hop = YinConfig::default().hop_s;
    let mut out = Vec::new();
    let mut last_voiced = f64::NEG_INFINITY;
    // (start, time since the previous voiced frame)
    let mut run: Option<(f64, f64)> = None;
    for f in &a.yin {
        if f.f0.is_some() {
            let (start, gap) = *run.get_or_insert((f.t, f.t - last_voiced));
            if gap >= 0.03 + hop && f.t - start >= 0.08 && out.last() != Some(&start) {
                out.push(start);
            }
            last_voiced = f.t;
        } else if f.t - last_voiced > 0.01 {
            // More than 10 ms unvoiced ends the run.
            run = None;
        }
    }
    out
}

/// Distance of `t` to the nearest 1/16 line of `tempo`, in grid units (0 to 0.5).
fn grid_distance(tempo: &TempoMap, t: f64) -> Option<f64> {
    let g = tempo.quarter_at(t)? * 4.0;
    Some((g - g.round()).abs())
}

/// The median grid distance of the anchors of the paired notes, before and after an edit.
struct AnchorGrid {
    before: f64,
    after: f64,
    /// Notes paired.
    notes: usize,
}

/// Pairs each `base` onset with its note and an `out` onset (same index if counts match, else
/// nearest within 150 ms). The anchor moves with the output onset, keeping its note offset.
fn anchor_grid_distances(det: &Detection, base: &Analysis, out: &Analysis) -> Option<AnchorGrid> {
    let tempo = det.context.tempo.as_ref()?;
    let (ob, oo) = (onsets(base), onsets(out));
    let notes: Vec<_> = det.voiced().collect();
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let mut used = vec![false; oo.len()];
    let by_index = ob.len() == oo.len();
    for (i, &o) in ob.iter().enumerate() {
        let Some(n) = notes
            .iter()
            .filter(|n| (n.voiced_start() - o).abs() <= 0.05)
            .min_by(|a, b| (a.voiced_start() - o).abs().total_cmp(&(b.voiced_start() - o).abs()))
        else {
            continue;
        };
        let nearest = || {
            (0..oo.len())
                .filter(|&k| !used[k] && (oo[k] - o).abs() <= 0.15)
                .min_by(|&a, &b| (oo[a] - o).abs().total_cmp(&(oo[b] - o).abs()))
        };
        let Some(k) = (if by_index { Some(i) } else { nearest() }) else {
            continue;
        };
        used[k] = true;
        let offset = n.anchor - o;
        before.push(grid_distance(tempo, n.anchor)?);
        after.push(grid_distance(tempo, oo[k] + offset)?);
    }
    if before.len() < 4 {
        return None;
    }
    Some(AnchorGrid { before: median(&before)?, after: median(&after)?, notes: before.len() })
}

/// Per-note levels (dB) of the notes in `spans` mostly voiced in `voicing`: 80th percentile of
/// the 10 ms block levels.
fn note_levels(a: &Analysis, voicing: &Analysis, spans: &[(f64, f64)]) -> Vec<f64> {
    spans
        .iter()
        .filter(|&&(s, e)| {
            let frames: Vec<_> = voicing.yin.iter().filter(|f| f.t_frame >= s && f.t_frame < e).collect();
            !frames.is_empty() && frames.iter().filter(|f| f.f0.is_some()).count() * 2 >= frames.len()
        })
        .filter_map(|&(s, e)| {
            let (i, j) = ((s / 0.01).floor() as usize, ((e / 0.01).ceil() as usize).min(a.power_10ms.len()));
            if j <= i {
                return None;
            }
            let db: Vec<f64> = a.power_10ms[i..j].iter().map(|&p| 10.0 * p.max(1e-20).log10()).collect();
            crate::stats::percentile(&db, 80.0)
        })
        .collect()
}

fn std_dev(v: &[f64]) -> f64 {
    let m = v.iter().fold(0.0, |a, b| a + b) / v.len().max(1) as f64;
    (v.iter().fold(0.0, |a, x| a + (x - m) * (x - m)) / v.len().max(1) as f64).sqrt()
}

/// Checks `intent` on `out` against `base` (the identity render or the input), with the build's
/// detection `det`, and `truth` for synthetic inputs. `None` intent is not applicable.
pub(crate) fn score(
    intent: Option<Intent>,
    base: &Analysis,
    out: &Analysis,
    det: &Detection,
    truth: Option<&GroundTruth>,
    th: &Thresholds,
) -> IntentScore {
    let Some(intent) = intent else {
        return IntentScore::Skipped("no intent check for this case".into());
    };
    let voiced = base.voiced_s();
    if voiced < th.min_voiced_s {
        return IntentScore::Skipped(format!("only {voiced:.2} s voiced"));
    }
    measure(intent, base, out, det, truth, th).map_or_else(IntentScore::Skipped, IntentScore::Applied)
}

/// Measures `intent` given enough voiced material; see [`score`].
fn measure(
    intent: Intent,
    base: &Analysis,
    out: &Analysis,
    det: &Detection,
    truth: Option<&GroundTruth>,
    th: &Thresholds,
) -> Result<Applied, String> {
    let m = Measuring { base, out, det, th };
    match intent {
        Intent::Shift(cents) => m.shift(cents, truth),
        Intent::Preserve => m.shift(0.0, truth),
        Intent::Leveling => {
            let mut s = m.shift(0.0, truth)?;
            m.leveling(&mut s);
            Ok(s)
        }
        Intent::NoVibrato => m.slow_pitch(SlowPitch::Vibrato),
        Intent::NoDrift => m.slow_pitch(SlowPitch::Drift),
        Intent::Center => m.center(),
        Intent::Quantize => m.quantize(),
    }
}

/// What [`measure`] measures an edit with.
struct Measuring<'a> {
    /// The unedited render, or the input.
    base: &'a Analysis,
    /// The edited render.
    out: &'a Analysis,
    /// The build's detection of the input.
    det: &'a Detection,
    th: &'a Thresholds,
}

/// What `--modulation 0` and `--drift 0` remove.
#[derive(Clone, Copy, PartialEq)]
enum SlowPitch {
    Vibrato,
    Drift,
}

impl Measuring<'_> {
    /// Every frame shifted by `expected` cents, against the base and against `truth`.
    fn shift(&self, expected: f64, truth: Option<&GroundTruth>) -> Result<Applied, String> {
        use IntentMetric::*;
        let th = self.th;
        let limit = if expected == 0.0 { th.preserve_median_cents_max } else { th.pitch_median_cents_max };
        let errs = shift_errors(self.base, self.out, expected);
        if errs.len() < 20 {
            return Err("fewer than 20 frames voiced in both".into());
        }
        let spans = note_spans(self.det, 0.15);
        let mut s = Applied::default();
        s.metrics.extend(shift_metrics(&errs, &spans, th, limit, [MedianErrorCents, NotesWithin10ct]));
        s.count = Some(errs.len());
        if let Some(t) = truth {
            let te: Vec<(f64, f64)> = self
                .out
                .yin
                .iter()
                .filter_map(|f| Some((f.t_frame, hz_to_cents(f.f0?) - t.cents_at(f.t)? - expected)))
                .collect();
            if te.len() >= 20 {
                s.metrics.extend(shift_metrics(&te, &spans, th, limit, [TruthMedianErrorCents, TruthNotesWithin10ct]));
            }
        }
        Ok(s)
    }

    /// The spread of the note levels shrinks; adds to the f0 check `s`.
    fn leveling(&self, s: &mut Applied) {
        let spans = note_spans(self.det, 0.15);
        let (lb, lo) = (note_levels(self.base, self.base, &spans), note_levels(self.out, self.base, &spans));
        let (sb, so) = (std_dev(&lb), std_dev(&lo));
        s.change = Some(Change { before: sb, after: so });
        if lb.len() >= 3 && sb >= self.th.leveling_min_spread_db {
            s.metrics.push(Metric::le(IntentMetric::LevelSpreadRatio, so / sb, self.th.leveling_ratio_max));
        }
    }

    /// The vibrato or the drift shrinks.
    fn slow_pitch(&self, removed: SlowPitch) -> Result<Applied, String> {
        let th = self.th;
        let spans = note_spans(self.det, 0.3);
        let (vb, db) = vibrato_and_drift(self.base, &spans);
        let (vo, dout) = vibrato_and_drift(self.out, &spans);
        let (before, after, min, limit, name) = match removed {
            SlowPitch::Vibrato => (vb, vo, th.vibrato_min_cents, th.vibrato_ratio_max, IntentMetric::VibratoRatio),
            SlowPitch::Drift => (db, dout, th.drift_min_cents, th.drift_ratio_max, IntentMetric::DriftRatio),
        };
        let (Some(before), Some(after)) = (before, after) else {
            return Err("no notes of 0.3 s or more".into());
        };
        if before < min {
            return Err(format!("only {before:.2} ct to remove"));
        }
        Ok(Applied {
            metrics: vec![Metric::le(name, after / before, limit)],
            change: Some(Change { before, after }),
            count: None,
        })
    }

    /// The notes' median pitches move to the semitone grid.
    fn center(&self) -> Result<Applied, String> {
        let spans = note_spans(self.det, 0.15);
        let dev = |a: &Analysis| -> Vec<f64> {
            spans
                .iter()
                .filter_map(|&(x, y)| {
                    let v: Vec<f64> = a.voiced_in(x, y).into_iter().map(|p| p.1).collect();
                    let m = median(&v)?;
                    let d = (m - MacroSettings::DEFAULT_DOCUMENT_TUNING_ANCHOR_CENTS).rem_euclid(100.0);
                    Some(d.min(100.0 - d))
                })
                .collect()
        };
        let (b, o) = (dev(self.base), dev(self.out));
        let (Some(mb), Some(mo)) = (median(&b), median(&o)) else {
            return Err("no notes of 0.15 s or more".into());
        };
        Ok(Applied {
            metrics: vec![Metric::le(IntentMetric::MedianGridDeviationCents, mo, self.th.center_median_cents_max)],
            change: Some(Change { before: mb, after: mo }),
            count: None,
        })
    }

    /// The anchors move to the grid, or closer to it.
    fn quantize(&self) -> Result<Applied, String> {
        let Some(AnchorGrid { before, after, notes }) = anchor_grid_distances(self.det, self.base, self.out) else {
            return Err("no tempo, or fewer than 4 notes with a clear onset".into());
        };
        // Anchors must end on the grid, or closer to it than before.
        let mut metrics = vec![Metric::le(IntentMetric::AnchorGridDistance, after, self.th.quantize_after_max)];
        if before >= 0.05 {
            metrics.push(Metric::le(IntentMetric::GridDistanceRatio, after / before, self.th.quantize_ratio_max));
        }
        Ok(Applied { metrics, change: Some(Change { before, after }), count: Some(notes) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::fixtures::doc;
    use crate::thresholds::Thresholds;
    use std::f64::consts::PI;

    fn th() -> Thresholds {
        Thresholds::committed().unwrap()
    }

    /// A tone following `cents(t)` with 8 harmonics.
    fn voice(sr: u32, secs: f64, cents: impl Fn(f64) -> Option<f64>) -> Audio {
        let mut phase = 0.0;
        let data = (0..(f64::from(sr) * secs) as usize)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                let Some(c) = cents(t) else { return 0.0 };
                phase += 2.0 * PI * 440.0 * ((c - 6900.0) / 1200.0).exp2() / f64::from(sr);
                (0.2 * (1..=8).map(|k| (f64::from(k) * phase).sin() / f64::from(k)).fold(0.0, |a, b| a + b)) as f32
            })
            .collect();
        Audio { sr, channels: 1, data }
    }

    fn one_note() -> Detection {
        Detection::parse(&doc(&[(0.0, 0.2, None), (0.2, 1.6, Some(5700.0)), (1.8, 0.2, None)])).unwrap()
    }

    #[test]
    fn a_pitch_shift_is_measured_in_cents() {
        let sr = 44100;
        let base = Analysis::of(&voice(sr, 2.0, |t| (0.2..1.8).contains(&t).then_some(5700.0)));
        let out = Analysis::of(&voice(sr, 2.0, |t| (0.2..1.8).contains(&t).then_some(6000.0)));
        let s = score(Some(Intent::Shift(300.0)), &base, &out, &one_note(), None, &th());
        assert!(s.pass(), "{s:?}");
        assert!(s.applied().unwrap().metric(IntentMetric::MedianErrorCents).unwrap() < 0.5);
        let s = score(Some(Intent::Shift(200.0)), &base, &out, &one_note(), None, &th());
        assert!(!s.pass(), "{s:?}");
    }

    #[test]
    fn removing_vibrato_and_drift_is_seen() {
        let sr = 32000;
        let vib = |t: f64| (0.2..1.8).contains(&t).then(|| 5700.0 + 40.0 * (2.0 * PI * 5.5 * t).sin());
        let drift = |t: f64| (0.2..1.8).contains(&t).then(|| 5700.0 + 20.0 * (2.0 * PI * 0.5 * t).sin());
        let flat = |t: f64| (0.2..1.8).contains(&t).then_some(5700.0);
        let (bv, bd, f) = (
            Analysis::of(&voice(sr, 2.0, vib)),
            Analysis::of(&voice(sr, 2.0, drift)),
            Analysis::of(&voice(sr, 2.0, flat)),
        );
        let s = score(Some(Intent::NoVibrato), &bv, &f, &one_note(), None, &th());
        assert!(s.pass() && s.applied().unwrap().metric(IntentMetric::VibratoRatio).unwrap() < 0.05, "{s:?}");
        let s = score(Some(Intent::NoVibrato), &bv, &bv, &one_note(), None, &th());
        assert!(!s.pass(), "{s:?}");
        let s = score(Some(Intent::NoDrift), &bd, &f, &one_note(), None, &th());
        assert!(s.pass(), "{s:?}");
        let s = score(Some(Intent::NoDrift), &bd, &bd, &one_note(), None, &th());
        assert!(!s.pass(), "{s:?}");
    }

    #[test]
    fn centering_and_quantizing_are_seen() {
        let sr = 22050;
        let base = Analysis::of(&voice(sr, 2.0, |t| (0.2..1.8).contains(&t).then_some(5730.0)));
        let out = Analysis::of(&voice(sr, 2.0, |t| (0.2..1.8).contains(&t).then_some(5701.0)));
        let s = score(Some(Intent::Center), &base, &out, &one_note(), None, &th());
        let before = s.applied().and_then(|a| a.change).unwrap().before;
        assert!(s.pass() && (before - 30.0).abs() < 1.0, "{s:?}");
        // Onsets 40 ms after 1/16 lines, then on them.
        let tick = |t: f64, off: f64| {
            let k = ((t - off) / 0.25).floor();
            let ph = t - off - k * 0.25;
            ((1.0..7.0).contains(&k) && ph < 0.15).then_some(5700.0)
        };
        let notes: Vec<(f64, f64, Option<f64>)> =
            (1..7).map(|k| (0.04 + 0.25 * f64::from(k), 0.15, Some(5700.0))).collect();
        let det = Detection::parse(&doc(&notes)).unwrap();
        let b = Analysis::of(&voice(sr, 2.0, |t| tick(t, 0.04)));
        let o = Analysis::of(&voice(sr, 2.0, |t| tick(t, 0.0)));
        assert_eq!(onsets(&b).len(), 6);
        let s = score(Some(Intent::Quantize), &b, &o, &det, None, &th());
        assert!(s.pass() && s.applied().unwrap().count == Some(6), "{s:?}");
    }

    #[test]
    fn a_score_is_recorded_as_before() {
        let skipped: IntentScore =
            serde_json::from_str(r#"{"applicable": false, "reason": "only 0.10 s voiced", "metrics": [], "info": {}}"#)
                .unwrap();
        assert!(matches!(&skipped, IntentScore::Skipped(r) if r == "only 0.10 s voiced"));
        assert_eq!(
            serde_json::to_value(&skipped).unwrap(),
            serde_json::json!({"applicable": false, "reason": "only 0.10 s voiced", "metrics": []})
        );
        let golden = r#"{"applicable": true, "metrics": [{"name": "drift_ratio", "value": 0.1, "limit": 0.6, "op": "<="}], "info": {"before_cents": 9.0}}"#;
        let applied: IntentScore = serde_json::from_str(golden).unwrap();
        assert_eq!(applied.applied().unwrap().metric(IntentMetric::DriftRatio), Some(0.1));
    }

    #[test]
    fn relative_passes() {
        let m = Metric::le(IntentMetric::MedianErrorCents, 4.0, 3.0);
        assert!(!m.pass() && m.pass_relative(Some(3.9), 0.1) && !m.pass_relative(Some(3.0), 0.1));
        let m = Metric::ge(IntentMetric::NotesWithin10ct, 0.5, 0.9);
        assert!(m.pass_relative(Some(0.55), 0.1) && !m.pass_relative(None, 0.1));
    }

    #[test]
    fn metrics_keep_the_names_the_records_use() {
        use IntentMetric::*;
        let names = [
            (MedianErrorCents, "median_error_cents"),
            (NotesWithin10ct, "notes_within_10ct"),
            (TruthMedianErrorCents, "truth_median_error_cents"),
            (TruthNotesWithin10ct, "truth_notes_within_10ct"),
            (LevelSpreadRatio, "level_spread_ratio"),
            (VibratoRatio, "vibrato_ratio"),
            (DriftRatio, "drift_ratio"),
            (MedianGridDeviationCents, "median_grid_deviation_cents"),
            (AnchorGridDistance, "anchor_grid_distance"),
            (GridDistanceRatio, "grid_distance_ratio"),
        ];
        for (metric, name) in names {
            assert_eq!((metric.to_string(), name.parse()), (name.to_string(), Ok(metric)));
            assert_eq!(serde_json::to_value(metric).unwrap(), name);
        }
        assert!("vibrato".parse::<IntentMetric>().unwrap_err().contains("unknown variant `vibrato`"));
    }
}
