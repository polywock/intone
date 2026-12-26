//! Pitch-ratio control curve: source pitch moved to the edited center, vibrato and drift scaled,
//! with smooth steps at joins. Pitches are absolute cents (0 = MIDI note 0).

mod retune;

use super::{Neighbor, Side, neighbors};
use crate::dsp::{GRID_RATE, INV_MIDI0_HZ, Passes, PoleEdge, VOICED_Q, cents_of_period, smooth_one_pole};
use crate::render::control::BuiltElement;
use crate::render::model::ModelElement;
use crate::render::point_curve::{Ends, PointCurve};
use crate::render::scale::ScaleLadder;
use crate::render::settings::Vibrato;
pub(crate) use retune::RetunePlan;
use retune::RetuneState;
use std::f64::consts::PI;

const OCTAVES_PER_CENT: f64 = 1.0 / 1200.0;
/// MIDI note 0 in Hz: 440 / 2^(69/12).
const MIDI0_HZ: f64 = 1.0 / INV_MIDI0_HZ;
/// Pitch range (cents) of 17 Hz to 17 kHz: `1200 * log2(hz / MIDI0_HZ)`.
const MIN_CENTS: f64 = 1_267.323_753_270_816;
const MAX_CENTS: f64 = 13_226.264_894_865_319;
/// Largest shift (cents) a pitched note can get, and a pitchless note can follow.
const MAX_SHIFT_CENTS: f64 = MAX_CENTS - MIN_CENTS;

/// Weight floor of [`quick_pitch_center`], and half-width (cents) of its re-weighting window.
const PITCH_CENTER_MIN_WEIGHT: f64 = 1e-5;
const PITCH_CENTER_WINDOW_CENTS: f64 = 200.0;
const PITCH_CENTER_ROUNDS: usize = 22;
/// Smoothing (grid points) that splits vibrato from the slower pitch and drift.
const VIBRATO_SMOOTHING: f64 = 4.0;
const DRIFT_SMOOTHING: f64 = 150.0;
const _: () = assert!(GRID_RATE == 441.0, "the smoothing lengths count points of the 441 Hz grid");
/// Taper (s) of the drift source to the pitch center at each end.
const DRIFT_TAPER_S: f64 = 0.1;
/// Drift factor below which the drift-scaling center shift is removed (fully at or below
/// `DRIFT_FULL_COMPENSATION`, fading over `DRIFT_COMPENSATION_FADE` above).
const DRIFT_COMPENSATION_BELOW: f64 = 0.9;
const DRIFT_FULL_COMPENSATION: f64 = 0.8;
const DRIFT_COMPENSATION_FADE: f64 = 0.1;

/// Delay (s) into a held stretch before added vibrato starts.
const ADDED_VIBRATO_DELAY_S: f64 = 0.2;
const ADDED_VIBRATO_FADE_IN_S: f64 = 0.25;
const ADDED_VIBRATO_FADE_OUT_S: f64 = 0.1;
/// Pitch-center distance (cents) up to which joined notes are one held stretch.
const HELD_CENTS: f64 = 50.0;

/// Glide (s) of an arpeggio's tone change, centred on its grid line.
const ARPEGGIO_GLIDE_S: f64 = 0.012;

/// Held notes change tone at the grid lines, along a scale.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ArpeggioPlan {
    /// Output times of the grid lines, ascending.
    pub(crate) lines: Vec<f64>,
    pub(crate) ladder: ScaleLadder,
    /// Scale steps per tone, from the note; cycled, never empty.
    pub(crate) scale_steps: &'static [i64],
}

impl ArpeggioPlan {
    /// Grid lines in `span` (output time) where a held stretch changes tone; a line less than half
    /// a step inside either end does not count.
    fn changes(&self, span: (f64, f64)) -> &[f64] {
        let lines = &self.lines;
        let (mut from, mut to) = (lines.partition_point(|&l| l <= span.0), lines.partition_point(|&l| l < span.1));
        // The step at line `i`: to the next line, or from the last one.
        let step = |i: usize| if i + 1 < lines.len() { lines[i + 1] - lines[i] } else { lines[i] - lines[i - 1] };
        if from < to && lines.len() > 1 && lines[from] - span.0 < 0.5 * step(from) {
            from += 1;
        }
        if from < to && lines.len() > 1 && span.1 - lines[to - 1] < 0.5 * step(to - 1) {
            to -= 1;
        }
        &lines[from.min(to)..to]
    }
}

/// Periods (samples at `sr`) of pitches in cents: inverse of [`cents_of_period`].
fn periods_of_cents(sr: f64, cents: &[f64]) -> Vec<f64> {
    cents.iter().map(|&c| sr / ((c * OCTAVES_PER_CENT).exp2() * MIDI0_HZ)).collect()
}

/// Pitch center of a period curve: tonality- and loudness-weighted mean of its cents, re-weighted
/// by a window until it moves under a cent (at most [`PITCH_CENTER_ROUNDS`]). `None` if empty.
fn quick_pitch_center(sr: f64, periods: &[f64], envelope: &[f64], tonality: &[f64]) -> Option<f64> {
    if periods.is_empty() {
        return None;
    }
    let cents = cents_of_period(sr, periods);
    let loudness: Vec<f64> = envelope.iter().map(|&v| v.powf(0.25)).collect();
    let voiced: Vec<bool> = tonality.iter().map(|&q| q >= VOICED_Q).collect();
    // The weighted mean of the cents; unvoiced points get the minimum weight.
    let weighted_center = |raw: &dyn Fn(usize) -> f64| -> f64 {
        let (mut sum_wc, mut sum_w) = (0.0f64, 0.0f64);
        for (i, &c) in cents.iter().enumerate() {
            let w = (if voiced[i] { raw(i) } else { 0.0 }).max(PITCH_CENTER_MIN_WEIGHT);
            sum_wc += w * c;
            sum_w += w;
        }
        sum_wc / sum_w
    };
    // The rounds floor two tonality factors at the voiced threshold, and add the window.
    let floored_tonality_weight: Vec<f64> = tonality
        .iter()
        .map(|&q| {
            let f = q.max(VOICED_Q);
            q * (f * f)
        })
        .collect();
    let reweighted = |pc: f64| {
        let window = |i: usize| (1.0 - (pc - cents[i]).abs() / PITCH_CENTER_WINDOW_CENTS).max(0.0);
        weighted_center(&|i| (floored_tonality_weight[i] * window(i)) * loudness[i])
    };
    let mut pc = weighted_center(&|i| tonality[i].powf(3.0) * loudness[i]);
    for _ in 1..PITCH_CENTER_ROUNDS {
        let next = reweighted(pc);
        if (pc - next).abs() <= 1.0 {
            return Some(next);
        }
        pc = next;
    }
    // Still moving after the last round: split the difference of its two estimates.
    Some((pc + reweighted(pc)) * 0.5)
}

/// Plans of the tools that shape a render's pitch, beyond the elements' own controls.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PitchShaping {
    pub(crate) retune: Option<RetunePlan>,
    pub(crate) arpeggio: Option<ArpeggioPlan>,
    /// Added vibrato counts its delay from where the pitch arrives, not from the voice.
    pub(crate) vibrato_after_arrival: bool,
}

/// Pitch ratio (target over source) per grid point; a pitchless element follows its neighbors.
#[cfg(test)]
pub(super) fn pitch_curve(e: &[BuiltElement], k: usize) -> Option<Vec<f64>> {
    shaped_pitch_curve(e, k, &PitchShaping::default())
}

#[cfg(test)]
fn shaped_pitch_curve(e: &[BuiltElement], k: usize, shaping: &PitchShaping) -> Option<Vec<f64>> {
    pitch_curves(e, shaping).nth(k).unwrap()
}

/// One pass per voice so retuning can carry its correction and the age of a held note
/// across joins, even on a long run of short elements.
pub(super) fn pitch_curves<'a>(
    e: &'a [BuiltElement],
    shaping: &'a PitchShaping,
) -> impl Iterator<Item = Option<Vec<f64>>> + 'a {
    let mut state = RetuneState::default();
    (0..e.len()).map(move |k| pitch_ratio(e, k, shaping, &mut state))
}

/// Apply retune, detune, added vibrato, then arpeggio.
fn pitch_ratio(e: &[BuiltElement], k: usize, shaping: &PitchShaping, state: &mut RetuneState) -> Option<Vec<f64>> {
    let el = &e[k];
    let Some(mut cents) = moved_cents(e, k) else { return following_curve(e, k) };
    let plain = cents.clone();
    if let Some(retune) = &shaping.retune {
        state.retune(&mut cents, e, k, retune);
    }
    let detune = el.placement.detune_cents();
    if detune != 0.0 && is_sung(el) {
        for c in &mut cents {
            *c += detune;
        }
    }
    if let Some(vibrato) = el.placement.vibrato() {
        add_vibrato(&mut cents, e, k, vibrato, shaping.vibrato_after_arrival);
    }
    if let Some(arpeggio) = &shaping.arpeggio {
        add_arpeggio(&mut cents, e, k, arpeggio);
    }
    if cents != plain {
        clamp_to_pitch_range(&mut cents);
    }
    let src_cents = cents_of_period(el.sr(), &el.element().periods);
    Some(cents.iter().zip(&src_cents).map(|(&c, &sc)| ((c - sc) * OCTAVES_PER_CENT).exp2()).collect())
}

/// Rendered pitch in absolute cents over output time, using the lead voice's curves.
pub(crate) fn output_pitch(elements: &[BuiltElement], curves: &[super::ControlCurves]) -> Option<PointCurve> {
    let mut points: Vec<(f64, f64)> = Vec::new();
    for (el, curve) in elements.iter().zip(curves) {
        if !is_sung(el) {
            continue;
        }
        let Some(ratio) = &curve.pitch_ratio else { continue };
        let note = el.element();
        let source = cents_of_period(el.sr(), &note.periods);
        for (j, (&r, &sc)) in ratio.iter().zip(&source).enumerate() {
            if note.tonalities.get(j).is_some_and(|&q| q >= VOICED_Q) {
                let t = el.start_time() + el.time_map.inverse_at(j as f64 / GRID_RATE, Ends::Hold);
                points.push((t, sc + 1200.0 * r.log2()));
            }
        }
    }
    if points.is_empty() {
        return None;
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (x, y) = points.into_iter().unzip();
    Some(PointCurve::new(x, y))
}

/// Element `k`'s pitch per grid point (absolute cents) after its edits; `None` without a pitch.
fn moved_cents(e: &[BuiltElement], k: usize) -> Option<Vec<f64>> {
    let el = &e[k];
    let note = el.element();
    let (pc, src_pc) = (el.pitch_center?, note.pitch_center?);
    let src_cents = cents_of_period(el.sr(), &note.periods);
    let mut cents: Vec<f64> = src_cents.iter().map(|&sc| (sc - src_pc) + pc).collect();
    let (modulation, drift) = if note.wholly_sibilant() { (1.0, 1.0) } else { (el.modulation, el.drift) };
    scale_vibrato(&mut cents, pc, modulation);
    scale_drift(&mut cents, note, el.sr(), pc, drift);
    clamp_to_pitch_range(&mut cents);
    smooth_joins(&mut cents, e, k, src_pc - pc);
    Some(cents)
}

/// Limits `cents` to [`MIN_CENTS`]..=[`MAX_CENTS`].
fn clamp_to_pitch_range(cents: &mut [f64]) {
    // Constant, ordered bounds: `clamp` cannot panic.
    for c in cents {
        *c = c.clamp(MIN_CENTS, MAX_CENTS);
    }
}

/// Smooths the steps to element `k`'s pitched, joined neighbors; `unshift` is `k`'s source minus
/// its edited pitch center.
fn smooth_joins(cents: &mut [f64], e: &[BuiltElement], k: usize, unshift: f64) {
    let el = &e[k];
    let n = cents.len();
    for Neighbor { side, index, owner } in neighbors(e, k) {
        let other = &e[index];
        // A neighbor without pitch leaves no step to smooth.
        let (Some(other_pc), Some(other_src_pc)) = (other.pitch_center, other.element().pitch_center) else {
            continue;
        };
        let transition = e[owner].transition_next;
        if transition <= 0.0 {
            continue;
        }
        let shorter = el.duration().min(other.duration());
        let count = transition_count(el, side, shorter, transition).min(n);
        // Step between the two notes' shifts, to smooth.
        let step_shift = unshift - (other_src_pc - other_pc);
        if count == 0 || step_shift == 0.0 {
            continue;
        }
        blend_transition(cents, side, count, step_shift);
    }
}

/// Pitch-center shift (cents, within ±[`MAX_SHIFT_CENTS`]), if the element has a pitch.
fn shift(el: &BuiltElement) -> Option<f64> {
    Some((el.pitch_center? - el.element().pitch_center?).clamp(-MAX_SHIFT_CENTS, MAX_SHIFT_CENTS))
}

/// Pitch ratio of pitchless element `k` per grid point: raised-cosine join of the shifts of the
/// nearest pitched element on each side (or the only one). `None` if none has a pitch.
fn following_curve(e: &[BuiltElement], k: usize) -> Option<Vec<f64>> {
    let before = e[..k].iter().rev().find_map(|el| Some((shift(el)?, el.span_end())));
    let after = e[k + 1..].iter().find_map(|el| Some((shift(el)?, el.span_start())));
    let ((from, start), (to, end)) = match (before, after) {
        (Some(b), Some(a)) => (b, a),
        (Some(only), None) | (None, Some(only)) => (only, only),
        (None, None) => return None,
    };
    let el = &e[k];
    let samples_per_point = el.sr() / GRID_RATE;
    let curve = (0..el.element().periods.len()).map(|j| {
        let at = el.span_start() as f64 + j as f64 * samples_per_point;
        let u = if start < end { ((at - start as f64) / (end - start) as f64).clamp(0.0, 1.0) } else { 0.0 };
        let cents = from + (to - from) * (0.5 - 0.5 * (PI * u).cos());
        (cents * OCTAVES_PER_CENT).exp2()
    });
    Some(curve.collect())
}

/// Whether an element is sung: has a pitch and a voiced part.
pub(crate) fn is_sung(el: &BuiltElement) -> bool {
    el.pitch_center.is_some() && !el.element().silent && !el.element().wholly_sibilant()
}

/// Whether element `k + 1` holds the note of `k`: sung, joined, within [`HELD_CENTS`], no sibilant.
fn holds_on(e: &[BuiltElement], k: usize) -> bool {
    let (Some(el), Some(next)) = (e.get(k), e.get(k + 1)) else { return false };
    let near = matches!((el.pitch_center, next.pitch_center), (Some(a), Some(b)) if (a - b).abs() <= HELD_CENTS);
    el.joined_next
        && is_sung(el)
        && is_sung(next)
        && near
        && el.element().tail_sibilant_start().is_none()
        && next.element().head_sibilant_end().is_none()
}

/// First element of the held stretch containing sung element `k`.
fn held_first(e: &[BuiltElement], k: usize) -> usize {
    (0..k).rev().take_while(|&i| holds_on(e, i)).last().unwrap_or(k)
}

/// Output time of source offset `offset` (samples) of `el`.
fn output_time(el: &BuiltElement, offset: i64) -> f64 {
    el.start_time() + el.time_map.inverse_at(offset as f64 / el.sr(), Ends::Hold)
}

/// Output time span of the held stretch containing sung element `k`, voiced start to voiced end.
pub(crate) fn held_span(e: &[BuiltElement], k: usize) -> (f64, f64) {
    let first = held_first(e, k);
    let last = (k..e.len()).take_while(|&i| i == k || holds_on(e, i - 1)).last().unwrap_or(k);
    let (first, last) = (&e[first], &e[last]);
    let start = first.element().head_sibilant_end().map_or(first.start_time(), |head| output_time(first, head));
    let end = match last.element().tail_sibilant_start() {
        Some(tail) => output_time(last, tail),
        None => last.start_time() + last.duration(),
    };
    (start, end)
}

/// Depth (0 to 1) of added vibrato at output time `t` in `span`: zero during the delay, then
/// raised-cosine fades in and out at the stretch's ends.
fn added_vibrato_depth(t: f64, span: (f64, f64)) -> f64 {
    let raised = |x: f64| 0.5 - 0.5 * (std::f64::consts::PI * x.clamp(0.0, 1.0)).cos();
    let fade_in = raised((t - span.0 - ADDED_VIBRATO_DELAY_S) / ADDED_VIBRATO_FADE_IN_S);
    fade_in * raised((span.1 - t) / ADDED_VIBRATO_FADE_OUT_S)
}

/// Adds `vibrato` to element `k` per grid point, if its held stretch reaches half depth. Runs in
/// output time from the stretch's start, or `after_approach` from where its pitch arrives.
fn add_vibrato(cents: &mut [f64], e: &[BuiltElement], k: usize, vibrato: Vibrato, after_approach: bool) {
    let el = &e[k];
    if !is_sung(el) {
        return;
    }
    let mut span = held_span(e, k);
    if after_approach {
        let first = &e[held_first(e, k)];
        if let Some(arrival) = first.element().arrival {
            span.0 = span.0.max(output_time(first, arrival));
        }
    }
    let onset = span.0 + ADDED_VIBRATO_DELAY_S;
    // Half the depth is reached half way up the fade in, and must be before the fade out.
    if span.1 - ADDED_VIBRATO_FADE_OUT_S < onset + 0.5 * ADDED_VIBRATO_FADE_IN_S {
        return;
    }
    for (j, c) in cents.iter_mut().enumerate() {
        let t = el.start_time() + el.time_map.inverse_at(j as f64 / GRID_RATE, Ends::Hold);
        let phase = std::f64::consts::TAU * vibrato.rate_hz * (t - onset);
        *c += vibrato.depth_cents * added_vibrato_depth(t, span) * phase.sin();
    }
}

/// Steps element `k` through `arpeggio` at the grid lines where its held stretch changes tone.
fn add_arpeggio(cents: &mut [f64], e: &[BuiltElement], k: usize, arpeggio: &ArpeggioPlan) {
    let el = &e[k];
    let Some(pitch) = el.pitch_center.filter(|_| is_sung(el)) else { return };
    let changes = arpeggio.changes(held_span(e, k));
    if changes.is_empty() {
        return;
    }
    // The distance of the tone after `passed` changes from the note, in cents.
    let tone = |passed: usize| {
        let steps = arpeggio.scale_steps[passed % arpeggio.scale_steps.len()];
        arpeggio.ladder.step_cents(pitch, steps)
    };
    let half_glide = 0.5 * ARPEGGIO_GLIDE_S;
    for (j, c) in cents.iter_mut().enumerate() {
        let t = el.start_time() + el.time_map.inverse_at(j as f64 / GRID_RATE, Ends::Hold);
        // The changes whose glide is over, and how far the next one's has come.
        let passed = changes.partition_point(|&line| line + half_glide <= t);
        let gliding = changes.get(passed).map_or(0.0, |&line| ((t - (line - half_glide)) / ARPEGGIO_GLIDE_S).max(0.0));
        let weight = 0.5 - 0.5 * (std::f64::consts::PI * gliding).cos();
        *c += tone(passed) + (tone(passed + 1) - tone(passed)) * weight;
    }
}

/// Scales the fast movement (vibrato) around the center by `modulation`, keeping fine detail.
fn scale_vibrato(cents: &mut [f64], pc: f64, modulation: f64) {
    let fast = smooth_one_pole(cents, VIBRATO_SMOOTHING, PoleEdge::Hold, Passes::ForwardBackward);
    for (c, &f) in cents.iter_mut().zip(&fast) {
        *c = (*c - f) + (pc + (f - pc) * modulation);
    }
}

/// Curve drift is measured on: tapered to the center at both ends, held at it when unvoiced.
fn drift_source(cents: &[f64], tonality: &[f64], pc: f64, note_len: i64, sr: f64) -> Vec<f64> {
    let n = cents.len();
    let mut slow = cents.to_vec();
    let taper_s = (0.5 * note_len as f64 / sr).min(DRIFT_TAPER_S);
    let taper_n = ((GRID_RATE * taper_s) as usize).min(n);
    // Taper: point `i` keeps `i / taper_n` of its distance from the centre.
    let taper_point = |(i, s): (usize, &mut f64)| {
        let w = i as f64 / taper_n as f64;
        *s = (1.0 - w) * pc + w * *s;
    };
    slow.iter_mut().take(taper_n).enumerate().for_each(taper_point);
    slow.iter_mut().rev().take(taper_n).enumerate().for_each(taper_point);
    for (s, &q) in slow.iter_mut().zip(tonality) {
        if q < VOICED_Q {
            *s = pc;
        }
    }
    slow
}

/// Scales the slow movement (drift) of `note`'s pitch around the center `pc` by `drift`, heavily
/// smoothed. Below [`DRIFT_COMPENSATION_BELOW`] the pitch-center change this makes is (partly)
/// undone.
fn scale_drift(cents: &mut [f64], note: &ModelElement, sr: f64, pc: f64, drift: f64) {
    let (tonality, envelope) = (&note.tonalities, &note.amplitude_envelope);
    let center = |cents: &[f64]| quick_pitch_center(sr, &periods_of_cents(sr, cents), envelope, tonality);
    let slow = drift_source(cents, tonality, pc, note.len, sr);
    let center_before = if drift < DRIFT_COMPENSATION_BELOW { center(cents) } else { None };
    let slow = smooth_one_pole(&slow, DRIFT_SMOOTHING, PoleEdge::Hold, Passes::ForwardBackward);
    for (c, &s) in cents.iter_mut().zip(&slow) {
        *c = (*c - s) + (pc + (s - pc) * drift);
    }
    let Some(before) = center_before else { return };
    let weight = if drift <= DRIFT_FULL_COMPENSATION {
        1.0f64
    } else {
        (DRIFT_COMPENSATION_BELOW - drift) / DRIFT_COMPENSATION_FADE
    };
    if let Some(after) = center(cents) {
        let d = weight * (after - before);
        for c in cents.iter_mut() {
            *c -= d;
        }
    }
}

/// Grid points of the transition at the end facing `side`: half of `shorter * transition` (none
/// if that is negative).
fn transition_count(el: &BuiltElement, side: Side, shorter: f64, transition: f64) -> usize {
    let span = shorter * transition;
    let source = match side {
        Side::Prev => el.time_map.at(span, Ends::Hold),
        Side::Next => el.element().len as f64 / el.sr() - el.time_map.at(el.duration() - span, Ends::Hold),
    };
    (source * GRID_RATE * 0.5) as usize
}

/// Adds half of `step_shift` over `count` points at the end facing `side`, raised-cosine from
/// the join.
fn blend_transition(cents: &mut [f64], side: Side, count: usize, step_shift: f64) {
    // The weight `points` away from the join.
    let weight = |points: usize| 0.5 + 0.5 * (PI * points as f64 / count as f64).cos();
    let n = cents.len();
    for j in 0..count {
        // The join is the element's first point, or the point after its last.
        let (point, from_join) = match side {
            Side::Prev => (j, j),
            Side::Next => (n - count + j, count - j),
        };
        cents[point] += 0.5 * step_shift * weight(from_join);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::channels::Channels;
    use crate::render::control::build_elements;
    use crate::render::model::RenderModel;
    use crate::render::retune::Expression;
    use crate::render::settings::NoteEdit;

    const SR: f64 = 44100.0;

    /// A note of `seconds` from source time 0, sung at 200-sample periods.
    fn sung_for(seconds: f64, pitch_center: Option<f64>) -> ModelElement {
        let n = (seconds * GRID_RATE) as usize;
        ModelElement {
            periods: vec![200.0; n],
            tonalities: vec![0.9; n],
            amplitude_envelope: vec![0.5; n],
            ..ModelElement::plain(0, (seconds * SR) as i64, pitch_center)
        }
    }

    /// The `k`-th one-second note, sung at 200-sample periods.
    fn note(k: i64, pitch_center: Option<f64>) -> ModelElement {
        ModelElement { start: k * SR as i64, ..sung_for(1.0, pitch_center) }
    }

    /// The `k`-th one-second note, silent.
    fn silence(k: i64) -> ModelElement {
        ModelElement { silent: true, ..note(k, None) }
    }

    fn model(elements: Vec<ModelElement>) -> RenderModel {
        RenderModel { sr: SR, elements, principal: Channels::zeros(1, 0), sibilants: Vec::new() }
    }

    /// Pitch curve (cents) of element `k` with each element shifted by `shifts`.
    fn shifted_curve(m: &RenderModel, shifts: &[f64], k: usize) -> Option<Vec<f64>> {
        let edits: Vec<NoteEdit> = shifts.iter().map(|&c| NoteEdit { pitch_cents: c, ..NoteEdit::default() }).collect();
        let curve = pitch_curve(&build_elements(m, &edits, None), k)?;
        Some(curve.iter().map(|&r| 1200.0 * r.log2()).collect())
    }

    /// Cents `vibrato` adds to each element of `m`, per grid point.
    fn added(m: &RenderModel, vibrato: Vibrato) -> Vec<Vec<f64>> {
        added_with(m, vibrato, &PitchShaping::default())
    }

    /// Cents `vibrato` adds to each element of `m` per grid point, under `shaping`.
    fn added_with(m: &RenderModel, vibrato: Vibrato, shaping: &PitchShaping) -> Vec<Vec<f64>> {
        use crate::render::timing::ToolPlacement;
        let n = m.elements.len();
        let plain = build_elements(m, &vec![NoteEdit::default(); n], None);
        let mut with = plain.clone();
        for el in &mut with {
            el.placement.tools = Some(ToolPlacement { vibrato: Some(vibrato), ..ToolPlacement::NONE });
        }
        let cents = |els: &[BuiltElement], k: usize| -> Vec<f64> {
            shaped_pitch_curve(els, k, shaping).unwrap().iter().map(|&r| 1200.0 * r.log2()).collect()
        };
        (0..n).map(|k| cents(&with, k).iter().zip(cents(&plain, k)).map(|(a, b)| a - b).collect()).collect()
    }

    #[test]
    fn added_vibrato_waits_for_the_pitch_to_arrive_when_the_approach_is_kept() {
        let vibrato = Vibrato { depth_cents: 50.0, rate_hz: 5.0 };
        let at = |seconds: f64| (seconds * GRID_RATE).round() as usize;
        // The pitch arrives 0.3 s in.
        let m = model(vec![ModelElement { arrival: Some((0.3 * SR) as i64), ..note(0, Some(6000.0)) }]);
        let after_arrival = PitchShaping { vibrato_after_arrival: true, ..PitchShaping::default() };
        let kept = added_with(&m, vibrato, &after_arrival).remove(0);
        assert!(kept[..at(0.5)].iter().all(|&c| c == 0.0), "none until the delay after the arrival");
        assert!(kept[at(0.8)..at(0.9)].iter().any(|&c| c.abs() > 10.0), "then it fades in");
        let from_voice = added(&m, vibrato).remove(0);
        assert!(from_voice[..at(0.2)].iter().all(|&c| c == 0.0));
        assert!(from_voice[at(0.3)..at(0.5)].iter().any(|&c| c.abs() > 1.0), "from the voice, it starts sooner");
    }

    #[test]
    fn added_vibrato_runs_through_a_held_stretch_and_starts_again_on_a_new_note() {
        let vibrato = Vibrato { depth_cents: 50.0, rate_hz: 5.0 };
        // The value of a vibrato that started `since` seconds ago at full depth.
        let full = |since: f64| 50.0 * (std::f64::consts::TAU * 5.0 * (since - ADDED_VIBRATO_DELAY_S)).sin();
        let at = |seconds: f64| (seconds * GRID_RATE).round() as usize;
        // Two notes at one pitch: one held stretch.
        let held = added(&model(vec![note(0, Some(6000.0)), note(1, Some(6030.0))]), vibrato);
        assert!(held[0][..at(0.2)].iter().all(|&c| c == 0.0), "none before the delay");
        let last = GRID_RATE as usize - 1;
        let time = |point: usize| point as f64 / GRID_RATE;
        for seconds in [0.45, 0.6, 0.95] {
            let (first, second) = (at(seconds), at(seconds - 0.4));
            assert!((held[0][first] - full(time(first))).abs() < 0.5, "full depth {seconds} s into the stretch");
            assert!((held[1][second] - full(1.0 + time(second))).abs() < 0.5, "and on through the second note");
        }
        assert!(held[1][last].abs() < 0.5, "faded out at the end of the stretch");
        assert!(held[0][last].abs() > 1.0, "not at the join inside it");
        let peak = held[0].iter().fold(0.0f64, |m, c| m.max(c.abs()));
        assert!((peak - 50.0).abs() < 0.5, "the depth asked for: {peak}");
        // A whole tone apart: two notes, each with its own delay and fade-out.
        let apart = added(&model(vec![note(0, Some(6000.0)), note(1, Some(6200.0))]), vibrato);
        for part in &apart {
            assert!(part[..at(0.2)].iter().all(|&c| c == 0.0) && part[last].abs() < 0.5);
            assert!((part[at(0.6)] - full(time(at(0.6)))).abs() < 0.5);
        }
        // A silence between them does the same, and gets no vibrato itself.
        let broken = added(&model(vec![note(0, Some(6000.0)), silence(1), note(2, Some(6000.0))]), vibrato);
        assert_eq!(broken[0], apart[0]);
        assert!(broken[1].iter().all(|&c| c == 0.0));
        // A note too short for the vibrato to reach half its depth before it fades out gets none.
        let brief = |seconds: f64| added(&model(vec![sung_for(seconds, Some(6000.0))]), vibrato).remove(0);
        assert!(brief(0.4).iter().all(|&c| c == 0.0), "0.4 s");
        assert!(brief(0.5).iter().any(|&c| c.abs() > 10.0), "0.5 s");
        // A sibilant between two notes of one pitch ends the stretch.
        let sibilant_tail =
            ModelElement { sibilance: crate::analysis::Sibilance::edges(None, Some(39_690)), ..note(0, Some(6000.0)) };
        let parted = added(&model(vec![sibilant_tail, note(1, Some(6000.0))]), vibrato);
        assert!(parted[0][at(0.9)..].iter().all(|&c| c.abs() < 0.5), "faded out by the sibilant, 0.9 s in");
        assert!(parted[1][..at(0.2)].iter().all(|&c| c == 0.0), "and delayed again after it");
    }

    /// An arpeggio up the triads of C major, with a line every `step` seconds from 0 to 10.
    fn c_major_arpeggio(step: f64) -> ArpeggioPlan {
        use crate::musical::PitchClass;
        use crate::render::settings::{ArpeggioPattern, ScaleClasses};
        let scale = ScaleClasses::new([0, 2, 4, 5, 7, 9, 11].map(PitchClass::wrapping).to_vec()).unwrap();
        ArpeggioPlan {
            lines: (0..=(10.0 / step) as usize).map(|i| i as f64 * step).collect(),
            ladder: ScaleLadder::new(&scale, 6000.0),
            scale_steps: ArpeggioPattern::Up.scale_steps(),
        }
    }

    #[test]
    fn a_held_stretch_changes_tone_at_the_grid_lines_well_inside_it() {
        let plan = c_major_arpeggio(0.25);
        assert_eq!(plan.changes((1.0, 2.0)), [1.25, 1.5, 1.75], "not the lines it starts and ends on");
        assert_eq!(plan.changes((0.9, 2.2)), [1.25, 1.5, 1.75, 2.0], "nor one 100 ms after its start");
        assert_eq!(plan.changes((0.875, 2.125)), [1.0, 1.25, 1.5, 1.75, 2.0], "half a step counts");
        assert_eq!(plan.changes((1.05, 1.45)), [1.25], "one change");
        assert_eq!(plan.changes((1.05, 1.3)), [0.0f64; 0], "too short to change");
        assert_eq!(plan.changes((1.2, 1.3)), [0.0f64; 0]);
        assert_eq!(plan.changes((20.0, 30.0)), [0.0f64; 0], "past the lines");
        assert_eq!(plan.changes((9.3, 30.0)), [9.5, 9.75, 10.0], "up to the last line");
        let one = ArpeggioPlan { lines: vec![1.0], ..c_major_arpeggio(0.25) };
        assert_eq!(one.changes((0.5, 1.5)), [1.0], "a single line has no step to measure by");
        let none = ArpeggioPlan { lines: Vec::new(), ..c_major_arpeggio(0.25) };
        assert_eq!(none.changes((0.0, 9.0)), [0.0f64; 0]);
    }

    #[test]
    fn the_arpeggio_steps_a_held_stretch_through_the_triad_on_its_note() {
        let plan = c_major_arpeggio(0.4);
        let stepped = |m: &RenderModel| -> Vec<Vec<f64>> {
            let els = build_elements(m, &vec![NoteEdit::default(); m.elements.len()], None);
            let cents = |arpeggio: Option<&ArpeggioPlan>, k: usize| -> Vec<f64> {
                shaped_pitch_curve(&els, k, &PitchShaping { arpeggio: arpeggio.cloned(), ..PitchShaping::default() })
                    .unwrap()
                    .iter()
                    .map(|&r| 1200.0 * r.log2())
                    .collect()
            };
            (0..els.len())
                .map(|k| cents(Some(&plan), k).iter().zip(cents(None, k)).map(|(a, b)| a - b).collect())
                .collect()
        };
        let at = |seconds: f64| (seconds * GRID_RATE).round() as usize;
        let near = |got: f64, want: f64| (got - want).abs() < 0.01;
        // Two notes on D4 are one stretch, changing at 0.4, 0.8, 1.2, 1.6 s through D, F, A.
        let held = stepped(&model(vec![note(0, Some(6200.0)), note(1, Some(6200.0))]));
        for (seconds, want) in [(0.2, 0.0), (0.6, 300.0), (0.95, 700.0)] {
            assert!(near(held[0][at(seconds)], want), "{seconds} s: {}", held[0][at(seconds)]);
        }
        for (seconds, want) in [(0.1, 700.0), (0.4, 0.0), (0.8, 300.0), (0.99, 300.0)] {
            assert!(near(held[1][at(seconds)], want), "{} s: {}", 1.0 + seconds, held[1][at(seconds)]);
        }
        // A change glides over 12 ms, half way at its line.
        let line = at(0.4);
        assert!(near(held[0][at(0.39)], 0.0) && near(held[0][at(0.41)], 300.0));
        assert!((held[0][line] - 150.0).abs() < 40.0, "at the line: {}", held[0][line]);
        assert!(held[0][line - 2..=line + 2].windows(2).all(|w| w[0] <= w[1]), "rising through it");
        // On E4 the third is minor and on C4 major: each element steps from its own pitch center.
        let e = stepped(&model(vec![note(0, Some(6400.0))]));
        let c = stepped(&model(vec![note(0, Some(6000.0))]));
        assert!(near(e[0][at(0.6)], 300.0) && near(c[0][at(0.6)], 400.0));
        // A silence, and a note too short for a change, are left alone.
        let apart = stepped(&model(vec![note(0, Some(6200.0)), silence(1)]));
        assert!(apart[1].iter().all(|&v| v == 0.0));
        assert!(stepped(&model(vec![sung_for(0.3, Some(6200.0))]))[0].iter().all(|&v| v == 0.0));
    }

    /// A one-second note from second `k`, sung along `cents` per grid point.
    fn sung_along(k: i64, center: f64, cents: impl Fn(usize) -> f64) -> ModelElement {
        let n = GRID_RATE as usize;
        ModelElement {
            periods: periods_of_cents(SR, &(0..n).map(cents).collect::<Vec<f64>>()),
            ..note(k, Some(center))
        }
    }

    /// Retuned pitch (absolute cents) of each element of `m` per grid point.
    fn retuned(m: &RenderModel, plan: &RetunePlan) -> Vec<Vec<f64>> {
        let els = build_elements(m, &vec![NoteEdit::default(); m.elements.len()], None);
        let shaping = PitchShaping { retune: Some(plan.clone()), ..PitchShaping::default() };
        (0..els.len())
            .map(|k| {
                let source = cents_of_period(SR, &els[k].element().periods);
                let ratio = shaped_pitch_curve(&els, k, &shaping).unwrap();
                source.iter().zip(ratio).map(|(s, r)| s + 1200.0 * r.log2()).collect()
            })
            .collect()
    }

    #[test]
    fn retuning_carries_a_kept_scoop_into_the_corrected_note() {
        let n = GRID_RATE as usize;
        let arrive = (0.1 * GRID_RATE) as usize;
        // A 100 ms scoop from 200 cents under C4, then the note held 20 cents sharp.
        let scoop = |j: usize| if j < arrive { 5800.0 + 220.0 * j as f64 / arrive as f64 } else { 6020.0 };
        let sung = ModelElement { arrival: Some((0.1 * SR) as i64), ..sung_along(0, 6020.0, scoop) };
        let m = model(vec![sung]);
        let plan = |keep_approach| RetunePlan {
            expression: Expression::default(),
            ladder: ScaleLadder::chromatic(6000.0),
            time_s: 0.0,
            keep_approach,
        };
        let kept = retuned(&m, &plan(true)).remove(0);
        for (j, &c) in kept[..arrive].iter().enumerate() {
            assert!((c - (scoop(j) - 20.0)).abs() < 0.5, "the scoop keeps its shape: {j}: {c}");
        }
        assert!(kept[arrive..n].iter().all(|&c| (c - 6000.0).abs() < 0.5), "and the note is on C4");
        // Corrected, the scoop climbs in semitone steps.
        let corrected = retuned(&m, &plan(false)).remove(0);
        assert!(corrected.iter().all(|&c| (c - 100.0 * (c / 100.0).round()).abs() < 0.5));
        assert!((corrected[arrive / 4] - 5900.0).abs() < 0.5, "{}", corrected[arrive / 4]);
    }

    #[test]
    fn retuning_at_once_puts_every_voiced_point_on_a_scale_tone() {
        use crate::musical::PitchClass;
        use crate::render::settings::ScaleClasses;
        let n = GRID_RATE as usize;
        // A glide from C4 to F4 over a second.
        let glide = |j: usize| 6000.0 + 500.0 * j as f64 / (n - 1) as f64;
        let m = model(vec![sung_along(0, 6250.0, glide)]);
        let levels = |plan: &RetunePlan| {
            let mut tones: Vec<i32> = retuned(&m, plan)[0].iter().map(|c| c.round() as i32).collect();
            tones.dedup();
            tones
        };
        // Every semitone on the way, in order, and nothing between them.
        let chromatic = RetunePlan {
            expression: Expression::default(),
            ladder: ScaleLadder::chromatic(6000.0),
            time_s: 0.0,
            keep_approach: false,
        };
        assert_eq!(levels(&chromatic), [6000, 6100, 6200, 6300, 6400, 6500]);
        let exact = retuned(&m, &chromatic);
        assert!(exact[0].iter().all(|c| (c - (c / 100.0).round() * 100.0).abs() < 0.01), "on the tones");
        // In C major: C, D, E, F. And on a grid 30 cents sharp, that grid's tones.
        let scale = ScaleClasses::new([0, 2, 4, 5, 7, 9, 11].map(PitchClass::wrapping).to_vec()).unwrap();
        let c_major = RetunePlan {
            expression: Expression::default(),
            ladder: ScaleLadder::new(&scale, 6000.0),
            time_s: 0.0,
            keep_approach: false,
        };
        assert_eq!(levels(&c_major), [6000, 6200, 6400, 6500]);
        let sharp = RetunePlan {
            expression: Expression::default(),
            ladder: ScaleLadder::chromatic(6030.0),
            time_s: 0.0,
            keep_approach: false,
        };
        assert_eq!(levels(&sharp), [6030, 6130, 6230, 6330, 6430, 6530]);
        // Unvoiced points keep the last voiced correction; an unsung element is left alone.
        let mut breathy = sung_along(0, 6250.0, glide);
        breathy.tonalities[n / 2..].fill(0.0);
        let half = retuned(&model(vec![breathy]), &chromatic).remove(0);
        let held = half[n / 2 - 1] - glide(n / 2 - 1);
        assert!(half[n / 2..].iter().enumerate().all(|(i, c)| (c - glide(n / 2 + i) - held).abs() < 0.01));
        let unsung = ModelElement { sibilance: crate::analysis::Sibilance::Whole, ..sung_along(0, 6250.0, glide) };
        let left = retuned(&model(vec![unsung]), &chromatic).remove(0);
        assert!(left.iter().enumerate().all(|(j, c)| (c - glide(j)).abs() < 0.01));
    }

    #[test]
    fn retune_confidence_eases_out_without_steering_the_next_pitch() {
        // A3 30 ct sharp, then an unreliable estimate of A# and a return 55 ct above A.
        // Switching target on the unreliable estimate would strand us on the upper note.
        let mut note = sung_along(0, 5730.0, |j| match j {
            0..150 => 5730.0,
            150..250 => 5825.0,
            _ => 5755.0,
        });
        note.tonalities[50..100].fill(0.59);
        note.tonalities[150..250].fill(0.33);
        note.tonalities[350..].fill(0.0);
        let m = model(vec![note]);
        let run = |strength| {
            let plan = RetunePlan {
                expression: Expression::from_tools(&crate::settings::ToolSettings {
                    retune_confidence: Some(strength),
                    ..Default::default()
                }),
                ladder: ScaleLadder::chromatic(6000.0),
                time_s: 0.0,
                keep_approach: false,
            };
            retuned(&m, &plan).remove(0)
        };
        let full = run(100.0);
        for (j, expected) in [(20, 5700.0), (75, 5715.0), (200, 5825.0), (300, 5700.0), (400, 5755.0)] {
            assert!((full[j] - expected).abs() < 0.1, "point {j}: {} vs {expected}", full[j]);
        }
        assert!(full[40..60].windows(2).all(|p| (p[1] - p[0]).abs() < 4.0), "confidence fades");
        assert!((run(50.0)[75] - 5707.5).abs() < 0.1);
        assert!((run(0.0)[200] - 5800.0).abs() < 0.1);
    }

    #[test]
    fn retuning_in_time_follows_the_pitch_and_carries_on_through_joined_notes() {
        let plan = |time_s: f64| RetunePlan {
            expression: Expression::default(),
            ladder: ScaleLadder::chromatic(6000.0),
            time_s,
            keep_approach: false,
        };
        let at = |seconds: f64| (seconds * GRID_RATE).round() as usize;
        // A note 30 cents sharp starts corrected and stays on its tone.
        let sharp = sung_along(0, 6030.0, |_| 6030.0);
        let steady = retuned(&model(vec![sharp.clone()]), &plan(0.1)).remove(0);
        assert!(steady.iter().all(|c| (c - 6000.0).abs() < 0.01));
        // Joined note 20 cents flat: correction starts at -30, settles on +20; 63 % after one time.
        let flat = sung_along(1, 6180.0, |_| 6180.0);
        let joined = retuned(&model(vec![sharp.clone(), flat.clone()]), &plan(0.1));
        let offs = |seconds: f64| joined[1][at(seconds)] - 6180.0;
        assert!((offs(0.0) - -30.0).abs() < 1.5, "at the join: {}", offs(0.0));
        let one_time = -30.0 + 50.0 * (1.0 - (-1.0f64).exp());
        assert!((offs(0.1) - one_time).abs() < 1.0, "after one time: {} vs {one_time}", offs(0.1));
        assert!((offs(0.6) - 20.0).abs() < 0.5, "settled: {}", offs(0.6));
        // After a silence it starts corrected, and at once it always does.
        let apart = retuned(&model(vec![sharp.clone(), silence(1), sung_along(2, 6180.0, |_| 6180.0)]), &plan(0.1));
        assert!(apart[2].iter().all(|c| (c - 6200.0).abs() < 0.01));
        let at_once = retuned(&model(vec![sharp, flat]), &plan(0.0));
        assert!(at_once[1].iter().all(|c| (c - 6200.0).abs() < 0.01));
        // 15-cent, 6 Hz vibrato around 30 cents sharp (C4 throughout):
        // passes at 0.2 s, gone at once.
        let vibrato = |j: usize| 6030.0 + 15.0 * (std::f64::consts::TAU * 6.0 * j as f64 / GRID_RATE).sin();
        let m = model(vec![sung_along(0, 6030.0, vibrato)]);
        let swing = |cents: &[f64]| {
            let late = &cents[at(0.5)..];
            let mean = late.iter().sum::<f64>() / late.len() as f64;
            (mean, late.iter().fold(0.0f64, |m, c| m.max((c - mean).abs())))
        };
        let (mean, depth) = swing(&retuned(&m, &plan(0.2))[0]);
        assert!((mean - 6000.0).abs() < 2.0 && (13.5..=15.5).contains(&depth), "mean {mean}, depth {depth}");
        let (mean, depth) = swing(&retuned(&m, &plan(0.0))[0]);
        assert!((mean - 6000.0).abs() < 0.01 && depth < 0.01, "mean {mean}, depth {depth}");
    }

    #[test]
    fn a_neighbor_without_pitch_leaves_no_step_to_smooth() {
        let curve = |m: &RenderModel, k: usize| shifted_curve(m, &[100.0, 0.0][..m.elements.len()], k).unwrap();
        let alone = curve(&model(vec![note(0, Some(6000.0))]), 0);
        let after_unpitched = model(vec![note(0, Some(6000.0)), note(1, None)]);
        assert_eq!(curve(&after_unpitched, 0), alone);
        let after_pitched = model(vec![note(0, Some(6000.0)), note(1, Some(6000.0))]);
        assert_ne!(curve(&after_pitched, 0), alone, "the step to a pitched neighbor is smoothed");
    }

    #[test]
    fn an_element_without_pitch_follows_its_neighbors_shift() {
        // Within rounding, and within a cent for the grid points that only come near a midpoint.
        let near = |got: f64, want: f64| (got - want).abs() < 0.05;
        let close = |got: f64, want: f64| (got - want).abs() < 1.0;
        let between = model(vec![note(0, Some(6000.0)), silence(1), note(2, Some(5000.0))]);
        let unedited = pitch_curve(&build_elements(&between, &[NoteEdit::default(); 3], None), 1).unwrap();
        assert!(unedited.iter().all(|&r| r == 1.0));
        let alike = shifted_curve(&between, &[300.0, 0.0, 300.0], 1).unwrap();
        assert!(alike.iter().all(|&c| near(c, 300.0)), "{alike:?}");
        // Between notes shifted differently, it moves from one shift to the other over its span.
        let moving = shifted_curve(&between, &[200.0, 0.0, -100.0], 1).unwrap();
        let n = moving.len();
        assert!(near(moving[0], 200.0) && close(moving[n / 2], 50.0) && close(moving[n - 1], -100.0), "{moving:?}");
        assert!(moving.windows(2).all(|w| w[1] <= w[0]), "monotonic");
        // A run of elements without pitch moves over the whole run, and a pitch edit of one of
        // them changes nothing.
        let run = model(vec![note(0, Some(6000.0)), silence(1), note(2, None), note(3, Some(6000.0))]);
        let shifts = [200.0, 0.0, 700.0, 0.0];
        let (first, second) = (shifted_curve(&run, &shifts, 1).unwrap(), shifted_curve(&run, &shifts, 2).unwrap());
        assert!(near(first[0], 200.0) && close(first[n - 1], 100.0) && close(second[0], 100.0), "{first:?} {second:?}");
        // At the start or end of the file, it takes the shift of its only neighbor.
        let first = model(vec![silence(0), note(1, Some(6000.0))]);
        assert!(shifted_curve(&first, &[0.0, -500.0], 0).unwrap().iter().all(|&c| near(c, -500.0)));
        let last = model(vec![note(0, Some(6000.0)), silence(1)]);
        assert!(shifted_curve(&last, &[400.0, 0.0], 1).unwrap().iter().all(|&c| near(c, 400.0)));
        // With no pitch anywhere, there is no shift to follow.
        assert_eq!(shifted_curve(&model(vec![silence(0), note(1, None)]), &[100.0, 100.0], 0), None);
        // Nor beyond the largest shift a pitched note can get (a ratio of 1000, not infinity).
        for shift in [1e6, -1e6] {
            let followed = shifted_curve(&last, &[shift, 0.0], 1).unwrap();
            let want = MAX_SHIFT_CENTS.copysign(shift);
            assert!(followed.iter().all(|&c| (c - want).abs() < 0.1), "{shift}: {followed:?}");
        }
    }

    #[test]
    fn constants_match_their_derivations() {
        let cents_of_hz = |hz: f64| cents_of_period(hz, &[1.0])[0];
        assert!((cents_of_hz(17.0) - MIN_CENTS).abs() < 0.01, "{} vs {MIN_CENTS}", cents_of_hz(17.0));
        assert!((cents_of_hz(17000.0) - MAX_CENTS).abs() < 0.01, "{} vs {MAX_CENTS}", cents_of_hz(17000.0));
        assert!((MIDI0_HZ - 440.0 / 2.0f64.powf(69.0 / 12.0)).abs() < 1e-5);
        assert!((OCTAVES_PER_CENT * 1200.0 - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn a_transition_is_a_raised_cosine_from_its_join_at_either_end() {
        let mut worst = 0.0f64;
        for count in [1, 2, 7, 64, 441, 2000] {
            let blended = |side: Side| {
                let mut cents = vec![0.0f64; count + 3];
                blend_transition(&mut cents, side, count, 2.0);
                cents
            };
            let (prev, next) = (blended(Side::Prev), blended(Side::Next));
            assert_eq!(prev[0], 1.0, "{count}: half the step at the join");
            assert!(prev[count..].iter().chain(&next[..3]).all(|&c| c == 0.0), "{count}: none beyond the transition");
            for j in 1..count {
                // Mirror images: `j` points from the join at either end.
                assert_eq!(prev[j], next[count + 3 - j], "{count}: point {j}");
                assert!(prev[j] < prev[j - 1] || prev[j] == 0.0, "{count}: falls away from the join");
                let phase_shifted_sine =
                    (std::f64::consts::FRAC_PI_2 + j as f64 * (PI / count as f64)).sin() * 0.5 + 0.5;
                worst = worst.max((prev[j] - phase_shifted_sine).abs());
            }
        }
        assert!(worst < 1e-6, "{worst:e}");
    }

    #[test]
    fn periods_of_cents_inverts_cents_of_period() {
        let periods = [20.0, 100.0, 441.0, 2000.0];
        for (back, p) in periods_of_cents(44100.0, &cents_of_period(44100.0, &periods)).iter().zip(periods) {
            assert!((back - p).abs() <= p * 1e-5, "{back} vs {p}");
        }
    }
}
