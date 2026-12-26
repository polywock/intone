//! Pitch correction within detected notes. A voice remembers the previous
//! correction and how long the current note has been sung across element joins.

use super::{holds_on, is_sung, moved_cents, output_time};
use crate::analysis::vibrato::vibrato_strength;
use crate::dsp::{FirEdge, GRID_RATE, VOICED_Q, smooth_hann};
use crate::render::control::BuiltElement;
use crate::render::point_curve::Ends;
use crate::render::retune::{Expression, Target, smooth};
use crate::render::scale::ScaleLadder;

/// Chooses a scale tone and smooths the correction at each voiced point.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RetunePlan {
    pub(crate) ladder: ScaleLadder,
    /// Time (s) the correction takes to follow the pitch; 0 corrects at once.
    pub(crate) time_s: f64,
    /// The scoop before a note's pitch arrives keeps its shape: it takes the note's correction.
    pub(crate) keep_approach: bool,
    pub(in crate::render) expression: Expression,
}

#[derive(Default)]
pub(super) struct RetuneState {
    correction: Option<f64>,
    held_from: f64,
}

impl RetuneState {
    pub(super) fn retune(&mut self, cents: &mut [f64], e: &[BuiltElement], k: usize, plan: &RetunePlan) {
        let el = &e[k];
        if !is_sung(el) {
            return;
        }
        if plan.expression.original() {
            retune_element(cents, el, plan, classic_before(e, k, plan), 0.0);
            return;
        }
        if k == 0 || !el.joined_prev || !is_sung(&e[k - 1]) {
            self.correction = None;
        }
        if k == 0 || !holds_on(e, k - 1) {
            let note = el.element();
            let offset = note.arrival.or(note.voice_onset).or(note.head_sibilant_end()).unwrap_or(0);
            self.held_from = output_time(el, offset);
        }
        let held_s = el.start_time() - self.held_from;
        let start = self.correction.filter(|_| plan.expression.time_s(plan.time_s, held_s) > 0.0);
        self.correction = Some(retune_element(cents, el, plan, start, held_s));
    }
}

/// Match the original renderer's finite history exactly. It starts afresh five time
/// constants back, at the start of the element containing that point.
fn classic_before(e: &[BuiltElement], k: usize, plan: &RetunePlan) -> Option<f64> {
    let mut remaining = 5.0 * plan.time_s;
    let mut first = k;
    while first > 0 && remaining > 0.0 && e[first].joined_prev && is_sung(&e[first - 1]) {
        first -= 1;
        remaining -= e[first].duration();
    }
    let mut correction = None;
    for i in first..k {
        let mut cents = moved_cents(e, i)?;
        correction = Some(retune_element(&mut cents, &e[i], plan, correction, 0.0));
    }
    correction
}

/// Separate periodic movement from the trend without smoothing a slide or an isolated bend.
/// A symmetric window spans about two cycles of a typical vibrato. Blend the residual in
/// across the analysis detector's onset of periodicity to avoid switching it abruptly.
fn natural_vibrato(cents: &[f64]) -> Vec<f64> {
    let strength = vibrato_strength(cents, GRID_RATE);
    if !strength.iter().any(|&s| s > 0.05) {
        return vec![0.0; cents.len()];
    }
    let trend = smooth_hann(cents, 0.22 * GRID_RATE, FirEdge::Hold);
    cents
        .iter()
        .zip(trend)
        .zip(strength)
        .map(|((&c, mean), s)| (c - mean) * ((s - 0.05) / 0.10).clamp(0.0, 1.0))
        .collect()
}

/// Retunes sung element `el` from correction `start` (none: corrected); returns the end correction.
/// When the plan keeps the approach, the points before the pitch arrives move from `start` to the
/// note's own correction, so a scoop keeps its shape and lands on the corrected note.
fn retune_element(cents: &mut [f64], el: &BuiltElement, plan: &RetunePlan, start: Option<f64>, held_s: f64) -> f64 {
    let tonality = &el.element().tonalities;
    // Fade over short drops in confidence, including into and out of wholly unvoiced
    // gaps. Apply the weight to the correction, never to the amplitude of the voice.
    let weights = if plan.expression.confidence > 0.0 {
        let raw: Vec<_> = tonality.iter().map(|&q| plan.expression.weight(q)).collect();
        smooth_hann(&raw, 0.012 * GRID_RATE, FirEdge::Hold)
    } else {
        Vec::new()
    };
    let mut target = Target::new(&plan.ladder, el.pitch_center.expect("a sung note has a pitch"));
    let vibrato = if plan.expression.needs_vibrato() { natural_vibrato(cents) } else { Vec::new() };
    let wanted = |c: f64| plan.expression.correction(&plan.ladder, plan.ladder.nearest_cents(c), c);
    let time_of = |j: usize| el.time_map.inverse_at(j as f64 / GRID_RATE, Ends::Hold);
    // The approach's end (source s) and the note's correction there.
    let approach = el
        .element()
        .arrival
        .filter(|&a| plan.keep_approach && a > 0)
        .zip(el.pitch_center)
        .map(|(arrival, center)| (arrival as f64 / el.sr(), wanted(center)));
    let mut correction = start;
    let mut last_time = time_of(0);
    for (j, c) in cents.iter_mut().enumerate() {
        let time = time_of(j);
        if let Some((end, note)) = approach
            && (j as f64 / GRID_RATE) < end
        {
            let from = start.unwrap_or(note);
            correction = Some(from + (note - from) * (j as f64 / GRID_RATE / end));
        } else if tonality.get(j).is_none_or(|&q| q >= VOICED_Q && plan.expression.weight(q) > 0.0) {
            let motion = vibrato.get(j).copied().unwrap_or(0.0);
            if plan.expression.note_aware() {
                target.follow(&plan.ladder, *c - motion);
            }
            let wanted = plan.expression.desired(&plan.ladder, &target, *c, motion);
            let time_s = plan.expression.time_s(plan.time_s, held_s + time);
            correction = Some(smooth(correction, wanted, time - last_time, time_s));
        }
        last_time = time;
        *c += correction.unwrap_or(0.0) * weights.get(j).copied().unwrap_or(1.0);
    }
    correction.unwrap_or(0.0)
}
