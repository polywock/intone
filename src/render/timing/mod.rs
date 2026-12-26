//! Element timeline: where each note sits in output time, and the Bezier time map from output to
//! source time. Placement fields change only through the operations that rebuild the maps
//! ([`ElementTimeline::retune`], [`ElementTimeline::speed_up_attacks`], [`ElementTimeline::warp`]).
//! [`ElementPlacement`] is what the renderer receives.

use super::bezier::{BezierPoint, Handle};
use super::curves::{AMPLITUDE_TRANSITION, PITCH_TRANSITION};
use super::model::{ModelElement, RenderModel};
use super::settings::{NoteEdit, Vibrato};
use crate::error::{Error, Result};

/// Minimum gap (s) from the attack end to the end-sibilant knot, or the source's gap if shorter.
const END_SIBILANT_MIN_GAP_S: f64 = 0.01;

/// Shortest element (s): shifts that would go below it are skipped, and starts stay this far apart.
const MIN_ELEMENT_S: f64 = 0.03;
/// Predecessors that a slope change rebuilds, at most.
const MAX_PROPAGATION: u32 = 64;
/// Handle length as a fraction of the segment it shapes.
const HANDLE_FRACTION: f64 = 1.0 / 3.0;
/// Handle length (seconds) outside the first and last knot.
const END_HANDLE_S: f64 = 0.02;
/// Bounds of the pitch ratio that scales the attack.
const PITCH_FACTOR_MIN: f64 = 0.25;
const PITCH_FACTOR_MAX: f64 = 4.0;
/// The attack keeps at most this much (seconds) of the source after it.
const ATTACK_TAIL_S: f64 = 0.02;
/// Gap (s) below which a compressed element's knots blend to uniform stretch (fully at
/// [`BLEND_FULL_S`]).
const BLEND_INNER_S: f64 = 0.3;
const BLEND_FULL_S: f64 = 0.1;
const BLEND_RANGE_S: f64 = BLEND_INNER_S - BLEND_FULL_S;

/// What the detected note fixes about an element (seconds); edits and tools never change it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SourceSpan {
    pub(super) start: f64,
    pub(super) duration: f64,
    /// The attack duration, if it is positive.
    pub(super) attack_end: Option<f64>,
    /// The anchor, from `start`.
    pub(super) anchor: f64,
    /// Where the voice starts, from `start`, if the note is sung.
    pub(super) voice_onset: Option<f64>,
    /// The note has a start sibilant and is not wholly sibilant.
    has_start_sibilant: bool,
    /// Where the end sibilant starts, from `start` (not for a wholly sibilant note).
    end_sibilant: Option<f64>,
    pub(super) wholly_sibilant: bool,
    /// Pitch center in absolute cents, if the note has a pitch.
    pub(super) pitch_center: Option<f64>,
    /// Where the note stops sounding, from `start`.
    sound_end: f64,
}

impl SourceSpan {
    /// The anchor's output time before any edit.
    pub(super) fn anchor_time(&self) -> f64 {
        self.start + self.anchor
    }

    /// How far (s) the voice starts after the anchor: zero when it starts with it, earlier, or
    /// never.
    pub(super) fn voice_lead(&self) -> f64 {
        self.voice_onset.map_or(0.0, |v| (v - self.anchor).max(0.0))
    }
}

/// One element of the timeline; times in seconds, the placement fields counted from `start_time`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ElementTiming {
    source: SourceSpan,
    start_time: f64,
    duration: f64,
    anchor: f64,
    /// Output time per source time over the attack.
    attack_slope: f64,
    /// Divides the attack length (the attack-speed tool).
    attack_slope_factor: f64,
    /// The time map's knots: output time `x` to source time `y`.
    points: Vec<BezierPoint>,
    joins_next: bool,
    /// Output length of the silence after the element's sound, once an edit moved either end of it:
    /// the sound and the silence are then stretched apart.
    rest: Option<f64>,
    /// Pitch center in absolute cents; `None` when the source has none.
    pitch_center: Option<f64>,
    modulation: f64,
    pub(super) formant_cents: f64,
    /// Amplitude transition into the next element, a fraction of each element.
    pub(super) amplitude_transition: f64,
    /// Pitch and formant transition length into the next element, as a fraction of the shorter.
    pub(super) pitch_transition: f64,
    pub(super) drift: f64,
    pub(super) amplitude: f64,
    /// Fade times set by the fade tools, in output time.
    pub(super) fade_in_end: Option<f64>,
    pub(super) fade_out_start: Option<f64>,
    pub(super) sibilant_balance: f64,
    /// The gains of the sibilant head and tail (de-essing).
    pub(super) sibilant_gains: SibilantGains,
    /// Vibrato, where the element is in a held stretch.
    pub(super) vibrato: Option<Vibrato>,
}

/// How a rebuild that changes the attack slope places the element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartPolicy {
    /// Keep the start time.
    Fixed,
    /// Move the start to keep the anchor's output time, unless the element gets too short.
    KeepAnchorTime,
}

/// A time-map knot before its handles are set: `x` output time, `y` source time, and the slope.
#[derive(Clone, Copy, Debug)]
struct Knot {
    x: f64,
    y: f64,
    slope: f64,
}

/// What rebuilding one element's time map did.
#[derive(Clone, Copy, Debug)]
struct Rebuilt {
    /// How far the start moved (seconds).
    start_shift: f64,
    /// The attack slope the map ended up with.
    slope: f64,
}

impl ElementTiming {
    fn new(e: &ModelElement, sr: f64) -> ElementTiming {
        let start = e.start as f64 / sr;
        let duration = e.len as f64 / sr;
        let anchor = e.anchor / sr;
        let wholly_sibilant = e.wholly_sibilant();
        // A note without an attack end takes its anchor.
        let attack_end = e.attack_end.unwrap_or(e.anchor);
        let source = SourceSpan {
            start,
            duration,
            attack_end: (attack_end > 0.0).then_some(attack_end / sr),
            anchor,
            voice_onset: e.voice_onset.map(|v| v as f64 / sr),
            has_start_sibilant: e.head_sibilant_end().is_some() && !wholly_sibilant,
            end_sibilant: e.tail_sibilant_start().filter(|_| !wholly_sibilant).map(|t| t as f64 / sr),
            wholly_sibilant,
            pitch_center: e.pitch_center,
            sound_end: e.sound_end as f64 / sr,
        };
        ElementTiming {
            start_time: start,
            duration,
            anchor,
            attack_slope: 1.0,
            attack_slope_factor: 1.0,
            points: Vec::new(),
            joins_next: true,
            rest: None,
            pitch_center: source.pitch_center,
            modulation: 1.0,
            formant_cents: 0.0,
            amplitude_transition: AMPLITUDE_TRANSITION,
            pitch_transition: PITCH_TRANSITION,
            drift: 1.0,
            amplitude: 1.0,
            fade_in_end: None,
            fade_out_start: None,
            sibilant_balance: 0.0,
            sibilant_gains: SibilantGains::UNITY,
            vibrato: None,
            source,
        }
    }

    pub(super) fn source(&self) -> &SourceSpan {
        &self.source
    }

    /// The output time of the element's start.
    pub(super) fn start_time(&self) -> f64 {
        self.start_time
    }

    pub(super) fn duration(&self) -> f64 {
        self.duration
    }

    /// The output time of the element's anchor.
    pub(super) fn anchor_time(&self) -> f64 {
        self.start_time + self.anchor
    }

    /// The output time of the element's end.
    pub(super) fn end_time(&self) -> f64 {
        self.start_time + self.duration
    }

    /// Pitch center in absolute cents; `None` when the source has none.
    pub(super) fn pitch_center(&self) -> Option<f64> {
        self.pitch_center
    }

    /// The element is sung: it has a pitch, and is not wholly sibilant.
    pub(super) fn is_sung(&self) -> bool {
        self.pitch_center.is_some() && !self.source.wholly_sibilant
    }

    /// Where the part that is stretched as one ends, in output and source time from the start: the
    /// sound, where an edit parted it from the silence after it, or else the whole element.
    fn body_end(&self) -> (f64, f64) {
        match self.rest {
            Some(rest) if self.duration - rest > 0.0 => (self.duration - rest, self.source.sound_end),
            _ => (self.duration, self.source.duration),
        }
    }

    /// Output over source duration.
    fn stretch(&self) -> f64 {
        let (output, source) = self.body_end();
        output / source
    }

    /// The source-to-target pitch ratio, `2^((source - target) / 1200)`; 1 for a note without
    /// pitch.
    fn pitch_ratio(&self) -> f64 {
        let (Some(source), Some(target)) = (self.source.pitch_center, self.pitch_center) else { return 1.0 };
        ((source - target) / 1200.0).exp2()
    }

    /// The pitch shift from the source, in cents; 0 for a note without pitch.
    fn pitch_shift(&self) -> f64 {
        self.pitch_center.zip(self.source.pitch_center).map_or(0.0, |(target, source)| target - source)
    }

    /// Rebuilds the time map for attack slope `slope`, moving the start as `policy` says.
    fn rebuild_time_map(&mut self, slope: f64, next_slope: f64, policy: StartPolicy) -> Rebuilt {
        let mut start_shift = 0.0;
        let mut knots = vec![Knot { x: 0.0, y: 0.0, slope }];
        let mut attack_x = 0.0;
        if let Some(attack_end) = self.source.attack_end {
            let new_anchor = self.source.anchor / slope;
            if slope != self.attack_slope && policy == StartPolicy::KeepAnchorTime {
                let shift = self.anchor - new_anchor;
                if self.duration - shift >= MIN_ELEMENT_S {
                    self.start_time += shift;
                    self.duration -= shift;
                    start_shift = shift;
                }
            }
            self.anchor = new_anchor;
            attack_x = attack_end / slope;
            knots.push(Knot { x: attack_x, y: attack_end, slope });
        }
        let end_knot = self.end_sibilant_knot(attack_x);
        if let Some(k) = end_knot {
            knots.push(k);
        }
        knots.push(Knot { x: self.duration, y: self.source.duration, slope: next_slope });
        self.blend_compressed(&mut knots, attack_x, end_knot);
        let (body_x, body_y) = self.body_end();
        if body_x < self.duration && body_y < self.source.duration {
            knots.insert(knots.len() - 1, Knot { x: body_x, y: body_y, slope: 1.0 });
        }
        if knots.windows(2).any(|w| w[1].x <= w[0].x || w[1].y <= w[0].y) {
            // Not increasing in both times: fall back to a straight map.
            self.points = vec![BezierPoint::corner(0.0, 0.0), BezierPoint::corner(self.duration, self.source.duration)];
            return Rebuilt { start_shift, slope: self.source.duration / self.duration };
        }
        self.points = bezier_points(&knots);
        Rebuilt { start_shift, slope }
    }

    /// Knot at the end sibilant's start, at least [`END_SIBILANT_MIN_GAP_S`] after the attack, if
    /// inside the element.
    fn end_sibilant_knot(&self, attack_x: f64) -> Option<Knot> {
        let (body_x, body_y) = self.body_end();
        let end_sibilant = self.source.end_sibilant.filter(|&t| t < body_y)?;
        let source_gap = end_sibilant - self.source.attack_end.unwrap_or(0.0);
        let gap_end = attack_x + END_SIBILANT_MIN_GAP_S.min(source_gap);
        let source_end = body_x - (body_y - end_sibilant);
        let x = if source_end < gap_end { gap_end } else { source_end };
        (x < body_x).then_some(Knot { x, y: end_sibilant, slope: 1.0 })
    }

    /// Blends the attack and end-sibilant knots of a short compressed element to a uniform stretch.
    /// `knots` runs from the origin to the element end, with the attack knot second and `end_knot`
    /// second to last.
    fn blend_compressed(&mut self, knots: &mut [Knot], attack_x: f64, end_knot: Option<Knot>) {
        let inner_end = end_knot.map_or(self.body_end().0, |k| k.x);
        let stretch = self.stretch();
        if !(self.source.duration > f64::MIN_POSITIVE
            && stretch < 1.0
            && (inner_end - attack_x) < BLEND_INNER_S
            && !self.source.wholly_sibilant)
        {
            return;
        }
        let w = ((inner_end - attack_x - BLEND_FULL_S) / BLEND_RANGE_S).max(0.0);
        if let Some(attack_end) = self.source.attack_end
            && self.source.has_start_sibilant
        {
            let x = attack_end * stretch * (1.0 - w) + w * attack_x;
            knots[1].x = x;
            knots[1].slope = (knots[1].y - knots[0].y) / (x - knots[0].x);
            self.anchor = x;
        }
        if let Some(end) = end_knot {
            let j = knots.len() - 2;
            let x = end.y * stretch * (1.0 - w) + w * knots[j].x;
            knots[j].x = x;
            let (body_x, body_y) = self.body_end();
            knots[j].slope = (body_y - knots[j].y) / (body_x - x);
        }
    }

    fn placement(&self, tools: Option<ToolPlacement>) -> ElementPlacement {
        ElementPlacement {
            start_time: self.start_time,
            duration: self.duration,
            points: self.points.clone(),
            join_next: self.joins_next,
            amplitude_transition_next: self.amplitude_transition,
            pitch_transition_next: self.pitch_transition,
            tools,
        }
    }
}

/// Notes with less than this (s) between them are joined: that's a consonant closing, which is
/// kept as it was sung, and the note before it is stretched for one that moves.
const JOINED_S: f64 = 0.06;
/// Longest (s) lead into a note, its breath and consonant, that goes along with it: a longer one is
/// mostly quiet, and makes the room.
const LEAD_IN_MAX_S: f64 = 0.3;
/// How far a move may stretch or squeeze a sound.
const MOVE_STRETCH: std::ops::RangeInclusive<f64> = 0.25..=4.0;

/// Where a move puts one element.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Moved {
    element: usize,
    /// How far (s) its start moves.
    start: f64,
    /// How far (s) the output's end moves, for the last element.
    end: f64,
    /// Silence (s) after its sound, if it has some of its own.
    rest: Option<f64>,
}

/// `Error::Input` if `edits` move a note where there is no room for it.
pub(super) fn check_moves(model: &RenderModel, edits: &[NoteEdit]) -> Result<()> {
    moves(model, edits).map(|_| ())
}

/// The elements whose place changes under `edits`, in order: the moved ones, a breath that leads
/// into one, and the ones before them, whose silence or sound makes the room.
fn moves(model: &RenderModel, edits: &[NoteEdit]) -> Result<Vec<Moved>> {
    let elements = &model.elements;
    if edits.iter().all(|e| e.start_s == 0.0 && e.end_s == 0.0) {
        return Ok(Vec::new());
    }
    let s = |samples: i64| samples as f64 / model.sr;
    let sung = |k: usize| !elements[k].silent && elements[k].voice_onset.is_some();
    let mut starts: Vec<f64> = edits.iter().map(|e| e.start_s).collect();
    starts.resize(elements.len(), 0.0);
    let end_of = |k: usize| edits.get(k).map_or(0.0, |e| e.end_s);
    // A breath and a consonant split off the note go along with it.
    for k in (1..elements.len()).filter(|&k| edits.get(k).is_some_and(|e| e.start_s != 0.0)) {
        let mut lead = 0.0;
        for before in (0..k).rev() {
            lead += s(elements[before].len);
            if elements[before].silent || sung(before) || starts[before] != 0.0 || lead > LEAD_IN_MAX_S {
                break;
            }
            starts[before] = edits[k].start_s;
        }
    }
    // An end that is held into silence, or a breath, pushes its start on.
    for k in 0..elements.len() {
        let e = &elements[k];
        let past = s(e.sound_end) + end_of(k) - s(e.len);
        if end_of(k) == 0.0 || k + 1 == elements.len() {
            continue;
        }
        let joined = s(e.len - e.sound_end) < JOINED_S;
        if sung(k + 1) {
            if joined || past > starts[k + 1] {
                return Err(Error::input(format!(
                    "render: note {k} can't end {:.3} s {}: note {} starts there",
                    end_of(k).abs(),
                    if end_of(k) < 0.0 { "earlier" } else { "later" },
                    k + 1
                )));
            }
        } else if joined || past > starts[k + 1] {
            starts[k + 1] = if joined { end_of(k) } else { past };
        }
    }
    let mut placed = Vec::new();
    for (k, e) in elements.iter().enumerate() {
        let last = k + 1 == elements.len();
        let next = if last { 0.0 } else { starts[k + 1] };
        if starts[k] == 0.0 && next == 0.0 && end_of(k) == 0.0 {
            continue;
        }
        let (start, len) = (s(e.start) + starts[k], s(e.len));
        // A breath is stretched whole: the quiet it ends in is part of it.
        let sound = if sung(k) { s(e.sound_end) } else { len };
        if k == 0 && start < 0.0 {
            return Err(Error::input(format!("render: note {k} can't start before the recording does")));
        }
        // The last element's silence moves with its sound's end.
        let end = if last { s(e.start) + len + end_of(k) } else { s(e.start) + len + next };
        let sound_end = s(e.start) + sound + end_of(k);
        let rest = (len - sound >= JOINED_S && end - sound_end >= JOINED_S / 2.0).then_some(end - sound_end);
        // What was sound, or the entire element where it runs into the next, against what it becomes.
        let (was, now) = match rest {
            Some(_) => (sound, sound_end - start),
            None => (len, end - start),
        };
        let fits = if e.silent {
            now >= MIN_ELEMENT_S.min(was)
        } else {
            MOVE_STRETCH.contains(&(now / was)) && now >= MIN_ELEMENT_S.min(was)
        };
        if !fits {
            return Err(Error::input(format!(
                "render: there is no room for that move: note {k}, {was:.3} s long, would last {:.3} s",
                now.max(0.0)
            )));
        }
        placed.push(Moved { element: k, start: starts[k], end: if last { end_of(k) } else { 0.0 }, rest });
    }
    Ok(placed)
}

/// Handle from a knot towards a neighbor `(dx, dy)` away: along `slope`, [`HANDLE_FRACTION`] of the
/// distance, shortened to stay within that fraction on both axes.
fn handle(dx: f64, dy: f64, slope: f64) -> Handle {
    let length = ((dx * dx + dy * dy).sqrt() * HANDLE_FRACTION) / (slope * slope + 1.0).sqrt();
    let (max_x, max_y) = (dx * HANDLE_FRACTION, dy * HANDLE_FRACTION);
    let (hx, hy) = (length, slope * length);
    let shrink = (max_x / hx).min(max_y / hy).min(1.0);
    Handle { dx: hx * shrink, dy: hy * shrink }
}

fn bezier_points(knots: &[Knot]) -> Vec<BezierPoint> {
    let last = knots.len() - 1;
    knots
        .iter()
        .enumerate()
        .map(|(i, &Knot { x, y, slope })| {
            let left = if i == 0 {
                Handle { dx: -END_HANDLE_S, dy: -END_HANDLE_S * slope }
            } else {
                let h = handle(x - knots[i - 1].x, y - knots[i - 1].y, slope);
                Handle { dx: -h.dx, dy: -h.dy }
            };
            let right = if i == last {
                Handle { dx: END_HANDLE_S, dy: END_HANDLE_S * slope }
            } else {
                handle(knots[i + 1].x - x, knots[i + 1].y - y, slope)
            };
            BezierPoint { x, y, left, right }
        })
        .collect()
}

/// All elements in model order, with every time map current.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ElementTimeline {
    elements: Vec<ElementTiming>,
}

impl ElementTimeline {
    /// The model's elements with `edits` applied.
    pub(super) fn new(model: &RenderModel, edits: &[NoteEdit]) -> ElementTimeline {
        let elements = model.elements.iter().map(|e| ElementTiming::new(e, model.sr)).collect();
        let mut timeline = ElementTimeline { elements };
        for k in 0..timeline.elements.len() {
            timeline.rebuild_with(k, StartPolicy::Fixed);
        }
        timeline.apply_note_edits(edits);
        // `render` refused moves there is no room for.
        if let Ok(placed) = moves(model, edits) {
            timeline.apply_moves(&placed);
        }
        timeline
    }

    pub(super) fn elements(&self) -> &[ElementTiming] {
        &self.elements
    }

    /// The elements, to set their controls.
    pub(super) fn elements_mut(&mut self) -> &mut [ElementTiming] {
        &mut self.elements
    }

    /// The attack slope element `k` should have.
    fn attack_slope_for(&self, k: usize) -> f64 {
        let el = &self.elements[k];
        let Some(attack_end) = el.source.attack_end else {
            return el.attack_slope_factor / self.governing_stretch(k);
        };
        // A start sibilant keeps its length whatever the pitch; a sung attack follows it.
        let pitch_scale =
            if el.source.has_start_sibilant { 1.0 } else { el.pitch_ratio().clamp(PITCH_FACTOR_MIN, PITCH_FACTOR_MAX) };
        let wanted = attack_end * pitch_scale / el.attack_slope_factor;
        // Leaves room for the tail; in a too-short element, the attack takes a third.
        let (body_x, body_y) = el.body_end();
        let tail = (body_y - attack_end).min(ATTACK_TAIL_S);
        let room = wanted.min(body_x - tail);
        let output_attack = if room < 0.0 { body_x / 3.0 } else { room };
        attack_end / output_attack
    }

    /// Stretch for an element without an attack end: its own or its predecessor's, the one nearer 1
    /// (or their product, if it is compressed after a stretched predecessor).
    fn governing_stretch(&self, k: usize) -> f64 {
        let stretch = self.elements[k].stretch();
        let stretch_prev = k.checked_sub(1).map_or(stretch, |p| self.elements[p].stretch());
        let distance_from_one = |s: f64| if s >= 1.0 { s } else { 1.0 / s };
        if stretch < 1.0 && stretch_prev > 1.0 {
            stretch * stretch_prev
        } else if distance_from_one(stretch) < distance_from_one(stretch_prev) {
            stretch
        } else {
            stretch_prev
        }
    }

    /// Moves the pitch centers of elements `ids` to `pitches`, and rebuilds them.
    pub(super) fn retune(&mut self, ids: &[usize], pitches: &[Option<f64>]) {
        for (&k, &pitch) in ids.iter().zip(pitches) {
            if let Some(pitch) = pitch
                && self.elements[k].pitch_center.is_some()
            {
                self.elements[k].pitch_center = Some(pitch);
            }
        }
        self.rebuild_in_order(ids);
    }

    /// Divides the attacks of elements `ids` by `factor`, and rebuilds them.
    pub(super) fn speed_up_attacks(&mut self, ids: &[usize], factor: f64) {
        for &k in ids {
            self.elements[k].attack_slope_factor = factor;
        }
        self.rebuild_in_order(ids);
    }

    /// Moves each element's anchor and end by the time warp; too-short elements are lengthened and
    /// unjoined. Then fits elements to their successors and rebuilds them.
    pub(super) fn warp(&mut self, warp: impl Fn(f64) -> f64) {
        for el in &mut self.elements {
            let start = warp(el.anchor_time()) - el.anchor;
            let mut end = warp(el.end_time());
            if end - start < MIN_ELEMENT_S {
                end = start + MIN_ELEMENT_S;
                el.joins_next = false;
            }
            el.start_time = start;
            el.duration = end - start;
        }
        self.fit_to_successors();
        self.rebuild_in_order(&(0..self.elements.len()).collect::<Vec<_>>());
    }

    /// Rebuilds elements `ids` once each, first to last.
    fn rebuild_in_order(&mut self, ids: &[usize]) {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        for k in ids {
            self.rebuild(k);
        }
    }

    /// Fits each duration to the next start, back to front, keeping starts [`MIN_ELEMENT_S`] apart.
    fn fit_to_successors(&mut self) {
        for k in (0..self.elements.len().saturating_sub(1)).rev() {
            let (el, next) = (&self.elements[k], &self.elements[k + 1]);
            let mut new_duration = next.start_time - el.start_time;
            if new_duration < MIN_ELEMENT_S {
                new_duration = MIN_ELEMENT_S;
                self.elements[k].joins_next = false;
            }
            let duration = self.elements[k].duration;
            if duration != new_duration {
                self.change_duration(k, new_duration - duration);
            }
        }
    }

    /// Rebuilds element `k`'s time map, moving its start so its anchor keeps its time.
    fn rebuild(&mut self, k: usize) {
        self.rebuild_with(k, StartPolicy::KeepAnchorTime);
    }

    /// Rebuilds element `k`; while its attack slope changes, predecessors follow.
    fn rebuild_with(&mut self, mut k: usize, policy: StartPolicy) {
        for depth in 0..=MAX_PROPAGATION {
            let slope = self.attack_slope_for(k);
            let next_slope = match self.elements.get(k + 1) {
                Some(next) if self.elements[k].joins_next => next.attack_slope,
                _ => 1.0,
            };
            let el = &mut self.elements[k];
            let old_slope = el.attack_slope;
            let Rebuilt { start_shift, slope } = el.rebuild_time_map(slope, next_slope, policy);
            if slope == old_slope {
                return;
            }
            el.attack_slope = slope;
            if k == 0 || depth == MAX_PROPAGATION {
                return;
            }
            let prev = &mut self.elements[k - 1];
            if start_shift != 0.0 {
                if start_shift + prev.duration > MIN_ELEMENT_S {
                    prev.duration += start_shift;
                } else {
                    prev.joins_next = false;
                }
            }
            k -= 1;
        }
    }

    /// Changes element `k`'s duration by `delta`, rebuilding it and an attack-less successor.
    fn change_duration(&mut self, k: usize, delta: f64) {
        self.elements[k].duration += delta;
        if self.elements.get(k + 1).is_some_and(|n| n.source.attack_end.is_none()) {
            self.rebuild(k + 1);
        }
        self.rebuild(k);
    }

    fn apply_note_edits(&mut self, edits: &[NoteEdit]) {
        for (el, e) in self.elements.iter_mut().zip(edits) {
            el.modulation = e.modulation;
            el.drift = e.drift;
            el.formant_cents = e.formant_cents;
            el.amplitude = e.amplitude;
            if let Some(c) = &mut el.pitch_center {
                *c += e.pitch_cents;
            }
        }
        for (k, e) in edits.iter().enumerate().take(self.elements.len()) {
            if e.pitch_cents != 0.0 {
                self.rebuild(k);
            }
        }
    }

    /// Moves the starts and ends that edits moved, and rebuilds what they touch.
    fn apply_moves(&mut self, placed: &[Moved]) {
        if placed.is_empty() {
            return;
        }
        let mut touched = Vec::new();
        for moved in placed {
            self.elements[moved.element].start_time += moved.start;
            touched.extend(moved.element.checked_sub(1));
            touched.push(moved.element);
        }
        for moved in placed {
            let k = moved.element;
            let next = self.elements.get(k + 1).map(|n| n.start_time);
            let el = &mut self.elements[k];
            let end = next.unwrap_or(el.source.start + el.source.duration + moved.end);
            el.duration = end - el.start_time;
            el.rest = moved.rest;
        }
        self.rebuild_in_order(&touched);
    }

    /// The placements of an edits-only render.
    pub(super) fn placements(&self) -> Vec<ElementPlacement> {
        self.elements.iter().map(|e| e.placement(None)).collect()
    }

    /// Edits and placements of a render planned by the macro tools.
    pub(super) fn renderer_edits(&self) -> (Vec<NoteEdit>, Vec<ElementPlacement>) {
        self.elements
            .iter()
            .map(|e| {
                let edit = NoteEdit {
                    pitch_cents: e.pitch_shift(),
                    modulation: e.modulation,
                    drift: e.drift,
                    formant_cents: e.formant_cents,
                    amplitude: e.amplitude,
                    ..NoteEdit::default()
                };
                let tools = ToolPlacement {
                    fade_in_end: e.fade_in_end,
                    fade_out_start: e.fade_out_start,
                    sibilant_balance: e.sibilant_balance,
                    sibilant_gains: e.sibilant_gains,
                    vibrato: e.vibrato,
                    ..ToolPlacement::NONE
                };
                (edit, e.placement(Some(tools)))
            })
            .unzip()
    }
}

/// Where and how the renderer places one element, in seconds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ElementPlacement {
    /// Output time of the element's start.
    pub(crate) start_time: f64,
    pub(crate) duration: f64,
    /// The time map's knots: output time `x` to source time `y`, from the start.
    pub(crate) points: Vec<BezierPoint>,
    pub(crate) join_next: bool,
    pub(crate) amplitude_transition_next: f64,
    /// Pitch and formant transition into the next element, a fraction of the shorter (before
    /// [`build_elements`](super::control::build_elements) drops silent ones).
    pub(crate) pitch_transition_next: f64,
    /// What the macro tools set, if they planned the element (`None`: placed by note edits alone).
    pub(crate) tools: Option<ToolPlacement>,
}

/// Sibilant gains over an element's head and tail; one gain serves both ends if it has only one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SibilantGains {
    pub(crate) head: f64,
    pub(crate) tail: f64,
}

impl SibilantGains {
    /// The sibilants as they are.
    pub(crate) const UNITY: SibilantGains = SibilantGains { head: 1.0, tail: 1.0 };
}

/// What the macro tools add to an element's placement (times in seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ToolPlacement {
    pub(crate) fade_in_end: Option<f64>,
    pub(crate) fade_out_start: Option<f64>,
    pub(crate) sibilant_balance: f64,
    pub(crate) sibilant_gains: SibilantGains,
    pub(crate) vibrato: Option<Vibrato>,
    /// The element sounds over its voiced part only: an added voice's.
    pub(crate) voiced_only: bool,
    /// Offset from the given pitch, in cents, kept whatever retuning does (a double's detune).
    pub(crate) detune_cents: f64,
}

impl ToolPlacement {
    /// The placement of an element the tools leave as it is.
    pub(crate) const NONE: ToolPlacement = ToolPlacement {
        fade_in_end: None,
        fade_out_start: None,
        sibilant_balance: 0.0,
        sibilant_gains: SibilantGains::UNITY,
        vibrato: None,
        voiced_only: false,
        detune_cents: 0.0,
    };
}

impl ElementPlacement {
    /// What the tools set, or [`ToolPlacement::NONE`] for an element they did not plan.
    pub(super) fn tool_placement(&self) -> ToolPlacement {
        self.tools.unwrap_or(ToolPlacement::NONE)
    }

    pub(super) fn fade_in_end(&self) -> Option<f64> {
        self.tool_placement().fade_in_end
    }

    pub(super) fn fade_out_start(&self) -> Option<f64> {
        self.tool_placement().fade_out_start
    }

    pub(super) fn sibilant_balance(&self) -> f64 {
        self.tool_placement().sibilant_balance
    }

    pub(super) fn sibilant_gains(&self) -> SibilantGains {
        self.tool_placement().sibilant_gains
    }

    pub(super) fn vibrato(&self) -> Option<Vibrato> {
        self.tool_placement().vibrato
    }

    pub(super) fn voiced_only(&self) -> bool {
        self.tool_placement().voiced_only
    }

    pub(super) fn detune_cents(&self) -> f64 {
        self.tool_placement().detune_cents
    }
}

#[cfg(test)]
mod tests;
