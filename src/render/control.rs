//! Per-note controls: combines each model element with its edit and its timeline placement into a
//! [`BuiltElement`], and links neighboring elements for joined rendering.

use super::bezier::{Tolerance, linearize};
use super::model::{ModelElement, RenderModel};
use super::point_curve::TimeMap;
use super::settings::{Edits, NoteEdit};
use super::timing::{ElementPlacement, ElementTimeline};

/// How closely a curved time map is flattened, in seconds on both axes.
const TIME_MAP_TOLERANCE: Tolerance = Tolerance { x: 0.001, y: 0.001 };

/// One element ready to render: edited controls and placement of a model element.
#[derive(Clone)]
pub(crate) struct BuiltElement<'m> {
    pub(super) model: &'m RenderModel,
    /// The element's index in the model.
    pub(super) index: usize,
    /// Target pitch center in absolute cents, if the note has a pitch.
    pub(crate) pitch_center: Option<f64>,
    /// Vibrato depth factor ([`NoteEdit::modulation`]).
    pub(crate) modulation: f64,
    /// Drift factor ([`NoteEdit::drift`]).
    pub(crate) drift: f64,
    /// Formant shift in cents.
    pub(crate) formant_offset: f64,
    /// Gain factor.
    pub(crate) amplitude_factor: f64,
    pub(crate) placement: ElementPlacement,
    pub(crate) time_map: TimeMap,
    /// Joined to the next element: its placement asks for it, and there is one.
    pub(crate) joined_next: bool,
    /// The previous element is joined to this one.
    pub(crate) joined_prev: bool,
    /// Pitch and formant transition into the next element, a fraction of the shorter duration.
    pub(crate) transition_next: f64,
}

impl<'m> BuiltElement<'m> {
    /// The model element this one renders.
    pub(crate) fn element(&self) -> &'m ModelElement {
        &self.model.elements[self.index]
    }
    pub(crate) fn sr(&self) -> f64 {
        self.model.sr
    }
    pub(crate) fn start_time(&self) -> f64 {
        self.placement.start_time
    }
    pub(crate) fn duration(&self) -> f64 {
        self.placement.duration
    }
    pub(crate) fn amplitude_transition_next(&self) -> f64 {
        self.placement.amplitude_transition_next
    }
    /// The note's span in the source, in samples.
    pub(super) fn span_start(&self) -> i64 {
        self.element().start
    }
    pub(super) fn span_end(&self) -> i64 {
        self.element().end()
    }
}

/// One edit per element (per-note edits past the last element are not taken).
pub(crate) fn expand_edits(edits: &Edits, n: usize) -> Vec<NoteEdit> {
    match edits {
        Edits::All(e) => vec![*e; n],
        Edits::PerNote(v) => (0..n).map(|i| v.get(i).copied().flatten().unwrap_or_default()).collect(),
    }
}

/// The placement's time map, flattened; the identity over the note if it has no knots.
fn time_map(element: &ModelElement, placement: &ElementPlacement, sr: f64) -> TimeMap {
    let pts = &placement.points;
    if pts.is_empty() {
        let length = element.len as f64 / sr;
        return TimeMap::new(vec![0.0, length], vec![0.0, length]);
    }
    if pts.iter().all(|p| p.left.is_zero() && p.right.is_zero()) {
        return TimeMap::new(pts.iter().map(|p| p.x).collect(), pts.iter().map(|p| p.y).collect());
    }
    linearize(pts, TIME_MAP_TOLERANCE)
}

/// The elements of `model` with `edits`, placed by `placements` (macro tools) or by the edits.
pub(crate) fn build_elements<'m>(
    model: &'m RenderModel,
    edits: &[NoteEdit],
    placements: Option<Vec<ElementPlacement>>,
) -> Vec<BuiltElement<'m>> {
    let sr = model.sr;
    let placements = placements.unwrap_or_else(|| ElementTimeline::new(model, edits).placements());
    let mut built: Vec<BuiltElement> = model
        .elements
        .iter()
        .enumerate()
        .zip(edits)
        .zip(placements)
        .map(|(((index, e), ed), placement)| BuiltElement {
            model,
            index,
            pitch_center: e.pitch_center.map(|c| c + ed.pitch_cents),
            modulation: ed.modulation,
            drift: ed.drift,
            formant_offset: ed.formant_cents,
            amplitude_factor: ed.amplitude,
            time_map: time_map(e, &placement, sr),
            transition_next: placement.pitch_transition_next,
            placement,
            joined_next: false,
            joined_prev: false,
        })
        .collect();
    let n = built.len();
    for k in 0..n {
        let next_silent = built.get(k + 1).map(|next| next.element().silent);
        // `joined_next` of `k - 1` is final by now.
        let joined_prev = k > 0 && built[k - 1].joined_next;
        let el = &mut built[k];
        el.joined_next = el.placement.join_next && k + 1 < n;
        el.joined_prev = joined_prev;
        // No pitch or formant transition into or out of a silent element.
        let silent_pair = next_silent.is_some_and(|next_silent| el.element().silent || next_silent);
        if silent_pair {
            el.transition_next = 0.0;
        }
    }
    built
}
