//! Schedules elements onto renderer queues: a queue renders in one pass, so joined or abutting
//! elements continue the previous element's synthesis state. Each queue becomes a [`Job`].

use super::control::BuiltElement;
use super::model::RenderModel;
use super::point_curve::Ends;
use std::ops::Range;

/// Element indices rendered in one pass, in order.
pub(super) type Queue = Vec<usize>;

/// Synthesis path of a queue: period-synchronous for the principal, phase vocoder for sibilants.
/// Principal orders first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SignalPath {
    Principal,
    Sibilant,
}

/// Which signal a job renders from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JobKind {
    Principal,
    /// The sibilant signal with index `signal` in the render model.
    Sibilant {
        signal: usize,
    },
}

impl JobKind {
    /// The synthesis path of the job's queue.
    pub(crate) fn path(self) -> SignalPath {
        match self {
            JobKind::Principal => SignalPath::Principal,
            JobKind::Sibilant { .. } => SignalPath::Sibilant,
        }
    }
}

/// One queue to render.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Job {
    pub(crate) kind: JobKind,
    /// The queue (never empty).
    pub(crate) elements: Queue,
}

impl Job {
    /// The queue's first element.
    pub(crate) fn first(&self) -> usize {
        self.elements[0]
    }
}

/// Why an element may follow another in the same queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Accept {
    /// It is the next element and joined to it.
    Join,
    /// It starts where the other ends, in output time and in the source.
    Adjacent,
}

/// The output time span of element `el`'s source span.
fn component_span(el: &BuiltElement) -> Range<f64> {
    let start = el.time_map.inverse_at(0.0, Ends::Extrapolate);
    let end = el.time_map.inverse_at(el.element().len as f64 / el.sr(), Ends::Extrapolate);
    el.start_time() + start..el.start_time() + end
}

/// Whether `b` may follow `a` in a queue; faded elements stand alone.
fn accepts(elements: &[BuiltElement], a: usize, b: usize, mode: Accept) -> bool {
    let (ea, eb) = (&elements[a], &elements[b]);
    if ea.placement.fade_out_start().is_some() || eb.placement.fade_in_end().is_some() {
        return false;
    }
    match mode {
        Accept::Join => ea.joined_next && b == a + 1,
        Accept::Adjacent => {
            let (a_end, b_start) = (component_span(ea).end, component_span(eb).start);
            (a_end - b_start).abs() <= ea.sr().recip() && ea.span_end() == eb.span_start()
        }
    }
}

/// Puts each of `ids` at the end of the first queue it may join (joins preferred), or in a new one.
fn schedule(elements: &[BuiltElement], ids: &[usize]) -> Vec<Queue> {
    let mut out: Vec<Queue> = Vec::new();
    for &k in ids {
        let target = [Accept::Join, Accept::Adjacent]
            .into_iter()
            .find_map(|mode| out.iter().position(|q| accepts(elements, q[q.len() - 1], k, mode)));
        match target {
            Some(i) => out[i].push(k),
            None => out.push(vec![k]),
        }
    }
    out
}

/// Render jobs: queues of all elements through the principal signal, and of each sibilant run,
/// by first element (principal first on a tie).
pub(crate) fn jobs(model: &RenderModel, elements: &[BuiltElement]) -> Vec<Job> {
    let queued =
        |kind: JobKind, ids: &[usize]| schedule(elements, ids).into_iter().map(move |elements| Job { kind, elements });
    let all: Vec<usize> = (0..elements.len()).collect();
    let mut jobs: Vec<Job> = queued(JobKind::Principal, &all).collect();
    for (signal, run) in model.sibilants.iter().enumerate() {
        jobs.extend(queued(JobKind::Sibilant { signal }, &run.elements));
    }
    jobs.sort_by_key(|j| (j.first(), j.kind.path()));
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::channels::Channels;
    use crate::render::control::build_elements;
    use crate::render::model::ModelElement;
    use crate::render::settings::NoteEdit;
    use crate::render::timing::ToolPlacement;

    fn model() -> RenderModel {
        let elements = (0..4).map(|k| ModelElement::plain(4410 * k, 4410, Some(6000.0))).collect();
        RenderModel { sr: 44100.0, elements, principal: Channels::zeros(1, 4410 * 4), sibilants: Vec::new() }
    }

    fn fades(fade_in_end: Option<f64>, fade_out_start: Option<f64>) -> ToolPlacement {
        ToolPlacement { fade_in_end, fade_out_start, ..ToolPlacement::NONE }
    }

    #[test]
    fn joined_and_abutting_elements_share_a_queue_and_faded_ones_stand_alone() {
        let m = model();
        let built = || build_elements(&m, &[NoteEdit::default(); 4], None);
        let schedule_all = |els: &[BuiltElement]| schedule(els, &[0, 1, 2, 3]);
        assert_eq!(schedule_all(&built()), [vec![0, 1, 2, 3]], "joined");
        // Unjoined but abutting in output time and in the source.
        let mut els = built();
        els[1].joined_next = false;
        assert_eq!(schedule_all(&els), [vec![0, 1, 2, 3]], "abutting");
        // Moved later as well: what follows it no longer abuts it.
        els[1].placement.start_time += 0.01;
        assert_eq!(schedule_all(&els), [vec![0, 1], vec![2, 3]], "neither joined nor abutting");
        els[0].joined_next = false;
        assert_eq!(schedule_all(&els), [vec![0], vec![1], vec![2, 3]]);
        // A fade out ends a queue, and a fade in starts one.
        let mut els = built();
        els[1].placement.tools = Some(fades(None, Some(0.15)));
        els[2].placement.tools = Some(fades(Some(0.25), None));
        assert_eq!(schedule_all(&els), [vec![0, 1], vec![2, 3]]);
        // A sibilant run that skips an element is not joined across the gap.
        assert_eq!(schedule(&built(), &[0, 2]), [vec![0], vec![2]]);
    }

    #[test]
    fn jobs_are_ordered_by_first_element_with_the_principal_first() {
        let mut m = model();
        m.sibilants = vec![crate::render::model::SibilantSignal {
            start: 4410,
            elements: vec![1, 2],
            channels: Channels::zeros(1, 2 * 4410),
        }];
        let els = build_elements(&m, &[NoteEdit::default(); 4], None);
        let kinds: Vec<(JobKind, Queue)> = jobs(&m, &els).into_iter().map(|j| (j.kind, j.elements)).collect();
        assert_eq!(kinds, [(JobKind::Principal, vec![0, 1, 2, 3]), (JobKind::Sibilant { signal: 0 }, vec![1, 2])]);
    }
}
