//! Per-element control curves (pitch ratio, formant ratio, amplitude): smooth transitions into
//! joined neighbors, the tools' fades, and the [`Shaping`] the tools plan over output time.

pub(crate) mod pitch;

use super::control::BuiltElement;
use super::point_curve::{Ends, PointCurve};
use super::timing::SibilantGains;

/// Pitch and formant transition into a joined next element, as a fraction of the shorter.
pub(super) const PITCH_TRANSITION: f64 = 0.3;
/// Amplitude transition into the next element, as a fraction of each one's duration.
pub(super) const AMPLITUDE_TRANSITION: f64 = 0.01;

/// The control curves of one element. Pitch is sampled on the engine grid; formant and amplitude
/// are knots in element time (seconds).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ControlCurves {
    /// Target over source pitch ratio; `None` when no note has a pitch.
    pub(crate) pitch_ratio: Option<Vec<f64>>,
    pub(crate) formant: PointCurve,
    pub(crate) amplitude: PointCurve,
    /// Sibilant signal's amplitude where it differs from `amplitude` (de-essing).
    pub(crate) sibilant_amplitude: Option<PointCurve>,
}

impl ControlCurves {
    pub(crate) fn sibilant_amplitude(&self) -> &PointCurve {
        self.sibilant_amplitude.as_ref().unwrap_or(&self.amplitude)
    }
}

/// Plans of the tools that shape the control curves beyond the elements' own controls.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Shaping {
    pub(crate) pitch: pitch::PitchShaping,
    /// Gain over output time (s), multiplying every element's (the gate).
    pub(crate) gain: Option<PointCurve>,
    /// Formant ratio over output time (s), multiplying every element's (the wobble).
    pub(crate) formant: Option<PointCurve>,
}

/// Control curves in voice order, with pitch correction continuing through joins.
pub(crate) fn control_curves(elements: &[BuiltElement], shaping: &Shaping) -> Vec<ControlCurves> {
    pitch::pitch_curves(elements, &shaping.pitch)
        .enumerate()
        .map(|(k, pitch_ratio)| element_curves(elements, k, shaping, pitch_ratio))
        .collect()
}

fn element_curves(
    elements: &[BuiltElement],
    k: usize,
    shaping: &Shaping,
    pitch_ratio: Option<Vec<f64>>,
) -> ControlCurves {
    let el = &elements[k];
    let over_element = |global: &Option<PointCurve>, curve: PointCurve| match global {
        Some(g) => product(&curve, &window(g, el.start_time(), el.duration())),
        None => curve,
    };
    let amplitude = over_element(&shaping.gain, amplitude_curve(elements, k));
    ControlCurves {
        pitch_ratio,
        formant: over_element(&shaping.formant, formant_curve(elements, k)),
        sibilant_amplitude: sibilant_gain_curve(el).map(|gain| product(&amplitude, &gain)),
        amplitude,
    }
}

/// `curve` (over output time) from `from` for `len` seconds, in element time: its knots inside,
/// and its values at both ends.
fn window(curve: &PointCurve, from: f64, len: f64) -> PointCurve {
    let mut out = PointCurve::new(vec![0.0], vec![curve.at(from, Ends::Hold)]);
    let first = curve.x().partition_point(|&x| x <= from);
    for (&x, &y) in curve.x()[first..].iter().zip(&curve.y()[first..]) {
        if x >= from + len {
            break;
        }
        out.push(x - from, y);
    }
    if len > 0.0 {
        out.push(len, curve.at(from + len, Ends::Hold));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Prev,
    Next,
}

/// A joined neighbor. `owner` is the earlier element: its `transition_next` sets the transition.
struct Neighbor {
    side: Side,
    index: usize,
    owner: usize,
}

/// The joined neighbors of element `k`, the previous one first.
fn neighbors(e: &[BuiltElement], k: usize) -> impl Iterator<Item = Neighbor> + use<> {
    let prev = (k > 0 && e[k].joined_prev).then(|| Neighbor { side: Side::Prev, index: k - 1, owner: k - 1 });
    let next = (k + 1 < e.len() && e[k].joined_next).then(|| Neighbor { side: Side::Next, index: k + 1, owner: k });
    prev.into_iter().chain(next)
}

/// A ramp at a join: `length` (s) on this side of it, from or to `at_join` there.
#[derive(Clone, Copy, Debug)]
struct JoinRamp {
    length: f64,
    at_join: f64,
}

/// Curve over `[0, dur]` holding `value`, ramping from the `start` join and to the `end` one (no
/// knot for a ramp of length 0).
fn plateau(dur: f64, value: f64, start: Option<JoinRamp>, end: Option<JoinRamp>) -> PointCurve {
    let (ramp_in_end, start_value) = start.map_or((0.0, value), |r| (r.length, r.at_join));
    let (ramp_out_start, end_value) = end.map_or((dur, value), |r| (dur - r.length, r.at_join));
    let mut curve = PointCurve::new(vec![0.0], vec![start_value]);
    if ramp_in_end != 0.0 {
        curve.push(ramp_in_end, value);
    }
    curve.push(ramp_out_start, value);
    if ramp_out_start != dur {
        curve.push(dur, end_value);
    }
    curve
}

/// Element `k`'s curve at `value`, with the ramps `ramp(other, owner)` gives at its joins.
fn joined_plateau(
    e: &[BuiltElement],
    k: usize,
    value: f64,
    ramp: impl Fn(&BuiltElement, &BuiltElement) -> Option<JoinRamp>,
) -> PointCurve {
    let (mut start, mut end) = (None, None);
    for Neighbor { side, index, owner } in neighbors(e, k) {
        let at_side = ramp(&e[index], &e[owner]);
        match side {
            Side::Prev => start = at_side,
            Side::Next => end = at_side,
        }
    }
    plateau(e[k].duration(), value, start, end)
}

/// The formant shift ratio, ramping to the midpoint with each joined neighbor of a different
/// shift.
fn formant_curve(e: &[BuiltElement], k: usize) -> PointCurve {
    let ratio_of = |el: &BuiltElement| (el.formant_offset / 1200.0).exp2();
    let (dur, ratio) = (e[k].duration(), ratio_of(&e[k]));
    joined_plateau(e, k, ratio, |other, owner| {
        let (transition, other_ratio) = (owner.transition_next, ratio_of(other));
        // Both ramps meet halfway between the two ratios.
        (transition > 0.0 && other_ratio != ratio).then(|| JoinRamp {
            length: dur.min(other.duration()) * transition * 0.5,
            at_join: 0.5 * (ratio + other_ratio),
        })
    })
}

/// Fade-in end and fade-out start of `el`, in element time, if inside the element.
fn fade_times(el: &BuiltElement) -> (Option<f64>, Option<f64>) {
    let Some(tools) = el.placement.tools else { return (None, None) };
    // Fade times are output times (the fade tools run last).
    let element_time = |t: f64| t - el.start_time();
    let dur = el.duration();
    let fade_in = tools.fade_in_end.map(element_time).filter(|&t| t > 0.0).map(|t| t.min(dur));
    let fade_out = tools.fade_out_start.map(|t| element_time(t).max(0.0)).filter(|&t| t < dur);
    (fade_in, fade_out)
}

/// The gain curve of the fades: up from 0 to the fade-in end, down to 0 from the fade-out start
/// (which never precedes the fade-in end).
fn fade_curve(dur: f64, fade_in: Option<f64>, fade_out: Option<f64>) -> PointCurve {
    let fade_out = fade_out.map(|t| match fade_in {
        Some(d) if t < d => d,
        _ => t,
    });
    let (mut f, full_from) = match fade_in {
        Some(d) => (PointCurve::new(vec![0.0, d], vec![0.0, 1.0]), d),
        None => (PointCurve::new(vec![0.0], vec![1.0]), 0.0),
    };
    match fade_out {
        None => {
            if full_from < dur {
                f.push(dur, 1.0);
            }
        }
        Some(d) => {
            if full_from < d {
                f.push(d, 1.0);
            }
            f.push(dur, 0.0);
        }
    }
    f
}

/// Amplitude factor, ramping towards each joined neighbor of a different factor, times the fades.
fn amplitude_curve(e: &[BuiltElement], k: usize) -> PointCurve {
    let el = &e[k];
    let dur = el.duration();
    let a = el.amplitude_factor;
    let level = joined_plateau(e, k, a, |other, owner| {
        if other.amplitude_factor == a {
            return None;
        }
        // Each side ramps over the same fraction of its duration, meeting in proportion to length.
        let transition = owner.amplitude_transition_next();
        let (own, others) = (transition * dur * 0.5, other.duration() * transition * 0.5);
        Some(JoinRamp { length: own, at_join: a + (own / (own + others)) * (other.amplitude_factor - a) })
    });
    let (fade_in, fade_out) = fade_times(el);
    let faded = if fade_in.is_none() && fade_out.is_none() {
        level
    } else {
        product(&level, &fade_curve(dur, fade_in, fade_out))
    };
    match voiced_gate(el) {
        Some(gate) => product(&faded, &gate),
        None => faded,
    }
}

/// Voiced gate edge ramp (s), capped at half the voiced part.
const VOICED_GATE_RAMP_S: f64 = 0.01;

/// Gain keeping a voiced-only element to its voiced part: 0 over sibilant head and tail, 1 between,
/// with short ramps. `None` if not marked or without sibilant parts.
fn voiced_gate(el: &BuiltElement) -> Option<PointCurve> {
    if !el.placement.voiced_only() {
        return None;
    }
    let (note, dur) = (el.element(), el.duration());
    let element_time = |offset: i64| el.time_map.inverse_at(offset as f64 / el.sr(), Ends::Hold).clamp(0.0, dur);
    let (head, tail) = (note.head_sibilant_end().map(element_time), note.tail_sibilant_start().map(element_time));
    if head.is_none() && tail.is_none() {
        return None;
    }
    let (from, to) = (head.unwrap_or(0.0), tail.unwrap_or(dur).max(head.unwrap_or(0.0)));
    let ramp = VOICED_GATE_RAMP_S.min(0.5 * (to - from));
    let mut gate = PointCurve::new(vec![0.0], vec![if head.is_some() { 0.0 } else { 1.0 }]);
    if head.is_some() {
        gate.push(from, 0.0);
        gate.push(from + ramp, 1.0);
    }
    if tail.is_some() {
        gate.push(to - ramp, 1.0);
        gate.push(to, 0.0);
    }
    gate.push(dur, if tail.is_some() { 0.0 } else { 1.0 });
    Some(gate)
}

/// The product of two curves, with the knots of both.
fn product(a: &PointCurve, b: &PointCurve) -> PointCurve {
    let x = sorted_distinct(&[a.x(), b.x()].concat());
    let y = x.iter().map(|&t| a.at(t, Ends::Hold) * b.at(t, Ends::Hold)).collect();
    PointCurve::new(x, y)
}

/// Gain of `el`'s sibilant signal, if changed: head gain up to the head's end, tail gain from the
/// tail's start, ramping over the voiced part between. One part or wholly sibilant: one gain.
fn sibilant_gain_curve(el: &BuiltElement) -> Option<PointCurve> {
    let gains = el.placement.sibilant_gains();
    if gains == SibilantGains::UNITY {
        return None;
    }
    let (note, dur) = (el.element(), el.duration());
    // Where a source offset (samples) lies in element time.
    let element_time = |offset: i64| el.time_map.inverse_at(offset as f64 / el.sr(), Ends::Hold);
    let edges = if note.wholly_sibilant() {
        None
    } else {
        note.head_sibilant_end().map(element_time).zip(note.tail_sibilant_start().map(element_time))
    };
    Some(match edges {
        Some((head_end, tail_start)) if 0.0 < head_end && head_end < tail_start && tail_start < dur => {
            PointCurve::new(vec![0.0, head_end, tail_start, dur], vec![gains.head, gains.head, gains.tail, gains.tail])
        }
        // One part (both ends have its gain), or two that the time map leaves no room between.
        _ => PointCurve::new(vec![0.0], vec![gains.head.min(gains.tail)]),
    })
}

/// The distinct values of `x`, ascending.
fn sorted_distinct(x: &[f64]) -> Vec<f64> {
    let mut s = x.to_vec();
    s.sort_unstable_by(f64::total_cmp);
    s.dedup();
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::channels::Channels;
    use crate::render::model::RenderModel;
    use crate::render::timing::{ElementPlacement, ToolPlacement};
    use notebend_testkit::XorShift64;

    /// Half-second element a tool moved to output time `start_time`, with full-length fades.
    fn faded_element(model: &RenderModel, start_time: f64) -> BuiltElement<'_> {
        let duration = 0.5;
        let tools = ToolPlacement {
            fade_in_end: Some(start_time + duration),
            fade_out_start: Some(start_time),
            ..ToolPlacement::NONE
        };
        BuiltElement {
            model,
            index: 0,
            pitch_center: Some(6000.0),
            modulation: 1.0,
            drift: 1.0,
            formant_offset: 0.0,
            amplitude_factor: 1.0,
            placement: ElementPlacement {
                start_time,
                duration,
                points: Vec::new(),
                join_next: false,
                amplitude_transition_next: AMPLITUDE_TRANSITION,
                pitch_transition_next: PITCH_TRANSITION,
                tools: Some(tools),
            },
            time_map: PointCurve::new(vec![0.0, duration], vec![0.0, duration]),
            joined_next: false,
            joined_prev: false,
            transition_next: PITCH_TRANSITION,
        }
    }

    #[test]
    fn a_window_of_an_output_time_curve_is_in_element_time() {
        let curve = PointCurve::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 10.0, 20.0, 0.0]);
        let w = window(&curve, 0.5, 2.0);
        assert_eq!((w.x(), w.y()), (&[0.0, 0.5, 1.5, 2.0][..], &[5.0, 10.0, 20.0, 10.0][..]));
        // Inside one segment, the values at the ends.
        let w = window(&curve, 1.25, 0.5);
        assert_eq!((w.x(), w.y()), (&[0.0, 0.5][..], &[12.5, 17.5][..]));
        // Before the curve and after, it holds.
        assert_eq!(window(&curve, -2.0, 1.0).y(), [0.0, 0.0]);
        assert_eq!(window(&curve, 5.0, 0.0).y(), [0.0]);
    }
    #[test]
    fn fades_of_a_moved_element_span_it_in_output_time() {
        let model =
            RenderModel { sr: 44100.0, elements: Vec::new(), principal: Channels::zeros(1, 0), sibilants: Vec::new() };
        // Unmoved, moved later and moved earlier than its source start (1.0).
        for start_time in [1.0, 1.5, 0.5] {
            let el = faded_element(&model, start_time);
            assert_eq!(fade_times(&el), (Some(0.5), Some(0.0)), "start time {start_time}");
        }
    }

    /// One-second element with a 0.1 s sibilant head and 0.2 s tail, at half speed, with `gains`.
    fn de_essed_element(model: &RenderModel, gains: SibilantGains) -> BuiltElement<'_> {
        let mut el = faded_element(model, 3.0);
        el.placement.duration = 2.0;
        el.placement.tools = Some(ToolPlacement { sibilant_gains: gains, ..ToolPlacement::NONE });
        el.time_map = PointCurve::new(vec![0.0, 2.0], vec![0.0, 1.0]);
        el
    }

    #[test]
    fn the_sibilant_gain_holds_over_each_sibilant_part_and_ramps_between_them() {
        use crate::analysis::Sibilance;
        use crate::render::model::ModelElement;
        let note = |sibilance| ModelElement { sibilance, ..ModelElement::plain(44100, 44100, Some(6000.0)) };
        let model = |sibilance| RenderModel {
            sr: 44100.0,
            elements: vec![note(sibilance)],
            principal: Channels::zeros(1, 0),
            sibilants: Vec::new(),
        };
        let gains = SibilantGains { head: 0.25, tail: 0.75 };
        let both = model(Sibilance::edges(Some(4410), Some(35280)));
        let curve = sibilant_gain_curve(&de_essed_element(&both, gains)).unwrap();
        // Parts end and start at twice their source time (half speed).
        assert_eq!((curve.x(), curve.y()), (&[0.0, 0.2, 1.6, 2.0][..], &[0.25, 0.25, 0.75, 0.75][..]));
        assert_eq!(sibilant_gain_curve(&de_essed_element(&both, SibilantGains::UNITY)), None, "untouched");
        // One part, or the whole note: one gain (the tool gives both ends the part's).
        let one = SibilantGains { head: 0.5, tail: 0.5 };
        for sibilance in [Sibilance::edges(Some(4410), None), Sibilance::edges(None, Some(35280)), Sibilance::Whole] {
            let m = model(sibilance);
            let curve = sibilant_gain_curve(&de_essed_element(&m, one)).unwrap();
            assert_eq!((curve.x(), curve.y()), (&[0.0][..], &[0.5][..]), "{sibilance:?}");
        }
        // The amplitude of the sibilant signal is the element's, times that gain.
        let els = [de_essed_element(&both, gains)];
        let curves = control_curves(&els, &Shaping::default()).remove(0);
        let sibilant = curves.sibilant_amplitude();
        assert_eq!(curves.amplitude.at(1.0, Ends::Hold), 1.0);
        for (t, want) in [(0.0, 0.25), (0.2, 0.25), (0.9, 0.5), (1.6, 0.75), (2.0, 0.75)] {
            assert!((sibilant.at(t, Ends::Hold) - want).abs() < 1e-12, "at {t} s");
        }
        let plain = [de_essed_element(&both, SibilantGains::UNITY)];
        let curves = control_curves(&plain, &Shaping::default()).remove(0);
        assert_eq!(curves.sibilant_amplitude(), &curves.amplitude);
    }

    #[test]
    fn a_voiced_only_element_is_silent_over_its_sibilant_parts() {
        use crate::analysis::Sibilance;
        use crate::render::model::ModelElement;
        let model = |sibilance| RenderModel {
            sr: 44100.0,
            elements: vec![ModelElement { sibilance, ..ModelElement::plain(44100, 44100, Some(6000.0)) }],
            principal: Channels::zeros(1, 0),
            sibilants: Vec::new(),
        };
        // A second played at half speed: a sibilant head of 0.1 s ends 0.2 s in, a tail of 0.2 s
        // starts 1.6 s in.
        let gate = |m: &RenderModel, voiced_only: bool| {
            let mut el = de_essed_element(m, SibilantGains::UNITY);
            el.placement.tools.as_mut().unwrap().voiced_only = voiced_only;
            voiced_gate(&el).map(|g| (g.x().to_vec(), g.y().to_vec()))
        };
        let both = model(Sibilance::edges(Some(4410), Some(35280)));
        let (x, y) = gate(&both, true).unwrap();
        assert_eq!(y, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        for (got, want) in x.iter().zip([0.0, 0.2, 0.21, 1.59, 1.6, 2.0]) {
            assert!((got - want).abs() < 1e-9, "{x:?}");
        }
        assert_eq!(gate(&both, false), None, "the lead keeps its sibilants");
        let head = gate(&model(Sibilance::edges(Some(4410), None)), true).unwrap();
        assert_eq!(head.1, [0.0, 0.0, 1.0, 1.0], "open to the end");
        let tail = gate(&model(Sibilance::edges(None, Some(35280))), true).unwrap();
        assert_eq!(tail.1, [1.0, 1.0, 0.0, 0.0], "open from the start");
        assert_eq!(gate(&model(Sibilance::None), true), None, "nothing to keep out of");
        // The amplitude curve carries the gate.
        let mut el = de_essed_element(&both, SibilantGains::UNITY);
        el.placement.tools.as_mut().unwrap().voiced_only = true;
        let els = [el];
        let amplitude = amplitude_curve(&els, 0);
        for (t, want) in [(0.1, 0.0), (0.2, 0.0), (0.9, 1.0), (1.6, 0.0), (1.9, 0.0)] {
            assert_eq!(amplitude.at(t, Ends::Hold), want, "at {t} s");
        }
    }

    #[test]
    fn sorted_distinct_keeps_each_value_once_ascending() {
        assert_eq!(sorted_distinct(&[3.0, 1.0, 2.0, 3.0, 1.0, 1.0]), [1.0, 2.0, 3.0]);
        assert!(sorted_distinct(&[]).is_empty());
        let mut g = XorShift64::new(0x5eed_0005);
        let mut x: Vec<f64> = g.normals(500).into_iter().map(|v| (v * 4.0).round() / 4.0).collect();
        x.extend([0.0, -0.0, 1.0, 1.0, f64::INFINITY, f64::NEG_INFINITY]);
        let u = sorted_distinct(&x);
        assert!(u.windows(2).all(|w| w[0] < w[1]), "strictly ascending");
        assert!(x.iter().all(|v| u.contains(v)), "every value is kept");
        assert!(u.iter().all(|v| x.contains(v)), "no value is made up");
        assert_eq!(u.iter().filter(|&&v| v == 0.0).count(), 1, "signed zeros are one value");
    }
}
