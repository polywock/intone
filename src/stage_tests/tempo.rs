//! Tests of the tempo stages (tracker grid, finalized map) and of finalize, meter and
//! apply-meter cases on real and synthetic grids.

use crate::Analysis;
use crate::analysis::Detection;
use crate::musical::tempo::finalize::{build_timeline, finalize_timeline, prepare_timeline};
use crate::musical::tempo::meter::{MeterEstimate, estimate_meter};
use crate::musical::tempo::tracker::candidates::analyze_periodicity;
use crate::musical::tempo::tracker::events::{ElementEvent, TempoEvents};
use crate::musical::tempo::tracker::{BeatGrid, TrackerTrace, in_frame, trace_tracker};
use crate::musical::tempo::{MeterChange, QuarterAnchor, TempoMap, TempoRegion, TimeSignature};
use crate::musical::tempo::{TrackedBeats, detect_tempo, track_beats};
use crate::rational::Rational32;
use crate::testutil::pipeline;
use crate::util::index::signed;
use notebend_testkit::cases::{self, Input};
use notebend_testkit::{OncePerInput, XorShift64};

fn inputs() -> &'static [Input] {
    &cases::manifest().inputs
}

struct InputTempo {
    tracked: TrackedBeats,
    detected: Option<TempoMap>,
}

/// The tempo stages of `input`, computed once per test process.
fn input_tempo(input: &Input) -> &'static InputTempo {
    static TEMPO: OncePerInput<InputTempo> = OncePerInput::new();
    TEMPO.get_or_init(&input.name, || run_tempo_stages(input))
}

fn run_tempo_stages(input: &Input) -> InputTempo {
    let (det, _) = pipeline(&input.name);
    let (notes, engine) = (&det.notes, &det.engine);
    let tracked = track_beats(notes, engine).unwrap_or_else(|e| panic!("{}: {e}", input.name));
    let detected = detect_tempo(notes, engine).unwrap_or_else(|e| panic!("{}: {e}", input.name));
    InputTempo { tracked, detected }
}

fn selected(fast: bool) -> Vec<&'static Input> {
    inputs().iter().filter(|i| i.fast == fast).collect()
}

/// Invariants: anchors and regions in order, a finite positive tempo, a meter of whole beats.
pub(super) fn check_tempo_map(what: &str, m: &TempoMap) {
    let rebuilt = TempoMap::from_anchors(m.anchors(), m.regions());
    assert!(rebuilt.is_ok(), "{what}: not a valid tempo map: {rebuilt:?}");
    assert!(m.regions().windows(2).all(|w| w[0].start < w[1].start), "{what}: regions in order");
    assert!(m.bpm().is_finite() && m.bpm() > 0.0, "{what}: bpm {}", m.bpm());
    assert!(m.quarter_s() > 0.0 && m.t0().is_finite(), "{what}: quarter length {} / t0 {}", m.quarter_s(), m.t0());
    assert!(!m.meter().is_empty(), "{what}: no meter");
    for c in m.meter() {
        assert!([1, 2, 4, 8, 16].contains(&c.signature.denominator()), "{what}: meter {c:?}");
    }
    assert!(m.meter().windows(2).all(|w| w[0].position < w[1].position), "{what}: meter changes in order");
}

/// The seconds per quarter over the whole of `anchors`.
fn mean_quarter_s(anchors: &[QuarterAnchor]) -> f64 {
    let (a, b) = (&anchors[0], &anchors[anchors.len() - 1]);
    (b.time - a.time) / (b.quarter - a.quarter).to_f64()
}

/// The quarter position at time `t`, interpolated linearly between `anchors` (sorted by time).
fn quarter_at(anchors: &[QuarterAnchor], t: f64) -> f64 {
    let i = anchors.partition_point(|a| a.time <= t).clamp(1, anchors.len() - 1);
    let (a, b) = (&anchors[i - 1], &anchors[i]);
    let (qa, qb) = (a.quarter.to_f64(), b.quarter.to_f64());
    if b.time <= a.time {
        return qb;
    }
    qa + (qb - qa) * (t - a.time) / (b.time - a.time)
}

/// Mean seconds per quarter of `before` and `after` over `after`'s span (`before` extrapolated
/// past its ends: a meter can move the first anchor).
fn mean_quarter_s_over(after: &[QuarterAnchor], before: &[QuarterAnchor]) -> (f64, f64) {
    let (t0, t1) = (after[0].time, after[after.len() - 1].time);
    let per_quarter = |m: &[QuarterAnchor]| (t1 - t0) / (quarter_at(m, t1) - quarter_at(m, t0));
    (per_quarter(before), per_quarter(after))
}

fn check_tempo_stages(input: &Input) {
    let name = &input.name;
    let InputTempo { tracked: TrackedBeats { events, grid }, detected } = input_tempo(input);
    match grid {
        Some(BeatGrid { anchors, regions }) => {
            let n_onsets = events.onsets.len();
            assert!(n_onsets >= 2, "{name}: a grid from {n_onsets} onsets");
            let map = detected.as_ref().unwrap_or_else(|| panic!("{name}: a beat grid but no tempo map"));
            check_tempo_map(name, map);
            // `detect_tempo` is the tracked beats, finalized.
            let finalized = finalize_timeline(anchors, regions, &events.elements).unwrap().to_tempo_map();
            assert_eq!(&finalized, map, "{name}: the stages compose to detect_tempo");
            // Tracker grid: valid anchors and regions.
            assert!(TempoMap::from_anchors(anchors, regions).is_ok(), "{name}: the tracker's grid");
            assert!(regions.windows(2).all(|w| w[0].start < w[1].start), "{name}: tracker regions in order");
            // A constant tempo keeps only two anchors.
            assert!(anchors.len() > 2 || regions.len() == 1, "{name}: a constant tempo with {} regions", regions.len());
            let bpm = 60.0 / mean_quarter_s(anchors);
            assert!((20.0..=400.0).contains(&bpm), "{name}: the grid's mean tempo {bpm}");
            for e in &events.elements {
                assert!(
                    e.time.is_finite() && e.duration >= 0.0 && e.energy.is_finite() && e.energy >= 0.0,
                    "{name}: {e:?}"
                );
                assert!(e.pitch.is_none_or(f64::is_finite), "{name}: event pitch {:?}", e.pitch);
            }
        }
        None => assert!(detected.is_none(), "{name}: detect_tempo found a tempo the tracker did not"),
    }
}

#[test]
fn detected_tempo_maps_are_valid() {
    let ks = selected(true);
    assert!(!ks.is_empty());
    ks.into_iter().for_each(check_tempo_stages);
}

#[test]
#[ignore = "slow inputs (run with --include-ignored)"]
fn detected_tempo_maps_are_valid_on_slow_inputs() {
    let ks = selected(false);
    assert!(!ks.is_empty());
    ks.into_iter().for_each(check_tempo_stages);
}

fn q(n: i64) -> Rational32 {
    Rational32::int(i32::try_from(n).expect("a small quarter"))
}

fn region(start: i64, sub: i64) -> TempoRegion {
    TempoRegion { start: q(start), subdivision: q(sub) }
}

fn signature(num: i32, den: i32) -> TimeSignature {
    TimeSignature::new(num, den).unwrap()
}

struct InputGrid {
    name: String,
    anchors: Vec<QuarterAnchor>,
    regions: Vec<TempoRegion>,
    events: Vec<ElementEvent>,
}

#[derive(Clone, Copy)]
enum Meter {
    Estimate,
    /// Left at 4/4; the events are unused.
    CommonTime,
}

enum Op {
    Finalize { events: Vec<ElementEvent>, meter: Meter },
    ApplyMeter { downbeat: f64, signature: TimeSignature, ratio: Rational32 },
    Estimate { events: Vec<ElementEvent> },
}

struct Case {
    label: String,
    anchors: Vec<QuarterAnchor>,
    regions: Vec<TempoRegion>,
    op: Op,
}

/// Synthetic anchors: `n` a quarter apart from `t0`, `period` s per quarter growing by `drift`,
/// each moved by up to `jitter` s.
struct SynthGrid {
    n: usize,
    period: f64,
    jitter: f64,
    t0: f64,
    drift: f64,
}

impl SynthGrid {
    fn anchors(&self, rng: &mut XorShift64) -> Vec<QuarterAnchor> {
        let mut out = Vec::with_capacity(self.n);
        let mut t = self.t0;
        for k in (0i64..).take(self.n) {
            out.push(QuarterAnchor { quarter: q(k), time: t + rng.uniform(-self.jitter, self.jitter) });
            t += self.period * (1.0 + self.drift * k as f64);
        }
        out
    }
}

/// The events of `r` stretched by `scale` and moved by `shift` seconds.
fn events_from(r: &InputGrid, scale: f64, shift: f64) -> Vec<ElementEvent> {
    r.events
        .iter()
        .map(|e| ElementEvent { time: e.time * scale + shift, duration: e.duration * scale, ..e.clone() })
        .collect()
}

/// The cases on the grids `refs` and on synthetic grids: finalizing, applying a meter, and
/// estimating one.
fn library(refs: &[InputGrid]) -> Vec<Case> {
    let mut rng = XorShift64::new(0x7_0000_0000_0007);
    let mut cases = finalize_cases(refs);
    cases.extend(synth_finalize_cases(&mut rng, refs));
    cases.extend(meter_cases(refs));
    cases.extend(synth_meter_cases(&mut rng));
    cases
}

/// Each grid finalized as tracked with the meter left at 4/4, and as one region.
fn finalize_cases(refs: &[InputGrid]) -> Vec<Case> {
    let mut cases = Vec::new();
    for r in refs {
        let fin = |label: &str, regions: Vec<TempoRegion>, meter: Meter| Case {
            label: format!("{}/{label}", r.name),
            anchors: r.anchors.clone(),
            regions,
            op: Op::Finalize { events: r.events.clone(), meter },
        };
        cases.push(fin("orig_nontonal", r.regions.clone(), Meter::CommonTime));
        if r.anchors.len() >= 3 {
            cases.push(fin("one_region", r.regions[..1].to_vec(), Meter::Estimate));
            let sub2 = TempoRegion { start: r.regions[0].start, subdivision: q(2) };
            cases.push(fin("one_region_sub2", vec![sub2], Meter::Estimate));
        }
    }
    cases
}

/// Synthetic grids with the events of one of `refs`, stretched and moved: finalized, and their
/// meter estimated.
fn synth_finalize_cases(rng: &mut XorShift64, refs: &[InputGrid]) -> Vec<Case> {
    let mut cases = Vec::new();
    for i in 0..24 {
        let grid = SynthGrid {
            period: *rng.choose(&[0.3, 0.42, 0.5, 0.61, 0.75, 0.9]),
            n: *rng.choose(&[3, 4, 6, 10, 20, 40]),
            jitter: *rng.choose(&[0.0, 0.002, 0.01, 0.04]),
            drift: *rng.choose(&[0.0, 0.0, 0.003, -0.004, 0.02]),
            t0: rng.uniform(-0.2, 0.6),
        };
        let anchors = grid.anchors(rng);
        let mut regions = vec![region(0, *rng.choose(&[2, 3]))];
        if grid.n >= 10 && rng.chance(0.5) {
            regions.push(region(signed(grid.n / 2), *rng.choose(&[2, 3, 4, 1])));
        }
        let r = rng.choose(refs);
        let scale = *rng.choose(&[0.5, 1.0, 1.3, 2.0]);
        let events = events_from(r, scale, rng.uniform(-0.3, 0.3));
        cases.push(Case {
            label: format!("synth{i} (events of {} x{scale})", r.name),
            anchors: anchors.clone(),
            regions: regions.clone(),
            op: Op::Finalize { events: events.clone(), meter: Meter::Estimate },
        });
        cases.push(Case { label: format!("synth{i}/est"), anchors, regions, op: Op::Estimate { events } });
    }
    cases
}

/// Meters applied to each grid of `refs`, from downbeats at 0 s, just after its first anchor and
/// on its third.
fn meter_cases(refs: &[InputGrid]) -> Vec<Case> {
    let meters = [(4, 4, q(2)), (4, 4, Rational32::new(1, 2)), (3, 4, q(1)), (6, 8, q(1)), (2, 4, q(2))];
    let mut cases = Vec::new();
    for r in refs {
        let a = &r.anchors;
        for &(num, den, ratio) in &meters {
            for downbeat in [0.0, a[0].time + 0.05, a[2.min(a.len() - 1)].time] {
                cases.push(Case {
                    label: format!("{}/meter{num}_{den}_{ratio}_{downbeat:.3}", r.name),
                    anchors: a.clone(),
                    regions: r.regions.clone(),
                    op: Op::ApplyMeter { downbeat, signature: signature(num, den), ratio },
                });
            }
        }
    }
    cases
}

/// Meters applied to synthetic grids.
fn synth_meter_cases(rng: &mut XorShift64) -> Vec<Case> {
    let meters = [(4, 4, q(2)), (4, 4, Rational32::new(1, 2)), (4, 8, q(1)), (3, 4, q(2))];
    let mut cases = Vec::new();
    for i in 0..16 {
        let grid = SynthGrid {
            n: *rng.choose(&[3, 8, 16, 30]),
            period: *rng.choose(&[0.35, 0.5, 0.7]),
            drift: *rng.choose(&[0.0, 0.01]),
            jitter: 0.01,
            t0: 0.2,
        };
        let anchors = grid.anchors(rng);
        let mut regions = vec![region(0, 2)];
        if grid.n >= 16 && rng.chance(0.6) {
            regions.push(region(signed(grid.n / 2) + *rng.choose(&[0, 1]), *rng.choose(&[2, 3])));
        }
        let &(num, den, ratio) = rng.choose(&meters);
        let downbeat = *rng.choose(&[0.0, anchors[1].time, anchors[0].time - 0.3]);
        cases.push(Case {
            label: format!("synthm{i}"),
            anchors,
            regions,
            op: Op::ApplyMeter { downbeat, signature: signature(num, den), ratio },
        });
    }
    cases
}

enum Outcome {
    Map(TempoMap),
    Meter(MeterEstimate),
}

fn run_case(c: &Case) -> crate::error::Result<Outcome> {
    match &c.op {
        Op::Finalize { events, meter: Meter::Estimate } => {
            Ok(Outcome::Map(finalize_timeline(&c.anchors, &c.regions, events)?.to_tempo_map()))
        }
        Op::Finalize { meter: Meter::CommonTime, .. } => {
            let mut timeline = prepare_timeline(&c.anchors, &c.regions)?;
            timeline.refine()?;
            Ok(Outcome::Map(timeline.to_tempo_map()))
        }
        Op::ApplyMeter { downbeat, signature, ratio } => {
            let mut timeline = build_timeline(&c.anchors, &c.regions)?;
            timeline.apply_meter(*downbeat, *signature, *ratio)?;
            timeline.refine()?;
            Ok(Outcome::Map(timeline.to_tempo_map()))
        }
        Op::Estimate { events } => {
            let timeline = build_timeline(&c.anchors, &c.regions)?;
            Ok(Outcome::Meter(estimate_meter(events, &timeline, 30.0)?))
        }
    }
}

/// A valid tempo map, or a meter of whole beats.
fn check_case(c: &Case) {
    let what = &c.label;
    match run_case(c).unwrap_or_else(|e| panic!("{what}: {e}")) {
        Outcome::Map(m) => {
            check_tempo_map(what, &m);
            match &c.op {
                Op::Finalize { meter: Meter::CommonTime, .. } => {
                    assert_eq!(m.meter(), [MeterChange::COMMON_TIME], "{what}: the meter is left at 4/4");
                }
                Op::ApplyMeter { signature, ratio, .. } => {
                    assert_eq!(m.meter().len(), 1, "{what}: one meter");
                    assert_eq!(m.meter()[0].signature, *signature, "{what}: the meter applied");
                    // The quarters are rescaled by the ratio and the change of the beat unit.
                    let scale = (*ratio * 4 / signature.denominator()).to_f64();
                    let (before, after) = mean_quarter_s_over(m.anchors(), &c.anchors);
                    assert!((before / after / scale - 1.0).abs() < 0.05, "{what}: quarter {before} s became {after} s");
                }
                _ => {}
            }
        }
        Outcome::Meter(m) => {
            assert_eq!(m.signature.denominator(), 4, "{what}: meter {:?}", m.signature);
            assert!(m.downbeat.is_finite(), "{what}: downbeat {}", m.downbeat);
        }
    }
}

/// The grids of the `inputs` that have one, with the events' energies zeroed.
fn grids_of(inputs: &[&Input]) -> Vec<InputGrid> {
    inputs
        .iter()
        .filter_map(|input| {
            let TrackedBeats { events, grid } = &input_tempo(input).tracked;
            let BeatGrid { anchors, regions } = grid.as_ref()?;
            Some(InputGrid {
                name: input.name.clone(),
                anchors: anchors.clone(),
                regions: regions.clone(),
                events: events.elements.iter().map(|e| ElementEvent { energy: 0.0, ..e.clone() }).collect(),
            })
        })
        .collect()
}

fn check_library(inputs: &[&Input]) {
    let refs = grids_of(inputs);
    assert!(!refs.is_empty(), "no input has a tempo timeline");
    let cases = library(&refs);
    cases.iter().for_each(check_case);
    eprintln!("{} library cases ok", cases.len());
}

#[test]
fn library_cases_give_valid_maps() {
    check_library(&selected(true));
}

#[test]
#[ignore = "slow: all inputs (run with --include-ignored)"]
fn library_cases_on_all_inputs_give_valid_maps() {
    let all: Vec<&Input> = inputs().iter().collect();
    check_library(&all);
}

/// Anchors as `(quarter, seconds)`, and the quarters per counted beat (a dotted quarter in compound
/// meters).
struct CountedMap {
    anchors: Vec<(f64, f64)>,
    first_beat_q: f64,
    beat_q: f64,
}

impl CountedMap {
    fn of(m: &TempoMap) -> CountedMap {
        let anchors = m.anchors().iter().map(|a| (a.quarter.to_f64(), a.time)).collect();
        let (first_beat_q, beat_q) = m.meter().first().map_or((0.0, 1.0), |c| {
            let (num, den) = (c.signature.numerator(), c.signature.denominator());
            let compound = den == 8 && num % 3 == 0 && num > 3;
            (c.position.to_f64(), if compound { 12.0 / f64::from(den) } else { 4.0 / f64::from(den) })
        });
        CountedMap { anchors, first_beat_q, beat_q }
    }

    /// Linear interpolation in `key`, extrapolated past the ends, returning `value`.
    fn interpolate(&self, x: f64, key: fn(&(f64, f64)) -> f64, value: fn(&(f64, f64)) -> f64) -> f64 {
        let i = self.anchors.partition_point(|a| key(a) <= x).clamp(1, self.anchors.len() - 1) - 1;
        let (a, b) = (&self.anchors[i], &self.anchors[i + 1]);
        value(a) + (x - key(a)) * (value(b) - value(a)) / (key(b) - key(a))
    }

    fn quarter_at(&self, t: f64) -> f64 {
        self.interpolate(t, |a| a.1, |a| a.0)
    }

    fn time_at(&self, q: f64) -> f64 {
        self.interpolate(q, |a| a.0, |a| a.1)
    }

    /// Counted beats per minute from `t0` to `t1`.
    fn bpm_between(&self, t0: f64, t1: f64) -> f64 {
        60.0 * (self.quarter_at(t1) - self.quarter_at(t0)) / self.beat_q / (t1 - t0)
    }

    /// The counted beats from `t0` to `t1`.
    fn beats(&self, t0: f64, t1: f64) -> Vec<f64> {
        let k0 = ((self.quarter_at(t0) - self.first_beat_q) / self.beat_q).ceil() as i64;
        let k1 = ((self.quarter_at(t1) - self.first_beat_q) / self.beat_q).floor() as i64;
        (k0..=k1).map(|k| self.time_at(self.first_beat_q + k as f64 * self.beat_q)).collect()
    }
}

/// The F-measure at ±70 ms of `found` against `reference` (both in order).
fn beat_f(reference: &[f64], found: &[f64]) -> f64 {
    if reference.is_empty() && found.is_empty() {
        return 1.0;
    }
    let (mut matched, mut j) = (0usize, 0usize);
    for &t in reference {
        while j < found.len() && found[j] < t - 0.07 {
            j += 1;
        }
        if j < found.len() && found[j] <= t + 0.07 {
            matched += 1;
            j += 1;
        }
    }
    2.0 * matched as f64 / (reference.len() + found.len()) as f64
}

/// Agreement of an input's map with the map of the same events moved or re-timed.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Agreement {
    /// Neither has a tempo.
    NoTempo,
    /// Only one has a tempo.
    Lost,
    /// Both have a tempo: within 4 %, and beat F-measure (0.9 or more keeps the beats).
    Both { tempo_kept: bool, beat_f: f64 },
}

impl Agreement {
    fn tempo_kept(self) -> bool {
        matches!(self, Agreement::Both { tempo_kept: true, .. })
    }

    fn beats_kept(self) -> bool {
        matches!(self, Agreement::Both { beat_f, .. } if beat_f >= 0.9)
    }

    /// Neither has a tempo, or both tempo and beats are kept.
    fn kept(self) -> bool {
        self == Agreement::NoTempo || (self.tempo_kept() && self.beats_kept())
    }
}

/// A move by `shift` s (silence first) and a speed-up by `speed`.
#[derive(Clone, Copy, Debug)]
struct Retiming {
    shift: f64,
    speed: f64,
}

impl Retiming {
    fn shift(shift: f64) -> Retiming {
        Retiming { shift, speed: 1.0 }
    }

    /// Where time `t` (s) goes.
    fn at(self, t: f64) -> f64 {
        t / self.speed + self.shift
    }

    /// Where time `t` (s) came from.
    fn back(self, t: f64) -> f64 {
        (t - self.shift) * self.speed
    }
}

/// Tempo events with the length (s) of their audio.
struct Performance {
    events: TempoEvents,
    duration_s: f64,
}

impl Performance {
    /// The tempo events of `det`.
    fn of(det: &Detection) -> Performance {
        Performance::with_events(track_beats(&det.notes, &det.engine).unwrap().events, det)
    }

    /// `events`, over the audio of `det`.
    fn with_events(events: TempoEvents, det: &Detection) -> Performance {
        Performance { events, duration_s: det.engine.n_samples as f64 / det.engine.sr }
    }

    /// The same events and audio, retimed by `r`.
    fn retimed(&self, r: Retiming) -> Performance {
        Performance { events: self.events.retimed(|t| r.at(t)), duration_s: r.at(self.duration_s) }
    }

    /// The tempo map the tracker finds.
    fn map(&self) -> Option<TempoMap> {
        let grid = crate::musical::tempo::beat_grid(&self.events, self.duration_s).unwrap()?;
        Some(finalize_timeline(&grid.anchors, &grid.regions, &self.events.elements).unwrap().to_tempo_map())
    }
}

/// The map of notes moved by `shift` s (silence first) is the original map, moved as much.
fn check_map_moves_with_its_notes(input: &Input, shift: f64) {
    let name = &input.name;
    let (det, _) = pipeline(name);
    let performance = Performance::with_events(input_tempo(input).tracked.events.clone(), det);
    let original = performance.map();
    let moved = performance.retimed(Retiming::shift(shift)).map();
    let (Some(original), Some(moved)) = (&original, &moved) else {
        assert_eq!(original.is_some(), moved.is_some(), "{name}: a tempo only one way after {shift} s");
        return;
    };
    assert_eq!((original.regions(), original.meter()), (moved.regions(), moved.meter()), "{name}: after {shift} s");
    assert_eq!(original.anchors().len(), moved.anchors().len(), "{name}: anchors after {shift} s");
    for (a, b) in original.anchors().iter().zip(moved.anchors()) {
        assert!(
            a.quarter == b.quarter && (b.time - shift - a.time).abs() < 1e-6,
            "{name}: after {shift} s: {a:?} {b:?}"
        );
    }
}

#[test]
fn tempo_maps_move_with_their_notes() {
    for input in selected(true) {
        for shift in [0.0013, 0.0731, 0.25, 1.37] {
            check_map_moves_with_its_notes(input, shift);
        }
    }
}

/// [`Agreement`] of the map of `original` with the map of `varied`, its events retimed by `r`.
fn agreement(original: &Performance, varied: &Performance, r: Retiming) -> Agreement {
    match (original.map(), varied.map()) {
        (None, None) => Agreement::NoTempo,
        (Some(was), Some(is)) => {
            let (was, is) = (CountedMap::of(&was), CountedMap::of(&is));
            let duration_s = original.duration_s;
            let must_be = was.bpm_between(0.0, duration_s) * r.speed;
            let bpm = is.bpm_between(r.at(0.0), r.at(duration_s));
            let reference = was.beats(0.0, duration_s);
            let found: Vec<f64> =
                is.beats(r.at(-0.07), r.at(duration_s + 0.07)).into_iter().map(|t| r.back(t)).collect();
            Agreement::Both { tempo_kept: (bpm / must_be - 1.0).abs() <= 0.04, beat_f: beat_f(&reference, &found) }
        }
        _ => Agreement::Lost,
    }
}

/// The audio files listed in `NOTEBEND_TEMPO_DELTA_INPUTS`, one a line; `None` when it is unset.
fn delta_inputs() -> Option<Vec<String>> {
    let list = std::env::var("NOTEBEND_TEMPO_DELTA_INPUTS").ok()?;
    let text = std::fs::read_to_string(list).unwrap();
    Some(text.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect())
}

fn detect_path(path: &str) -> Analysis {
    crate::detect_file(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Diagnostic: share of inputs (paths in `NOTEBEND_TEMPO_DELTA_INPUTS`, one a line) whose tempo and
/// beats survive small shifts or speed changes. The notes are retimed, not re-detected.
#[test]
#[ignore = "diagnostic: NOTEBEND_TEMPO_DELTA_INPUTS names a list of audio files"]
fn tempo_under_small_changes_of_the_detected_notes() {
    let Some(paths) = delta_inputs() else { return };
    let speed = |speed: f64| Retiming { shift: 0.0, speed };
    let variations: Vec<(String, Retiming)> = [0.001, 0.0037, 0.011, 0.07, 0.13, 0.31]
        .iter()
        .map(|&s| (format!("shift {s}"), Retiming::shift(s)))
        .chain([
            ("speed 160/147".to_string(), speed(160.0 / 147.0)),
            ("speed 147/160".to_string(), speed(147.0 / 160.0)),
        ])
        .collect();
    let rows: Vec<Vec<Agreement>> = crate::util::par::map(paths.len(), |i| {
        let performance = Performance::of(&detect_path(&paths[i]).detection);
        variations.iter().map(|&(_, r)| agreement(&performance, &performance.retimed(r), r)).collect()
    });
    for (v, (name, _)) in variations.iter().enumerate() {
        let of: Vec<Agreement> = rows.iter().map(|r| r[v]).collect();
        let no_tempo = of.iter().filter(|a| **a == Agreement::NoTempo).count();
        let checked = (of.len() - no_tempo).max(1) as f64;
        let share = |f: fn(Agreement) -> bool| of.iter().filter(|a| f(**a)).count() as f64 / checked;
        eprintln!(
            "delta: {name}: {} checked, {no_tempo} without a tempo: tempo kept {:.3}, beats kept {:.3}",
            of.len() - no_tempo,
            share(Agreement::tempo_kept),
            share(Agreement::beats_kept),
        );
    }
    for (path, row) in paths.iter().zip(&rows) {
        let flips: Vec<String> = row
            .iter()
            .zip(&variations)
            .filter(|(a, _)| !a.kept())
            .map(|(a, (name, _))| match a {
                Agreement::Both { tempo_kept, beat_f } => format!("{name}: tempo {tempo_kept} F {beat_f:.2}"),
                _ => format!("{name}: {a:?}"),
            })
            .collect();
        if !flips.is_empty() {
            eprintln!("delta: {path}: {}", flips.join("; "));
        }
    }
}

/// The tracker's decisions on an input as is and changed, and the agreement of their maps.
struct TracePair {
    before: TrackerTrace,
    after: TrackerTrace,
    agreement: Agreement,
}

/// The tracker's decisions on the onsets of `p`, in the tracker's frame (from the first onset).
fn trace(p: &Performance) -> TrackerTrace {
    let Some((onsets, duration_s, _)) = in_frame(&p.events.onsets, p.duration_s) else {
        return TrackerTrace::default();
    };
    analyze_periodicity(&onsets, duration_s).unwrap().map(|p| trace_tracker(p).unwrap()).unwrap_or_default()
}

/// [`TracePair`] of the notes of `analysis`, and the same notes retimed by `r`.
fn trace_retiming(analysis: &Analysis, r: Retiming) -> TracePair {
    let original = Performance::of(&analysis.detection);
    let varied = original.retimed(r);
    TracePair { before: trace(&original), after: trace(&varied), agreement: agreement(&original, &varied, r) }
}

/// [`TracePair`] of the notes of `analysis`, and the notes detected in its audio with `shift` s of
/// silence put first (rounded to whole frames).
fn trace_audio_shift(analysis: &Analysis, shift: f64) -> TracePair {
    let original = Performance::of(&analysis.detection);
    let mut audio = analysis.detection.audio.clone();
    let frames = (shift * f64::from(audio.sr)).round() as usize;
    audio.mono.splice(0..0, std::iter::repeat_n(0.0, frames));
    audio.samples.splice(0..0, std::iter::repeat_n(0.0, frames * audio.n_channels));
    let shift = frames as f64 / f64::from(audio.sr);
    let moved = Performance::of(&crate::analysis::detect(audio).unwrap());
    let agreement = agreement(&original, &moved, Retiming::shift(shift));
    TracePair { before: trace(&original), after: trace(&moved), agreement }
}

/// The BPM candidates of `t`, divided by `speed`.
fn candidates(t: &TrackerTrace, speed: f64) -> Vec<f64> {
    t.bpm_candidates.iter().map(|&x| x / speed).collect()
}

/// The first of the tracker's decisions that differs between the two sides of `t` (the second
/// sped up by `speed`), or how the map was kept.
fn first_difference(t: &TracePair, speed: f64) -> &'static str {
    let close = |a: f64, b: f64, tol: f64| (a / b - 1.0).abs() <= tol;
    let (ca, cb) = (candidates(&t.before, 1.0), candidates(&t.after, speed));
    let best_same = match (t.before.bpm_best, t.after.bpm_best) {
        (Some(x), Some(y)) => close(x, y / speed, 0.03),
        (None, None) => true,
        _ => false,
    };
    if t.agreement.kept() {
        return if best_same { "kept" } else { "kept, other tempo" };
    }
    // Whether a tempo is among both sides' candidates, up to octaves and thirds.
    let offered = |bpm: Option<f64>| {
        bpm.is_some_and(|x| {
            let near = |c: &f64| [1.0, 2.0, 0.5, 3.0, 1.0 / 3.0].iter().any(|k| close(x, c * k, 0.06));
            ca.iter().any(near) && cb.iter().any(|c| near(&(c * speed)))
        })
    };
    if !best_same {
        return if offered(t.before.bpm_best) && offered(t.after.bpm_best.map(|x| x / speed)) {
            "choice among the same candidates"
        } else {
            "candidate missing"
        };
    }
    let cands_same = ca.len() == cb.len() && ca.iter().zip(&cb).all(|(x, y)| close(*x, *y, 0.02));
    if !cands_same {
        "same tempo, other candidates"
    } else if t.before.segments.len() != t.after.segments.len() {
        "same tempo, other segments"
    } else {
        "same tempo, other beats"
    }
}

/// Diagnostic: tracker decisions per input, as is and moved by `NOTEBEND_TEMPO_DELTA_S` (1 ms by
/// default) and sped up by `NOTEBEND_TEMPO_DELTA_SPEED`, or detected again with
/// `NOTEBEND_TEMPO_AUDIO_SHIFT` s of silence first.
#[test]
#[ignore = "diagnostic: NOTEBEND_TEMPO_DELTA_INPUTS names a list of audio files"]
fn tracker_decisions_under_a_small_shift() {
    let Some(paths) = delta_inputs() else { return };
    let env = |name: &str| std::env::var(name).ok().map(|s| s.parse::<f64>().unwrap());
    let delta = env("NOTEBEND_TEMPO_DELTA_S").unwrap_or(0.001);
    let speed = env("NOTEBEND_TEMPO_DELTA_SPEED").unwrap_or(1.0);
    let audio_shift = env("NOTEBEND_TEMPO_AUDIO_SHIFT");
    let traces: Vec<TracePair> = crate::util::par::map(paths.len(), |i| {
        let analysis = detect_path(&paths[i]);
        match audio_shift {
            Some(shift) => trace_audio_shift(&analysis, shift),
            None => trace_retiming(&analysis, Retiming { shift: delta, speed }),
        }
    });
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for (path, t) in paths.iter().zip(&traces) {
        let first = first_difference(t, speed);
        *counts.entry(first).or_default() += 1;
        if first != "kept" {
            let name = path.rsplit('/').next().unwrap_or(path);
            let (ca, cb) = (candidates(&t.before, 1.0), candidates(&t.after, speed));
            eprintln!(
                "trace: {name}: {first}: {:?}\n  cands {ca:.1?} / {cb:.1?}\n  best {:?} / {:?}\n  segs {:.2?}\n     / {:.2?}",
                t.agreement, t.before.bpm_best, t.after.bpm_best, t.before.segments, t.after.segments
            );
        }
    }
    eprintln!("trace: first difference: {counts:?}");
}
