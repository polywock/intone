//! Segments of a block's frame curves: voiced, energy, silence and sibilant runs, and pitch
//! changes.

use super::envelope::level_peaks;
use super::result::SepFlags;
use super::sep_store::{SepId, SepStore, new_separation};
use crate::dsp::{GRID_RATE, Passes, PoleEdge, VOICED_Q, grid_point, smooth_one_pole};
use crate::util::index::{clamp_to_len, signed};

/// Floor of the pitch stability a sibilant region's high-band share is measured against.
const MIN_STABILITY: f64 = 0.6;
/// A sibilant region ends once the high-band share falls this far below the stability.
const RUN_END_EXCESS: f64 = 0.05;
/// No pitch change is placed this close (seconds) to the edges of a voiced run.
const PITCH_CHANGE_EDGE_S: f64 = 0.05;
/// The window (grid points, about 23 ms) the cents change is measured over for pitch changes.
const PITCH_CHANGE_WINDOW_POINTS: usize = 10;
/// A pitch change needs its smoothed cents change to swing by more than this (semitones).
const MIN_PITCH_CHANGE_SWING: f64 = 0.1;

/// Time of point `pos` of a curve with `rate` points per second.
fn point_time(pos: usize, rate: f64) -> f64 {
    pos as f64 / rate
}

/// What a segment was found in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SegmentKind {
    Silence,
    Sibilant,
    Energy,
    Pitched,
}

impl SegmentKind {
    /// Energy and pitched segments.
    pub(super) fn carries_energy(self) -> bool {
        matches!(self, SegmentKind::Energy | SegmentKind::Pitched)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SegmentPitch {
    pub(super) f0: f64,
    /// Time of the frame that fixed the pitch; period tracking starts there.
    pub(super) anchor: f64,
}

/// A stretch of a block (s) from one segmentation.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Segment {
    pub(super) start: f64,
    pub(super) end: f64,
    pub(super) kind: SegmentKind,
    /// Span claimed among neighbors (initially `start..end`).
    pub(super) ext_start: f64,
    pub(super) ext_end: f64,
    pub(super) pitch: Option<SegmentPitch>,
    pub(super) separation: Option<SepId>,
}

impl Segment {
    pub(super) fn new(t0: f64, t1: f64, kind: SegmentKind) -> Segment {
        Segment { start: t0, end: t1, kind, ext_start: t0, ext_end: t1, pitch: None, separation: None }
    }
}

/// Grid point where a hysteresis run starts or ends.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Boundary {
    at: usize,
    starts_run: bool,
}

/// On/off hysteresis on the ratio of a short to a long smoothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Hysteresis {
    /// Runs shorter than this (s) are dropped; below twice this they need a clear peak.
    pub(super) min_dur: f64,
    /// On while the ratio is at least this...
    pub(super) on: f64,
    /// ...and both smoothings are at least `threshold`.
    pub(super) threshold: f64,
    pub(super) min_peak: f64,
    /// The time constants (points) of the short and the long smoothing.
    pub(super) t_short: f64,
    pub(super) t_long: f64,
}

/// A raw transition at grid point `at`; `ratio` is the trough before a rise, the peak before a
/// fall.
#[derive(Clone, Copy, Debug)]
struct Transition {
    at: usize,
    rises: bool,
    ratio: f64,
}

/// A run whose trough reaches this fraction of its peak has no clear peak.
const MERGE_CAP: f64 = 0.8;

impl Hysteresis {
    /// Whether the run from `rise` to `end` is too short: under `min_len` points, or under twice
    /// that without a clear peak.
    fn is_too_short(&self, rise: Transition, end: usize, peak: f64, min_len: f64) -> bool {
        let length = (end - rise.at) as f64;
        length < min_len || (length < 2.0 * min_len && (peak < self.min_peak || rise.ratio / peak > MERGE_CAP))
    }
}

/// Whether the run from `rise` follows the one ended at `fall` within `2 * min_len` points, with
/// no clear dip between.
fn follows_without_dip(fall: Transition, rise: Transition, peak: f64, min_len: f64) -> bool {
    ((rise.at - fall.at) as f64) < 2.0 * min_len
        && (rise.ratio / peak > MERGE_CAP || rise.ratio / fall.ratio > MERGE_CAP)
}

/// How a run of the hysteresis ends.
enum RunEnd {
    /// Too short: it is dropped, and its trough carries over to the next rise.
    Dropped { trough: f64 },
    /// Ends after this peak (merged into the run before if it followed closely).
    Kept { peak: f64 },
}

/// Ends the last run in `events` at `end`. Drops it if too short; merges it into the previous run
/// if it follows without a dip.
fn end_run(events: &mut Vec<Transition>, end: usize, peak: f64, h: &Hysteresis, min_len: f64) -> RunEnd {
    // While a run is on, the last event is its rise.
    let Some(&rise) = events.last() else { return RunEnd::Kept { peak } };
    if h.is_too_short(rise, end, peak, min_len) {
        events.pop();
        return RunEnd::Dropped { trough: rise.ratio };
    }
    if let [.., fall, _] = events[..]
        && events.len() >= 3
        && follows_without_dip(fall, rise, peak, min_len)
    {
        events.truncate(events.len() - 2);
        return RunEnd::Kept { peak: peak.max(fall.ratio) };
    }
    RunEnd::Kept { peak }
}

/// The rises and falls of the hysteresis on `short / long`, with short runs dropped and closely
/// following ones merged.
fn transitions(short: &[f64], long: &[f64], h: &Hysteresis, min_len: f64) -> Vec<Transition> {
    let mut events: Vec<Transition> = Vec::new();
    // The ratio's trough and peak since the last transition.
    let (mut lo, mut hi, mut was_on) = (f64::INFINITY, 0.0f64, false);
    for (k, (&s, &l)) in short.iter().zip(long).enumerate() {
        let r = s / l;
        let off = r < h.on || s < h.threshold || l < h.threshold;
        lo = lo.min(r);
        hi = hi.max(r);
        if !was_on && !off {
            events.push(Transition { at: k, rises: true, ratio: lo });
            (lo, hi) = (f64::INFINITY, 0.0);
        } else if was_on && off {
            match end_run(&mut events, k, hi, h, min_len) {
                RunEnd::Dropped { trough } => {
                    lo = lo.min(trough);
                    was_on = false;
                    continue;
                }
                RunEnd::Kept { peak } => events.push(Transition { at: k, rises: false, ratio: peak }),
            }
            (lo, hi) = (f64::INFINITY, 0.0);
        }
        was_on = !off;
    }
    // A run still on at the end is filtered as if it ended there.
    if was_on {
        end_run(&mut events, short.len(), hi, h, min_len);
    }
    events
}

/// The run boundaries of the hysteresis `h` on `curve` (at `rate` points per second).
fn hysteresis_boundaries(curve: &[f64], h: &Hysteresis, rate: f64) -> Vec<Boundary> {
    let short = smooth_one_pole(curve, h.t_short, PoleEdge::Zero, Passes::ForwardBackward);
    let long = smooth_one_pole(&short, h.t_long, PoleEdge::Zero, Passes::ForwardBackward);
    transitions(&short, &long, h, h.min_dur * rate)
        .into_iter()
        .map(|t| Boundary { at: t.at, starts_run: t.rises })
        .collect()
}

/// The grid span `[start, end)` of the run starting at `boundaries[i]`, clamped to `n` points.
fn run_span(boundaries: &[Boundary], i: usize, n: usize) -> (usize, usize) {
    let point = |b: &Boundary| b.at.min(n);
    (point(&boundaries[i]), boundaries.get(i + 1).map_or(n, point))
}

/// Runs started by the boundaries; the last ends at the final point of `n`.
fn runs(boundaries: &[Boundary], n: usize, rate: f64, kind: SegmentKind) -> Vec<Segment> {
    let mut out = Vec::new();
    for (i, b) in boundaries.iter().enumerate().filter(|(_, b)| b.starts_run) {
        // A boundary lies on one of the `n` points, so `n >= 1` here.
        let end = boundaries.get(i + 1).map_or(n - 1, |next| next.at);
        out.push(Segment::new(point_time(b.at, rate), point_time(end, rate), kind));
    }
    out
}

/// Splits voiced runs where the quality curve dips.
struct DipSplitter<'a> {
    q_raw: &'a [f64],
    /// The quality smoothed separately over each run.
    q_smooth: Vec<f64>,
    t_q: f64,
    /// Min distance (points) of a split from the run's ends (41 ms).
    margin: usize,
    /// Half-width (points) of the raw-minimum search near a dip (21 ms).
    half_width: usize,
}

/// Clear dip: raw minimum this far below the smoothed quality...
const DIP_BELOW_SMOOTHED: f64 = 0.02;
/// ...or raw swing this large. Failing that, split where raw falls this far below smoothed.
const DIP_SWING: f64 = 0.05;
/// Search reaches this many points less far ahead than behind; symmetric windows lose accuracy.
const DIP_LOOKAHEAD_SHORTFALL: usize = 2;

impl DipSplitter<'_> {
    fn smooth(&mut self, st: usize, en: usize) {
        if st < en {
            let pre = self.q_raw[st] * 0.8;
            let post = self.q_raw[en - 1] * 0.8;
            let sm =
                smooth_one_pole(&self.q_raw[st..en], self.t_q, PoleEdge::Given { pre, post }, Passes::ForwardBackward);
            self.q_smooth[st..en].copy_from_slice(&sm);
        }
    }

    /// Raw minimum near `u` (inside `inner`), if it is a clear dip. Window: `half_width` points
    /// back, [`DIP_LOOKAHEAD_SHORTFALL`] fewer forward.
    fn clear_dip_near(&self, u: usize, inner: &std::ops::Range<usize>) -> Option<usize> {
        let (mut k, mut vmin, mut vmax) = (u, 1.0f64, 0.0f64);
        let from = u - self.half_width;
        let end = (u + self.half_width + 1).saturating_sub(DIP_LOOKAHEAD_SHORTFALL);
        for (j, &v) in (from..).zip(self.q_raw.get(from..end).unwrap_or_default()) {
            if v < vmin {
                vmin = v;
                k = j;
            }
            vmax = vmax.max(v);
        }
        let clear = self.q_smooth[k] - self.q_raw[k] > DIP_BELOW_SMOOTHED || vmax - vmin > DIP_SWING;
        (inner.contains(&k) && clear).then_some(k)
    }

    /// Split point of run `[st, en)`: near the first clear dip, else where raw falls furthest below
    /// smoothed.
    fn dip(&self, st: usize, en: usize) -> Option<usize> {
        let (q_raw, qs) = (self.q_raw, &self.q_smooth);
        let inner = st + self.margin..en.saturating_sub(self.margin);
        if inner.is_empty() {
            return None;
        }
        let (mut max_excess, mut max_pos) = (0.0, inner.start);
        let mut prev_d = qs[inner.start] - qs[inner.start - 1];
        for u in inner.clone() {
            let next_d = if u + 1 < q_raw.len() { qs[u + 1] - qs[u] } else { 0.0 };
            if prev_d <= 0.0
                && next_d > 0.0
                && let Some(k) = self.clear_dip_near(u, &inner)
            {
                return Some(k);
            }
            let d = qs[u] - q_raw[u];
            if d > max_excess {
                max_excess = d;
                max_pos = u;
            }
            prev_d = next_d;
        }
        (max_excess > DIP_SWING).then_some(max_pos)
    }
}

/// Splits each run at its quality dips. Returns the new boundaries and the per-run smoothed
/// quality.
fn split_at_quality_dips(boundaries: &[Boundary], q_raw: &[f64], t_q: f64, rate: f64) -> (Vec<Boundary>, Vec<f64>) {
    let n = q_raw.len();
    let mut splitter = DipSplitter {
        q_raw,
        q_smooth: vec![0.0; n],
        t_q,
        margin: (rate * 0.041) as usize,
        half_width: (rate * 0.021) as usize,
    };
    let mut out = Vec::with_capacity(boundaries.len());
    for (i, &b) in boundaries.iter().enumerate() {
        out.push(b);
        if !b.starts_run {
            continue;
        }
        // Depth first, left part first: each split re-smooths and re-examines the part before it.
        let (mut start, en) = run_span(boundaries, i, n);
        let mut ends = vec![en];
        while let Some(&end) = ends.last() {
            splitter.smooth(start, end);
            if let Some(k) = splitter.dip(start, end) {
                ends.push(k);
                continue;
            }
            ends.pop();
            if !ends.is_empty() {
                out.push(Boundary { at: end, starts_run: true });
            }
            start = end;
        }
    }
    (out, splitter.q_smooth)
}

/// Points below this quality count no energy; a run needs quality above it.
const MIN_RUN_QUALITY: f64 = 0.4;
/// Floor of the quality-weighted energy.
const VOICED_ENERGY_FLOOR: f64 = 1e-5;

/// The settings of [`voiced_segments`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct VoicedSegmentation {
    pub(super) hysteresis: Hysteresis,
    /// Kept if its quality exceeds this fraction of the typical smoothed quality, and
    /// [`MIN_RUN_QUALITY`].
    pub(super) quality_factor: f64,
    /// Time constant (points) of the quality smoothing before the split (none below 1).
    pub(super) t_presmooth: f64,
    /// Time constant (points) of the per-run quality smoothing.
    pub(super) t_q: f64,
}

/// Runs where the quality-weighted energy (less its high-band share) stands out, split at quality
/// dips, kept if clearly voiced. `rate` is points per second.
pub(super) fn voiced_segments(
    rate: f64,
    settings: &VoicedSegmentation,
    amp: &[f64],
    high_share: Option<&[f64]>,
    q: &[f64],
) -> Vec<Segment> {
    let VoicedSegmentation { hysteresis, quality_factor, t_presmooth, t_q } = *settings;
    let n = q.len();
    let e: Vec<f64> = (0..n)
        .map(|k| {
            let v = q[k] * if q[k] < MIN_RUN_QUALITY { VOICED_ENERGY_FLOOR } else { amp[k] };
            let tonal = match high_share {
                Some(hs) if hs[k] > 0.0 => v * (1.0 - hs[k]),
                _ => v,
            };
            tonal.max(VOICED_ENERGY_FLOOR)
        })
        .collect();
    let boundaries = hysteresis_boundaries(&e, &hysteresis, rate);
    let q_raw = if 1.0 < t_presmooth {
        smooth_one_pole(q, t_presmooth, PoleEdge::Zero, Passes::ForwardBackward)
    } else {
        q.to_vec()
    };
    let (mut boundaries, q_smooth) = split_at_quality_dips(&boundaries, &q_raw, t_q, rate);
    let min_quality = (level_peaks(&q_smooth).level * quality_factor).max(MIN_RUN_QUALITY);
    for i in 0..boundaries.len() {
        if boundaries[i].starts_run {
            let (st, en) = run_span(&boundaries, i, n);
            boundaries[i].starts_run = q_raw[st..en.max(st)].iter().any(|&v| v > min_quality);
        }
    }
    runs(&boundaries, n, rate, SegmentKind::Pitched)
}

/// The runs of the hysteresis on the energy itself.
pub(super) fn energy_segments(h: &Hysteresis, energy: &[f64]) -> Vec<Segment> {
    runs(&hysteresis_boundaries(energy, h, GRID_RATE), energy.len(), GRID_RATE, SegmentKind::Energy)
}

/// The activity mask (false inside a silence) and the silences of an energy curve.
pub(super) fn silences(min_s: f64, threshold: f64, energy: &[f64]) -> (Vec<bool>, Vec<Segment>) {
    let x = smooth_one_pole(energy, 5.0, PoleEdge::Hold, Passes::ForwardBackward);
    let n = x.len();
    let mut mask = vec![true; n];
    let mut segs = Vec::new();
    if n == 0 {
        return (mask, segs);
    }
    let mut below = x[0] <= threshold;
    let (mut start, mut up) = (0usize, 0usize);
    let min_len = (min_s * GRID_RATE) as usize;
    let high = 1.5 * threshold;
    for k in 1..n {
        if x[k] > threshold && x[k - 1] <= threshold {
            up = k;
        }
        if !below && x[k - 1] > threshold && x[k] <= threshold {
            start = k;
            below = true;
        } else if below && x[k] > high {
            if up > start + min_len {
                mask[start..up].fill(false);
                segs.push(Segment::new(point_time(start, GRID_RATE), point_time(up, GRID_RATE), SegmentKind::Silence));
            }
            below = false;
        }
    }
    if below && n - start > min_len {
        mask[start..n].fill(false);
        segs.push(Segment::new(point_time(start, GRID_RATE), point_time(n, GRID_RATE), SegmentKind::Silence));
    }
    (mask, segs)
}

/// The settings of [`sibilant_regions`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SibilantRegions {
    /// The time constants (points) of the stability and the high-band share smoothings.
    pub(super) t_stable: f64,
    pub(super) t_share: f64,
    /// Minimum area of the high-band excess.
    pub(super) min_area: f64,
    /// Regions must be longer than this (seconds).
    pub(super) min_s: f64,
}

/// Regions where the high-band share exceeds the floored, smoothed pitch stability, outside voiced
/// and silent frames. `stable_q` is the stable-pitch quality (0 elsewhere).
pub(super) fn sibilant_regions(
    settings: &SibilantRegions,
    high_share: &[f64],
    stable_q: &[f64],
    stability_curve: &[f64],
    mask: &[bool],
) -> Vec<Segment> {
    let SibilantRegions { t_stable, t_share, min_area, min_s } = *settings;
    let floored: Vec<f64> = stability_curve.iter().map(|&x| x.max(MIN_STABILITY)).collect();
    let mut stability = smooth_one_pole(&floored, t_stable, PoleEdge::Hold, Passes::ForwardBackward);
    for (v, &qk) in stability.iter_mut().zip(stable_q) {
        if qk > VOICED_Q {
            *v = 1.0;
        }
    }
    let mut share = smooth_one_pole(high_share, t_share, PoleEdge::Hold, Passes::ForwardBackward);
    for (v, &active) in share.iter_mut().zip(mask) {
        if !active {
            *v = 0.0;
        }
    }
    let excess: Vec<f64> = share.iter().zip(&stability).map(|(&x, &y)| x - y).collect();
    let n = excess.len();
    let mut out = Vec::new();
    if n == 0 {
        return out;
    }
    // A run starts where the excess rises above 0 and ends at its last fall to 0 once it drops
    // below `-RUN_END_EXCESS`.
    let mut active = excess[0] > 0.0;
    let (mut rise, mut fall) = (0usize, 0usize);
    let min_len = (min_s * GRID_RATE) as usize;
    for k in 1..n {
        if excess[k - 1] > 0.0 && excess[k] <= 0.0 {
            fall = k;
        }
        if excess[k - 1] <= 0.0 && !active && excess[k] > 0.0 {
            rise = k;
            active = true;
        }
        if active && excess[k] < -RUN_END_EXCESS {
            // Empty when the last fall came before this run's rise.
            let area: f64 = excess.get(rise..fall).map_or(0.0, |run| run.iter().sum());
            if area > min_area && fall > rise + min_len {
                out.push(Segment::new(point_time(rise, GRID_RATE), point_time(fall, GRID_RATE), SegmentKind::Sibilant));
            }
            active = false;
        }
    }
    if active && excess[rise..].iter().sum::<f64>() > min_area && n - rise > min_len {
        out.push(Segment::new(point_time(rise, GRID_RATE), point_time(n, GRID_RATE), SegmentKind::Sibilant));
    }
    out
}

/// Matching of segment starts to the separations near them.
#[derive(Clone, Copy, Debug)]
pub(super) struct SeparationMatch<'a> {
    pub(super) store: &'a SepStore,
    /// The candidates, ordered by attack time.
    pub(super) separations: &'a [SepId],
    /// Only separations stronger than this match.
    pub(super) min_strength: f64,
    /// Half-width of the search window around a segment start (seconds).
    pub(super) window: f64,
    /// The block's duration (seconds).
    pub(super) dur: f64,
}

impl SeparationMatch<'_> {
    /// Gives each `kind` segment the separation that best explains its start: strongest rise
    /// (high band for sibilants) weighted by closeness, within the window and between midpoints.
    /// `None` if none fits. `segments` must be ordered by start; each separation is used once.
    pub(super) fn assign(&self, segments: &mut [&mut Segment], kind: SegmentKind) {
        let SeparationMatch { store, separations, min_strength, window, dur } = *self;
        let mut j = 0;
        for i in 0..segments.len() {
            if segments[i].kind != kind {
                continue;
            }
            let t = segments[i].start;
            let mut lo = (t - window).max(0.0);
            if i > 0 {
                lo = lo.max((t + segments[i - 1].start) * 0.5);
            }
            let hi = (t + window).min(dur).min((t + segments[i].end) * 0.5);
            let mut best: Option<(SepId, f64)> = None;
            while j < separations.len() {
                let sp = &store[separations[j]];
                if hi < sp.attack_time {
                    break;
                }
                if lo < sp.attack_time && min_strength < sp.strength {
                    let rise = if kind == SegmentKind::Sibilant { sp.high_band_rise } else { sp.energy_rise };
                    let closeness = 1.0 - (t - sp.attack_time).abs() / window;
                    let score = closeness * sp.strength * rise;
                    if best.is_none_or(|(_, s)| s < score) {
                        best = Some((separations[j], score));
                    }
                }
                j += 1;
            }
            segments[i].separation = best.map(|(id, _)| id);
        }
    }
}

/// Clears the edges of a run of points where pitch changes are allowed: all of it when shorter
/// than `edge` points, else `edge` points (a third of it, when shorter than `3 * edge`) at each
/// end.
fn trim_run(run: &mut [bool], edge: usize) {
    let length = run.len();
    if length < edge {
        run.fill(false);
    } else {
        let trim = if length < 3 * edge { length / 3 } else { edge };
        run[..trim].fill(false);
        run[length - trim..].fill(false);
    }
}

/// Where pitch changes may go: inside stable voiced runs, away from their edges and from the tail
/// handed to a separated successor.
fn pitch_change_allowed(stable_q: &[f64], segments: &[Segment]) -> Vec<bool> {
    let n = stable_q.len();
    let edge = (PITCH_CHANGE_EDGE_S * GRID_RATE) as usize;
    let mut allowed: Vec<bool> = stable_q.iter().map(|&x| x > 0.0).collect();
    for run in allowed.chunk_by_mut(|a, b| a == b) {
        if run[0] {
            trim_run(run, edge);
        }
    }
    let edge = signed(edge);
    let separated_successor =
        segments.iter().zip(segments.iter().skip(1)).filter(|(_, next)| next.separation.is_some());
    for (s, _) in separated_successor {
        let end = grid_point(s.end);
        let length = end - grid_point(s.start);
        // Floor division: tiling can leave a segment ending before it starts.
        let trim = if 3 * edge < length { edge } else { length.div_euclid(3) };
        let (lo, hi) = (clamp_to_len(end - trim, n), clamp_to_len(grid_point(s.ext_end), n));
        if lo < hi {
            allowed[lo..hi].fill(false);
        }
    }
    allowed
}

/// The cents change over a centered window of `window` points, in semitones, capped at 4.
fn cents_change(cents: &[f64], window: usize) -> Vec<f64> {
    let half = window / 2;
    let mut change = vec![0.0; cents.len()];
    for j in half..cents.len() {
        change[j - half] = ((cents[j] - cents[j.saturating_sub(window)]).abs() * 0.01).min(4.0);
    }
    change
}

/// Per stretch between `slow` minima that holds a `slow` maximum: `fast`'s peak point and its
/// swing (max less min).
fn swing_peaks(fast: &[f64], slow: &[f64]) -> Vec<(usize, f64)> {
    let n = slow.len();
    let mut out = Vec::new();
    let mut in_peak = false;
    let mut peak_start = 0usize;
    let mut prev_slope = if n > 1 { slow[1] - slow[0] } else { 0.0 };
    for i in 1..n.saturating_sub(1) {
        let slope = slow[i + 1] - slow[i];
        if in_peak && ((prev_slope <= 0.0 && slope > 0.0) || i == n - 2) {
            let (mut peak, mut max, mut min) = (peak_start, 0.0, f64::INFINITY);
            for (j, &v) in (peak_start..).zip(&fast[peak_start..i]) {
                if v > max {
                    peak = j;
                    max = v;
                }
                min = min.min(v);
            }
            out.push((peak, max - min));
            in_peak = false;
            peak_start = i;
        }
        in_peak = in_peak || (prev_slope >= 0.0 && slope < 0.0);
        prev_slope = slope;
    }
    out
}

/// `separations` without their pitch changes, plus fresh ones at the cents-change swing peaks
/// where [`pitch_change_allowed`]; ordered by attack time.
pub(super) fn with_pitch_changes(
    store: &mut SepStore,
    separations: &[SepId],
    segments: &[Segment],
    cents: &[f64],
    stable_q: &[f64],
) -> Vec<SepId> {
    let mut out: Vec<SepId> = separations.iter().copied().filter(|&s| !store[s].flags.is_pitch_change()).collect();
    let allowed = pitch_change_allowed(stable_q, segments);
    let change = cents_change(cents, PITCH_CHANGE_WINDOW_POINTS);
    let fast = smooth_one_pole(&change, 5.0, PoleEdge::Zero, Passes::ForwardBackward);
    let slow = smooth_one_pole(&fast, 30.0, PoleEdge::Zero, Passes::ForwardBackward);
    for (peak, swing) in swing_peaks(&fast, &slow) {
        if allowed[peak] && swing > MIN_PITCH_CHANGE_SWING {
            out.push(store.alloc(new_separation(SepFlags::PITCH_CHANGE, point_time(peak, GRID_RATE), swing)));
        }
    }
    out.sort_by(|&a, &b| store[a].attack_time.total_cmp(&store[b].attack_time));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::result::Band;
    use crate::analysis::engine::result::Separation;
    use crate::dsp::grid_time;

    const H: Hysteresis =
        Hysteresis { min_dur: 0.0, on: 0.8, threshold: 0.5, min_peak: 1.1, t_short: 0.0, t_long: 0.0 };

    /// Transitions of a ratio curve built from `(points, ratio)` pieces, runs of 5 points or more.
    fn transitions_of(pieces: &[(usize, f64)]) -> Vec<(usize, bool)> {
        let short: Vec<f64> = pieces.iter().flat_map(|&(len, r)| std::iter::repeat_n(r, len)).collect();
        transitions(&short, &vec![1.0; short.len()], &H, 5.0).iter().map(|t| (t.at, t.rises)).collect()
    }

    #[test]
    fn hysteresis_runs_drop_short_ones_and_merge_close_ones() {
        // Below the threshold, then a clear run of 20 points.
        assert_eq!(transitions_of(&[(10, 0.2), (20, 1.5), (10, 0.2)]), [(10, true), (30, false)]);
        // A run of 3 points is too short; one of 7 needs a clear peak.
        assert!(transitions_of(&[(10, 0.2), (3, 1.5), (10, 0.2)]).is_empty());
        assert!(transitions_of(&[(10, 0.2), (7, 1.0), (10, 0.2)]).is_empty());
        assert_eq!(transitions_of(&[(10, 0.2), (7, 1.5), (10, 0.2)]), [(10, true), (17, false)]);
        // A shallow dip of 2 points merges two runs; a deep one splits them.
        let shallow = [(10, 0.2), (20, 0.95), (2, 0.79), (20, 0.95), (10, 0.2)];
        assert_eq!(transitions_of(&shallow), [(10, true), (52, false)]);
        let deep = [(10, 0.2), (20, 1.5), (2, 0.6), (20, 1.5), (10, 0.2)];
        assert_eq!(transitions_of(&deep), [(10, true), (30, false), (32, true), (52, false)]);
    }

    #[test]
    fn a_run_still_on_at_the_end_is_filtered_as_if_it_ended_there() {
        // Kept when long enough, dropped when too short, merged when it follows closely.
        assert_eq!(transitions_of(&[(10, 0.2), (20, 1.5)]), [(10, true)]);
        assert!(transitions_of(&[(10, 0.2), (3, 1.5)]).is_empty());
        assert!(transitions_of(&[(10, 0.2), (7, 1.0)]).is_empty());
        assert_eq!(transitions_of(&[(10, 0.2), (20, 1.5), (10, 0.2), (3, 1.5)]), [(10, true), (30, false)]);
        assert_eq!(transitions_of(&[(10, 0.2), (20, 0.95), (2, 0.79), (20, 0.95)]), [(10, true)]);
    }

    #[test]
    fn the_dip_search_reaches_less_far_ahead_than_back() {
        // A steady quality with one raw dip near point 50, searched within 9 points.
        let dip_at = |k: usize, half_width: usize| {
            let mut q_raw = vec![0.9; 100];
            q_raw[k] = 0.5;
            let splitter = DipSplitter { q_raw: &q_raw, q_smooth: vec![0.9; 100], t_q: 1.0, margin: 20, half_width };
            splitter.clear_dip_near(50, &(20..80))
        };
        assert_eq!(dip_at(41, 9), Some(41));
        assert_eq!(dip_at(57, 9), Some(57));
        assert_eq!(dip_at(58, 9), None);
        // Without a half width the window is empty: only the smoothed excess at the point counts.
        assert_eq!(dip_at(50, 0), Some(50));
        assert_eq!(dip_at(49, 0), None);
    }

    #[test]
    fn silences_are_long_quiet_stretches() {
        // Loud, quiet for 40 points, loud, quiet for 5 points, loud, and quiet to the end.
        let pieces = [(50, 1.0), (40, 0.0), (50, 1.0), (5, 0.0), (50, 1.0), (30, 0.0)];
        let energy: Vec<f64> = pieces.iter().flat_map(|&(len, v)| std::iter::repeat_n(v, len)).collect();
        let (mask, segs) = silences(0.025, 0.1, &energy);
        let spans: Vec<(i64, i64)> = segs.iter().map(|s| (grid_point(s.start), grid_point(s.end))).collect();
        assert_eq!(spans.len(), 2, "{spans:?}");
        // The smoothing widens the silence by a few points either side, at most.
        assert!((spans[0].0 - 50).abs() <= 6 && (spans[0].1 - 90).abs() <= 6, "{spans:?}");
        assert_eq!(spans[1].1, signed(energy.len()), "{spans:?}");
        for (k, &active) in mask.iter().enumerate() {
            let silent = spans.iter().any(|&(a, b)| (a..b).contains(&signed(k)));
            assert_eq!(active, !silent, "point {k}");
        }
        // A quiet stretch at the end is a silence only when it is as long as one elsewhere.
        let energy: Vec<f64> = (0..58).map(|k| if k < 50 { 1.0 } else { 0.0 }).collect();
        let (mask, segs) = silences(0.025, 0.1, &energy);
        assert!(segs.is_empty() && mask.iter().all(|&a| a), "{segs:?}");
    }

    #[test]
    fn sibilant_regions_are_where_the_high_band_dominates_an_unstable_pitch() {
        let n = 200;
        let settings = SibilantRegions { t_stable: 10.0, t_share: 5.0, min_area: 0.5, min_s: 0.015 };
        // The high band dominates over 50..100 and over 150..153; the pitch is unstable throughout.
        let share: Vec<f64> =
            (0..n).map(|k| if (50..100).contains(&k) || (150..153).contains(&k) { 0.9 } else { 0.0 }).collect();
        let stability_curve = vec![0.5; n];
        let regions = |stable_q: &[f64], mask: &[bool]| -> Vec<(i64, i64)> {
            sibilant_regions(&settings, &share, stable_q, &stability_curve, mask)
                .iter()
                .map(|s| (grid_point(s.start), grid_point(s.end)))
                .collect()
        };
        let got = regions(&vec![0.0; n], &vec![true; n]);
        assert_eq!(got.len(), 1, "the short burst is too small: {got:?}");
        assert!((got[0].0 - 50).abs() <= 3 && (got[0].1 - 100).abs() <= 3, "{got:?}");
        // Not where the pitch is stable and voiced, nor inside a silence.
        assert!(regions(&vec![0.9; n], &vec![true; n]).is_empty());
        assert!(regions(&vec![0.0; n], &vec![false; n]).is_empty());
        // A burst too small to count elsewhere does not count at the end either.
        let share: Vec<f64> = (0..n).map(|k| if k >= n - 4 { 1.5 } else { 0.0 }).collect();
        let tail = sibilant_regions(&settings, &share, &vec![0.0; n], &stability_curve, &vec![true; n]);
        assert!(tail.is_empty(), "{tail:?}");
    }

    #[test]
    fn pitch_changes_keep_away_from_the_edges_of_runs() {
        // Runs of 100, 40 and 10 points (edges of 22 points), closed by unvoiced points.
        let pieces = [(5, 0.0), (100, 1.0), (5, 0.0), (40, 1.0), (5, 0.0), (10, 1.0), (5, 0.0)];
        let q: Vec<f64> = pieces.iter().flat_map(|&(len, v)| std::iter::repeat_n(v, len)).collect();
        let allowed = pitch_change_allowed(&q, &[]);
        let want: Vec<bool> = (0..q.len()).map(|k| (27..83).contains(&k) || (123..137).contains(&k)).collect();
        assert_eq!(allowed, want);
        // A run that reaches the end of the curve keeps away from both of its edges too.
        let allowed = pitch_change_allowed(&q[..105], &[]);
        assert_eq!(allowed, want[..105]);
        // Nor in the tail handed to a separated successor.
        let mut first = Segment::new(grid_time(5), grid_time(80), SegmentKind::Pitched);
        first.ext_end = grid_time(100);
        let mut second = Segment::new(grid_time(110), grid_time(150), SegmentKind::Pitched);
        second.separation = Some(SepStore::new().alloc(Separation::default()));
        let allowed = pitch_change_allowed(&q, &[first, second]);
        assert!(allowed[27..58].iter().all(|&a| a) && !allowed[58..105].iter().any(|&a| a));
    }

    #[test]
    fn a_segment_start_matches_the_best_nearby_rise() {
        let mut store = SepStore::new();
        let mut sep = |t: f64, strength: f64, rise: f64| {
            store.alloc(Separation { energy_rise: rise, ..new_separation(Band::Low.flag(), t, strength) })
        };
        // Near the start at 1.0 s: a close weak one, a farther strong one, and one too weak to
        // match; the strong one wins on strength times rise times closeness.
        let ids = [sep(0.99, 1.0, 1.0), sep(1.03, 4.0, 1.0), sep(1.0, 0.5, 9.0), sep(2.0, 4.0, 1.0)];
        let matching = SeparationMatch { store: &store, separations: &ids, min_strength: 0.7, window: 0.07, dur: 3.0 };
        let mut segs = [Segment::new(1.0, 1.5, SegmentKind::Pitched), Segment::new(2.2, 2.5, SegmentKind::Pitched)];
        matching.assign(&mut segs.iter_mut().collect::<Vec<_>>(), SegmentKind::Pitched);
        assert_eq!(segs[0].separation, Some(ids[1]));
        // Nothing lies within the window of the second start.
        assert_eq!(segs[1].separation, None);
    }
}
