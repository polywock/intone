//! Turns the tracker's beat grid into a timeline: merge regions, make a near-constant tempo
//! constant, estimate and apply the meter, refine.

use super::DEFAULT_BPM;
use super::meter::estimate_meter;
use super::timeline::Timeline;
use super::tracker::events::ElementEvent;
use crate::dsp::{FirEdge, smooth_hann};
use crate::error::{Error, Result};
use crate::musical::peaks::{local_maxima, normalize_peak};
use crate::musical::tempo::{QuarterAnchor, TempoRegion};
use crate::rational::Rational32;

/// Bins of the log-tempo histogram.
const TEMPO_BINS: usize = 1024;
/// Phase histogram window (s), centered on the anchors' middle quarter.
const PHASE_WINDOW_S: f64 = 2.0;
/// Phase histogram bins (10 ms each).
const PHASE_BINS: usize = 200;
/// Hann smoothing width (bins) of each histogram pass.
const HISTOGRAM_SMOOTHING_BINS: f64 = 10.0;
/// Tolerance (s) of the anchors' largest deviation from the steady grid.
const CONSTANCY_MAX_DEVIATION: f64 = 0.05;
/// Tolerance (s) of the median deviation; the product with `largest / MAX` must stay within it.
const CONSTANCY_MEDIAN_DEVIATION: f64 = 0.005;
/// Span (s) of element events used for the meter estimate.
const METER_SPAN_S: f64 = 30.0;

/// Anchors of the first region.
fn first_region_anchors(timeline: &Timeline) -> &[QuarterAnchor] {
    let anchors = timeline.anchors();
    match timeline.regions().get(1) {
        Some(next) => &anchors[..anchors.partition_point(|a| a.quarter < next.start)],
        None => anchors,
    }
}

/// Position of the first highest positive peak of `h`.
fn highest_peak(h: &[f64]) -> Option<f64> {
    let (mut best, mut pos) = (0.0f64, None);
    for (p, v) in local_maxima(h) {
        if v > best {
            best = v;
            pos = Some(p);
        }
    }
    pos
}

/// Histogram filled twice: plainly, then with bins weighted by the square of the first pass.
fn two_pass_histogram(n_bins: usize, fill: impl Fn(&mut [f64], &[f64])) -> Vec<f64> {
    let mut h = vec![0.0; n_bins];
    fill(&mut h, &vec![1.0; n_bins]);
    let h = smooth_hann(&h, HISTOGRAM_SMOOTHING_BINS, FirEdge::Zero);
    let w: Vec<f64> = normalize_peak(&h).iter().map(|v| v * v).collect();
    let mut h = vec![0.0; n_bins];
    fill(&mut h, &w);
    smooth_hann(&h, HISTOGRAM_SMOOTHING_BINS, FirEdge::Zero)
}

/// Prevailing tempo (quarters per minute): peak of a duration-weighted log histogram of
/// inter-anchor tempi (half to twice the mean), else the mean; [`DEFAULT_BPM`] under two anchors.
fn prevailing_tempo(a: &[QuarterAnchor]) -> f64 {
    let n = a.len();
    if n < 2 {
        return DEFAULT_BPM;
    }
    let mean = (a[n - 1].quarter.to_f64() - a[0].quarter.to_f64()) * 60.0 / (a[n - 1].time - a[0].time);
    let lo = (mean * 0.5).ln();
    let hi = (mean * 2.0).ln();
    let scale = TEMPO_BINS as f64 / (hi - lo);
    let h = two_pass_histogram(TEMPO_BINS, |h, w| {
        for pair in a.windows(2) {
            let dt = pair[1].time - pair[0].time;
            let bpm = (pair[1].quarter.to_f64() - pair[0].quarter.to_f64()) * 60.0 / dt;
            let k = (scale * (bpm.ln() - lo)).round();
            if (0.0..TEMPO_BINS as f64).contains(&k) {
                let k = k as usize;
                h[k] += w[k] * dt;
            }
        }
    });
    highest_peak(&h).map_or(mean, |pos| (lo + pos / scale).exp())
}

/// Steady beat grid fitting the first region's anchors: tempo (quarters per minute), beat time.
#[derive(Clone, Copy, Debug)]
struct SteadyGrid {
    tempo: f64,
    beat_time: f64,
}

impl SteadyGrid {
    fn of(timeline: &Timeline) -> SteadyGrid {
        let anchors = first_region_anchors(timeline);
        let tempo = prevailing_tempo(anchors);
        SteadyGrid { tempo, beat_time: beat_phase(timeline, anchors, tempo) }
    }
}

/// Phase-histogram bin holding `x` (bins from the window's start), if inside.
fn phase_bin(x: f64) -> Option<usize> {
    let k = x.floor();
    (0.0..PHASE_BINS as f64).contains(&k).then_some(k as usize)
}

/// Beat time on the `tempo` grid that best fits `anchors` (peak of their phase histogram), moved
/// to the beat nearest the first meter position when there is no such peak.
fn beat_phase(timeline: &Timeline, anchors: &[QuarterAnchor], tempo: f64) -> f64 {
    let t_ref = timeline.time_at(timeline.first_meter_position());
    let [first, .., last] = anchors else { return t_ref };
    let middle = Rational32::int(timeline.quarter_at((first.time + last.time) * 0.5).round() as i32);
    let window_start = timeline.time_at(middle) - PHASE_WINDOW_S / 2.0;
    let beat_s = 60.0 / tempo;
    let bins_per_s = PHASE_BINS as f64 / PHASE_WINDOW_S;
    let h = two_pass_histogram(PHASE_BINS, |h, w| {
        for pair in anchors.windows(2) {
            let beat = pair[0].time - beat_s * (pair[0].quarter - middle).to_f64();
            if let Some(k) = phase_bin(bins_per_s * (beat - window_start)) {
                h[k] += (pair[1].quarter - pair[0].quarter).to_f64() * w[k];
            }
        }
    });
    let Some(pos) = highest_peak(&h) else { return t_ref };
    let t = window_start + pos / bins_per_s;
    t - beat_s * ((t - t_ref) / beat_s).round()
}

/// Whether the anchors stay close enough to `grid` to be made constant.
fn is_near_constant(timeline: &Timeline, grid: SteadyGrid) -> Result<bool> {
    let q0 = timeline.first_meter_position();
    let beat_s = 60.0 / grid.tempo;
    let mut deviations: Vec<f64> = timeline
        .anchors()
        .iter()
        .map(|a| ((grid.beat_time + beat_s * (a.quarter - q0).to_f64()) - a.time).abs())
        .collect();
    if deviations.iter().any(|e| e.is_nan()) {
        return Err(Error::invariant("finalize: NaN deviation from the steady grid"));
    }
    deviations.sort_unstable_by(f64::total_cmp);
    let (Some(&largest), Some(&median)) = (deviations.last(), deviations.get(deviations.len() / 2)) else {
        return Ok(false);
    };
    Ok((largest / CONSTANCY_MAX_DEVIATION) * median <= CONSTANCY_MEDIAN_DEVIATION)
}

/// Timeline of the anchors and regions, with similar neighbors merged.
pub(crate) fn build_timeline(anchors: &[QuarterAnchor], regions: &[TempoRegion]) -> Result<Timeline> {
    let mut timeline = Timeline::new(anchors, regions)?;
    timeline.merge_similar_regions()?;
    Ok(timeline)
}

/// Timeline before its meter is applied: one region of nearly constant tempo is made constant.
pub(crate) fn prepare_timeline(anchors: &[QuarterAnchor], regions: &[TempoRegion]) -> Result<Timeline> {
    let mut timeline = build_timeline(anchors, regions)?;
    if timeline.regions().len() <= 1 && timeline.anchors().len() >= 3 {
        let grid = SteadyGrid::of(&timeline);
        if is_near_constant(&timeline, grid)? {
            timeline.reset_to_constant(grid.tempo, grid.beat_time);
        }
    }
    Ok(timeline)
}

/// [`prepare_timeline`], with the meter from `element_events` applied (a quarter per tracked
/// beat), and refined.
pub(crate) fn finalize_timeline(
    anchors: &[QuarterAnchor],
    regions: &[TempoRegion],
    element_events: &[ElementEvent],
) -> Result<Timeline> {
    let mut timeline = prepare_timeline(anchors, regions)?;
    let m = estimate_meter(element_events, &timeline, METER_SPAN_S)?;
    timeline.apply_meter(m.downbeat, m.signature, Rational32::ONE)?;
    timeline.refine()?;
    Ok(timeline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_bins_are_all_one_bin_wide() {
        assert_eq!(phase_bin(-0.5), None);
        assert_eq!(phase_bin(0.0), Some(0));
        assert_eq!(phase_bin(0.99), Some(0));
        assert_eq!(phase_bin(1.0), Some(1));
        assert_eq!(phase_bin(199.5), Some(199));
        assert_eq!(phase_bin(200.0), None);
        assert_eq!(phase_bin(f64::NAN), None);
    }

    /// Anchors on quarters 0 to 15, 0.5 s apart from 0.3 s; quarter `q` moved by `offset(q)`.
    fn steady(offset: impl Fn(i32) -> f64) -> Timeline {
        let anchors: Vec<QuarterAnchor> = (0..16)
            .map(|q| QuarterAnchor { quarter: Rational32::int(q), time: 0.3 + 0.5 * f64::from(q) + offset(q) })
            .collect();
        Timeline::new(&anchors, &[TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(2) }]).unwrap()
    }

    #[test]
    fn a_steady_grid_has_the_anchors_tempo_and_a_beat_at_the_first_meter_position() {
        let grid = SteadyGrid::of(&steady(|_| 0.0));
        assert!((grid.tempo - 120.0).abs() < 0.2, "tempo {}", grid.tempo);
        assert!((grid.beat_time - 0.3).abs() < 0.01, "beat at {} s", grid.beat_time);
        // Late anchors: the beat is still picked on the grid.
        let late = SteadyGrid::of(&steady(|_| 2.0));
        assert!((late.beat_time - 2.3).abs() < 0.01, "beat at {} s", late.beat_time);
        // Under two anchors: default tempo, beat at the first meter position.
        let anchors = [0, 1].map(|q| QuarterAnchor { quarter: Rational32::int(q), time: 0.7 + 0.5 * f64::from(q) });
        let regions = [0, 1].map(|q| TempoRegion { start: Rational32::int(q), subdivision: Rational32::int(2) });
        let grid = SteadyGrid::of(&Timeline::new(&anchors, &regions).unwrap());
        assert_eq!((grid.tempo, grid.beat_time), (DEFAULT_BPM, 0.7));
    }

    #[test]
    fn a_timeline_is_near_constant_while_its_deviations_multiply_to_their_tolerances() {
        let grid = SteadyGrid { tempo: 120.0, beat_time: 0.3 };
        let near = |offset: fn(i32) -> f64| is_near_constant(&steady(offset), grid).unwrap();
        assert!(near(|_| 0.0));
        // Largest and median 15 ms: 0.015 / 0.05 * 0.015 = 0.0045, within 0.005.
        assert!(near(|_| 0.015));
        // 20 ms: 0.02 / 0.05 * 0.02 = 0.008.
        assert!(!near(|_| 0.02));
        // One anchor far off, the median on the grid.
        assert!(near(|q| if q == 7 { 0.2 } else { 0.0 }));
        // The median off too.
        assert!(!near(|q| if q == 7 { 0.2 } else { 0.004 }));
    }

    #[test]
    fn the_notated_tempo_follows_the_tracked_one_across_every_tempo() {
        // Beats at `bpm` over 40 s, every `bar`-th louder; result is the map's tempo over `bpm`.
        let notated_over_tracked = |bpm: f64, bar: i32| {
            let beat = 60.0 / bpm;
            let n = (40.0 / beat) as i32;
            let anchors = [0, n].map(|q| QuarterAnchor { quarter: Rational32::int(q), time: beat * f64::from(q) });
            let regions = [TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(2) }];
            let events: Vec<ElementEvent> = (0..n)
                .map(|k| ElementEvent {
                    time: beat * f64::from(k),
                    duration: 0.8 * beat,
                    pitch: Some(6000.0),
                    energy: if k % bar == 0 { 2.0 } else { 1.0 },
                })
                .collect();
            let map = finalize_timeline(&anchors, &regions, &events).unwrap().to_tempo_map();
            map.bpm() / bpm
        };
        // Bars of 2 near 85 BPM, bars of 6 and 12 near 140: no jump between neighboring tempi.
        for (bar, below, above) in [(2, 83.0, 87.0), (6, 137.0, 143.0), (12, 137.0, 143.0)] {
            let (a, b) = (notated_over_tracked(below, bar), notated_over_tracked(above, bar));
            assert!((a / b - 1.0).abs() < 0.01, "bars of {bar}: {a} at {below} BPM, {b} at {above} BPM");
        }
    }
}
