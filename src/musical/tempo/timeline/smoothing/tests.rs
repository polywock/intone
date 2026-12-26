//! The smoothing passes on hand-made timelines.

use super::super::test_support::*;
use super::*;
use crate::musical::tempo::TempoRegion;

#[test]
fn interval_times_edge_inputs_follow_ieee() {
    assert_eq!(interval_times(1.0, 2.0, 1.0, 0), vec![2.0]);
    assert_eq!(interval_times(1.0, 2.0, 1.0, 1), vec![1.0, 2.0]);
    assert!(interval_times(1.0, 2.0, 2.0, 0)[0].is_nan());
    assert_eq!(interval_times(3.0, 3.0, 1.0, 2), vec![3.0, 3.0, 3.0]);
    assert_eq!(interval_times(0.0, 1.0, 0.0, 2).len(), 3);
}

#[test]
fn interval_times_speed_up_by_the_ratio() {
    // Twice the tempo over two steps: each interval is the last over the square root of 2.
    let t = interval_times(0.0, 1.0, 2.0, 2);
    let first = 1.0 / (1.0 + 0.5f64.sqrt());
    assert!((t[1] - first).abs() < 1e-12 && t[2] == 1.0, "{t:?}");
}

#[test]
fn gaps_fill_linearly() {
    assert_eq!(fill_gaps(&[Some(1.0), None, None, Some(4.0), Some(5.0)]).unwrap(), [1.0, 2.0, 3.0, 4.0, 5.0]);
    assert!(fill_gaps(&[Some(1.0), None]).is_err());
    assert!(fill_gaps(&[None, Some(1.0)]).is_err());
}

#[test]
fn smoothing_a_steady_tempo_keeps_the_anchor_times() {
    // Late in a long input, where an f32 time would be good to about 60 µs only.
    let steady = |quarters: &[Rational32]| -> Vec<QuarterAnchor> {
        quarters.iter().map(|&q| anchor(q, 1000.1 + 0.5 * q.to_f64())).collect()
    };
    let even: Vec<Rational32> = (0..12).map(int).collect();
    let uneven: Vec<Rational32> =
        [0, 1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 14].iter().map(|&k| Rational32::new(k, 2)).collect();
    // Halves and thirds need a sixths grid.
    let mixed: Vec<Rational32> =
        [0, 3, 6, 8, 10, 12, 15, 18, 20, 22, 24, 27, 30].iter().map(|&k| Rational32::new(k, 6)).collect();
    for quarters in [even, uneven, mixed] {
        let original = steady(&quarters);
        let mut anchors = original.clone();
        hann_smooth_times(&mut anchors).unwrap();
        for (a, b) in anchors.iter().zip(&original) {
            assert!((a.time - b.time).abs() < 1e-9, "{} s at quarter {} became {} s", b.time, b.quarter, a.time);
        }
    }
}

#[test]
fn smoothing_stops_at_region_starts() {
    // 0.5 s per quarter, then 0.4 s from quarter 8 (a region start).
    let mut anchors = steady_anchors(8, 0.5);
    anchors.extend((9..=16).map(|q| anchor(int(q), 4.0 + 0.4 * f64::from(q - 8))));
    let mut timeline = with_regions(&anchors, &[int(0), int(8)]);
    timeline.smooth_region_anchors(0..anchors.len()).unwrap();
    for (a, b) in timeline.anchors().iter().zip(&anchors) {
        assert!((a.time - b.time).abs() < 1e-9, "quarter {}: {} s became {} s", b.quarter, b.time, a.time);
    }
    // Across the start, the bend is smoothed.
    let mut timeline = one_region(&anchors);
    timeline.smooth_region_anchors(0..anchors.len()).unwrap();
    assert!((timeline.time_at(int(8)) - 4.0).abs() > 1e-3);
}

#[test]
fn a_constant_timeline_that_gains_anchors_is_smoothed_like_any_other() {
    let time = |q: Rational32| 0.1 + 0.5 * q.to_f64();
    // As `finalize` leaves a constant tempo: two anchors a step apart.
    let mut timeline = one_region(&[Rational32::ZERO, Timeline::STEP].map(|q| anchor(q, time(q))));
    timeline.ensure_anchor(int(8)).unwrap();
    timeline.refine().unwrap();
    timeline.reanalyze_range(BeatRange::new(int(2), int(5))).unwrap();
    for q in [0, 3, 8] {
        assert!((timeline.time_at(int(q)) - time(int(q))).abs() < 1e-9, "quarter {q}");
    }
}

#[test]
fn resampling_lays_an_anchor_on_each_beat_of_the_range_rounded_out() {
    let mut timeline = one_region(&[anchor(int(0), 0.0), anchor(int(8), 4.0)]);
    let range = ClosedBeatRange { first: Rational32::new(3, 2), last: Rational32::new(9, 2) };
    timeline.resample_on_beats(range).unwrap();
    assert_eq!(quarters(&timeline), [0, 1, 2, 3, 4, 5, 8].map(int));
    assert!(timeline.anchors().iter().all(|a| a.time == a.quarter.to_f64() * 0.5));
}

#[test]
fn trend_follows_the_better_extrapolation() {
    let q: Vec<Rational32> = (0..6).map(int).collect();
    assert_eq!(trend(&q, &[0.0, 1.0, 2.0, 3.0, 5.0, 7.0], 2), Trend::Left);
    assert_eq!(trend(&q, &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0], 2), Trend::Right);
    assert_eq!(trend(&q, &[0.0, 1.0, 3.0, 2.0, 1.0, 0.0], 2), Trend::Flat);
    assert_eq!(trend(&q, &[0.0; 6], 1), Trend::Right);
}

#[test]
fn a_regrid_of_a_steady_tempo_lays_every_sixteenth_of_the_range_on_the_line() {
    let mut timeline = one_region(&steady_anchors(16, 0.5));
    timeline.regrid_and_smooth(BeatRange::new(int(4), int(10))).unwrap();
    let sixteenths = (16..=40).map(|k| Rational32::new(k, 4));
    let want: Vec<Rational32> = (0..4).map(int).chain(sixteenths).chain((11..=16).map(int)).collect();
    assert_eq!(quarters(&timeline), want);
    for a in timeline.anchors() {
        assert!((a.time - 0.5 * a.quarter.to_f64()).abs() < 1e-9, "quarter {} at {} s", a.quarter, a.time);
    }
    // Two beats or fewer: nothing to re-grid.
    let before = timeline.anchors().to_vec();
    timeline.regrid_and_smooth(BeatRange::new(int(12), int(13))).unwrap();
    assert_eq!(timeline.anchors(), before);
}

#[test]
fn a_regrid_keeps_a_tempo_change_on_a_boundary_sharp() {
    // Boundaries at 3 and 8 without a region; a region from 12.
    let mut anchors = steady_anchors(8, 0.5);
    anchors.extend((9..=16).map(|q| anchor(int(q), 4.0 + 0.4 * f64::from(q - 8))));
    let mut timeline = with_regions(&anchors, &[int(0), int(12)]);
    timeline.bounds.insert(int(3));
    timeline.bounds.insert(int(8));
    timeline.regrid_and_smooth(BeatRange::new(int(2), int(14))).unwrap();
    // Region-less boundaries at 3 and 8 are dropped.
    assert_eq!(timeline.bounds.0, [int(12)]);
    // The boundary keeps its time; steps next to it are even.
    assert_eq!(timeline.time_at(int(8)), 4.0);
    let step = |q: Rational32| timeline.time_at(q + Timeline::STEP) - timeline.time_at(q);
    assert!((step(Rational32::new(30, 4)) - 0.125).abs() < 1e-12);
    assert!((step(int(8)) - 0.1).abs() < 1e-12);
}

#[test]
fn pruning_keeps_the_ends_of_each_straight_run_and_the_fixed_anchors() {
    let mut timeline = one_region(&steady_anchors(10, 0.5));
    timeline.bounds.insert(int(6));
    timeline.prune_collinear().unwrap();
    assert_eq!(quarters(&timeline), [0, 1, 4, 5, 6, 7, 9, 10].map(int));
    for q in 0..=10 {
        assert_eq!(timeline.time_at(int(q)), 0.5 * f64::from(q));
    }
    // A region start is fixed too.
    let mut timeline = with_regions(&steady_anchors(10, 0.5), &[int(0), int(6)]);
    timeline.prune_collinear().unwrap();
    assert_eq!(quarters(&timeline), [0, 1, 4, 5, 6, 7, 9, 10].map(int));
}

#[test]
fn pruning_keeps_a_bend() {
    // 0.5 s per quarter, then 0.4 s from quarter 6.
    let mut anchors = steady_anchors(6, 0.5);
    anchors.extend((7..=12).map(|q| anchor(int(q), 3.0 + 0.4 * f64::from(q - 6))));
    let mut timeline = one_region(&anchors);
    timeline.prune_collinear().unwrap();
    assert!(timeline.anchors().len() < anchors.len());
    for a in &anchors {
        assert!((timeline.time_at(a.quarter) - a.time).abs() < 1e-12, "quarter {}", a.quarter);
    }
}

#[test]
fn refining_a_timeline_ends_four_beats_past_its_last_anchor() {
    let region = TempoRegion { start: int(0), subdivision: int(2) };
    let mut timeline = Timeline::new(&steady_anchors(8, 0.5), &[region]).unwrap();
    timeline.refine().unwrap();
    let last = timeline.anchors().last().unwrap().clone();
    assert_eq!(last.quarter, int(12));
    assert!((last.time - 6.0).abs() < 1e-9);
    // A straight line keeps the ends of its one run.
    assert_eq!(timeline.anchors().len(), 4);
}
