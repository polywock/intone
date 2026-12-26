//! Applying a meter to hand-made timelines.

use super::super::test_support::*;
use super::*;

fn assert_times(timeline: &Timeline, want: impl IntoIterator<Item = (i32, f64)>) {
    for (q, t) in want {
        let got = timeline.time_at(int(q));
        assert!((got - t).abs() < 1e-9, "quarter {q} at {got} s, not {t} s");
    }
}

#[test]
fn an_odd_beat_region_absorbs_a_short_or_last_next_region() {
    let anchors = steady_anchors(12, 0.5);
    let mut timeline = with_regions(&anchors, &[int(0), int(3)]);
    timeline.merge_odd_beat_regions(0).unwrap();
    assert_eq!(starts(&timeline), [int(0)]);
    // 3 + 1 beats: the one-beat region is absorbed (4, even).
    let regions = [0, 3, 4, 6].map(int);
    let mut timeline = with_regions(&anchors, &regions);
    timeline.merge_odd_beat_regions(0).unwrap();
    assert_eq!(starts(&timeline), [0, 4, 6].map(int));
    let mut timeline = with_regions(&anchors, &regions);
    timeline.merge_odd_beat_regions(3).unwrap();
    assert_eq!(starts(&timeline), regions);
}

#[test]
fn merging_odd_beat_regions_stops_once_the_region_is_even() {
    let anchors = steady_anchors(20, 0.5);
    // 3, 4, 3 beats: absorbs the second (7, still odd) and the third (10).
    let mut timeline = with_regions(&anchors, &[0, 3, 7, 10].map(int));
    timeline.merge_odd_beat_regions(0).unwrap();
    assert_eq!(starts(&timeline), [int(0), int(10)]);
    // 3, 3 beats: absorbs the second (6, even), keeps the third.
    let mut timeline = with_regions(&anchors, &[0, 3, 6, 10].map(int));
    timeline.merge_odd_beat_regions(0).unwrap();
    assert_eq!(starts(&timeline), [0, 6, 10].map(int));
}

#[test]
fn doubling_a_regions_tempo_stretches_its_grid_and_moves_what_follows() {
    // Quarters 4 to 12 (2 s to 6 s) become 4 to 20; the region after keeps its times.
    let mut timeline = with_regions(&steady_anchors(24, 0.5), &[0, 4, 12].map(int));
    timeline.scale_region(1, int(2), int(2)).unwrap();
    assert_eq!(starts(&timeline), [0, 4, 20].map(int));
    assert_eq!(timeline.regions()[1].subdivision, int(2));
    assert_eq!(timeline.bounds.0, [int(4), int(20)]);
    assert_times(&timeline, (4..=20).map(|q| (q, 2.0 + 0.25 * f64::from(q - 4))));
    assert_times(&timeline, (20..=32).map(|q| (q, 6.0 + 0.5 * f64::from(q - 20))));
    // A ratio of 1 changes nothing, not even the subdivision.
    let before = timeline.to_tempo_map();
    timeline.scale_region(1, Rational32::ONE, int(5)).unwrap();
    assert_eq!(timeline.to_tempo_map(), before);
}

#[test]
fn halving_the_last_regions_tempo_keeps_its_start() {
    let mut timeline = with_regions(&steady_anchors(16, 0.5), &[int(0), int(8)]);
    timeline.scale_region(1, Rational32::new(1, 2), int(1)).unwrap();
    assert_eq!(starts(&timeline), [int(0), int(8)]);
    // From quarter 8 (4 s), a quarter now lasts a second.
    assert_times(&timeline, [(8, 4.0), (10, 6.0), (12, 8.0)]);
}

#[test]
fn a_region_too_short_for_one_rescaled_beat_keeps_its_first_beat() {
    // A 1 s region: under SEAM_BEATS (0.65) of the rescaled 2 s beat.
    let mut timeline = with_regions(&steady_anchors(16, 0.5), &[int(0), int(8), int(10)]);
    timeline.scale_region(1, Rational32::new(1, 4), int(4)).unwrap();
    assert_eq!(timeline.regions()[1].subdivision, int(4));
    // One beat is kept, and what follows moves back.
    assert_eq!(starts(&timeline), [int(0), int(8), int(9)]);
    assert_times(&timeline, [(8, 4.0), (9, 5.0), (15, 8.0)]);
}

#[test]
fn a_two_anchor_timeline_rescales_its_one_segment() {
    let mut timeline = one_region(&[anchor(int(0), 1.0), anchor(int(1), 1.5)]);
    timeline.scale_region(0, int(2), int(4)).unwrap();
    assert_eq!(timeline.anchors()[1].time, 1.25);
    assert_eq!(timeline.regions()[0].subdivision, int(4));
}

#[test]
fn halving_the_tempo_of_an_odd_region_before_the_last_merges_them() {
    // Three beats, then the last region, at 120 quarters per minute.
    let mut timeline = with_regions(&steady_anchors(16, 0.5), &[int(0), int(3)]);
    timeline.apply_meter(0.0, TimeSignature::COMMON, Rational32::new(1, 2)).unwrap();
    let map = timeline.to_tempo_map();
    assert_eq!(map.regions().len(), 1);
    assert_eq!(map.meter(), [MeterChange::COMMON_TIME]);
    // A quarter now lasts two of the old ones.
    for q in [1, 3, 6] {
        assert!((map.time_at(int(q)) - f64::from(q)).abs() < 1e-9, "quarter {q} at {} s", map.time_at(int(q)));
    }
}

#[test]
fn a_long_region_off_the_beat_starts_on_the_next_beat() {
    let half = |k: i32| Rational32::new(k, 2);
    let anchors: Vec<QuarterAnchor> = (0..=24).map(|k| anchor(half(k), f64::from(k) * 0.25)).collect();
    // Off-beat starts at quarters 3.5, 8, 8.5 and 9.5.
    let mut timeline = with_regions(&anchors, &[0, 7, 16, 17, 19].map(half));
    timeline.snap_region_starts().unwrap();
    assert_eq!(starts(&timeline), [0, 4, 8, 10].map(int));
    assert_eq!(timeline.bounds.0, [4, 8, 10].map(int));
    assert!(starts(&timeline).iter().all(|&q| timeline.exact_anchor(q).is_some()), "an anchor at each region start");
    for k in 0..=24 {
        assert_eq!(timeline.time_at(half(k)), f64::from(k) * 0.25);
    }
}

#[test]
fn a_first_region_off_the_beat_starts_on_the_beat_before() {
    let anchors: Vec<QuarterAnchor> = (1..=24).map(|k| anchor(Rational32::new(k, 2), f64::from(k) * 0.25)).collect();
    let mut timeline = one_region(&anchors);
    timeline.snap_region_starts().unwrap();
    assert_eq!(*timeline.first_anchor(), anchor(Rational32::ZERO, 0.0));
    assert_eq!(starts(&timeline), [Rational32::ZERO]);
}

#[test]
fn a_short_first_region_off_the_beat_gives_way_to_the_next() {
    // The first region, 1.5 beats long, is removed; the next starts on the beat.
    let anchors: Vec<QuarterAnchor> = (1..=24).map(|k| anchor(Rational32::new(k, 2), f64::from(k) * 0.25)).collect();
    let mut timeline = with_regions(&anchors, &[Rational32::new(1, 2), int(2)]);
    timeline.snap_region_starts().unwrap();
    // The next region takes over, its first anchor moving back to the beat before.
    assert_eq!(starts(&timeline), [Rational32::ZERO]);
    assert_eq!(timeline.first_anchor().quarter, Rational32::ZERO);
}

#[test]
fn the_timeline_starts_at_quarter_zero() {
    // Anchors from quarter -3: those before 0 are dropped, with a region starting at quarter -2.
    let anchors: Vec<QuarterAnchor> = (-3..=8).map(|q| anchor(int(q), 1.5 + 0.5 * f64::from(q))).collect();
    let mut timeline = with_regions(&anchors, &[int(-3), int(-2), int(4)]);
    timeline.start_at_quarter_zero().unwrap();
    assert_eq!(timeline.first_anchor().quarter, Rational32::ZERO);
    assert_eq!(starts(&timeline), [int(0), int(4)]);
    // Anchors from quarter 2: extended back a quarter at a time.
    let anchors: Vec<QuarterAnchor> = (2..=8).map(|q| anchor(int(q), 0.5 * f64::from(q))).collect();
    let mut timeline = one_region(&anchors);
    timeline.start_at_quarter_zero().unwrap();
    assert_eq!(quarters(&timeline)[..3], [0, 1, 2].map(int));
    assert_times(&timeline, [(0, 0.0), (1, 0.5)]);
}

#[test]
fn a_downbeat_at_zero_seconds_becomes_quarter_zero_like_any_other() {
    // Quarter 0 at 1 s: the downbeats at 0 s and 0.5 s lie two and one quarters before it.
    for downbeat in [0.0, 0.5] {
        let anchors: Vec<QuarterAnchor> = (0..=16).map(|q| anchor(int(q), 1.0 + 0.5 * f64::from(q))).collect();
        let mut timeline = one_region(&anchors);
        timeline.apply_meter(downbeat, TimeSignature::COMMON, Rational32::ONE).unwrap();
        let map = timeline.to_tempo_map();
        assert_eq!(map.meter(), [MeterChange::COMMON_TIME], "downbeat at {downbeat} s");
        let zero = map.time_at(int(0));
        assert!((zero - downbeat).abs() < 1e-9, "downbeat at {downbeat} s: quarter 0 at {zero} s");
    }
}
