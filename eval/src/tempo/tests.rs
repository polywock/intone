use super::*;
use serde_json::json;

/// A map with a quarter every `quarter_s` from `t0`, in `meter` from quarter 0.
fn steady(t0: f64, quarter_s: f64, meter: Option<(u32, u32)>) -> TempoMap {
    TempoMap {
        anchors: vec![(0.0, t0), (8.0, t0 + 8.0 * quarter_s)],
        meter: meter.map(|(n, d)| (0.0, n, d)).into_iter().collect(),
    }
}

/// `n` times every `step` from `t0`.
fn grid(t0: f64, step: f64, n: usize) -> Vec<f64> {
    (0..n).map(|k| t0 + k as f64 * step).collect()
}

/// Level, F-measure and off-beat F-measure of `detected` against `reference`.
fn aligned(reference: &[f64], detected: &[f64]) -> (Level, f64, f64) {
    let a = Alignment::of(reference, detected, &Level::BEATS).expect("an alignment");
    (a.level, a.f, a.offbeat_f)
}

#[test]
fn parses_the_map_of_a_notes_document() {
    let v = json!({"context": {"tempo_bpm": 120.0, "tempo": {
        "anchors": [["0", 0.5], ["3/2", 1.25]], "regions": [["0", "2"]], "meter": [["0", 6, 8]]}}});
    let map = TempoMap::parse(&v).unwrap().unwrap();
    assert_eq!(map, TempoMap { anchors: vec![(0.0, 0.5), (1.5, 1.25)], meter: vec![(0.0, 6, 8)] });
    assert_eq!(map.first_meter().as_deref(), Some("6/8"));
    assert_eq!(TempoMap::parse(&json!({"context": {"tempo": null}})), Ok(None));
    assert!(TempoMap::parse(&json!({"context": {"tempo": {"anchors": [["0", 0.5]]}}})).is_err());
}

#[test]
fn the_map_is_linear_between_anchors_and_extended_beyond_them() {
    let map = TempoMap { anchors: vec![(0.0, 1.0), (4.0, 3.0), (8.0, 4.0)], meter: vec![] };
    assert_eq!(map.time_at(2.0), 2.0);
    assert_eq!(map.time_at(6.0), 3.5);
    assert_eq!(map.time_at(-2.0), 0.0);
    assert_eq!(map.time_at(12.0), 5.0);
    assert_eq!(map.quarter_at(3.5), 6.0);
    assert_eq!(map.quarter_at(0.5), -1.0);
    assert_eq!(map.bpm_between(1.0, 3.0), 120.0);
    assert_eq!(map.bpm_between(3.0, 4.0), 240.0);
    // In 6/8 the tempo counts dotted quarters.
    let map = TempoMap { meter: vec![(0.0, 6, 8)], ..map };
    assert_eq!(map.bpm_between(1.0, 3.0), 80.0);
}

#[test]
fn beats_follow_the_meter() {
    // 4/4 at 120: a beat per quarter, a bar line per four, also before quarter 0.
    let b = steady(1.0, 0.5, Some((4, 4))).beats(0.0, 3.0);
    assert_eq!((b.beats, b.bars), (vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], vec![1.0, 3.0]));
    // 6/8: dotted quarters, two to the bar.
    let b = steady(0.0, 0.5, Some((6, 8))).beats(0.0, 3.0);
    assert_eq!((b.beats, b.bars), (vec![0.0, 0.75, 1.5, 2.25, 3.0], vec![0.0, 1.5, 3.0]));
    // 3/8 is not compound: a beat every eighth.
    assert_eq!(steady(0.0, 0.5, Some((3, 8))).beats(0.0, 1.0).beats, [0.0, 0.25, 0.5, 0.75, 1.0]);
    // A bar of one beat has beats and no bar lines.
    assert_eq!(steady(0.0, 0.5, Some((1, 4))).beats(0.0, 1.0), Beats { beats: vec![0.0, 0.5, 1.0], bars: vec![] });
    // Without a meter, quarters and no bar lines.
    assert_eq!(steady(0.0, 0.5, None).beats(0.1, 1.0), Beats { beats: vec![0.5, 1.0], bars: vec![] });
    // A change from 4/4 to 3/4 at quarter 4.
    let mut map = steady(0.0, 0.5, Some((4, 4)));
    map.meter.push((4.0, 3, 4));
    let b = map.beats(0.0, 5.0);
    assert_eq!((b.beats.len(), b.bars.clone()), (11, vec![0.0, 2.0, 3.5, 5.0]));
    assert_eq!(b.map(|t| 2.0 * t - 1.0).bars, [-1.0, 3.0, 6.0, 9.0]);
}

#[test]
fn the_f_measure_matches_each_beat_once_within_the_tolerance() {
    let truth = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(f_measure(&truth, &truth, 0.07), 1.0);
    assert_eq!(f_measure(&truth, &[1.06, 1.99, 3.08], 0.07), 2.0 * (2.0 / 3.0) * 0.5 / (2.0 / 3.0 + 0.5));
    // Two detections near one beat count once.
    assert_eq!(f_measure(&[1.0], &[0.97, 1.03], 0.07), 2.0 * 0.5 / 1.5);
    assert_eq!(f_measure(&truth, &[], 0.07), 0.0);
    assert_eq!(f_measure(&[], &[], 0.07), 1.0);
    // Double tempo: every beat found, half the detections wrong.
    let double: Vec<f64> = (2..=8).map(|k| f64::from(k) * 0.5).collect();
    assert!((f_measure(&truth, &double, 0.07) - 2.0 * (4.0 / 7.0) / (4.0 / 7.0 + 1.0)).abs() < 1e-12);
}

#[test]
fn beat_f_counts_the_detected_beats_around_the_reference_only() {
    // The map goes on forever: beats outside the reference are not wrong.
    assert_eq!(beat_f(&[1.0, 2.0], &[-1.0, 0.0, 1.0, 2.0, 3.0]), 1.0);
    assert_eq!(beat_f(&[1.0, 2.0], &[0.92, 1.0, 2.0, 2.08]), 1.0);
    assert_eq!(beat_f(&[1.0, 2.0], &[0.94, 1.0, 2.0]), 0.8);
    assert_eq!(beat_f(&[1.0, 2.0], &[]), 0.0);
    assert_eq!(longest_gap(&[1.0, 2.0, 4.5, 5.0]), 2.5);
    assert_eq!(longest_gap(&[1.0]), 0.0);
}

#[test]
fn the_bpm_is_right_within_four_percent_or_up_to_a_factor() {
    assert!(bpm_matches(103.9, 100.0, &TEMPO_FACTORS[..1]));
    assert!(!bpm_matches(104.1, 100.0, &TEMPO_FACTORS[..1]));
    assert!(bpm_matches(201.0, 100.0, &TEMPO_FACTORS) && bpm_matches(34.0, 100.0, &TEMPO_FACTORS));
    assert!(bpm_matches(49.0, 100.0, &TEMPO_FACTORS) && bpm_matches(295.0, 100.0, &TEMPO_FACTORS));
    assert!(!bpm_matches(150.0, 100.0, &TEMPO_FACTORS) && !bpm_matches(66.7, 100.0, &TEMPO_FACTORS));
}

#[test]
fn a_level_reads_the_reference_beats_from_every_start() {
    let beats = [0.0, 1.0, 2.0, 4.0, 6.0];
    assert_eq!(Level::Same.on_beats(&beats), [beats.to_vec()]);
    assert_eq!(Level::Double.on_beats(&beats), [vec![0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]]);
    assert_eq!(Level::Triple.on_beats(&[0.0, 3.0, 9.0]), [vec![0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0]]);
    assert_eq!(Level::Half.on_beats(&beats), [vec![0.0, 2.0, 6.0], vec![1.0, 4.0]]);
    assert_eq!(Level::Third.on_beats(&beats), [vec![0.0, 4.0], vec![1.0, 6.0], vec![2.0]]);
    assert_eq!(Level::Third.on_beats(&beats[..2]), [vec![0.0], vec![1.0]]);
    // The off-beats: half-way between the beats of the level, or between the reference beats.
    assert_eq!(Level::Same.off_beats(&beats), [vec![0.5, 1.5, 3.0, 5.0]]);
    assert_eq!(Level::Double.off_beats(&[0.0, 1.0, 3.0]), [vec![0.25, 0.75, 1.5, 2.5]]);
    assert_eq!(Level::Triple.off_beats(&[0.0, 3.0]), [vec![0.5, 1.5, 2.5]]);
    assert_eq!(Level::Half.off_beats(&beats), [vec![0.5, 3.0], vec![1.5, 5.0]]);
    assert_eq!(Level::Third.off_beats(&beats), [vec![0.5, 5.0], vec![1.5], vec![3.0]]);
    // No off-beat of a level is near one of its beats.
    let even = grid(0.0, 1.0, 13);
    for level in Level::BEATS {
        let on: Vec<f64> = level.on_beats(&even).concat();
        assert!(level.off_beats(&even).concat().iter().all(|off| on.iter().all(|t| (t - off).abs() > 0.1)));
    }
}

#[test]
fn the_level_is_the_allowed_one_nearest_the_tempo_of_the_beats() {
    // The tempo ratio is local (it follows a tempo change) and needs two detected beats.
    let reference = [0.0, 1.0, 2.0, 4.0, 6.0];
    assert_eq!(beats_per_beat(&reference, &[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), Some(2.0));
    assert_eq!(beats_per_beat(&reference, &[-3.0, 0.0, 3.0, 9.0]), Some(1.0 / 3.0));
    assert_eq!(beats_per_beat(&reference, &[-3.0, 0.0]), None);
    assert_eq!(beats_per_beat(&reference, &[3.0]), None);
    for (ratio, level) in [
        (1.0, Level::Same),
        (0.9, Level::Same),
        (1.3, Level::Same),
        (1.5, Level::Double),
        (1.9, Level::Double),
        (2.4, Level::Double),
        (2.6, Level::Triple),
        (5.0, Level::Triple),
        (0.75, Level::Same),
        (0.66, Level::Half),
        (0.45, Level::Half),
        (0.4, Level::Third),
        (0.1, Level::Third),
    ] {
        assert_eq!(Level::nearest(ratio, &Level::BEATS), level, "{ratio}");
    }
    // Bars are counted in twos, as they are or in halves, and nothing else.
    for (ratio, level) in
        [(0.3, Level::Half), (0.6, Level::Half), (1.0, Level::Same), (1.5, Level::Double), (4.0, Level::Double)]
    {
        assert_eq!(Level::nearest(ratio, &Level::BARS), level, "{ratio}");
    }
    assert_eq!(Level::BEATS.map(Level::name), ["1/3", "1/2", "1", "2", "3"]);
    assert_eq!(serde_json::to_value(Level::BEATS).unwrap(), json!(["1/3", "1/2", "1", "2", "3"]));
}

#[test]
fn more_beats_do_not_buy_a_match() {
    // Beats at 180 BPM, 111 ms apart when counted three to the beat: within ±70 ms such a grid
    // matches anywhere, and half-way between the level's beats it is on the off-beat.
    let reference = grid(0.5, 1.0 / 3.0, 24);
    let dense = |t0: f64| grid(t0 - 2.0, 1.0 / 9.0, 120);
    assert!((tolerance(&Level::Triple.on_beats(&reference)[0]) - 1.0 / 36.0).abs() < 1e-12);
    assert_eq!(tolerance(&reference), BEAT_TOLERANCE_S);
    assert_eq!(tolerance(&reference[..1]), BEAT_TOLERANCE_S);
    let (level, f, offbeat_f) = aligned(&reference, &dense(0.5));
    assert!(level == Level::Triple && (f - 1.0).abs() < 1e-12 && offbeat_f == 0.0, "{f} {offbeat_f}");
    let (level, f, offbeat_f) = aligned(&reference, &dense(0.5 + 1.0 / 18.0));
    assert!(level == Level::Triple && f == 0.0 && (offbeat_f - 1.0).abs() < 1e-12, "{f} {offbeat_f}");
    // Wherever it lies, it is on the beats or off them, never both.
    for by_ms in (0..=110).step_by(5) {
        let (_, f, offbeat_f) = aligned(&reference, &dense(0.5 + f64::from(by_ms) / 1000.0));
        assert!((f + offbeat_f - 1.0).abs() < 1e-9 && (f == 0.0 || offbeat_f == 0.0), "{by_ms} ms: {f} {offbeat_f}");
    }
    // Twice the beats, 80 ms early at 160 BPM: none is right, though each true beat has a
    // detected one within 70 ms of the next level beat.
    let reference = grid(0.5, 0.375, 24);
    let (level, f, _) = aligned(&reference, &grid(0.5 - 0.08 - 1.875, 0.1875, 80));
    assert_eq!((level, f), (Level::Double, 0.0));
}

#[test]
fn beats_at_an_allowed_level_are_right_and_off_beats_are_not() {
    // Sixteen beats at 120 BPM from 0.5 s; the detected beats extend beyond them, as a map's do.
    let reference = grid(0.5, 0.5, 16);
    let detected = |t0: f64, step: f64| grid(t0 - 8.0 * step, step, 8 + (10.0 / step) as usize);
    assert_eq!(aligned(&reference, &detected(0.5, 0.5)), (Level::Same, 1.0, 0.0));
    // Half the tempo, from the first beat or the second.
    assert_eq!(aligned(&reference, &detected(0.5, 1.0)), (Level::Half, 1.0, 0.0));
    assert_eq!(aligned(&reference, &detected(1.0, 1.0)), (Level::Half, 1.0, 0.0));
    // A third of it, from any of the first three.
    for first in [0.5, 1.0, 1.5] {
        assert_eq!(aligned(&reference, &detected(first, 1.5)), (Level::Third, 1.0, 0.0), "{first}");
    }
    // Twice and three times the tempo.
    assert_eq!(aligned(&reference, &detected(0.5, 0.25)), (Level::Double, 1.0, 0.0));
    let (level, f, offbeat_f) = aligned(&reference, &detected(0.5, 0.5 / 3.0));
    assert_eq!((level, offbeat_f), (Level::Triple, 0.0));
    assert!((f - 1.0).abs() < 1e-12);
    // The off-beat, at the reference's level, at half of it and at twice it: no beat is right.
    assert_eq!(aligned(&reference, &detected(0.75, 0.5)), (Level::Same, 0.0, 1.0));
    assert_eq!(aligned(&reference, &detected(0.75, 1.0)), (Level::Half, 0.0, 1.0));
    assert_eq!(aligned(&reference, &detected(1.25, 1.0)), (Level::Half, 0.0, 1.0));
    assert_eq!(aligned(&reference, &detected(0.625, 0.25)), (Level::Double, 0.0, 1.0));
    // Three beats to two (a hemiola) fits no level: neither on the beats nor off them.
    let (level, f, offbeat_f) = aligned(&reference, &detected(0.5, 0.75));
    assert_eq!(level, Level::Half);
    assert!(f < 0.7 && offbeat_f < 0.7, "{f} {offbeat_f}");
    // Nothing to align.
    assert_eq!(Alignment::of(&reference, &[], &Level::BEATS), None);
    assert_eq!(Alignment::of(&reference, &[30.0, 31.0], &Level::BEATS), None);
    assert_eq!(Alignment::of(&reference[..1], &detected(0.5, 0.5), &Level::BEATS), None);
}

#[test]
fn a_level_follows_a_tempo_change() {
    // Eight beats at 120 BPM, then eight at 60.
    let mut reference = grid(0.0, 0.5, 8);
    reference.extend(grid(4.0, 1.0, 8));
    let double: Vec<f64> = grid(-1.0, 0.25, 20).into_iter().chain(grid(4.0, 0.5, 20)).collect();
    assert_eq!(aligned(&reference, &double), (Level::Double, 1.0, 0.0));
    let half: Vec<f64> = grid(-1.0, 1.0, 5).into_iter().chain(grid(4.0, 2.0, 5)).collect();
    assert_eq!(aligned(&reference, &half), (Level::Half, 1.0, 0.0));
}

#[test]
fn offsets_are_signed_and_reach_a_quarter_of_the_beat() {
    let reference = grid(1.0, 0.5, 8);
    let shifted = |by: f64| grid(1.0 + by - 2.0, 0.5, 16);
    let timing =
        |by: f64| Alignment::of(&reference, &shifted(by), &Level::BEATS).and_then(|a| Timing::of(&a.offsets_s));
    let close = |t: Option<Timing>, beats: usize, median_ms: f64, p95_ms: f64| {
        let t = t.expect("a timing");
        t.beats == beats && (t.median_ms - median_ms).abs() < 1e-9 && (t.p95_ms - p95_ms).abs() < 1e-9
    };
    assert!(close(timing(0.0), 8, 0.0, 0.0));
    assert!(close(timing(0.03), 8, 30.0, 30.0));
    // 80 ms early: beyond the ±70 ms of the F-measure, within the quarter of a beat of the offsets.
    assert_eq!(aligned(&reference, &shifted(-0.08)), (Level::Same, 0.0, 0.0));
    assert!(close(timing(-0.08), 8, -80.0, 80.0));
    assert!(close(timing(-0.125), 8, -125.0, 125.0));
    // Nearer the off-beat than the beat: no offset.
    assert_eq!(timing(-0.13), None);
    assert_eq!(timing(0.25), None);
    // A beat counts with its nearest detected time only; a lone beat has no length.
    assert_eq!(offsets(&[1.0, 2.0], &[0.875, 1.0625, 1.25, 2.375]), [0.0625]);
    assert_eq!(offsets(&[1.0], &[1.0]), [0.0; 0]);
    // At half the tempo the beats are twice as long, and so is the reach.
    let half = grid(-1.2, 1.0, 8);
    let a = Alignment::of(&reference, &half, &Level::BEATS).unwrap();
    assert_eq!((a.level, a.f), (Level::Half, 0.0));
    assert!(close(Timing::of(&a.offsets_s), 4, -200.0, 200.0));
    // Mixed offsets: the median is signed, the percentile is of the size.
    let t = Timing::of(&[-0.04, -0.02, 0.01]).unwrap();
    assert!((t.median_ms + 20.0).abs() < 1e-9 && (t.p95_ms - 38.0).abs() < 1e-9, "{t:?}");
    assert_eq!(Timing::of(&[]), None);
}

#[test]
fn builds_sharing_a_file_name_are_numbered() {
    let dir = notebend_testkit::ScratchDir::new("tempo-builds");
    let bins: Vec<PathBuf> = ["a/notebend", "b/notebend", "v7"].iter().map(|b| dir.join(b)).collect();
    for b in &bins {
        fsx::create_dir_all(b.parent().unwrap()).unwrap();
        fsx::write(b, "x").unwrap();
    }
    let builds = Build::all(&bins).unwrap();
    assert_eq!(builds.iter().map(|b| b.label.as_str()).collect::<Vec<_>>(), ["notebend-1", "notebend-2", "v7"]);
    assert!(builds.iter().all(|b| b.binary.is_absolute() && b.binary_sha256 == notebend_testkit::sha256_hex(b"x")));
    assert!(Build::all(&[dir.join("missing")]).unwrap_err().contains("missing"));
}
