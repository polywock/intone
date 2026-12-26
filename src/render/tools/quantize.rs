//! Quantize: moves note anchors towards a rhythmic grid and warps the timeline to match.
//!
//! What lands on the grid is each note's beat point: its anchor, or the voice onset when that is
//! later and the approach is kept (an unvoiced lead-in then stays ahead of the beat).
//!
//! Each anchor gets a pulse: a quarter count plus a fraction from the subdivision tables,
//! each level halving the last. Notes on one pulse or out of order get finer levels.

use super::pull_towards;
use crate::error::{Error, Result};
use crate::musical::tempo::TempoMap;
use crate::musical::tempo::map::first_region_subdivision;
use crate::rational::Rational32;
use crate::render::point_curve::{Ends, PointCurve};
use crate::render::settings::{NoteValue, QuantizeGrid, TempoSpec};
use crate::render::timing::ElementTimeline;

/// Pulse length (s) of an automatic grid.
const AUTO_GRID_NOTE_S: f64 = 0.15;
/// Dead zone (s) around a pulse, where strength acts in full.
const QUANTIZE_DEAD_ZONE_S: f64 = 0.1;
/// Warp is the identity this far (s) before the first and after the last anchor.
const QUANTIZE_IDENTITY_S: f64 = 60.0;
/// Warp segment slope bounds (source over target time).
const QUANTIZE_MIN_SLOPE: f64 = 0.25;
const QUANTIZE_MAX_SLOPE: f64 = 4.0;
/// Caps of [`pulse_assignment`]: passes, start and finest levels of an ordering fix, search depth.
const MAX_PASSES: usize = 200;
const MAX_START_LEVEL: usize = 5;
const FINEST_FIX_LEVEL: usize = 12;
const LEVEL_SEARCH_LIMIT: usize = 40;

/// The tempo the grid follows.
enum QuarterGrid<'a> {
    Anchors { map: &'a TempoMap, subdivision: i64 },
    Linear { t0: f64, quarter_s: f64, subdivision: i64 },
}

impl<'a> QuarterGrid<'a> {
    fn new(tempo: &'a TempoSpec) -> QuarterGrid<'a> {
        match tempo {
            TempoSpec::Map(m) => QuarterGrid::Anchors { map: m, subdivision: first_region_subdivision(&m.regions) },
            TempoSpec::Grid(g) => {
                QuarterGrid::Linear { t0: g.t0(), quarter_s: g.quarter_s(), subdivision: g.subdivision() }
            }
        }
    }

    fn subdivision(&self) -> i64 {
        match self {
            QuarterGrid::Anchors { subdivision, .. } | QuarterGrid::Linear { subdivision, .. } => *subdivision,
        }
    }

    fn quarter_s(&self) -> f64 {
        match self {
            QuarterGrid::Anchors { .. } => {
                let t0 = self.time(Rational32::ZERO);
                self.time(Rational32::ONE) - t0
            }
            QuarterGrid::Linear { quarter_s, .. } => *quarter_s,
        }
    }

    fn time(&self, q: Rational32) -> f64 {
        match self {
            QuarterGrid::Anchors { map, .. } => map.time_at(q),
            QuarterGrid::Linear { t0, quarter_s, .. } => t0 + q.to_f64() * quarter_s,
        }
    }

    fn quarter(&self, t: f64) -> f64 {
        match self {
            QuarterGrid::Anchors { map, .. } => map.quarter_at(t),
            QuarterGrid::Linear { t0, quarter_s, .. } => (t - t0) / quarter_s,
        }
    }
}

/// A pulse within a quarter (a fraction of it), and its weight: the heavier, the nearer a
/// position must be to round to it.
#[derive(Clone, Copy, Debug)]
struct GridEntry {
    pulse: Rational32,
    weight: f64,
}

impl GridEntry {
    const fn new(num: i32, den: i32, weight: f64) -> GridEntry {
        GridEntry { pulse: Rational32::new(num, den), weight }
    }

    fn value(&self) -> f64 {
        self.pulse.to_f64()
    }
}

/// The pulse table of each level, built as far as asked for: level 0 holds the quarters, level 1
/// the subdivision's pulses, and each further level halves the last.
struct GridTables {
    tables: Vec<Vec<GridEntry>>,
}

impl GridTables {
    fn new(triplet: bool) -> GridTables {
        let e = GridEntry::new;
        let quarters = vec![e(0, 1, 1.0), e(1, 1, 1.0)];
        let first = if triplet {
            vec![e(0, 3, 1.0), e(1, 3, 3.0), e(2, 3, 3.0), e(3, 3, 1.0)]
        } else {
            vec![e(0, 2, 1.0), e(1, 2, 2.0), e(2, 2, 1.0)]
        };
        GridTables { tables: vec![quarters, first] }
    }

    /// Table of `level`: previous entries keep their weights; new midpoints weigh the denominator.
    fn level(&mut self, level: usize) -> &[GridEntry] {
        while self.tables.len() <= level {
            let last = &self.tables[self.tables.len() - 1];
            let d = 2 * (last.len() as i32 - 1);
            // The previous entries at even pulses, midpoints between them.
            let weights = last.iter().flat_map(|entry| [entry.weight, f64::from(d)]);
            let next = (0..=d).zip(weights).map(|(k, weight)| GridEntry::new(k, d, weight)).collect();
            self.tables.push(next);
        }
        &self.tables[level]
    }
}

/// Weights closer than this count as equal, and then the lower pulse's weight is boosted.
const EQUAL_WEIGHT: f64 = 0.1;
const LOWER_PULSE_BIAS: f64 = 1.5;

/// The table entry nearest the fraction `f` of a quarter, by weighted distance.
fn round_to_grid(f: f64, table: &[GridEntry]) -> Rational32 {
    if table.len() < 2 || f <= 0.0 {
        return Rational32::ZERO;
    }
    if f >= 1.0 {
        return Rational32::ONE;
    }
    // Only a NaN fraction falls in no pair.
    let pair = table.windows(2).find(|w| w[0].value() <= f && f <= w[1].value()).unwrap_or(&table[table.len() - 2..]);
    let (lo, hi) = (&pair[0], &pair[1]);
    let equal_weights = (lo.weight - hi.weight).abs() < EQUAL_WEIGHT;
    let lower_weight = if equal_weights { lo.weight * LOWER_PULSE_BIAS } else { lo.weight };
    if (hi.value() - f) * hi.weight <= (f - lo.value()) * lower_weight { hi.pulse } else { lo.pulse }
}

/// Whether the pulses of quarter position `q` fit the 32-bit quarters.
fn has_pulses(q: f64) -> bool {
    (f64::from(i32::MIN)..f64::from(i32::MAX)).contains(&q.floor())
}

/// The pulse of quarter position `q` (one that [`has_pulses`]) at `level`.
fn assign(q: f64, level: usize, tables: &mut GridTables) -> Rational32 {
    // Whole quarter at or before `q`, so the fraction is in [0, 1) everywhere.
    let i = q.floor();
    Rational32::int(i as i32) + round_to_grid(q - i, tables.level(level))
}

/// The level whose pulses are nearest [`AUTO_GRID_NOTE_S`] long.
fn auto_level(quarter_s: f64, triplet: bool) -> usize {
    let r = quarter_s / AUTO_GRID_NOTE_S;
    if r < 1.5 {
        return 0;
    }
    // Pulses per quarter double per level, from 2 (3 for triplets); the first at least `r` wins.
    // Counts reach infinity within about 1000 levels, which ends the loop.
    let (mut level, mut coarser, mut pulses) = (1, 1.0, if triplet { 3.0 } else { 2.0 });
    while pulses < r {
        (level, coarser, pulses) = (level + 1, pulses, 2.0 * pulses);
    }
    if (coarser - r).abs() < (pulses - r).abs() { level - 1 } else { level }
}

/// Table level of `value`: level 0 holds quarters, each further level halves them.
fn note_level(value: NoteValue) -> usize {
    match value {
        NoteValue::Quarter => 0,
        NoteValue::Eighth => 1,
        NoteValue::Sixteenth => 2,
        NoteValue::ThirtySecond => 3,
    }
}

/// First quarter length (s) of `tempo`, as quantize measures it.
pub(super) fn first_quarter_s(tempo: &TempoSpec) -> f64 {
    QuarterGrid::new(tempo).quarter_s()
}

/// A grid step shorter than this (seconds) is no step: an [`Error::Input`].
const MIN_GRID_LINE_STEP_S: f64 = 0.02;

/// Times (s) of the grid's lines from the last at or before `from` to the first at or after `to`.
/// `Error::Input` if lines are under [`MIN_GRID_LINE_STEP_S`] apart at the first quarter, or the
/// span is outside the 32-bit quarters.
pub(super) fn grid_lines(tempo: &TempoSpec, grid: QuantizeGrid, from: f64, to: f64, tool: &str) -> Result<Vec<f64>> {
    let quarters = QuarterGrid::new(tempo);
    let (level, triplet) = grid_level(grid, quarters.subdivision(), quarters.quarter_s())?;
    // Pulses per quarter, as in [`auto_level`].
    let per_quarter = if level == 0 { 1i64 } else { (if triplet { 3 } else { 2 }) << (level - 1).min(20) };
    let step_s = quarters.quarter_s() / per_quarter as f64;
    // Written so that a NaN step is rejected too.
    if step_s.is_nan() || step_s < MIN_GRID_LINE_STEP_S {
        return Err(Error::input(format!(
            "{tool}: steps of {step_s} s (grid {grid}) are shorter than {MIN_GRID_LINE_STEP_S} s"
        )));
    }
    let (first, last) = (quarters.quarter(from).floor(), quarters.quarter(to).ceil());
    if !has_pulses(first) || !has_pulses(last) {
        return Err(Error::input(format!("{tool}: quarters {first} to {last} are outside the 32-bit quarters")));
    }
    let pulses = (first as i64 * per_quarter)..=(last as i64 * per_quarter);
    Ok(pulses
        .map(|pulse| {
            let whole = Rational32::int(pulse.div_euclid(per_quarter) as i32);
            quarters.time(whole + Rational32::new(pulse.rem_euclid(per_quarter) as i32, per_quarter as i32))
        })
        .collect())
}

/// The table level of `grid`, and whether its pulses are triplets; an automatic grid takes
/// triplets from a subdivision that 3 divides. `Error::Unsupported` for triplet quarters.
fn grid_level(grid: QuantizeGrid, subdivision: i64, quarter_s: f64) -> Result<(usize, bool)> {
    let (value, triplet) = match grid {
        QuantizeGrid::Auto => {
            let triplet = subdivision % 3 == 0;
            return Ok((auto_level(quarter_s, triplet), triplet));
        }
        QuantizeGrid::Note { value, triplet } => (value, triplet),
    };
    if triplet && value == NoteValue::Quarter {
        return Err(Error::unsupported(format!("quantize grid {grid}: triplet grids coarser than 1/8T")));
    }
    Ok((note_level(value), triplet))
}

/// Pulse of each quarter position in `quarters`, strictly increasing where [`MAX_PASSES`] passes
/// manage it. `Error::Input` if a pulse does not fit the 32-bit quarters.
fn pulse_assignment(quarters: &[f64], grid: QuantizeGrid, subdivision: i64, quarter_s: f64) -> Result<Vec<Rational32>> {
    let (level, triplet) = grid_level(grid, subdivision, quarter_s)?;
    if let Some(q) = quarters.iter().find(|&&q| !has_pulses(q)) {
        return Err(Error::input(format!("quantize: a note at quarter {q} is outside the 32-bit quarters")));
    }
    let mut tables = GridTables::new(triplet);
    let mut pulses: Vec<Rational32> = quarters.iter().map(|&q| assign(q, level, &mut tables)).collect();
    // Coarsest level giving note `j` its current pulse (always found below the limit).
    let coarsest_level = |j: usize, pulses: &[Rational32], tables: &mut GridTables| -> usize {
        (0..LEVEL_SEARCH_LIMIT)
            .find(|&l| assign(quarters[j], l, tables) == pulses[j])
            .expect("every pulse was assigned below the search limit")
    };
    let ordered = |pulses: &[Rational32], j: usize| pulses[j + 1] > pulses[j];
    let pairs = 0..pulses.len().saturating_sub(1);
    for _ in 0..MAX_PASSES {
        if pairs.clone().all(|j| ordered(&pulses, j)) {
            break;
        }
        for j in pairs.clone() {
            if ordered(&pulses, j) {
                continue;
            }
            let start = coarsest_level(j, &pulses, &mut tables)
                .max(coarsest_level(j + 1, &pulses, &mut tables))
                .min(MAX_START_LEVEL);
            for level in start + 1..=FINEST_FIX_LEVEL {
                pulses[j] = assign(quarters[j], level, &mut tables);
                pulses[j + 1] = assign(quarters[j + 1], level, &mut tables);
                if ordered(&pulses, j) {
                    break;
                }
            }
        }
    }
    Ok(pulses)
}

/// Warp knot: an anchor's current time and quantized time.
#[derive(Clone, Copy, Debug)]
struct WarpPoint {
    from: f64,
    to: f64,
}

/// Inserts `point` at its sorted position, unless a segment to a neighbor would get a slope
/// outside the bounds.
fn insert_point(points: &mut Vec<WarpPoint>, point: WarpPoint) {
    let slope_ok = |a: WarpPoint, b: WarpPoint| -> bool {
        if a.from == b.from || a.to == b.to {
            return false;
        }
        let r = (b.from - a.from) / (b.to - a.to);
        (QUANTIZE_MIN_SLOPE..=QUANTIZE_MAX_SLOPE).contains(&r)
    };
    // `points` stays sorted by `from`, so this is the slot after the last point at or before it.
    let at = points.partition_point(|p| p.from <= point.from);
    let prev_ok = at.checked_sub(1).is_none_or(|k| slope_ok(points[k], point));
    let next_ok = at >= points.len() || slope_ok(point, points[at]);
    if prev_ok && next_ok {
        points.insert(at, point);
    }
}

/// Quantizes the beat points of all elements to `grid` at `strength` (0..=1); with
/// `keep_approach`, a voice onset after the anchor is the beat point.
pub(super) fn quantize_time(
    timeline: &mut ElementTimeline,
    strength: f64,
    grid: QuantizeGrid,
    tempo: &TempoSpec,
    keep_approach: bool,
) -> Result<()> {
    let tempo = QuarterGrid::new(tempo);
    // How far (s) each element's beat point lies after its anchor.
    let leads: Vec<f64> =
        timeline.elements().iter().map(|el| if keep_approach { el.source().voice_lead() } else { 0.0 }).collect();
    let beat = |k: usize| timeline.elements()[k].source().anchor_time() + leads[k];
    let quarters: Vec<f64> = (0..leads.len()).map(|k| tempo.quarter(beat(k))).collect();
    let pulses = pulse_assignment(&quarters, grid, tempo.subdivision(), tempo.quarter_s())?;
    if pulses.is_empty() {
        return Ok(());
    }
    let mut points: Vec<WarpPoint> = Vec::new();
    for (k, (el, p)) in timeline.elements().iter().zip(&pulses).enumerate() {
        let to = pull_towards(beat(k), tempo.time(*p), QUANTIZE_DEAD_ZONE_S, strength) - leads[k];
        insert_point(&mut points, WarpPoint { from: el.anchor_time(), to });
    }
    let warp = warp_through(&points);
    timeline.warp(|t| warp.at(t, Ends::Extrapolate));
    Ok(())
}

/// Warp through `points` (non-empty), the identity beyond [`QUANTIZE_IDENTITY_S`] at either end.
fn warp_through(points: &[WarpPoint]) -> PointCurve {
    let (lead, tail) = (points[0].from - QUANTIZE_IDENTITY_S, points[points.len() - 1].from + QUANTIZE_IDENTITY_S);
    let xs = [lead].into_iter().chain(points.iter().map(|p| p.from)).chain([tail]).collect();
    let ys = [lead].into_iter().chain(points.iter().map(|p| p.to)).chain([tail]).collect();
    PointCurve::new(xs, ys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_approach_puts_the_voice_onset_on_the_grid() {
        use crate::render::model::{ModelElement, RenderModel};
        use crate::render::settings::{NoteEdit, TempoGrid};
        let sr = 1000.0;
        // A note on quarter 0, and one at 0.9 s whose voice starts 80 ms after its anchor.
        let first = ModelElement::plain(0, 900, Some(6000.0));
        let second = ModelElement { voice_onset: Some(80), ..ModelElement::plain(900, 1000, Some(6000.0)) };
        let model = RenderModel::without_audio(sr, vec![first, second]);
        let tempo = TempoSpec::Grid(TempoGrid::new(0.0, 0.5, 2).unwrap());
        let anchor_after = |keep: bool| {
            let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default(); 2]);
            quantize_time(&mut timeline, 1.0, "1/4".parse().unwrap(), &tempo, keep).unwrap();
            timeline.elements()[1].anchor_time()
        };
        // Kept, the voice onset goes on quarter 2 at 1 s and the lead-in stays ahead of it.
        assert!((anchor_after(true) - 0.92).abs() < 1e-9, "{}", anchor_after(true));
        // Corrected, the anchor goes there.
        assert!((anchor_after(false) - 1.0).abs() < 1e-9, "{}", anchor_after(false));
    }

    #[test]
    fn grid_lines_are_the_pulses_of_the_note_value_around_the_span() {
        use crate::render::settings::TempoGrid;
        let tempo = TempoSpec::Grid(TempoGrid::new(0.1, 0.5, 2).unwrap());
        let lines = |grid: &str, from: f64, to: f64| grid_lines(&tempo, grid.parse().unwrap(), from, to, "arpeggio");
        let close = |got: &[f64], want: &[f64]| {
            assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
            assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9), "{got:?} vs {want:?}");
        };
        // Quarters at 0.1, 0.6, 1.1 s: the lines from the quarter before the span to the one after.
        close(&lines("1/4", 0.2, 1.0).unwrap(), &[0.1, 0.6, 1.1]);
        close(&lines("1/8", 0.2, 0.5).unwrap(), &[0.1, 0.35, 0.6]);
        close(&lines("1/16", 0.1, 0.6).unwrap(), &[0.1, 0.225, 0.35, 0.475, 0.6]);
        close(&lines("1/8T", 0.1, 0.6).unwrap(), &[0.1, 0.1 + 0.5 / 3.0, 0.1 + 1.0 / 3.0, 0.6]);
        // Before the tempo's quarter 0 too.
        close(&lines("1/8", -0.3, -0.2).unwrap(), &[-0.4, -0.15, 0.1]);
        // An automatic grid takes the pulses nearest 0.15 s: sixteenths of this quarter.
        close(&lines("auto", 0.1, 0.3).unwrap(), &[0.1, 0.225, 0.35, 0.475, 0.6]);
        let anchor = |q: i32, time: f64| crate::musical::tempo::QuarterAnchor { quarter: Rational32::int(q), time };
        let map = TempoMap::from_anchors(&[anchor(0, 0.0), anchor(1, 0.4), anchor(2, 1.0)], &[]).unwrap();
        let mapped = grid_lines(&TempoSpec::Map(map), "1/8".parse().unwrap(), 0.1, 0.9, "arpeggio").unwrap();
        close(&mapped, &[0.0, 0.2, 0.4, 0.7, 1.0]);
        // Steps too short to hear as steps, and a grid quantizing does not have, are refused.
        let fast = TempoSpec::Grid(TempoGrid::new(0.0, 0.1, 2).unwrap());
        let e = grid_lines(&fast, "1/32".parse().unwrap(), 0.0, 1.0, "arpeggio").unwrap_err();
        assert!(matches!(&e, Error::Input(m) if m.starts_with("arpeggio: steps of 0.0125 s")), "{e}");
        assert!(matches!(lines("1/4T", 0.0, 1.0), Err(Error::Unsupported(_))));
        let far = grid_lines(&tempo, "1/8".parse().unwrap(), 0.0, 1e12, "arpeggio").unwrap_err();
        assert!(matches!(&far, Error::Input(m) if m.contains("32-bit quarters")), "{far}");
    }

    #[test]
    fn auto_level_picks_pulses_nearest_the_auto_note_length() {
        assert_eq!(auto_level(0.2, false), 0);
        assert_eq!(auto_level(0.5, false), 2);
        assert_eq!(auto_level(0.5, true), 1);
    }

    #[test]
    fn auto_level_has_the_pulse_count_nearest_the_quarter_in_auto_notes_for_any_quarter() {
        for triplet in [false, true] {
            // Pulses per quarter at each level.
            let pulses = |level: usize| match level {
                0 => 1.0,
                _ => f64::from(if triplet { 3 } else { 2 }) * 2f64.powi(level as i32 - 1),
            };
            for quarter_s in [0.001, 0.2, 0.225, 0.3, 0.32, 0.45, 0.5, 0.6, 0.9, 1.0, 2.4, 3.0, 60.0, 3600.0, 1e15] {
                let r = quarter_s / AUTO_GRID_NOTE_S;
                let level = auto_level(quarter_s, triplet);
                if r < 1.5 {
                    assert_eq!(level, 0, "{quarter_s} s: under one and a half auto notes");
                    continue;
                }
                let distance = |l: usize| (pulses(l) - r).abs();
                // No level is nearer, and a finer one is further.
                assert!((0..level).all(|l| distance(level) <= distance(l)), "{quarter_s} s, {triplet}: {level}");
                assert!((level + 1..80).all(|l| distance(level) < distance(l)), "{quarter_s} s, {triplet}: {level}");
            }
            assert!(auto_level(f64::MAX, triplet) > 1000);
            assert!(auto_level(f64::INFINITY, triplet) > 1000);
            assert_eq!(auto_level(f64::NAN, triplet), 1);
        }
    }

    #[test]
    fn note_grids_take_the_level_of_their_note_value() {
        let level = |value, triplet| grid_level(QuantizeGrid::Note { value, triplet }, 2, 0.5);
        for (value, want) in NoteValue::ALL.into_iter().zip(0..) {
            assert_eq!(level(value, false).unwrap(), (want, false), "{value:?}");
            assert_eq!(1 << want, value.denominator() / 4, "{value:?}: each level halves the pulses");
            if value != NoteValue::Quarter {
                assert_eq!(level(value, true).unwrap(), (want, true), "{value:?} triplets");
            }
        }
        assert!(matches!(level(NoteValue::Quarter, true), Err(Error::Unsupported(_))));
    }

    #[test]
    fn positions_before_quarter_0_snap_to_the_grid_like_later_ones() {
        let mut tables = GridTables::new(false);
        // Level 2: sixteenths.
        assert_eq!(assign(-0.3, 2, &mut tables), Rational32::new(-1, 4));
        for q in [-2.9, -1.6, -1.1, -0.7, -0.3, -0.05] {
            for level in 0..4 {
                let shifted = assign(q + 4.0, level, &mut tables) - Rational32::int(4);
                assert_eq!(assign(q, level, &mut tables), shifted, "q {q}, level {level}");
            }
        }
    }

    #[test]
    fn quarters_whose_pulses_do_not_fit_are_an_input_error() {
        assert!(has_pulses(-2_147_483_648.0) && has_pulses(2_147_483_646.9) && has_pulses(-0.5));
        for q in [2_147_483_647.0, -2_147_483_648.5, 1e300, f64::NAN] {
            assert!(!has_pulses(q), "{q}");
            let e = pulse_assignment(&[0.0, q], QuantizeGrid::Auto, 2, 0.5).unwrap_err();
            assert!(matches!(&e, Error::Input(m) if m.starts_with("quantize: a note at quarter")), "{q}: {e}");
        }
        let mut tables = GridTables::new(false);
        assert_eq!(assign(2_147_483_646.9, 0, &mut tables), Rational32::int(i32::MAX));
        assert_eq!(assign(-2_147_483_647.9, 0, &mut tables), Rational32::int(-2_147_483_648));
    }

    #[test]
    fn notes_on_one_pulse_are_parted_at_finer_levels() {
        let quarters_grid = QuantizeGrid::Note { value: NoteValue::Quarter, triplet: false };
        let pulses = |quarters: &[f64]| pulse_assignment(quarters, quarters_grid, 2, 0.5).unwrap();
        let r = Rational32::new;
        // Apart already: each on its quarter.
        assert_eq!(pulses(&[0.1, 1.2, 2.6]), [r(0, 1), r(1, 1), r(3, 1)]);
        // Two notes on quarter 0: eighths leave both there, sixteenths part them.
        assert_eq!(pulses(&[0.1, 0.3]), [r(0, 1), r(1, 4)]);
        // A third behind them lands on quarter 0 again: it and its neighbor (on a sixteenth by
        // now) go on to thirty-seconds, where the neighbor keeps its pulse.
        assert_eq!(pulses(&[0.1, 0.3, 0.35]), [r(0, 1), r(1, 4), r(3, 8)]);
        // The notes after a parted pair keep the grid's pulses.
        assert_eq!(pulses(&[0.1, 0.3, 1.2, 2.6]), [r(0, 1), r(1, 4), r(1, 1), r(3, 1)]);
        // Notes at one position cannot be parted: every pass leaves them on one pulse of the
        // finest level, and the passes end.
        let finest = assign(0.31, FINEST_FIX_LEVEL, &mut GridTables::new(false));
        assert_eq!(pulses(&[0.31, 0.31, 1.2]), [finest, finest, r(1, 1)]);
        assert_eq!(finest, r(635, 2048));
        // Two notes on one triplet eighth part on triplet sixteenths.
        let triplets = QuantizeGrid::Note { value: NoteValue::Eighth, triplet: true };
        let parted = pulse_assignment(&[0.3, 0.45], triplets, 3, 0.5).unwrap();
        assert_eq!(parted, [r(1, 3), r(1, 2)]);
    }

    #[test]
    fn inserted_points_stay_sorted_and_within_slope_bounds() {
        let mut points = Vec::new();
        for (from, to) in [(1.0, 1.0), (0.5, 0.5), (2.0, 2.1), (2.0, 2.2), (1.5, 1.49), (3.0, 3.0), (f64::NAN, 0.0)] {
            insert_point(&mut points, WarpPoint { from, to });
        }
        let froms: Vec<f64> = points.iter().map(|p| p.from).collect();
        assert_eq!(froms, [0.5, 1.0, 1.5, 2.0, 3.0]);
    }
}
