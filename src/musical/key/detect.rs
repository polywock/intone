//! Key detection: notes on a grid of 32nd-note cells, folded into a chroma per quarter and matched
//! against the seventh chords of each major key.

use std::ops::Range;

use super::{Key, KeyMode, MAJOR_STEPS};
use crate::analysis::Note;
use crate::analysis::engine::EngineResult;
use crate::analysis::slices::slices_per_note;
use crate::analysis::vibrato::horizontality;
use crate::dsp::hops::slice_hop;
use crate::dsp::{FirEdge, first_max, smooth_hann};
use crate::error::{Error, Result};
use crate::musical::peaks::normalize_peak;
use crate::musical::pitch::PitchClass;
use crate::musical::tempo::{QuarterAnchor, TempoMap};
use crate::rational::Rational32;
use crate::util::index::{clamp_to_len, signed};
use crate::util::{Arena, Id};

/// Cells per quarter note (32nd notes).
const CELLS_PER_QUARTER: usize = 8;
/// Quarters per bar: the grid covers whole bars of 4/4.
const BAR_QUARTERS: i64 = 4;
/// MIDI pitches `0..N_PITCHES`.
const N_PITCHES: usize = 128;
/// MIDI pitch of middle C.
const MIDDLE_C: i64 = 60;
/// Semitones above a major tonic that are in its scale.
const IONIAN: [bool; 12] = {
    let mut on = [false; 12];
    let mut i = 0;
    while i < MAJOR_STEPS.len() {
        on[MAJOR_STEPS[i] as usize] = true;
        i += 1;
    }
    on
};

/// Chord degrees, as semitones above the key's tonic.
const TONIC: usize = 0;
const SUPERTONIC: usize = 2;
const DOMINANT: usize = 7;
const SUBMEDIANT: usize = 9;
/// Degrees whose seventh chords can stand for the key (I, V, vi, ii).
const MAJOR_LIKE: [usize; 4] = [TONIC, SUPERTONIC, DOMINANT, SUBMEDIANT];

/// Cents from a pitch to the fundamentals of its 5th and 7th harmonics: −1200·log₂5, −1200·log₂7.
const HARMONIC_OFFSETS: [f64; 2] = [-2786.3137, -3368.826];
/// Hann width (cells) smoothing a note's per-cell values along its run.
const RUN_SMOOTH_WIDTH: f64 = 1.0;
/// Exponent turning a cell's quality and loudness into its weight.
const QUALITY_EXPONENT: f64 = 2.0 / 7.0;
/// Knee of the curve compressing chroma weights.
const CHROMA_KNEE: f64 = 0.3;
/// Quality prior of a cell measured from slices, which have no harmonic analysis.
const SLICE_QUALITY_PRIOR: f64 = 0.5;
/// A note explains another as its 5th or 7th harmonic within this many cents.
const HARMONIC_TOLERANCE_CENTS: f64 = 10.0;
/// Scale applied to key scores before they gate and weigh readings.
const KEY_SCORE_SCALE: f64 = 0.25;
/// A reading is a candidate when its scaled key score and chord fit both reach this.
const MIN_FIT: f64 = 0.01;
/// Only this many of the best readings can be promoted.
const MAX_PROMOTED: usize = 10;
/// Key histogram values below this fade out...
const FADE_TOP: f64 = 0.01;
/// ...to 0 at this; `FADE_TOP` is twice it.
const FADE_FLOOR: f64 = 0.005;
/// Candidates within this fraction of the best weight are tied roots.
const ROOT_TIE_RATIO: f64 = 0.95;
/// A minor reading (vi or ii) yields to its key's major tonic within this fraction of its weight.
const TONIC_PREFERENCE: f64 = 0.97;
/// Smallest weight a ranked candidate needs to be chosen.
const MIN_WEIGHT: f64 = 0.001;
/// Smallest tonality a slice counts with.
const TONALITY_FLOOR: f64 = 0.001;
/// Smoothing of the cell tuning histogram (cents).
const TUNING_HIST_SMOOTHING: f64 = 20.0;
/// Tuning offsets (cents) above this read as flat of the next semitone.
const MAX_TUNING_OFFSET: i64 = 50;
/// Knee and steepness of the [`shape`] curve for closeness to tuning and harmonic strength.
const WEIGHT_KNEE: f64 = 0.5;
const STEEPNESS: f64 = 2.0;
/// Power of a cell's loudness relative to its note's loudest cell.
const LOUDNESS_POWER: f64 = 1.5;
/// How much a key's scale tones (less the others) add to its best chord fit.
const SCALE_TONE_WEIGHT: f64 = 0.5;
/// Below this many readings, the best one is taken as it is.
const MIN_READINGS: usize = 4;

/// Default tempo for key detection without a detected one: 120 bpm from time 0.
fn default_tempo() -> Result<TempoMap> {
    let anchors =
        [QuarterAnchor { quarter: Rational32::ZERO, time: 0.0 }, QuarterAnchor { quarter: Rational32::ONE, time: 0.5 }];
    TempoMap::from_anchors(&anchors, &[]).map_err(|e| Error::invariant(format!("key: default tempo map: {e}")))
}

/// Cell nearest to time `t` on `tempo`, counted from quarter 0.
fn cell_at(tempo: &TempoMap, t: f64) -> i64 {
    (tempo.quarter_at(t) * CELLS_PER_QUARTER as f64).round() as i64
}

/// Quarter position of cell `c`.
fn cell_quarter(c: i64) -> Rational32 {
    Rational32::new(c as i32, CELLS_PER_QUARTER as i32)
}

/// One analysis slice of a note.
#[derive(Clone, Copy, Debug)]
struct Slice {
    tonality: f64,
    cents: f64,
    magnitude: f64,
    without_vibrato: f64,
    horizontality: f64,
}

/// A note with its analysis slices, all finite.
struct Element {
    start: f64,
    duration: f64,
    /// MIDI pitch nearest the note's pitch center, if in range.
    pitch: Option<usize>,
    silent: bool,
    slices: Vec<Slice>,
}

/// MIDI pitch nearest `pitch_center` (cents), middle C at the
/// [tuning anchor](crate::MusicalContext::tuning_anchor).
fn midi_pitch(pitch_center: f64, tuning_anchor: f64) -> i64 {
    MIDDLE_C + ((pitch_center - tuning_anchor) / 100.0).round() as i64
}

/// Duration (s) of one analysis slice at sample rate `sr`.
fn slice_duration(sr: f64) -> f64 {
    slice_hop(sr) as f64 / sr
}

/// The notes as elements, middle C at the [tuning anchor](crate::MusicalContext::tuning_anchor).
fn elements(notes: &[Note], engine: &EngineResult, tuning_anchor: f64) -> Vec<Element> {
    let sr = engine.sr;
    let (without_vibrato, horiz) = horizontality(&engine.slice_cents, slice_duration(sr));
    let slice = |s: usize| Slice {
        tonality: engine.slice_quality[s],
        cents: engine.slice_cents[s],
        magnitude: engine.slice_envelope[s],
        without_vibrato: without_vibrato[s],
        horizontality: horiz[s],
    };
    let slices = slices_per_note(notes, engine.slice_cents.len(), sr, signed(slice_hop(sr)));
    notes
        .iter()
        .zip(&slices)
        .map(|(note, ix)| Element {
            start: note.start as f64 / sr,
            duration: note.len as f64 / sr,
            pitch: note
                .pitch_center
                .map(|c| midi_pitch(c, tuning_anchor))
                .and_then(|p| usize::try_from(p).ok())
                .filter(|&p| p < N_PITCHES),
            silent: note.silent,
            slices: ix.iter().map(|&s| slice(s)).collect(),
        })
        .collect()
}

/// One note's share of one cell.
#[derive(Clone, Debug)]
struct HarmonyNote {
    element: usize,
    magnitude: f64,
    tonality: f64,
    without_vibrato: f64,
    horizontality: f64,
    cents: f64,
    /// Harmonic quality prior, smoothed along the run: [`SLICE_QUALITY_PRIOR`] if measured from
    /// slices, else 1.
    quality_prior: f64,
    /// Mean pitch before smoothing, which harmonics are matched to.
    unsmoothed_cents: f64,
}

impl HarmonyNote {
    fn new(pitch: usize, element: usize) -> Self {
        let cents = pitch as f64 * 100.0;
        HarmonyNote {
            element,
            magnitude: 1.0,
            tonality: 1.0,
            without_vibrato: cents,
            horizontality: 1.0,
            cents,
            quality_prior: 1.0,
            unsmoothed_cents: cents,
        }
    }

    /// Sets the cell's values to the means over `slices` (at least one).
    fn set_cell_means(&mut self, slices: &[Slice]) {
        let mut magnitude_sum = 0.0f64;
        let mut tonality_sum = 0.0f64;
        let mut cents_sum = 0.0f64;
        let mut without_vibrato_sum = 0.0f64;
        let mut horizontality_sum = 0.0f64;
        for s in slices {
            let tonality = s.tonality.clamp(TONALITY_FLOOR, 1.0);
            tonality_sum += tonality * tonality;
            horizontality_sum += s.horizontality;
            magnitude_sum += s.magnitude;
            cents_sum += s.cents;
            without_vibrato_sum += s.without_vibrato;
        }
        let n_slices = slices.len() as f64;
        self.magnitude = magnitude_sum / n_slices;
        self.tonality = tonality_sum / n_slices;
        self.without_vibrato = without_vibrato_sum / n_slices;
        self.horizontality = horizontality_sum / n_slices;
        self.cents = cents_sum / n_slices;
        self.quality_prior = SLICE_QUALITY_PRIOR;
        self.unsmoothed_cents = self.cents;
    }
}

type HarmonyId = Id<HarmonyNote>;

/// Whole bars covering the notes, each cell's notes, and each pitch's row.
struct KeyGrid {
    n_quarters: usize,
    /// Number of the first cell, counted from quarter 0.
    first_cell: i64,
    notes: Arena<HarmonyNote>,
    cells: Vec<Vec<HarmonyId>>,
    /// Per pitch, the note in each cell.
    rows: Vec<Vec<Option<HarmonyId>>>,
    used: [bool; N_PITCHES],
    /// Loudest cell of each element (1 if none measured).
    max_magnitude: Vec<f64>,
}

/// The earliest start and latest end of `elements` (at least one).
fn time_extent(elements: &[Element]) -> (f64, f64) {
    let t_first = elements.iter().map(|e| e.start).fold(f64::INFINITY, f64::min);
    let t_last = elements.iter().map(|e| e.start + e.duration).fold(f64::NEG_INFINITY, f64::max);
    (t_first, t_last)
}

/// Runs of occupied cells in a pitch row.
fn runs(row: &[Option<HarmonyId>]) -> Vec<Range<usize>> {
    let mut start = 0;
    row.chunk_by(|a, b| a.is_some() == b.is_some())
        .filter_map(|chunk| {
            let run = start..start + chunk.len();
            start = run.end;
            chunk[0].is_some().then_some(run)
        })
        .collect()
}

/// `x^e`, with `e` falling from `steepness` at 0 through 1 at `knee` to `1 / steepness` at 1.
fn shape(x: f64, knee: f64, steepness: f64) -> f64 {
    let e = if x <= knee {
        (1.0 - x / knee) * (steepness - 1.0) + 1.0
    } else {
        1.0 / ((x - knee) / (1.0 - knee) * (steepness - 1.0) + 1.0)
    };
    x.powf(e)
}

impl KeyGrid {
    /// Cell grid of `elements` on `tempo` (slices last `slice_s` s); `None` without elements.
    fn build(elements: &[Element], tempo: &TempoMap, slice_s: f64) -> Option<KeyGrid> {
        if elements.is_empty() {
            return None;
        }
        let (t_first, t_last) = time_extent(elements);
        let q_first = tempo.quarter_at(t_first).floor() as i64;
        let q_last = tempo.quarter_at(t_last).ceil() as i64;
        let origin = BAR_QUARTERS * q_first.div_euclid(BAR_QUARTERS);
        // `q_last` rounded up to a whole bar.
        let end = BAR_QUARTERS * -(-q_last).div_euclid(BAR_QUARTERS);
        let n_quarters = usize::try_from(end - origin).unwrap_or(0);
        let n_cells = CELLS_PER_QUARTER * n_quarters;
        let mut grid = KeyGrid {
            n_quarters,
            first_cell: signed(CELLS_PER_QUARTER) * origin,
            notes: Arena::new(),
            cells: vec![Vec::new(); n_cells],
            rows: vec![vec![None; n_cells]; N_PITCHES],
            used: [false; N_PITCHES],
            max_magnitude: vec![1.0; elements.len()],
        };
        let mut order: Vec<usize> = (0..elements.len()).collect();
        order.sort_by(|&a, &b| elements[a].start.total_cmp(&elements[b].start));
        for k in order {
            grid.place(k, &elements[k], tempo, slice_s);
        }
        Some(grid)
    }

    /// Puts element `k` (`e`, unless silent or unpitched) in each cell it covers, with the means of
    /// its slices there, and records its loudest cell.
    fn place(&mut self, k: usize, e: &Element, tempo: &TempoMap, slice_s: f64) {
        let Some(p) = e.pitch.filter(|_| !e.silent) else { return };
        let n_slices = e.slices.len();
        let slice_at = |c: i64| ((tempo.time_at(cell_quarter(c)) - e.start) / slice_s).round() as i64;
        let c_start = cell_at(tempo, e.start);
        let c_end = cell_at(tempo, e.start + e.duration).max(c_start + 1);
        let mut loudest = 0.0f64;
        for c in c_start..c_end.min(self.first_cell + signed(self.cells.len())) {
            let Ok(cell) = usize::try_from(c - self.first_cell) else { continue };
            let mut h = HarmonyNote::new(p, k);
            if n_slices > 0 {
                // A cell takes at least the first or last slice when it lies before or past them.
                let s0 = clamp_to_len(slice_at(c), n_slices - 1);
                let s1 = clamp_to_len(slice_at(c + 1), n_slices).max(1);
                if s1 > s0 {
                    h.set_cell_means(&e.slices[s0..s1]);
                    loudest = loudest.max(h.magnitude);
                }
            }
            self.insert(p, cell, h);
        }
        self.max_magnitude[k] = if loudest == 0.0 { 1.0 } else { loudest };
    }

    /// Puts `h` in `cell` as the note of pitch `p` there: a cell holds one note per pitch, so a
    /// later note of the pitch replaces an earlier one.
    fn insert(&mut self, p: usize, cell: usize, h: HarmonyNote) {
        let id = self.notes.alloc(h);
        if let Some(earlier) = self.rows[p][cell].replace(id) {
            self.cells[cell].retain(|&other| other != earlier);
        }
        self.cells[cell].push(id);
        self.used[p] = true;
    }

    /// Tuning offset in cents (−49..=50) where the cells' pitches without vibrato peak. Unlike
    /// [`detect_tuning`](crate::musical::tuning::detect_tuning), reads the cells as key detection
    /// weighs them.
    fn tuning_offset(&self) -> i64 {
        let mut hist = vec![0.0f64; 100];
        for cell in &self.cells {
            for &id in cell {
                let h = &self.notes[id];
                let b = (h.without_vibrato.round() as i64).rem_euclid(100) as usize;
                hist[b] += (h.tonality * h.horizontality).sqrt();
            }
        }
        let hist = smooth_hann(&hist, TUNING_HIST_SMOOTHING, FirEdge::Circular);
        // The histogram has a bin per cent, so it has a first highest one.
        let index = first_max(&hist).map_or(0, |(index, _)| index as i64);
        if index > MAX_TUNING_OFFSET { index - 100 } else { index }
    }

    /// Notes of each run of occupied cells, per pitch.
    fn pitch_runs(&self) -> Vec<Vec<HarmonyId>> {
        let rows = (0..N_PITCHES).filter(|&p| self.used[p]).map(|p| &self.rows[p]);
        rows.flat_map(|row| runs(row).into_iter().map(|run| row[run].iter().flatten().copied().collect())).collect()
    }

    /// Smooths each cell's horizontality, quality prior and pitch along its run.
    fn smooth_along_runs(&mut self) {
        let fields: [fn(&mut HarmonyNote) -> &mut f64; 3] =
            [|h| &mut h.horizontality, |h| &mut h.quality_prior, |h| &mut h.cents];
        for ids in self.pitch_runs() {
            for field in fields {
                let values: Vec<f64> = ids.iter().map(|&id| *field(&mut self.notes[id])).collect();
                for (&id, v) in ids.iter().zip(smooth_hann(&values, RUN_SMOOTH_WIDTH, FirEdge::Hold)) {
                    *field(&mut self.notes[id]) = v;
                }
            }
        }
    }

    /// Weight of each cell's note (indexed by [`HarmonyId`]) on a [smoothed](Self::smooth_along_runs)
    /// grid: closeness to tuning, run length (square root of whole notes, at most 1), quality and
    /// loudness, lowered for harmonics the cell's other notes explain (`offset` in cents).
    fn weights(&self, offset: f64) -> Vec<f64> {
        let mut weights = vec![0.0f64; self.notes.len()];
        for ids in self.pitch_runs() {
            let whole_notes = ids.len() as f64 / (CELLS_PER_QUARTER as f64 * BAR_QUARTERS as f64);
            let duration_weight = whole_notes.min(1.0).sqrt();
            for &id in &ids {
                let h = &self.notes[id];
                let off_tuning = h.without_vibrato - offset;
                // Cents to the nearest tuned semitone, at most half of one.
                let off_semitone = (off_tuning - (off_tuning / 100.0).round() * 100.0).abs();
                let center_quality = shape(1.0 - off_semitone / 50.0, WEIGHT_KNEE, STEEPNESS);
                let loudness = (h.magnitude / self.max_magnitude[h.element]).powf(LOUDNESS_POWER);
                let quality = ((h.quality_prior * h.horizontality) * loudness).powf(QUALITY_EXPONENT);
                weights[id.index()] = center_quality * (duration_weight * quality);
            }
        }
        self.mask_harmonics(&mut weights);
        weights
    }

    /// Lowers each cell's note weights where another note of the cell is its 5th or 7th harmonic
    /// (within [`HARMONIC_TOLERANCE_CENTS`]), by that note's strength.
    fn mask_harmonics(&self, weights: &mut [f64]) {
        // In place: a later pair sees an earlier pair's lowered weight.
        for cell in &self.cells {
            for (i, &upper) in cell.iter().enumerate() {
                for (j, &fundamental) in cell.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let interval = self.notes[upper].cents - self.notes[fundamental].unsmoothed_cents;
                    for harmonic in HARMONIC_OFFSETS {
                        let miss = (interval + harmonic).abs();
                        if miss < HARMONIC_TOLERANCE_CENTS {
                            let closeness = shape(1.0 - miss / HARMONIC_TOLERANCE_CENTS, WEIGHT_KNEE, STEEPNESS);
                            let strength = shape(weights[fundamental.index()], WEIGHT_KNEE, STEEPNESS);
                            weights[upper.index()] *= 1.0 - closeness * strength;
                        }
                    }
                }
            }
        }
    }

    /// Chroma per quarter: the strongest compressed mean [weight](Self::weights) per pitch class.
    fn chroma(&self, weights: &[f64]) -> Vec<[f64; 12]> {
        let cells = CELLS_PER_QUARTER;
        let mut quarters: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.n_quarters];
        for p in (0..N_PITCHES).filter(|&p| self.used[p]) {
            for (k, quarter) in quarters.iter_mut().enumerate() {
                let mut weight_sum = 0.0f64;
                let mut found = false;
                for id in self.rows[p][cells * k..cells * (k + 1)].iter().flatten() {
                    weight_sum += weights[id.index()];
                    found = true;
                }
                if found {
                    quarter.push((p, weight_sum / cells as f64));
                }
            }
        }
        let (mut cube_sum, mut fourth_power_sum) = (0.0f64, 0.0f64);
        for &(_, w) in quarters.iter().flatten() {
            let cube = w.powf(3.0);
            cube_sum += cube;
            fourth_power_sum += w * cube;
        }
        // Cube-weighted mean weight: the compression reference.
        let reference = if cube_sum > 0.0 { fourth_power_sum / cube_sum } else { 1.0 };
        let mut out = vec![[0.0f64; 12]; self.n_quarters];
        for (row, quarter) in out.iter_mut().zip(&quarters) {
            for &(p, w) in quarter {
                let w = shape((w / reference).min(1.0), CHROMA_KNEE, STEEPNESS);
                row[p % 12] = row[p % 12].max(w);
            }
        }
        out
    }
}

/// Seventh chord on each major-scale degree (`None` off the scale): four scale tones in thirds.
fn seventh_chords() -> [Option<Vec<usize>>; 12] {
    std::array::from_fn(|j| {
        IONIAN[j].then(|| (j..).map(|k| k % 12).filter(|&k| IONIAN[k]).step_by(2).take(4).collect())
    })
}

/// How a major key fits a pitch-class histogram.
struct KeyFit {
    /// Fit of the seventh chord on each degree (0 off the scale).
    chord_fit: [f64; 12],
    /// The key's score.
    score: f64,
}

/// Fit of each major key (index: tonic) to histogram `h`.
fn key_fits(h: &[f64; 12]) -> [KeyFit; 12] {
    let chords = seventh_chords();
    std::array::from_fn(|i| {
        let mut chord_fit = [0.0f64; 12];
        for (j, chord) in chords.iter().enumerate() {
            let Some(chord) = chord else { continue };
            let root = h[(i + j) % 12];
            chord_fit[j] = chord.iter().map(|&t| (root * h[(t + i) % 12]).sqrt()).sum();
        }
        let best_fit = chord_fit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = chord_fit.iter().sum();
        // Scale tones count for the key, the others against it.
        let signed: f64 =
            IONIAN.iter().enumerate().map(|(k, &on)| if on { h[(i + k) % 12] } else { -h[(i + k) % 12] }).sum();
        KeyFit { chord_fit, score: (total * (best_fit + SCALE_TONE_WEIGHT * signed)).max(0.0) }
    })
}

/// Chroma summed over quarters, peak-normalized, with values below [`FADE_TOP`] faded out, then
/// sum-normalized.
fn key_histogram(chroma: &[[f64; 12]]) -> [f64; 12] {
    let mut sum = [0.0f64; 12];
    for row in chroma {
        for k in 0..12 {
            sum[k] += row[k];
        }
    }
    let mut h = [0.0f64; 12];
    h.copy_from_slice(&normalize_peak(&sum));
    for v in &mut h {
        if *v < FADE_TOP {
            *v = if *v >= FADE_FLOOR { *v * ((*v - FADE_FLOOR) / FADE_FLOOR) } else { 0.0 };
        }
    }
    let s: f64 = h.iter().sum();
    if s > 0.0 { h.map(|v| v / s) } else { h }
}

/// Reading of the music as the seventh chord on `degree` (semitones above the tonic) of major key
/// `key`.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    key: PitchClass,
    degree: usize,
    weight: f64,
}

impl Candidate {
    fn tonic(&self) -> PitchClass {
        self.key.transposed(self.degree as i64)
    }
    fn is_major_like(&self) -> bool {
        MAJOR_LIKE.contains(&self.degree)
    }
    /// Key the reading names: minor on the submediant, major otherwise.
    fn key(&self) -> Key {
        let mode = if self.degree == SUBMEDIANT { KeyMode::Minor } else { KeyMode::Major };
        Key { tonic: self.tonic(), mode }
    }
    /// Rereads ii as vi of the key a fourth up, and V as I of the key a fifth up, leaving I and vi.
    fn make_major_minor(&mut self) {
        let t = self.tonic();
        if self.degree == SUPERTONIC {
            self.degree = SUBMEDIANT;
            self.key = t.transposed(-(SUBMEDIANT as i64));
        } else if self.degree == DOMINANT {
            self.degree = TONIC;
            self.key = t;
        }
    }
}

/// Sorts `items` by `field`, largest first, keeping ties in order.
fn sort_descending<T: Copy>(items: &mut [T], field: impl Fn(&T) -> f64) {
    items.sort_by(|a, b| field(b).total_cmp(&field(a)));
}

/// Every (key, degree) reading with key and chord fit at least [`MIN_FIT`], best first.
fn candidates(h: &[f64; 12]) -> Vec<Candidate> {
    let mut out = Vec::new();
    for (key, fit) in key_fits(h).iter().enumerate() {
        let key_weight = fit.score * KEY_SCORE_SCALE;
        if key_weight >= MIN_FIT {
            for (degree, &chord_fit) in fit.chord_fit.iter().enumerate() {
                if chord_fit >= MIN_FIT {
                    let key = PitchClass::wrapping(key as i64);
                    out.push(Candidate { key, degree, weight: key_weight * chord_fit });
                }
            }
        }
    }
    sort_descending(&mut out, |c| c.weight);
    out
}

/// Keys of the leading readings (ranked, at least one): the best one's, and for a major-like best,
/// the first other key within [`ROOT_TIE_RATIO`].
fn leading_keys(readings: &[Candidate]) -> Vec<PitchClass> {
    let best = readings[0];
    let mut keys = vec![best.key];
    if best.is_major_like() {
        let threshold = best.weight * ROOT_TIE_RATIO;
        let tied = readings[1..].iter().take_while(|r| r.weight >= threshold);
        keys.extend(tied.map(|r| r.key).find(|&key| key != best.key));
    }
    keys
}

/// `reading`'s weight plus the same root read in the key a fifth up, scaled down when weaker.
fn with_fifth_up(reading: &Candidate, readings: &[Candidate]) -> f64 {
    let fifth_up_degree = (reading.degree + 12 - DOMINANT) % 12;
    // A key has one reading per degree.
    let fifth_up = readings.iter().find(|r| r.tonic() == reading.tonic() && r.degree == fifth_up_degree);
    let Some(fifth_up) = fifth_up else { return reading.weight };
    let mut share = if reading.weight > fifth_up.weight { fifth_up.weight / reading.weight } else { 1.0 };
    if reading.degree == DOMINANT {
        share *= share;
    }
    reading.weight + fifth_up.weight * share
}

/// `best`, or when it is minor (vi or ii), the first of `others` within [`TONIC_PREFERENCE`] that
/// reads its key as the major tonic.
fn prefer_tonic(best: Candidate, weight: f64, others: &[(Candidate, f64)]) -> Candidate {
    if best.degree != SUBMEDIANT && best.degree != SUPERTONIC {
        return best;
    }
    let threshold = weight * TONIC_PREFERENCE;
    let close = others.iter().take_while(|&&(_, w)| w >= threshold);
    close.map(|&(other, _)| other).find(|other| other.key == best.key && other.degree == TONIC).unwrap_or(best)
}

/// Best key-like reading: among the major-like readings of the [leading keys](leading_keys) in the
/// first [`MAX_PROMOTED`], the one gaining most [from the key a fifth up](with_fifth_up),
/// preferring a close major tonic. Else the first major-like reading, else the first.
fn promoted_reading(readings: &[Candidate]) -> Candidate {
    let keys = leading_keys(readings);
    let mut chosen: Vec<(Candidate, f64)> = (readings.iter().take(MAX_PROMOTED))
        .filter(|r| r.is_major_like() && keys.contains(&r.key))
        .map(|r| (*r, with_fifth_up(r, readings)))
        .collect();
    sort_descending(&mut chosen, |&(_, weight)| weight);
    match chosen.split_first() {
        Some((&(best, weight), others)) => prefer_tonic(best, weight, others),
        None => readings.iter().copied().find(Candidate::is_major_like).unwrap_or(readings[0]),
    }
}

/// Reading the key comes from: with [`MIN_READINGS`] or more readings and a strong best, its
/// [key-like reading](promoted_reading) as a major or minor tonic; else the best as it is.
fn best_reading(readings: &[Candidate]) -> Option<Candidate> {
    let first = *readings.first()?;
    if first.weight <= MIN_WEIGHT || readings.len() < MIN_READINGS {
        return Some(first);
    }
    let mut best = promoted_reading(readings);
    if best.weight > MIN_WEIGHT {
        best.make_major_minor();
    }
    Some(best)
}

/// Key of the notes, read on the cell grid of `tempo` (120 bpm without one) with middle C at the
/// [tuning anchor](crate::MusicalContext::tuning_anchor); `None` without notes or a strong reading.
pub(crate) fn detect_key(
    notes: &[Note],
    engine: &EngineResult,
    tempo: Option<&TempoMap>,
    tuning_anchor: f64,
) -> Result<Option<Key>> {
    let default;
    let tempo = if let Some(t) = tempo {
        t
    } else {
        default = default_tempo()?;
        &default
    };
    let Some(mut grid) = KeyGrid::build(&elements(notes, engine, tuning_anchor), tempo, slice_duration(engine.sr))
    else {
        return Ok(None);
    };
    let offset = grid.tuning_offset() as f64;
    grid.smooth_along_runs();
    let chroma = grid.chroma(&grid.weights(offset));
    Ok(best_reading(&candidates(&key_histogram(&chroma))).map(|best| best.key()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seventh_chords_stack_thirds() {
        let chords = seventh_chords();
        assert_eq!(chords[0], Some(vec![0, 4, 7, 11]));
        assert_eq!(chords[9], Some(vec![9, 0, 4, 7]));
        assert_eq!(chords[11], Some(vec![11, 2, 5, 9]));
        assert_eq!(chords[1], None);
    }

    #[test]
    fn the_scale_tables_agree() {
        let on: Vec<u8> = (0..12).filter(|&k| IONIAN[usize::from(k)]).collect();
        assert_eq!(on, MAJOR_STEPS);
    }

    #[test]
    fn the_cell_tuning_offset_is_the_peak_of_the_pitches_without_vibrato() {
        let slice = Slice { tonality: 1.0, cents: 6012.0, magnitude: 1.0, without_vibrato: 6012.0, horizontality: 1.0 };
        let element = Element { start: 0.0, duration: 2.0, pitch: Some(60), silent: false, slices: vec![slice; 200] };
        let tempo = default_tempo().unwrap();
        let grid = KeyGrid::build(std::slice::from_ref(&element), &tempo, 0.01).unwrap();
        assert_eq!(grid.tuning_offset(), 12);
        let flat = Element { slices: vec![Slice { without_vibrato: 5960.0, ..slice }; 200], ..element };
        let grid = KeyGrid::build(std::slice::from_ref(&flat), &tempo, 0.01).unwrap();
        assert_eq!(grid.tuning_offset(), -40);
        let silent = Element { silent: true, ..flat };
        let grid = KeyGrid::build(&[silent], &tempo, 0.01).unwrap();
        assert_eq!(grid.tuning_offset(), 0, "no cells: an empty histogram");
    }

    #[test]
    fn runs_find_the_occupied_cells() {
        let id = Arena::new().alloc(HarmonyNote::new(60, 0));
        let row = [None, Some(id), Some(id), None, Some(id)];
        assert_eq!(runs(&row), vec![1..3, 4..5]);
        assert!(runs(&[]).is_empty());
    }

    #[test]
    fn a_cell_holds_one_note_per_pitch() {
        // A note shorter than half a cell (1/16 s at 120 bpm) still gets its nearest cell, which
        // the next note of the pitch starts in.
        let element =
            |start: f64, duration: f64| Element { start, duration, pitch: Some(60), silent: false, slices: Vec::new() };
        let elements = [element(1.0, 0.01), element(1.01, 0.5)];
        let mut grid = KeyGrid::build(&elements, &default_tempo().unwrap(), 0.01).unwrap();
        grid.smooth_along_runs();
        let weights = grid.weights(0.0);
        for (c, cell) in grid.cells.iter().enumerate() {
            for &id in cell {
                let h = &grid.notes[id];
                assert_eq!(grid.rows[60][c], Some(id), "cell {c}: element {} is not in its row", h.element);
                assert!(weights[id.index()] > 0.0, "cell {c}: element {} has no weight", h.element);
            }
        }
        assert_eq!(grid.rows[60].iter().flatten().count(), 8, "the second note's cells");
    }

    fn assert_ranked_by_weight(c: &[Candidate], what: &str) {
        assert!(c.windows(2).all(|w| w[0].weight >= w[1].weight), "{what}: not ranked by weight");
    }

    /// Checks the intermediates of test input `name` and that its best reading is the detected key.
    fn check(name: &str) {
        let (det, ctx) = crate::testutil::pipeline(name);
        let (notes, engine) = (&det.notes, &det.engine);
        let tuning = crate::musical::tuning::detect_tuning(notes, engine);
        let tempo = crate::musical::tempo::detect_tempo(notes, engine).unwrap();
        let detected = detect_key(notes, engine, tempo.as_ref(), tuning).unwrap();
        assert_eq!(detected, ctx.key, "{name}: the context's key");
        let tempo = tempo.unwrap_or_else(|| default_tempo().unwrap());
        let Some(mut grid) = KeyGrid::build(&elements(notes, engine, tuning), &tempo, slice_duration(engine.sr)) else {
            assert_eq!(detected, None, "{name}: a key without cells");
            return;
        };
        let offset = grid.tuning_offset();
        assert!((-49..=50).contains(&offset), "{name}: tuning offset {offset}");
        grid.smooth_along_runs();
        let chroma = grid.chroma(&grid.weights(offset as f64));
        assert_eq!(chroma.len(), grid.n_quarters, "{name}: a chroma per quarter");
        assert!(chroma.iter().flatten().all(|v| (0.0..=1.0).contains(v)), "{name}: chroma in [0, 1]");
        let hist = key_histogram(&chroma);
        assert!(hist.iter().all(|v| v.is_finite() && *v >= 0.0), "{name}: histogram {hist:?}");
        let total: f64 = hist.iter().sum();
        assert!(total == 0.0 || (total - 1.0).abs() < 1e-5, "{name}: histogram sums to {total}");
        let cands = candidates(&hist);
        assert_ranked_by_weight(&cands, name);
        for c in &cands {
            assert!(IONIAN[c.degree] && c.weight > 0.0 && c.weight.is_finite(), "{name}: {c:?}");
        }
        let best = best_reading(&cands);
        if cands.len() >= MIN_READINGS
            && let Some(b) = best.filter(|b| b.weight > MIN_WEIGHT)
        {
            assert!(b.degree == TONIC || b.degree == SUBMEDIANT, "{name}: {b:?} is not a major or minor tonic");
        }
        assert_eq!(best.map(|b| b.key()), detected, "{name}: the best reading is the detected key");
    }

    /// The reading of `degree` in the major key on `key`, with `weight`.
    fn reading(key: i64, degree: usize, weight: f64) -> Candidate {
        Candidate { key: PitchClass::wrapping(key), degree, weight }
    }

    #[test]
    fn the_leading_keys_are_the_best_one_and_a_close_other_one() {
        let (c, d, g) = (0, 2, 7);
        let ranked =
            [reading(c, TONIC, 1.0), reading(c, SUPERTONIC, 0.99), reading(g, TONIC, 0.96), reading(d, TONIC, 0.95)];
        assert_eq!(leading_keys(&ranked), [PitchClass::wrapping(c), PitchClass::wrapping(g)]);
        // Only a major-like best reading shares the lead.
        let ranked = [reading(c, 4, 1.0), reading(g, TONIC, 0.99)];
        assert_eq!(leading_keys(&ranked), [PitchClass::wrapping(c)]);
    }

    #[test]
    fn a_reading_gains_from_its_root_read_in_the_key_a_fifth_up() {
        // C as the I of C major, and as the IV of G major.
        let (tonic, fourth_of_g) = (reading(0, TONIC, 1.0), reading(7, 5, 0.5));
        assert_eq!(with_fifth_up(&tonic, &[tonic, fourth_of_g]), 1.0 + 0.5 * 0.5);
        // A stronger fifth-up reading counts in full; a V reading's share is squared.
        assert_eq!(with_fifth_up(&tonic, &[tonic, reading(7, 5, 2.0)]), 3.0);
        assert_eq!(with_fifth_up(&tonic, &[tonic, reading(5, 5, 0.5)]), 1.0, "C in F major is a fifth down");
        let (dominant, tonic_of_g) = (reading(0, DOMINANT, 1.0), reading(7, TONIC, 0.5));
        assert_eq!(with_fifth_up(&dominant, &[dominant, tonic_of_g]), 1.0 + 0.5 * 0.25);
        assert_eq!(with_fifth_up(&tonic, &[tonic]), 1.0);
    }

    #[test]
    fn a_minor_reading_yields_to_a_close_major_tonic_of_its_key() {
        let minor = reading(0, SUBMEDIANT, 1.0);
        let (tonic, other_tonic) = (reading(0, TONIC, 1.0), reading(7, TONIC, 1.0));
        let key_of = |r: Candidate| (r.key, r.degree);
        assert_eq!(key_of(prefer_tonic(minor, 1.0, &[(other_tonic, 0.99), (tonic, 0.98)])), key_of(tonic));
        assert_eq!(key_of(prefer_tonic(minor, 1.0, &[(tonic, 0.96)])), key_of(minor), "not close enough");
        assert_eq!(key_of(prefer_tonic(tonic, 1.0, &[(other_tonic, 0.99)])), key_of(tonic), "already major");
    }

    #[test]
    fn candidates_rank_the_scale_chords_of_a_histogram() {
        // C major's scale tones, the triad strongest.
        let mut h = [0.0f64; 12];
        for (k, w) in [(0, 3.0), (2, 1.0), (4, 2.5), (5, 1.0), (7, 2.5), (9, 1.0), (11, 1.0)] {
            h[k] = w;
        }
        let total: f64 = h.iter().sum();
        let h = h.map(|v| v / total);
        let cands = candidates(&h);
        assert_ranked_by_weight(&cands, "C major");
        let best = best_reading(&cands).unwrap();
        assert_eq!((best.key, best.degree), (PitchClass::wrapping(0), TONIC), "{best:?}");
        assert!(candidates(&[0.0; 12]).is_empty());
    }

    #[test]
    fn key_intermediates_rank_the_detected_key() {
        notebend_testkit::cases::manifest().inputs.iter().filter(|i| i.fast).for_each(|i| check(&i.name));
    }

    #[test]
    #[ignore = "slow inputs (run with --include-ignored)"]
    fn key_intermediates_rank_the_detected_key_on_slow_inputs() {
        notebend_testkit::cases::manifest().inputs.iter().filter(|i| !i.fast).for_each(|i| check(&i.name));
    }
}
