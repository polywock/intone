//! Render settings: per-note edits and macro tool settings, as requested and as resolved.
//!
//! Text inputs (`--tempo`, `--quantize`, the edits file) parse into the typed settings here.
//! Ranges (the `*_RANGE*` constants) are checked by [`render`](crate::render).

use crate::musical::tempo::TempoMap;
use crate::musical::{Key, PitchClass};
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::RangeInclusive;
use std::str::FromStr;
use thiserror::Error;

/// One note's edit: pitch and formant shifts in cents, vibrato, drift and amplitude factors, and how
/// far its start and end move.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoteEdit {
    /// Pitch shift in cents (100 per semitone).
    pub pitch_cents: f64,
    /// Vibrato depth factor (1 keeps it, 0 removes it).
    pub modulation: f64,
    /// Pitch drift factor (1 keeps it, 0 flattens it).
    pub drift: f64,
    /// Formant shift in cents.
    pub formant_cents: f64,
    /// Linear amplitude factor (see [`amplitude_from_db`]).
    pub amplitude: f64,
    /// How far (seconds) the note's start moves, later above 0. Every other note stays in place:
    /// silence before it takes up the difference, or the note it is joined to does.
    #[serde(skip_serializing_if = "is_zero")]
    pub start_s: f64,
    /// How far (seconds) the end of its sound moves, later above 0, into the silence after it.
    #[serde(skip_serializing_if = "is_zero")]
    pub end_s: f64,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde calls it by reference
fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

impl Default for NoteEdit {
    fn default() -> Self {
        NoteEdit {
            pitch_cents: 0.0,
            modulation: 1.0,
            drift: 1.0,
            formant_cents: 0.0,
            amplitude: 1.0,
            start_s: 0.0,
            end_s: 0.0,
        }
    }
}

impl NoteEdit {
    /// Pitch and formant shift range, in cents (narrow enough for 5-cent steps to move it).
    pub const SHIFT_RANGE_CENTS: RangeInclusive<f64> = -1e6..=1e6;
    /// Vibrato and drift factor range (negative inverts the movement).
    pub const MOVEMENT_RANGE: RangeInclusive<f64> = -1e4..=1e4;
    /// Amplitude factor range: silence up to +120 dB.
    pub const AMPLITUDE_RANGE: RangeInclusive<f64> = 0.0..=1e6;
    /// Range of the moves of a note's start and end, in seconds.
    pub const MOVE_RANGE_S: RangeInclusive<f64> = -3600.0..=3600.0;

    /// The edit changes nothing.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        *self == NoteEdit::default()
    }

    /// The first field outside its range.
    pub(crate) fn check(&self) -> Result<(), RangeError> {
        check_range("pitch shift", self.pitch_cents, " cents", &NoteEdit::SHIFT_RANGE_CENTS)?;
        check_range("vibrato factor", self.modulation, "", &NoteEdit::MOVEMENT_RANGE)?;
        check_range("drift factor", self.drift, "", &NoteEdit::MOVEMENT_RANGE)?;
        check_range("formant shift", self.formant_cents, " cents", &NoteEdit::SHIFT_RANGE_CENTS)?;
        check_range("amplitude factor", self.amplitude, "", &NoteEdit::AMPLITUDE_RANGE)?;
        check_range("start move", self.start_s, " s", &NoteEdit::MOVE_RANGE_S)?;
        check_range("end move", self.end_s, " s", &NoteEdit::MOVE_RANGE_S)
    }
}

/// An edit or setting outside its range; `unit` follows the value in the message.
#[derive(Clone, Debug, PartialEq, Error)]
#[error("{what} {value}{unit} is outside {range:?}")]
pub(crate) struct RangeError {
    pub(crate) what: &'static str,
    value: f64,
    unit: &'static str,
    range: RangeInclusive<f64>,
}

/// A [`RangeError`] unless `range` holds `value` (NaN fails).
fn check_range(
    what: &'static str,
    value: f64,
    unit: &'static str,
    range: &RangeInclusive<f64>,
) -> Result<(), RangeError> {
    if range.contains(&value) { Ok(()) } else { Err(RangeError { what, value, unit, range: range.clone() }) }
}

/// Linear amplitude factor of a gain in decibels, for [`NoteEdit::amplitude`].
#[must_use]
pub fn amplitude_from_db(db: f64) -> f64 {
    10.0f64.powf(db / 20.0)
}

/// Scale pitch correction snaps to: the key's scale, or explicit pitch classes (taken mod 12).
#[derive(Clone, Debug, PartialEq)]
pub enum SnapScale {
    /// The scale of [`MacroSettings::key`], else the detected key.
    Auto,
    /// These pitch classes.
    Classes(ScaleClasses),
}

/// Pitch classes of an explicit [`SnapScale`], at least one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleClasses(Vec<PitchClass>);

impl ScaleClasses {
    /// `classes`, or `None` when there are none.
    #[must_use]
    pub fn new(classes: Vec<PitchClass>) -> Option<ScaleClasses> {
        (!classes.is_empty()).then_some(ScaleClasses(classes))
    }

    /// The pitch classes, at least one.
    #[must_use]
    pub fn classes(&self) -> &[PitchClass] {
        &self.0
    }
}

impl<'de> Deserialize<'de> for SnapScale {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<SnapScale, D::Error> {
        struct SnapScaleVisitor;
        impl<'de> Visitor<'de> for SnapScaleVisitor {
            type Value = SnapScale;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"auto\" or a list of pitch classes")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<SnapScale, E> {
                match s {
                    "auto" => Ok(SnapScale::Auto),
                    other => Err(E::invalid_value(de::Unexpected::Str(other), &self)),
                }
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<SnapScale, A::Error> {
                let classes: Vec<i64> = Vec::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
                let classes = ScaleClasses::new(classes.into_iter().map(PitchClass::wrapping).collect())
                    .ok_or_else(|| de::Error::custom("the list of pitch classes is empty"))?;
                Ok(SnapScale::Classes(classes))
            }
        }
        d.deserialize_any(SnapScaleVisitor)
    }
}

/// Where the render's tempo comes from: a tempo map, or a constant grid.
#[derive(Clone, Debug, PartialEq)]
pub enum TempoSpec {
    /// A tempo map (see [`TempoMap::from_anchors`]).
    Map(TempoMap),
    /// A constant tempo.
    Grid(TempoGrid),
}

/// A constant tempo: quarter 0 at [`t0`](Self::t0), quarters [`quarter_s`](Self::quarter_s) long,
/// [`subdivision`](Self::subdivision) pulses each. Parses from `T0,QUARTER[,SUB=2]`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub struct TempoGrid {
    t0: f64,
    quarter_s: f64,
    subdivision: i64,
}

/// Why [`TempoGrid::new`] rejected a tempo grid.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum TempoGridError {
    /// The start is not finite.
    #[error("t0 must be finite")]
    Start,
    /// The quarter length is outside [`TempoGrid::QUARTER_RANGE_S`].
    #[error(
        "quarter length {0} s is not in {min}..={max}",
        min = TempoGrid::QUARTER_RANGE_S.start(),
        max = TempoGrid::QUARTER_RANGE_S.end()
    )]
    Quarter(f64),
    /// The subdivision is outside [`TempoGrid::SUBDIVISION_RANGE`].
    #[error("subdivision {0} is not in {range:?}", range = TempoGrid::SUBDIVISION_RANGE)]
    Subdivision(i64),
    /// The subdivision is not a whole number in range.
    #[error("subdivision {0} is not an integer in {range:?}", range = TempoGrid::SUBDIVISION_RANGE)]
    SubdivisionNumber(f64),
}

/// Why a `T0,QUARTER[,SUB]` tempo grid was rejected.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ParseTempoGridError {
    /// A part is not a number.
    #[error("expected T0,QUARTER[,SUB] (numbers)")]
    NotNumbers,
    /// Not 2 or 3 numbers.
    #[error("expected 2 or 3 numbers, got {0}")]
    Arity(usize),
    /// The numbers do not make a tempo grid.
    #[error(transparent)]
    Invalid(#[from] TempoGridError),
}

impl TempoGrid {
    /// Quarter lengths a grid accepts, in seconds (longer ones exhaust quantize's pulse tables).
    pub const QUARTER_RANGE_S: RangeInclusive<f64> = 0.001..=3600.0;
    /// The subdivisions a grid accepts, in pulses per quarter.
    pub const SUBDIVISION_RANGE: RangeInclusive<i64> = 1..=64;

    /// Checked constructor: `t0` finite, `quarter_s` in [`QUARTER_RANGE_S`](Self::QUARTER_RANGE_S).
    ///
    /// # Errors
    /// [`TempoGridError::Start`], [`Quarter`](TempoGridError::Quarter) or
    /// [`Subdivision`](TempoGridError::Subdivision) for the argument out of range.
    pub fn new(t0: f64, quarter_s: f64, subdivision: i64) -> Result<TempoGrid, TempoGridError> {
        TempoGrid::check_times(t0, quarter_s)?;
        if !TempoGrid::SUBDIVISION_RANGE.contains(&subdivision) {
            return Err(TempoGridError::Subdivision(subdivision));
        }
        Ok(TempoGrid { t0, quarter_s, subdivision })
    }

    /// [`TempoGrid::new`] for a subdivision given as a number, which must be whole.
    fn from_numbers(t0: f64, quarter_s: f64, subdivision: f64) -> Result<TempoGrid, TempoGridError> {
        TempoGrid::check_times(t0, quarter_s)?;
        // Saturating cast: far-out numbers stay out of range.
        let whole = subdivision as i64;
        if subdivision.fract() != 0.0 || !TempoGrid::SUBDIVISION_RANGE.contains(&whole) {
            return Err(TempoGridError::SubdivisionNumber(subdivision));
        }
        Ok(TempoGrid { t0, quarter_s, subdivision: whole })
    }

    /// The start and quarter-length checks of [`TempoGrid::new`].
    fn check_times(t0: f64, quarter_s: f64) -> Result<(), TempoGridError> {
        if !t0.is_finite() {
            return Err(TempoGridError::Start);
        }
        // Rejects NaN too.
        if !TempoGrid::QUARTER_RANGE_S.contains(&quarter_s) {
            return Err(TempoGridError::Quarter(quarter_s));
        }
        Ok(())
    }

    /// The time of quarter 0, in seconds.
    #[must_use]
    pub fn t0(&self) -> f64 {
        self.t0
    }

    /// The length of a quarter note, in seconds.
    #[must_use]
    pub fn quarter_s(&self) -> f64 {
        self.quarter_s
    }

    /// Pulses per quarter: 2 for binary time, 3 for triplets.
    #[must_use]
    pub fn subdivision(&self) -> i64 {
        self.subdivision
    }
}

impl TryFrom<Vec<f64>> for TempoGrid {
    type Error = ParseTempoGridError;
    fn try_from(v: Vec<f64>) -> Result<TempoGrid, ParseTempoGridError> {
        let (t0, q, sub) = match *v {
            [t0, q] => (t0, q, 2.0),
            [t0, q, sub] => (t0, q, sub),
            _ => return Err(ParseTempoGridError::Arity(v.len())),
        };
        Ok(TempoGrid::from_numbers(t0, q, sub)?)
    }
}

impl FromStr for TempoGrid {
    type Err = ParseTempoGridError;
    fn from_str(s: &str) -> Result<TempoGrid, ParseTempoGridError> {
        let v: Vec<f64> = s
            .split(',')
            .map(|x| x.trim().parse::<f64>())
            .collect::<Result<_, _>>()
            .map_err(|_| ParseTempoGridError::NotNumbers)?;
        TempoGrid::try_from(v)
    }
}

/// A note value a quantize grid names (`1/4` to `1/32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoteValue {
    /// `1/4`.
    Quarter,
    /// `1/8`.
    Eighth,
    /// `1/16`.
    Sixteenth,
    /// `1/32`.
    ThirtySecond,
}

impl NoteValue {
    /// Every note value, longest first.
    pub const ALL: [NoteValue; 4] =
        [NoteValue::Quarter, NoteValue::Eighth, NoteValue::Sixteenth, NoteValue::ThirtySecond];

    /// The `N` of `1/N`: 4, 8, 16 or 32.
    #[must_use]
    pub const fn denominator(self) -> i32 {
        match self {
            NoteValue::Quarter => 4,
            NoteValue::Eighth => 8,
            NoteValue::Sixteenth => 16,
            NoteValue::ThirtySecond => 32,
        }
    }
}

/// The note value quantize snaps to; parses from and displays as `1/16`, `1/8T` or `auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizeGrid {
    /// Chosen from the tempo (`auto`).
    Auto,
    /// Notes of `value`, or their triplets (`1/8T`).
    Note {
        /// The note value.
        value: NoteValue,
        /// Triplets of that value (the quantize tool rejects `1/4T`).
        triplet: bool,
    },
}

/// Quantize grid text that is not `1/N`, `1/NT` or `auto`, with N 4, 8, 16 or 32.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("quantize grid {0:?}: expected 1/4, 1/8, 1/16 or 1/32 (optionally T), or auto")]
pub struct ParseQuantizeGridError(String);

impl FromStr for QuantizeGrid {
    type Err = ParseQuantizeGridError;
    /// Accepts `auto`, or `1/N` with an optional `T` suffix (case-insensitive).
    fn from_str(grid: &str) -> Result<QuantizeGrid, ParseQuantizeGridError> {
        if grid.eq_ignore_ascii_case("auto") {
            return Ok(QuantizeGrid::Auto);
        }
        let g = grid.to_ascii_uppercase();
        let (note, triplet) = match g.strip_suffix('T') {
            Some(note) => (note, true),
            None => (g.as_str(), false),
        };
        let value = note
            .split_once('/')
            .filter(|(n, _)| n.trim().parse::<i32>() == Ok(1))
            .and_then(|(_, d)| d.trim().parse::<i32>().ok())
            .and_then(|d| NoteValue::ALL.into_iter().find(|v| v.denominator() == d))
            .ok_or_else(|| ParseQuantizeGridError(grid.to_string()))?;
        Ok(QuantizeGrid::Note { value, triplet })
    }
}

impl fmt::Display for QuantizeGrid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantizeGrid::Auto => f.write_str("auto"),
            QuantizeGrid::Note { value, triplet } => {
                write!(f, "1/{}{}", value.denominator(), if *triplet { "T" } else { "" })
            }
        }
    }
}

/// Quantize tool: snap note anchors to `grid` by `strength` percent. Parses from `GRID:STRENGTH`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "(String, f64)")]
pub struct Quantize {
    /// The note value to snap to.
    pub grid: QuantizeGrid,
    /// How far to move each anchor towards the grid, in percent.
    pub strength: f64,
}

/// Why a `GRID:STRENGTH` quantize setting was rejected.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ParseQuantizeError {
    /// There is no `:`.
    #[error("expected GRID:STRENGTH")]
    Shape,
    /// The strength is not a number.
    #[error("bad strength")]
    Strength,
    /// The grid is not a supported note value.
    #[error(transparent)]
    Grid(#[from] ParseQuantizeGridError),
}

impl TryFrom<(String, f64)> for Quantize {
    type Error = ParseQuantizeGridError;
    fn try_from((grid, strength): (String, f64)) -> Result<Quantize, ParseQuantizeGridError> {
        Ok(Quantize { grid: grid.parse()?, strength })
    }
}

impl FromStr for Quantize {
    type Err = ParseQuantizeError;
    fn from_str(q: &str) -> Result<Quantize, ParseQuantizeError> {
        let (g, s) = q.split_once(':').ok_or(ParseQuantizeError::Shape)?;
        let strength: f64 = s.parse().map_err(|_| ParseQuantizeError::Strength)?;
        Ok(Quantize { grid: g.parse()?, strength })
    }
}

/// Vibrato added to held notes: [`depth_cents`](Self::depth_cents) to each side at
/// [`rate_hz`](Self::rate_hz). Parses from `CENTS[:HZ]`.
///
/// Starts 0.2 s into a held stretch (joined notes within half a semitone, no sibilant between),
/// fades in over 0.25 s and out over its last 0.1 s. A stretch too short to reach half its depth
/// gets none.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub struct Vibrato {
    /// The peak deviation from the pitch, in cents.
    pub depth_cents: f64,
    /// The rate, in Hz.
    pub rate_hz: f64,
}

/// Why a `CENTS[:HZ]` vibrato setting was rejected.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseVibratoError {
    /// A part is not a number.
    #[error("expected CENTS[:HZ] (numbers)")]
    NotNumbers,
    /// Not 1 or 2 numbers.
    #[error("expected 1 or 2 numbers, got {0}")]
    Arity(usize),
}

impl Vibrato {
    /// Depths the tool takes, in cents (up to half an octave).
    pub const DEPTH_RANGE_CENTS: RangeInclusive<f64> = 0.0..=600.0;
    /// Rates the tool takes, in Hz.
    pub const RATE_RANGE_HZ: RangeInclusive<f64> = 0.1..=20.0;
    /// Rate when none is given, in Hz.
    pub const DEFAULT_RATE_HZ: f64 = 5.5;
}

impl TryFrom<Vec<f64>> for Vibrato {
    type Error = ParseVibratoError;
    fn try_from(v: Vec<f64>) -> Result<Vibrato, ParseVibratoError> {
        match *v {
            [depth_cents] => Ok(Vibrato { depth_cents, rate_hz: Vibrato::DEFAULT_RATE_HZ }),
            [depth_cents, rate_hz] => Ok(Vibrato { depth_cents, rate_hz }),
            _ => Err(ParseVibratoError::Arity(v.len())),
        }
    }
}

impl FromStr for Vibrato {
    type Err = ParseVibratoError;
    fn from_str(s: &str) -> Result<Vibrato, ParseVibratoError> {
        let numbers: Result<Vec<f64>, _> = s.split(':').map(|x| x.trim().parse::<f64>()).collect();
        Vibrato::try_from(numbers.map_err(|_| ParseVibratoError::NotNumbers)?)
    }
}

/// Why a setting of one or two numbers (`A[:B]`) was rejected.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseNumbersError {
    /// A part is not a number.
    #[error("expected {0} (numbers)")]
    NotNumbers(&'static str),
    /// Not 1 or 2 numbers.
    #[error("expected {format}, 1 or 2 numbers: got {count}")]
    Arity {
        /// The setting's form, such as `STEPS[:%]`.
        format: &'static str,
        /// How many numbers there were.
        count: usize,
    },
    /// A count is not a whole number.
    #[error("expected {0}, the count a whole number")]
    NotWhole(&'static str),
}

/// The one or two numbers of `v`, the second `second` when left out.
fn one_or_two(v: &[f64], format: &'static str, second: f64) -> Result<(f64, f64), ParseNumbersError> {
    match *v {
        [a] => Ok((a, second)),
        [a, b] => Ok((a, b)),
        _ => Err(ParseNumbersError::Arity { format, count: v.len() }),
    }
}

/// The numbers of `s`, separated by `:`.
fn numbers(s: &str, format: &'static str) -> Result<Vec<f64>, ParseNumbersError> {
    s.split(':')
        .map(|x| x.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| ParseNumbersError::NotNumbers(format))
}

/// Sung notes jump to other tones of the scale: up to [`steps`](Self::steps) up or down, on
/// [`share_pct`](Self::share_pct) of the notes. Parses from `STEPS[:%]`.
///
/// A jump of one step is twice as likely as one of two, and so on. A note keeps how far it is sung
/// off its tone; a note that detection split moves as one; and the jumps are the same in every
/// render. The scale is retuning's.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub struct Scatter {
    /// The largest jump, in scale steps.
    pub steps: u32,
    /// The share of notes that jump, in percent.
    pub share_pct: f64,
}

impl Scatter {
    /// The largest jumps the tool takes, in scale steps (up to an octave of a seven-tone scale).
    pub const STEPS_RANGE: RangeInclusive<f64> = 1.0..=7.0;
    const FORMAT: &'static str = "STEPS[:%]";
}

impl TryFrom<Vec<f64>> for Scatter {
    type Error = ParseNumbersError;
    fn try_from(v: Vec<f64>) -> Result<Scatter, ParseNumbersError> {
        let (steps, share_pct) = one_or_two(&v, Scatter::FORMAT, 100.0)?;
        if steps.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&steps) {
            return Err(ParseNumbersError::NotWhole(Scatter::FORMAT));
        }
        Ok(Scatter { steps: steps as u32, share_pct })
    }
}

impl FromStr for Scatter {
    type Err = ParseNumbersError;
    fn from_str(s: &str) -> Result<Scatter, ParseNumbersError> {
        Scatter::try_from(numbers(s, Scatter::FORMAT)?)
    }
}

/// A voice an octave or two under the lead, at [`level_pct`](Self::level_pct) of its level.
/// Parses from `%[:OCTAVES]`.
///
/// It keeps the lead's formants (only the pitch moves), sings only where the lead does, and has no
/// sibilants.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub struct Sub {
    /// The level, in percent of the lead's.
    pub level_pct: f64,
    /// How many octaves under the lead.
    pub octaves: u32,
}

impl Sub {
    /// How far under the lead the voice may sing, in octaves.
    pub const OCTAVES_RANGE: RangeInclusive<f64> = 1.0..=2.0;
    const FORMAT: &'static str = "%[:OCTAVES]";
}

impl TryFrom<Vec<f64>> for Sub {
    type Error = ParseNumbersError;
    fn try_from(v: Vec<f64>) -> Result<Sub, ParseNumbersError> {
        let (level_pct, octaves) = one_or_two(&v, Sub::FORMAT, 1.0)?;
        if octaves.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&octaves) {
            return Err(ParseNumbersError::NotWhole(Sub::FORMAT));
        }
        Ok(Sub { level_pct, octaves: octaves as u32 })
    }
}

impl FromStr for Sub {
    type Err = ParseNumbersError;
    fn from_str(s: &str) -> Result<Sub, ParseNumbersError> {
        Sub::try_from(numbers(s, Sub::FORMAT)?)
    }
}

/// The level chops on the lines of a tempo grid: each step is on, then down by
/// [`depth_pct`](Self::depth_pct) for its last [`off_pct`](Self::off_pct), with edges of up to
/// 3 ms. Parses from `GRID[:DEPTH[:OFF]]`; an edits file gives the grid and one or two numbers.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "GateDoc")]
pub struct Gate {
    /// The note value of a step.
    pub grid: QuantizeGrid,
    /// How far the level goes down when off, in percent (100: silent).
    pub depth_pct: f64,
    /// How much of each step is off, in percent.
    pub off_pct: f64,
}

/// An edits file's gate: the grid and the depth, and the off share if given.
#[derive(Deserialize)]
#[serde(untagged)]
enum GateDoc {
    Depth(String, f64),
    DepthOff(String, f64, f64),
}

/// Why a `GRID[:DEPTH[:OFF]]` gate setting was rejected.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseGateError {
    /// The depth or the off share is not a number, or there are more parts.
    #[error("expected GRID[:DEPTH[:OFF]], the depth and off share numbers")]
    Numbers,
    /// The grid is not a supported note value.
    #[error(transparent)]
    Grid(#[from] ParseQuantizeGridError),
}

impl Gate {
    /// Off shares the tool takes, in percent of a step.
    pub const OFF_RANGE_PCT: RangeInclusive<f64> = 5.0..=95.0;
    /// Depth when none is given, in percent: silent.
    pub const DEFAULT_DEPTH_PCT: f64 = 100.0;
    /// Off share when none is given, in percent: short cuts sound like a gate at any tempo, where a
    /// half-and-half chop at a slow one sounds like a tremolo.
    pub const DEFAULT_OFF_PCT: f64 = 30.0;
}

impl TryFrom<GateDoc> for Gate {
    type Error = ParseQuantizeGridError;
    fn try_from(doc: GateDoc) -> Result<Gate, ParseQuantizeGridError> {
        let (grid, depth_pct, off_pct) = match doc {
            GateDoc::Depth(grid, depth) => (grid, depth, Gate::DEFAULT_OFF_PCT),
            GateDoc::DepthOff(grid, depth, off) => (grid, depth, off),
        };
        Ok(Gate { grid: grid.trim().parse()?, depth_pct, off_pct })
    }
}

impl FromStr for Gate {
    type Err = ParseGateError;
    fn from_str(s: &str) -> Result<Gate, ParseGateError> {
        let mut parts = s.split(':');
        let grid = parts.next().unwrap_or_default().trim().parse()?;
        let numbers: Vec<f64> =
            parts.map(|p| p.trim().parse().map_err(|_| ParseGateError::Numbers)).collect::<Result<_, _>>()?;
        let (depth_pct, off_pct) = match *numbers {
            [] => (Gate::DEFAULT_DEPTH_PCT, Gate::DEFAULT_OFF_PCT),
            [depth] => (depth, Gate::DEFAULT_OFF_PCT),
            [depth, off] => (depth, off),
            _ => return Err(ParseGateError::Numbers),
        };
        Ok(Gate { grid, depth_pct, off_pct })
    }
}

/// The formants sweep up and down, [`depth_cents`](Self::depth_cents) to each side at
/// [`rate_hz`](Self::rate_hz), over the whole render: the vowel colour wobbles while the pitch
/// stays. Parses from `CENTS[:HZ]`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub struct Wobble {
    /// The peak formant shift, in cents.
    pub depth_cents: f64,
    /// The rate, in Hz.
    pub rate_hz: f64,
}

impl Wobble {
    /// Depths the tool takes, in cents (up to an octave).
    pub const DEPTH_RANGE_CENTS: RangeInclusive<f64> = 0.0..=1200.0;
    /// Rates the tool takes, in Hz.
    pub const RATE_RANGE_HZ: RangeInclusive<f64> = 0.05..=20.0;
    /// Rate when none is given, in Hz.
    pub const DEFAULT_RATE_HZ: f64 = 1.0;
    const FORMAT: &'static str = "CENTS[:HZ]";
}

impl TryFrom<Vec<f64>> for Wobble {
    type Error = ParseNumbersError;
    fn try_from(v: Vec<f64>) -> Result<Wobble, ParseNumbersError> {
        let (depth_cents, rate_hz) = one_or_two(&v, Wobble::FORMAT, Wobble::DEFAULT_RATE_HZ)?;
        Ok(Wobble { depth_cents, rate_hz })
    }
}

impl FromStr for Wobble {
    type Err = ParseNumbersError;
    fn from_str(s: &str) -> Result<Wobble, ParseNumbersError> {
        Wobble::try_from(numbers(s, Wobble::FORMAT)?)
    }
}

/// Ring modulation locked to the pitch: the output times a sine at [`ratio`](Self::ratio) times
/// the rendered pitch, mixed in at [`mix_pct`](Self::mix_pct). Parses from `RATIO[:%]`.
///
/// Each partial splits into two at the ratio's distance from it, so the sound turns metallic
/// while its relation to the note stays: whole ratios keep the partials on the note's harmonics,
/// halves add the octave below, and others are bell-like but still follow the tune. Between notes
/// the sine holds the last pitch; a render with no sung note is left as it is.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Vec<f64>")]
pub struct Ring {
    /// The carrier's frequency over the pitch's.
    pub ratio: f64,
    /// How much of the output is ring-modulated, in percent.
    pub mix_pct: f64,
}

impl Ring {
    /// The ratios the tool takes.
    pub const RATIO_RANGE: RangeInclusive<f64> = 0.1..=8.0;
    const FORMAT: &'static str = "RATIO[:%]";
}

impl TryFrom<Vec<f64>> for Ring {
    type Error = ParseNumbersError;
    fn try_from(v: Vec<f64>) -> Result<Ring, ParseNumbersError> {
        let (ratio, mix_pct) = one_or_two(&v, Ring::FORMAT, 100.0)?;
        Ok(Ring { ratio, mix_pct })
    }
}

impl FromStr for Ring {
    type Err = ParseNumbersError;
    fn from_str(s: &str) -> Result<Ring, ParseNumbersError> {
        Ring::try_from(numbers(s, Ring::FORMAT)?)
    }
}

/// The melody's contour: each pitch at [`percent`](Self::percent) of its distance from
/// [`center_cents`](Self::center_cents), or from the voice's median pitch (duration-weighted)
/// without one. 100 keeps the melody, 0 is a monotone on the centre, -100 mirrors it; drift scales
/// alike. Parses from `PCT[:CENTER]`, the centre a note (`A3`, `Bb2`) or a frequency (`220hz`); an
/// edits file gives a number, or a number and a centre.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "ContourDoc")]
pub struct Contour {
    /// The share of each pitch's distance from the centre that it keeps, in percent.
    pub percent: f64,
    /// The centre, in absolute cents (MIDI × 100); `None` for the voice's median pitch.
    pub center_cents: Option<f64>,
}

/// An edits file's contour: a percentage, or a percentage and a centre.
#[derive(Deserialize)]
#[serde(untagged)]
enum ContourDoc {
    Percent(f64),
    Centered(f64, String),
}

/// Why a `PCT[:CENTER]` contour setting was rejected.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseContourError {
    /// The percentage is not a number.
    #[error("expected PCT[:CENTER]: bad percentage")]
    Percent,
    /// The centre is neither a note with its octave nor a frequency.
    #[error("contour centre {0:?}: expected a note with its octave (A3, Bb2) or a frequency (220hz)")]
    Center(String),
}

impl Contour {
    /// Centres the tool takes, in absolute cents: C0 (16 Hz) to C8 (4.2 kHz).
    pub const CENTER_RANGE_CENTS: RangeInclusive<f64> = 1200.0..=10800.0;

    /// The absolute cents of a centre: a note with its octave, or a frequency in Hz (`220hz`).
    fn center(text: &str) -> Result<f64, ParseContourError> {
        let text = text.trim();
        let hz = text.strip_suffix("hz").or_else(|| text.strip_suffix("Hz")).and_then(|n| n.trim().parse::<f64>().ok());
        match hz {
            Some(hz) if hz > 0.0 => Ok(1200.0 * (hz * crate::dsp::INV_MIDI0_HZ).log2()),
            Some(_) => Err(ParseContourError::Center(text.to_owned())),
            None => crate::musical::note_cents(text).ok_or_else(|| ParseContourError::Center(text.to_owned())),
        }
    }
}

impl TryFrom<ContourDoc> for Contour {
    type Error = ParseContourError;
    fn try_from(doc: ContourDoc) -> Result<Contour, ParseContourError> {
        Ok(match doc {
            ContourDoc::Percent(percent) => Contour { percent, center_cents: None },
            ContourDoc::Centered(percent, center) => Contour { percent, center_cents: Some(Contour::center(&center)?) },
        })
    }
}

impl FromStr for Contour {
    type Err = ParseContourError;
    fn from_str(s: &str) -> Result<Contour, ParseContourError> {
        let (percent, center) = match s.split_once(':') {
            Some((percent, center)) => (percent, Some(Contour::center(center)?)),
            None => (s, None),
        };
        Ok(Contour { percent: percent.trim().parse().map_err(|_| ParseContourError::Percent)?, center_cents: center })
    }
}

/// Order of an arpeggio's steps: the note and the scale tones a third and a fifth from it.
/// Parses from `up`, `down` or `updown`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArpeggioPattern {
    /// The note, the third above, the fifth above, repeated.
    #[default]
    Up,
    /// The note, the third below, the fifth below, repeated.
    Down,
    /// The note, third above, fifth above, third above, repeated.
    UpDown,
}

impl ArpeggioPattern {
    /// Scale-step offsets from the note, one per grid step, repeated.
    #[must_use]
    pub fn scale_steps(self) -> &'static [i64] {
        match self {
            ArpeggioPattern::Up => &[0, 2, 4],
            ArpeggioPattern::Down => &[0, -2, -4],
            ArpeggioPattern::UpDown => &[0, 2, 4, 2],
        }
    }
}

impl fmt::Display for ArpeggioPattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ArpeggioPattern::Up => "up",
            ArpeggioPattern::Down => "down",
            ArpeggioPattern::UpDown => "updown",
        })
    }
}

/// Held notes step through the scale tones on the lines of a tempo grid. Parses from
/// `GRID[:PATTERN]`.
///
/// A held stretch changes tone at each grid line inside it, except one less than half a step from
/// its start or end. A stretch with no such line keeps its pitch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Vec<String>")]
pub struct Arpeggio {
    /// The note value of a step.
    pub grid: QuantizeGrid,
    /// The order of the tones.
    pub pattern: ArpeggioPattern,
}

/// Why a `GRID[:PATTERN]` arpeggio setting was rejected.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseArpeggioError {
    /// Not a grid, or a grid and a pattern.
    #[error("expected GRID[:PATTERN], got {0} parts")]
    Arity(usize),
    /// The grid is not a supported note value.
    #[error(transparent)]
    Grid(#[from] ParseQuantizeGridError),
    /// The pattern is not `up`, `down` or `updown`.
    #[error("arpeggio pattern {0:?}: expected up, down or updown")]
    Pattern(String),
}

impl FromStr for ArpeggioPattern {
    type Err = ParseArpeggioError;
    fn from_str(s: &str) -> Result<ArpeggioPattern, ParseArpeggioError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "up" => Ok(ArpeggioPattern::Up),
            "down" => Ok(ArpeggioPattern::Down),
            "updown" => Ok(ArpeggioPattern::UpDown),
            _ => Err(ParseArpeggioError::Pattern(s.to_string())),
        }
    }
}

impl TryFrom<Vec<String>> for Arpeggio {
    type Error = ParseArpeggioError;
    fn try_from(parts: Vec<String>) -> Result<Arpeggio, ParseArpeggioError> {
        match parts.as_slice() {
            [grid] => Ok(Arpeggio { grid: grid.trim().parse()?, pattern: ArpeggioPattern::default() }),
            [grid, pattern] => Ok(Arpeggio { grid: grid.trim().parse()?, pattern: pattern.parse()? }),
            _ => Err(ParseArpeggioError::Arity(parts.len())),
        }
    }
}

impl FromStr for Arpeggio {
    type Err = ParseArpeggioError;
    fn from_str(s: &str) -> Result<Arpeggio, ParseArpeggioError> {
        Arpeggio::try_from(s.split(':').map(str::to_string).collect::<Vec<String>>())
    }
}

/// Harmony voices at [`degrees`](Self::degrees) of the scale from each sung note, at
/// [`level`](Self::level) percent of the lead's. Parses from `DEGREES[:%]`.
///
/// A degree counts scale tones from the note, the note being 1: 3 is a third above, -3 a third
/// below. A voice has no sibilants, and sings only where the lead does.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Harmony {
    /// The degree of each voice: 2 to 15, up or down.
    pub degrees: Vec<i64>,
    /// The level of each voice, in percent of the lead's.
    #[serde(default = "Harmony::default_level")]
    pub level: f64,
}

/// Why a `DEGREES[:%]` harmony setting was rejected.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseHarmonyError {
    /// A degree is not a whole number.
    #[error("expected DEGREES[:%], the degrees whole numbers separated by commas")]
    Degrees,
    /// The level is not a number.
    #[error("bad level")]
    Level,
}

impl Harmony {
    /// How many voices a harmony may have.
    pub const VOICES_RANGE: RangeInclusive<f64> = 1.0..=4.0;
    /// How far a degree may lie from the note, up or down: a second to two octaves.
    pub const DEGREE_RANGE: RangeInclusive<f64> = 2.0..=15.0;
    /// The level of a voice when none is given, in percent of the lead's.
    pub const DEFAULT_LEVEL_PCT: f64 = 50.0;

    fn default_level() -> f64 {
        Harmony::DEFAULT_LEVEL_PCT
    }
}

impl FromStr for Harmony {
    type Err = ParseHarmonyError;
    fn from_str(s: &str) -> Result<Harmony, ParseHarmonyError> {
        let (degrees, level) = match s.split_once(':') {
            Some((degrees, level)) => (degrees, level.trim().parse().map_err(|_| ParseHarmonyError::Level)?),
            None => (s, Harmony::DEFAULT_LEVEL_PCT),
        };
        let degrees: Result<Vec<i64>, _> = degrees.split(',').map(|d| d.trim().parse()).collect();
        Ok(Harmony { degrees: degrees.map_err(|_| ParseHarmonyError::Degrees)?, level })
    }
}

/// How the tools treat a sung note's approach: an unvoiced lead-in (a "p", a breath) and the scoop
/// or glide from its voice onset to where its pitch arrives. Parses from `auto`, `keep` or
/// `correct`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApproachMode {
    /// Keep it when retuning from [`ApproachMode::AUTO_KEEP_FROM_MS`], else correct it.
    #[default]
    Auto,
    /// Leave it as sung: quantize puts the voice onset on the grid, retuning carries the scoop
    /// into the corrected note, and added vibrato starts its delay where the pitch arrives.
    Keep,
    /// Treat it as part of the note: quantize puts the anchor on the grid, retuning corrects the
    /// scoop like the rest, and added vibrato starts its delay at the voice.
    Correct,
}

impl ApproachMode {
    /// Retuning time (ms) from which `auto` keeps the approach. Faster retuning is the hard-tuned
    /// sound, whose steps through the scoop are the effect.
    pub const AUTO_KEEP_FROM_MS: f64 = 20.0;

    /// Whether quantize and added vibrato keep the approach: only when asked. Where a beat lies,
    /// and when vibrato should start, measured no better from the voice onset and the arrival.
    pub(crate) fn keeps(self) -> bool {
        self == ApproachMode::Keep
    }

    /// Whether retuning in `retune_ms` keeps the approach.
    pub(crate) fn keeps_when_retuning(self, retune_ms: f64) -> bool {
        match self {
            ApproachMode::Auto => retune_ms >= Self::AUTO_KEEP_FROM_MS,
            ApproachMode::Keep => true,
            ApproachMode::Correct => false,
        }
    }
}

/// Approach text that is not `auto`, `keep` or `correct`.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("approach {0:?}: expected auto, keep or correct")]
pub struct ParseApproachModeError(String);

impl FromStr for ApproachMode {
    type Err = ParseApproachModeError;

    fn from_str(s: &str) -> Result<ApproachMode, ParseApproachModeError> {
        match s.trim() {
            "auto" => Ok(ApproachMode::Auto),
            "keep" => Ok(ApproachMode::Keep),
            "correct" => Ok(ApproachMode::Correct),
            _ => Err(ParseApproachModeError(s.to_owned())),
        }
    }
}

/// How to choose a target tone during continuous retuning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RetuneMode {
    /// Follow each detected note through vibrato, with hysteresis between scale tones.
    #[default]
    Modern,
    /// Notebend's original effect. Choose the nearest tone at each voiced point.
    Classic,
}

/// An unknown retune mode.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("retune mode {0:?}: expected modern or classic")]
pub struct ParseRetuneModeError(String);

impl FromStr for RetuneMode {
    type Err = ParseRetuneModeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "modern" => Ok(Self::Modern),
            "classic" => Ok(Self::Classic),
            _ => Err(ParseRetuneModeError(s.to_owned())),
        }
    }
}

/// Macro tool settings; `None` (or `false`) leaves a tool off. Values are percentages unless noted.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSettings {
    /// Pitch correction, in percent: how far each pitch center moves to the grid or scale.
    #[serde(rename = "pitch_center")]
    pub pitch_correction: Option<f64>,
    /// Drift correction, in percent: how much slow pitch movement to remove.
    #[serde(rename = "drift")]
    pub drift_correction: Option<f64>,
    /// The melody's contour about the voice's median pitch or a given centre. Applied after pitch
    /// correction.
    pub contour: Option<Contour>,
    /// Formants follow the melody, in percent: this share of each pitch's distance from the median,
    /// added to its formant edit. Positive moves them with the pitch.
    pub formant_follow: Option<f64>,
    /// Transition between joined notes, in percent of its usual length (100 is 30 % of the shorter
    /// note).
    pub pitch_transition: Option<f64>,
    /// Vibrato added to held notes.
    pub vibrato: Option<Vibrato>,
    /// Arpeggio on held notes. It follows the snap scale, else the key's or detected scale, and the
    /// tempo as quantizing does.
    pub arpeggio: Option<Arpeggio>,
    /// Harmony voices on the tones of the scale (the arpeggio's scale).
    pub harmony: Option<Harmony>,
    /// A double of the lead, at this level in percent: a copy a few cents sharp (differently per
    /// note) and 20 ms late, without its sibilants.
    pub double: Option<f64>,
    /// A voice an octave or two under the lead.
    pub sub: Option<Sub>,
    /// How far added voices ([`harmony`](Self::harmony), [`double`](Self::double), [`sub`](Self::sub)) are held back
    /// in held notes, in percent: at 100, silent up to 0.25 s into a held stretch, full level from
    /// 0.6 s, fading in over 0.35 s. Switches no voice on.
    pub bloom: Option<f64>,
    /// Experimental. Vocal tract length to sound like, in cm: formants shift from the voice's own.
    pub voice_size: Option<f64>,
    /// Experimental. Keeps a vowel when its pitch passes the first formant, by raising formants.
    #[serde(default)]
    pub vowel_guard: bool,
    /// Notes jumping to other scale tones.
    pub scatter: Option<Scatter>,
    /// Continuous retuning time in ms, 0 to 1000. Zero gives hard tuning. The scale is
    /// the snap scale, else [`MacroSettings::key`], else every semitone. Leave this unset
    /// to disable retuning, including its four expression controls.
    pub retune: Option<f64>,
    /// Which target selection to use when retuning. Defaults to [`RetuneMode::Modern`].
    pub retune_mode: Option<RetuneMode>,
    /// Percentage of detected vibrato to exclude from retuning, even at 0 ms. The rest
    /// follows the retune time. Does not generate vibrato or switch retuning on.
    pub preserve_vibrato: Option<f64>,
    /// Slow retuning over the sustain of a held note (0 to 100 %). Adds up to 150 ms
    /// of smoothing after the first 150 ms of singing.
    pub humanize: Option<f64>,
    /// Shrink the retuning zone around each scale tone (0 to 100 %). At 100 % retuning
    /// leaves the pitch alone.
    pub flex_tune: Option<f64>,
    /// How strongly to reduce retuning where the pitch tracker is uncertain (0 to 100 %).
    pub retune_confidence: Option<f64>,
    /// The formants sweeping up and down.
    pub wobble: Option<Wobble>,
    /// The level chopping on a tempo grid.
    pub gate: Option<Gate>,
    /// Ring modulation locked to the pitch.
    pub ring: Option<Ring>,
    /// Freezing, in seconds: each held stretch holds the moment this far into it as a drone until
    /// just before its end.
    pub freeze: Option<f64>,
    /// Leveling of loud notes, in percent.
    pub leveling_loud: Option<f64>,
    /// Leveling of quiet notes, in percent.
    pub leveling_quiet: Option<f64>,
    /// Time quantizing.
    pub quantize: Option<Quantize>,
    /// Attack speed, in percent (positive is faster).
    pub attack_speed: Option<f64>,
    /// The notes the attack-speed tool changes (all when `None`).
    pub attack_notes: Option<Vec<usize>>,
    /// Fade in the [`fade_notes`](Self::fade_notes) as far as they allow.
    #[serde(default)]
    pub fade_in: bool,
    /// Fade out the [`fade_notes`](Self::fade_notes) as far as they allow.
    #[serde(default)]
    pub fade_out: bool,
    /// The notes the fade tools apply to (all when `None`).
    pub fade_notes: Option<Vec<usize>>,
    /// Sibilant level, in percent (negative is quieter; `sibilant`).
    #[serde(rename = "sibilant")]
    pub sibilant_level: Option<f64>,
    /// De-essing, in percent: turns down sibilant parts with a centroid at or above
    /// [`de_ess_above`](Self::de_ess_above) (100 silences them).
    pub de_ess: Option<f64>,
    /// Spectral centroid, in Hz, from which a sibilant is harsh. Parts up to
    /// [`DE_ESS_KNEE_HZ`](Self::DE_ESS_KNEE_HZ) below it are turned down in proportion.
    pub de_ess_above: Option<f64>,
    /// How quantize, retuning and added vibrato treat each note's approach. Switches no tool on.
    #[serde(default)]
    pub approach: ApproachMode,
}

impl ToolSettings {
    /// Strengths, in percent: from none to full (added voices: as loud as the lead).
    pub const STRENGTH_RANGE_PCT: RangeInclusive<f64> = 0.0..=100.0;
    /// Attack speeds, in percent: an attack gets `2^(speed / 50)` times shorter.
    pub const ATTACK_SPEED_RANGE_PCT: RangeInclusive<f64> = -1000.0..=1000.0;
    /// The sibilant levels, in percent: -100 silences the sibilants, 100 keeps only them.
    pub const SIBILANT_RANGE_PCT: RangeInclusive<f64> = -100.0..=100.0;
    /// Contours, in percent: mirrored, up to ten times as wide.
    pub const CONTOUR_RANGE_PCT: RangeInclusive<f64> = -1000.0..=1000.0;
    /// Pitch transitions, in percent of the usual length: from none to three times as long.
    pub const PITCH_TRANSITION_RANGE_PCT: RangeInclusive<f64> = 0.0..=300.0;
    /// The retuning times, in milliseconds.
    pub const RETUNE_RANGE_MS: RangeInclusive<f64> = 0.0..=1000.0;
    /// How far into a held stretch freezing may start, in seconds.
    pub const FREEZE_RANGE_S: RangeInclusive<f64> = 0.0..=10.0;
    /// The vocal tract lengths a voice may be given, in cm.
    pub const VOICE_SIZE_RANGE_CM: RangeInclusive<f64> = 8.0..=25.0;
    /// Formant following, in percent: up to ten times the pitch's distance from the median.
    pub const FORMANT_FOLLOW_RANGE_PCT: RangeInclusive<f64> = -1000.0..=1000.0;
    /// Centroids de-essing may start at, in Hz.
    pub const DE_ESS_ABOVE_RANGE_HZ: RangeInclusive<f64> = 500.0..=11_000.0;
    /// Default [`de_ess_above`](Self::de_ess_above), in Hz: an "s" lies above it, an "sh" below.
    pub const DEFAULT_DE_ESS_ABOVE_HZ: f64 = 5000.0;
    /// Width of the de-essing fade-in below [`de_ess_above`](Self::de_ess_above), in Hz.
    pub const DE_ESS_KNEE_HZ: f64 = 1000.0;

    /// The first setting outside its range.
    fn check(&self) -> Result<(), RangeError> {
        let strengths = [
            ("pitch correction", self.pitch_correction),
            ("drift correction", self.drift_correction),
            ("preserve vibrato", self.preserve_vibrato),
            ("humanize", self.humanize),
            ("flex tune", self.flex_tune),
            ("retune confidence", self.retune_confidence),
            ("loud leveling", self.leveling_loud),
            ("quiet leveling", self.leveling_quiet),
            ("quantize strength", self.quantize.as_ref().map(|q| q.strength)),
            ("de-essing", self.de_ess),
            ("harmony level", self.harmony.as_ref().map(|h| h.level)),
            ("double level", self.double),
            ("bloom", self.bloom),
            ("scatter share", self.scatter.map(|s| s.share_pct)),
            ("sub level", self.sub.map(|s| s.level_pct)),
            ("gate depth", self.gate.map(|g| g.depth_pct)),
            ("ring mix", self.ring.map(|r| r.mix_pct)),
        ];
        if let Some(harmony) = &self.harmony {
            check_range("harmony voices", harmony.degrees.len() as f64, "", &Harmony::VOICES_RANGE)?;
            for &degree in &harmony.degrees {
                check_range("harmony degree (up or down)", (degree as f64).abs(), "", &Harmony::DEGREE_RANGE)?;
            }
        }
        let others = [
            ("attack speed", self.attack_speed, " %", &ToolSettings::ATTACK_SPEED_RANGE_PCT),
            ("sibilant level", self.sibilant_level, " %", &ToolSettings::SIBILANT_RANGE_PCT),
            ("contour", self.contour.map(|c| c.percent), " %", &ToolSettings::CONTOUR_RANGE_PCT),
            ("contour centre", self.contour.and_then(|c| c.center_cents), " cents", &Contour::CENTER_RANGE_CENTS),
            ("formant follow", self.formant_follow, " %", &ToolSettings::FORMANT_FOLLOW_RANGE_PCT),
            ("pitch transition", self.pitch_transition, " %", &ToolSettings::PITCH_TRANSITION_RANGE_PCT),
            ("vibrato depth", self.vibrato.map(|v| v.depth_cents), " cents", &Vibrato::DEPTH_RANGE_CENTS),
            ("vibrato rate", self.vibrato.map(|v| v.rate_hz), " Hz", &Vibrato::RATE_RANGE_HZ),
            ("de-essing centroid", self.de_ess_above, " Hz", &ToolSettings::DE_ESS_ABOVE_RANGE_HZ),
            ("voice size", self.voice_size, " cm", &ToolSettings::VOICE_SIZE_RANGE_CM),
            ("retune time", self.retune, " ms", &ToolSettings::RETUNE_RANGE_MS),
            ("scatter steps", self.scatter.map(|s| f64::from(s.steps)), "", &Scatter::STEPS_RANGE),
            ("sub octaves", self.sub.map(|s| f64::from(s.octaves)), "", &Sub::OCTAVES_RANGE),
            ("wobble depth", self.wobble.map(|w| w.depth_cents), " cents", &Wobble::DEPTH_RANGE_CENTS),
            ("wobble rate", self.wobble.map(|w| w.rate_hz), " Hz", &Wobble::RATE_RANGE_HZ),
            ("ring ratio", self.ring.map(|r| r.ratio), "", &Ring::RATIO_RANGE),
            ("gate off share", self.gate.map(|g| g.off_pct), " %", &Gate::OFF_RANGE_PCT),
            ("freeze start", self.freeze, " s", &ToolSettings::FREEZE_RANGE_S),
        ];
        let strengths = strengths.map(|(what, v)| (what, v, " %", &ToolSettings::STRENGTH_RANGE_PCT));
        for (what, value, unit, range) in strengths.into_iter().chain(others) {
            if let Some(v) = value {
                check_range(what, v, unit, range)?;
            }
        }
        Ok(())
    }

    /// Whether any tool is switched on (the note selections alone switch none on).
    #[must_use]
    pub fn uses_tools(&self) -> bool {
        self.pitch_correction.is_some()
            || self.drift_correction.is_some()
            || self.contour.is_some()
            || self.formant_follow.is_some()
            || self.voice_size.is_some()
            || self.vowel_guard
            || self.pitch_transition.is_some()
            || self.vibrato.is_some()
            || self.retune.is_some()
            || self.scatter.is_some()
            || self.arpeggio.is_some()
            || self.harmony.is_some()
            || self.double.is_some()
            || self.sub.is_some()
            || self.wobble.is_some()
            || self.gate.is_some()
            || self.ring.is_some()
            || self.freeze.is_some()
            || self.leveling_loud.is_some()
            || self.leveling_quiet.is_some()
            || self.quantize.is_some()
            || self.attack_speed.is_some()
            || self.fade_in
            || self.fade_out
            || self.sibilant_level.is_some()
            || self.de_ess.is_some()
    }
}

/// Macro tool settings of a render; context left out is detected, and the default is all off.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MacroSettings {
    /// The tools and their settings.
    pub tools: ToolSettings,
    /// The scale pitch correction snaps to (none: the nearest semitone).
    pub snap_scale: Option<SnapScale>,
    /// The [tuning anchor](crate::MusicalContext::tuning_anchor), instead of the detected one.
    pub tuning_anchor: Option<f64>,
    /// Anchor of pitch correction's semitone grid, in absolute cents, instead of
    /// [`Self::DEFAULT_DOCUMENT_TUNING_ANCHOR_CENTS`].
    pub document_tuning_anchor: Option<f64>,
    /// The tempo, instead of the detected one.
    pub tempo: Option<TempoSpec>,
    /// The key [`SnapScale::Auto`] uses, instead of the detected one.
    pub key: Option<Key>,
}

impl MacroSettings {
    /// Tuning anchor range, in absolute cents: pitch correction counts semitones from it as `i64`.
    pub const TUNING_ANCHOR_RANGE_CENTS: RangeInclusive<f64> = -1e6..=1e6;
    /// Default pitch correction grid anchor, in absolute cents (middle C at A440).
    pub const DEFAULT_DOCUMENT_TUNING_ANCHOR_CENTS: f64 = 6000.0;

    /// The first setting outside its range.
    pub(crate) fn check(&self) -> Result<(), RangeError> {
        let anchors = [("tuning anchor", self.tuning_anchor), ("document tuning anchor", self.document_tuning_anchor)];
        for (what, anchor) in anchors {
            if let Some(a) = anchor {
                check_range(what, a, " cents", &MacroSettings::TUNING_ANCHOR_RANGE_CENTS)?;
            }
        }
        self.tools.check()
    }
}

/// The note edits of a render: one for every note, or one per note (`None`: unedited).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Edits {
    /// The same edit for every note.
    All(NoteEdit),
    /// An edit per note, by note index.
    PerNote(Vec<Option<NoteEdit>>),
}

impl Default for Edits {
    fn default() -> Self {
        Edits::All(NoteEdit::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tempo_grids_parse_with_a_default_subdivision() {
        let grid = |s: &str| s.parse::<TempoGrid>();
        assert_eq!(grid("0,0.5"), Ok(TempoGrid::new(0.0, 0.5, 2).unwrap()));
        assert_eq!(grid(" -0.1 , 0.5 , 3 "), Ok(TempoGrid::new(-0.1, 0.5, 3).unwrap()));
        let number = |s| Err(ParseTempoGridError::Invalid(TempoGridError::SubdivisionNumber(s)));
        assert_eq!(grid("0,0.5,65"), number(65.0));
        assert_eq!(grid("0,0.5,2.5"), number(2.5));
        assert_eq!(grid("0,0.5,1e300"), number(1e300));
        assert_eq!(TempoGrid::new(0.0, 0.5, 0), Err(TempoGridError::Subdivision(0)));
        assert_eq!(TempoGrid::new(0.0, 0.5, i64::MAX), Err(TempoGridError::Subdivision(i64::MAX)));
        assert_eq!(
            TempoGrid::new(0.0, 0.5, i64::MAX).unwrap_err().to_string(),
            format!("subdivision {} is not in 1..=64", i64::MAX)
        );
        assert_eq!(TempoGrid::new(f64::NAN, 0.5, 0), Err(TempoGridError::Start), "the start is checked first");
        assert_eq!(grid("NaN,0.5"), Err(ParseTempoGridError::Invalid(TempoGridError::Start)));
        assert_eq!(grid("a,b"), Err(ParseTempoGridError::NotNumbers));
        assert_eq!(grid("0.25"), Err(ParseTempoGridError::Arity(1)));
        assert_eq!(grid("0,0.5,1,1"), Err(ParseTempoGridError::Arity(4)));
    }

    #[test]
    fn tempo_grid_quarters_are_bounded() {
        let invalid = ParseTempoGridError::Invalid;
        let grid = |s: &str| s.parse::<TempoGrid>().map(|g| g.quarter_s());
        assert_eq!(grid("0,0.001"), Ok(0.001));
        assert_eq!(grid("-1,3600,3"), Ok(3600.0));
        for (s, q) in [("0,0", 0.0), ("0,-0.5", -0.5), ("0,0.0009", 0.0009), ("0,3600.5", 3600.5), ("0,1e19", 1e19)] {
            assert_eq!(grid(s), Err(invalid(TempoGridError::Quarter(q))), "{s}");
        }
        assert!(matches!(grid("0,NaN"), Err(ParseTempoGridError::Invalid(TempoGridError::Quarter(q))) if q.is_nan()));
        assert!(matches!(grid("0,inf"), Err(ParseTempoGridError::Invalid(TempoGridError::Quarter(_)))));
        assert_eq!(grid("inf,0.5"), Err(invalid(TempoGridError::Start)));
        assert_eq!(
            grid("0,1e19").unwrap_err().to_string(),
            "quarter length 10000000000000000000 s is not in 0.001..=3600"
        );
    }

    #[test]
    fn quantize_grids_are_the_supported_note_values() {
        let grid = |s: &str| s.parse::<QuantizeGrid>().map(|g| g.to_string());
        for (s, want) in [("1/4", "1/4"), ("1/8", "1/8"), ("1/16t", "1/16T"), ("1/32", "1/32"), ("Auto", "auto")] {
            assert_eq!(grid(s).as_deref(), Ok(want), "{s}");
        }
        // 1/4T parses; the quantize tool reports it as unsupported.
        assert_eq!(grid("1/4T").as_deref(), Ok("1/4T"));
        for s in ["1/0", "1/2", "1/12", "1/64", "1/2147483647", "1/-8", "16", "1/x", "3/16", "x/16", "/16", "1/16/2"] {
            assert!(grid(s).is_err(), "{s}");
        }
        // One T at most.
        for s in ["1/8TT", "1/16tTt", "1/T", "T"] {
            assert!(grid(s).is_err(), "{s}");
        }
        assert_eq!(
            grid("1/64").unwrap_err().to_string(),
            "quantize grid \"1/64\": expected 1/4, 1/8, 1/16 or 1/32 (optionally T), or auto"
        );
    }

    #[test]
    fn an_explicit_snap_scale_has_a_class() {
        assert_eq!(ScaleClasses::new(Vec::new()), None);
        let d = ScaleClasses::new(vec![PitchClass::wrapping(2)]).unwrap();
        assert_eq!(d.classes(), [PitchClass::wrapping(2)]);
        let scale = |json: &str| serde_json::from_str::<SnapScale>(json).map_err(|e| e.to_string());
        assert_eq!(scale("[14]"), Ok(SnapScale::Classes(d)));
        assert!(scale("[]").unwrap_err().starts_with("the list of pitch classes is empty"));
    }

    #[test]
    fn range_errors_name_the_value_and_its_range() {
        let e = NoteEdit { drift: f64::NAN, ..NoteEdit::default() }.check().unwrap_err();
        assert_eq!((e.what, e.to_string()), ("drift factor", "drift factor NaN is outside -10000.0..=10000.0".into()));
        let tools = ToolSettings { attack_speed: Some(1e4), ..ToolSettings::default() };
        let e = MacroSettings { tools, ..MacroSettings::default() }.check().unwrap_err();
        assert_eq!(e.to_string(), "attack speed 10000 % is outside -1000.0..=1000.0");
    }

    #[test]
    fn gates_parse_with_a_depth_and_an_off_share() {
        let gate = |s: &str| s.parse::<Gate>().map(|g| (g.depth_pct, g.off_pct));
        assert_eq!(gate("1/16"), Ok((100.0, 30.0)));
        assert_eq!(gate("1/8:60"), Ok((60.0, 30.0)));
        assert_eq!(gate("1/8:60:50"), Ok((60.0, 50.0)));
        assert_eq!(gate("1/8:x"), Err(ParseGateError::Numbers));
        assert_eq!(gate("1/8:1:2:3"), Err(ParseGateError::Numbers));
        assert!(gate("3/16").is_err());
        let tools =
            |json: &str| serde_json::from_str::<ToolSettings>(json).map(|t| t.gate.map(|g| (g.depth_pct, g.off_pct)));
        assert_eq!(tools(r#"{"gate": ["1/16", 80]}"#).unwrap(), Some((80.0, 30.0)));
        assert_eq!(tools(r#"{"gate": ["1/16", 80, 20]}"#).unwrap(), Some((80.0, 20.0)));
        let all_off = ToolSettings { gate: "1/16:100:100".parse().ok(), ..ToolSettings::default() };
        assert_eq!(all_off.check().unwrap_err().what, "gate off share");
    }

    #[test]
    fn contours_parse_with_a_centre_as_a_note_or_a_frequency() {
        let contour = |s: &str| s.parse::<Contour>();
        assert_eq!(contour("150"), Ok(Contour { percent: 150.0, center_cents: None }));
        assert_eq!(contour("-100:A3"), Ok(Contour { percent: -100.0, center_cents: Some(5700.0) }));
        let hz = contour("0:440hz").unwrap().center_cents.unwrap();
        assert!((hz - 6900.0).abs() < 1e-9, "{hz}");
        assert_eq!(contour("x"), Err(ParseContourError::Percent));
        assert_eq!(contour("50:H2"), Err(ParseContourError::Center("H2".into())));
        assert_eq!(contour("50:0hz"), Err(ParseContourError::Center("0hz".into())));
        // An edits file gives a number, or a number and a centre.
        let tools = |json: &str| serde_json::from_str::<ToolSettings>(json).map(|t| t.contour);
        assert_eq!(tools(r#"{"contour": 50}"#).unwrap(), Some(Contour { percent: 50.0, center_cents: None }));
        assert_eq!(
            tools(r#"{"contour": [50, "C4"]}"#).unwrap(),
            Some(Contour { percent: 50.0, center_cents: Some(6000.0) })
        );
        assert!(tools(r#"{"contour": [50, "C"]}"#).is_err());
        // Centres beyond a voice's reach are refused.
        let far = ToolSettings { contour: contour("50:C9").ok(), ..ToolSettings::default() };
        assert_eq!(far.check().unwrap_err().what, "contour centre");
    }

    #[test]
    fn approach_modes_parse_and_auto_keeps_the_approach_only_when_retuning_slowly() {
        assert_eq!("keep".parse(), Ok(ApproachMode::Keep));
        assert_eq!(" correct ".parse(), Ok(ApproachMode::Correct));
        assert_eq!("auto".parse(), Ok(ApproachMode::Auto));
        assert_eq!(
            "scoop".parse::<ApproachMode>().unwrap_err().to_string(),
            "approach \"scoop\": expected auto, keep or correct"
        );
        assert!(!ApproachMode::Auto.keeps() && ApproachMode::Keep.keeps() && !ApproachMode::Correct.keeps());
        let retuning = |mode: ApproachMode, ms: f64| mode.keeps_when_retuning(ms);
        assert!(!retuning(ApproachMode::Auto, 0.0) && !retuning(ApproachMode::Auto, 19.9));
        assert!(retuning(ApproachMode::Auto, 20.0) && retuning(ApproachMode::Auto, 200.0));
        assert!(retuning(ApproachMode::Keep, 0.0) && !retuning(ApproachMode::Correct, 200.0));
        let tools: ToolSettings = serde_json::from_str(r#"{"approach": "correct"}"#).unwrap();
        assert_eq!(tools.approach, ApproachMode::Correct);
        assert_eq!(serde_json::from_str::<ToolSettings>("{}").unwrap().approach, ApproachMode::Auto);
    }

    #[test]
    fn vibrato_settings_parse_as_depth_and_rate() {
        let vibrato = |s: &str| s.parse::<Vibrato>();
        assert_eq!(vibrato("40"), Ok(Vibrato { depth_cents: 40.0, rate_hz: 5.5 }));
        assert_eq!(vibrato(" 25 : 6.5 "), Ok(Vibrato { depth_cents: 25.0, rate_hz: 6.5 }));
        assert_eq!(vibrato("40:x"), Err(ParseVibratoError::NotNumbers));
        assert_eq!(vibrato(""), Err(ParseVibratoError::NotNumbers));
        assert_eq!(vibrato("40:6:1"), Err(ParseVibratoError::Arity(3)));
        let file = |json: &str| serde_json::from_str::<Vibrato>(json).map_err(|e| e.to_string());
        assert_eq!(file("[30]"), Ok(Vibrato { depth_cents: 30.0, rate_hz: 5.5 }));
        assert_eq!(file("[30, 4]"), Ok(Vibrato { depth_cents: 30.0, rate_hz: 4.0 }));
        assert!(file("[]").unwrap_err().starts_with("expected 1 or 2 numbers, got 0"));
        // The ranges are the render's to check.
        let tools = ToolSettings { vibrato: Some(Vibrato { depth_cents: 700.0, rate_hz: 5.5 }), ..Default::default() };
        let e = MacroSettings { tools, ..MacroSettings::default() }.check().unwrap_err();
        assert_eq!(e.to_string(), "vibrato depth 700 cents is outside 0.0..=600.0");
        let tools =
            ToolSettings { vibrato: Some(Vibrato { depth_cents: 30.0, rate_hz: f64::NAN }), ..Default::default() };
        assert_eq!(MacroSettings { tools, ..MacroSettings::default() }.check().unwrap_err().what, "vibrato rate");
    }

    #[test]
    fn arpeggio_settings_parse_as_grid_and_pattern() {
        let arpeggio = |s: &str| s.parse::<Arpeggio>().map(|a| (a.grid.to_string(), a.pattern.to_string()));
        assert_eq!(arpeggio("1/8"), Ok(("1/8".into(), "up".into())));
        assert_eq!(arpeggio("1/16T:UpDown"), Ok(("1/16T".into(), "updown".into())));
        assert_eq!(arpeggio("auto: down"), Ok(("auto".into(), "down".into())));
        assert!(matches!(arpeggio("3/16"), Err(ParseArpeggioError::Grid(_))));
        assert_eq!(arpeggio("1/8:sideways"), Err(ParseArpeggioError::Pattern("sideways".into())));
        assert_eq!(arpeggio("1/8:up:down"), Err(ParseArpeggioError::Arity(3)));
        assert_eq!(arpeggio("1/8:x").unwrap_err().to_string(), "arpeggio pattern \"x\": expected up, down or updown");
        let file = |json: &str| serde_json::from_str::<Arpeggio>(json).map_err(|e| e.to_string());
        assert_eq!(file(r#"["1/8"]"#), Ok("1/8".parse().unwrap()));
        assert_eq!(file(r#"["1/8T", "down"]"#), Ok("1/8T:down".parse().unwrap()));
        assert!(file("[]").unwrap_err().starts_with("expected GRID[:PATTERN], got 0 parts"));
        assert_eq!(ArpeggioPattern::Up.scale_steps(), [0, 2, 4]);
        assert_eq!(ArpeggioPattern::UpDown.scale_steps(), [0, 2, 4, 2]);
    }

    #[test]
    fn harmony_settings_parse_as_degrees_and_level() {
        let harmony = |s: &str| s.parse::<Harmony>();
        assert_eq!(harmony("3,5"), Ok(Harmony { degrees: vec![3, 5], level: 50.0 }));
        assert_eq!(harmony(" -3 , 8 : 30 "), Ok(Harmony { degrees: vec![-3, 8], level: 30.0 }));
        assert_eq!(harmony("3,x"), Err(ParseHarmonyError::Degrees));
        assert_eq!(harmony("3.5"), Err(ParseHarmonyError::Degrees));
        assert_eq!(harmony(""), Err(ParseHarmonyError::Degrees));
        assert_eq!(harmony("3:loud"), Err(ParseHarmonyError::Level));
        let file = |json: &str| serde_json::from_str::<Harmony>(json).map_err(|e| e.to_string());
        assert_eq!(file(r#"{"degrees": [3, 5]}"#), Ok(Harmony { degrees: vec![3, 5], level: 50.0 }));
        assert_eq!(file(r#"{"degrees": [-6], "level": 25}"#), Ok(Harmony { degrees: vec![-6], level: 25.0 }));
        assert!(file(r#"{"degrees": [3], "pan": 1}"#).unwrap_err().starts_with("unknown field `pan`"));
        // The ranges are the render's to check.
        let checked = |harmony: Harmony| {
            let tools = ToolSettings { harmony: Some(harmony), ..ToolSettings::default() };
            MacroSettings { tools, ..MacroSettings::default() }.check().map_err(|e| e.to_string())
        };
        assert_eq!(checked(Harmony { degrees: vec![3, -15], level: 100.0 }), Ok(()));
        for (degrees, level, want) in [
            (vec![], 50.0, "harmony voices 0 is outside 1.0..=4.0"),
            (vec![2, 3, 4, 5, 6], 50.0, "harmony voices 5 is outside 1.0..=4.0"),
            (vec![3, 1], 50.0, "harmony degree (up or down) 1 is outside 2.0..=15.0"),
            (vec![0], 50.0, "harmony degree (up or down) 0 is outside 2.0..=15.0"),
            (vec![-16], 50.0, "harmony degree (up or down) 16 is outside 2.0..=15.0"),
            (vec![3], 100.5, "harmony level 100.5 % is outside 0.0..=100.0"),
        ] {
            assert_eq!(checked(Harmony { degrees, level }), Err(want.to_string()));
        }
    }

    #[test]
    fn quantize_settings_parse_as_grid_and_strength() {
        let q = "1/8T:40".parse::<Quantize>().unwrap();
        assert_eq!((q.grid.to_string(), q.strength), ("1/8T".into(), 40.0));
        assert_eq!("1/8".parse::<Quantize>(), Err(ParseQuantizeError::Shape));
        assert_eq!("1/8:x".parse::<Quantize>(), Err(ParseQuantizeError::Strength));
        assert!(matches!("3/16:50".parse::<Quantize>(), Err(ParseQuantizeError::Grid(_))));
    }
}
