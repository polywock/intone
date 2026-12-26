//! The tracker's domain types, in seconds: candidate periods and beats, tempo courses over the
//! analysis blocks, and ranges (course pieces with a beat sequence) cut from them.

use crate::rational::Rational32;
use crate::util::Id;
use crate::util::index::signed;
use std::num::NonZeroU8;

/// Time between two analysis blocks, in seconds.
pub(super) const BLOCK_S: f64 = 0.2;
pub(super) const BLOCKS_PER_SECOND: f64 = 1.0 / BLOCK_S;

pub(super) type PeriodId = Id<Period>;
pub(super) type BeatId = Id<Beat>;
pub(super) type CourseId = Id<Course>;
pub(super) type RangeId = Id<CourseRange>;

/// A period candidate of one analysis block: an autocorrelation peak of the salience curve.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Period {
    pub(super) lag: f64,
    /// The peak's height, relative to the strongest candidate of any block.
    pub(super) strength: f64,
}

impl Period {
    pub(super) fn new(lag: f64, strength: f64) -> Period {
        Period { lag, strength }
    }
}

/// A beat candidate (and, later, a beat of the grid).
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Beat {
    pub(super) time: f64,
    pub(super) weight: f64,
    pub(super) salience: f64,
}

impl Beat {
    pub(super) fn at(time: f64) -> Beat {
        Beat { time, ..Beat::default() }
    }
}

/// How many parts a beat divides into: 1 for undivided beats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Subdivision(NonZeroU8);

impl Subdivision {
    pub(super) const UNDIVIDED: Subdivision = Subdivision(NonZeroU8::MIN);
    pub(super) const HALVES: Subdivision = Subdivision(NonZeroU8::new(2).unwrap());

    /// A beat of `parts` parts; `None` for none, or too many for a `u8`.
    pub(super) fn new(parts: i64) -> Option<Subdivision> {
        u8::try_from(parts).ok().and_then(NonZeroU8::new).map(Subdivision)
    }

    pub(super) fn parts(self) -> u8 {
        self.0.get()
    }

    pub(super) fn to_rational(self) -> Rational32 {
        Rational32::int(i32::from(self.parts()))
    }
}

/// A peak (or other extremum) of a curve: its position and value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Peak {
    pub(super) pos: f64,
    pub(super) val: f64,
}

/// Where the analyzed onsets lie, in seconds.
#[derive(Clone, Copy, Debug)]
pub(super) struct OnsetSpan {
    pub(super) first_onset: f64,
    pub(super) last_onset: f64,
    pub(super) duration: f64,
}

/// A tempo course: one candidate period per analysis block over a run of consecutive blocks.
#[derive(Clone, Debug)]
pub(super) struct Course {
    pub(super) start: usize,
    pub(super) periods: Vec<PeriodId>,
}

impl Course {
    pub(super) fn start_time(&self) -> f64 {
        BLOCK_S * self.start as f64
    }

    /// The time of the block after the course's last.
    pub(super) fn end_time(&self) -> f64 {
        BLOCK_S * (self.periods.len() + self.start) as f64
    }

    /// The offset into `periods` of the block nearest `t`; negative or past the end if not covered.
    pub(super) fn offset_at(&self, t: f64) -> i64 {
        (t / BLOCK_S).round() as i64 - signed(self.start)
    }

    pub(super) fn period_in_block(&self, block: usize) -> Option<PeriodId> {
        self.periods.get(block.checked_sub(self.start)?).copied()
    }
}

/// A stretch of one course with its beat sequence, linked to the ranges it continues on either
/// side.
#[derive(Clone, Debug)]
pub(super) struct CourseRange {
    pub(super) course: CourseId,
    pub(super) right: Option<RangeId>,
    pub(super) left: Option<RangeId>,
    /// The beat sequence, in time order. Its valid beats are those inside `start..end`
    /// ([`TrackerArena::valid_span`](super::arena::TrackerArena::valid_span)).
    pub(super) beats: Vec<BeatId>,
    pub(super) start: f64,
    pub(super) end: f64,
    /// The range continues seamlessly into its right neighbor: same beats, same tempo.
    pub(super) joins_right: bool,
    /// How much the chosen beat sequence outscores the runner-up.
    pub(super) ratio: f64,
}

impl CourseRange {
    /// How far the range's beats are to be trusted: the ratio, longer ranges counting for more.
    pub(super) fn quality(&self) -> f64 {
        self.ratio * (self.end - self.start).sqrt()
    }
}
