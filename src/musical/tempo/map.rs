//! The tempo map handed out of tempo detection: quarter anchors, tempo regions and meter changes.

use crate::rational::Rational32;
use crate::rational::RoundMode;
use serde::{Deserialize, Serialize};

/// A quarter-note position pinned to a time in seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuarterAnchor {
    /// The position, in quarter notes.
    pub quarter: Rational32,
    /// Its time, in seconds.
    pub time: f64,
}

/// A stretch from `start` (quarters) whose beats divide into `subdivision` parts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoRegion {
    /// Where the region starts, in quarter notes.
    pub start: Rational32,
    /// Pulses per beat: 2 for binary time, 3 for triplets.
    pub subdivision: Rational32,
}

/// A time signature: `numerator` beats to the bar, each a `1 / denominator` note. Both positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawTimeSignature")]
pub struct TimeSignature {
    numerator: i32,
    denominator: i32,
}

/// Unchecked [`TimeSignature`] fields.
#[derive(Deserialize)]
#[serde(rename = "TimeSignature")]
struct RawTimeSignature {
    numerator: i32,
    denominator: i32,
}

impl TryFrom<RawTimeSignature> for TimeSignature {
    type Error = TempoMapError;
    fn try_from(RawTimeSignature { numerator, denominator }: RawTimeSignature) -> Result<Self, TempoMapError> {
        TimeSignature::new(numerator, denominator)
    }
}

impl TimeSignature {
    /// 4/4.
    pub const COMMON: TimeSignature = TimeSignature { numerator: 4, denominator: 4 };

    /// `numerator / denominator`, if both are positive.
    ///
    /// # Errors
    ///
    /// [`TempoMapError::NonPositiveMeter`] when either is zero or negative.
    pub fn new(numerator: i32, denominator: i32) -> Result<TimeSignature, TempoMapError> {
        if numerator <= 0 || denominator <= 0 {
            return Err(TempoMapError::NonPositiveMeter);
        }
        Ok(TimeSignature { numerator, denominator })
    }

    /// Beats per bar.
    #[must_use]
    pub fn numerator(self) -> i32 {
        self.numerator
    }

    /// The beat's note value (4 for quarter-note beats).
    #[must_use]
    pub fn denominator(self) -> i32 {
        self.denominator
    }

    /// Quarter notes per beat (`4 / denominator`).
    #[must_use]
    pub fn quarters_per_beat(self) -> Rational32 {
        Rational32::new(4, self.denominator)
    }

    /// Beats per quarter note (`denominator / 4`).
    pub(super) fn beats_per_quarter(self) -> Rational32 {
        Rational32::new(self.denominator, 4)
    }
}

/// A time signature taking effect at `position` (in quarters).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeterChange {
    /// Where the meter takes effect, in quarter notes.
    pub position: Rational32,
    /// The time signature from there on.
    pub signature: TimeSignature,
}

impl MeterChange {
    /// 4/4 from quarter 0.
    pub const COMMON_TIME: MeterChange = MeterChange { position: Rational32::ZERO, signature: TimeSignature::COMMON };
}

/// Tempo map: anchors, regions and meter. Built by [`analyze_context`](crate::analyze_context) or
/// [`TempoMap::from_anchors`]; deserializing checks it too.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StoredTempoMap")]
pub struct TempoMap {
    pub(crate) anchors: Vec<QuarterAnchor>,
    pub(crate) regions: Vec<TempoRegion>,
    pub(crate) meter: Vec<MeterChange>,
}

/// Unchecked [`TempoMap`] fields.
#[derive(Deserialize)]
#[serde(rename = "TempoMap")]
struct StoredTempoMap {
    anchors: Vec<QuarterAnchor>,
    regions: Vec<TempoRegion>,
    meter: Vec<MeterChange>,
}

impl TryFrom<StoredTempoMap> for TempoMap {
    type Error = TempoMapError;
    fn try_from(StoredTempoMap { anchors, regions, meter }: StoredTempoMap) -> Result<TempoMap, TempoMapError> {
        check_anchors(&anchors, &regions)?;
        Ok(TempoMap { anchors, regions, meter })
    }
}

/// Unchecked [`TempoMap::from_anchors`] in common time, for callers that checked already.
pub(crate) fn tempo_map(anchors: &[QuarterAnchor], regions: &[TempoRegion]) -> TempoMap {
    TempoMap { anchors: anchors.to_vec(), regions: regions.to_vec(), meter: vec![MeterChange::COMMON_TIME] }
}

/// Checks `anchors` and `regions` as [`TempoMap::from_anchors`] does.
fn check_anchors(anchors: &[QuarterAnchor], regions: &[TempoRegion]) -> Result<(), TempoMapError> {
    if anchors.len() < 2 {
        return Err(TempoMapError::TooFewAnchors);
    }
    if anchors.iter().any(|a| !a.time.is_finite()) {
        return Err(TempoMapError::NonFiniteTime);
    }
    if anchors.windows(2).any(|w| !(w[0].quarter < w[1].quarter && w[0].time < w[1].time)) {
        return Err(TempoMapError::NotIncreasing);
    }
    if regions.iter().any(|r| r.subdivision.num() <= 0) {
        return Err(TempoMapError::NonPositiveSubdivision);
    }
    Ok(())
}

/// Why anchors and regions do not make a [`TempoMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TempoMapError {
    /// Fewer than two anchors.
    #[error("a timeline needs at least two anchors")]
    TooFewAnchors,
    /// An anchor time is NaN or infinite.
    #[error("anchor times must be finite")]
    NonFiniteTime,
    /// The anchors do not increase in both quarter and time.
    #[error("anchors must increase in quarter and time")]
    NotIncreasing,
    /// A region's subdivision is zero or negative.
    #[error("region subdivisions must be positive")]
    NonPositiveSubdivision,
    /// A time signature's numerator or denominator is zero or negative.
    #[error("meter numerators and denominators must be positive")]
    NonPositiveMeter,
}

impl TempoMap {
    /// Map through `anchors` (two or more, increasing in quarter and time) and `regions`, in 4/4.
    ///
    /// # Errors
    ///
    /// [`TempoMapError::TooFewAnchors`], [`TempoMapError::NonFiniteTime`] or
    /// [`TempoMapError::NotIncreasing`] for bad anchors; [`TempoMapError::NonPositiveSubdivision`]
    /// for a region subdivision of zero or less.
    pub fn from_anchors(anchors: &[QuarterAnchor], regions: &[TempoRegion]) -> Result<TempoMap, TempoMapError> {
        check_anchors(anchors, regions)?;
        Ok(tempo_map(anchors, regions))
    }

    /// The anchors, in time order.
    #[must_use]
    pub fn anchors(&self) -> &[QuarterAnchor] {
        &self.anchors
    }

    /// The tempo regions, in quarter order.
    #[must_use]
    pub fn regions(&self) -> &[TempoRegion] {
        &self.regions
    }

    /// The meter changes, in quarter order.
    #[must_use]
    pub fn meter(&self) -> &[MeterChange] {
        &self.meter
    }

    /// The time of quarter 0, in seconds.
    #[must_use]
    pub fn t0(&self) -> f64 {
        self.time_at(Rational32::ZERO)
    }

    /// Length of the first quarter in seconds.
    #[must_use]
    pub fn quarter_s(&self) -> f64 {
        self.time_at(Rational32::ONE) - self.t0()
    }

    /// The first region's subdivision in whole pulses per beat: truncated toward zero, so 3/2 is 1
    /// (2 without regions).
    #[must_use]
    pub fn subdivision(&self) -> i64 {
        first_region_subdivision(&self.regions)
    }

    /// The tempo of the first quarter, in beats per minute.
    #[must_use]
    pub fn bpm(&self) -> f64 {
        60.0 / self.quarter_s()
    }
}

/// First region's subdivision truncated toward zero; 2 without regions.
pub(crate) fn first_region_subdivision(regions: &[TempoRegion]) -> i64 {
    regions.first().map_or(2, |r| i64::from(r.subdivision.round(RoundMode::Trunc)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializing_checks_the_anchors_and_keeps_the_map() {
        let anchor = |q: i32, time: f64| QuarterAnchor { quarter: Rational32::int(q), time };
        let map = TempoMap::from_anchors(&[anchor(0, 0.25), anchor(1, 0.75), anchor(3, 1.8)], &[]).unwrap();
        let bytes = bincode::serialize(&map).unwrap();
        assert_eq!(bincode::deserialize::<TempoMap>(&bytes).unwrap(), map);
        // Stored maps with other anchors, as a cache entry could hold them.
        let with = |anchors: Vec<QuarterAnchor>| {
            let bytes = bincode::serialize(&TempoMap { anchors, ..map.clone() }).unwrap();
            bincode::deserialize::<TempoMap>(&bytes).map_err(|e| e.to_string())
        };
        assert_eq!(with(map.anchors.clone()), Ok(map.clone()));
        assert_eq!(with(vec![anchor(0, 0.25)]), Err(TempoMapError::TooFewAnchors.to_string()));
        assert_eq!(with(vec![anchor(0, 0.25), anchor(1, f64::NAN)]), Err(TempoMapError::NonFiniteTime.to_string()));
        assert_eq!(with(vec![anchor(1, 0.25), anchor(0, 0.75)]), Err(TempoMapError::NotIncreasing.to_string()));
    }

    /// A map with 6/8 from quarter 2.
    fn map_in_six_eight() -> TempoMap {
        let anchor = |q: i32, time: f64| QuarterAnchor { quarter: Rational32::int(q), time };
        let region = TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(3) };
        let mut map = TempoMap::from_anchors(&[anchor(0, 0.25), anchor(1, 0.75), anchor(3, 1.8)], &[region]).unwrap();
        map.meter = vec![MeterChange { position: Rational32::int(2), signature: TimeSignature::new(6, 8).unwrap() }];
        map
    }

    /// Bytes of a stored map with `meter`.
    fn stored(map: &TempoMap, meter: &impl Serialize) -> Vec<u8> {
        bincode::serialize(&(&map.anchors, &map.regions, meter)).unwrap()
    }

    #[test]
    fn a_stored_map_is_its_fields_and_the_tempo_comes_from_the_anchors() {
        let map = map_in_six_eight();
        let bytes = bincode::serialize(&map).unwrap();
        assert_eq!(bytes, stored(&map, &map.meter));
        let loaded: TempoMap = bincode::deserialize(&bytes).unwrap();
        assert_eq!(loaded, map);
        assert_eq!((loaded.t0(), loaded.quarter_s(), loaded.subdivision(), loaded.bpm()), (0.25, 0.5, 3, 120.0));
    }

    #[test]
    fn deserializing_checks_the_meter() {
        let map = map_in_six_eight();
        let with = |position: Rational32, numerator: i32, denominator: i32| {
            // A meter change, field by field.
            let meter = vec![(position, numerator, denominator)];
            let bytes = stored(&map, &meter);
            bincode::deserialize::<TempoMap>(&bytes).map(|m| m.meter).map_err(|e| e.to_string())
        };
        let two = Rational32::int(2);
        assert_eq!(with(two, 6, 8), Ok(map.meter.clone()));
        assert_eq!(with(two, 6, 0), Err(TempoMapError::NonPositiveMeter.to_string()));
        assert_eq!(with(two, 6, -4), Err(TempoMapError::NonPositiveMeter.to_string()));
        assert_eq!(with(two, 0, 4), Err(TempoMapError::NonPositiveMeter.to_string()));
    }

    #[test]
    fn deserializing_rejects_a_fraction_with_a_zero_denominator() {
        let map = map_in_six_eight();
        // Meter change at the fraction 1/0.
        let meter = vec![((1i32, 0i32), 6i32, 8i32)];
        let bytes = stored(&map, &meter);
        let err = bincode::deserialize::<TempoMap>(&bytes).unwrap_err().to_string();
        assert_eq!(err, "fraction 1/0 has a zero denominator");
    }

    #[test]
    fn a_map_from_anchors_interpolates_between_them_in_common_time() {
        let anchors = [
            QuarterAnchor { quarter: Rational32::ZERO, time: 0.1 },
            QuarterAnchor { quarter: Rational32::ONE, time: 0.6 },
        ];
        let region = TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(2) };
        let map = TempoMap::from_anchors(&anchors, &[region]).unwrap();
        assert_eq!(map.bpm(), 120.0);
        assert_eq!(map.time_at(Rational32::int(4)), 2.099_999_999_999_999_6);
        assert_eq!(map.quarter_at(1.1), 2.0);
        assert_eq!(map.subdivision(), 2);
        assert_eq!(map.meter, [MeterChange::COMMON_TIME]);
    }
}
