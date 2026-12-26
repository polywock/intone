//! Timeline documents: a tempo map given as quarter-note anchors and subdivision regions.

use crate::tempo::{ParseRationalError, QuarterAnchor, Rational32, TempoMap, TempoMapError, TempoRegion};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use thiserror::Error;

/// The timeline document version this build reads.
const TIMELINE_SCHEMA_VERSION: u32 = 1;

/// Why a timeline document (or one of its fractions) was rejected.
#[derive(Debug, Error)]
pub(super) enum TimelineError {
    #[error("{0} is not a fraction (\"n/d\" or an integer)")]
    NotAFraction(Value),
    #[error(transparent)]
    Fraction(#[from] ParseRationalError),
    #[error("schema_version {0} is not supported (expected {TIMELINE_SCHEMA_VERSION})")]
    SchemaVersion(u32),
    #[error("missing schema_version")]
    MissingSchemaVersion,
    #[error(transparent)]
    Map(#[from] TempoMapError),
}

/// Where a timeline document came from; a file must state its schema version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TimelineSource {
    /// A `--given-timeline` file: `schema_version` is required.
    File,
    /// An edits file's `macros.given_timeline`, covered by the edits file's version.
    EditsFile,
}

/// A timeline document (`--given-timeline` or `macros.given_timeline`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TimelineFile {
    schema_version: Option<u32>,
    anchors: Vec<TimelineAnchor>,
    #[serde(default)]
    regions: Vec<TimelineRegion>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimelineAnchor {
    #[serde(deserialize_with = "fraction")]
    quarter: Rational32,
    time: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimelineRegion {
    #[serde(deserialize_with = "fraction")]
    start: Rational32,
    #[serde(deserialize_with = "fraction")]
    subdivision: Rational32,
}

/// A fraction given as `"n/d"` text or as an integer.
fn parse_fraction(v: &Value) -> Result<Rational32, TimelineError> {
    match v {
        Value::String(s) => Ok(s.parse()?),
        Value::Number(n) if n.is_i64() || n.is_u64() => Ok(n.to_string().parse()?),
        other => Err(TimelineError::NotAFraction(other.clone())),
    }
}

fn fraction<'de, D: Deserializer<'de>>(d: D) -> Result<Rational32, D::Error> {
    parse_fraction(&Value::deserialize(d)?).map_err(serde::de::Error::custom)
}

/// Checks a timeline document and builds its tempo map.
pub(super) fn given_timeline(f: &TimelineFile, source: TimelineSource) -> Result<TempoMap, TimelineError> {
    match f.schema_version {
        Some(TIMELINE_SCHEMA_VERSION) => {}
        Some(x) => return Err(TimelineError::SchemaVersion(x)),
        None if source == TimelineSource::File => return Err(TimelineError::MissingSchemaVersion),
        None => {}
    }
    let anchors: Vec<QuarterAnchor> =
        f.anchors.iter().map(|a| QuarterAnchor { quarter: a.quarter, time: a.time }).collect();
    let regions: Vec<TempoRegion> =
        f.regions.iter().map(|r| TempoRegion { start: r.start, subdivision: r.subdivision }).collect();
    Ok(TempoMap::from_anchors(&anchors, &regions)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fractions_are_text_or_integers() {
        let f = |v: Value| parse_fraction(&v).map(|q| q.to_string()).map_err(|e| e.to_string());
        assert_eq!(f(json!("17/4")), Ok("17/4".into()));
        assert_eq!(f(json!(-3)), Ok("-3".into()));
        assert_eq!(f(json!(-2_147_483_647)), Ok("-2147483647".into()));
        assert!(f(json!("1/0")).is_err() && f(json!("x")).is_err());
        assert_eq!(f(json!(1.5)), Err("1.5 is not a fraction (\"n/d\" or an integer)".into()));
        assert_eq!(f(json!(true)), Err("true is not a fraction (\"n/d\" or an integer)".into()));
        assert_eq!(
            f(json!(3_000_000_000u64)),
            Err("\"3000000000\": numerator and denominator must lie in -2147483647..=2147483647 (32-bit quarters)"
                .into())
        );
    }

    #[test]
    fn bad_timelines_are_rejected_with_their_reason() {
        let parse = |doc: Value, source: TimelineSource| {
            let f: TimelineFile = serde_json::from_value(doc).unwrap();
            given_timeline(&f, source)
        };
        let two = json!([{"quarter": "0", "time": 0.5}, {"quarter": "1", "time": 1.0}]);
        for (doc, msg) in [
            (json!({"anchors": two}), "missing schema_version"),
            (json!({"schema_version": 2, "anchors": two}), "schema_version 2 is not supported (expected 1)"),
            (
                json!({"schema_version": 1, "anchors": [{"quarter": "0", "time": 0.5}]}),
                "a timeline needs at least two anchors",
            ),
            (
                json!({"schema_version": 1, "anchors": two, "regions": [{"start": "0", "subdivision": "0"}]}),
                "region subdivisions must be positive",
            ),
            (
                json!({"schema_version": 1, "anchors": two, "regions": [{"start": "0", "subdivision": "-1/2"}]}),
                "region subdivisions must be positive",
            ),
        ] {
            assert_eq!(parse(doc, TimelineSource::File).unwrap_err().to_string(), msg);
        }
        assert!(parse(json!({"anchors": two}), TimelineSource::EditsFile).is_ok());
    }
}
