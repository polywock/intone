//! Pass/fail limits (`eval/thresholds.toml`), read by a parser for the TOML subset it uses:
//! `[section]` headers, `key = number` lines and `#` comments. Anything else is an error.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// The side of its limit a checked value must stay on, written `<=` or `>=` in the reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Op {
    /// At most the limit.
    #[serde(rename = "<=")]
    AtMost,
    /// At least the limit.
    #[serde(rename = ">=")]
    AtLeast,
}

impl Op {
    /// Whether `value` is within `limit`.
    pub(crate) fn within(self, value: f64, limit: f64) -> bool {
        match self {
            Op::AtMost => value <= limit,
            Op::AtLeast => value >= limit,
        }
    }

    /// Whether `value` is strictly past `limit`, on the bad side.
    pub(crate) fn beyond(self, value: f64, limit: f64) -> bool {
        match self {
            Op::AtMost => value > limit,
            Op::AtLeast => value < limit,
        }
    }

    /// The worse of two values: the larger for `<=`, the smaller for `>=`.
    pub(crate) fn worse(self, a: f64, b: f64) -> f64 {
        match self {
            Op::AtMost => a.max(b),
            Op::AtLeast => a.min(b),
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Op::AtMost => "<=",
            Op::AtLeast => ">=",
        })
    }
}

/// Parsed `section.key → value` pairs.
#[derive(Clone, Debug, Default)]
struct Table(BTreeMap<String, f64>);

impl Table {
    /// Parses the TOML subset of the module docs.
    pub(crate) fn parse(text: &str) -> Result<Table, String> {
        let mut map = BTreeMap::new();
        let mut section = String::new();
        for (no, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let err = |m: &str| format!("thresholds line {}: {m}: {raw}", no + 1);
            if let Some(rest) = line.strip_prefix('[') {
                let name = rest.strip_suffix(']').ok_or_else(|| err("unclosed section header"))?.trim();
                if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return Err(err("bad section name"));
                }
                section = name.to_string();
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| err("expected key = value"))?;
            let (k, v) = (k.trim(), v.trim());
            if section.is_empty() {
                return Err(err("key outside a section"));
            }
            if k.is_empty() || !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(err("bad key"));
            }
            let value = v.replace('_', "").parse::<f64>().map_err(|_| err("value is not a number"))?;
            if map.insert(format!("{section}.{k}"), value).is_some() {
                return Err(err("duplicate key"));
            }
        }
        Ok(Table(map))
    }

    /// Reads and parses `path`.
    pub(crate) fn read(path: &Path) -> Result<Table, String> {
        Table::parse(&notebend_testkit::fsx::read_to_string(path)?).map_err(notebend_testkit::fsx::at(path))
    }

    fn take(&self, used: &mut Vec<String>, key: &str) -> Result<f64, String> {
        used.push(key.to_string());
        self.0.get(key).copied().ok_or_else(|| format!("thresholds: missing {key}"))
    }
}

/// Generates [`Thresholds`] with one field per `section.key`, all required.
macro_rules! thresholds {
    ($($section:ident { $($key:ident),* $(,)? })*) => {
        /// Every limit of the thresholds file.
        #[derive(Clone, Debug, serde::Serialize)]
        pub(crate) struct Thresholds {
            $($(
                pub(crate) $key: f64,
            )*)*
        }

        impl Thresholds {
            /// The limits of `t`; every key must be present and none may be unknown.
            fn from_table(t: &Table) -> Result<Thresholds, String> {
                let mut used = Vec::new();
                let th = Thresholds {
                    $($(
                        $key: t.take(&mut used, concat!(stringify!($section), ".", stringify!($key)))?,
                    )*)*
                };
                if let Some(k) = t.0.keys().find(|k| !used.contains(k)) {
                    return Err(format!("thresholds: unknown key {k}"));
                }
                Ok(th)
            }

            /// The `section.key` name of every field, in order.
            #[cfg(test)]
            pub(crate) fn keys() -> Vec<&'static str> {
                vec![$($(concat!(stringify!($section), ".", stringify!($key)),)*)*]
            }
        }
    };
}

thresholds! {
    detection {
        flip_onset_ms, flip_offset_ms, flip_pitch_cents, flip_sibilant_ms, flip_anchor_ms,
        onset_ms_p95, offset_ms_p95, pitch_cents_p95, onset_ms_p50, pitch_cents_p50,
        flips_per_clip, flips_per_clip_fraction, flips_total_fraction,
        coverage_min_pooled, coverage_min_per_clip,
    }
    context {
        tuning_cents_max, bpm_ratio_max_deviation, beat_ms_p95, key_mismatches_max,
    }
    render {
        null_db_max, null_window_db_max, lsd_db_mean_max, lsd_db_p95_max, lsd_db_mean_pooled_p50,
        lsd_db_mean_pooled_p95, lsd_db_p95_pooled_p50, f0_cents_p50_max, f0_cents_p50_pooled_p50,
        f0_cents_p95_max, f0_cents_p95_pooled_p50, f0_cents_p95_pooled_p95,
        f0_voicing_mismatch_max, f0_voicing_mismatch_pooled_p95, loudness_lu_max, length_frames_max,
        attribution_guard_ms,
    }
    intent {
        pitch_median_cents_max, pitch_notes_within_min, preserve_median_cents_max, vibrato_ratio_max,
        vibrato_min_cents, drift_ratio_max, drift_min_cents, center_median_cents_max, quantize_ratio_max, quantize_after_max,
        leveling_ratio_max, leveling_min_spread_db, min_voiced_s, worse_than_reference_eps,
    }
    truth {
        note_f_drop_max, note_f_drop_max_per_scenario, pitch_p95_increase_max, sibilant_iou_drop_max,
        tuning_increase_max, onset_tolerance_ms, pitch_tolerance_cents,
    }
    noise_floor {
        margin_scale, margin_add,
    }
}

/// Limits of an unedited render's null test: `null_db_max` and `null_window_db_max`, dB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NullLimits {
    /// Over the file.
    pub db: f64,
    /// Over the worst 100 ms window.
    pub window_db: f64,
}

impl NullLimits {
    /// The limits of the committed thresholds file.
    ///
    /// # Errors
    /// When the thresholds file can't be read or parsed.
    pub fn read() -> Result<NullLimits, String> {
        let th = Thresholds::committed()?;
        Ok(NullLimits { db: th.null_db_max, window_db: th.null_window_db_max })
    }

    /// Whether null test `n` is within the limits.
    #[must_use]
    pub fn pass(&self, n: &crate::Null) -> bool {
        n.db <= self.db && n.window_db <= self.window_db
    }
}

/// The path of the committed thresholds file.
pub(crate) fn default_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("thresholds.toml")
}

impl Thresholds {
    /// Reads `path`.
    pub(crate) fn read(path: &Path) -> Result<Thresholds, String> {
        Thresholds::from_table(&Table::read(path)?)
    }

    /// The limits of the committed file ([`default_path`]).
    pub(crate) fn committed() -> Result<Thresholds, String> {
        Thresholds::read(&default_path())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_subset() {
        let t = Table::parse("# top\n[a]\nx = 1.5 # c\ny=2\n\n[b_2]\nz = -2_000\n").unwrap();
        assert_eq!(t.0.get("a.x"), Some(&1.5));
        assert_eq!(t.0.get("a.y"), Some(&2.0));
        assert_eq!(t.0.get("b_2.z"), Some(&-2000.0));
        assert!(Table::parse("[a]\nx = true").is_err());
        assert!(Table::parse("x = 1").is_err());
        assert!(Table::parse("[a]\nx = 's'").is_err());
        assert!(Table::parse("[a]\nx = 1\nx = 2").is_err());
        assert!(Table::parse("[a\nx = 1").is_err());
    }

    #[test]
    fn the_shipped_file_is_complete() {
        let path = default_path();
        let t = Table::read(&path).unwrap();
        Thresholds::from_table(&t).unwrap();
        // Every key has a rationale comment above it.
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for key in Thresholds::keys() {
            let name = key.split('.').nth(1).unwrap();
            let i = lines.iter().position(|l| l.trim_start().starts_with(&format!("{name} ="))).unwrap();
            assert!(i > 0 && lines[i - 1].trim_start().starts_with('#'), "{key} has no comment above it");
        }
    }
}
