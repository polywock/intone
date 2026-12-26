//! Shared by `tempo-consistency` and `notes-consistency`: copies of a recording whose detection
//! follows from the original's, their time mappings, and where they and their notes live.

use crate::run::Layout;
use notebend_testkit::wav::Audio;
use std::collections::BTreeSet;
use std::path::Path;

/// The unchanged audio's name among an input's files.
pub(crate) const ORIGINAL: &str = "original";
/// The speed variation's name.
pub(crate) const SPEED: &str = "speed";

/// A length of `--shifts`, `--noise-leads` or `--trims`, seconds: positive and finite.
pub(crate) fn parse_seconds(s: &str) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(x) if x.is_finite() && x > 0.0 => Ok(x),
        _ => Err(format!("{s:?}: a length is a positive number of seconds")),
    }
}

/// Variations `<kind>-<s>s` of `lengths` (`shift-0.25s`, `shift-1s`) as (name, seconds); an error
/// on a repeated name.
pub(crate) fn named_lengths(kind: &str, lengths: &[f64]) -> Result<Vec<(String, f64)>, String> {
    let named: Vec<(String, f64)> = lengths.iter().map(|&s| (format!("{kind}-{s}s"), s)).collect();
    let names: BTreeSet<&str> = named.iter().map(|(n, _)| n.as_str()).collect();
    if names.len() < named.len() {
        return Err(format!("{kind} lengths {lengths:?}: each may be given once"));
    }
    Ok(named)
}

/// The rate to declare samples of rate `sr` at to change their speed: 48 kHz for 44.1 kHz and
/// the reverse, or the same 160:147 ratio for any rate that is a whole multiple.
pub(crate) fn respeeded_rate(sr: u32) -> Option<u32> {
    if sr.is_multiple_of(147) {
        Some(sr / 147 * 160)
    } else if sr.is_multiple_of(160) {
        Some(sr / 160 * 147)
    } else {
        None
    }
}

/// A copy of a recording whose detection follows from the original's.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Variation {
    pub(crate) name: String,
    /// How many times faster than the original it plays.
    pub(crate) speed: f64,
    /// Original's first sample in this copy, s (negative when cut from the start).
    pub(crate) shift_s: f64,
}

impl Variation {
    /// The time in this copy of time `t` of the original.
    pub(crate) fn time_of(&self, t: f64) -> f64 {
        t / self.speed + self.shift_s
    }

    /// The time in the original of time `t` of this copy.
    pub(crate) fn original_time(&self, t: f64) -> f64 {
        (t - self.shift_s) * self.speed
    }
}

/// The speed variation of `a`: the same samples at [`respeeded_rate`], when the rate has one.
pub(crate) fn speed_variation(a: &Audio) -> Option<(Variation, Audio)> {
    respeeded_rate(a.sr).map(|sr| {
        let v = Variation { name: SPEED.to_string(), speed: f64::from(sr) / f64::from(a.sr), shift_s: 0.0 };
        (v, Audio { sr, ..a.clone() })
    })
}

/// `a` with `lead_s` seconds (whole frames) before its first sample, each sample from `lead`
/// (called once per sample): the variation named `name`.
pub(crate) fn led(a: &Audio, name: &str, lead_s: f64, mut lead: impl FnMut() -> f32) -> (Variation, Audio) {
    let frames = (lead_s * f64::from(a.sr)).round() as usize;
    let mut data: Vec<f32> = (0..frames * usize::from(a.channels.max(1))).map(|_| lead()).collect();
    data.extend_from_slice(&a.data);
    let v = Variation { name: name.to_string(), speed: 1.0, shift_s: frames as f64 / f64::from(a.sr) };
    (v, Audio { data, ..a.clone() })
}

/// Where build `label` keeps the notes documents of file `name`, under `out`.
pub(crate) fn notes_layout(out: &Path, label: &str, name: &str) -> Layout {
    Layout::new(&out.join(label).join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_are_named_by_kind_once_each() {
        let shifts = named_lengths("trim", &[0.07, 0.25, 1.0]).unwrap();
        let names: Vec<&str> = shifts.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["trim-0.07s", "trim-0.25s", "trim-1s"]);
        assert!(named_lengths("trim", &[0.5, 0.25, 0.5]).is_err());
        assert_eq!((parse_seconds("0.13"), parse_seconds(" 2 ")), (Ok(0.13), Ok(2.0)));
        for bad in ["0", "-1", "", "x", "inf", "NaN"] {
            assert!(parse_seconds(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_lead_is_a_whole_number_of_frames_of_every_channel() {
        let a = Audio { sr: 1000, channels: 2, data: vec![0.5; 20] };
        let mut k = 0.0;
        let (v, led) = led(&a, "noise-lead-0.0034s", 0.0034, || {
            k += 1.0;
            k
        });
        assert_eq!((v.speed, v.shift_s, led.frames()), (1.0, 0.003, 13));
        assert_eq!(led.data[..6], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(led.data[6..], a.data);
        assert!((v.time_of(1.0) - 1.003).abs() < 1e-12 && (v.original_time(1.003) - 1.0).abs() < 1e-12);
    }
}
