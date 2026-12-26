//! Measures files of the golden data: per input, its renders' measurements as delta-coded varints
//! (precision in [`super`]).

use crate::audio_cmp::{BandFrames, F0Frame, Measured};
use notebend_testkit::yin::{cents_to_hz, hz_to_cents};
use std::collections::BTreeMap;

const MAGIC: &[u8] = b"notebend-golden-measures 1\n";

/// Steps of the stored band energies, per dB.
const DB_STEPS: f64 = 32.0;
/// The stored dB scale starts here (no band of float audio is weaker).
const DB_FLOOR: f64 = -400.0;

fn energy_code(e: f64) -> i64 {
    if e > 0.0 { (((10.0 * e.log10()) - DB_FLOOR) * DB_STEPS).round().max(1.0) as i64 } else { 0 }
}

fn energy_of(code: i64) -> f64 {
    if code <= 0 { 0.0 } else { 10f64.powf((code as f64 / DB_STEPS + DB_FLOOR) / 10.0) }
}

fn f0_code(f0: Option<f64>) -> i64 {
    f0.map_or(0, |hz| (hz_to_cents(hz) * 1000.0).round() as i64 + 1)
}

fn f0_of(code: i64) -> Option<f64> {
    (code > 0).then(|| cents_to_hz((code - 1) as f64 / 1000.0))
}

/// Writes varints and strings.
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn uvar(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.buf.push(b);
                return;
            }
            self.buf.push(b | 0x80);
        }
    }
    fn ivar(&mut self, v: i64) {
        self.uvar(((v << 1) ^ (v >> 63)) as u64);
    }
    fn deltas(&mut self, v: impl Iterator<Item = i64>) {
        let mut prev = 0;
        for x in v {
            self.ivar(x - prev);
            prev = x;
        }
    }
    fn str(&mut self, s: &str) {
        self.uvar(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
}

/// Reads what [`Writer`] writes, from `pos` on.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn uvar(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).ok_or("measures: truncated")?;
            self.pos += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("measures: bad varint".into())
    }
    fn usize(&mut self) -> Result<usize, String> {
        usize::try_from(self.uvar()?).map_err(|e| e.to_string())
    }
    fn ivar(&mut self) -> Result<i64, String> {
        let u = self.uvar()?;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }
    fn deltas(&mut self, n: usize) -> Result<Vec<i64>, String> {
        let mut prev = 0;
        (0..n)
            .map(|_| {
                prev += self.ivar()?;
                Ok(prev)
            })
            .collect()
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.usize()?;
        let b = self.buf.get(self.pos..self.pos + n).ok_or("measures: truncated")?;
        self.pos += n;
        String::from_utf8(b.to_vec()).map_err(|e| e.to_string())
    }
}

/// Encodes the measurements of one input's renders (`lufs` is kept in `reference.json`).
pub(super) fn encode(renders: &BTreeMap<String, Measured>) -> Vec<u8> {
    let mut w = Writer { buf: MAGIC.to_vec() };
    w.uvar(renders.len() as u64);
    for (name, m) in renders {
        w.str(name);
        w.uvar(u64::from(m.sr));
        w.uvar(u64::from(m.channels));
        w.uvar(m.frames);
        w.uvar(m.bands.hop as u64);
        w.uvar(m.bands.size as u64);
        let n = m.bands.total.len();
        let nb = m.bands.bands.first().map_or(0, Vec::len);
        w.uvar(n as u64);
        w.uvar(nb as u64);
        w.deltas(m.bands.total.iter().map(|&e| energy_code(e)));
        for b in 0..nb {
            w.deltas(m.bands.bands.iter().map(|f| energy_code(f[b])));
        }
        w.uvar(m.yin.len() as u64);
        w.deltas(m.yin.iter().map(|f| (f.t * 1e5).round() as i64));
        w.deltas(m.yin.iter().map(|f| f0_code(f.f0)));
    }
    w.buf
}

/// Decodes a measures file (`lufs` is filled in from `reference.json`).
pub(super) fn decode(b: &[u8]) -> Result<BTreeMap<String, Measured>, String> {
    let body = b.strip_prefix(MAGIC).ok_or("measures: not a golden measures file")?;
    let mut r = Reader { buf: body, pos: 0 };
    let mut out = BTreeMap::new();
    for _ in 0..r.usize()? {
        let name = r.str()?;
        let sr = u32::try_from(r.uvar()?).map_err(|e| e.to_string())?;
        let channels = u16::try_from(r.uvar()?).map_err(|e| e.to_string())?;
        let frames = r.uvar()?;
        let (hop, size) = (r.usize()?, r.usize()?);
        let (n, nb) = (r.usize()?, r.usize()?);
        let total: Vec<f64> = r.deltas(n)?.into_iter().map(energy_of).collect();
        // Stored band by band; kept frame by frame.
        let by_band: Vec<Vec<i64>> = (0..nb).map(|_| r.deltas(n)).collect::<Result<_, _>>()?;
        let bands: Vec<Vec<f64>> = (0..n).map(|i| by_band.iter().map(|b| energy_of(b[i])).collect()).collect();
        let ny = r.usize()?;
        let t = r.deltas(ny)?;
        let f0 = r.deltas(ny)?;
        let yin = t.into_iter().zip(f0).map(|(t, f)| F0Frame { t: t as f64 / 1e5, f0: f0_of(f) }).collect();
        let m = Measured { sr, channels, frames, lufs: None, bands: BandFrames { hop, size, total, bands }, yin };
        out.insert(name, m);
    }
    if r.pos != body.len() {
        return Err("measures: trailing bytes".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_cmp;
    use notebend_testkit::wav;

    #[test]
    fn measures_round_trip_within_their_precision() {
        let mut rng = notebend_testkit::XorShift64::new(11);
        let sr = 48000;
        let a = wav::Audio {
            sr,
            channels: 2,
            data: (0..2 * 30000).map(|i| (0.3 * rng.signed() * f64::from(i % 7)) as f32).collect(),
        };
        let yin = notebend_testkit::yin::track(&a.mono(), sr);
        let mut m = audio_cmp::measure(&a, &yin);
        m.bands.total[3] = 0.0;
        let mut map = BTreeMap::new();
        map.insert("x".to_string(), m.clone());
        let back = decode(&encode(&map)).unwrap().remove("x").unwrap();
        assert_eq!(
            (back.sr, back.channels, back.frames, back.bands.hop, back.bands.size),
            (m.sr, m.channels, m.frames, m.bands.hop, m.bands.size)
        );
        assert_eq!(back.bands.total[3], 0.0);
        for (x, y) in m.bands.bands.iter().flatten().zip(back.bands.bands.iter().flatten()) {
            assert!((10.0 * (y / x).log10()).abs() <= 0.5 / DB_STEPS + 1e-9, "{x} {y}");
        }
        assert_eq!(back.yin.len(), m.yin.len());
        for (x, y) in m.yin.iter().zip(&back.yin) {
            assert!((x.t - y.t).abs() <= 5e-6 + 1e-12);
            assert_eq!(x.f0.is_some(), y.f0.is_some());
            if let (Some(p), Some(q)) = (x.f0, y.f0) {
                assert!((hz_to_cents(p) - hz_to_cents(q)).abs() <= 0.0005 + 1e-9);
            }
        }
        assert!(decode(b"nope").is_err());
    }

    #[test]
    fn measured_comparisons_agree_with_the_full_ones() {
        // A candidate 0.3 dB louder and detuned: `compare_measured` agrees with `compare` within
        // the golden precision.
        let sr = 48000;
        let tone = |hz: f64, amp: f64| -> wav::Audio {
            let data = (0..sr as usize * 2)
                .flat_map(|i| {
                    let t = i as f64 / f64::from(sr);
                    let v = (amp
                        * (1..=6)
                            .map(|k| (std::f64::consts::TAU * hz * f64::from(k) * t).sin() / f64::from(k))
                            .sum::<f64>()) as f32;
                    [v, v]
                })
                .collect();
            wav::Audio { sr, channels: 2, data }
        };
        let r = tone(220.0, 0.2);
        let c = tone(220.0 * 2f64.powf(2.0 / 1200.0), 0.2 * 10f64.powf(0.3 / 20.0));
        let (yr, yc) = (notebend_testkit::yin::track(&r.mono(), sr), notebend_testkit::yin::track(&c.mono(), sr));
        let mask = [(0.2, 0.9), (1.1, 1.8)];
        let mut map = BTreeMap::new();
        map.insert("r".to_string(), audio_cmp::measure(&r, &yr));
        let mut stored = decode(&encode(&map)).unwrap().remove("r").unwrap();
        stored.lufs = map["r"].lufs;
        for m in [None, Some(&mask[..])] {
            let full = audio_cmp::compare(&r, &c, &yr, &yc, m).unwrap();
            let exact = audio_cmp::compare_measured(&map["r"], &c, &yc, m).unwrap();
            let golden = audio_cmp::compare_measured(&stored, &c, &yc, m).unwrap();
            assert_eq!(
                (exact.lsd_db_mean, exact.lsd_db_p95, exact.lsd_db_max),
                (full.lsd_db_mean, full.lsd_db_p95, full.lsd_db_max)
            );
            assert_eq!((exact.f0_cents, exact.f0_voicing_mismatch), (full.f0_cents, full.f0_voicing_mismatch));
            assert_eq!(
                (exact.loudness_diff_lu, exact.length_diff_frames, exact.covered),
                (full.loudness_diff_lu, full.length_diff_frames, full.covered)
            );
            assert!(
                (golden.lsd_db_mean - full.lsd_db_mean).abs() < 0.01,
                "{} {}",
                golden.lsd_db_mean,
                full.lsd_db_mean
            );
            assert!((golden.lsd_db_p95 - full.lsd_db_p95).abs() < 0.02);
            assert!((golden.f0_cents.p50 - full.f0_cents.p50).abs() < 0.002);
            assert!((golden.f0_cents.p95 - full.f0_cents.p95).abs() < 0.002);
            assert_eq!(golden.f0_voicing_mismatch, full.f0_voicing_mismatch);
            assert!(golden.null.is_none() && golden.lsd_bins_db_mean.is_none());
        }
        assert!(audio_cmp::compare_measured(&stored, &wav::Audio { sr: 44100, ..c.clone() }, &yc, None).is_err());
    }
}
