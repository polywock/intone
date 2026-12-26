//! Render vs reference metrics for one input and edit set. A `mask` (time spans, seconds)
//! restricts them to part of the file (see `compare`).
//!
//! * **Null residual**: `10·log10(Σ(c − r)² / Σ r²)` over the common length, dB re the
//!   reference;
//!   also the worst 100 ms window (50 ms hop), against the reference's mean power.
//! * **Log-spectral distance**: channel average, Hann STFT of 2048 samples at 48 kHz (about 43 ms,
//!   75 % overlap), 1/3-octave bands from 80 Hz to 16 kHz; per frame RMS of the dB difference,
//!   floored 60 dB below the strongest band. Mean, p95 and max over frames. The per-bin
//!   distance is a diagnostic: it reacts to inter-harmonic valleys.
//! * **f0 difference**: YIN tracks of the channel averages, in cents, on frames voiced in both;
//!   plus the fraction voiced in only one.
//! * **Loudness** difference ([`crate::loudness`]), LU; **length** difference, frames.

use crate::loudness::integrated_lufs;
use crate::stats::{SILENCE_DB, Summary, db10, mean, percentile};
use notebend_testkit::fft::{Fft, hann};
use notebend_testkit::wav::Audio;
use notebend_testkit::yin::{YinFrame, hz_to_cents};
use serde::{Deserialize, Serialize};

/// Render-vs-reference metrics of one file.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct RenderCmp {
    pub(crate) length_diff_frames: i64,
    /// Null residual; `None` without the reference's samples ([`compare_measured`]).
    #[serde(flatten)]
    pub(crate) null: Option<NullResidual>,
    /// Band-level log-spectral distance, dB: mean, 95th percentile and max over frames.
    pub(crate) lsd_db_mean: f64,
    pub(crate) lsd_db_p95: f64,
    pub(crate) lsd_db_max: f64,
    /// Per-bin log-spectral distance, dB: a diagnostic, sensitive to phase drift between partials.
    pub(crate) lsd_bins_db_mean: Option<f64>,
    /// |f0 difference| on frames voiced in both, cents.
    pub(crate) f0_cents: Summary,
    /// Frames voiced in only one file, as a fraction of those voiced in either.
    pub(crate) f0_voicing_mismatch: f64,
    /// |Integrated loudness difference|, LU (0 below the gate).
    pub(crate) loudness_diff_lu: f64,
    /// Fraction of the file covered by the metrics (1 without a mask).
    pub(crate) covered: f64,
}

/// [`Null`] without the length, which [`RenderCmp`] has of its own. Serialized as `null_db`,
/// `null_window_db` and `null_window_at_s` in `report.json`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct NullResidual {
    #[serde(rename = "null_db")]
    pub(crate) db: f64,
    #[serde(rename = "null_window_db")]
    pub(crate) window_db: f64,
    #[serde(rename = "null_window_at_s")]
    pub(crate) window_at_s: f64,
}

impl From<Null> for NullResidual {
    fn from(n: Null) -> NullResidual {
        NullResidual { db: n.db, window_db: n.window_db, window_at_s: n.window_at_s }
    }
}

impl RenderCmp {
    fn set_lsd(&mut self, d: FrameDistances) {
        (self.lsd_db_mean, self.lsd_db_p95, self.lsd_db_max) = (d.mean, d.p95, d.max);
    }
}

/// Whether `t` lies in one of the sorted, disjoint `spans`.
fn inside(spans: &[(f64, f64)], t: f64) -> bool {
    let i = spans.partition_point(|s| s.1 <= t);
    i < spans.len() && spans[i].0 <= t
}

/// Whether `[a, b)` lies wholly inside one span.
fn inside_span(spans: &[(f64, f64)], a: f64, b: f64) -> bool {
    let i = spans.partition_point(|s| s.1 <= a);
    i < spans.len() && spans[i].0 <= a && b <= spans[i].1
}

/// A null test of a candidate against a reference.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Null {
    /// Candidate frames minus reference frames.
    pub length_diff_frames: i64,
    /// Residual over the common length, dB re the reference (-300 when there is none).
    pub db: f64,
    /// Residual of the worst 100 ms window, dB re the reference's mean power.
    pub window_db: f64,
    /// Start of the worst window, seconds.
    pub window_at_s: f64,
}

/// Whole-file null test of `c` against `r` (same rate and channels).
///
/// # Errors
/// When `c` differs from `r` in rate or channels.
pub fn null(r: &Audio, c: &Audio) -> Result<Null, String> {
    same_format((r.sr, r.channels), c)?;
    Ok(residual(r, c, None).0)
}

/// Errors unless `c` has the rate and channels of the reference.
fn same_format((sr, channels): (u32, u16), c: &Audio) -> Result<(), String> {
    if sr != c.sr || channels != c.channels {
        return Err(format!("format differs: {sr} Hz × {channels} vs {} Hz × {}", c.sr, c.channels));
    }
    Ok(())
}

/// Null test of `c` against `r` inside `mask`, and the fraction of the common length it covers.
fn residual(r: &Audio, c: &Audio, mask: Option<&[(f64, f64)]>) -> (Null, f64) {
    let ch = usize::from(r.channels);
    let sr = f64::from(r.sr);
    let n = r.frames().min(c.frames());
    let in_mask = |i: usize| mask.is_none_or(|m| inside(m, i as f64 / sr));
    let (mut er, mut ed, mut counted) = (0.0f64, 0.0f64, 0usize);
    let mut frame_res = vec![0.0f64; n];
    for i in 0..n {
        let (mut fr, mut fd) = (0.0, 0.0);
        for k in 0..ch {
            let (a, b) = (f64::from(r.data[i * ch + k]), f64::from(c.data[i * ch + k]));
            fr += a * a;
            fd += (b - a) * (b - a);
        }
        frame_res[i] = fd;
        if in_mask(i) {
            er += fr;
            ed += fd;
            counted += 1;
        }
    }
    let mut null = Null {
        length_diff_frames: c.frames() as i64 - r.frames() as i64,
        db: if ed == 0.0 { SILENCE_DB } else { db10(ed / er.max(1e-30)) },
        window_db: SILENCE_DB,
        window_at_s: 0.0,
    };
    let mean_ref = if counted > 0 { er / counted as f64 } else { 0.0 };
    let win = (0.1 * sr).round() as usize;
    let hop = win / 2;
    if n >= win && hop > 0 {
        let mut i = 0;
        while i + win <= n {
            let ok = mask.is_none_or(|m| inside_span(m, i as f64 / sr, (i + win) as f64 / sr));
            if ok {
                let d = frame_res[i..i + win].iter().fold(0.0, |a, b| a + b);
                let v = if d == 0.0 { SILENCE_DB } else { db10(d / (mean_ref.max(1e-30) * win as f64)) };
                if v > null.window_db {
                    null.window_db = v;
                    null.window_at_s = i as f64 / sr;
                }
            }
            i += hop;
        }
    }
    (null, if n > 0 { counted as f64 / n as f64 } else { 0.0 })
}

/// Compares candidate `c` with reference `r`, given their YIN tracks.
pub(crate) fn compare(
    r: &Audio,
    c: &Audio,
    yr: &[YinFrame],
    yc: &[YinFrame],
    mask: Option<&[(f64, f64)]>,
) -> Result<RenderCmp, String> {
    same_format((r.sr, r.channels), c)?;
    let ch = usize::from(r.channels);
    let (null, covered) = residual(r, c, mask);
    let mut out = RenderCmp {
        length_diff_frames: null.length_diff_frames,
        null: Some(null.into()),
        lsd_bins_db_mean: Some(0.0),
        covered,
        ..RenderCmp::default()
    };
    // Identical inside the mask: nothing spectral or loudness-wise to measure.
    if null.db > SILENCE_DB {
        let d = lsd(&r.mono(), &c.mono(), r.sr, mask);
        out.set_lsd(d.bands);
        out.lsd_bins_db_mean = Some(d.bins_mean);
        let l = |a: &Audio| integrated_lufs(&a.data, ch, a.sr);
        if mask.is_none()
            && let (Some(a), Some(b)) = (l(r), l(c))
        {
            out.loudness_diff_lu = (b - a).abs();
        }
    }
    let (f0, mismatch) = f0_diff(&f0_frames(yr), &f0_frames(yc), mask);
    out.f0_cents = f0;
    out.f0_voicing_mismatch = mismatch;
    Ok(out)
}

/// The f0 fields of a YIN frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct F0Frame {
    /// Seconds.
    pub(crate) t: f64,
    /// Hz, if voiced.
    pub(crate) f0: Option<f64>,
}

/// [`F0Frame`]s of YIN track `y`.
fn f0_frames(y: &[YinFrame]) -> Vec<F0Frame> {
    y.iter().map(|f| F0Frame { t: f.t, f0: f.f0 }).collect()
}

/// f0 difference of two tracks with the same frame times: `|Δ cents|` on frames voiced in both,
/// and the fraction voiced in only one.
fn f0_diff(a: &[F0Frame], b: &[F0Frame], mask: Option<&[(f64, f64)]>) -> (Summary, f64) {
    let (mut d, mut either, mut one) = (Vec::new(), 0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        if mask.is_some_and(|m| !inside(m, x.t)) {
            continue;
        }
        match (x.f0, y.f0) {
            (Some(p), Some(q)) => {
                either += 1;
                d.push((hz_to_cents(q) - hz_to_cents(p)).abs());
            }
            (None, None) => {}
            _ => {
                either += 1;
                one += 1;
            }
        }
    }
    (Summary::of(&d), if either > 0 { one as f64 / either as f64 } else { 0.0 })
}

/// Per-frame distances of a file, dB.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FrameDistances {
    pub(crate) mean: f64,
    pub(crate) p95: f64,
    pub(crate) max: f64,
}

impl FrameDistances {
    /// Distribution of `db`; zeros when empty.
    fn of(db: &[f64]) -> FrameDistances {
        FrameDistances {
            mean: mean(db).unwrap_or(0.0),
            p95: percentile(db, 95.0).unwrap_or(0.0),
            max: db.iter().copied().fold(0.0, f64::max),
        }
    }
}

/// Log-spectral distances of mono signals `r` and `c`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Lsd {
    pub(crate) bands: FrameDistances,
    /// Bin-level mean over frames, dB.
    pub(crate) bins_mean: f64,
}

/// Edges (Hz) of 1/3-octave bands from 80 Hz up to `top`.
fn third_octave_edges(top: f64) -> Vec<f64> {
    let mut e = vec![80.0f64];
    while let Some(&last) = e.last() {
        let next = last * 2f64.powf(1.0 / 3.0);
        if next > top {
            break;
        }
        e.push(next);
    }
    e
}

/// Distance of two power spectra (bins or bands): RMS of the dB difference, floored 60 dB below
/// the strongest element.
fn frame_distance(a: &[f64], b: &[f64]) -> f64 {
    let floor = a.iter().chain(b).fold(0.0f64, |m, &v| m.max(v)) * 1e-6;
    let s = a.iter().zip(b).fold(0.0, |acc, (&x, &y)| {
        let l = 10.0 * ((y + floor) / (x + floor)).log10();
        acc + l * l
    });
    (s / a.len().max(1) as f64).sqrt()
}

/// Hann-windowed STFT of about 40 ms (a power of two, at least 256 samples), hop a quarter frame.
struct Stft {
    size: usize,
    hop: usize,
    fft: Fft,
    window: Vec<f64>,
    /// Each 1/3-octave band's bins, `lo..hi` (at least one).
    bands: Vec<(usize, usize)>,
}

impl Stft {
    fn new(sr: u32) -> Stft {
        let size = ((f64::from(sr) * 0.04).round() as usize).next_power_of_two().max(256);
        let bins = size / 2 + 1;
        let hz_per_bin = f64::from(sr) / size as f64;
        let edges = third_octave_edges((0.5 * f64::from(sr)).min(16000.0));
        let bands = edges
            .windows(2)
            .map(|e| {
                let lo = (e[0] / hz_per_bin).round() as usize;
                let hi = ((e[1] / hz_per_bin).round() as usize).max(lo + 1).min(bins);
                (lo.min(bins - 1), hi)
            })
            .collect();
        Stft { size, hop: size / 4, fft: Fft::new(size), window: hann(size), bands }
    }

    /// Power spectrum (bins 0 to `size / 2`) of the frame of `x` starting at sample `at`.
    fn power(&self, x: &[f32], at: usize) -> Vec<f64> {
        let mut re: Vec<f64> = (0..self.size).map(|j| f64::from(x[at + j]) * self.window[j]).collect();
        let mut im = vec![0.0; self.size];
        self.fft.forward(&mut re, &mut im);
        (0..=self.size / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
    }

    /// Energy of each band of `p`.
    fn band_energies(&self, p: &[f64]) -> Vec<f64> {
        self.bands.iter().map(|&(lo, hi)| p[lo..hi].iter().fold(0.0, |a, b| a + b)).collect()
    }
}

/// Log-spectral distances of mono signals `r` and `c`.
pub(crate) fn lsd(r: &[f32], c: &[f32], sr: u32, mask: Option<&[(f64, f64)]>) -> Lsd {
    let stft = Stft::new(sr);
    let (size, hop) = (stft.size, stft.hop);
    let n = r.len().min(c.len());
    if n < size {
        return Lsd::default();
    }
    let starts: Vec<usize> = (0..=(n - size) / hop)
        .map(|i| i * hop)
        .filter(|&s| mask.is_none_or(|m| inside_span(m, s as f64 / f64::from(sr), (s + size) as f64 / f64::from(sr))))
        .collect();
    let specs: Vec<(Vec<f64>, Vec<f64>)> = starts.iter().map(|&s| (stft.power(r, s), stft.power(c, s))).collect();
    let energy = |p: &[f64]| p.iter().fold(0.0, |a, b| a + b);
    let max_frame = specs.iter().map(|(a, b)| energy(a).max(energy(b))).fold(0.0, f64::max);
    if max_frame <= 0.0 {
        return Lsd::default();
    }
    let active: Vec<&(Vec<f64>, Vec<f64>)> =
        specs.iter().filter(|(a, b)| energy(a).max(energy(b)) >= max_frame * 1e-6).collect();
    let db: Vec<f64> =
        active.iter().map(|(a, b)| frame_distance(&stft.band_energies(a), &stft.band_energies(b))).collect();
    let dbin: Vec<f64> = active.iter().map(|(a, b)| frame_distance(a, b)).collect();
    Lsd { bands: FrameDistances::of(&db), bins_mean: mean(&dbin).unwrap_or(0.0) }
}

/// What [`lsd`]'s band distance needs of one file: per STFT frame, the total and per-band energy.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct BandFrames {
    /// Frame hop, samples (frame `i` starts at `i · hop`).
    pub(crate) hop: usize,
    pub(crate) size: usize,
    pub(crate) total: Vec<f64>,
    pub(crate) bands: Vec<Vec<f64>>,
}

/// [`BandFrames`] of mono signal `x` at rate `sr`.
fn band_frames(x: &[f32], sr: u32) -> BandFrames {
    let stft = Stft::new(sr);
    let (size, hop) = (stft.size, stft.hop);
    let mut out = BandFrames { hop, size, ..BandFrames::default() };
    if x.len() < size {
        return out;
    }
    for i in 0..=(x.len() - size) / hop {
        let p = stft.power(x, i * hop);
        out.total.push(p.iter().fold(0.0, |a, b| a + b));
        out.bands.push(stft.band_energies(&p));
    }
    out
}

/// Band-level distance of [`lsd`] from two [`BandFrames`]: the same frames, gate and floor, so on
/// exact band energies it equals `lsd(r, c, sr, mask).bands`.
fn lsd_bands(r: &BandFrames, c: &BandFrames, sr: u32, mask: Option<&[(f64, f64)]>) -> FrameDistances {
    let n = r.total.len().min(c.total.len());
    let sr = f64::from(sr);
    let frames: Vec<usize> = (0..n)
        .filter(|&i| {
            let s = i * r.hop;
            mask.is_none_or(|m| inside_span(m, s as f64 / sr, (s + r.size) as f64 / sr))
        })
        .collect();
    let max_frame = frames.iter().map(|&i| r.total[i].max(c.total[i])).fold(0.0, f64::max);
    if max_frame <= 0.0 {
        return FrameDistances::default();
    }
    let db: Vec<f64> = frames
        .iter()
        .filter(|&&i| r.total[i].max(c.total[i]) >= max_frame * 1e-6)
        .map(|&i| frame_distance(&r.bands[i], &c.bands[i]))
        .collect();
    FrameDistances::of(&db)
}

/// What [`compare`] needs of a reference whose audio is not at hand. Everything except the null
/// residual and the bin-level LSD can be measured against it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Measured {
    pub(crate) sr: u32,
    pub(crate) channels: u16,
    pub(crate) frames: u64,
    /// Integrated loudness, LUFS (`None` below the gate).
    pub(crate) lufs: Option<f64>,
    pub(crate) bands: BandFrames,
    pub(crate) yin: Vec<F0Frame>,
}

/// [`Measured`] of `a`, with YIN track `yin`.
pub(crate) fn measure(a: &Audio, yin: &[YinFrame]) -> Measured {
    Measured {
        sr: a.sr,
        channels: a.channels,
        frames: a.frames() as u64,
        lufs: integrated_lufs(&a.data, usize::from(a.channels), a.sr),
        bands: band_frames(&a.mono(), a.sr),
        yin: f0_frames(yin),
    }
}

/// [`compare`] of candidate `c` (YIN track `yc`) against measurements `r`. Without the reference's
/// samples the null residual and bin-level LSD are `None`.
pub(crate) fn compare_measured(
    r: &Measured,
    c: &Audio,
    yc: &[YinFrame],
    mask: Option<&[(f64, f64)]>,
) -> Result<RenderCmp, String> {
    same_format((r.sr, r.channels), c)?;
    let sr = f64::from(r.sr);
    let n = (r.frames as usize).min(c.frames());
    let counted = (0..n).filter(|&i| mask.is_none_or(|m| inside(m, i as f64 / sr))).count();
    let mut out = RenderCmp {
        length_diff_frames: c.frames() as i64 - r.frames as i64,
        covered: if n > 0 { counted as f64 / n as f64 } else { 0.0 },
        ..RenderCmp::default()
    };
    out.set_lsd(lsd_bands(&r.bands, &band_frames(&c.mono(), c.sr), c.sr, mask));
    if mask.is_none()
        && let (Some(a), Some(b)) = (r.lufs, integrated_lufs(&c.data, usize::from(c.channels), c.sr))
    {
        out.loudness_diff_lu = (b - a).abs();
    }
    let (f0, mismatch) = f0_diff(&r.yin, &f0_frames(yc), mask);
    out.f0_cents = f0;
    out.f0_voicing_mismatch = mismatch;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::yin::track;

    fn sine(sr: u32, hz: f64, amp: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| (amp * (2.0 * std::f64::consts::PI * hz * i as f64 / f64::from(sr)).sin()) as f32).collect()
    }

    #[test]
    fn identical_files_null_completely() {
        let a = Audio { sr: 48000, channels: 1, data: sine(48000, 220.0, 0.3, 48000) };
        let y = track(&a.data, a.sr);
        let m = compare(&a, &a, &y, &y, None).unwrap();
        let null = m.null.unwrap();
        assert_eq!((null.db, null.window_db, m.lsd_db_mean, m.length_diff_frames), (SILENCE_DB, SILENCE_DB, 0.0, 0));
        assert_eq!(m.f0_cents.max, 0.0);
    }

    #[test]
    fn a_small_gain_change_gives_the_expected_residual() {
        let sr = 48000;
        // Noise, so every bin is well above the LSD floor.
        let mut rng = notebend_testkit::XorShift64::new(3);
        let a = Audio { sr, channels: 2, data: (0..96000).map(|_| (0.2 * rng.signed()) as f32).collect() };
        // -40 dB: c = 1.01 r.
        let b = Audio { sr, channels: 2, data: a.data.iter().map(|x| x * 1.01).collect() };
        let m = compare(&a, &b, &[], &[], None).unwrap();
        let null = m.null.unwrap();
        assert!((null.db + 40.0).abs() < 0.01, "{null:?}");
        assert!((null.window_db + 40.0).abs() < 0.2, "{null:?}");
        // 20·log10(1.01) = 0.0864 dB in every bin.
        assert!((m.lsd_db_mean - 0.0864).abs() < 0.002, "{}", m.lsd_db_mean);
        assert!((m.loudness_diff_lu - 0.0864).abs() < 0.002, "{}", m.loudness_diff_lu);
        let s = Audio { sr, channels: 1, data: sine(sr, 220.0, 0.3, 48000) };
        let t = Audio { sr, channels: 1, data: s.data.iter().map(|x| x * 1.01).collect() };
        let m = compare(&s, &t, &track(&s.data, sr), &track(&t.data, sr), None).unwrap();
        assert!(m.f0_cents.max < 0.01 && m.f0_voicing_mismatch == 0.0, "{m:?}");
    }

    #[test]
    fn a_pitch_change_shows_in_the_f0_track_and_a_mask_hides_it() {
        let sr = 44100;
        let n = 44100;
        let a = Audio { sr, channels: 1, data: sine(sr, 220.0, 0.3, n) };
        // The second half is 10 cents sharp.
        let hz2 = 220.0 * 2f64.powf(10.0 / 1200.0);
        let mut data = sine(sr, 220.0, 0.3, n / 2);
        let mut phase = 2.0 * std::f64::consts::PI * 220.0 * (n / 2) as f64 / f64::from(sr);
        for _ in n / 2..n {
            data.push((0.3 * phase.sin()) as f32);
            phase += 2.0 * std::f64::consts::PI * hz2 / f64::from(sr);
        }
        let b = Audio { sr, channels: 1, data };
        let (ya, yb) = (track(&a.data, sr), track(&b.data, sr));
        let m = compare(&a, &b, &ya, &yb, None).unwrap();
        assert!((m.f0_cents.max - 10.0).abs() < 0.5 && m.f0_cents.p50 < 10.5, "{:?}", m.f0_cents);
        assert!(m.null.unwrap().db > -10.0);
        let mask = [(0.0, 0.45)];
        let m = compare(&a, &b, &ya, &yb, Some(&mask)).unwrap();
        assert!(m.null.unwrap().db < -100.0 && m.f0_cents.max < 0.01, "{m:?}");
        assert!((m.covered - 0.45).abs() < 0.01);
    }

    #[test]
    fn a_one_sample_shift_fails_the_null_test_alone() {
        let sr = 44100;
        let a = Audio { sr, channels: 1, data: sine(sr, 220.0, 0.3, 44100) };
        let mut data = vec![0.0];
        data.extend_from_slice(&a.data);
        let shifted = Audio { sr, channels: 1, data };
        let n = null(&a, &shifted).unwrap();
        let m = compare(&a, &shifted, &[], &[], None).unwrap();
        let r = m.null.unwrap();
        assert_eq!((n.db, n.window_db, n.window_at_s, n.length_diff_frames), (r.db, r.window_db, r.window_at_s, 1));
        // 220 Hz moved by 1/44100 s: residual 2·sin(π·220/44100), about -30 dB.
        assert!((n.db + 30.1).abs() < 0.2, "{n:?}");
        assert_eq!(null(&a, &a).unwrap().db, SILENCE_DB);
        assert!(null(&a, &Audio { sr: 48000, ..a.clone() }).is_err());
    }

    #[test]
    fn lengths_and_formats_are_checked() {
        let a = Audio { sr: 48000, channels: 1, data: sine(48000, 220.0, 0.3, 9600) };
        let b = Audio { sr: 48000, channels: 1, data: sine(48000, 220.0, 0.3, 9700) };
        let m = compare(&a, &b, &[], &[], None).unwrap();
        assert_eq!(m.length_diff_frames, 100);
        let s = Audio { sr: 48000, channels: 2, data: vec![0.0; 100] };
        assert!(compare(&a, &s, &[], &[], None).is_err());
    }
}
