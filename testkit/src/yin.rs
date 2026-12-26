//! Independent f0 tracker (YIN, de Cheveigné & Kawahara 2002), so evaluation can check rendered
//! audio without trusting Notebend's own pitch detection.
//!
//! Per frame: the difference function over a window, its cumulative-mean normalization, the first
//! dip below [`YinConfig::threshold`], and a parabolic refinement. The period is then re-measured
//! at a multiple of itself for sub-cent accuracy. Frames are voiced by aperiodicity and level
//! gates.

use crate::fft::Fft;
use crate::stats::percentile;

/// Tracker settings.
#[derive(Clone, Debug)]
pub struct YinConfig {
    /// Lowest f0 searched, Hz; sets the window (one period of `fmin`).
    pub fmin: f64,
    /// Highest f0 searched, Hz.
    pub fmax: f64,
    /// Frame hop, seconds.
    pub hop_s: f64,
    /// The `d'` threshold for the first dip (0.1 to 0.2 in the paper).
    pub threshold: f64,
    /// Frames whose aperiodicity `d'` at the chosen lag exceeds this are unvoiced.
    pub max_aperiodicity: f64,
    /// Frames quieter than this (mean square, dBFS) are unvoiced.
    pub min_rms_db: f64,
    /// Frames quieter than the 95th-percentile level plus this (dB, negative) are unvoiced.
    pub relative_rms_db: f64,
    /// Re-measure the period at a multiple of it.
    pub refine_multiples: bool,
}

impl Default for YinConfig {
    fn default() -> Self {
        YinConfig {
            fmin: 55.0,
            fmax: 1600.0,
            hop_s: 0.005,
            threshold: 0.15,
            max_aperiodicity: 0.25,
            min_rms_db: -60.0,
            relative_rms_db: -45.0,
            refine_multiples: true,
        }
    }
}

/// One analysis frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YinFrame {
    /// Centre of the span the chosen lag compares, seconds (the best time stamp).
    pub t: f64,
    /// Centre of the whole analysis span, seconds; the same for every track at a rate.
    pub t_frame: f64,
    /// The f0 in Hz, if the frame is voiced.
    pub f0: Option<f64>,
    /// `d'` at the chosen lag: near 0 for a periodic frame, near 1 for noise.
    pub aperiodicity: f64,
    /// Mean square of the integration window, dBFS (a full-scale sine is -3 dB).
    pub rms_db: f64,
}

/// A tracker for one sample rate.
#[derive(Clone, Debug)]
pub struct Yin {
    sr: f64,
    cfg: YinConfig,
    tau_min: usize,
    tau_max: usize,
    w: usize,
    fft: Fft,
}

/// Absolute cents (MIDI note number × 100; A4 = 440 Hz is 6900) of `hz`.
#[must_use]
pub fn hz_to_cents(hz: f64) -> f64 {
    6900.0 + 1200.0 * (hz / 440.0).log2()
}

/// The frequency of absolute cents `c` (see [`hz_to_cents`]).
#[must_use]
pub fn cents_to_hz(c: f64) -> f64 {
    440.0 * ((c - 6900.0) / 1200.0).exp2()
}

impl Yin {
    /// A tracker for audio at `sr` Hz.
    #[must_use]
    pub fn new(sr: u32, cfg: YinConfig) -> Yin {
        let srf = f64::from(sr);
        let tau_max = (srf / cfg.fmin).ceil() as usize + 1;
        let tau_min = ((srf / cfg.fmax).floor() as usize).max(2);
        let w = tau_max;
        let fft = Fft::new((w + tau_max + 1).next_power_of_two());
        Yin { sr: srf, cfg, tau_min, tau_max, w, fft }
    }

    /// The f0 track of mono signal `x`.
    #[must_use]
    pub fn track(&self, x: &[f32]) -> Vec<YinFrame> {
        let hop = ((self.cfg.hop_s * self.sr).round() as usize).max(1);
        let span = self.w + self.tau_max + 1;
        let mut frames = Vec::new();
        let mut buf = Scratch::new(self.fft.len(), self.tau_max);
        let mut n = 0;
        while n + span <= x.len() {
            frames.push(self.frame(&x[n..n + span], n, &mut buf));
            n += hop;
        }
        let levels: Vec<f64> = frames.iter().map(|f| f.rms_db).filter(|r| r.is_finite()).collect();
        if let Some(p95) = percentile(&levels, 95.0) {
            let gate = p95 + self.cfg.relative_rms_db;
            for f in &mut frames {
                if f.rms_db < gate {
                    f.f0 = None;
                }
            }
        }
        frames
    }

    /// One frame over `seg` (`w + tau_max + 1` samples starting at sample `n`).
    fn frame(&self, seg: &[f32], n: usize, s: &mut Scratch) -> YinFrame {
        let w = self.w;
        s.prefix_sums(seg);
        let e0 = s.ps[w];
        let rms_db = 10.0 * (e0 / w as f64).max(1e-30).log10();
        self.cross_correlation(seg, s);
        self.difference(e0, s);
        let tau = self.first_dip(&s.dn);
        let ap = s.dn[tau];
        let period = parabolic_min(&s.d, tau);
        let refined = (self.cfg.refine_multiples && ap < self.cfg.threshold)
            .then(|| self.refine_at_multiple(s, period))
            .flatten();
        let (period, lag) = refined.unwrap_or((period, period));
        let f0 = self.sr / period;
        let voiced = e0 > 1e-20
            && ap < self.cfg.max_aperiodicity
            && rms_db >= self.cfg.min_rms_db
            && f0 >= self.cfg.fmin * 0.97
            && f0 <= self.cfg.fmax * 1.03;
        YinFrame {
            t: (n as f64 + (w as f64 + lag) * 0.5) / self.sr,
            t_frame: (n as f64 + (w + self.tau_max + 1) as f64 * 0.5) / self.sr,
            f0: voiced.then_some(f0),
            aperiodicity: ap,
            rms_db,
        }
    }

    /// `s.re[τ] = r(τ)`, the correlation of `seg[..w]` with `seg`, from one FFT of `seg +
    /// i·seg[..w]`.
    fn cross_correlation(&self, seg: &[f32], s: &mut Scratch) {
        let (w, nfft) = (self.w, self.fft.len());
        for j in 0..nfft {
            s.re[j] = if j < seg.len() { f64::from(seg[j]) } else { 0.0 };
            s.im[j] = if j < w { f64::from(seg[j]) } else { 0.0 };
        }
        self.fft.forward(&mut s.re, &mut s.im);
        for k in 0..=nfft / 2 {
            let kk = (nfft - k) % nfft;
            // With Z = B + iA: B[k] = (Z[k] + conj Z[-k]) / 2 and A[k] = (Z[k] - conj Z[-k]) / 2i.
            let (zr, zi, yr, yi) = (s.re[k], s.im[k], s.re[kk], s.im[kk]);
            let (b_re, b_im) = ((zr + yr) * 0.5, (zi - yi) * 0.5);
            let (a_re, a_im) = ((zi + yi) * 0.5, -(zr - yr) * 0.5);
            // conj(A)·B, the spectrum of the correlation, which is real: Hermitian.
            let (p_re, p_im) = (a_re * b_re + a_im * b_im, a_re * b_im - a_im * b_re);
            s.re[k] = p_re;
            s.im[k] = p_im;
            s.re[kk] = p_re;
            s.im[kk] = -p_im;
        }
        self.fft.inverse(&mut s.re, &mut s.im);
    }

    /// The difference function `s.d` and its cumulative mean normalized form `s.dn`.
    fn difference(&self, e0: f64, s: &mut Scratch) {
        let (w, tmax) = (self.w, self.tau_max);
        for tau in 0..=tmax {
            let et = s.ps[tau + w] - s.ps[tau];
            s.d[tau] = (e0 + et - 2.0 * s.re[tau]).max(0.0);
        }
        s.dn[0] = 1.0;
        let mut acc = 0.0;
        for tau in 1..=tmax {
            acc += s.d[tau];
            s.dn[tau] = if acc > 0.0 { s.d[tau] * tau as f64 / acc } else { 1.0 };
        }
    }

    /// Lag of the first dip of `dn` below the threshold (its bottom), else of the minimum.
    fn first_dip(&self, dn: &[f64]) -> usize {
        let tmax = self.tau_max;
        let Some(mut t) = (self.tau_min..tmax).find(|&t| dn[t] < self.cfg.threshold) else {
            return (self.tau_min..tmax).min_by(|&a, &b| dn[a].total_cmp(&dn[b])).unwrap_or(self.tau_min);
        };
        while t + 1 < tmax && dn[t + 1] < dn[t] {
            t += 1;
        }
        t
    }

    /// `period` re-measured at the largest multiple that fits the lag range and has its own dip:
    /// `(period, that multiple's lag)`, or `None`.
    fn refine_at_multiple(&self, s: &Scratch, period: f64) -> Option<(f64, f64)> {
        let tmax = self.tau_max;
        let m_max = ((tmax - 2) as f64 / period).floor() as usize;
        (2..=m_max).rev().find_map(|m| {
            let c = (m as f64 * period).round() as usize;
            let (lo, hi) = (c.saturating_sub(2).max(1), (c + 2).min(tmax - 1));
            let tm = (lo..=hi).min_by(|&a, &b| s.d[a].total_cmp(&s.d[b])).unwrap_or(c);
            (tm > lo && tm < hi && s.dn[tm] < self.cfg.threshold * 1.5).then(|| {
                let lag = parabolic_min(&s.d, tm);
                (lag / m as f64, lag)
            })
        })
    }
}

/// The f0 track of `x` at `sr` with the default settings.
#[must_use]
pub fn track(x: &[f32], sr: u32) -> Vec<YinFrame> {
    Yin::new(sr, YinConfig::default()).track(x)
}

/// Per-frame buffers.
struct Scratch {
    /// The FFT's real and imaginary parts; after [`Yin::cross_correlation`], `re` is `r(τ)`.
    re: Vec<f64>,
    im: Vec<f64>,
    /// Prefix sums of squares.
    ps: Vec<f64>,
    /// The difference function.
    d: Vec<f64>,
    /// Its cumulative mean normalized form.
    dn: Vec<f64>,
}

impl Scratch {
    fn new(nfft: usize, tau_max: usize) -> Scratch {
        Scratch {
            re: vec![0.0; nfft],
            im: vec![0.0; nfft],
            ps: vec![0.0; nfft + 1],
            d: vec![0.0; tau_max + 1],
            dn: vec![0.0; tau_max + 1],
        }
    }

    /// `ps[j]`, the energy of `seg[..j]`.
    fn prefix_sums(&mut self, seg: &[f32]) {
        self.ps[0] = 0.0;
        for (j, &v) in seg.iter().enumerate() {
            let v = f64::from(v);
            self.ps[j + 1] = self.ps[j] + v * v;
        }
    }
}

/// The abscissa of the vertex of the parabola through `y[i-1], y[i], y[i+1]`.
fn parabolic_min(y: &[f64], i: usize) -> f64 {
    if i == 0 || i + 1 >= y.len() {
        return i as f64;
    }
    let (a, b, c) = (y[i - 1], y[i], y[i + 1]);
    let den = a - 2.0 * b + c;
    if den <= 0.0 {
        return i as f64;
    }
    let off = 0.5 * (a - c) / den;
    i as f64 + off.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    fn tone(sr: u32, hz: f64, secs: f64, harmonics: usize) -> Vec<f32> {
        let n = (f64::from(sr) * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                let mut v = 0.0;
                for k in 1..=harmonics {
                    if hz * k as f64 >= 0.45 * f64::from(sr) {
                        break;
                    }
                    v += (2.0 * std::f64::consts::PI * hz * k as f64 * t + 0.3 * k as f64).sin() / k as f64;
                }
                (0.3 * v) as f32
            })
            .collect()
    }

    fn median_abs_cents_error(frames: &[YinFrame], hz: f64) -> (f64, usize) {
        let errs: Vec<f64> =
            frames.iter().filter_map(|f| f.f0).map(|f| (hz_to_cents(f) - hz_to_cents(hz)).abs()).collect();
        let n = errs.len();
        (percentile(&errs, 50.0).unwrap_or(f64::INFINITY), n)
    }

    #[test]
    fn steady_tones_are_within_one_cent() {
        for sr in [16000, 22050, 32000, 44100, 48000, 96000] {
            for hz in [82.4, 110.0, 196.0, 261.6, 440.0, 659.3, 987.8] {
                for harmonics in [1, 12] {
                    let x = tone(sr, hz, 0.6, harmonics);
                    let frames = track(&x, sr);
                    let (err, voiced) = median_abs_cents_error(&frames, hz);
                    assert!(voiced as f64 > 0.9 * frames.len() as f64, "{sr} Hz, {hz} Hz: {voiced}/{}", frames.len());
                    assert!(err < 1.0, "{sr} Hz sr, {hz} Hz tone, {harmonics} harmonics: median error {err:.3} ct");
                }
            }
        }
    }

    #[test]
    fn silence_and_noise_are_unvoiced() {
        let sr = 44100;
        let frames = track(&vec![0.0; 22050], sr);
        assert!(frames.iter().all(|f| f.f0.is_none()));
        let mut rng = crate::XorShift64::new(7);
        let noise: Vec<f32> = (0..44100).map(|_| (0.3 * rng.signed()) as f32).collect();
        let frames = track(&noise, sr);
        let voiced = frames.iter().filter(|f| f.f0.is_some()).count();
        assert!(voiced * 50 < frames.len(), "{voiced}/{} noise frames voiced", frames.len());
    }

    #[test]
    fn tracks_the_synthetic_voices() {
        for sc in synth::scenarios() {
            let s = synth::render(&sc);
            let x: Vec<f32> = s.audio.channel(0);
            let frames = track(&x, s.audio.sr);
            let mut errs = Vec::new();
            let mut steady = Vec::new();
            for f in &frames {
                let (Some(hz), Some(truth)) = (f.f0, s.truth.f0_at(f.t)) else { continue };
                let e = (hz_to_cents(hz) - hz_to_cents(truth)).abs();
                errs.push(e);
                if s.truth.is_steady_at(f.t) {
                    steady.push(e);
                }
            }
            let truth_voiced = frames.iter().filter(|f| s.truth.f0_at(f.t).is_some()).count();
            assert!(
                errs.len() as f64 > 0.8 * truth_voiced as f64,
                "{}: {} of {truth_voiced} voiced",
                sc.name,
                errs.len()
            );
            let med = percentile(&errs, 50.0).unwrap();
            let p90 = percentile(&errs, 90.0).unwrap();
            assert!(med < 3.0 && p90 < 10.0, "{}: median {med:.2} ct, p90 {p90:.2} ct", sc.name);
            if steady.len() > 20 {
                let med = percentile(&steady, 50.0).unwrap();
                assert!(med < 0.1, "{}: steady median {med:.3} ct", sc.name);
            }
        }
    }
}
