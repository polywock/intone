//! Causal monophonic pitch tracking. Keep about 32 ms of low-passed audio at a
//! reduced rate. A normalized correlation peak gives the period and its quality.

use std::f64::consts::TAU;

const LOW_HZ: f64 = 60.0;
const HIGH_HZ: f64 = 1100.0;
const WINDOW_S: f64 = 0.014;
const FLOOR: f64 = 1e-8;

#[derive(Clone, Copy, Debug)]
pub(super) struct Estimate {
    /// Period in frames at the host sample rate.
    pub(super) period: f64,
    /// One for a repeating waveform, lower for noisier estimates.
    pub(super) quality: f64,
}

/// All storage is allocated before the first audio callback.
pub(super) struct Detector {
    stride: usize,
    count: usize,
    dc_coeff: f64,
    low_coeff: f64,
    mid: Signal,
    side: Option<Signal>,
    window: usize,
    min_lag: usize,
    max_lag: usize,
    write: usize,
    correlation: Vec<f64>,
}

/// Keep separate sum and difference signals so a stereo voice can be tracked
/// even when a mono fold-down would cancel it. Always correlate a whole window
/// from one signal, with no phase jump if the louder one changes.
struct Signal {
    dc: f64,
    poles: [f64; 4],
    history: Vec<f64>,
}

impl Signal {
    fn new(samples: usize) -> Self {
        // Mirroring the ring makes every measured window contiguous.
        Self { dc: 0.0, poles: [0.0; 4], history: vec![0.0; 2 * samples] }
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
        self.poles.fill(0.0);
        self.dc = 0.0;
    }

    fn push(&mut self, x: f64, dc_coeff: f64, low_coeff: f64, write: Option<usize>) {
        self.dc += dc_coeff * (x - self.dc);
        let mut sample = x - self.dc;
        for p in &mut self.poles {
            *p += low_coeff * (sample - *p);
            sample = *p;
        }
        if let Some(i) = write {
            let len = self.history.len() / 2;
            self.history[i] = sample;
            self.history[i + len] = sample;
        }
    }
}

impl Detector {
    pub(super) fn new(sr: f64, stereo: bool) -> Self {
        let stride = (sr / 9000.0).round().max(1.0) as usize;
        let rate = sr / stride as f64;
        let window = (rate * WINDOW_S).round() as usize;
        let max_lag = (rate / LOW_HZ).ceil() as usize;
        let samples = window + max_lag + 1;
        Self {
            stride,
            count: 0,
            dc_coeff: 1.0 - (-TAU * 35.0 / sr).exp(),
            low_coeff: 1.0 - (-TAU * 2300.0 / sr).exp(),
            mid: Signal::new(samples),
            side: stereo.then(|| Signal::new(samples)),
            window,
            min_lag: (rate / HIGH_HZ).floor() as usize,
            max_lag,
            write: 0,
            correlation: vec![0.0; max_lag + 2],
        }
    }

    pub(super) fn reset(&mut self) {
        self.mid.reset();
        if let Some(side) = &mut self.side {
            side.reset();
        }
        self.count = 0;
        self.write = 0;
    }

    pub(super) fn push(&mut self, [left, right]: [f32; 2]) {
        self.count += 1;
        let write = (self.count == self.stride).then_some(self.write);
        let (l, r) = (f64::from(left), f64::from(right));
        self.mid.push(0.5 * (l + r), self.dc_coeff, self.low_coeff, write);
        if let Some(side) = &mut self.side {
            side.push(0.5 * (l - r), self.dc_coeff, self.low_coeff, write);
        }
        if write.is_some() {
            self.count = 0;
            self.write = (self.write + 1) % (self.mid.history.len() / 2);
        }
    }

    pub(super) fn estimate(&mut self) -> Option<Estimate> {
        let recent = self.write + self.mid.history.len() / 2 - self.window;
        let power = |s: &Signal| s.history[recent..recent + self.window].iter().map(|x| x * x).sum::<f64>();
        let (mut history, mut energy) = (&self.mid.history, power(&self.mid));
        if let Some(side) = &self.side {
            let side_energy = power(side);
            if side_energy > energy {
                (history, energy) = (&side.history, side_energy);
            }
        }
        let frame = &history[recent..recent + self.window];
        if energy < FLOOR * self.window as f64 {
            return None;
        }
        let mut delayed_energy = energy;
        for lag in 1..=self.max_lag + 1 {
            let i = recent - lag;
            let delayed = &history[i..i + self.window];
            let gone = history[i + self.window];
            delayed_energy += delayed[0] * delayed[0] - gone * gone;
            let dot: f64 = frame.iter().zip(delayed).map(|(a, b)| a * b).sum();
            self.correlation[lag] = 2.0 * dot / (energy + delayed_energy.max(0.0));
        }
        // The earliest strong peak is the fundamental. Later multiples can have a
        // slightly higher peak simply because the lag is nearer a whole sample.
        let peaks = || (self.min_lag..=self.max_lag).filter_map(|i| peak(&self.correlation, i));
        let best = peaks().map(|(_, q)| q).fold(0.0, f64::max);
        let (lag, height) = peaks().find(|&(_, q)| q >= (0.91 * best).max(0.58))?;
        // A longer baseline gives sub-cent precision on high notes. Never jump to
        // an unrelated peak if a slide has made the later cycles less similar.
        let multiple = (self.max_lag as f64 / lag).floor().clamp(1.0, 4.0);
        let repeated = ((lag * multiple).round() as usize).min(self.max_lag);
        let refined = peak(&self.correlation, repeated)
            .filter(|&(_, q)| q >= height - 0.04)
            .map_or(lag, |(long, _)| long / multiple);
        Some(Estimate { period: refined * self.stride as f64, quality: 1.0 - ((1.0 - height).max(0.0) * 0.5).sqrt() })
    }
}

/// Sub-sample lag and height of a local maximum, using the parabola through its neighbors.
fn peak(values: &[f64], i: usize) -> Option<(f64, f64)> {
    let (a, b, c) = (values[i - 1], values[i], values[i + 1]);
    if b <= a || b < c || b <= 0.0 {
        return None;
    }
    let dx = 0.5 * (c - a) / ((b - a) + (b - c));
    Some((i as f64 + dx, b + 0.25 * (c - a) * dx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_the_fundamental_across_sample_rates_and_registers() {
        for sr in [8000.0, 16000.0, 44100.0, 48000.0, 96000.0, 192_000.0] {
            let mut tracker = Detector::new(sr, false);
            assert!(tracker.estimate().is_none());
            for hz in [61.74, 98.0, 220.0, 441.5, 880.0, 1030.0] {
                tracker.reset();
                for i in 0..(sr * 0.12) as usize {
                    let phi = TAU * hz * i as f64 / sr;
                    tracker.push([(0.1 + 0.25 * phi.sin() + 0.12 * (2.0 * phi).sin()) as f32; 2]);
                }
                let found = tracker.estimate().unwrap();
                let error = 1200.0 * (sr / found.period / hz).log2();
                assert!(error.abs() < 3.0, "{sr} Hz at {hz} Hz: {error} cents");
                assert!(found.quality > 0.85);
            }
        }
    }
}
