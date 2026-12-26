//! Two overlapping grains with read positions aligned to the input period.
//! Near unison, advance grain centers by one input cycle every output cycle.
//! For wider intervals, share the shift with playback inside each grain.

use crate::dsp::lagrange4_f32;
use std::f64::consts::PI;

pub(super) type Frame = [f32; 2];

#[derive(Default)]
struct Grains {
    /// Read offsets in frames on either side of the delayed input.
    from: f64,
    to: f64,
    /// Frames into the current overlap and its length.
    elapsed: f64,
    hop: f64,
    slope: f64,
}

// A 2T output hop for a one-octave drop would wrap by exactly T and
// reproduce the input. Limit the grain shift to a major third either way.
pub(super) fn read_rate(ratio: f64) -> f64 {
    ratio / ratio.clamp(0.8, 1.25)
}

impl Grains {
    fn advance(&mut self, period: f64, ratio: f64, margin: f64) -> f32 {
        if self.elapsed >= self.hop {
            self.elapsed -= self.hop;
            self.slope = read_rate(ratio) - 1.0;
            self.hop = period / ratio;
            // Keep both reads inside the history even at the lowest F0.
            if self.slope != 0.0 {
                self.hop = self.hop.min(margin / self.slope.abs());
            }
            self.from = self.to;
            // Skipping or repeating a whole source period gives the nearest equivalent
            // offset. This bounds the read position even after hours at a fixed ratio.
            let next = self.from + if self.slope == 0.0 { period - self.hop } else { (ratio - 1.0) * self.hop };
            self.to = next - (next / period).round() * period;
        }
        let weight = 0.5 - 0.5 * (PI * self.elapsed / self.hop).cos();
        self.elapsed += 1.0;
        weight as f32
    }
}

pub(super) struct Shifter {
    ring: Vec<Frame>,
    write: usize,
    delay: usize,
    margin: f64,
    grains: Grains,
    pair: [Grains; 2],
    blend: f32,
    wet: f32,
    fade_step: f32,
}

impl Shifter {
    pub(super) fn new(sr: f64) -> Self {
        // The delay covers half the longest tracked period, the cubic interpolator's
        // neighbors, and a little lookahead for the tracker.
        let delay = (0.012 * sr).round() as usize;
        Self {
            ring: vec![[0.0; 2]; (2 * delay + 4).next_power_of_two()],
            write: 0,
            delay,
            // Include detector lag rounding at the low end of its range.
            margin: delay as f64 - (sr / 120.0).ceil() - (sr / 9000.0).ceil() - 3.0,
            grains: Grains::default(),
            pair: Default::default(),
            blend: 0.0,
            wet: 0.0,
            fade_step: (1.0 / (0.004 * sr)) as f32,
        }
    }

    pub(super) fn reset(&mut self) {
        self.ring.fill([0.0; 2]);
        self.write = 0;
        self.grains = Grains::default();
        self.pair = Default::default();
        self.blend = 0.0;
        self.wet = 0.0;
    }

    pub(super) fn latency(&self) -> usize {
        self.delay
    }

    fn read(&self, pos: f64) -> Frame {
        let i = pos as usize;
        let t = (pos - i as f64) as f32;
        let at = |k: usize| self.ring[k & (self.ring.len() - 1)];
        let points = [at(i - 1), at(i), at(i + 1), at(i + 2)];
        std::array::from_fn(|ch| lagrange4_f32(points.map(|f| f[ch]), t))
    }

    fn voice(&self, pos: f64, grains: &Grains, weight: f32) -> Frame {
        // Anchor each read at the maximum of its crossfade window.
        let t = grains.elapsed - 1.0;
        let a = self.read(pos + grains.from + grains.slope * t);
        let b = self.read(pos + grains.to + grains.slope * (t - grains.hop));
        std::array::from_fn(|ch| a[ch] + weight * (b[ch] - a[ch]))
    }

    /// `period` and `ratio` retain their last valid values during the fade to dry.
    pub(super) fn tick(&mut self, input: Frame, period: f64, ratio: f64, active: bool, ensemble: f64) -> Frame {
        let mask = self.ring.len() - 1;
        self.ring[self.write] = input;
        let pos = self.write + self.ring.len() - self.delay;
        self.write = (self.write + 1) & mask;
        let dry = self.ring[pos & mask];
        if active {
            self.wet = (self.wet + self.fade_step).min(1.0);
        } else {
            self.wet = (self.wet - self.fade_step).max(0.0);
            if self.wet == 0.0 {
                self.grains = Grains::default();
                self.pair = Default::default();
                self.blend = 0.0;
                return dry;
            }
        }
        let w = self.grains.advance(period, ratio, self.margin);
        let mut lead = self.voice(pos as f64, &self.grains, w);
        // Two independent grain clocks share the input history and pitch estimate.
        // Ease the level when a preset adds or removes the other voices.
        self.blend += (ensemble as f32 - self.blend).clamp(-self.fade_step, self.fade_step);
        if self.blend > 0.0 {
            let mix = self.blend * 0.31;
            lead = lead.map(|x| x * (1.0 - 2.0 * mix));
            for (i, detune) in [0.989, 1.008].into_iter().enumerate() {
                let w = self.pair[i].advance(period, ratio * detune, self.margin);
                let side = self.voice(pos as f64, &self.pair[i], w);
                for ch in 0..2 {
                    lead[ch] += mix * side[ch];
                }
            }
        }
        std::array::from_fn(|ch| dry[ch] + self.wet * (lead[ch] - dry[ch]))
    }
}
