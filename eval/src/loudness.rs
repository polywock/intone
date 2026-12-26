//! Integrated loudness (ITU-R BS.1770-4 / EBU R128), without true peak, loudness range or
//! surround. The K-weighting filters are re-derived for the file's rate (equal to the standard's
//! tables at 48 kHz). Mean square per channel over 400 ms blocks (75 % overlap), summed over
//! channels; absolute gate -70 LUFS, relative gate 10 LU below the ungated mean.

/// A biquad section in direct form I.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    /// The standard's high shelf (stage 1), re-derived for rate `sr`.
    fn shelf(sr: f64) -> Biquad {
        let (f0, g, q) = (1_681.974_450_955_533, 3.999_843_853_973_347, 0.707_175_236_955_419_6);
        let k = (std::f64::consts::PI * f0 / sr).tan();
        let vh = 10f64.powf(g / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        Biquad {
            b: [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
            a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        }
    }

    /// The standard's high-pass (stage 2, "RLB"), re-derived for rate `sr`.
    fn high_pass(sr: f64) -> Biquad {
        let (f0, q) = (38.135_470_876_024_44, 0.500_327_037_323_877_3);
        let k = (std::f64::consts::PI * f0 / sr).tan();
        let a0 = 1.0 + k / q + k * k;
        Biquad { b: [1.0, -2.0, 1.0], a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0] }
    }

    fn filter(&self, x: &[f64]) -> Vec<f64> {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        x.iter()
            .map(|&v| {
                let y = self.b[0] * v + self.b[1] * x1 + self.b[2] * x2 - self.a[0] * y1 - self.a[1] * y2;
                (x2, x1, y2, y1) = (x1, v, y1, y);
                y
            })
            .collect()
    }
}

/// Integrated loudness of interleaved `data` (`channels` at `sr` Hz), LUFS; `None` if every block
/// is below the absolute gate.
pub(crate) fn integrated_lufs(data: &[f32], channels: usize, sr: u32) -> Option<f64> {
    let sr_f = f64::from(sr);
    let (shelf, hp) = (Biquad::shelf(sr_f), Biquad::high_pass(sr_f));
    let frames = data.len() / channels.max(1);
    let block = (0.4 * sr_f).round() as usize;
    let step = block / 4;
    if frames < block || step == 0 {
        return None;
    }
    let n_blocks = (frames - block) / step + 1;
    let mut power = vec![0.0f64; n_blocks];
    for c in 0..channels {
        let x: Vec<f64> = data.iter().skip(c).step_by(channels).map(|&v| f64::from(v)).collect();
        let y = hp.filter(&shelf.filter(&x));
        // Prefix sums of squares give each block's mean square.
        let mut ps = vec![0.0f64; y.len() + 1];
        for (i, v) in y.iter().enumerate() {
            ps[i + 1] = ps[i] + v * v;
        }
        for (j, p) in power.iter_mut().enumerate() {
            let s = j * step;
            *p += (ps[s + block] - ps[s]) / block as f64;
        }
    }
    let lufs = |p: f64| -0.691 + 10.0 * p.log10();
    let above: Vec<f64> = power.iter().copied().filter(|&p| p > 0.0 && lufs(p) > -70.0).collect();
    if above.is_empty() {
        return None;
    }
    let mean = |v: &[f64]| v.iter().fold(0.0, |a, b| a + b) / v.len() as f64;
    let rel = lufs(mean(&above)) - 10.0;
    let gated: Vec<f64> = above.into_iter().filter(|&p| lufs(p) > rel).collect();
    Some(lufs(mean(&gated)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(sr: u32, hz: f64, amp: f64, secs: f64) -> Vec<f32> {
        (0..(f64::from(sr) * secs) as usize)
            .map(|i| (amp * (2.0 * std::f64::consts::PI * hz * i as f64 / f64::from(sr)).sin()) as f32)
            .collect()
    }

    #[test]
    fn a_full_scale_1k_sine_is_about_minus_3_lufs() {
        // BS.1770: a 0 dBFS 997 Hz sine in one channel reads -3.01 LKFS.
        for sr in [44100, 48000, 96000] {
            let l = integrated_lufs(&sine(sr, 997.0, 1.0, 3.0), 1, sr).unwrap();
            assert!((l + 3.01).abs() < 0.1, "{sr}: {l}");
        }
        let l = integrated_lufs(&sine(48000, 997.0, 0.1, 3.0), 1, 48000).unwrap();
        assert!((l + 23.01).abs() < 0.1, "{l}");
        assert!(integrated_lufs(&vec![0.0; 48000], 1, 48000).is_none());
    }
}
