//! How much starts at each moment of a mix: the rise in energy over the frame before, in bands
//! from the kick drum to the cymbals, whatever pitches sound.

use crate::dsp::fft::{Complex64, FftPlan};

/// Frames per second, as near as a whole number of samples comes.
const FRAME_RATE: f64 = 100.0;
/// The window's length in seconds, brought up to a power of two of samples.
const WINDOW_S: f64 = 0.04;
/// Bands per octave, and the range they cover (Hz).
const BANDS_PER_OCTAVE: f64 = 6.0;
const LOWEST_HZ: f64 = 30.0;
const HIGHEST_HZ: f64 = 15_000.0;
/// A rise is over this many frames, as an attack takes more than one.
const RISE_FRAMES: usize = 2;
/// Where the low and the high bands begin and end (Hz): a kick and a bass, voices and chords, cymbals.
const GROUPS_HZ: [f64; 2] = [160.0, 2500.0];
/// Magnitudes are compressed to `ln(1 + COMPRESSION * m)`, after the mix is brought to one level.
const COMPRESSION: f64 = 20.0;
/// The mean is taken off over this long to either side, and the level evened out over this long (s).
const MEAN_S: f64 = 0.4;
const LEVEL_S: f64 = 4.0;

/// The rises of a mix, a value a frame.
pub(super) struct Novelty {
    pub(super) values: Vec<f64>,
    /// Frames per second.
    pub(super) rate: f64,
}

struct Band {
    first: usize,
    weights: Vec<f64>,
    group: usize,
}

/// Triangular bands, each at least a bin wide, over the bins of a transform of `n` samples at `sr`.
fn bands(sr: f64, n: usize) -> Vec<Band> {
    let bin = sr / n as f64;
    let top = HIGHEST_HZ.min(sr * 0.45);
    let center = |k: f64| LOWEST_HZ * (k / BANDS_PER_OCTAVE).exp2();
    let count = ((top / LOWEST_HZ).log2() * BANDS_PER_OCTAVE).floor() as usize;
    let mut out: Vec<Band> = Vec::new();
    let mut last = 0;
    for k in 0..count {
        let mid = center(k as f64);
        let (lo, hi) = (center(k as f64 - 1.0) / bin, center(k as f64 + 1.0) / bin);
        let mid_bin = mid / bin;
        let first = (lo.ceil() as usize).max(1);
        let end = (hi.floor() as usize + 1).min(n / 2);
        let weights: Vec<f64> = (first..end)
            .map(|b| {
                let b = b as f64;
                if b <= mid_bin { (b - lo) / (mid_bin - lo) } else { (hi - b) / (hi - mid_bin) }
            })
            .collect();
        // Low down several bands share a bin, which is one band.
        let peak = (mid_bin.round() as usize).max(1);
        if weights.is_empty() || (peak == last && weights.len() < 3) {
            continue;
        }
        last = peak;
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            continue;
        }
        let group = GROUPS_HZ.iter().filter(|&&edge| mid >= edge).count();
        out.push(Band { first, weights: weights.iter().map(|w| w / sum).collect(), group });
    }
    out
}

/// Mean of `x` over `half` values to either side of each, by running sums.
fn local_mean(x: &[f64], half: usize) -> Vec<f64> {
    let mut sums = Vec::with_capacity(x.len() + 1);
    sums.push(0.0);
    for &v in x {
        sums.push(sums[sums.len() - 1] + v);
    }
    (0..x.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(half), (i + half + 1).min(x.len()));
            (sums[b] - sums[a]) / (b - a) as f64
        })
        .collect()
}

/// The rises of `mono` at `sr` samples a second; `None` for less than a few frames or silence.
pub(super) fn novelty(mono: &[f32], sr: f64) -> Option<Novelty> {
    let hop = (sr / FRAME_RATE).round().max(1.0) as usize;
    let n = ((sr * WINDOW_S) as usize).next_power_of_two();
    let rate = sr / hop as f64;
    let frames = mono.len() / hop + 1;
    let level = (mono.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / mono.len().max(1) as f64).sqrt();
    if frames < 2 * RISE_FRAMES + 1 || level < 1e-6 {
        return None;
    }
    let bands = bands(sr, n);
    let window: Vec<f64> =
        (0..n).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * (i as f64 + 0.5) / n as f64).cos()).collect();
    let scale = 0.1 / level * 2.0 / n as f64 * 10.0;
    let mut fft = FftPlan::<f64>::new(n.ilog2());
    let mut bins = vec![Complex64::new(0.0, 0.0); fft.bins()];
    let mut spectra: Vec<Vec<f64>> = Vec::with_capacity(frames);
    let mut input = vec![0.0; n];
    for k in 0..frames {
        let begin = (k * hop) as i64 - (n / 2) as i64;
        for (i, (v, w)) in input.iter_mut().zip(&window).enumerate() {
            let at = begin + i as i64;
            *v = usize::try_from(at).ok().and_then(|at| mono.get(at)).map_or(0.0, |&s| f64::from(s) * w * scale);
        }
        fft.forward(&input, &mut bins);
        spectra.push(
            bands
                .iter()
                .map(|b| {
                    let m: f64 = b.weights.iter().zip(&bins[b.first..]).map(|(w, c)| w * c.norm()).sum();
                    (COMPRESSION * m).ln_1p()
                })
                .collect(),
        );
    }
    // Each group by itself, brought to one level, or thirty bands of cymbals would drown out the kick.
    let mut groups = vec![vec![0.0; frames]; GROUPS_HZ.len() + 1];
    for k in RISE_FRAMES..frames {
        let (now, before) = (&spectra[k], &spectra[k - RISE_FRAMES]);
        for (b, band) in bands.iter().enumerate() {
            // Against the most of its neighbors too, so a voice gliding from band to band starts nothing.
            let was = before[b.saturating_sub(1)..(b + 2).min(bands.len())].iter().copied().fold(0.0, f64::max);
            groups[band.group][k] += (now[b] - was).max(0.0);
        }
    }
    let mut values = vec![0.0; frames];
    for group in &groups {
        let mean = group.iter().sum::<f64>() / frames as f64;
        let deviation = (group.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / frames as f64).sqrt();
        if deviation > 1e-9 {
            values.iter_mut().zip(group).for_each(|(v, g)| *v += g / deviation);
        }
    }
    let mean = local_mean(&values, (MEAN_S * rate) as usize);
    values.iter_mut().zip(&mean).for_each(|(v, m)| *v = (*v - m).max(0.0));
    let squares: Vec<f64> = values.iter().map(|v| v * v).collect();
    let loud = local_mean(&squares, (LEVEL_S * rate) as usize);
    let overall = squares.iter().sum::<f64>() / frames as f64;
    if overall <= 0.0 {
        return None;
    }
    // A quiet verse counts as much as a loud chorus, but silence isn't turned up into something.
    values.iter_mut().zip(&loud).for_each(|(v, l)| *v /= (l + 0.1 * overall).sqrt());
    Some(Novelty { values, rate })
}
