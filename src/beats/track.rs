//! Beats in a rise curve: how long a beat is at each moment, as it may drift, and then the beats
//! that fall on the most rises while staying that far apart.

use super::novelty::Novelty;

/// The tempi looked for (quarters a minute), and how finely.
const SLOWEST_BPM: f64 = 50.0;
const FASTEST_BPM: f64 = 215.0;
const TEMPO_STEP: f64 = 1.01;
/// A tempo is heard over this long, asked this often (s).
const HEARD_S: f64 = 10.0;
const ASKED_S: f64 = 1.0;
/// People tap nearest this tempo; this many octaves away a tempo weighs 1/e^0.5 as much.
const USUAL_BPM: f64 = 118.0;
const USUAL_OCTAVES: f64 = 0.85;
/// How much a change of tempo from one moment to the next costs, per octave squared and at most.
const CHANGE_COST: f64 = 900.0;
const JUMP_COST: f64 = 2.5;
/// How strictly beats keep their distance.
const TIGHTNESS: f64 = 320.0;
/// Beats whose middle distance from an even grid is under this are that grid (s), which is steadier than any one hit.
const EVEN_S: f64 = 0.012;

pub(super) struct Tracked {
    /// Times in seconds.
    pub(super) beats: Vec<f64>,
    /// 0 for no beat to 1 for a drum machine.
    pub(super) confidence: f64,
}

/// `x` at a place between its values.
fn between(x: &[f64], at: f64) -> f64 {
    if at < 0.0 {
        return 0.0;
    }
    let k = at as usize;
    match (x.get(k), x.get(k + 1)) {
        (Some(a), Some(b)) => a + (b - a) * at.fract(),
        _ => 0.0,
    }
}

/// How alike `x` is to itself each lag later, 1 at none.
fn alike(x: &[f64], most: usize) -> Vec<f64> {
    let mean = x.iter().sum::<f64>() / x.len().max(1) as f64;
    let x: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let whole: f64 = x.iter().map(|v| v * v).sum::<f64>().max(1e-12);
    (0..most)
        .map(|lag| {
            if lag >= x.len() {
                return 0.0;
            }
            let shared = x.len() - lag;
            let sum: f64 = x[..shared].iter().zip(&x[lag..]).map(|(a, b)| a * b).sum();
            sum / whole * (x.len() as f64 / shared as f64).min(2.0)
        })
        .collect()
}

fn smoothed(x: &[f64], width: f64) -> Vec<f64> {
    let reach = (width * 3.0).ceil() as i64;
    let kernel: Vec<f64> = (-reach..=reach).map(|k| (-0.5 * (k as f64 / width).powi(2)).exp()).collect();
    (0..x.len() as i64)
        .map(|i| {
            (-reach..=reach)
                .zip(&kernel)
                .map(|(k, w)| usize::try_from(i + k).ok().and_then(|at| x.get(at)).map_or(0.0, |v| v * w))
                .sum()
        })
        .collect()
}

/// The beat's length in frames at each asked moment, and how surely the curve repeats at it.
fn periods(curve: &[f64], rate: f64) -> (Vec<f64>, Vec<f64>) {
    let tempi: Vec<f64> = {
        let count = ((FASTEST_BPM / SLOWEST_BPM).ln() / TEMPO_STEP.ln()).floor() as i32;
        (0..=count).map(|k| SLOWEST_BPM * TEMPO_STEP.powi(k)).collect()
    };
    let frames = |bpm: f64| rate * 60.0 / bpm;
    let half = (HEARD_S * rate / 2.0) as usize;
    let step = (ASKED_S * rate) as usize;
    let most = (frames(SLOWEST_BPM) * 4.0) as usize + 2;
    let asked = curve.len() / step + 1;
    let usual: Vec<f64> =
        tempi.iter().map(|t| (-0.5 * ((t / USUAL_BPM).log2() / USUAL_OCTAVES).powi(2)).exp()).collect();
    let mut plain = Vec::with_capacity(asked);
    let mut scores: Vec<Vec<f64>> = Vec::with_capacity(asked);
    for k in 0..asked {
        let middle = (k * step).clamp(half.min(curve.len() / 2), curve.len().saturating_sub(half).max(curve.len() / 2));
        let part = &curve[middle.saturating_sub(half)..(middle + half).min(curve.len())];
        let like = alike(part, most.min(part.len()));
        // A beat repeats a beat later, and two, three and four: the bar is what sets it apart from half of it.
        let raw: Vec<f64> = tempi
            .iter()
            .map(|&t| {
                let lag = frames(t);
                let near =
                    |lag: f64| (-2..=2).map(|d| between(&like, lag * (1.0 + 0.004 * f64::from(d)))).fold(0.0, f64::max);
                near(lag) * 0.4 + near(lag * 2.0) * 0.25 + near(lag * 3.0) * 0.1 + near(lag * 4.0) * 0.25
            })
            .collect();
        let best = raw.iter().zip(&usual).map(|(r, u)| r * u).fold(1e-9, f64::max);
        scores.push(raw.iter().zip(&usual).map(|(r, u)| (r * u / best).max(1e-3).ln() * 3.0).collect());
        plain.push(raw);
    }
    // The likeliest run of tempi, which may drift and seldom jumps.
    let mut total = scores[0].clone();
    let mut came: Vec<Vec<usize>> = Vec::with_capacity(asked);
    for now in &scores[1..] {
        let (jump, anywhere) =
            total.iter().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
        let reach = ((JUMP_COST / CHANGE_COST).sqrt() / TEMPO_STEP.log2()).ceil() as usize;
        let mut next = Vec::with_capacity(now.len());
        let mut from = Vec::with_capacity(now.len());
        for (i, s) in now.iter().enumerate() {
            let mut best = (jump, anywhere - JUMP_COST);
            for (j, t) in total.iter().enumerate().take((i + reach + 1).min(now.len())).skip(i.saturating_sub(reach)) {
                let moved = (i as f64 - j as f64) * TEMPO_STEP.log2();
                let v = t - CHANGE_COST * moved * moved;
                if v > best.1 {
                    best = (j, v);
                }
            }
            next.push(best.1 + s);
            from.push(best.0);
        }
        total = next;
        came.push(from);
    }
    let mut at = total.iter().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
    let mut path = vec![at];
    for from in came.iter().rev() {
        at = from[at];
        path.push(at);
    }
    path.reverse();
    let sure = path.iter().zip(&plain).map(|(&i, p)| p[i]).collect();
    (path.iter().map(|&i| frames(tempi[i])).collect(), sure)
}

/// The beats of a curve; `None` for one too short to have any.
pub(super) fn track(novelty: &Novelty) -> Option<Tracked> {
    let rate = novelty.rate;
    let curve = smoothed(&novelty.values, 0.012 * rate);
    if (curve.len() as f64) < 3.0 * rate {
        return None;
    }
    let (lengths, sure) = periods(&smoothed(&novelty.values, 0.02 * rate), rate);
    let step = ASKED_S * rate;
    let length_at = |frame: usize| {
        let at = frame as f64 / step;
        let k = (at as usize).min(lengths.len() - 1);
        let next = lengths[(k + 1).min(lengths.len() - 1)];
        // A jump is a jump, and a drift is gone along.
        if (next / lengths[k]).ln().abs() > 0.1 {
            lengths[k]
        } else {
            lengths[k] + (next - lengths[k]) * at.fract().min(1.0)
        }
    };
    let deviation = (curve.iter().map(|v| v * v).sum::<f64>() / curve.len() as f64).sqrt().max(1e-9);
    let mut score = vec![0.0; curve.len()];
    let mut before = vec![usize::MAX; curve.len()];
    for i in 0..curve.len() {
        let length = length_at(i);
        let (near, far) = ((length * 0.5) as usize, (length * 2.0) as usize);
        let mut best = (usize::MAX, 0.0);
        for back in near.max(1)..=far {
            let Some(j) = i.checked_sub(back) else { break };
            let v = score[j] - TIGHTNESS * (back as f64 / length).ln().powi(2);
            if v > best.1 {
                best = (j, v);
            }
        }
        score[i] = curve[i] / deviation + best.1;
        before[i] = best.0;
    }
    let tail = (curve.len() as f64 - length_at(curve.len() - 1)).max(0.0) as usize;
    let mut at = (tail..curve.len()).fold(tail, |a, i| if score[i] > score[a] { i } else { a });
    let mut frames = vec![at];
    while before[at] != usize::MAX {
        at = before[at];
        frames.push(at);
    }
    frames.reverse();
    // Beats led in and out over silence are nobody's.
    let heard = |f: &usize| {
        let reach = length_at(*f) as usize;
        novelty.values[f.saturating_sub(reach)..(f + reach).min(novelty.values.len())]
            .iter()
            .any(|&v| v > deviation * 0.5)
    };
    let first = frames.iter().position(heard)?;
    let last = frames.iter().rposition(heard)?;
    let beats: Vec<f64> = frames[first..=last].iter().map(|&f| refined(&curve, f) / rate).collect();
    let mut steadiness = sure;
    steadiness.sort_unstable_by(f64::total_cmp);
    let confidence = steadiness[steadiness.len() / 2].clamp(0.0, 1.0);
    Some(Tracked { beats: evened(beats), confidence })
}

/// The top of the rise at a frame, between frames.
fn refined(curve: &[f64], at: usize) -> f64 {
    let (Some(a), b, Some(c)) = (at.checked_sub(1).map(|i| curve[i]), curve[at], curve.get(at + 1).copied()) else {
        return at as f64;
    };
    let bend = a - 2.0 * b + c;
    if bend >= -1e-12 { at as f64 } else { at as f64 + (0.5 * (a - c) / bend).clamp(-0.5, 0.5) }
}

/// Beats that keep even time, to within a few milliseconds, on the even time they keep.
fn evened(beats: Vec<f64>) -> Vec<f64> {
    let n = beats.len();
    if n < 8 {
        return beats;
    }
    // The line through most of them, by the middle slope, as a break or a missed hit is no reason to lean.
    let mut slopes: Vec<f64> = (0..n / 2).map(|i| (beats[i + n / 2] - beats[i]) / (n / 2) as f64).collect();
    slopes.sort_unstable_by(f64::total_cmp);
    let slope = slopes[slopes.len() / 2];
    let mut starts: Vec<f64> = beats.iter().enumerate().map(|(i, b)| b - slope * i as f64).collect();
    starts.sort_unstable_by(f64::total_cmp);
    let start = starts[n / 2];
    let mut off: Vec<f64> = beats.iter().enumerate().map(|(i, b)| (b - start - slope * i as f64).abs()).collect();
    off.sort_unstable_by(f64::total_cmp);
    if off[n / 2] < EVEN_S && off[n * 9 / 10] < EVEN_S * 3.0 {
        (0..n).map(|i| start + slope * i as f64).collect()
    } else {
        beats
    }
}
