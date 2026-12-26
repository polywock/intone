//! Detection vs synthetic ground truth: note F-measure (matched by onset and pitch), pitch error
//! of matched notes, sibilant IoU on a 1 ms grid, and tuning error (wrapped to ±50 cents).
//! Tempo and key are reported but not scored.

use crate::notes::Detection;
use crate::stats::Summary;
use notebend_testkit::synth::GroundTruth;
use serde::Serialize;
use std::fmt;

/// The score of one detection of one scenario.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct TruthScore {
    pub(crate) n_truth: usize,
    pub(crate) n_detected: usize,
    pub(crate) matched: usize,
    pub(crate) precision: f64,
    pub(crate) recall: f64,
    /// Note F-measure (onset and pitch).
    pub(crate) f_measure: f64,
    pub(crate) onset_f_measure: f64,
    pub(crate) onset_ms: Summary,
    pub(crate) pitch_cents: Summary,
    /// Median signed pitch error, cents.
    pub(crate) pitch_bias_cents: f64,
    /// Sibilant span IoU, when the scenario has sibilants.
    pub(crate) sibilant_iou: Option<f64>,
    pub(crate) tuning_error_cents: f64,
    /// Detected BPM / true BPM.
    pub(crate) bpm_ratio: Option<f64>,
    /// The detected key equals the true one.
    pub(crate) key_correct: Option<bool>,
    /// |Pitch error| of each matched note, cents.
    #[serde(skip)]
    pub(crate) pitch_errors: Vec<f64>,
    /// |Onset error| of each matched note, ms.
    #[serde(skip)]
    pub(crate) onset_errors: Vec<f64>,
}

/// One-to-one matches of true onsets `a` and detected onsets `b` within `tol` where `ok(i, j)`,
/// closest first. An onset is a `(word start, voiced start)` pair; the distance is the smaller
/// difference, since a note may start at its consonant or after a sibilant head.
fn match_onsets(
    a: &[(f64, f64)],
    b: &[(f64, f64)],
    tol: f64,
    ok: impl Fn(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            let d = onset_distance(*x, *y);
            if d <= tol && ok(i, j) {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
    let (mut ua, mut ub) = (vec![false; a.len()], vec![false; b.len()]);
    let mut out = Vec::new();
    for (_, i, j) in pairs {
        if !ua[i] && !ub[j] {
            ua[i] = true;
            ub[j] = true;
            out.push((i, j));
        }
    }
    out
}

fn onset_distance(t: (f64, f64), d: (f64, f64)) -> f64 {
    (t.0 - d.0).abs().min((t.1 - d.1).abs())
}

fn f_measure(matched: usize, n_ref: usize, n_est: usize) -> (f64, f64, f64) {
    let p = if n_est > 0 { matched as f64 / n_est as f64 } else { 0.0 };
    let r = if n_ref > 0 { matched as f64 / n_ref as f64 } else { 0.0 };
    let f = if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 };
    (p, r, f)
}

/// Scores `det` against `truth`, with onset tolerance (ms) and pitch tolerance (cents).
pub(crate) fn score(truth: &GroundTruth, det: &Detection, onset_tol_ms: f64, pitch_tol_cents: f64) -> TruthScore {
    let sung: Vec<_> = det.voiced().collect();
    let t_on: Vec<(f64, f64)> =
        truth.notes.iter().map(|n| (n.consonant.as_ref().map_or(n.start_s, |c| c.start_s), n.start_s)).collect();
    let d_on: Vec<(f64, f64)> = sung.iter().map(|n| (n.start, n.voiced_start())).collect();
    let tol = onset_tol_ms / 1000.0;
    let pitch_ok =
        |i: usize, j: usize| sung[j].pitch.is_some_and(|p| (p - truth.notes[i].cents).abs() <= pitch_tol_cents);
    let m = match_onsets(&t_on, &d_on, tol, pitch_ok);
    let mo = match_onsets(&t_on, &d_on, tol, |_, _| true);
    let (precision, recall, f) = f_measure(m.len(), t_on.len(), d_on.len());
    let (_, _, fo) = f_measure(mo.len(), t_on.len(), d_on.len());
    let onset: Vec<f64> = m.iter().map(|&(i, j)| onset_distance(t_on[i], d_on[j]) * 1000.0).collect();
    let signed: Vec<f64> = m.iter().filter_map(|&(i, j)| Some(sung[j].pitch? - truth.notes[i].cents)).collect();
    let abs: Vec<f64> = signed.iter().map(|e| e.abs()).collect();

    // Sibilant IoU on a 1 ms grid.
    let steps = (truth.duration_s * 1000.0).ceil() as usize + 1;
    let mut grid_t = vec![false; steps];
    let mut grid_d = vec![false; steps];
    let mark = |g: &mut [bool], a: f64, b: f64| {
        let (i, j) = (((a * 1000.0).round().max(0.0)) as usize, ((b * 1000.0).round().max(0.0) as usize).min(g.len()));
        for x in g.iter_mut().take(j).skip(i) {
            *x = true;
        }
    };
    for s in &truth.sibilants {
        mark(&mut grid_t, s.start_s, s.end_s);
    }
    for n in &det.notes {
        for (a, b) in n.sibilant_spans() {
            mark(&mut grid_d, a, b);
        }
    }
    let inter = grid_t.iter().zip(&grid_d).filter(|(a, b)| **a && **b).count();
    let union = grid_t.iter().zip(&grid_d).filter(|(a, b)| **a || **b).count();
    let sibilant_iou =
        (!truth.sibilants.is_empty()).then_some(if union > 0 { inter as f64 / union as f64 } else { 0.0 });

    let ctx = &det.context;
    let tuning = (ctx.tuning_a440 - truth.tuning_cents).rem_euclid(100.0);
    TruthScore {
        n_truth: t_on.len(),
        n_detected: d_on.len(),
        matched: m.len(),
        precision,
        recall,
        f_measure: f,
        onset_f_measure: fo,
        onset_ms: Summary::of(&onset),
        pitch_cents: Summary::of(&abs),
        pitch_bias_cents: crate::stats::median(&signed).unwrap_or(0.0),
        sibilant_iou,
        tuning_error_cents: tuning.min(100.0 - tuning),
        bpm_ratio: truth.bpm.zip(ctx.tempo.as_ref()).map(|(b, t)| t.bpm / b),
        key_correct: truth.key.as_ref().zip(ctx.key.as_ref()).map(|(t, k)| k == t),
        pitch_errors: abs,
        onset_errors: onset,
    }
}

/// Scores pooled over scenarios.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct TruthSummary {
    pub(crate) scenarios: usize,
    /// Mean note F-measure.
    pub(crate) mean_f_measure: f64,
    pub(crate) mean_onset_f_measure: f64,
    /// |Pitch error| of every matched note, cents.
    pub(crate) pitch_cents: Summary,
    /// Mean sibilant IoU over scenarios with sibilants.
    pub(crate) mean_sibilant_iou: f64,
    pub(crate) mean_tuning_error_cents: f64,
    pub(crate) max_tuning_error_cents: f64,
    pub(crate) keys_correct: KeyTally,
}

/// Keys found, out of the scenarios with a key; serializes as `found/with`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeyTally {
    pub(crate) correct: usize,
    pub(crate) of: usize,
}

impl fmt::Display for KeyTally {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.correct, self.of)
    }
}

impl Serialize for KeyTally {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// Pools `scores`.
pub(crate) fn summarize<'a>(scores: impl Iterator<Item = &'a TruthScore>) -> TruthSummary {
    let v: Vec<&TruthScore> = scores.collect();
    let mean = |f: &dyn Fn(&TruthScore) -> Option<f64>| {
        crate::stats::mean(&v.iter().filter_map(|s| f(s)).collect::<Vec<_>>()).unwrap_or(0.0)
    };
    let pitch: Vec<f64> = v.iter().flat_map(|s| s.pitch_errors.iter().copied()).collect();
    let keys: Vec<bool> = v.iter().filter_map(|s| s.key_correct).collect();
    TruthSummary {
        scenarios: v.len(),
        mean_f_measure: mean(&|s| Some(s.f_measure)),
        mean_onset_f_measure: mean(&|s| Some(s.onset_f_measure)),
        pitch_cents: Summary::of(&pitch),
        mean_sibilant_iou: mean(&|s| s.sibilant_iou),
        mean_tuning_error_cents: mean(&|s| Some(s.tuning_error_cents)),
        max_tuning_error_cents: v.iter().map(|s| s.tuning_error_cents).fold(0.0, f64::max),
        keys_correct: KeyTally { correct: keys.iter().filter(|&&k| k).count(), of: keys.len() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::synth::{render, scenario};
    use serde_json::{Value, json};

    /// A notes document reproducing `truth` exactly.
    fn perfect(truth: &GroundTruth) -> Value {
        let sr = 1000.0;
        let mut notes = Vec::new();
        let mut t = 0.0;
        let mut push = |a: f64, b: f64, pitch: Option<f64>, head: f64| {
            notes.push(json!({"start": (a * sr).round(), "count": ((b - a) * sr).round(), "silent": pitch.is_none(),
                "pitch_cents": pitch, "anchor": 0, "split_from_pitch": false, "split_from_breath": false,
                "sibilant": {"start_sibilant_end": (head > 0.0).then(|| (head * sr).round()), "end_sibilant_start": null, "wholly_sibilant": false, "has_sibilant_item": head > 0.0}}));
        };
        for n in &truth.notes {
            let start = n.consonant.as_ref().map_or(n.start_s, |c| c.start_s);
            if start > t + 1e-9 {
                push(t, start, None, 0.0);
            }
            push(start, n.end_s, Some(n.cents.round()), n.start_s - start);
            t = n.end_s;
        }
        push(t, truth.duration_s, None, 0.0);
        json!({"schema_version": 2, "sr": 1000, "duration_s": truth.duration_s, "notes": notes,
               "context": {"tuning_anchor": 6000.0 + truth.tuning_cents, "tuning_cents_from_a440": truth.tuning_cents,
                           "tempo_bpm": null, "key": truth.key, "tempo": null}})
    }

    #[test]
    fn a_perfect_detection_scores_one() {
        let truth = render(&scenario("alto_phrase_22k").unwrap()).truth;
        let det = Detection::parse(&perfect(&truth)).unwrap();
        let s = score(&truth, &det, 50.0, 50.0);
        assert_eq!((s.f_measure, s.onset_f_measure, s.matched), (1.0, 1.0, truth.notes.len()));
        assert!(s.pitch_cents.max <= 0.5 && s.onset_ms.max < 1.0, "{s:?}");
        assert!(s.sibilant_iou.unwrap() > 0.97, "{:?}", s.sibilant_iou);
        assert_eq!(s.tuning_error_cents, 0.0);
        assert_eq!(s.key_correct, Some(true));
    }

    #[test]
    fn errors_lower_the_score() {
        let truth = render(&scenario("bass_scale").unwrap()).truth;
        let mut v = perfect(&truth);
        // Shift one pitch by 60 ct (past the 50-ct tolerance) and one start by 80 ms.
        let sung: Vec<usize> = (0..v["notes"].as_array().unwrap().len())
            .filter(|&i| !v["notes"][i]["silent"].as_bool().unwrap())
            .collect();
        let p = v["notes"][sung[2]]["pitch_cents"].as_f64().unwrap();
        v["notes"][sung[2]]["pitch_cents"] = json!(p + 60.0);
        let st = v["notes"][sung[4]]["start"].as_f64().unwrap();
        v["notes"][sung[4]]["start"] = json!(st + 80.0);
        v["context"]["tuning_cents_from_a440"] = json!(-48.0);
        v["context"]["tuning_anchor"] = json!(5952.0);
        let det = Detection::parse(&v).unwrap();
        let s = score(&truth, &det, 50.0, 50.0);
        let n = truth.notes.len();
        assert_eq!(s.matched, n - 2);
        assert_eq!(s.onset_f_measure, (n as f64 - 1.0) / n as f64);
        assert_eq!(s.tuning_error_cents, 48.0);
        let sum = summarize([&s, &s].into_iter());
        assert_eq!(sum.scenarios, 2);
        let (found, with_key) = (usize::from(s.key_correct == Some(true)), usize::from(s.key_correct.is_some()));
        assert_eq!(sum.keys_correct, KeyTally { correct: 2 * found, of: 2 * with_key });
        assert_eq!(serde_json::to_value(KeyTally { correct: 3, of: 5 }).unwrap(), json!("3/5"));
        assert!((sum.mean_f_measure - s.f_measure).abs() < 1e-12);
    }
}
