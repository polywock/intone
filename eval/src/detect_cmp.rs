//! Detection vs reference: notes matched by time overlap, their boundary, pitch and flag
//! differences, "decision flips", and the musical context.
//!
//! Notes are matched one to one by intersection over union > 0.5. A matched pair is a **decision
//! flip** when a boundary, pitch, sibilant boundary or anchor moves past its tolerance, or a flag
//! differs; unmatched notes are flips too. **Agreement coverage** (the headline) is the fraction
//! of the file covered by reference notes matched without a flip.

use crate::notes::{Context, Detection, Note};
use crate::stats::Summary;
use serde::Serialize;
use std::collections::BTreeMap;

/// Flip tolerances.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tolerances {
    pub(crate) onset_ms: f64,
    pub(crate) offset_ms: f64,
    pub(crate) pitch_cents: f64,
    /// Sibilant head end and tail start, ms.
    pub(crate) sibilant_ms: f64,
    pub(crate) anchor_ms: f64,
}

/// The raw errors of matched pairs, kept for pooling across files.
#[derive(Clone, Debug, Default)]
pub(crate) struct Errors {
    pub(crate) onset_ms: Vec<f64>,
    pub(crate) offset_ms: Vec<f64>,
    pub(crate) pitch_cents: Vec<f64>,
    pub(crate) sibilant_ms: Vec<f64>,
    pub(crate) anchor_ms: Vec<f64>,
}

impl Errors {
    /// Appends the errors of `other`.
    pub(crate) fn append(&mut self, other: &Errors) {
        for (dst, src) in [
            (&mut self.onset_ms, &other.onset_ms),
            (&mut self.offset_ms, &other.offset_ms),
            (&mut self.pitch_cents, &other.pitch_cents),
            (&mut self.sibilant_ms, &other.sibilant_ms),
            (&mut self.anchor_ms, &other.anchor_ms),
        ] {
            dst.extend_from_slice(src);
        }
    }
}

/// The most flips a file's comparison describes.
const MAX_FLIP_EXAMPLES: usize = 8;

/// Detection-vs-reference metrics of one file.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct DetectionCmp {
    /// Reference notes (all, silent ones included).
    pub(crate) n_ref: usize,
    pub(crate) n_cand: usize,
    pub(crate) count_delta: i64,
    pub(crate) matched: usize,
    pub(crate) unmatched_ref: usize,
    pub(crate) unmatched_cand: usize,
    /// |Start difference| of matched pairs, ms.
    pub(crate) onset_ms: Summary,
    pub(crate) offset_ms: Summary,
    /// |Pitch-centre difference| of pairs where both have a pitch, cents.
    pub(crate) pitch_cents: Summary,
    /// |Sibilant boundary difference| where both have the boundary, ms.
    pub(crate) sibilant_ms: Summary,
    pub(crate) anchor_ms: Summary,
    /// Matched pairs whose flag differs, per flag.
    pub(crate) flag_disagreements: BTreeMap<String, usize>,
    /// Decision flips (see the module docs).
    pub(crate) flips: usize,
    /// The first few flips, described.
    pub(crate) flip_examples: Vec<String>,
    /// Fraction of the file covered by reference notes matched without a flip.
    pub(crate) coverage: f64,
    #[serde(skip)]
    pub(crate) errors: Errors,
}

/// Intersection over union of the spans `(start, end)` `a` and `b`; 0 when both are empty.
fn iou(a: (f64, f64), b: (f64, f64)) -> f64 {
    let inter = (a.1.min(b.1) - a.0.max(b.0)).max(0.0);
    let union = a.1.max(b.1) - a.0.min(b.0);
    if union > 0.0 { inter / union } else { 0.0 }
}

/// For each span `(start, end)` of `a`, the first of `b` it overlaps by an intersection over union
/// above one half. Both are in order of time.
pub(crate) fn overlap_partners(a: &[(f64, f64)], b: &[(f64, f64)]) -> Vec<Option<usize>> {
    let mut j0 = 0;
    a.iter()
        .map(|&x| {
            while j0 < b.len() && b[j0].1 <= x.0 {
                j0 += 1;
            }
            (j0..b.len()).take_while(|&j| b[j].0 < x.1).find(|&j| iou(x, b[j]) > 0.5)
        })
        .collect()
}

fn describe(n: &Note) -> String {
    let p = n.pitch.map_or("-".to_string(), |p| format!("{p:.0}ct"));
    format!("[{:.3}-{:.3}s {p}]", n.start, n.end)
}

/// Compares candidate detection `c` with reference `r`.
pub(crate) fn compare(r: &Detection, c: &Detection, tol: &Tolerances) -> DetectionCmp {
    let mut out = DetectionCmp {
        n_ref: r.notes.len(),
        n_cand: c.notes.len(),
        count_delta: c.notes.len() as i64 - r.notes.len() as i64,
        ..DetectionCmp::default()
    };
    let spans = |d: &Detection| -> Vec<(f64, f64)> { d.notes.iter().map(|n| (n.start, n.end)).collect() };
    let mut cand_used = vec![false; c.notes.len()];
    let mut examples = Vec::new();
    // Reference spans (seconds) of the notes matched without a flip.
    let mut agreed: Vec<(f64, f64)> = Vec::new();
    for (a, partner) in r.notes.iter().zip(overlap_partners(&spans(r), &spans(c))) {
        let Some(j) = partner else {
            out.unmatched_ref += 1;
            examples.push(format!("reference note {} has no partner", describe(a)));
            continue;
        };
        cand_used[j] = true;
        out.matched += 1;
        let b = &c.notes[j];
        let why = out.add_pair(a, b, tol);
        if why.is_empty() {
            agreed.push((a.start, a.end));
        } else {
            out.flips += 1;
            examples.push(format!("{} vs {}: {}", describe(a), describe(b), why.join(", ")));
        }
    }
    for (b, used) in c.notes.iter().zip(&cand_used) {
        if !used {
            out.unmatched_cand += 1;
            examples.push(format!("candidate note {} has no partner", describe(b)));
        }
    }
    out.flips += out.unmatched_ref + out.unmatched_cand;
    out.flip_examples = examples.into_iter().take(MAX_FLIP_EXAMPLES).collect();
    let e = &out.errors;
    out.onset_ms = Summary::of(&e.onset_ms);
    out.offset_ms = Summary::of(&e.offset_ms);
    out.pitch_cents = Summary::of(&e.pitch_cents);
    out.sibilant_ms = Summary::of(&e.sibilant_ms);
    out.anchor_ms = Summary::of(&e.anchor_ms);
    let covered: f64 = agreed.iter().fold(0.0, |s, (a, b)| s + (b - a));
    out.coverage = if r.duration > 0.0 { (covered / r.duration).min(1.0) } else { 1.0 };
    out
}

impl DetectionCmp {
    /// Adds the errors and flag disagreements of reference note `a` matched with candidate note
    /// `b`; returns what flips the pair, empty when nothing does.
    fn add_pair(&mut self, a: &Note, b: &Note, tol: &Tolerances) -> Vec<String> {
        let e = &mut self.errors;
        let mut why = Vec::new();
        let on = (b.start - a.start).abs() * 1000.0;
        let off = (b.end - a.end).abs() * 1000.0;
        let anc = (b.anchor - a.anchor).abs() * 1000.0;
        e.onset_ms.push(on);
        e.offset_ms.push(off);
        e.anchor_ms.push(anc);
        if on > tol.onset_ms {
            why.push(format!("start moved {on:.1} ms"));
        }
        if off > tol.offset_ms {
            why.push(format!("end moved {off:.1} ms"));
        }
        if anc > tol.anchor_ms {
            why.push(format!("anchor moved {anc:.1} ms"));
        }
        if let (Some(p), Some(q)) = (a.pitch, b.pitch) {
            let d = (q - p).abs();
            e.pitch_cents.push(d);
            if d > tol.pitch_cents {
                why.push(format!("pitch moved {d:.1} ct"));
            }
        }
        for (x, y) in [(a.head_end, b.head_end), (a.tail_start, b.tail_start)] {
            if let (Some(x), Some(y)) = (x, y) {
                let d = (y - x).abs() * 1000.0;
                e.sibilant_ms.push(d);
                if d > tol.sibilant_ms {
                    why.push(format!("sibilant boundary moved {d:.1} ms"));
                }
            }
        }
        for ((name, fa), (_, fb)) in a.flags().into_iter().zip(b.flags()) {
            if fa != fb {
                *self.flag_disagreements.entry(name.to_string()).or_default() += 1;
                why.push(format!("{name} {fa} -> {fb}"));
            }
        }
        why
    }
}

/// Musical-context metrics of one file; only its tempo or key may be missing.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct ContextCmp {
    /// Tuning anchor difference, cents.
    pub(crate) tuning_cents: f64,
    /// Candidate BPM / reference BPM, when both found a tempo.
    pub(crate) bpm_ratio: Option<f64>,
    /// Both found a tempo, or neither.
    pub(crate) tempo_presence_equal: bool,
    /// |Beat time difference| at anchors with the same quarter position, ms.
    pub(crate) beat_ms: Summary,
    pub(crate) unaligned_anchors: usize,
    pub(crate) key_ref: Option<String>,
    pub(crate) key_cand: Option<String>,
    /// Keys match (a key only one build found is not a mismatch).
    pub(crate) key_equal: bool,
    /// Every field is the same.
    pub(crate) identical: bool,
}

/// Compares candidate context `c` with reference `r`.
pub(crate) fn compare_context(r: &Context, c: &Context) -> ContextCmp {
    let (ra, ca) = (r.anchors(), c.anchors());
    let mut beat = Vec::new();
    let mut unaligned = 0;
    for &(q, t) in ra {
        match ca.iter().find(|a| a.0 == q) {
            Some(&(_, t2)) => beat.push((t2 - t).abs() * 1000.0),
            None => unaligned += 1,
        }
    }
    unaligned += ca.iter().filter(|a| !ra.iter().any(|b| b.0 == a.0)).count();
    ContextCmp {
        tuning_cents: (c.tuning_anchor - r.tuning_anchor).abs(),
        bpm_ratio: r.tempo.as_ref().zip(c.tempo.as_ref()).map(|(a, b)| b.bpm / a.bpm),
        tempo_presence_equal: r.tempo.is_some() == c.tempo.is_some(),
        beat_ms: Summary::of(&beat),
        unaligned_anchors: unaligned,
        key_equal: r.key == c.key,
        key_ref: r.key.clone(),
        key_cand: c.key.clone(),
        identical: r == c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::fixtures::doc;

    const TOL: Tolerances =
        Tolerances { onset_ms: 3.0, offset_ms: 3.0, pitch_cents: 5.0, sibilant_ms: 3.0, anchor_ms: 3.0 };

    fn det(notes: &[(f64, f64, Option<f64>)]) -> Detection {
        Detection::parse(&doc(notes)).unwrap()
    }

    #[test]
    fn identical_detections_agree_everywhere() {
        let a = det(&[(0.0, 1.0, None), (1.0, 2.0, Some(6000.0)), (3.0, 4.0, Some(6100.0))]);
        let m = compare(&a, &a, &TOL);
        assert_eq!((m.matched, m.flips, m.count_delta), (3, 0, 0));
        assert_eq!(m.coverage, 0.7);
        assert_eq!(m.onset_ms.max, 0.0);
    }

    #[test]
    fn small_moves_count_and_big_ones_flip() {
        let a = det(&[(0.0, 1.0, Some(6000.0)), (1.0, 2.0, Some(6100.0)), (3.0, 1.0, Some(6200.0))]);
        // Note 0 ends 2 ms late (within tolerance); note 1 is 8 ct sharp (a flip); note 2 is split.
        let b = det(&[
            (0.0, 1.002, Some(6000.0)),
            (1.002, 1.998, Some(6108.0)),
            (3.0, 0.7, Some(6200.0)),
            (3.7, 0.3, Some(6250.0)),
        ]);
        let m = compare(&a, &b, &TOL);
        assert_eq!((m.matched, m.unmatched_ref, m.unmatched_cand), (3, 0, 1));
        // Note 2 matches the longer half but its end moved by 300 ms.
        assert_eq!(m.flips, 3);
        assert!((m.offset_ms.max - 300.0).abs() < 1e-6);
        assert!((m.pitch_cents.max - 8.0).abs() < 1e-9);
        assert!((m.coverage - 0.1).abs() < 1e-9, "{}", m.coverage);
        assert_eq!(m.count_delta, 1);
    }

    #[test]
    fn flags_are_compared() {
        let a = det(&[(0.0, 1.0, Some(6000.0))]);
        let mut v = doc(&[(0.0, 1.0, Some(6000.0))]);
        v["notes"][0]["split_from_breath"] = serde_json::json!(true);
        let b = Detection::parse(&v).unwrap();
        let m = compare(&a, &b, &TOL);
        assert_eq!(m.flips, 1);
        assert_eq!(m.flag_disagreements.get("split_from_breath"), Some(&1));
    }

    #[test]
    fn context_differences() {
        let a = det(&[]).context;
        let mut b = a.clone();
        b.tuning_anchor += 2.0;
        let tempo = b.tempo.as_mut().unwrap();
        tempo.bpm = 121.2;
        tempo.anchors[1].1 += 0.004;
        b.key = Some("A Minor".into());
        let m = compare_context(&a, &b);
        assert_eq!(m.tuning_cents, 2.0);
        assert!((m.bpm_ratio.unwrap() - 1.01).abs() < 1e-9);
        assert!((m.beat_ms.max - 4.0).abs() < 1e-6);
        assert!(m.tempo_presence_equal && !m.key_equal && !m.identical);
        assert!(compare_context(&a, &a).identical);
    }

    #[test]
    fn a_tempo_only_one_build_found_leaves_the_key_compared_by_itself() {
        let a = det(&[]).context;
        let no_tempo = Context { tempo: None, ..a.clone() };
        let m = compare_context(&a, &no_tempo);
        assert!(!m.tempo_presence_equal && !m.identical);
        assert_eq!((m.bpm_ratio, m.beat_ms.n, m.unaligned_anchors), (None, 0, 3));
        assert!(m.key_equal, "the same key is no mismatch");
        let no_key = Context { key: None, ..no_tempo };
        let m = compare_context(&a, &no_key);
        assert_eq!((m.key_equal, m.key_ref.as_deref(), m.key_cand), (false, Some("C Major"), None));
    }
}
