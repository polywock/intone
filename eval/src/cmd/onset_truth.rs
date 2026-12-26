//! `notebend-eval onset-truth`: scores the note onsets of builds against timed speech
//! (`corpus/onset_truth.json`, or the subset in `testdata/cases/onset_truth.json`).
//!
//! Each build runs `notes --json --no-cache` on every clip at every rate; the start of each note
//! that is neither silent nor wholly sibilant is a detected onset. Truth onsets are matched to
//! detected ones one to one, nearest pair first, within ±60 ms ([`WINDOW_S`]). Acoustic truths
//! (tiers `gold` and `acoustic`) are matched before alignment-derived ones, so the latter cannot
//! take a note from them. The tiers:
//!
//! * **gold**: the acoustic onset of a word starting with its first voiced sound (a vowel or a
//!   sonorant: `is_gold` in `tools/corpus/common.py`);
//! * **acoustic**: the other acoustic onsets (voiced plosives);
//! * **alignment**: the alignment-derived truth of a connected word (about ±45 ms: recall only).
//!
//! An acoustic truth's time is its onset under one definition (`energy_*`: where the envelope
//! reaches that many dB below the island's peak; `voicing`: where YIN voicing starts). Per tier:
//! recall, the signed error (detected minus truth: mean and median), the |error|'s median, 95th
//! percentile and mean, and the unmatched detected onsets per truth word (**extra notes per word**).
//!
//! Each later `--bin` is compared with the first, truth by truth, over each tier and the gold tier
//! per rate: the truths only one of them matches; of those both match, how many moved
//! (later, earlier) and came closer or went farther (by more than [`SAME_S`]); and the mean change
//! in |error|, with a 90 % bootstrap interval over clips (a clip's words, and its copies at both
//! rates, are not independent).

use crate::accuracy::OnsetTruth;
use crate::cli::OnsetTruthArgs;
use crate::run;
use crate::stats::{Interval, resamples};
use crate::tempo::{Build, notes_document};
use notebend_testkit::fsx;
use notebend_testkit::stats::percentile_sorted;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The match window, seconds: a detected onset within this of a truth onset can match it.
const WINDOW_S: f64 = 0.060;
/// Errors and |errors| of two builds within this (seconds) are the same.
const SAME_S: f64 = 0.0005;
/// The acoustic onset definitions of the truth file.
pub const TRUTH_KEYS: [&str; 5] = ["energy_15", "energy_20", "energy_25", "energy_30", "voicing"];
/// Initials whose first voiced sound is the word's onset (`SONORANT_INITIALS` in `common.py`).
const SONORANT_INITIALS: [&str; 5] = ["vowel", "nasal", "liquid", "glide", "sonorant_zh"];

/// An onset-truth file (`onset_truth.py`'s schema), as far as the scoring reads it.
#[derive(Deserialize)]
struct TruthFile {
    clips: Vec<Clip>,
}

#[derive(Deserialize)]
struct Clip {
    id: String,
    words: Vec<Word>,
    /// By rate (`"44100"`): the file, relative to the truth's root.
    files: BTreeMap<String, ClipFile>,
}

#[derive(Deserialize)]
struct ClipFile {
    file: PathBuf,
}

#[derive(Deserialize)]
struct Word {
    initial: String,
    #[serde(default)]
    truth_source: Option<String>,
    #[serde(default)]
    truth: Option<f64>,
    /// Acoustic onsets by definition (`null` where not measured).
    #[serde(default)]
    acoustic: Option<BTreeMap<String, Value>>,
}

/// A truth word's tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Gold,
    Acoustic,
    Alignment,
}

impl Word {
    fn tier(&self) -> Option<Tier> {
        match self.truth_source.as_deref() {
            Some("acoustic") if SONORANT_INITIALS.contains(&self.initial.as_str()) => Some(Tier::Gold),
            Some("acoustic") => Some(Tier::Acoustic),
            Some("alignment_interp") => Some(Tier::Alignment),
            _ => None,
        }
    }

    /// The truth time by definition `key`: the acoustic onset for an acoustic truth, the truth
    /// otherwise.
    fn time(&self, key: &str) -> Option<f64> {
        if self.truth_source.as_deref() == Some("acoustic") {
            return self.acoustic.as_ref()?.get(key)?.as_f64();
        }
        self.truth
    }
}

/// Detected onsets of a notes document: the sorted starts of notes that are neither silent nor
/// wholly sibilant.
fn onsets(doc: &Value) -> Result<Vec<f64>, String> {
    let notes = doc["notes"].as_array().ok_or("a notes document without notes")?;
    let mut v = Vec::new();
    for n in notes {
        let silent = n["silent"].as_bool().ok_or("a note without `silent`")?;
        let sibilant = n["sibilant"]["wholly_sibilant"].as_bool().ok_or("a note without `wholly_sibilant`")?;
        if !silent && !sibilant {
            v.push(n["start_s"].as_f64().ok_or("a note without `start_s`")?);
        }
    }
    v.sort_by(f64::total_cmp);
    Ok(v)
}

/// Greedy one-to-one matching of `truths` (word, time) to the sorted onsets `det` not in `taken`:
/// nearest pair first (then lower word, then lower onset). A truth at `t` takes an onset in
/// `[t - W, t + W)`.
fn matching(truths: &[(usize, f64)], det: &[f64], taken: &mut [bool]) -> BTreeMap<usize, usize> {
    let mut pairs = Vec::new();
    for &(wi, t) in truths {
        let lo = det.partition_point(|&d| d < t - WINDOW_S);
        let hi = det.partition_point(|&d| d < t + WINDOW_S);
        pairs.extend((lo..hi).map(|ni| ((det[ni] - t).abs(), wi, ni)));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut out = BTreeMap::new();
    for (_, wi, ni) in pairs {
        if !out.contains_key(&wi) && !taken[ni] {
            out.insert(wi, ni);
            taken[ni] = true;
        }
    }
    out
}

/// One truth word, matched: its error (detected minus truth, seconds), `None` for a miss.
#[derive(Clone, Copy, Debug)]
struct Rec {
    /// The word's index in its clip.
    word: usize,
    tier: Tier,
    err: Option<f64>,
}

/// Matches one file: a record per truth word with a time, and the detected onsets left unmatched.
fn score_file(clip: &Clip, det: &[f64], key: &str) -> (Vec<Rec>, usize) {
    let mut taken = vec![false; det.len()];
    let mut recs = Vec::new();
    for tiers in [&[Tier::Gold, Tier::Acoustic][..], &[Tier::Alignment]] {
        let truths: Vec<(usize, f64)> = clip
            .words
            .iter()
            .enumerate()
            .filter(|(_, w)| w.tier().is_some_and(|t| tiers.contains(&t)))
            .filter_map(|(i, w)| Some((i, w.time(key)?)))
            .collect();
        let m = matching(&truths, det, &mut taken);
        for &(wi, t) in &truths {
            let tier = clip.words[wi].tier().expect("a truth word has a tier");
            recs.push(Rec { word: wi, tier, err: m.get(&wi).map(|&ni| det[ni] - t) });
        }
    }
    let unmatched = det.len() - taken.iter().filter(|&&t| t).count();
    (recs, unmatched)
}

/// Scores of some truth words; NaN where nothing is measured.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct OnsetSummary {
    /// Truth words, and those matched.
    pub n: usize,
    /// The truth words matched.
    pub hits: usize,
    /// `hits / n`.
    pub recall: f64,
    /// Mean of detected minus truth, ms.
    pub bias_ms: f64,
    /// Median of detected minus truth, ms.
    pub median_ms: f64,
    /// Median of |detected minus truth|, ms.
    pub abs_p50_ms: f64,
    /// 95th percentile of |detected minus truth|, ms.
    pub abs_p95_ms: f64,
    /// Mean of |detected minus truth|, ms.
    pub abs_mean_ms: f64,
}

impl OnsetSummary {
    fn of(recs: &[Rec]) -> OnsetSummary {
        let errs: Vec<f64> = recs.iter().filter_map(|r| r.err).collect();
        let mut sorted = errs.clone();
        sorted.sort_by(f64::total_cmp);
        let mut abs: Vec<f64> = errs.iter().map(|e| e.abs()).collect();
        abs.sort_by(f64::total_cmp);
        let pct = |s: &[f64], p: f64| if s.is_empty() { f64::NAN } else { 1000.0 * percentile_sorted(s, p) };
        let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { 1000.0 * v.iter().sum::<f64>() / v.len() as f64 };
        OnsetSummary {
            n: recs.len(),
            hits: errs.len(),
            recall: if recs.is_empty() { f64::NAN } else { errs.len() as f64 / recs.len() as f64 },
            bias_ms: mean(&errs),
            median_ms: pct(&sorted, 50.0),
            abs_p50_ms: pct(&abs, 50.0),
            abs_p95_ms: pct(&abs, 95.0),
            abs_mean_ms: mean(&abs),
        }
    }

    /// Its line of the printed table.
    fn row(&self, name: &str) -> String {
        format!(
            "  {name:38} {:4}/{:<4} {:5.1}%  bias {:+6.1}  med {:+6.1}  |e| p50 {:5.1}  p95 {:5.1}  mean {:5.1}",
            self.hits,
            self.n,
            100.0 * self.recall,
            self.bias_ms,
            self.median_ms,
            self.abs_p50_ms,
            self.abs_p95_ms,
            self.abs_mean_ms
        )
    }
}

/// A build's scores under one truth definition.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TierScores {
    /// The gold tier: acoustic onsets of vowel- or sonorant-initial words.
    pub gold: OnsetSummary,
    /// The other acoustic onsets (voiced plosives).
    pub acoustic: OnsetSummary,
    /// Gold and acoustic together.
    pub gold_acoustic: OnsetSummary,
    /// The alignment-derived truths of connected words.
    pub alignment: OnsetSummary,
    /// The gold tier per rate.
    pub gold_by_rate: BTreeMap<String, OnsetSummary>,
    /// Unmatched detected onsets per truth word (all clip words, with or without a truth).
    pub unmatched_per_word: f64,
    /// Detected onsets per truth word.
    pub notes_per_word: f64,
}

/// Detected onsets by clip index and rate.
type Detected = BTreeMap<(usize, String), Vec<f64>>;

/// The scores of the detected onsets `det` under definition `key`.
fn tier_scores(clips: &[Clip], det: &Detected, key: &str) -> TierScores {
    let mut by_tier: BTreeMap<&str, Vec<Rec>> = BTreeMap::new();
    let mut gold_by_rate: BTreeMap<String, Vec<Rec>> = BTreeMap::new();
    let (mut unmatched, mut notes, mut words) = (0, 0, 0);
    for ((ci, rate), d) in det {
        let (recs, u) = score_file(&clips[*ci], d, key);
        unmatched += u;
        notes += d.len();
        words += clips[*ci].words.len();
        for r in recs {
            let name = match r.tier {
                Tier::Gold => "gold",
                Tier::Acoustic => "acoustic",
                Tier::Alignment => "alignment",
            };
            by_tier.entry(name).or_default().push(r);
            if r.tier != Tier::Alignment {
                by_tier.entry("gold+acoustic").or_default().push(r);
            }
            if r.tier == Tier::Gold {
                gold_by_rate.entry(rate.clone()).or_default().push(r);
            }
        }
    }
    let of = |t: &str| OnsetSummary::of(by_tier.get(t).map_or(&[][..], Vec::as_slice));
    let per_word = |x: usize| if words == 0 { f64::NAN } else { x as f64 / words as f64 };
    TierScores {
        gold: of("gold"),
        acoustic: of("acoustic"),
        gold_acoustic: of("gold+acoustic"),
        alignment: of("alignment"),
        gold_by_rate: gold_by_rate.iter().map(|(r, v)| (r.clone(), OnsetSummary::of(v))).collect(),
        unmatched_per_word: per_word(unmatched),
        notes_per_word: per_word(notes),
    }
}

/// `build`'s onsets on the truth file `truth` (files relative to `root`) at `rates`, scored under
/// each of `keys`; notes documents under `out/<build>/`.
pub(crate) fn scores(
    build: &Build,
    truth: &Path,
    root: &Path,
    rates: &[&str],
    keys: &[&str],
    out: &Path,
    jobs: usize,
) -> Result<OnsetTruth, String> {
    let tf = read_truth(truth, keys)?;
    let detected = detect(build, &tf, truth, root, rates, out, jobs)?;
    Ok(onset_truth(&tf, &detected, keys))
}

/// The truth file `truth`, once `keys` are known definitions.
fn read_truth(truth: &Path, keys: &[&str]) -> Result<TruthFile, String> {
    if let Some(k) = keys.iter().find(|k| !TRUTH_KEYS.contains(k)) {
        return Err(format!("onset-truth: no truth definition {k:?} (one of {})", TRUTH_KEYS.join(", ")));
    }
    fsx::read_json(truth)
}

/// The scores of the detected onsets `det` under each of `keys`.
fn onset_truth(tf: &TruthFile, det: &Detected, keys: &[&str]) -> OnsetTruth {
    OnsetTruth {
        clips: tf.clips.len(),
        files: det.len(),
        by_truth: keys.iter().map(|&k| (k.to_string(), tier_scores(&tf.clips, det, k))).collect(),
    }
}

/// `build`'s onsets on every clip of `tf` at `rates`; notes documents under `out/<build>/`.
fn detect(
    build: &Build,
    tf: &TruthFile,
    truth: &Path,
    root: &Path,
    rates: &[&str],
    out: &Path,
    jobs: usize,
) -> Result<Detected, String> {
    let runs: Vec<(usize, String, PathBuf)> = tf
        .clips
        .iter()
        .enumerate()
        .flat_map(|(ci, c)| {
            rates.iter().filter_map(move |&r| c.files.get(r).map(|f| (ci, r.to_string(), root.join(&f.file))))
        })
        .collect();
    if runs.is_empty() {
        return Err(format!("{}: no clip at the rates {}", truth.display(), rates.join(", ")));
    }
    let dir = out.join(&build.label);
    fsx::create_dir_all(&dir)?;
    run::par_map(&runs, jobs, |(ci, rate, audio)| {
        let notes = dir.join(format!("{}.{rate}.json", tf.clips[*ci].id));
        match notes_document(&build.binary, audio, &notes)? {
            Ok(doc) => Ok(((*ci, rate.clone()), onsets(&doc).map_err(fsx::at(&notes))?)),
            Err(failure) => Err(format!("{}: {failure}", audio.display())),
        }
    })
    .into_iter()
    .collect()
}

/// A build's onsets against another's over some of the truths, truth by truth.
#[derive(Debug, Serialize)]
struct PairedOnsets {
    build: String,
    against: String,
    /// The truth definition.
    truth: String,
    /// The truths compared: a tier, or the gold tier at one rate (`gold 44100`).
    subset: String,
    /// Truths both builds match.
    both: usize,
    /// Truths only the build matches, and only the other.
    only_build: usize,
    only_against: usize,
    /// Of those both match: matched closer to the truth than the other's onset, farther, and as
    /// close (within [`SAME_S`]).
    closer: usize,
    farther: usize,
    same: usize,
    /// Of those both match: matched later and earlier than the other's onset.
    later: usize,
    earlier: usize,
    /// The mean over the truths both match of the build's |error| minus the other's, ms (negative:
    /// the build is closer), with its interval over clips.
    mean_abs_change_ms: Interval,
}

/// The truth words of every file, matched: by (clip index, rate, word).
fn records<'a>(clips: &[Clip], det: &'a Detected, key: &str) -> BTreeMap<(usize, &'a str, usize), Rec> {
    det.iter()
        .flat_map(|((ci, rate), d)| {
            score_file(&clips[*ci], d, key).0.into_iter().map(move |r| ((*ci, rate.as_str(), r.word), r))
        })
        .collect()
}

/// `b`'s onsets (build `build`) against `a`'s (build `against`) under definition `key`.
fn paired(clips: &[Clip], b: &Detected, a: &Detected, key: &str, build: &str, against: &str) -> Vec<PairedOnsets> {
    let (rb, ra) = (records(clips, b, key), records(clips, a, key));
    let rates: BTreeSet<&str> = ra.keys().map(|k| k.1).collect();
    let mut subsets = vec![("gold".to_string(), Tier::Gold, None)];
    subsets.extend(rates.iter().map(|&r| (format!("gold {r}"), Tier::Gold, Some(r))));
    subsets.push(("acoustic".into(), Tier::Acoustic, None));
    subsets.push(("alignment".into(), Tier::Alignment, None));
    subsets
        .into_iter()
        .map(|(subset, tier, rate)| {
            let (mut only_build, mut only_against) = (0, 0);
            // Per truth both match: its clip, the build's error and the other's.
            let mut both = Vec::new();
            for (k, x) in &ra {
                let Some(y) = rb.get(k).filter(|_| x.tier == tier && rate.is_none_or(|r| r == k.1)) else {
                    continue;
                };
                match (y.err, x.err) {
                    (Some(eb), Some(ea)) => both.push((k.0, eb, ea)),
                    (Some(_), None) => only_build += 1,
                    (None, Some(_)) => only_against += 1,
                    (None, None) => {}
                }
            }
            let count = |f: &dyn Fn(f64, f64) -> bool| both.iter().filter(|&&(_, eb, ea)| f(eb, ea)).count();
            let change = |eb: f64, ea: f64| eb.abs() - ea.abs();
            // |error| change summed and counted per clip, for the interval over clips.
            let mut by_clip: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
            for &(ci, eb, ea) in &both {
                let c = by_clip.entry(ci).or_default();
                c.0 += change(eb, ea);
                c.1 += 1;
            }
            let by_clip: Vec<(f64, usize)> = by_clip.into_values().collect();
            let mean_ms = |idx: &[usize]| {
                let (sum, n) = idx.iter().fold((0.0, 0), |(s, n), &i| (s + by_clip[i].0, n + by_clip[i].1));
                if n == 0 { f64::NAN } else { 1000.0 * sum / n as f64 }
            };
            PairedOnsets {
                build: build.into(),
                against: against.into(),
                truth: key.into(),
                subset,
                both: both.len(),
                only_build,
                only_against,
                closer: count(&|eb, ea| change(eb, ea) < -SAME_S),
                farther: count(&|eb, ea| change(eb, ea) > SAME_S),
                same: count(&|eb, ea| change(eb, ea).abs() <= SAME_S),
                later: count(&|eb, ea| eb - ea > SAME_S),
                earlier: count(&|eb, ea| eb - ea < -SAME_S),
                mean_abs_change_ms: Interval::of(by_clip.len(), &resamples(by_clip.len()), mean_ms),
            }
        })
        .collect()
}

impl PairedOnsets {
    /// Its line of the printed comparison.
    fn row(&self) -> String {
        let i = &self.mean_abs_change_ms;
        format!(
            "  {:12} both {:4}  closer {:3} farther {:3} same {:4}  later {:3} earlier {:3}  \
             mean change of |e| {:+.2} ms [{:+.2}, {:+.2}]  matched only by {} {}, only by {} {}",
            self.subset,
            self.both,
            self.closer,
            self.farther,
            self.same,
            self.later,
            self.earlier,
            i.value,
            i.ci90[0],
            i.ci90[1],
            self.build,
            self.only_build,
            self.against,
            self.only_against
        )
    }
}

#[derive(Serialize)]
struct ReportDoc<'a> {
    truth: &'a Path,
    root: &'a Path,
    rates: &'a [String],
    window_s: f64,
    builds: Vec<BuildReport<'a>>,
    /// Each later build against the first.
    paired: Vec<PairedOnsets>,
}

#[derive(Serialize)]
struct BuildReport<'a> {
    #[serde(flatten)]
    build: &'a Build,
    clips: usize,
    files: usize,
    by_truth: &'a BTreeMap<String, TierScores>,
}

/// `onset-truth`: scores every `--bin`, and compares each later one with the first.
pub(crate) fn run(args: &OnsetTruthArgs) -> Result<ExitCode, String> {
    let OnsetTruthArgs { bin, truth, root, rates, truth_keys, out, jobs } = args;
    let root = match root {
        Some(r) => r.clone(),
        None => truth.parent().map(Path::to_path_buf).unwrap_or_default(),
    };
    let rate_names: Vec<&str> = rates.iter().map(String::as_str).collect();
    let keys: Vec<&str> = truth_keys.iter().map(String::as_str).collect();
    let builds = Build::all(bin)?;
    let tf = read_truth(truth, &keys)?;
    let mut detected = Vec::new();
    for b in &builds {
        detected.push(detect(b, &tf, truth, &root, &rate_names, out, jobs.get())?);
    }
    let results: Vec<OnsetTruth> = detected.iter().map(|d| onset_truth(&tf, d, &keys)).collect();
    let mut all_paired = Vec::new();
    for key in &keys {
        println!("TRUTH = {key}");
        for (b, r) in builds.iter().zip(&results) {
            let t = &r.by_truth[*key];
            println!("[{}] {} clips, {} files", b.label, r.clips, r.files);
            for (name, s) in [
                ("gold ALL", &t.gold),
                ("acoustic ALL", &t.acoustic),
                ("gold+acoustic ALL", &t.gold_acoustic),
                ("alignment ALL", &t.alignment),
            ] {
                if s.n > 0 {
                    println!("{}", s.row(name));
                }
            }
            for (rate, s) in &t.gold_by_rate {
                println!("{}", s.row(&format!("gold rate {rate}")));
            }
            println!(
                "  extra notes (unmatched detected onsets) per truth word: ALL: {:.2} ({:.2} notes/word)",
                t.unmatched_per_word, t.notes_per_word
            );
        }
        if let Some(((first, a), rest)) = builds.iter().zip(&detected).collect::<Vec<_>>().split_first() {
            println!("paired: |e| is |detected - truth|; a negative change of |e| is closer");
            for (b, d) in rest {
                println!("[{} vs {}]", b.label, first.label);
                for p in paired(&tf.clips, d, a, key, &b.label, &first.label) {
                    println!("{}", p.row());
                    all_paired.push(p);
                }
            }
        }
    }
    let doc = ReportDoc {
        truth,
        root: &root,
        rates,
        window_s: WINDOW_S,
        builds: builds
            .iter()
            .zip(&results)
            .map(|(build, r)| BuildReport { build, clips: r.clips, files: r.files, by_truth: &r.by_truth })
            .collect(),
        paired: all_paired,
    };
    fsx::create_dir_all(out)?;
    fsx::write_json(&out.join("report.json"), &doc)?;
    eprintln!("eval: onset-truth: {}", out.join("report.json").display());
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(initial: &str, source: &str, truth: Option<f64>, energy_20: Option<f64>) -> Word {
        let acoustic = energy_20.map(|t| BTreeMap::from([("energy_20".to_string(), Value::from(t))]));
        Word { initial: initial.into(), truth_source: Some(source.into()), truth, acoustic }
    }

    #[test]
    fn acoustic_truths_are_matched_first_nearest_first() {
        // An alignment truth nearer the only onset than a gold one still loses it to the gold one.
        let clip = Clip {
            id: "c".into(),
            words: vec![
                word("vowel", "acoustic", Some(1.0), Some(1.0)),
                word("vowel", "alignment_interp", Some(1.01), None),
                word("plosive", "acoustic", Some(2.0), Some(2.0)),
                word("nasal", "rejected", None, None),
            ],
            files: BTreeMap::new(),
        };
        let (recs, unmatched) = score_file(&clip, &[1.02, 2.07, 3.0], "energy_20");
        assert_eq!(recs.len(), 3);
        assert_eq!((recs[0].tier, recs[0].err.map(|e| (e * 1000.0).round())), (Tier::Gold, Some(20.0)));
        // 70 ms off: outside the window.
        assert_eq!((recs[1].tier, recs[1].err), (Tier::Acoustic, None));
        assert_eq!((recs[2].tier, recs[2].err), (Tier::Alignment, None));
        assert_eq!(unmatched, 2);
    }

    #[test]
    fn the_window_is_closed_below_and_open_above() {
        let mut taken = vec![false; 2];
        let m = matching(&[(0, 1.0)], &[1.0 + WINDOW_S, 2.0], &mut taken);
        assert!(m.is_empty());
        let m = matching(&[(0, 1.0)], &[1.0 - WINDOW_S, 2.0], &mut taken);
        assert_eq!(m.get(&0), Some(&0));
    }

    #[test]
    fn matching_pairs_nearest_first_one_to_one() {
        let det = [1.00, 1.03, 2.00, 3.10];
        let mut taken = vec![false; det.len()];
        // Word 0 at 1.02 is nearest onset 1 (10 ms), before word 1 at 1.01 is nearest onset 0
        // (10 ms, then the lower word wins); word 1 then takes onset 0. Word 2 has none in reach.
        let m = matching(&[(0, 1.02), (1, 1.01), (2, 3.00)], &det, &mut taken);
        assert_eq!(m, BTreeMap::from([(0, 1), (1, 0)]));
        assert_eq!(taken, [true, true, false, false]);
        // An onset taken by an earlier tier is not matched again.
        assert_eq!(matching(&[(5, 1.00), (6, 2.01)], &det, &mut taken), BTreeMap::from([(6, 2)]));
    }

    #[test]
    fn pairing_counts_moves_and_matches_truth_by_truth() {
        let clips = vec![Clip {
            id: "c".into(),
            words: vec![
                word("vowel", "acoustic", Some(1.0), Some(1.0)),
                word("nasal", "acoustic", Some(2.0), Some(2.0)),
                word("liquid", "acoustic", Some(3.0), Some(3.0)),
                word("vowel", "acoustic", Some(4.0), Some(4.0)),
            ],
            files: BTreeMap::new(),
        }];
        let det = |v: &[f64]| Detected::from([((0, "44100".to_string()), v.to_vec())]);
        // Word 0 comes 10 ms closer, word 1 is matched only by the build, word 2 stays, word 3 is
        // matched only by the other.
        let a = det(&[1.02, 3.005, 4.0]);
        let b = det(&[1.01, 2.0, 3.005]);
        let p = paired(&clips, &b, &a, "energy_20", "new", "old");
        let gold = &p[0];
        assert_eq!(gold.subset, "gold");
        assert_eq!((gold.both, gold.only_build, gold.only_against), (2, 1, 1));
        assert_eq!((gold.closer, gold.farther, gold.same, gold.later, gold.earlier), (1, 0, 1, 0, 1));
        assert!((gold.mean_abs_change_ms.value + 5.0).abs() < 1e-9, "{gold:?}");
        assert_eq!(
            p.iter().map(|p| p.subset.as_str()).collect::<Vec<_>>(),
            ["gold", "gold 44100", "acoustic", "alignment"]
        );
        assert_eq!(p[2].both + p[3].both, 0);
        assert!(p[2].mean_abs_change_ms.value.is_nan());
    }

    #[test]
    fn a_summary_interpolates_its_percentiles() {
        let recs: Vec<Rec> =
            [0.001, -0.002, 0.003, 0.010].iter().map(|&e| Rec { word: 0, tier: Tier::Gold, err: Some(e) }).collect();
        let s = OnsetSummary::of(&[recs.clone(), vec![Rec { word: 0, tier: Tier::Gold, err: None }]].concat());
        assert_eq!((s.n, s.hits, s.recall), (5, 4, 0.8));
        assert!((s.abs_p50_ms - 2.5).abs() < 1e-9 && (s.abs_p95_ms - 8.95).abs() < 1e-9, "{s:?}");
        assert!((s.bias_ms - 3.0).abs() < 1e-9 && (s.median_ms - 2.0).abs() < 1e-9, "{s:?}");
        assert!(OnsetSummary::of(&[]).recall.is_nan());
    }
}
