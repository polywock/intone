//! Framing diagnostics: the first block analyzed as is and after a lead of silence, compared.

use super::blocks::{BlockLayout, BlockSpan, block_input};
use super::process::process_block;
use super::refinement::diag::{self, Pitched, State};
use crate::analysis::framing::{input_paths, lead_frames, load, shift_points, verbose};
use crate::dsp::GRID_RATE;

/// Pitched segments of the first block after `lead` samples of silence, times less the silence.
fn first_block_segments(mono: &[f32], sr: f64, lead: usize) -> Vec<Pitched> {
    let mut x = vec![0.0f32; lead];
    x.extend_from_slice(mono);
    let layout = BlockLayout::for_rate(sr);
    let span = BlockSpan { start: 0, len: layout.length.min(x.len()) };
    let (_, log) = diag::logged(|| process_block(&block_input(&x, span, sr), sr));
    let shift = lead as f64 / sr;
    let moved = |t: f64| t - shift;
    log.into_iter()
        .map(|p| Pitched {
            start: moved(p.start),
            end: moved(p.end),
            state: match p.state {
                State::Matched(t) => State::Matched(moved(t)),
                State::Created(t, gap) => State::Created(moved(t), gap),
                s => s,
            },
        })
        .collect()
}

/// What `other` has where `p` created a pitched onset.
fn counterpart(p: &Pitched, other: &[Pitched]) -> &'static str {
    let State::Created(t, _) = p.state else { return "-" };
    if other.iter().any(|o| matches!(o.state, State::Created(u, _) if (u - t).abs() <= 0.012)) {
        return "same";
    }
    let near = other
        .iter()
        .filter(|o| (o.start - p.start).abs() <= 0.03)
        .min_by(|a, b| (a.start - p.start).abs().total_cmp(&(b.start - p.start).abs()));
    match near.map(|o| o.state) {
        None => "no segment",
        Some(State::Unvoiced) => "unvoiced",
        Some(State::Matched(_)) => "matched",
        Some(State::NoDip) => "no dip",
        Some(State::Created(..)) => "created, moved",
    }
}

/// Diagnostic: for `NOTEBEND_FRAMING_INPUTS`, the pitched onsets the first block creates as is and
/// after `NOTEBEND_FRAMING_SHIFT` points of silence, and what the other run has in their place.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn pitched_onsets_under_framing() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(0.5);
    let verbose = verbose();
    let results = crate::util::par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        (first_block_segments(&a.mono, sr, 0), first_block_segments(&a.mono, sr, lead_frames(points, sr)))
    });
    let mut tally: std::collections::BTreeMap<(&str, &str), usize> = std::collections::BTreeMap::new();
    let mut gaps: Vec<(f64, bool)> = Vec::new();
    for (k, (was, is)) in results.iter().enumerate() {
        for (side, mine, other) in [("was", was, is), ("is", is, was)] {
            for p in mine {
                let c = counterpart(p, other);
                if c == "-" {
                    continue;
                }
                *tally.entry((side, c)).or_default() += 1;
                if let State::Created(t, gap) = p.state {
                    gaps.push((gap, c == "same"));
                    if verbose && c != "same" {
                        println!(
                            "{} {side} onset {t:.4} seg {:.4}-{:.4} gap {:.1} ms: other {c}",
                            paths[k].display(),
                            p.start,
                            p.end,
                            gap * 1e3
                        );
                    }
                }
            }
        }
    }
    for ((side, c), n) in &tally {
        println!("pitched onsets {points} points: {side:3} {c:16} {n}");
    }
    // The share kept, by the gap before the segment.
    let edges = [-1.0, 0.0001, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 10.0];
    for w in edges.windows(2) {
        let inside: Vec<bool> = gaps.iter().filter(|(g, _)| w[0] <= *g && *g < w[1]).map(|&(_, s)| s).collect();
        let same = inside.iter().filter(|&&s| s).count();
        println!(
            "gap {:7.1}-{:7.1} ms: {:5} onsets, {:.3} kept",
            w[0] * 1e3,
            w[1] * 1e3,
            inside.len(),
            same as f64 / inside.len().max(1) as f64
        );
    }
}

/// Separations of the first block after `lead` samples of silence (times less the silence), and
/// the block's duration. Records curves when `replay` is `None`, else replays the named ones.
pub(crate) fn first_block_separations(
    mono: &[f32],
    sr: f64,
    lead: usize,
    replay: Option<(&super::oracle::Curves, &[String])>,
) -> (Vec<super::Separation>, f64, super::oracle::Curves) {
    let mut x = vec![0.0f32; lead];
    x.extend_from_slice(mono);
    let layout = BlockLayout::for_rate(sr);
    let span = BlockSpan { start: 0, len: layout.length.min(x.len()) };
    let run = || process_block(&block_input(&x, span, sr), sr);
    let (result, recorded) = match replay {
        None => super::oracle::recording(run),
        Some((curves, names)) => (
            super::oracle::replaying(curves.clone(), lead as f64 / sr, names.to_vec(), run),
            super::oracle::Curves::default(),
        ),
    };
    let shift = lead as f64 / sr;
    let seps = result
        .separations
        .into_iter()
        .map(|mut s| {
            s.attack_time -= shift;
            s.start_time -= shift;
            s
        })
        .collect();
    (seps, span.len as f64 / sr - shift, recorded)
}

/// Diagnostic: block `NOTEBEND_BLOCK` of `NOTEBEND_FRAMING_FILE` after `NOTEBEND_FRAMING_SHIFT`
/// points of silence. Prints its segments and, over `NOTEBEND_DEBUG_CHAINS` (`from,to` seconds,
/// which also makes the tracker print chains), cents and quality every `NOTEBEND_DEBUG_EVERY`
/// points.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_FILE names an audio file"]
fn octave_debug_block() {
    let Ok(path) = std::env::var("NOTEBEND_FRAMING_FILE") else { return };
    let k: usize = std::env::var("NOTEBEND_BLOCK").map_or(0, |s| s.parse().expect("a block"));
    let points: f64 = shift_points(0.0);
    let every: usize = std::env::var("NOTEBEND_DEBUG_EVERY").map_or(10, |s| s.parse().expect("points"));
    let window: Vec<f64> = std::env::var("NOTEBEND_DEBUG_CHAINS")
        .map_or(vec![0.0, 10.0], |w| w.split(',').map(|x| x.parse().unwrap()).collect());
    let a = load(std::path::Path::new(&path));
    let sr = f64::from(a.sr);
    let lead = lead_frames(points, sr);
    let mut x = vec![0.0f32; lead];
    x.extend_from_slice(&a.mono);
    let layout = BlockLayout::for_rate(sr);
    let start = k * layout.step;
    let span = BlockSpan { start, len: layout.length.min(x.len() - start) };
    eprintln!("block {k}: {:.3} s from {:.3} s of the file", span.len as f64 / sr, start as f64 / sr);
    super::oracle::take_notes();
    let (_, curves) = super::oracle::recording(|| process_block(&block_input(&x, span, sr), sr));
    for (kind, v) in super::oracle::take_notes() {
        if kind == "segment" && v[1] >= window[0] && v[0] <= window[1] {
            eprintln!("segment {:.4}-{:.4} f0 {:.1} anchor {:.4}", v[0], v[1], v[2], v[3]);
        }
    }
    let (g0, g1) = ((window[0] * GRID_RATE) as usize, (window[1] * GRID_RATE) as usize);
    for g in (g0..g1.min(curves["cents"].len())).step_by(every.max(1)) {
        eprintln!(
            "curve {:.4}: cents {:7.1} quality {:.3} first {:.3}",
            g as f64 / GRID_RATE,
            curves["cents"][g],
            curves["quality"][g],
            curves["first_quality"][g]
        );
    }
}
