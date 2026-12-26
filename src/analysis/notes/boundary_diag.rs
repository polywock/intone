//! Diagnostic: what each step of note detection keeps, as JSON, to find lost boundaries.

use super::{NoteSpan, Segmenter, merge_silences, select_note_separations};
use crate::analysis::engine;
use crate::analysis::post;
use crate::analysis::vibrato::vibrato_merge_weight;
use serde_json::{Value, json};

/// Each note's start and length (s), separation, silence and quick pitch.
fn spans(notes: &[NoteSpan], sr: f64) -> Value {
    notes
        .iter()
        .map(|n| json!([n.start as f64 / sr, n.len as f64 / sr, n.separation, n.silent, n.quick_pitch_center]))
        .collect()
}

/// The steps of detecting the file at `path`, with the engine's grid curves and separations.
fn dump(path: &std::path::Path) -> Value {
    let a = crate::audio::load(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let sr = f64::from(a.sr);
    let e = engine::analyze(&a.mono, sr).expect("engine");
    let seg = Segmenter::new(&e);
    let chosen = select_note_separations(&e.separations, seg.duration(), &seg.articulations());
    let initial = seg.initial_notes();
    // The pitch merge's decision on each initial note's separation.
    let quality = seg.stable_quality();
    let weight = vibrato_merge_weight(&e.cents, &quality);
    let mut merged: Vec<NoteSpan> = Vec::new();
    let mut decisions = Vec::new();
    for note in &initial {
        let note = seg.with_quick_pitch(note);
        if let Some(prev) = merged.last_mut()
            && let Some(sep) = note.separation
        {
            let real = seg.is_real_separation(prev, &note, sep, &weight);
            decisions.push(json!({
                "sep": sep,
                "real": real,
                "prev_pitch": prev.quick_pitch_center,
                "pitch": note.quick_pitch_center,
                "weight": weight.get(seg.weight_index(sep)),
            }));
            if !real {
                seg.absorb(prev, &note).expect("pitch");
                continue;
            }
        }
        merged.push(note);
    }
    let pitch_merged = seg.pitch_merge(&initial).expect("pitch merge");
    let silenced = seg.silence_split(&pitch_merged);
    let absorbed = seg.absorb_short_notes(&silenced);
    let joined = merge_silences(&absorbed);
    let consistent = seg.drop_inconsistent(&joined).expect("consistent");
    let made = super::make_notes(&e).expect("notes");
    let refined = post::refine(&made, &a, &e).expect("refine");
    let notes = |ns: &[crate::analysis::Note]| -> Value {
        ns.iter()
            .map(|n| {
                json!({
                    "start": n.start as f64 / sr,
                    "len": n.len as f64 / sr,
                    "silent": n.silent,
                    "pitch": n.pitch_center,
                    "sep": n.separation.as_ref().map(|s| s.start_time),
                    "head": n.post.sibilance.head_end().map(|h| h as f64 / sr),
                    "tail": n.post.sibilance.tail_start().map(|t| t as f64 / sr),
                    "whole": matches!(n.post.sibilance, crate::analysis::Sibilance::Whole),
                })
            })
            .collect()
    };
    json!({
        "sr": sr,
        "grid_rate": crate::dsp::GRID_RATE,
        "separations": e.separations.iter().map(|s| json!({
            "attack": s.attack_time, "start": s.start_time, "strength": s.strength, "bits": format!("{:?}", s.flags), "attach": format!("{:?}", s.attach), "energy": s.energy,
            "energy_rise": s.energy_rise, "high_rise": s.high_band_rise, "post_max": s.post_energy_max,
            "post_high_max": s.post_energy_at_high_max, "ref_strength": s.reference_strength,
        })).collect::<Vec<_>>(),
        "chosen": chosen,
        "decisions": decisions,
        "initial": spans(&initial, sr),
        "pitch_merged": spans(&pitch_merged, sr),
        "silence_split": spans(&silenced, sr),
        "absorbed": spans(&absorbed, sr),
        "consistent": spans(&consistent, sr),
        "made": notes(&made),
        "refined": notes(&refined),
        "curves": {
            "energy": e.curves.energy, "envelope": e.curves.envelope, "quality": quality,
            "cents": e.cents, "active": e.curves.active, "weight": weight,
        },
    })
}

/// Writes each listed file's steps (`NOTEBEND_DIAG_INPUTS`) to `NOTEBEND_DIAG_OUT/<stem>.json`.
#[test]
#[ignore = "diagnostic: NOTEBEND_DIAG_INPUTS names a list of audio files"]
fn note_boundary_steps() {
    let (Ok(list), Ok(out)) = (std::env::var("NOTEBEND_DIAG_INPUTS"), std::env::var("NOTEBEND_DIAG_OUT")) else {
        return;
    };
    let paths: Vec<std::path::PathBuf> =
        std::fs::read_to_string(list).expect("the list").lines().map(std::path::PathBuf::from).collect();
    crate::util::par::map(paths.len(), |k| {
        let p = &paths[k];
        let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
        let doc = dump(p);
        std::fs::write(std::path::Path::new(&out).join(format!("{stem}.json")), doc.to_string()).expect("write");
    });
}
