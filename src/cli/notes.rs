//! `notes`: the detected notes as a table, or as the notes JSON document.

use super::layers::NoteOutOfRange;
use super::output::{json_text, print_json, print_line};
use super::{Ctx, Reuse, Stop, lookup};
use crate::notes_doc::{FormantsDoc, NoteDoc, SibilantDoc, notes_document};
use crate::pitch::pitch_name;
use crate::{Note, Sibilance};
use std::path::Path;

/// Runs `notes`: every note, or only note `index`.
pub(super) fn run(ctx: &Ctx, audio: &Path, index: Option<usize>) -> Result<(), Stop> {
    let found = lookup(ctx, audio, Reuse::Cached)?;
    let (det, context) = (&found.entry.detection, &found.entry.context);
    let notes = det.notes();
    if let Some(i) = index
        && i >= notes.len()
    {
        return Err(NoteOutOfRange { index: i, n_notes: notes.len() }.into());
    }
    let doc = notes_document(det, context, found.key.audio_sha256(), &audio.display().to_string(), index);
    if ctx.json {
        return print_json(&doc);
    }
    print_line(format_args!(
        "tuning {:+.2} ct   tempo {}   key {}",
        context.cents_from_a440(),
        context.tempo.as_ref().map_or_else(|| "none".into(), |t| format!("{:.2} BPM", t.bpm())),
        context.key.as_ref().map_or_else(|| "none".into(), ToString::to_string)
    ))?;
    if index.is_some() {
        // Print the one note in full.
        for note in &doc.notes {
            print_line(json_text(note)?)?;
        }
        return Ok(());
    }
    print_table(notes, &doc.notes, f64::from(det.audio().sr()))
}

/// The table of `notes`, with the timbre `measured` of each, at sample rate `sr`.
fn print_table(notes: &[Note], measured: &[NoteDoc], sr: f64) -> Result<(), Stop> {
    print_line(format_args!(
        "{:>5}  {:>9}  {:>8}  {:<12}  {:>5}  {:>5}  {:>5}  {:>11}  flags",
        "index", "start s", "length s", "pitch", "F1 Hz", "F2 Hz", "F3 Hz", "sibilant Hz"
    ))?;
    for (i, (n, measured)) in notes.iter().zip(measured).enumerate() {
        let pitch = pitch_cell(n.silent, n.pitch_center);
        let [f1, f2, f3] = formant_cells(measured.formants.as_ref());
        print_line(format_args!(
            "{i:>5}  {:>9.3}  {:>8.3}  {pitch:<12}  {f1:>5}  {f2:>5}  {f3:>5}  {:>11}  {}",
            n.start as f64 / sr,
            n.len as f64 / sr,
            centroid_cell(&measured.sibilant),
            flags(n).join(",")
        ))?;
    }
    Ok(())
}

/// Formant columns of a note (`-` in each when it has none).
fn formant_cells(formants: Option<&FormantsDoc>) -> [String; 3] {
    match formants {
        Some(f) => [f.f1_hz, f.f2_hz, f.f3_hz].map(|hz| format!("{hz:.0}")),
        None => [(); 3].map(|()| "-".to_string()),
    }
}

/// Sibilant column: the whole note's centroid, or `head/tail`; `-` otherwise.
fn centroid_cell(sibilant: &SibilantDoc) -> String {
    let cell = |hz: Option<f64>| hz.map_or_else(|| "-".to_string(), |hz| format!("{hz:.0}"));
    if sibilant.wholly_sibilant {
        return cell(sibilant.wholly_sibilant_centroid_hz);
    }
    match (sibilant.start_sibilant_centroid_hz, sibilant.end_sibilant_centroid_hz) {
        (None, None) => "-".to_string(),
        (head, tail) => format!("{}/{}", cell(head), cell(tail)),
    }
}

/// Pitch column: `-` for a silence, `—` for a sung note without a pitch.
fn pitch_cell(silent: bool, pitch: Option<f64>) -> String {
    if silent {
        return "-".to_string();
    }
    match pitch.and_then(pitch_name) {
        Some((name, off)) => format!("{name} {off:+.0}ct"),
        None => "—".to_string(),
    }
}

fn flags(n: &Note) -> Vec<&'static str> {
    let mut flags = Vec::new();
    if n.silent {
        flags.push("silent");
    }
    match n.post.sibilance {
        Sibilance::Whole => flags.push("sibilant"),
        Sibilance::Edges { .. } => flags.push("sibilant-part"),
        // `Sibilance::None`, and any kind a later version adds.
        _ => {}
    }
    if n.split.at_pitch {
        flags.push("pitch-split");
    }
    if n.split.at_breath {
        flags.push("breath-split");
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::{centroid_cell, formant_cells, pitch_cell};
    use crate::notes_doc::{FormantsDoc, SibilantDoc};

    #[test]
    fn the_pitch_column_shows_no_placeholder_pitch() {
        assert_eq!(pitch_cell(false, Some(6950.0)), "A#4 -50ct");
        assert_eq!(pitch_cell(false, None), "—");
        assert_eq!(pitch_cell(true, None), "-");
        assert_eq!(pitch_cell(true, Some(6000.0)), "-");
    }

    #[test]
    fn the_timbre_columns_show_a_dash_for_what_a_note_does_not_have() {
        let formants = FormantsDoc { f1_hz: 310.0, f2_hz: 870.0, f3_hz: 2240.0 };
        assert_eq!(formant_cells(Some(&formants)), ["310", "870", "2240"]);
        assert_eq!(formant_cells(None), ["-", "-", "-"]);
        let sibilant = |whole: bool, head, tail, all| SibilantDoc {
            start_sibilant_end: None,
            end_sibilant_start: None,
            suggested_start_sibilant_end: None,
            wholly_sibilant: whole,
            sibilants_kept: false,
            start_sibilant_centroid_hz: head,
            end_sibilant_centroid_hz: tail,
            wholly_sibilant_centroid_hz: all,
        };
        assert_eq!(centroid_cell(&sibilant(false, None, None, None)), "-");
        assert_eq!(centroid_cell(&sibilant(false, Some(6400.0), None, None)), "6400/-");
        assert_eq!(centroid_cell(&sibilant(false, None, Some(3500.0), None)), "-/3500");
        assert_eq!(centroid_cell(&sibilant(false, Some(6400.0), Some(3500.0), None)), "6400/3500");
        assert_eq!(centroid_cell(&sibilant(true, None, None, Some(5200.0))), "5200");
        assert_eq!(centroid_cell(&sibilant(true, None, None, None)), "-", "a pause");
    }
}
