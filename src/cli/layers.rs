//! Render requests: edit layers from the edits file and command line, resolved into [`Edits`] once
//! the note count is known.

use crate::settings::{Edits, MacroSettings, NoteEdit};
use serde::Deserialize;

/// A [`NoteEdit`] with only some fields given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PartialEdit {
    pub(super) pitch_cents: Option<f64>,
    pub(super) modulation: Option<f64>,
    pub(super) drift: Option<f64>,
    pub(super) formant_cents: Option<f64>,
    pub(super) amplitude: Option<f64>,
    pub(super) start_s: Option<f64>,
    pub(super) end_s: Option<f64>,
}

impl PartialEdit {
    /// Overwrites the given fields of `e`.
    fn apply(&self, e: &mut NoteEdit) {
        let fields = [
            (self.pitch_cents, &mut e.pitch_cents),
            (self.modulation, &mut e.modulation),
            (self.drift, &mut e.drift),
            (self.formant_cents, &mut e.formant_cents),
            (self.amplitude, &mut e.amplitude),
            (self.start_s, &mut e.start_s),
            (self.end_s, &mut e.end_s),
        ];
        for (given, field) in fields {
            if let Some(v) = given {
                *field = v;
            }
        }
    }
}

/// Edit layers, later ones overriding earlier field by field: file-all, cli-all, then per-note
/// edits.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct EditLayers {
    pub(super) file_all: PartialEdit,
    pub(super) file_notes: Vec<(usize, PartialEdit)>,
    pub(super) cli_all: PartialEdit,
    pub(super) cli_notes: Vec<(usize, PartialEdit)>,
}

/// A note index past the last note.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("note index {index} out of range ({n_notes} notes)")]
pub(super) struct NoteOutOfRange {
    pub(super) index: usize,
    pub(super) n_notes: usize,
}

impl EditLayers {
    /// The edits of `n_notes` notes.
    pub(super) fn resolve(&self, n_notes: usize) -> Result<Edits, NoteOutOfRange> {
        let per_note = || self.file_notes.iter().chain(&self.cli_notes);
        if let Some((i, _)) = per_note().find(|(i, _)| *i >= n_notes) {
            return Err(NoteOutOfRange { index: *i, n_notes });
        }
        let base = || {
            let mut e = NoteEdit::default();
            self.file_all.apply(&mut e);
            self.cli_all.apply(&mut e);
            e
        };
        if self.file_notes.is_empty() && self.cli_notes.is_empty() {
            return Ok(Edits::All(base()));
        }
        let notes = (0..n_notes)
            .map(|i| {
                let mut e = base();
                for (_, p) in per_note().filter(|(k, _)| *k == i) {
                    p.apply(&mut e);
                }
                (!e.is_identity()).then_some(e)
            })
            .collect();
        Ok(Edits::PerNote(notes))
    }
}

/// What to render: the note edits and the macro tool settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct RenderRequest {
    pub(super) edits: EditLayers,
    pub(super) macros: MacroSettings,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pe(pitch_cents: f64) -> PartialEdit {
        PartialEdit { pitch_cents: Some(pitch_cents), ..PartialEdit::default() }
    }

    #[test]
    fn later_layers_override_earlier_ones_and_indices_are_checked() {
        let l = EditLayers {
            file_all: PartialEdit { drift: Some(0.5), pitch_cents: Some(10.0), ..PartialEdit::default() },
            file_notes: vec![(2, pe(20.0)), (2, pe(30.0))],
            cli_all: pe(40.0),
            cli_notes: vec![(1, PartialEdit { drift: Some(1.0), ..PartialEdit::default() })],
        };
        let Edits::PerNote(v) = l.resolve(4).unwrap() else { panic!() };
        let all = NoteEdit { pitch_cents: 40.0, drift: 0.5, ..NoteEdit::default() };
        assert_eq!(
            v,
            vec![
                Some(all),
                Some(NoteEdit { drift: 1.0, ..all }),
                Some(NoteEdit { pitch_cents: 30.0, ..all }),
                Some(all)
            ]
        );
        assert_eq!(l.resolve(2).unwrap_err().to_string(), "note index 2 out of range (2 notes)");
        let identity = EditLayers { cli_notes: vec![(0, PartialEdit::default())], ..EditLayers::default() };
        assert_eq!(identity.resolve(2), Ok(Edits::PerNote(vec![None, None])));
        assert_eq!(EditLayers::default().resolve(0), Ok(Edits::All(NoteEdit::default())));
    }
}
