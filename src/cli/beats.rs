//! `beats`: the beats of a full mix, as a list of times or as JSON.

use super::output::{print_json, print_line};
use super::{Ctx, Stop};
use std::path::Path;

/// Runs `beats`.
pub(super) fn run(ctx: &Ctx, audio: &Path) -> Result<(), Stop> {
    let beats = crate::find_beats(&crate::load(audio)?);
    if ctx.json {
        return print_json(&beats);
    }
    let Some(bpm) = beats.bpm else {
        return print_line(format_args!("no steady beat   confidence {:.2}", beats.confidence));
    };
    print_line(format_args!("tempo {bpm:.2} BPM   {} beats   confidence {:.2}", beats.beats.len(), beats.confidence))?;
    beats.beats.iter().try_for_each(|b| print_line(format_args!("{b:.3}")))
}
