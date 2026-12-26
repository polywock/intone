//! Tempo detection: the beat tracker's grid in the onsets, finalized into a timeline with meter.

pub(crate) mod finalize;
pub(crate) mod map;
pub(crate) mod meter;
pub(crate) mod timeline;
pub(crate) mod tracker;

pub use map::{MeterChange, QuarterAnchor, TempoMap, TempoMapError, TempoRegion, TimeSignature};

use crate::analysis::Note;
use crate::analysis::engine::EngineResult;
use crate::error::Result;
use tracker::BeatGrid;
use tracker::events::{TempoEvents, build_events, tempo_elements};

/// Tempo assumed where a stretch gives none, in quarters per minute.
const DEFAULT_BPM: f64 = 120.0;

/// Tempo events of the detected notes, and their beat grid.
pub(crate) struct TrackedBeats {
    pub(crate) events: TempoEvents,
    /// The beat grid (one quarter per beat); `None` when the notes show no usable beat.
    pub(crate) grid: Option<BeatGrid>,
}

/// First stages of [`detect_tempo`]: tempo events and beat grid. Errors are broken invariants.
pub(crate) fn track_beats(notes: &[Note], engine: &EngineResult) -> Result<TrackedBeats> {
    let events = build_events(&tempo_elements(notes, engine)?, engine.sr);
    let duration_s = engine.n_samples as f64 / engine.sr;
    let grid = beat_grid(&events, duration_s)?;
    Ok(TrackedBeats { events, grid })
}

/// Beat grid of `events` in a signal of `duration_s` seconds (see [`TrackedBeats::grid`]).
pub(crate) fn beat_grid(events: &TempoEvents, duration_s: f64) -> Result<Option<BeatGrid>> {
    tracker::track_onsets(&events.onsets, duration_s)
}

/// Tempo map of the detected notes; `None` when they show no usable beat.
pub(crate) fn detect_tempo(notes: &[Note], engine: &EngineResult) -> Result<Option<TempoMap>> {
    let TrackedBeats { events, grid } = track_beats(notes, engine)?;
    let Some(grid) = grid else {
        return Ok(None);
    };
    Ok(Some(finalize::finalize_timeline(&grid.anchors, &grid.regions, &events.elements)?.to_tempo_map()))
}
