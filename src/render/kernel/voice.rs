//! What both renderers share: source signal, synthesis buffer, read cursor and control ramps.

use super::buffer::{ReadCursor, SynthBuffer};
use super::controls::Controls;
use super::{Component, RenderParams, SourceSignal};
use crate::render::point_curve::Ends;
use crate::render::scheduling::SignalPath;

/// A renderer's source, buffer, cursor and control ramps.
pub(super) struct Voice<'s> {
    pub(super) params: RenderParams,
    pub(super) source: SourceSignal<'s>,
    pub(super) buffer: SynthBuffer,
    pub(super) cursor: ReadCursor,
    pub(super) controls: Controls,
}

impl<'s> Voice<'s> {
    /// A voice reading `source`; [`Voice::start`] positions it on the first component.
    pub(super) fn new(params: &RenderParams, path: SignalPath, source: SourceSignal<'s>) -> Self {
        Voice {
            params: *params,
            buffer: SynthBuffer::new(source.n_channels()),
            source,
            cursor: ReadCursor::new(0.0, 0, 0),
            controls: Controls::new(params.src_sr, params.out_sr, path),
        }
    }

    pub(super) fn n_channels(&self) -> usize {
        self.source.n_channels()
    }

    /// The source position of component `c` at performance time `time`, in samples.
    pub(super) fn source_position_at(&self, c: &Component, time: f64) -> f64 {
        self.params.src_sr * c.time_map.value(time - c.element_start, Ends::Extrapolate) + c.span_start as f64
    }

    /// Positions the voice at `source_position` (samples), preloading `preload` source samples.
    pub(super) fn start(&mut self, source_position: f64, block_len: usize, next_block_len: usize, preload: usize) {
        self.cursor = ReadCursor::new(source_position, block_len, next_block_len);
        self.controls.start_at(source_position);
        for ch in 0..self.n_channels() {
            self.buffer.load_history(&self.source, ch, source_position as i64, preload);
        }
    }

    /// Moves every ramp, and the read position, one frame on.
    pub(super) fn advance_frame(&mut self) {
        let rate = self.controls.advance();
        self.cursor.advance(rate);
    }

    /// Drops the block just played from the synthesis buffer.
    pub(super) fn shift_out_block(&mut self) {
        self.buffer.shift(self.cursor.block_len());
    }
}
