//! The frame loop both renderers share.

use super::voice::Voice;
use super::{Component, QueueOutput, RenderParams};

/// A synthesis path, with the parts of [`render_queue`] that differ between paths.
pub(super) trait Renderer<'s> {
    fn voice(&self) -> &Voice<'s>;

    fn voice_mut(&mut self) -> &mut Voice<'s>;

    /// Positions the renderer at performance time `time` (s).
    fn start(&mut self, c: &Component, time: f64);

    /// Called right after the control ramps were re-targeted.
    fn controls_updated(&mut self, _c: &Component) {}

    /// Renders the next block into the synthesis buffer.
    fn render_block(&mut self, c: &Component);

    /// Writes the current output frame, one sample per channel.
    fn emit_frame(&self, out: &mut QueueOutput);

    /// Called per frame after the ramps moved on; `last`: the queue's last component.
    fn frame_done(&mut self, _last: bool) {}

    /// Called when the queue moves on to component `c`; re-targets the controls.
    fn component_changed(&mut self, c: &Component);
}

/// Performance time (s) of output frame `frame`.
fn time_of(p: &RenderParams, frame: usize) -> f64 {
    p.t0 + frame as f64 / p.out_sr
}

/// Renders `queue` (non-empty) frame by frame from its first component's start, until its last
/// ends or fades out.
pub(super) fn render_queue<'s>(mut renderer: impl Renderer<'s>, queue: &[Component]) -> QueueOutput {
    let params = renderer.voice().params;
    let frame_s = params.out_sr.recip();
    let mut index = 0;
    let mut c = &queue[0];
    // A start in the export's last half frame rounds past the end: renders nothing.
    let first = ((c.element_start - params.t0) * params.out_sr).round().clamp(0.0, params.n_out as f64) as usize;
    let mut out = QueueOutput::new(renderer.voice().n_channels(), first);
    renderer.start(c, time_of(&params, first));
    for frame in first..params.n_out {
        if renderer.voice().controls.update_due() {
            renderer.voice_mut().controls.update(c, time_of(&params, frame), frame_s);
            renderer.controls_updated(c);
        }
        // More than one block at a high read rate.
        while renderer.voice().cursor.block_done() {
            renderer.render_block(c);
        }
        renderer.emit_frame(&mut out);
        renderer.voice_mut().advance_frame();
        renderer.frame_done(index + 1 == queue.len());
        let controls = &renderer.voice().controls;
        if controls.faded_out() {
            break;
        }
        if c.span_end as f64 <= controls.source_position() {
            index += 1;
            let Some(next) = queue.get(index) else { break };
            c = next;
            renderer.component_changed(c);
        }
    }
    out
}
