//! The synthesis buffer each renderer writes blocks into, and the cursor that reads it out.

use super::SourceSignal;
use crate::dsp::lagrange4_f32;
use crate::util::index::signed;

/// Samples per channel of the synthesis buffer.
pub(super) const SYNTH_BUF_LEN: usize = 8192;
/// Most channels a renderer processes.
pub(crate) const MAX_CHANNELS: usize = 2;
/// Samples kept before the block start, for interpolation.
const HISTORY: usize = 1;
/// Slack past the sample buffers' nominal length, for interpolation reads.
pub(super) const PADDING: usize = 8;

/// One channel's samples, with the prefix that may be non-zero.
struct ChannelBuffer {
    samples: Vec<f32>,
    /// Every sample at or after this index is zero.
    zero_from: usize,
}

impl ChannelBuffer {
    fn mark_written(&mut self, end: usize) {
        self.zero_from = self.zero_from.max(end);
    }
}

/// Per-channel synthesis buffers; index 0 of [`SynthBuffer::samples`] is the block start.
pub(super) struct SynthBuffer {
    channels: Vec<ChannelBuffer>,
    /// Pending tail already has a falling window: the next block is overlap-added onto it.
    pub(super) tail_windowed: bool,
}

impl SynthBuffer {
    pub(super) fn new(n_channels: usize) -> Self {
        let channel = || ChannelBuffer { samples: vec![0.0; SYNTH_BUF_LEN + PADDING], zero_from: 0 };
        SynthBuffer { channels: (0..n_channels).map(|_| channel()).collect(), tail_windowed: false }
    }

    /// Channel `ch` from the block start.
    #[inline]
    pub(super) fn samples(&self, ch: usize) -> &[f32] {
        &self.channels[ch].samples[HISTORY..]
    }

    /// The first `len` samples of channel `ch`, to be written.
    #[inline]
    pub(super) fn samples_mut(&mut self, ch: usize, len: usize) -> &mut [f32] {
        let channel = &mut self.channels[ch];
        channel.mark_written(HISTORY + len);
        &mut channel.samples[HISTORY..HISTORY + len]
    }

    /// The first `len` samples of both channels of a stereo buffer, to be written.
    pub(super) fn stereo_mut(&mut self, len: usize) -> (&mut [f32], &mut [f32]) {
        let n_channels = self.channels.len();
        let [left, right] = &mut self.channels[..] else { panic!("stereo_mut on a {n_channels}-channel buffer") };
        left.mark_written(HISTORY + len);
        right.mark_written(HISTORY + len);
        (&mut left.samples[HISTORY..HISTORY + len], &mut right.samples[HISTORY..HISTORY + len])
    }

    /// Loads `len` samples of `source` channel `ch` from source sample `start - 1` (the history).
    pub(super) fn load_history(&mut self, source: &SourceSignal, ch: usize, start: i64, len: usize) {
        let channel = &mut self.channels[ch];
        channel.mark_written(len);
        source.read(ch, start - signed(HISTORY), &mut channel.samples[..len]);
    }

    /// Copies `len` samples of `source` channel `ch`, from source sample `start` to buffer `at`.
    pub(super) fn load(&mut self, source: &SourceSignal, ch: usize, start: i64, at: usize, len: usize) {
        let channel = &mut self.channels[ch];
        channel.mark_written(HISTORY + at + len);
        source.read(ch, start, &mut channel.samples[HISTORY + at..HISTORY + at + len]);
    }

    /// 4-point (cubic) Lagrange interpolation of channel `ch` at position `i + t`, `0 <= t < 1`.
    #[inline]
    pub(super) fn interpolate(&self, ch: usize, i: usize, t: f32) -> f32 {
        // The taps are i - 1 .. i + 2 relative to the block start.
        let taps = &self.channels[ch].samples[i..i + 4];
        lagrange4_f32([taps[0], taps[1], taps[2], taps[3]], t)
    }

    /// Drops the first `consumed` samples of every channel, moving the rest to the front.
    pub(super) fn shift(&mut self, consumed: usize) {
        let end = HISTORY + SYNTH_BUF_LEN;
        assert!(consumed <= end, "shift by {consumed} of a {end}-sample buffer");
        for channel in &mut self.channels {
            let (samples, zero_from) = (&mut channel.samples, channel.zero_from);
            if zero_from > end {
                samples.copy_within(consumed..end, 0);
                samples[end - consumed..end].fill(0.0);
            } else if zero_from > consumed {
                samples.copy_within(consumed..zero_from, 0);
                samples[zero_from - consumed..zero_from].fill(0.0);
                channel.zero_from = zero_from - consumed;
            } else {
                samples[..zero_from].fill(0.0);
                channel.zero_from = 0;
            }
        }
    }

    /// Some channel holds a non-denormal sample among its first `len`.
    pub(super) fn has_signal(&self, len: usize) -> bool {
        (0..self.channels.len()).any(|ch| self.samples(ch)[..len].iter().any(|v| v.abs() > f32::MIN_POSITIVE))
    }
}

/// Read position in the synthesis buffer and the extent of its blocks.
#[derive(Clone, Copy, Debug)]
pub(super) struct ReadCursor {
    /// Fractional read position from the block start, in buffer samples.
    position: f64,
    /// Length of the current block; reading past it needs the next one.
    block_len: usize,
    next_block_len: usize,
    source_start: i64,
}

impl ReadCursor {
    /// A cursor at source position `source_position` (samples), with its first two block lengths.
    pub(super) fn new(source_position: f64, block_len: usize, next_block_len: usize) -> Self {
        let source_start = source_position as i64;
        ReadCursor { position: source_position - source_start as f64, block_len, next_block_len, source_start }
    }

    pub(super) fn block_len(&self) -> usize {
        self.block_len
    }

    pub(super) fn next_block_len(&self) -> usize {
        self.next_block_len
    }

    pub(super) fn source_start(&self) -> i64 {
        self.source_start
    }

    pub(super) fn set_source_start(&mut self, start: i64) {
        self.source_start = start;
    }

    /// The read position has passed the current block.
    pub(super) fn block_done(&self) -> bool {
        self.block_len as f64 <= self.position
    }

    /// How far the read position is past the end of the current block, in buffer samples.
    pub(super) fn past_block(&self) -> f64 {
        self.position - self.block_len as f64
    }

    /// Moves to the next block (whose successor is `next_block_len` long).
    pub(super) fn finish_block(&mut self, next_block_len: usize) {
        self.position -= self.block_len as f64;
        self.block_len = self.next_block_len;
        self.next_block_len = next_block_len;
    }

    /// The read position as a sample index and the fraction past it. The index truncates towards 0:
    /// a position in `(-1, 0)` (from a negative source position) reads index 0 at that fraction.
    pub(super) fn frame_point(&self) -> (usize, f32) {
        let i = self.position as usize;
        (i, (self.position - i as f64) as f32)
    }

    pub(super) fn advance(&mut self, by: f64) {
        self.position += by;
    }
}
