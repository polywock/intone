//! A planar audio buffer: `n_channels` channels of `frames` samples each, stored one after another.

/// Planar multi-channel samples.
#[derive(Clone, Debug, Default, PartialEq)]
#[expect(clippy::struct_field_names, reason = "`n_channels`, as its accessor and the crate's other buffers")]
pub(crate) struct Channels {
    data: Vec<f32>,
    n_channels: usize,
    frames: usize,
}

impl Channels {
    /// `n_channels` channels of `frames` zeros.
    pub(crate) fn zeros(n_channels: usize, frames: usize) -> Channels {
        let total = n_channels.checked_mul(frames).expect("channel buffer size fits usize");
        Channels { data: vec![0.0; total], n_channels, frames }
    }

    /// Splits frame-interleaved samples into channels; a trailing partial frame is dropped.
    pub(super) fn from_interleaved(samples: &[f32], n_channels: usize) -> Channels {
        let frames = samples.len() / n_channels;
        let mut out = Channels::zeros(n_channels, frames);
        for c in 0..n_channels {
            for (d, frame) in out.channel_mut(c).iter_mut().zip(samples.chunks_exact(n_channels)) {
                *d = frame[c];
            }
        }
        out
    }

    pub(crate) fn n_channels(&self) -> usize {
        self.n_channels
    }

    /// Samples per channel.
    pub(crate) fn frames(&self) -> usize {
        self.frames
    }

    pub(crate) fn channel(&self, c: usize) -> &[f32] {
        assert!(c < self.n_channels, "channel {c} of {}", self.n_channels);
        &self.data[c * self.frames..(c + 1) * self.frames]
    }

    pub(crate) fn channel_mut(&mut self, c: usize) -> &mut [f32] {
        assert!(c < self.n_channels, "channel {c} of {}", self.n_channels);
        &mut self.data[c * self.frames..(c + 1) * self.frames]
    }

    /// The channels, in order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[f32]> {
        (0..self.n_channels).map(|c| self.channel(c))
    }

    /// The samples frame-interleaved.
    pub(super) fn interleaved(&self) -> Vec<f32> {
        let mut y = vec![0.0f32; self.frames * self.n_channels];
        for (c, channel) in self.iter().enumerate() {
            for (j, &v) in channel.iter().enumerate() {
                y[j * self.n_channels + c] = v;
            }
        }
        y
    }
}
