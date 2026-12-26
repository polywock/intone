//! Frame hops, scaled with the sample rate so that high-rate audio spans the same durations.

/// The factor by which frame and hop sizes grow at high sample rates: 1 below 75 kHz, 2 below
/// 150 kHz, 4 below 300 kHz and 8 above (and for NaN).
pub(crate) fn hop_scale(sr: f64) -> f64 {
    if sr < 75_000.0 {
        1.0
    } else if sr < 150_000.0 {
        2.0
    } else if sr < 300_000.0 {
        4.0
    } else {
        8.0
    }
}

/// Hop (samples) of an `n`-point frame at `overlap`-fold overlap, scaled by [`hop_scale`].
pub(crate) fn frame_hop(sr: f64, n: usize, overlap: usize) -> usize {
    hop_scale(sr) as usize * (n / overlap)
}

/// Hop (samples) of the analysis slices: two hops of a 4096-point frame at 8x overlap.
pub(crate) fn slice_hop(sr: f64) -> usize {
    2 * hop_scale(sr) as usize * (4096 / 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hops_scale_with_the_sample_rate() {
        for (sr, d) in [(22_050.0, 1.0), (44_100.0, 1.0), (48_000.0, 1.0), (74_999.0, 1.0), (75_000.0, 2.0)] {
            assert_eq!(hop_scale(sr), d, "{sr}");
        }
        for (sr, d) in [(88_200.0, 2.0), (96_000.0, 2.0), (150_000.0, 4.0), (192_000.0, 4.0), (384_000.0, 8.0)] {
            assert_eq!(hop_scale(sr), d, "{sr}");
        }
        assert_eq!(hop_scale(f64::NAN), 8.0);
        assert_eq!(frame_hop(44_100.0, 4096, 8), 512);
        assert_eq!(frame_hop(96_000.0, 4096, 8), 1024);
        assert_eq!(frame_hop(192_000.0, 4096, 8), 2048);
        assert_eq!(frame_hop(48_000.0, 4096, 3), 1365);
        assert_eq!(slice_hop(44_100.0), 1024);
        assert_eq!(slice_hop(384_000.0), 8192);
    }
}
