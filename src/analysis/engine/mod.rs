//! Frame-level analysis of the whole signal in overlapping blocks. Output is an [`EngineResult`].

mod blocks;
mod envelope;
#[cfg(test)]
pub(crate) mod framing_diag;
mod onsets;
#[cfg(test)]
pub(crate) mod oracle;
mod period;
mod pitch_matrix;
mod process;
mod refinement;
mod resample;
mod result;
mod segments;
mod sep_store;
mod tracking;

use crate::dsp::period_cents;
use crate::error::{Error, Result};
use crate::util::par;
use blocks::{BlockLayout, PlacedBlock, block_input, fill_unvoiced, splice};
use process::process_block;

pub(crate) use result::{Attach, EngineResult, GridCurves, SepFlags, Separation};

/// Analyzes a mono signal at `sr` Hz.
///
/// Sample rates too low for one analysis slice per block step are an [`Error::Input`].
pub(crate) fn analyze(samples: &[f32], sr: f64) -> Result<EngineResult> {
    let n = samples.len();
    let layout = BlockLayout::for_rate(sr);
    if layout.step == 0 {
        return Err(Error::input(format!("detect: sample rate {sr} Hz is too low to analyze")));
    }
    let spans = layout.blocks(n);
    let results = par::map(spans.len(), |k| {
        let span = spans[k];
        PlacedBlock { span, result: process_block(&block_input(samples, span, sr), sr) }
    });
    let s = splice(results, n, sr, &layout);
    let curves = GridCurves { period: fill_unvoiced(&s.curves, sr), ..s.curves };
    let cents = curves.period.iter().map(|&p| period_cents(sr, p)).collect();
    Ok(EngineResult {
        sr,
        n_samples: n,
        curves,
        cents,
        slice_cents: s.slice_cents,
        slice_quality: s.slice_quality,
        slice_envelope: s.slice_envelope,
        separations: s.separations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_low_sample_rates_are_input_errors() {
        let samples = [0.0f32; 4096];
        for sr in [0.0, 1.0, 60.0] {
            assert!(matches!(analyze(&samples, sr), Err(Error::Input(_))), "{sr}");
        }
    }
}
