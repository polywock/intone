//! Window and gain tables of the grain synthesis.

use std::sync::OnceLock;

use crate::dsp::raised_cosine_table;

/// Peak index of the window tables: `..=HALF_WINDOW` rises, `HALF_WINDOW..` falls.
pub(super) const HALF_WINDOW: usize = 8192;

/// The shared grain tables (see [`tables`]).
pub(super) struct Tables {
    /// A Hann window of `2 * HALF_WINDOW` samples (plus a closing 0).
    pub(super) hann: Vec<f32>,
    /// Its square root.
    pub(super) sqrt_hann: Vec<f32>,
}

/// The grain tables, built on first use.
pub(super) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let hann = raised_cosine_table();
        Tables {
            hann: hann.iter().map(|&v| v as f32).collect(),
            sqrt_hann: hann.iter().map(|&v| v.sqrt() as f32).collect(),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_window_is_the_peak() {
        assert_eq!(tables().hann[HALF_WINDOW], 1.0);
    }
}
