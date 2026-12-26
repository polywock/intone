//! Test support needing the crate's types: the per-process detection of each test input
//! ([`pipeline`]).

use crate::analysis::Detection;
use crate::musical::MusicalContext;
use notebend_testkit::{OncePerInput, cases};

/// Detection and context of test input `name`, computed once per process.
pub(crate) fn pipeline(name: &str) -> &'static (Detection, MusicalContext) {
    static DETECTED: OncePerInput<(Detection, MusicalContext)> = OncePerInput::new();
    DETECTED.get_or_init(name, || {
        let entry = crate::detect_file(cases::audio_path(cases::input(name))).unwrap_or_else(|e| panic!("{name}: {e}"));
        (entry.detection, entry.context)
    })
}
