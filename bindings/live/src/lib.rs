//! Live tuning as WebAssembly small enough for a web page, for `live.js` in the npm package: one instance
//! for each voice. `live.js` writes interleaved stereo into the buffer [`start`] gives, calls [`process`] and
//! reads it back from there. It holds settings to their ranges first, so that a refusal here has no words.
mod formant;

use formant::Formant;
use notebend::live::{Processor, Settings};
use std::cell::RefCell;

const FRAMES: usize = 128;
thread_local! {
    static VOICE: RefCell<Option<Voice>> = const { RefCell::new(None) };
}

struct Voice {
    buffer: [f32; FRAMES * 2],
    tuner: Processor,
    /// Only where it's asked for, as it delays the voice whether it's changing anything or not.
    formant: Option<Formant>,
    formant_cents: f64,
}

/// The address of the buffer of [`FRAMES`] frames, or null for a rate it doesn't take.
#[unsafe(no_mangle)]
pub extern "C" fn start(rate: u32, formants: bool) -> *mut f32 {
    let Ok(tuner) = Processor::new(rate, 2, Settings::default()) else { return std::ptr::null_mut() };
    VOICE.with_borrow_mut(|slot| {
        let formant = formants.then(|| Formant::new(rate));
        slot.insert(Voice { buffer: [0.0; FRAMES * 2], tuner, formant, formant_cents: 0.0 }).buffer.as_mut_ptr()
    })
}

/// How many frames later the voice comes out than it went in.
#[unsafe(no_mangle)]
pub extern "C" fn latency() -> usize {
    VOICE.with_borrow(|slot| {
        slot.as_ref().map_or(0, |v| v.tuner.latency_frames() + v.formant.as_ref().map_or(0, |_| formant::DELAY))
    })
}

/// Whether the settings were taken. `scale` has a bit for each pitch class, from C.
#[unsafe(no_mangle)]
pub extern "C" fn set(
    retune: f64,
    amount: f64,
    scale: u32,
    tuning: f64,
    pitch_cents: f64,
    formant_cents: f64,
    ensemble: f64,
    preserve_vibrato: f64,
    humanize: f64,
    flex_tune: f64,
    retune_confidence: f64,
) -> bool {
    VOICE.with_borrow_mut(|slot| {
        let Some(v) = slot else { return false };
        let usual = Settings::default();
        let settings = Settings {
            retune_ms: retune,
            amount,
            scale: std::array::from_fn(|class| scale >> class & 1 == 1),
            tuning_anchor: usual.tuning_anchor + tuning,
            transpose_cents: pitch_cents,
            ensemble,
            preserve_vibrato,
            humanize,
            flex_tune,
            retune_confidence,
            ..usual
        };
        let taken = formant_cents.is_finite() && v.tuner.set_settings(settings).is_ok();
        if taken {
            v.formant_cents = formant_cents;
        }
        taken
    })
}

/// Tunes the first `frames` of the buffer in place.
#[unsafe(no_mangle)]
pub extern "C" fn process(frames: usize) {
    VOICE.with_borrow_mut(|slot| {
        let Some(v) = slot else { return };
        let Some(audio) = v.buffer.get_mut(..2 * frames) else { return };
        if v.tuner.process(audio).is_err() {
            return;
        }
        if let Some(formant) = &mut v.formant {
            let hz = v.tuner.input_hz().map(|f| f * (v.tuner.correction_cents() / 1200.0).exp2());
            // A wide shift moves the voice's own resonances some, which this puts back.
            formant.process(audio, v.formant_cents - v.tuner.envelope_shift_cents(), hz);
        }
    });
}

/// The pitch heard now, in Hz, or 0 where nothing's sung.
#[unsafe(no_mangle)]
pub extern "C" fn hz() -> f64 {
    VOICE.with_borrow(|slot| slot.as_ref().and_then(|v| v.tuner.input_hz()).unwrap_or(0.0))
}

/// How far that's being moved now, in cents.
#[unsafe(no_mangle)]
pub extern "C" fn cents() -> f64 {
    VOICE.with_borrow(|slot| slot.as_ref().map_or(0.0, |v| v.tuner.correction_cents()))
}
