//! One WebAssembly instance per voice effect. The host writes interleaved stereo
//! into the fixed scratch buffer and reads the processed signal from the same view.
mod formant;

use formant::Formant;
use notebend::live::{Processor, Settings};
use std::{cell::RefCell, f64::consts::TAU};

const FRAMES: usize = 128;
thread_local! {
    static VOICE: RefCell<Option<Voice>> = const { RefCell::new(None) };
}

struct Voice {
    buffer: [f32; FRAMES * 2],
    pitch: Processor,
    size: Formant,
    rate: f64,
    phase: f64,
}

/// Return the byte offset of the stable audio buffer, or null for an unsupported rate.
#[unsafe(no_mangle)]
pub extern "C" fn init(rate: u32) -> *mut f32 {
    let Ok(pitch) = Processor::new(rate, 2, Settings::default()) else { return std::ptr::null_mut() };
    VOICE.with_borrow_mut(|slot| {
        let voice = slot.insert(Voice {
            buffer: [0.0; FRAMES * 2],
            pitch,
            size: Formant::new(rate),
            rate: f64::from(rate),
            phase: 0.0,
        });
        voice.buffer.as_mut_ptr()
    })
}

/// All controls except pitch (semitones) are percentages. Positive size enlarges the voice.
#[unsafe(no_mangle)]
pub extern "C" fn process(frames: usize, retune: f64, size: f64, pitch: f64, vibrato: f64, choir: f64) {
    VOICE.with_borrow_mut(|slot| {
        let Some(v) = slot else { return };
        if frames > FRAMES || ![retune, size, pitch, vibrato, choir].iter().all(|x| x.is_finite()) {
            return;
        }
        // The last part of the dial exaggerates the jumps for a speaking voice.
        let amount = (retune / 75.0).clamp(0.0, 1.0);
        let mut settings = Settings {
            retune_ms: 90.0 * (1.0 - amount).powi(2),
            amount: 100.0 * amount,
            transpose_cents: 100.0 * pitch.clamp(-12.0, 12.0) + 1.6 * vibrato.clamp(0.0, 100.0) * v.phase.sin(),
            ensemble: choir.clamp(0.0, 100.0),
            ..Settings::default()
        };
        // Thin the available notes from chromatic to major to a simple triad.
        let remove = ((retune - 75.0).clamp(0.0, 25.0) * 9.0 / 25.0).round() as usize;
        for &note in &[1, 6, 10, 3, 8, 11, 5, 2, 9][..remove] {
            settings.scale[note] = false;
        }
        v.phase = (v.phase + TAU * 5.3 * frames as f64 / v.rate) % TAU;
        let audio = &mut v.buffer[..2 * frames];
        if v.pitch.set_settings(settings).is_err() || v.pitch.process(audio).is_err() {
            return;
        }
        let hz = v.pitch.input_hz().map(|f| f * (v.pitch.correction_cents() / 1200.0).exp2());
        // One positive size unit lowers the envelope by six cents.
        let compensate = v.pitch.envelope_shift_cents() / 6.0;
        v.size.process(audio, size.clamp(-100.0, 100.0) + compensate, hz);
    });
}
