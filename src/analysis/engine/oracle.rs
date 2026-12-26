//! Test oracle: a recorded run's grid curves are replayed under a lead of silence, moved by it,
//! to measure one stage's framing effect alone.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::dsp::GRID_RATE;

/// Recorded grid curves by name.
pub(crate) type Curves = HashMap<&'static str, Vec<f64>>;

enum Mode {
    Record(HashMap<&'static str, Vec<f64>>),
    /// Curves to replay, the replaying run's lead (seconds), and which names.
    Replay {
        curves: HashMap<&'static str, Vec<f64>>,
        lead_s: f64,
        names: Vec<String>,
    },
}

thread_local! {
    static MODE: RefCell<Option<Mode>> = const { RefCell::new(None) };
    static NOTES: RefCell<Vec<(&'static str, [f64; 4])>> = const { RefCell::new(Vec::new()) };
}

/// Notes a record of `kind` while a run records.
pub(super) fn note(kind: &'static str, values: [f64; 4]) {
    if MODE.with(|m| matches!(*m.borrow(), Some(Mode::Record(_)))) {
        NOTES.with(|n| n.borrow_mut().push((kind, values)));
    }
}

/// The records noted since the last call.
pub(crate) fn take_notes() -> Vec<(&'static str, [f64; 4])> {
    NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()))
}

/// Records `curve` under `name`, or replaces it with the recorded one moved by the lead.
pub(super) fn tap(name: &'static str, curve: &mut [f64]) {
    MODE.with(|m| match m.borrow_mut().as_mut() {
        Some(Mode::Record(map)) => {
            map.insert(name, curve.to_vec());
        }
        Some(Mode::Replay { curves, lead_s, names }) if names.iter().any(|n| n == name) => {
            let Some(src) = curves.get(name) else { return };
            for (g, v) in curve.iter_mut().enumerate() {
                // The recorded run's position of this point.
                let pos = g as f64 - *lead_s * GRID_RATE;
                let (k, frac) = (pos.floor(), pos - pos.floor());
                let at = |i: f64| src[(i.max(0.0) as usize).min(src.len() - 1)];
                *v = if frac < 1e-9 { at(k) } else { at(k) * (1.0 - frac) + at(k + 1.0) * frac };
            }
        }
        _ => {}
    });
}

/// [`tap`] for a mask (true where above one half on replay).
pub(super) fn tap_mask(name: &'static str, mask: &mut [bool]) {
    let mut v: Vec<f64> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    tap(name, &mut v);
    for (b, x) in mask.iter_mut().zip(v) {
        *b = x > 0.5;
    }
}

/// Runs `f` recording the tapped curves.
pub(crate) fn recording<T>(f: impl FnOnce() -> T) -> (T, HashMap<&'static str, Vec<f64>>) {
    MODE.with(|m| *m.borrow_mut() = Some(Mode::Record(HashMap::new())));
    let out = f();
    let Some(Mode::Record(map)) = MODE.with(|m| m.borrow_mut().take()) else { unreachable!() };
    (out, map)
}

/// Runs `f` replaying the curves `names` of `curves` under a lead of `lead_s` seconds.
pub(crate) fn replaying<T>(
    curves: HashMap<&'static str, Vec<f64>>,
    lead_s: f64,
    names: Vec<String>,
    f: impl FnOnce() -> T,
) -> T {
    MODE.with(|m| *m.borrow_mut() = Some(Mode::Replay { curves, lead_s, names }));
    let out = f();
    MODE.with(|m| *m.borrow_mut() = None);
    out
}
