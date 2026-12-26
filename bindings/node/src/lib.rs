//! Notebend as WebAssembly, for the npm package: the command line, as [`command`], and what
//! `index.js` makes functions of, for a program that has its audio decoded: the beats of any music,
//! the notes of one voice, and that voice rendered again with its notes changed. `index.js` writes
//! samples and settings into this memory, and reads JSON and samples back. Memory is never given
//! back, so it starts an instance for each recording.
use notebend::settings::{Edits, MacroSettings, NoteEdit, SnapScale, ToolSettings};
use notebend::{Detection, Interleaved, MusicalContext, analyze_context, detect, find_beats};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::io::Write;

thread_local! {
    static SAMPLES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static ASKED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ANSWER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static RENDERED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static HEARD: RefCell<Option<(Detection, MusicalContext)>> = const { RefCell::new(None) };
}

/// One note, its times in seconds. A silence or a breath between notes is one too, without a
/// pitch, as edits go by a note's place among them all.
#[derive(Serialize)]
struct Note {
    from: f64,
    to: f64,
    /// Its pitch in cents above MIDI note 0, or null where nothing's sung.
    cents: Option<f64>,
    /// Whether it's a silence, which makes room for a note that moves as no breath does.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    silent: bool,
}

#[derive(Serialize)]
struct Heard {
    notes: Vec<Note>,
    key: Option<String>,
    /// How far the whole take is tuned from A = 440 Hz, in cents.
    tuning: f64,
}

/// What [`render`] is asked.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asked {
    /// The tools and their settings, by the names an edits file's `macros` has.
    #[serde(default)]
    tools: ToolSettings,
    /// The pitch classes to tune to, `[0, 2, 4, 5, 7, 9, 11]` for C major. None: every semitone.
    scale: Option<SnapScale>,
    /// Single notes' edits, each with the note's place in what [`notes`] gave.
    #[serde(default)]
    edits: Vec<(usize, NoteEdit)>,
}

#[derive(Serialize)]
struct Failed {
    error: String,
}

/// Runs the command line on the arguments the host gives, and gives its exit status.
#[unsafe(no_mangle)]
pub extern "C" fn command() -> u32 {
    let status = notebend::cli::status();
    // A program's end does this, and here none ends.
    let _ = std::io::stdout().flush();
    u32::from(status)
}

/// Room for `n` samples, as a byte offset. Take the memory's view after this, as it may grow.
#[unsafe(no_mangle)]
pub extern "C" fn room(n: usize) -> *mut f32 {
    SAMPLES.with_borrow_mut(|samples| {
        *samples = vec![0.0; n];
        samples.as_mut_ptr()
    })
}

/// Room for `n` bytes of JSON, as a byte offset, for what [`render`] is asked.
#[unsafe(no_mangle)]
pub extern "C" fn ask(n: usize) -> *mut u8 {
    ASKED.with_borrow_mut(|asked| {
        *asked = vec![0; n];
        asked.as_mut_ptr()
    })
}

fn say(answer: &impl Serialize) -> usize {
    let answer = serde_json::to_vec(answer).unwrap_or_default();
    let length = answer.len();
    ANSWER.set(answer);
    length
}

/// Finds the beats of the mono samples written, taken at `rate` Hz, and gives the length in bytes
/// of the answer: `{"bpm": 128.0, "beats": [0.214], "confidence": 0.95}`, as `notebend beats --json`
/// has it.
#[unsafe(no_mangle)]
pub extern "C" fn beats(rate: u32) -> usize {
    say(&Interleaved::new(rate, 1, SAMPLES.take()).map(|audio| find_beats(&audio.into())))
}

fn hear(channels: usize, rate: u32) -> Result<Heard, String> {
    let audio = Interleaved::new(rate, channels, SAMPLES.take()).ok_or("not whole frames of its channels")?;
    let heard = detect(audio.into()).map_err(|e| e.to_string())?;
    let context = analyze_context(&heard).map_err(|e| e.to_string())?;
    let rate = f64::from(rate);
    let notes = heard
        .notes()
        .iter()
        .map(|n| Note {
            from: n.start as f64 / rate,
            to: (n.start + n.len) as f64 / rate,
            // A breath or a consonant split off a note has that note's pitch, and no voice in it.
            cents: n.pitch_center.filter(|_| !n.silent && n.approach.is_some()),
            silent: n.silent,
        })
        .collect();
    let said = Heard { notes, key: context.key.map(|key| key.to_string()), tuning: context.cents_from_a440() };
    HEARD.set(Some((heard, context)));
    Ok(said)
}

/// Finds the notes of the interleaved samples written, one or two channels of one voice, and gives
/// the length in bytes of the answer, or of `{"error"}`. They're kept for [`render`].
#[unsafe(no_mangle)]
pub extern "C" fn notes(channels: usize, rate: u32) -> usize {
    match hear(channels, rate) {
        Ok(said) => say(&said),
        Err(error) => say(&Failed { error }),
    }
}

fn change(rate: u32) -> Result<Vec<f32>, String> {
    let asked: Asked = serde_json::from_slice(&ASKED.take()).map_err(|e| e.to_string())?;
    HEARD.with_borrow(|heard| {
        let (heard, context) = heard.as_ref().ok_or("notes() comes before render()")?;
        let mut edits = vec![None; heard.notes().len()];
        for (note, edit) in asked.edits {
            *edits.get_mut(note).ok_or_else(|| format!("there's no note {note}"))? = Some(edit);
        }
        let settings = MacroSettings { tools: asked.tools, snap_scale: asked.scale, ..MacroSettings::default() };
        notebend::render(heard, &Edits::PerNote(edits), &settings, Some(context), rate)
            .map(Interleaved::into_samples)
            .map_err(|e| e.to_string())
    })
}

/// Renders the notes last found with what was asked, at `rate` Hz, in the channels they came in.
/// Gives how many samples there are at [`rendered`], or 0 with `{"error"}` at [`answer`], whose
/// length is [`answered`].
#[unsafe(no_mangle)]
pub extern "C" fn render(rate: u32) -> usize {
    match change(rate) {
        Ok(samples) => {
            let length = samples.len();
            RENDERED.set(samples);
            length
        }
        Err(error) => {
            say(&Failed { error });
            0
        }
    }
}

/// Where the last answer is, as a byte offset.
#[unsafe(no_mangle)]
pub extern "C" fn answer() -> *const u8 {
    ANSWER.with_borrow(Vec::as_ptr)
}

/// The last answer's length in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn answered() -> usize {
    ANSWER.with_borrow(Vec::len)
}

/// Where what was last rendered is, as a byte offset.
#[unsafe(no_mangle)]
pub extern "C" fn rendered() -> *const f32 {
    RENDERED.with_borrow(Vec::as_ptr)
}
