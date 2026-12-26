//! The command line's arguments. The doc comments here are the `--help` text (`-h` shows each
//! first paragraph): keep them in step with the option tables of docs/usage.md.

use crate::cache::DEFAULT_LOCK_TIMEOUT;
use crate::pitch::Key;
use crate::settings::{
    ApproachMode, Arpeggio, Contour, Gate, Harmony, Quantize, RetuneMode, Ring, Scatter, Sub, TempoGrid, Vibrato,
    Wobble,
};
use crate::wav::SampleFormat;
use crate::{EXPORT_RATE, OUTPUT_RATES};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

/// The `--help` headings of the `render` options.
const EDITS: &str = "Note edits";
const TOOLS: &str = "Pitch correction and tools";
const CONTEXT: &str = "Musical context (used by the tools)";
const OUTPUT: &str = "Output format";

/// [`OUTPUT_RATES`], as the range of `--rate`.
const RATE_RANGE: std::ops::RangeInclusive<i64> = *OUTPUT_RATES.start() as i64..=*OUTPUT_RATES.end() as i64;

/// The exit codes, listed under `--help`.
const EXIT_CODES: &str = "\
Exit codes:
  0  success (also when a reader closes stdout early)
  1  internal error, or the output file cannot be written
  2  bad arguments or input, or a note index out of range
  3  the audio cannot be read or decoded
  4  cache error, or timed out waiting for another process
  5  a feature this tool does not support
  8  `cache path --check`: the file is not cached";

/// The channels of a render or a PCM stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(super) enum ChannelMode {
    /// Two channels
    #[default]
    Stereo,
    /// One channel
    Mono,
}

/// Melodic note detection, note editing and real-time pitch correction
///
/// Detects the notes of a melodic recording, such as a vocal, with the song's tuning, tempo and
/// key, and re-renders it with per-note edits and pitch-correction tools. `notes` and `render`
/// detect a file on first use and cache the result. `stream` tunes live PCM as it arrives.
#[derive(Parser, Debug)]
#[command(name = "notebend", version, after_long_help = EXIT_CODES)]
pub(super) struct Cli {
    /// Cache directory [default: $`NOTEBEND_CACHE_DIR`, else notebend in the temporary directory]
    #[arg(long, global = true, value_name = "DIR")]
    pub(super) cache_dir: Option<PathBuf>,
    /// Print JSON on stdout and JSON diagnostics on stderr (stream requires --info)
    #[arg(long, global = true)]
    pub(super) json: bool,
    /// Detect without reading or writing the cache
    #[arg(long, global = true)]
    pub(super) no_cache: bool,
    /// Seconds to wait for another process that is detecting the same file
    #[arg(long, global = true, value_name = "SECS", default_value_t = DEFAULT_LOCK_TIMEOUT.as_secs())]
    pub(super) lock_timeout: u64,
    #[command(subcommand)]
    pub(super) cmd: Cmd,
}

#[derive(Subcommand, Debug)]
pub(super) enum Cmd {
    /// Detect a file and cache the result (an optional warm-up for `notes` and `render`)
    Detect {
        /// Input audio: WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis or AIFF
        audio: PathBuf,
        /// Detect again, replacing the cached entry
        #[arg(long)]
        force: bool,
    },
    /// List the notes with the song's tuning, tempo and key, or show one note in full
    ///
    /// Notes cover the whole file in time order, silent stretches included. Pitches are 12-tone
    /// equal temperament names relative to A4 = 440 Hz. F1 to F3 are the formants of the note's
    /// voiced part, and "sibilant Hz" the spectral centroid of its sibilant parts: one value for a
    /// wholly sibilant note, else head/tail. Flags: silent (no pitch), sibilant (the whole note),
    /// sibilant-part, pitch-split and breath-split (split at a pitch change or a breath).
    Notes {
        /// Input audio: WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis or AIFF
        audio: PathBuf,
        /// Show only this note, in full (indices start at 0)
        index: Option<usize>,
    },
    /// List the beats of any music: a full mix, drums and chords included
    ///
    /// Unlike `notes`, this goes by where the energy rises and not by one melody, so it takes a
    /// finished song. Prints the tempo and each beat's time in seconds, and says so where nothing
    /// repeats steadily, as in speech. Nothing is cached.
    Beats {
        /// Input audio: WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis or AIFF
        audio: PathBuf,
    },
    /// Re-render a file with note edits and tools, and write it as WAVE
    ///
    /// The command line, plus an optional edits file, fully describes the output. Settings are
    /// layered, from lowest to highest priority: the edits file's `all` section, the note-edit
    /// flags, the edits file's `notes` section, then `--note` options. The musical context options
    /// only change a render when a pitch-correction or tool option is on.
    Render(Box<RenderArgs>),
    /// Tune raw interleaved f32 little-endian PCM from stdin to stdout in real time
    ///
    /// Use one voice at a known sample rate. Set the key or scale explicitly. No files,
    /// header, cache or whole-take detection. Use --info to query the delay without
    /// opening the stream.
    Stream(StreamArgs),
    /// Show or clear the detection cache
    Cache {
        #[command(subcommand)]
        cmd: CacheCmd,
    },
}

#[derive(Subcommand, Debug)]
pub(super) enum CacheCmd {
    /// Print the cache directory, or the entry directory of one file
    Path {
        /// Print this file's entry directory, and whether it is cached (on stderr)
        audio: Option<PathBuf>,
        /// Exit with code 8 when the file is not cached
        #[arg(long)]
        check: bool,
    },
    /// Remove every cache entry, or the entry of one file
    Clear {
        /// Remove only this file's entry
        audio: Option<PathBuf>,
    },
}

#[derive(Args, Debug)]
#[expect(clippy::struct_excessive_bools, reason = "one bool per clap flag")]
pub(super) struct RenderArgs {
    /// Input audio: WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis or AIFF
    pub(super) audio: PathBuf,
    /// Output WAVE file
    #[arg(short, long, value_name = "FILE")]
    pub(super) output: PathBuf,

    /// Pitch shift of every note, in semitones (within ±10000)
    #[arg(long, value_name = "ST", allow_hyphen_values = true, help_heading = EDITS)]
    pub(super) pitch: Option<f64>,
    /// Vibrato depth, in % (100 keeps it, 0 removes it, negative inverts it; within ±1000000)
    #[arg(long, value_name = "%", allow_hyphen_values = true, help_heading = EDITS)]
    pub(super) modulation: Option<f64>,
    /// Slow pitch movement, in % (100 keeps it, 0 flattens it; within ±1000000)
    #[arg(long, value_name = "%", allow_hyphen_values = true, help_heading = EDITS)]
    pub(super) drift: Option<f64>,
    /// Formant shift, in cents (within ±1000000)
    #[arg(long, value_name = "CENTS", allow_hyphen_values = true, help_heading = EDITS)]
    pub(super) formant: Option<f64>,
    /// Gain, in dB (at most 120)
    #[arg(long, value_name = "DB", allow_hyphen_values = true, help_heading = EDITS)]
    pub(super) amplitude: Option<f64>,
    /// Edits of note N over the flags above (repeatable), e.g. `3:pitch=-1,formant=100`
    ///
    /// The keys are pitch, modulation, drift, formant and amplitude, in the units of the flags.
    #[arg(long = "note", value_name = "N:KEY=V,..", allow_hyphen_values = true, help_heading = EDITS)]
    pub(super) notes: Vec<String>,
    /// Edits file (JSON): edits of all notes and of single notes, and tool settings
    #[arg(long, value_name = "FILE", help_heading = EDITS)]
    pub(super) edits: Option<PathBuf>,
    /// Start from a named sound: robot, machine, monster, choir, trance or drone
    ///
    /// A preset sets note edits and tools (`--help` lists each), filling only what the edits file
    /// leaves open; every flag given overrides it.
    #[arg(long, value_enum, value_name = "NAME", help_heading = EDITS)]
    pub(super) preset: Option<super::presets::Preset>,

    /// Pitch correction: how far to pull each note to the nearest semitone, 0 to 100 %
    ///
    /// With `--snap-to-key` or `--snap-scale`, notes are pulled to the nearest scale note instead
    /// (and pitch correction defaults to 0 %).
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) pitch_center: Option<f64>,
    /// Pitch drift correction: how far to flatten slow pitch movement, 0 to 100 %
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) pitch_drift: Option<f64>,
    /// Snap pitch correction to the key's scale (`--key`, else the detected key)
    #[arg(long, help_heading = TOOLS)]
    pub(super) snap_to_key: bool,
    /// Snap pitch correction to these pitch classes (0 = C), e.g. `0,2,4,5,7,9,11` for C major
    #[arg(long, value_name = "PCS", value_delimiter = ',', conflicts_with = "snap_to_key", help_heading = TOOLS)]
    pub(super) snap_scale: Option<Vec<i64>>,
    /// The melody's contour, in % (100 keeps it, 0 is a monotone, -100 mirrors it; within ±1000),
    /// about CENTER when given (a note, `A3`, or a frequency, `220hz`), e.g. `150` or `0:C4`
    ///
    /// How far each note, and the slow pitch movement inside it, stays from the centre: the voice's
    /// median pitch, unless given (a short clip's median may not be the voice's). At 0 every note
    /// is on the centre, at -100 rises become falls, above 100 the melody is exaggerated. It
    /// follows pitch correction, which does not correct the result again.
    #[arg(long, value_name = "%[:CENTER]", allow_hyphen_values = true, help_heading = TOOLS)]
    pub(super) contour: Option<Contour>,
    /// How far the formants follow the melody, in % (negative: the other way; within ±1000)
    ///
    /// Each note's formants shift by this share of its distance from the voice's median pitch, on
    /// top of `--formant`. Positive makes a higher note sound like a smaller voice (at 100, as far
    /// as speeding up a tape would); negative makes it a larger one, a voice no person has.
    #[arg(long, value_name = "%", allow_hyphen_values = true, help_heading = TOOLS)]
    pub(super) formant_follow: Option<f64>,
    /// The transition between joined notes, 0 to 300 % of its usual length
    ///
    /// How long the change from one note's pitch shift and formant shift to the next one's takes:
    /// 100 keeps it (30 % of the shorter note), 0 changes at the boundary at once (with
    /// `--pitch-center 100 --modulation 0`, pitch that steps), 300 spreads it over 90 %.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) pitch_transition: Option<f64>,
    /// Vibrato added to held notes: its depth in cents (up to 600) and rate in Hz (0.1 to 20), e.g. `40` or `30:6`
    ///
    /// The depth is to each side of the pitch; the rate defaults to 5.5 Hz. The vibrato starts
    /// 0.2 s into a held note and fades in over 0.25 s, so short notes get none.
    #[arg(long, value_name = "CENTS[:HZ]", help_heading = TOOLS)]
    pub(super) vibrato: Option<Vibrato>,
    /// An arpeggio on held notes: the grid of its steps and its pattern, e.g. `1/8` or `1/16:updown`
    ///
    /// A held note changes tone at each line of the grid (as `--quantize` names grids, from the
    /// tempo given or detected): the note, then the scale tones a third and a fifth above it,
    /// and over again (`up`, the default), below it (`down`), or up and back (`updown`). The
    /// scale is `--snap-scale`'s when given, else that of the key (`--key`, or detected).
    #[arg(long, value_name = "GRID[:PATTERN]", help_heading = TOOLS)]
    pub(super) arpeggio: Option<Arpeggio>,
    /// Harmony voices: their scale degrees and level, e.g. `3,5` or `-3:40`
    ///
    /// A voice per degree (up to 4), each on the scale tone that many tones from the lead's note
    /// (3: a third above, major or minor as the scale has it; -3: a third below; 8: an octave),
    /// at the level given in % of the lead's [default: 50]. The scale is `--snap-scale`'s when
    /// given, else that of the key. A voice has no sibilants.
    #[arg(long, value_name = "DEGREES[:%]", allow_hyphen_values = true, help_heading = TOOLS)]
    pub(super) harmony: Option<Harmony>,
    /// A double of the lead at this level, 0 to 100 % of the lead's
    ///
    /// A copy a few cents sharp, differently from note to note, and 20 ms late, without sibilants.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) double: Option<f64>,
    /// A voice under the lead, at this level in percent, one octave down (or OCTAVES, 1 or 2),
    /// e.g. `60` or `80:2`
    ///
    /// Only the pitch moves: the voice keeps the lead's formants, so it sounds like a deeper part
    /// of the same voice rather than a slowed-down tape. It sings only where the lead does, without
    /// sibilants, and `--bloom` holds it back like the other added voices.
    #[arg(long, value_name = "%[:OCTAVES]", help_heading = TOOLS)]
    pub(super) sub: Option<Sub>,
    /// Hold the added voices (`--harmony`, `--double`) back to held notes, 0 to 100 %
    ///
    /// At 100 they are silent in notes held up to 0.25 s and at their level in notes held 0.6 s
    /// or more, and fade in over the first 0.35 s of those.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) bloom: Option<f64>,
    /// Experimental: the vocal tract length to give the voice, 8 to 25 cm
    ///
    /// About 17 for a man, 14.5 for a woman, 12 for a child. The formants of every sung note are
    /// shifted from the length the voice's own formants speak of (the median over its notes) to
    /// this one, on top of `--formant`.
    #[arg(long, value_name = "CM", help_heading = TOOLS)]
    pub(super) voice_size: Option<f64>,
    /// Experimental: keep the vowel of notes whose pitch passes their first formant
    ///
    /// Such a note's formants are raised just far enough for its first formant (as `notes`
    /// measures it) to reach the pitch.
    #[arg(long, help_heading = TOOLS)]
    pub(super) vowel_guard: bool,
    /// Continuously correct the pitch toward a scale tone in 0 to 1000 ms
    ///
    /// Use 0 for stepped glides and flat notes, or 20 to 50 ms to keep fast movements.
    /// Modern follows each note through vibrato. For the original effect, use
    /// `--retune-mode classic`. The four expression controls start at 0 %.
    /// The scale is `--snap-scale`'s or `--snap-to-key`'s when given, else `--key`'s when given,
    /// else every semitone, on the grid of `--doc-tuning-anchor` (A = 440 Hz unless given).
    #[arg(long, value_name = "MS", help_heading = TOOLS)]
    pub(super) retune: Option<f64>,
    #[command(flatten)]
    pub(super) expression: ExpressionArgs,
    /// How `--quantize`, `--retune` and `--vibrato` treat each note's approach: auto, keep or
    /// correct [default: auto]
    ///
    /// The approach is what a sung note does before it arrives: an unvoiced lead-in (a "p", a
    /// breath), then the scoop or glide from where the voice starts to where the pitch settles.
    /// keep leaves it as sung: `--quantize` puts the voice onset on the grid, so the lead-in stays
    /// ahead of the beat; `--retune` corrects the note and carries the scoop into it; `--vibrato`
    /// counts its delay from where the pitch arrives. correct treats it as part of the note: the
    /// anchor goes on the grid, the scoop is retuned like the rest, and the vibrato delay starts
    /// with the voice. auto keeps it for `--retune` from 20 ms (faster, the steps through the
    /// scoop are the hard-tuned sound) and otherwise corrects it.
    #[arg(long, value_name = "MODE", help_heading = TOOLS)]
    pub(super) approach: Option<ApproachMode>,
    /// Notes jump to other scale tones: up to STEPS (1 to 7) up or down, on % of the notes (100
    /// unless given), e.g. `3` or `2:40`
    ///
    /// A jump of one step is twice as likely as one of two, and so on; each note keeps how far it
    /// is sung off its tone, and the jumps are the same in every render. The scale is `--retune`'s.
    /// With `--retune 0 --modulation 0`, a flat robotic voice that leaps between syllables.
    #[arg(long, value_name = "STEPS[:%]", help_heading = TOOLS)]
    pub(super) scatter: Option<Scatter>,
    /// Sweep the formants up and down by CENTS (0 to 1200) at HZ (1 unless given), e.g. `300` or
    /// `500:0.5`
    ///
    /// The vowel colour wobbles, wah or talk-box style, while the pitch stays; the sweep runs in
    /// output time from the start, the same for the added voices.
    #[arg(long, value_name = "CENTS[:HZ]", help_heading = TOOLS)]
    pub(super) wobble: Option<Wobble>,
    /// Chop the level on a tempo grid: down by DEPTH % (100 unless given) for the last OFF % of
    /// each step (30 unless given), e.g. `1/16`, `1/8:60` or `1/16:100:50`
    ///
    /// The grids are `--quantize`'s, under the tempo given (`--tempo`, to lock to a track) or
    /// detected, with 3 ms edges. A trance gate: short cuts chop, while a half-and-half chop at a
    /// slow tempo sounds more like a tremolo.
    #[arg(long, value_name = "GRID[:DEPTH[:OFF]]", help_heading = TOOLS)]
    pub(super) gate: Option<Gate>,
    /// Ring-modulate by a sine at RATIO (0.1 to 8) times the rendered pitch, mixed in at % (100
    /// unless given), e.g. `1.5` or `0.5:60`
    ///
    /// Each partial splits in two at the ratio's distance, so the voice turns metallic while it
    /// keeps to the tune: whole ratios stay on the note's harmonics, halves add the octave below
    /// (0.5 growls), others ring like a bell. The sine follows the pitch as rendered, after every
    /// other tool, and holds it between notes; it runs over the added voices too.
    #[arg(long, value_name = "RATIO[:%]", help_heading = TOOLS)]
    pub(super) ring: Option<Ring>,
    /// Freeze each held note this many seconds in (0 to 10): it holds that moment as a steady
    /// drone until 0.15 s before its end, then ends as sung
    ///
    /// Pitch, vibrato and vowel stop moving, while the note keeps its length and the other tools
    /// still shape it. Notes too short to drone for 0.1 s are left alone.
    #[arg(long, value_name = "SECONDS", help_heading = TOOLS)]
    pub(super) freeze: Option<f64>,
    /// Leveling of loud notes, 0 to 100 %
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) leveling_loud: Option<f64>,
    /// Leveling of quiet notes, 0 to 100 %
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) leveling_quiet: Option<f64>,
    /// Time quantizing to a grid by a strength of 0 to 100 %, e.g. `1/16:100` or `auto:50`
    ///
    /// The grid is 1/4, 1/8, 1/16 or 1/32, with T for triplets (`1/8T`; 1/4T is not supported),
    /// or auto to choose it from the tempo.
    #[arg(long, value_name = "GRID:%", help_heading = TOOLS)]
    pub(super) quantize: Option<Quantize>,
    /// Attack speed, -1000 to 1000 % (positive is faster)
    #[arg(long, value_name = "%", allow_hyphen_values = true, help_heading = TOOLS)]
    pub(super) attack_speed: Option<f64>,
    /// The notes `--attack-speed` changes [default: all]
    #[arg(long, value_name = "N,..", value_delimiter = ',', help_heading = TOOLS)]
    pub(super) attack_notes: Option<Vec<usize>>,
    /// Fade in the `--fade-notes` as far as they allow
    #[arg(long, help_heading = TOOLS)]
    pub(super) fade_in: bool,
    /// Fade out the `--fade-notes` as far as they allow
    #[arg(long, help_heading = TOOLS)]
    pub(super) fade_out: bool,
    /// The notes `--fade-in` and `--fade-out` change [default: all]
    #[arg(long, value_name = "N,..", value_delimiter = ',', help_heading = TOOLS)]
    pub(super) fade_notes: Option<Vec<usize>>,
    /// Sibilant level, -100 to 100 % (negative is quieter)
    #[arg(long, value_name = "%", allow_hyphen_values = true, help_heading = TOOLS)]
    pub(super) sibilant: Option<f64>,
    /// De-essing: how far to turn down the harsh sibilants only, 0 to 100 %
    ///
    /// A sibilant part is harsh when its spectral centroid (the `sibilant Hz` of `notes`) lies at
    /// or above `--de-ess-above`: an "s" is turned down, an "sh" or an "f" keeps its level. A part
    /// up to 1 kHz below that is turned down in proportion.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) de_ess: Option<f64>,
    /// The spectral centroid from which `--de-ess` turns a sibilant down, 500 to 11000 Hz [default: 5000]
    #[arg(long, value_name = "HZ", help_heading = TOOLS)]
    pub(super) de_ess_above: Option<f64>,

    /// Reference tuning: middle C in absolute cents (6000 at A = 440 Hz) [default: detected]
    ///
    /// 6036 is 36 cents sharp.
    #[arg(long, value_name = "CENTS", help_heading = CONTEXT)]
    pub(super) tuning_anchor: Option<f64>,
    /// The anchor of pitch correction's semitone grid, in absolute cents [default: 6000]
    ///
    /// A project file's tuning anchor. It switches no tool on.
    #[arg(long, alias = "document-tuning-anchor", value_name = "CENTS", help_heading = CONTEXT)]
    pub(super) doc_tuning_anchor: Option<f64>,
    /// A constant tempo grid, e.g. `0.25,0.5` [default: detected]
    ///
    /// T0 is the start of the first beat (s), QUARTER the beat length (0.001 to 3600 s) and SUB
    /// the subdivision (1 to 64; 2 = binary, the default, 3 = triplets).
    #[arg(
        long,
        value_name = "T0,QUARTER[,SUB]",
        allow_hyphen_values = true,
        conflicts_with = "given_timeline",
        help_heading = CONTEXT
    )]
    pub(super) tempo: Option<TempoGrid>,
    /// A tempo timeline file (JSON) to use instead of the detected tempo
    ///
    /// Quarter-note anchors pinned to times, and subdivision regions; docs/usage.md describes the
    /// format.
    #[arg(long, value_name = "FILE", help_heading = CONTEXT)]
    pub(super) given_timeline: Option<PathBuf>,
    /// The key of `--snap-to-key`, e.g. `A#:major` or `D:minor` [default: detected]
    #[arg(long, value_name = "TONIC:MODE", help_heading = CONTEXT)]
    pub(super) key: Option<Key>,

    /// Sample rate in Hz, 8000 to 768000 (rendered at this rate, not resampled)
    #[arg(
        long,
        value_name = "HZ",
        default_value_t = EXPORT_RATE,
        value_parser = clap::value_parser!(u32).range(RATE_RANGE),
        help_heading = OUTPUT
    )]
    pub(super) rate: u32,
    /// Sample format: 8, 16, 24, 32 (integer) or f32 (float)
    ///
    /// Integer formats are not dithered and are truncated. Peaks over full scale are first brought
    /// down to -0.3 dBFS by a look-ahead limiter (`--no-limit`: clipped instead); float output
    /// keeps them.
    #[arg(long, value_name = "BITS", default_value_t = SampleFormat::default(), help_heading = OUTPUT)]
    pub(super) bits: SampleFormat,
    /// Clip peaks over full scale in integer output instead of limiting them
    #[arg(long, help_heading = OUTPUT)]
    pub(super) no_limit: bool,
    /// Output channels (stereo duplicates mono sources, mono requires a mono source)
    #[arg(long, value_enum, value_name = "MODE", default_value_t = ChannelMode::default(), help_heading = OUTPUT)]
    pub(super) channels: ChannelMode,
}

/// The expression controls shared by file and streaming retuning.
#[derive(Args, Debug)]
pub(super) struct ExpressionArgs {
    /// How `--retune` selects targets: modern (default) or classic
    ///
    /// Modern follows the note through vibrato and resists small movements across a
    /// midpoint. Classic is Notebend's original effect, chasing the nearest tone at each point.
    #[arg(long, value_name = "MODE", help_heading = TOOLS)]
    pub(super) retune_mode: Option<RetuneMode>,
    /// Keep this much of the singer's vibrato out of `--retune`, even at 0 ms (0 to 100 %)
    ///
    /// The remaining motion follows the retune speed. This preserves an existing vibrato.
    /// The file renderer also has `--vibrato` to add one after correction.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) preserve_vibrato: Option<f64>,
    /// Slow `--retune` on sustained notes while keeping short notes tight (0 to 100 %)
    ///
    /// From 150 to 450 ms into a held note the extra retune time fades in, up to 150 ms
    /// at 100 %. The initial attack uses the original speed, even at 0 ms.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) humanize: Option<f64>,
    /// Narrow the `--retune` range around each scale tone so bends pass through (0 to 100 %)
    ///
    /// At 50 % the correction fades out halfway to the midpoint between neighboring tones.
    /// At 0 % all pitches are corrected. At 100 % the retuner passes everything through.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) flex_tune: Option<f64>,
    /// Ease off `--retune` where the pitch is uncertain, e.g. in breathy singing (0 to 100 %)
    ///
    /// At 100 % very uncertain regions keep their original pitch. Clear voiced regions
    /// get the full correction. At 0 % only the voiced/unvoiced decision is used.
    #[arg(long, value_name = "%", help_heading = TOOLS)]
    pub(super) retune_confidence: Option<f64>,
}

#[derive(Args, Debug)]
pub(super) struct StreamArgs {
    /// Input and output sample rate, 8000 to 192000 Hz
    #[arg(long, value_name = "HZ", default_value_t = EXPORT_RATE)]
    pub(super) rate: u32,
    /// Input and output channels
    #[arg(long, value_enum, default_value = "mono")]
    pub(super) channels: ChannelMode,
    /// Retune time, 0 to 1000 ms (0 for hard tuning)
    #[arg(long, value_name = "MS", default_value_t = crate::live::Settings::default().retune_ms)]
    pub(super) retune: f64,
    #[command(flatten)]
    pub(super) expression: ExpressionArgs,
    /// Scale, e.g. A:minor or C:major (default: chromatic)
    #[arg(long, value_name = "TONIC:MODE", conflicts_with = "snap_scale")]
    pub(super) key: Option<Key>,
    /// Explicit pitch classes, e.g. 0,2,4,5,7,9,11 (0 = C)
    #[arg(long, value_delimiter = ',', value_name = "PCS")]
    pub(super) snap_scale: Option<Vec<i64>>,
    /// Grid anchor in absolute cents (6000 at A440)
    #[arg(long, value_name = "CENTS", default_value_t = crate::settings::MacroSettings::DEFAULT_DOCUMENT_TUNING_ANCHOR_CENTS)]
    pub(super) doc_tuning_anchor: f64,
    /// Compensate for latency on a finite input by trimming the leading delay and flushing the end
    #[arg(long)]
    pub(super) compensate: bool,
    /// Report the format and algorithmic latency, then exit without reading audio
    #[arg(long)]
    pub(super) info: bool,
}

#[cfg(test)]
mod tests {
    use super::Cli;
    use clap::CommandFactory;

    #[test]
    fn every_command_and_option_has_help_text() {
        fn check(cmd: &clap::Command, path: &str) {
            assert!(cmd.get_about().is_some(), "{path}: no about text");
            for arg in cmd.get_arguments().filter(|a| !["help", "version"].contains(&a.get_id().as_str())) {
                assert!(arg.get_help().is_some(), "{path} {}: no help text", arg.get_id());
            }
            for sub in cmd.get_subcommands().filter(|s| s.get_name() != "help") {
                check(sub, &format!("{path} {}", sub.get_name()));
            }
        }
        Cli::command().debug_assert();
        let mut cmd = Cli::command();
        cmd.build();
        check(&cmd, "notebend");
    }
}
