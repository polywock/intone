//! Synthetic tempo-truth sets: sung melodies on a known beat grid, for scoring tempo and beat
//! tracking ([`Set::scenarios`]). Meters 3/4, 4/4 and 6/8 at 44 to 180 BPM, with several note
//! values, tempo changes, rests, noise and consonants. Two seeded, frozen sets: [`Set::Dev`] to
//! develop on, [`Set::Holdout`] to judge on.

use crate::synth::{self, NoiseEvent, NoiseKind, Note, Scenario, Vibrato, Vowel};
use crate::{XorShift64, sha256_hex, wav};

/// One of the two sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    /// The scenarios a tracker is developed on.
    Dev,
    /// The scenarios a tracker is judged on, never tuned on.
    Holdout,
}

impl Set {
    /// The set's name, `"dev"` or `"holdout"`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Set::Dev => "dev",
            Set::Holdout => "holdout",
        }
    }

    /// The scenarios, in a fixed order.
    #[must_use]
    pub fn scenarios(self) -> Vec<TempoScenario> {
        let first_seed = match self {
            Set::Dev => 1000,
            Set::Holdout => 2000,
        };
        self.specs().iter().zip(first_seed..).map(|(s, seed)| s.build(seed)).collect()
    }

    /// [`set_digest`] the set was frozen with (libm may differ in the last bits).
    #[must_use]
    pub fn frozen_digest(self) -> &'static str {
        match self {
            Set::Dev => "44dbbd1aac53771fed9c19c79f553b4c40a688eda26c6a9a6c6243d6325ae204",
            Set::Holdout => "07ca11497d8dc827c6647113b7203892871eb79b13bfa5ce5124c2f510a2af3f",
        }
    }

    /// Bars per phrase; a phrase ends on a held note or rest.
    fn phrase_bars(self) -> usize {
        match self {
            Set::Dev => 2,
            Set::Holdout => 4,
        }
    }

    /// The bar that is a rest in a scenario with rests.
    fn rest_bar(self) -> usize {
        match self {
            Set::Dev => 3,
            Set::Holdout => 4,
        }
    }

    /// Vowels, weighted by how often each is listed.
    fn vowels(self) -> &'static [Vowel] {
        match self {
            Set::Dev => &[Vowel::A, Vowel::E, Vowel::O, Vowel::A, Vowel::I],
            Set::Holdout => &[Vowel::U, Vowel::O, Vowel::I, Vowel::E, Vowel::A, Vowel::O, Vowel::U],
        }
    }
}

/// A time signature of the sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Meter {
    /// 3/4: three quarter beats.
    ThreeFour,
    /// 4/4: four quarter beats.
    FourFour,
    /// 6/8: two dotted-quarter beats of three eighths.
    SixEight,
}

impl Meter {
    /// The time signature, `(numerator, denominator)`.
    #[must_use]
    pub fn signature(self) -> (u32, u32) {
        match self {
            Meter::ThreeFour => (3, 4),
            Meter::FourFour => (4, 4),
            Meter::SixEight => (6, 8),
        }
    }

    /// Counted beats per bar.
    #[must_use]
    pub fn beats_per_bar(self) -> usize {
        match self {
            Meter::ThreeFour => 3,
            Meter::FourFour => 4,
            Meter::SixEight => 2,
        }
    }

    /// Eighth notes per counted beat.
    fn eighths_per_beat(self) -> usize {
        match self {
            Meter::ThreeFour | Meter::FourFour => 2,
            Meter::SixEight => 3,
        }
    }

    /// `"3/4"`, `"4/4"` or `"6/8"`.
    fn tag(self) -> &'static str {
        match self {
            Meter::ThreeFour => "3/4",
            Meter::FourFour => "4/4",
            Meter::SixEight => "6/8",
        }
    }
}

/// The note values a melody moves in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoteValues {
    /// One note per beat; in the held-out set, some notes of two beats.
    Quarters,
    /// Eighth notes; in the held-out set, some pairs of sixteenths.
    Eighths,
    /// Mix of the above (the held-out set adds triplets and short-long rhythms).
    Mixed,
}

impl NoteValues {
    /// `"quarters"`, `"eighths"` or `"mixed"`.
    fn name(self) -> &'static str {
        match self {
            NoteValues::Quarters => "quarters",
            NoteValues::Eighths => "eighths",
            NoteValues::Mixed => "mixed",
        }
    }
}

/// A voice, by its register: the five of [`Set::Dev`], then the five of [`Set::Holdout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Voice {
    /// Around G2.
    Bass,
    /// Around C3.
    Baritone,
    /// Around A3.
    Tenor,
    /// Around E4.
    Alto,
    /// Around A4.
    Soprano,
    /// Around A2.
    BassBaritone,
    /// Around D3.
    Baritenor,
    /// Around G3.
    Countertenor,
    /// Around C#4.
    Contralto,
    /// Around F#4.
    Mezzo,
}

/// How a [`Voice`] sounds.
struct Timbre {
    /// Tonic of its key, MIDI.
    tonic: f64,
    /// [`Scenario::formant_scale`].
    formant_scale: f64,
    /// [`Scenario::tilt`].
    tilt: f64,
}

impl Voice {
    fn timbre(self) -> Timbre {
        let (tonic, formant_scale, tilt) = match self {
            Voice::Bass => (43.0, 0.92, 1.1),
            Voice::Baritone => (48.0, 0.96, 1.0),
            Voice::Tenor => (57.0, 1.0, 1.0),
            Voice::Alto => (64.0, 1.12, 0.9),
            Voice::Soprano => (69.0, 1.18, 0.8),
            Voice::BassBaritone => (45.0, 0.94, 1.05),
            Voice::Baritenor => (50.0, 0.98, 0.95),
            Voice::Countertenor => (55.0, 1.04, 0.95),
            Voice::Contralto => (61.0, 1.08, 0.9),
            Voice::Mezzo => (66.0, 1.15, 0.85),
        };
        Timbre { tonic, formant_scale, tilt }
    }
}

/// A stretch of constant tempo.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoSection {
    /// Its first beat, seconds.
    pub start_s: f64,
    /// Where it ends, seconds.
    pub end_s: f64,
    /// Its tempo, counted beats per minute.
    pub bpm: f64,
}

/// The tempo a scenario was written to.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoTruth {
    /// Meter.
    pub meter: Meter,
    /// Constant-tempo stretches in time order (two around a tempo change).
    pub sections: Vec<TempoSection>,
    /// Every counted beat, rests included, seconds.
    pub beats: Vec<f64>,
    /// The first beat of every bar, seconds.
    pub downbeats: Vec<f64>,
}

/// One scenario of a set: the sung scenario and its tempo truth.
#[derive(Clone, Debug)]
pub struct TempoScenario {
    /// The scenario, for [`crate::synth::render`].
    pub scenario: Scenario,
    /// Its tempo truth.
    pub truth: TempoTruth,
    /// Tags: meter, note values, articulation, extras (`"rests"`, `"change"`, `"noise"`, ...).
    pub tags: Vec<&'static str>,
}

impl TempoScenario {
    /// The scenario's audio, as a 32-bit float WAVE file.
    #[must_use]
    pub fn wav(&self) -> Vec<u8> {
        wav::encode_f32(&synth::render(&self.scenario).audio)
    }

    /// Fingerprint: SHA-256 of `wav`'s SHA-256 and the truth.
    #[must_use]
    pub fn fingerprint(&self, wav: &[u8]) -> String {
        sha256_hex(format!("{} {:?}", sha256_hex(wav), self.truth).as_bytes())
    }
}

/// Digest of a set: SHA-256 of its scenarios' fingerprints, in order. Equal digests make scores
/// comparable.
#[must_use]
pub fn set_digest(fingerprints: &[String]) -> String {
    sha256_hex(fingerprints.join("\n").as_bytes())
}

/// How the notes of a phrase join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Articulation {
    /// Each note glides into the next, up to the phrase's end.
    Legato,
    /// Each note ends before the next starts.
    Detached,
}

impl Articulation {
    /// `"legato"` or `"detached"`.
    fn tag(self) -> &'static str {
        match self {
            Articulation::Legato => "legato",
            Articulation::Detached => "detached",
        }
    }
}

/// Something a scenario adds to its melody.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Extra {
    /// A rest ends every phrase, and one bar is silent.
    Rests,
    /// The tempo changes to this BPM at the middle bar.
    Change(f64),
    /// Background noise at this level, dBFS.
    Noise(f64),
    /// Notes off the grid by up to 15 ms.
    Loose,
    /// Words: "s" or "sh" before a note ([`Spec::consonant`]).
    Words,
    /// Breaths in the rests.
    Breaths,
    /// Stereo.
    Stereo,
    /// A minor key.
    Minor,
}

impl Extra {
    /// The scenario's tag for it.
    fn tag(self) -> &'static str {
        match self {
            Extra::Rests => "rests",
            Extra::Change(_) => "change",
            Extra::Noise(_) => "noise",
            Extra::Loose => "loose",
            Extra::Words => "words",
            Extra::Breaths => "breaths",
            Extra::Stereo => "stereo",
            Extra::Minor => "minor",
        }
    }
}

/// The recipe of one scenario.
struct Spec {
    set: Set,
    bpm: f64,
    meter: Meter,
    values: NoteValues,
    articulation: Articulation,
    voice: Voice,
    /// Sample rate, Hz.
    sr: u32,
    extras: &'static [Extra],
}

impl Set {
    /// The set, as recipes.
    #[expect(clippy::too_many_lines, reason = "a data table, one recipe per line")]
    fn specs(self) -> Vec<Spec> {
        use Articulation::{Detached, Legato};
        use Extra::{Breaths, Change, Loose, Minor, Noise, Rests, Stereo, Words};
        use Meter::{FourFour, SixEight, ThreeFour};
        use NoteValues::{Eighths, Mixed, Quarters};
        use Voice::{Alto, Baritenor, Baritone, Bass, BassBaritone, Contralto, Countertenor, Mezzo, Soprano, Tenor};
        let spec = |bpm, meter, values, articulation, voice, sr, extras| Spec {
            set: self,
            bpm,
            meter,
            values,
            articulation,
            voice,
            sr,
            extras,
        };
        match self {
            Set::Dev => vec![
                spec(60.0, FourFour, Quarters, Detached, Bass, 44100, &[]),
                spec(72.0, FourFour, Quarters, Legato, Alto, 48000, &[]),
                spec(88.0, FourFour, Quarters, Detached, Tenor, 44100, &[Loose]),
                spec(100.0, FourFour, Quarters, Detached, Soprano, 48000, &[Words]),
                spec(120.0, FourFour, Quarters, Legato, Baritone, 44100, &[Noise(-45.0)]),
                spec(128.0, FourFour, Quarters, Legato, Soprano, 48000, &[Change(104.0)]),
                spec(144.0, FourFour, Quarters, Detached, Alto, 44100, &[Rests]),
                spec(176.0, FourFour, Quarters, Detached, Tenor, 48000, &[]),
                spec(64.0, FourFour, Eighths, Detached, Soprano, 44100, &[Rests, Breaths]),
                spec(80.0, FourFour, Eighths, Legato, Baritone, 48000, &[]),
                spec(96.0, FourFour, Eighths, Detached, Bass, 44100, &[Loose, Noise(-50.0)]),
                spec(112.0, FourFour, Eighths, Detached, Alto, 48000, &[Stereo]),
                spec(132.0, FourFour, Eighths, Legato, Tenor, 44100, &[Loose]),
                spec(160.0, FourFour, Eighths, Detached, Soprano, 48000, &[]),
                spec(68.0, FourFour, Mixed, Detached, Tenor, 44100, &[Minor]),
                spec(84.0, FourFour, Mixed, Legato, Alto, 48000, &[Rests]),
                spec(92.0, FourFour, Mixed, Detached, Tenor, 44100, &[Change(108.0)]),
                spec(104.0, FourFour, Mixed, Detached, Bass, 48000, &[Words]),
                spec(126.0, FourFour, Mixed, Detached, Soprano, 44100, &[Noise(-45.0), Loose]),
                spec(152.0, FourFour, Mixed, Legato, Baritone, 48000, &[Minor]),
                spec(180.0, FourFour, Mixed, Detached, Alto, 44100, &[Rests]),
                spec(66.0, ThreeFour, Quarters, Legato, Alto, 48000, &[]),
                spec(90.0, ThreeFour, Quarters, Detached, Bass, 44100, &[Rests]),
                spec(96.0, ThreeFour, Quarters, Detached, Alto, 48000, &[Change(80.0)]),
                spec(116.0, ThreeFour, Quarters, Detached, Soprano, 44100, &[Loose]),
                spec(138.0, ThreeFour, Quarters, Legato, Tenor, 48000, &[Noise(-50.0)]),
                spec(168.0, ThreeFour, Quarters, Detached, Baritone, 44100, &[Words]),
                spec(76.0, ThreeFour, Eighths, Detached, Tenor, 48000, &[Minor]),
                spec(100.0, ThreeFour, Eighths, Legato, Alto, 44100, &[Loose]),
                spec(124.0, ThreeFour, Eighths, Detached, Bass, 48000, &[Stereo, Rests]),
                spec(140.0, ThreeFour, Eighths, Detached, Baritone, 44100, &[Change(120.0)]),
                spec(150.0, ThreeFour, Eighths, Detached, Soprano, 48000, &[]),
                spec(60.0, ThreeFour, Mixed, Detached, Baritone, 44100, &[Rests, Breaths]),
                spec(108.0, ThreeFour, Mixed, Legato, Soprano, 48000, &[Minor]),
                spec(132.0, ThreeFour, Mixed, Detached, Alto, 44100, &[Noise(-45.0)]),
                spec(172.0, ThreeFour, Mixed, Detached, Tenor, 48000, &[Loose, Words]),
                spec(44.0, SixEight, Quarters, Legato, Soprano, 44100, &[]),
                spec(56.0, SixEight, Quarters, Detached, Tenor, 48000, &[]),
                spec(72.0, SixEight, Quarters, Detached, Bass, 44100, &[Loose]),
                spec(92.0, SixEight, Quarters, Detached, Alto, 48000, &[Rests]),
                spec(120.0, SixEight, Quarters, Detached, Baritone, 44100, &[Noise(-50.0)]),
                spec(48.0, SixEight, Eighths, Legato, Alto, 48000, &[]),
                spec(64.0, SixEight, Eighths, Detached, Soprano, 44100, &[Words]),
                spec(80.0, SixEight, Eighths, Detached, Tenor, 48000, &[Minor, Stereo]),
                spec(104.0, SixEight, Eighths, Legato, Bass, 44100, &[Loose]),
                spec(52.0, SixEight, Mixed, Detached, Baritone, 48000, &[Rests, Breaths]),
                spec(60.0, SixEight, Mixed, Detached, Bass, 44100, &[Change(72.0)]),
                spec(68.0, SixEight, Mixed, Detached, Alto, 48000, &[Noise(-45.0)]),
                spec(84.0, SixEight, Mixed, Legato, Soprano, 44100, &[Minor]),
                spec(108.0, SixEight, Mixed, Detached, Tenor, 48000, &[Loose]),
            ],
            Set::Holdout => vec![
                spec(58.0, FourFour, Quarters, Detached, Contralto, 44100, &[Words]),
                spec(70.0, FourFour, Quarters, Legato, Countertenor, 48000, &[]),
                spec(86.0, FourFour, Quarters, Detached, Mezzo, 44100, &[Words, Loose]),
                spec(102.0, FourFour, Quarters, Detached, BassBaritone, 48000, &[Rests]),
                spec(118.0, FourFour, Quarters, Detached, Baritenor, 44100, &[Words, Noise(-48.0)]),
                spec(136.0, FourFour, Quarters, Legato, Contralto, 48000, &[Change(112.0)]),
                spec(164.0, FourFour, Quarters, Detached, Countertenor, 44100, &[Words]),
                spec(63.0, FourFour, Eighths, Detached, Baritenor, 48000, &[Words, Rests, Breaths]),
                spec(78.0, FourFour, Eighths, Legato, Mezzo, 44100, &[Minor]),
                spec(94.0, FourFour, Eighths, Detached, Contralto, 48000, &[Words]),
                spec(110.0, FourFour, Eighths, Detached, BassBaritone, 44100, &[Loose, Stereo]),
                spec(124.0, FourFour, Eighths, Detached, Countertenor, 48000, &[Words, Minor]),
                spec(148.0, FourFour, Eighths, Legato, Mezzo, 44100, &[Noise(-42.0)]),
                spec(66.0, FourFour, Mixed, Detached, BassBaritone, 48000, &[Words]),
                spec(82.0, FourFour, Mixed, Legato, Contralto, 44100, &[Rests]),
                spec(98.0, FourFour, Mixed, Detached, Baritenor, 48000, &[Words, Change(116.0)]),
                spec(114.0, FourFour, Mixed, Detached, Mezzo, 44100, &[Words, Loose]),
                spec(130.0, FourFour, Mixed, Detached, Countertenor, 44100, &[Noise(-52.0), Loose]),
                spec(156.0, FourFour, Mixed, Detached, Contralto, 48000, &[Words, Stereo]),
                spec(174.0, FourFour, Mixed, Legato, Baritenor, 44100, &[Minor]),
                spec(62.0, ThreeFour, Quarters, Legato, Mezzo, 48000, &[]),
                spec(82.0, ThreeFour, Quarters, Detached, Baritenor, 44100, &[Words]),
                spec(106.0, ThreeFour, Quarters, Detached, Contralto, 48000, &[Words, Rests]),
                spec(130.0, ThreeFour, Quarters, Detached, BassBaritone, 44100, &[Loose, Noise(-48.0)]),
                spec(158.0, ThreeFour, Quarters, Detached, Countertenor, 48000, &[Words, Change(132.0)]),
                spec(74.0, ThreeFour, Eighths, Detached, Countertenor, 44100, &[Words, Loose]),
                spec(98.0, ThreeFour, Eighths, Legato, Mezzo, 48000, &[Stereo]),
                spec(114.0, ThreeFour, Eighths, Detached, Baritenor, 48000, &[Rests, Breaths]),
                spec(146.0, ThreeFour, Eighths, Detached, Contralto, 44100, &[Words, Minor]),
                spec(64.0, ThreeFour, Mixed, Detached, BassBaritone, 48000, &[Words]),
                spec(88.0, ThreeFour, Mixed, Legato, Countertenor, 44100, &[Change(104.0)]),
                spec(122.0, ThreeFour, Mixed, Detached, Mezzo, 48000, &[Words, Noise(-42.0)]),
                spec(142.0, ThreeFour, Mixed, Detached, Baritenor, 44100, &[Minor, Loose]),
                spec(170.0, ThreeFour, Mixed, Detached, Contralto, 48000, &[Rests]),
                spec(46.0, SixEight, Quarters, Legato, Baritenor, 44100, &[]),
                spec(58.0, SixEight, Quarters, Detached, Contralto, 48000, &[Words]),
                spec(76.0, SixEight, Quarters, Detached, Mezzo, 44100, &[Rests]),
                spec(96.0, SixEight, Quarters, Detached, Countertenor, 48000, &[Words, Loose]),
                spec(112.0, SixEight, Quarters, Detached, BassBaritone, 44100, &[Noise(-48.0)]),
                spec(50.0, SixEight, Eighths, Detached, Mezzo, 48000, &[Words]),
                spec(66.0, SixEight, Eighths, Legato, BassBaritone, 44100, &[Minor]),
                spec(88.0, SixEight, Eighths, Detached, Contralto, 48000, &[Words, Stereo]),
                spec(100.0, SixEight, Eighths, Detached, Countertenor, 44100, &[Loose]),
                spec(54.0, SixEight, Mixed, Detached, Countertenor, 48000, &[Words, Rests, Breaths]),
                spec(62.0, SixEight, Mixed, Legato, Mezzo, 44100, &[Change(74.0)]),
                spec(70.0, SixEight, Mixed, Detached, Baritenor, 48000, &[Words, Noise(-52.0)]),
                spec(86.0, SixEight, Mixed, Detached, BassBaritone, 44100, &[Words, Minor]),
                spec(106.0, SixEight, Mixed, Detached, Contralto, 48000, &[Loose]),
            ],
        }
    }
}

/// Where the first bar starts, seconds.
const LEAD_IN_S: f64 = 0.5;
/// Silence after the last bar, seconds.
const TAIL_S: f64 = 0.6;
/// About how long the music lasts, seconds.
const TARGET_S: f64 = 22.0;
/// The largest timing offset of loose singing, seconds.
const LOOSE_S: f64 = 0.015;
/// Shortest sixteenth the held-out set writes, seconds.
const SHORTEST_SIXTEENTH_S: f64 = 0.12;
/// An eighth-note triplet's note, in eighths.
const TRIPLET: f64 = 2.0 / 3.0;

/// A note or rest of the written melody, in eighths from the start of its bar.
#[derive(Clone, Copy)]
struct Slot {
    start: f64,
    len: f64,
    rest: bool,
}

/// A written note, in seconds.
#[derive(Clone, Copy)]
struct Written {
    onset: f64,
    /// The end of its slot: where the next note or rest is written.
    slot_end: f64,
    midi: f64,
    level_db: f64,
    on_beat: bool,
    /// The last note of a phrase: a legato chain ends on it.
    ends_phrase: bool,
}

/// Level a note is written at, dBFS: a bar's first note, then on-beat, then off-beat notes.
fn written_level_db(first_in_bar: bool, on_beat: bool) -> f64 {
    if first_in_bar {
        -18.0
    } else if on_beat {
        -20.0
    } else {
        -21.0
    }
}

/// The scale degrees (semitones from the tonic) of a major and a natural minor scale.
const MAJOR: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const MINOR: [i32; 7] = [0, 2, 3, 5, 7, 8, 10];
/// The chord roots of bars, as scale steps: I vi IV V in major, i iv v i in minor.
const MAJOR_CHORDS: [i32; 4] = [0, 5, 3, 4];
const MINOR_CHORDS: [i32; 4] = [0, 3, 4, 0];
/// The lowest and highest scale step of a melody, from the tonic.
const STEPS: (i32, i32) = (-3, 9);

impl Spec {
    fn has(&self, e: Extra) -> bool {
        self.extras.contains(&e)
    }

    fn legato(&self) -> bool {
        self.articulation == Articulation::Legato
    }

    fn change(&self) -> Option<f64> {
        self.extras.iter().find_map(|e| if let Extra::Change(b) = e { Some(*b) } else { None })
    }

    fn noise_db(&self) -> Option<f64> {
        self.extras.iter().find_map(|e| if let Extra::Noise(d) = e { Some(*d) } else { None })
    }

    /// Whether bar `bar` of `bars` ends a phrase.
    fn ends_phrase(&self, bar: usize, bars: usize) -> bool {
        (bar + 1).is_multiple_of(self.set.phrase_bars()) || bar + 1 == bars
    }

    /// Note lengths (eighths) of the next beat of a bar with `room` beats left; two-beat notes look
    /// ahead.
    fn cell(&self, room: usize, rng: &mut XorShift64) -> &'static [f64] {
        use NoteValues::{Eighths, Mixed, Quarters};
        let compound = self.meter == Meter::SixEight;
        let fastest = self.change().map_or(self.bpm, |b| b.max(self.bpm));
        let sixteenths = 60.0 / fastest / (2 * self.meter.eighths_per_beat()) as f64 >= SHORTEST_SIXTEENTH_S;
        match (self.set, compound, self.values) {
            (Set::Dev, false, Quarters) => &[2.0],
            (Set::Dev, false, Eighths) => &[1.0, 1.0],
            (Set::Dev, false, Mixed) => rng.choose(&[&[2.0][..], &[1.0, 1.0], &[1.5, 0.5]]),
            (Set::Dev, true, Quarters) => &[2.0, 1.0],
            (Set::Dev, true, Eighths) => &[1.0, 1.0, 1.0],
            (Set::Dev, true, Mixed) => rng.choose(&[&[3.0][..], &[2.0, 1.0], &[1.0, 1.0, 1.0]]),
            (Set::Holdout, false, Quarters) => {
                if room >= 2 && rng.chance(0.2) {
                    &[4.0]
                } else {
                    &[2.0]
                }
            }
            (Set::Holdout, false, Eighths) if sixteenths => {
                rng.choose(&[&[1.0, 1.0][..], &[1.0, 1.0], &[1.0, 0.5, 0.5], &[0.5, 0.5, 1.0]])
            }
            (Set::Holdout, false, Eighths) => rng.choose(&[&[1.0, 1.0][..], &[1.0, 1.0], &[1.0, 1.0], &[2.0]]),
            (Set::Holdout, false, Mixed) if sixteenths => {
                rng.choose(&[&[2.0][..], &[1.0, 1.0], &[0.5, 1.5], &[1.0, 0.5, 0.5], &[TRIPLET, TRIPLET, TRIPLET]])
            }
            (Set::Holdout, false, Mixed) => rng.choose(&[&[2.0][..], &[1.0, 1.0], &[TRIPLET, TRIPLET, TRIPLET]]),
            (Set::Holdout, true, Quarters) => rng.choose(&[&[2.0, 1.0][..], &[2.0, 1.0], &[3.0], &[1.0, 2.0]]),
            (Set::Holdout, true, Eighths) if sixteenths => {
                rng.choose(&[&[1.0, 1.0, 1.0][..], &[1.0, 1.0, 1.0], &[1.0, 0.5, 0.5, 1.0], &[0.5, 0.5, 1.0, 1.0]])
            }
            (Set::Holdout, true, Eighths) => {
                rng.choose(&[&[1.0, 1.0, 1.0][..], &[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], &[2.0, 1.0]])
            }
            (Set::Holdout, true, Mixed) if sixteenths => {
                rng.choose(&[&[3.0][..], &[1.0, 2.0], &[1.0, 1.0, 1.0], &[2.0, 0.5, 0.5], &[1.5, 1.5]])
            }
            (Set::Holdout, true, Mixed) => rng.choose(&[&[3.0][..], &[1.0, 2.0], &[1.0, 1.0, 1.0], &[1.5, 1.5]]),
        }
    }

    /// The written rhythm of bar `bar` of `bars`, in eighths.
    fn bar_rhythm(&self, bar: usize, bars: usize, rng: &mut XorShift64) -> Vec<Slot> {
        let per_beat = self.meter.eighths_per_beat() as f64;
        let beats = self.meter.beats_per_bar();
        let bar_len = per_beat * beats as f64;
        let rests = self.has(Extra::Rests) && bar + 1 < bars;
        if rests && bar == self.set.rest_bar() {
            return vec![Slot { start: 0.0, len: bar_len, rest: true }];
        }
        // Phrase end: held over its last two beats (one in 6/8), then a rest of a beat.
        let held_beats = if self.ends_phrase(bar, bars) { (beats - 1).min(2) } else { 0 };
        let mut slots = Vec::new();
        let mut notes = |start: f64, lens: &[f64]| {
            let mut t = start;
            for &len in lens {
                slots.push(Slot { start: t, len, rest: false });
                t += len;
            }
        };
        let mut beat = 0;
        while beat < beats - held_beats {
            let lens = self.cell(beats - held_beats - beat, rng);
            notes(beat as f64 * per_beat, lens);
            beat += (lens.iter().sum::<f64>() / per_beat).round() as usize;
        }
        if held_beats > 0 {
            let start = (beats - held_beats) as f64 * per_beat;
            let rest = match (rests, self.meter) {
                (false, _) => 0.0,
                (true, Meter::SixEight) => 1.0,
                (true, _) => per_beat,
            };
            notes(start, &[bar_len - start - rest]);
            if rest > 0.0 {
                slots.push(Slot { start: bar_len - rest, len: rest, rest: true });
            }
        }
        slots
    }

    /// The scenario and its truth, from `seed`.
    fn build(&self, seed: u64) -> TempoScenario {
        let mut rng = XorShift64::new(seed);
        let (bar_lines, truth) = self.grid();
        let written = self.melody(&bar_lines, &mut rng);
        let (notes, noises) = self.sing(&written, &mut rng);
        let Timbre { formant_scale, tilt, .. } = self.voice.timbre();
        let end_s = *bar_lines.last().expect("bar lines");
        let scenario = Scenario {
            // Leaked: a few kilobytes per set built.
            name: self.name().leak(),
            description: "a melody of the tempo-truth sets",
            sr: self.sr,
            stereo: self.has(Extra::Stereo),
            seed,
            duration_s: end_s + TAIL_S,
            tuning_cents: 0.0,
            drift_cents: 3.0,
            formant_scale,
            tilt,
            breathiness_db: -38.0,
            noise_floor_db: Some(self.noise_db().unwrap_or(-80.0)),
            notes,
            noises,
            bpm: Some(self.bpm),
            key: None,
        };
        TempoScenario { scenario, truth, tags: self.tags() }
    }

    /// The bar lines, the last one ending the music, and the tempo truth they make.
    fn grid(&self) -> (Vec<f64>, TempoTruth) {
        let bar_s = |bpm: f64| self.meter.beats_per_bar() as f64 * 60.0 / bpm;
        let bars = (2 * ((TARGET_S / bar_s(self.bpm) / 2.0).round() as usize)).clamp(6, 16);
        let change_bar = self.change().map(|b| (bars / 2, b));
        let bpm_of = |bar: usize| match change_bar {
            Some((at, b)) if bar >= at => b,
            _ => self.bpm,
        };
        let mut bar_lines = vec![LEAD_IN_S];
        for bar in 0..bars {
            bar_lines.push(bar_lines[bar] + bar_s(bpm_of(bar)));
        }
        let mut beats = Vec::new();
        for bar in 0..bars {
            let beat_s = (bar_lines[bar + 1] - bar_lines[bar]) / self.meter.beats_per_bar() as f64;
            beats.extend((0..self.meter.beats_per_bar()).map(|k| bar_lines[bar] + k as f64 * beat_s));
        }
        let end_s = bar_lines[bars];
        let sections = match change_bar {
            Some((at, b)) => vec![
                TempoSection { start_s: LEAD_IN_S, end_s: bar_lines[at], bpm: self.bpm },
                TempoSection { start_s: bar_lines[at], end_s, bpm: b },
            ],
            None => vec![TempoSection { start_s: LEAD_IN_S, end_s, bpm: self.bpm }],
        };
        let downbeats = bar_lines[..bars].to_vec();
        (bar_lines, TempoTruth { meter: self.meter, sections, beats, downbeats })
    }

    /// The written notes of the bars between `bar_lines`, `None` for a rest.
    fn melody(&self, bar_lines: &[f64], rng: &mut XorShift64) -> Vec<Option<Written>> {
        let bars = bar_lines.len() - 1;
        let tonic = self.voice.timbre().tonic;
        let (scale, chords) = if self.has(Extra::Minor) { (MINOR, MINOR_CHORDS) } else { (MAJOR, MAJOR_CHORDS) };
        let midi = |step: i32| tonic + f64::from(12 * step.div_euclid(7) + scale[step.rem_euclid(7) as usize]);
        let per_beat = self.meter.eighths_per_beat() as f64;
        let bar_eighths = per_beat * self.meter.beats_per_bar() as f64;
        let mut written: Vec<Option<Written>> = Vec::new();
        let mut step = *rng.choose(&[0, 2, 4]);
        for bar in 0..bars {
            let eighth_s = (bar_lines[bar + 1] - bar_lines[bar]) / bar_eighths;
            let root = chords[bar % chords.len()];
            let first = written.len();
            for (i, slot) in self.bar_rhythm(bar, bars, rng).into_iter().enumerate() {
                if slot.rest {
                    written.push(None);
                    continue;
                }
                let on_beat = slot.start % per_beat == 0.0;
                step = self.next_step(step, root, on_beat, rng);
                let level = written_level_db(i == 0, on_beat) + rng.uniform(-0.5, 0.5);
                let onset = bar_lines[bar] + slot.start * eighth_s;
                let jitter = if self.has(Extra::Loose) { rng.uniform(-LOOSE_S, LOOSE_S) } else { 0.0 };
                written.push(Some(Written {
                    onset: onset + jitter,
                    slot_end: onset + slot.len * eighth_s,
                    midi: midi(step),
                    level_db: level,
                    on_beat,
                    ends_phrase: false,
                }));
            }
            if self.ends_phrase(bar, bars)
                && let Some(Some(last)) = written[first..].iter_mut().rev().find(|w| w.is_some())
            {
                last.ends_phrase = true;
            }
        }
        written
    }

    /// The scale step after `previous`: on a beat, the tone of the chord on `root` nearest it or
    /// the next nearest; off the beat, a step up or down. A legato note never repeats a pitch.
    fn next_step(&self, previous: i32, root: i32, on_beat: bool, rng: &mut XorShift64) -> i32 {
        let mut step = if on_beat {
            let mut tones: Vec<i32> =
                (STEPS.0..=STEPS.1).filter(|s| matches!((s - root).rem_euclid(7), 0 | 2 | 4)).collect();
            tones.sort_by_key(|s| (s - previous).abs());
            tones[usize::from(rng.chance(0.35))]
        } else {
            let up = previous <= STEPS.0 || (previous < STEPS.1 && rng.chance(0.5));
            previous + if up { 1 } else { -1 }
        };
        if self.legato() && step == previous {
            step += if step < STEPS.1 { 1 } else { -1 };
        }
        step
    }

    /// Silence a detached note leaves at the end of its slot, seconds; more in the held-out set.
    fn gap_s(&self, slot_s: f64) -> f64 {
        if self.set == Set::Holdout && self.has(Extra::Words) {
            (slot_s * 0.3).clamp(0.05, 0.16)
        } else {
            (slot_s * 0.2).clamp(0.03, 0.12)
        }
    }

    /// Consonant of note `w`, ending where it starts and needing 40 ms of the `room` seconds
    /// before. Dev: "s" or "sh" of up to 80 ms, 6 dB below, before every beat-starting note.
    /// Held-out: 50 to 140 ms, 3 to 10 dB below, before three notes in four.
    fn consonant(&self, w: &Written, room: f64, rng: &mut XorShift64) -> Option<NoiseEvent> {
        let (dur_s, below_db) = match self.set {
            Set::Dev if w.on_beat => (room.min(0.08), 6.0),
            Set::Holdout if rng.chance(0.75) => (rng.uniform(0.05, 0.14).min(room), rng.uniform(3.0, 10.0)),
            _ => return None,
        };
        (dur_s >= 0.04).then(|| NoiseEvent {
            kind: if rng.chance(0.5) { NoiseKind::S } else { NoiseKind::Sh },
            start_s: w.onset - dur_s,
            dur_s,
            level_db: w.level_db - below_db,
        })
    }

    /// The sung notes and noises of the `written` melody.
    fn sing(&self, written: &[Option<Written>], rng: &mut XorShift64) -> (Vec<Note>, Vec<NoiseEvent>) {
        let vibrato =
            Some(Vibrato { rate_hz: rng.uniform(5.0, 6.0), depth_cents: rng.uniform(20.0, 40.0), delay_s: 0.3 });
        let mut notes: Vec<Note> = Vec::new();
        let mut noises: Vec<NoiseEvent> = Vec::new();
        for (i, w) in written.iter().enumerate() {
            let Some(w) = *w else { continue };
            let next = written.get(i + 1).copied().flatten();
            let previous_end = notes.last().map_or(0.0, |p| p.start_s + p.dur_s);
            let joined = self.legato() && !notes.is_empty() && (previous_end - w.onset).abs() < 1e-9;
            let end = match next {
                Some(n) if self.legato() && !w.ends_phrase => n.onset,
                _ => w.slot_end - self.gap_s(w.slot_end - w.onset),
            };
            if self.has(Extra::Words) && !joined {
                noises.extend(self.consonant(&w, w.onset - previous_end - 0.01, rng));
            }
            notes.push(Note {
                start_s: w.onset,
                dur_s: end - w.onset,
                midi: w.midi,
                vowel: *rng.choose(self.set.vowels()),
                level_db: w.level_db,
                legato: joined,
                glide_s: if joined { (0.3 * (end - w.onset)).min(0.05) } else { 0.0 },
                attack_s: 0.03,
                release_s: 0.04,
                vibrato,
            });
        }
        if self.has(Extra::Breaths) {
            noises.extend(breaths(&notes));
        }
        (notes, noises)
    }

    /// The scenario's name: its meter, note values, tempo and voice, as in `44_quarters_060_bass`.
    fn name(&self) -> String {
        let (beats, unit) = self.meter.signature();
        let voice = format!("{:?}", self.voice).to_lowercase();
        format!("{beats}{unit}_{}_{:03}_{voice}", self.values.name(), self.bpm)
    }

    fn tags(&self) -> Vec<&'static str> {
        let mut tags = vec![self.meter.tag(), self.values.name(), self.articulation.tag()];
        tags.extend(self.extras.iter().map(|e| e.tag()));
        tags
    }
}

/// A breath centred in each rest of 0.4 s or more between `notes`.
fn breaths(notes: &[Note]) -> impl Iterator<Item = NoiseEvent> + '_ {
    const DUR_S: f64 = 0.3;
    notes.windows(2).filter_map(|pair| {
        let (from, to) = (pair[0].start_s + pair[0].dur_s, pair[1].start_s);
        (to - from >= 0.4).then_some(NoiseEvent {
            kind: NoiseKind::Breath,
            start_s: (from + to - DUR_S) / 2.0,
            dur_s: DUR_S,
            level_db: -42.0,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const SETS: [Set; 2] = [Set::Dev, Set::Holdout];

    #[test]
    fn each_set_covers_what_it_claims() {
        for (set, slowest, fastest) in [(Set::Dev, 60.0, 180.0), (Set::Holdout, 58.0, 174.0)] {
            let scenarios = set.scenarios();
            assert!(scenarios.len() >= 40, "{set:?}: {} scenarios", scenarios.len());
            let bpms: Vec<f64> = scenarios.iter().flat_map(|s| s.truth.sections.iter().map(|x| x.bpm)).collect();
            let simple = scenarios.iter().filter(|s| s.truth.meter != Meter::SixEight);
            let simple_bpms: Vec<f64> = simple.flat_map(|s| s.truth.sections.iter().map(|x| x.bpm)).collect();
            assert_eq!(simple_bpms.iter().copied().fold(f64::INFINITY, f64::min), slowest);
            assert_eq!(simple_bpms.iter().copied().fold(0.0, f64::max), fastest);
            assert!(bpms.iter().all(|&b| (44.0..=180.0).contains(&b)));
            let count = |tag| scenarios.iter().filter(|s| s.tags.contains(&tag)).count();
            for tag in ["3/4", "4/4", "6/8", "quarters", "eighths", "mixed", "legato", "detached", "rests", "noise"] {
                assert!(count(tag) >= 5, "{set:?}: {tag}: {}", count(tag));
            }
            for tag in ["change", "breaths", "stereo", "minor", "loose", "words"] {
                assert!(count(tag) >= 3, "{set:?}: {tag}: {}", count(tag));
            }
            let voices: BTreeSet<String> = set.specs().iter().map(|s| format!("{:?}", s.voice)).collect();
            assert_eq!(voices.len(), 5, "{set:?}");
            for v in &voices {
                assert!(set.specs().iter().filter(|s| format!("{:?}", s.voice) == *v).count() >= 5, "{set:?}: {v}");
            }
        }
        let words = Set::Holdout.scenarios().iter().filter(|s| s.tags.contains(&"words")).count();
        assert!(words >= 20, "the held-out set has {words} scenarios with words");
    }

    #[test]
    fn the_sets_share_no_name_seed_tempo_or_voice() {
        let (dev, holdout) = (Set::Dev.specs(), Set::Holdout.specs());
        let shared = |key: fn(&Spec) -> String| {
            let of_dev: BTreeSet<String> = dev.iter().map(key).collect();
            holdout.iter().map(key).filter(|k| of_dev.contains(k)).collect::<Vec<_>>()
        };
        assert_eq!(shared(Spec::name), [""; 0]);
        assert_eq!(shared(|s| format!("{:?}", s.voice)), [""; 0]);
        assert_eq!(shared(|s| format!("{:?} {}", s.meter, s.bpm)), [""; 0]);
        let seeds = |set: Set| set.scenarios().iter().map(|s| s.scenario.seed).collect::<BTreeSet<u64>>();
        assert!(seeds(Set::Dev).is_disjoint(&seeds(Set::Holdout)));
        let names: BTreeSet<&str> = SETS.iter().flat_map(|s| s.scenarios()).map(|s| s.scenario.name).collect();
        assert_eq!(names.len(), dev.len() + holdout.len());
    }

    #[test]
    fn notes_sit_on_the_beats_they_were_written_to() {
        for s in SETS.iter().flat_map(|set| set.scenarios()) {
            let (sc, t) = (&s.scenario, &s.truth);
            let name = sc.name;
            assert!(!sc.notes[0].legato, "{name}");
            for w in sc.notes.windows(2) {
                assert!(w[1].start_s >= w[0].start_s + w[0].dur_s - 1e-9, "{name}: notes overlap");
                assert!(!(w[1].legato && w[1].midi == w[0].midi), "{name}: a legato note repeats its pitch");
            }
            assert!(sc.notes.iter().all(|n| n.dur_s > 0.03), "{name}: a note is too short");
            let last = sc.notes.last().unwrap();
            assert!(last.start_s + last.dur_s < sc.duration_s, "{name}");
            // Beats evenly spaced within a section, downbeats every bar.
            let per_bar = t.meter.beats_per_bar();
            assert_eq!(t.beats.len(), per_bar * t.downbeats.len(), "{name}");
            assert!(t.downbeats.iter().enumerate().all(|(i, &d)| t.beats[i * per_bar] == d), "{name}");
            for sec in &t.sections {
                let beat_s = 60.0 / sec.bpm;
                let inside: Vec<f64> =
                    t.beats.iter().copied().filter(|&b| b >= sec.start_s - 1e-9 && b < sec.end_s - 1e-9).collect();
                assert!(inside.windows(2).all(|w| (w[1] - w[0] - beat_s).abs() < 1e-9), "{name}");
            }
            // Most beats carry a note onset within the loose-timing offset.
            let near = |b: f64| sc.notes.iter().any(|n| (n.start_s - b).abs() <= LOOSE_S + 1e-9);
            let hit = t.beats.iter().filter(|&&b| near(b)).count();
            assert!(hit * 10 >= t.beats.len() * 7, "{name}: {hit} of {} beats have a note", t.beats.len());
        }
    }

    #[test]
    fn a_consonant_ends_where_its_note_starts_and_overlaps_none() {
        for s in SETS.iter().flat_map(|set| set.scenarios()).filter(|s| s.tags.contains(&"words")) {
            let sc = &s.scenario;
            let consonants = sc.noises.iter().filter(|n| n.kind != NoiseKind::Breath);
            let n = consonants.clone().count();
            assert!(n * 4 >= sc.notes.len(), "{}: {n} consonants for {} notes", sc.name, sc.notes.len());
            for c in consonants {
                let end = c.start_s + c.dur_s;
                assert!((0.04..=0.14).contains(&c.dur_s), "{}: a consonant of {} s", sc.name, c.dur_s);
                assert!(
                    sc.notes.iter().any(|x| (end - x.start_s).abs() < 1e-9),
                    "{}: a consonant without a note",
                    sc.name
                );
                let clear = |x: &Note| end - 1e-9 <= x.start_s || c.start_s + 1e-9 >= x.start_s + x.dur_s;
                assert!(sc.notes.iter().all(clear), "{}: a consonant overlaps a note", sc.name);
            }
        }
    }

    /// The digest of `set`, rendered now.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn rendered_digest(set: Set) -> String {
        let scenarios = set.scenarios();
        let jobs = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
        let fingerprints: Vec<String> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..jobs)
                .map(|k| {
                    let scenarios = &scenarios;
                    scope.spawn(move || {
                        let mine = scenarios.iter().enumerate().filter(|(i, _)| i % jobs == k);
                        mine.map(|(i, s)| (i, s.fingerprint(&s.wav()))).collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut all: Vec<(usize, String)> = workers.into_iter().flat_map(|w| w.join().unwrap()).collect();
            all.sort();
            all.into_iter().map(|(_, f)| f).collect()
        });
        set_digest(&fingerprints)
    }

    /// Only where the digests were taken, macOS on Apple silicon: another libm may render other
    /// last bits.
    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn the_sets_are_frozen() {
        for set in SETS {
            assert_eq!(
                rendered_digest(set),
                set.frozen_digest(),
                "the {} set changed: its scores are no longer comparable with earlier ones",
                set.name()
            );
        }
    }

    #[test]
    fn scenarios_render_deterministically() {
        let s = &Set::Dev.scenarios()[1];
        let (a, b) = (synth::render(&s.scenario), synth::render(&s.scenario));
        assert_eq!(a.audio, b.audio);
        assert!(a.audio.data.iter().all(|x| x.is_finite() && x.abs() < 1.0));
        assert!(!a.truth.notes.is_empty());
    }
}
