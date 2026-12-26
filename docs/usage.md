# Using Notebend

The full reference of the `notebend` command: every option, the files it reads and writes, its
JSON output, the cache and the exit codes. The [README](../README.md) has a shorter tour.

## Commands

```
notebend [--cache-dir DIR] [--json] [--no-cache] [--lock-timeout SECS] <command>

  detect <audio> [--force]          detect and cache a file (optional warm-up)
  notes  <audio> [INDEX]            list the notes, or show one note in full
  beats  <audio>                    list the beats of any music, a full mix included
  render <audio> -o out.wav [options]
  stream [options]                  tune raw float PCM from stdin to stdout
  cache path [<audio>] [--check]    show the cache location, or one file's entry
  cache clear [<audio>]             clear the whole cache, or one file's entry
```

| global option | meaning | default |
|---|---|---|
| `--cache-dir DIR` | cache directory (see [Cache](#cache)) | `$NOTEBEND_CACHE_DIR`, else `notebend` in the temporary directory |
| `--json` | print one JSON document on stdout, and errors and warnings as JSON on stderr | off |
| `--no-cache` | detect without reading or writing the cache | off |
| `--lock-timeout SECS` | seconds to wait for another process that is detecting the same file | 1800 |

`notebend --help` and `notebend <command> --help` describe every option; `-h` gives a summary.

For live audio, see [the stream format and Rust callback](live.md).

File input can be WAV (PCM or float, read directly), or MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis or AIFF
(decoded with [Symphonia](https://github.com/pdeljanov/Symphonia)).

## Notes

```
$ notebend notes voice.mp3
tuning +36.00 ct   tempo 117.33 BPM   key A# Major
index    start s  length s  pitch         F1 Hz  F2 Hz  F3 Hz  sibilant Hz  flags
    0      0.000     0.156  B3 +41ct        464   1637   2738            -
    1      0.156     0.218  B3 +17ct        765   1626   2124        821/-  sibilant-part
    ...
$ notebend notes voice.mp3 3            # note 3 in full
$ notebend --json notes voice.mp3       # all notes as JSON
```

Notes cover the whole file in time order, including silent stretches. Indices start at 0. Pitches use
12-tone equal temperament names relative to A4 = 440 Hz. Flags:

* `silent`: a silence, a gap between sung notes (it has no pitch).
* `sibilant`: the whole note is a sibilant (s, sh, ...).
* `sibilant-part`: part of the note is a sibilant.
* `pitch-split`, `breath-split`: the note was split at a pitch change or a breath.

The other columns describe the note's timbre; `-` stands for what a note does not have:

* `F1 Hz`, `F2 Hz`, `F3 Hz`: the three lowest formants (vocal tract resonances) of the note's voiced
  part. F1 and F2 tell the vowel: F1 is low for a close vowel ("ee", "oo") and high for an open one
  ("ah"); F2 is low for a back vowel ("oo") and high for a front one ("ee"). All three lie higher
  for a shorter vocal tract. Each is the median over frames of 40 ms (at most 24, spread over the
  voiced part, and only those within 12 dB of the note's loudest) of the resonances that linear
  prediction finds below 5.5 kHz. A note that holds several vowels gets one value for all of them,
  and a voiced part shorter than 20 ms, or one without three resonances (a pure tone), gets none.
* `sibilant Hz`: the spectral centroid of the note's sibilant parts, the power-weighted mean
  frequency between 500 Hz and 11 kHz: high for an "s" (about 5 kHz and up), lower for an "sh".
  A wholly sibilant note shows one value; a note with a sibilant head or tail shows `head/tail`.
  A part shorter than 5 ms or quieter than -80 dBFS (a pause) has none.

## Beats

```
$ notebend beats song.mp3
tempo 128.00 BPM   34 beats   confidence 0.95
0.214
0.683
...
$ notebend --json beats song.mp3        # {"bpm": 128.0, "beats": [0.214, ...], "confidence": 0.95}
```

`notes` hears one melody and finds its tempo in the notes. `beats` takes any music, with drums and
chords: it goes by where the energy rises, in bands from the kick to the cymbals. The tempo may
drift, and beats that keep even time to within a few milliseconds are put on that even time. Where
nothing repeats steadily, as in speech or a drone, it says `no steady beat`, and in JSON `bpm` is
null and `beats` empty. A fast song may be counted at half its tempo. Nothing is cached.

## Render

`render` is stateless: the command line, plus an optional edits file, fully describes the output.
The output starts at the source's time 0 whatever the edits, so it drops back into a session in
place: material an edit moves before 0 (a pickup quantized earlier) is cut under a 5 ms fade-in,
and the output ends with the last note, so timing edits can make it longer or shorter.

```
# edits applied to every note
notebend render voice.mp3 -o out.wav --pitch 3                          # up a minor third (semitones)
notebend render voice.mp3 -o out.wav --modulation 50 --drift 0         # vibrato % (100 = unchanged)
notebend render voice.mp3 -o out.wav --formant -250 --amplitude -6     # cents, dB

# per note (repeatable; overrides the global options for that note)
notebend render voice.mp3 -o out.wav --pitch 2 --note 3:pitch=-1,formant=100 --note 7:amplitude=-3

# pitch correction and tools (slider %)
notebend render voice.mp3 -o out.wav --pitch-center 100 --pitch-drift 50
notebend render voice.mp3 -o out.wav --pitch-center 100 --snap-to-key
notebend render voice.mp3 -o out.wav --snap-scale 0,2,4,5,7,9,11       # snap to C major
notebend render voice.mp3 -o out.wav --leveling-loud 50 --leveling-quiet 100
notebend render voice.mp3 -o out.wav --quantize 1/16:100               # or auto:100
notebend render voice.mp3 -o out.wav --attack-speed 50 --attack-notes 2,5
notebend render voice.mp3 -o out.wav --fade-in --fade-out --fade-notes 1 --sibilant -50
notebend render voice.mp3 -o out.wav --de-ess 60                        # tame the "s", keep the "sh"
notebend render voice.mp3 -o out.wav --contour -100                     # the melody mirrored (0: a monotone)
notebend render voice.mp3 -o out.wav --formant-follow -60               # high notes from a larger voice
notebend render voice.mp3 -o out.wav --pitch-center 100 --modulation 0 --pitch-transition 0   # pitch that steps
notebend render voice.mp3 -o out.wav --retune 0 --key A:minor            # hard-tuned to A minor
notebend render voice.mp3 -o out.wav --retune 0 --preserve-vibrato 100   # lock the center and keep the vibrato
notebend render voice.mp3 -o out.wav --retune 12 --humanize 70 --flex-tune 25 --retune-confidence 80
notebend render voice.mp3 -o out.wav --vibrato 40                       # vibrato on held notes (40:6 for 6 Hz)
notebend render voice.mp3 -o out.wav --arpeggio 1/16                    # held notes stepped through the key's chords
notebend render voice.mp3 -o out.wav --harmony 3,5:40 --bloom 100       # a third and a fifth above, on held notes
notebend render voice.mp3 -o out.wav --double 50                        # a second take under the lead
notebend render voice.mp3 -o out.wav --voice-size 12 --pitch 5 --vowel-guard   # a smaller, higher voice
notebend render voice.mp3 -o out.wav --retune 0 --modulation 0 --scatter 2:50  # a robotic voice leaping between syllables
notebend render voice.mp3 -o out.wav --ring 1.5:50                      # metallic, in tune
notebend render voice.mp3 -o out.wav --sub 60 --wobble 300              # an octave under, the vowel wobbling
notebend render voice.mp3 -o out.wav --gate 1/16 --freeze 0.3           # chopped on sixteenths, long notes frozen
notebend render voice.mp3 -o out.wav --preset machine --ring 2:40       # a named sound, with a flag on top

# all settings from a file, with flags on top
notebend render voice.mp3 -o out.wav --edits edits.json --pitch-center 100
```

Note edits, for every note or (with `--note`) for one:

| option | `--note` key | meaning |
|---|---|---|
| `--pitch ST` | `pitch` | pitch shift, in semitones |
| `--modulation %` | `modulation` | vibrato depth (100 keeps it, 0 removes it) |
| `--drift %` | `drift` | slow pitch movement (100 keeps it, 0 flattens it) |
| `--formant CENTS` | `formant` | formant shift, in cents |
| `--amplitude DB` | `amplitude` | gain, in dB |
| | `start` | how far the note's start moves, in seconds: earlier below 0, later above |
| | `end` | how far the end of its sound moves, in seconds |
| `--note N:KEY=V,..` | | edits of note N (repeatable), e.g. `3:pitch=-1,formant=100` or `5:start=-0.12` |
| `--edits FILE` | | an [edits file](#edits-file) |
| `--preset NAME` | | a named sound to start from (see [Presets](#presets)) |

`start` and `end` move one note by itself, and every other note stays where it was sung. With `start` alone the
note's end stays, so it lasts longer or shorter; give both the same and all of it moves. Silence beside the note
takes up the difference, and a note it's joined to is stretched for it. A breath that leads into the note goes along.
A sound is stretched to a quarter or four times its length at most, and an end can't be held into the next note:
what there's no room for is refused. Later notes in the same phrase can land up to one period of the voice away, under 10 ms.

Settings are layered, from lowest to highest priority:

1. the edits file's `all` section,
2. the note-edit flags,
3. the edits file's `notes` section,
4. `--note N` options.

Pitch correction and tools, all off by default (values are slider percentages):

| option | meaning |
|---|---|
| `--pitch-center %` | pitch correction: how far to pull each note to the nearest semitone (or scale note) |
| `--pitch-drift %` | pitch drift correction: how far to flatten slow pitch movement |
| `--snap-to-key` | snap pitch correction to the key's scale (`--key`, else the detected key) |
| `--snap-scale PCS` | snap pitch correction to these pitch classes (0 = C); not with `--snap-to-key` |
| `--contour %[:CENTER]` | the melody's contour: how far each note stays from the voice's median pitch, or from CENTER (`A3`, `220hz`) when given (100 keeps it, 0 is a monotone, -100 mirrors it) |
| `--formant-follow %` | how far each note's formants follow its distance from the voice's median pitch (negative: the other way) |
| `--pitch-transition %` | the transition between joined notes: how long the change from one note's pitch and formant shift to the next one's takes (100 keeps it, 0 changes at once) |
| `--retune MS` | [continuous tuning](#continuous-tuning) in 0 to 1000 ms. Use 0 for hard tuning and 20 to 50 for a gentler pull |
| `--retune-mode MODE` | follow the note (`modern`, default) or take the nearest tone at every point (`classic`) |
| `--preserve-vibrato %` | keep this share of the singer's vibrato even at 0 ms |
| `--humanize %` | slow down the correction on sustained notes |
| `--flex-tune %` | narrow the tuning zone around each tone to let bends pass |
| `--retune-confidence %` | reduce correction where the pitch is uncertain |
| `--scatter STEPS[:%]` | notes jump to other scale tones, up to STEPS (1 to 7) up or down, on % of the notes (100 unless given) |
| `--vibrato CENTS[:HZ]` | vibrato added to held notes: its depth to each side of the pitch, and its rate (5.5 Hz unless given) |
| `--arpeggio GRID[:PATTERN]` | an arpeggio on held notes: at each line of the grid they step to the next tone of the scale's chord on the note (`up`, `down` or `updown`) |
| `--harmony DEGREES[:%]` | harmony voices on the scale tones that many degrees from each note (`3,5`; `-3` below), at a level in % of the lead's (50 unless given) |
| `--double %` | a double of the lead at this level: a copy a few cents sharp and 20 ms late |
| `--sub %[:OCTAVES]` | a voice an octave (or two) under the lead at this level, with the lead's formants |
| `--bloom %` | hold those added voices back to held notes: at 100 they keep out of short notes and fade in on long ones |
| `--wobble CENTS[:HZ]` | sweep the formants up and down by this much at this rate (1 Hz unless given): the vowel wobbles, the pitch stays |
| `--gate GRID[:DEPTH[:OFF]]` | chop the level on a tempo grid: each step on, then down by DEPTH % (100 unless given) for its last OFF % (30 unless given) |
| `--ring RATIO[:%]` | ring modulation by a sine at RATIO times the rendered pitch, mixed in at % (100 unless given): metallic, but in tune |
| `--freeze SECONDS` | each held note holds the moment this far in as a steady drone, then ends as sung |
| `--voice-size CM` | experimental: shift the formants to a vocal tract of this length (about 17 for a man, 14.5 for a woman, 12 for a child), from the length the voice's own formants speak of |
| `--vowel-guard` | experimental: raise the formants of a note whose pitch passes its first formant, just far enough to keep the vowel |
| `--leveling-loud %`, `--leveling-quiet %` | leveling of loud and of quiet notes |
| `--quantize GRID:%` | time quantizing to a grid by a strength (see below) |
| `--approach MODE` | how `--quantize`, `--retune` and `--vibrato` treat the start of each note before its pitch arrives: `auto` (default), `keep` or `correct` (see below) |
| `--attack-speed %` | attack speed (positive is faster); `--attack-notes N,..` limits it to some notes |
| `--fade-in`, `--fade-out` | fade notes in and out as far as they allow; `--fade-notes N,..` limits them to some notes |
| `--sibilant %` | sibilant level (negative is quieter) |
| `--de-ess %` | de-essing: how far to turn down the harsh sibilants only (100 silences them); `--de-ess-above HZ` sets what is harsh |

A snap scale chooses the tones. Use `--pitch-center` or `--retune` to apply pitch correction.

Every value has a range, and one outside it (or NaN) is rejected (exit code 2): pitch shifts
within ±10000 semitones, formant shifts and tuning anchors within ±1000000 cents, `--modulation`
and `--drift` within ±1000000 %, `--amplitude` at most +120 dB; the strengths of `--pitch-center`,
`--pitch-drift`, leveling, quantizing, `--de-ess`, `--double`, `--bloom` and the level of `--harmony`
0 to 100 % (its degrees 2 to 15, up or down, for up to 4 voices), `--attack-speed` -1000 to 1000 %,
`--sibilant` -100 to 100 %, `--contour` and `--formant-follow` -1000 to 1000 %, `--pitch-transition`
0 to 300 %, `--de-ess-above` 500 to 11000 Hz, `--voice-size` 8 to 25 cm, `--retune` 0 to 1000 ms,
and a `--vibrato` depth of 0 to 600 cents at 0.1 to 20 Hz. The edits file's linear factors have the same ranges: `modulation` and
`drift` within ±10000, `amplitude` 0 to 1000000.

Pitch correction and the other tools use the song's detected tuning, tempo and key. These can be overridden:

| option | meaning | default |
|---|---|---|
| `--tuning-anchor CENTS` | reference tuning: where middle C lies, in absolute cents (6000 under A = 440 Hz; 6036 is 36 cents sharp) | detected |
| `--doc-tuning-anchor CENTS` | the anchor of pitch correction's semitone grid, in absolute cents (a project file's tuning anchor) | 6000 |
| `--tempo T0,QUARTER[,SUB]` | a constant tempo grid: start of the first beat (s), beat length (0.001 to 3600 s), subdivision (1 to 64; 2 = binary, the default, 3 = triplets) | detected |
| `--given-timeline FILE` | a [timeline file](#timeline-file) to use instead of the detected tempo; not with `--tempo` | none |
| `--key TONIC:MODE` | key for `--snap-to-key`, e.g. `A#:major`, `D:minor` | detected |

These options only change a render when a pitch-correction or tool option is enabled.

`--contour` scales the melody about the voice's median pitch (the median of the sung notes' pitch
centers, each counted by its length): every note keeps that share of its distance from the median,
and so does the slow pitch movement inside each note, while vibrato is left to `--modulation`. So 0
is one flat pitch, -100 turns every rise into a fall of the same size (a question sounds like a
statement), and 200 doubles the melody's range. It applies after the note edits and after pitch
correction, which does not correct the result again: a melody corrected to the semitone grid stays
on it when mirrored, but may leave its scale.

The centre can be given instead: `--contour 150:A3` widens the melody about A3, and `--contour
0:220hz` sings everything on 220 Hz. A note name has its octave (middle C is `C4`, flats as `Bb2`);
a frequency ends in `hz`. A short clip's median is only that clip's, so a centre given keeps
several clips of one voice on the same axis. In an edits file the contour is a number, or a number
and a centre: `"contour": [150, "A3"]`.

`--formant-follow` shifts each sung note's formants by a share of the distance of its pitch from
that median, on top of `--formant` and the note's own formant edit: at 100, a note a fifth above
the median gets formants a fifth higher, as speeding up a tape would give it, so a higher note
sounds like a smaller voice; a negative share makes it a larger one, which no voice does. It goes
by the pitches the note edits, pitch correction and `--contour` leave, and does not move them.

`--pitch-transition` sets how two joined notes that are shifted differently, in pitch or in
formants, pass into each other. A render spreads the change over 30 % of the shorter of the two
notes, half on each side of their boundary; this option scales that length: 0 changes at the
boundary at once, 300 takes 90 % of the shorter note. It shapes what the edits and tools add, not
the singer's own glide from note to note, which is part of each note's pitch movement
(`--modulation 0` flattens it). The three together, `--pitch-center 100 --modulation 0
--pitch-transition 0`, give pitch that steps from note to note.

### Continuous tuning

`--pitch-center` moves a note as a whole. `--retune MS` follows the pitch throughout each
sung note and smooths the correction in cents over the time given. At 0 ms the pitch locks
immediately. Glides become steps and vibrato flattens. At 30 ms a 5.4 Hz vibrato keeps about
70 % of its depth. At 200 ms nearly all of it passes while a sustained note still settles
on its tone. Joined notes carry the previous correction through the transition. After a
pause or a consonant the next note starts corrected.

**Modern** starts with the tone nearest the note's edited center. It estimates the periodic
part of the pitch movement and uses the underlying pitch to decide when to change tones.
While on the starting tone it waits for the pitch to clear the midpoint by 20 cents.
During a slide the margin drops to 4 cents. This keeps a wide vibrato from repeatedly
triggering the neighboring note. A new note gets its own target.

**Classic** selects the nearest tone at each voiced point. For an existing render that
depends on the original sound, add `--retune-mode classic` and leave the four controls below
at zero. Robot, Machine and Trance already select Classic unless you override it.

All four controls accept 0 to 100 %, default to zero and work with either mode. In a file
render they take effect when `--retune` is set directly or by a preset or edits file.

* **Preserve Vibrato** protects the chosen share of detected vibrato before correction.
  At 100 % the center moves toward the tone and the vibrato follows it. At 50 % the
  unprotected half still responds to the retune time. To add a new vibrato after
  correction, use `--vibrato`.
* **Humanize** keeps the initial speed for 150 ms, then increases the smoothing time
  gradually until 450 ms into the sustain. At 100 % it adds 150 ms, even with a 0 ms
  attack. Joined notes within half a semitone count as one sustain unless a sibilant
  separates them.
* **Flex Tune** narrows the range on either side of each target. At 50 % the pull
  fades to zero 25 cents toward a neighbor one semitone away, or 50 cents toward
  a neighbor two semitones away. The outer third of each zone fades smoothly.
  At 100 % continuous tuning leaves the pitch alone.
* **Retune Confidence** reduces the pitch shift on uncertain, breathy sounds. The
  strength controls how much the tracker's confidence matters. At 100 % a weak
  estimate can pass unchanged. A clear, periodic voice gets the full correction.
  This control leaves the voice's volume alone.

The scale is `--snap-scale`'s or `--snap-to-key`'s when given, else the scale of `--key` when
given, else every semitone: retuning does not go by a detected key unless `--snap-to-key` asks
for it. The tones lie on the grid pitch correction corrects to, A = 440 Hz unless
`--doc-tuning-anchor` moves it, so a voice tuned sharp is brought down to it. It follows the note
edits and tools, so `--pitch-center 100 --retune 0` first puts each note on its tone and then
flattens what moves inside it; the added vibrato and the arpeggio come after it and are kept, and
the harmony voices and the double are retuned like the lead (the double keeps its few cents).

### Other pitch and timing tools

`--scatter STEPS[:%]` moves notes to other tones of the scale `--retune` uses: up to STEPS steps
up or down, on the share of notes given. A jump of one step is twice as likely as one of two, and
so on, so `--scatter 3` mostly leaps a step and now and then a fourth or more. A note keeps how far
it is sung off its tone, a note that detection cut in two moves as one, and the jumps are fixed:
every render of a file scatters the same notes the same way, and a larger share moves those notes
and more. With `--retune 0 --modulation 0` each syllable is flat and leaps to the next: a robotic
voice.

`--vibrato` adds a vibrato of its own, on top of the singer's (which `--modulation` scales: `--modulation
0 --vibrato 40` replaces it with an even one). It goes by held stretches: joined sung notes within
half a semitone of each other, with no sibilant between them, so a note that detection cut in two
is still one. The vibrato starts 0.2 s into a stretch, fades in over 0.25 s, runs through it and
fades out over its last 0.1 s; a stretch too short for it to reach half its depth (under about
0.43 s) gets none, so fast passages and consonants are left alone.

`--approach MODE` sets how the tools treat each sung note's approach: what it does before it
arrives. Detection marks where the voice starts (past an unvoiced lead-in such as a "p", an "h"
or a breath) and where the pitch settles within 50 cents of the note (past a scoop or a glide in);
the notes document has both as `voice_onset` and `arrival`.

* `keep` leaves the approach as sung. `--quantize` puts the voice onset on the grid when it comes
  after the anchor, so a lead-in stays ahead of the beat; `--retune` gives the scoop the note's own
  correction, so it keeps its shape and lands on the corrected note; `--vibrato` counts its 0.2 s
  delay from the arrival.
* `correct` treats the approach as part of the note, as each tool does on its own: the anchor goes
  on the grid, the scoop is retuned point by point like the rest, and the vibrato delay starts with
  the voice.
* `auto` keeps the approach for `--retune` from 20 ms, and corrects it under 20 ms, where stepping
  through the scoop is the hard-tuned sound. For `--quantize` and `--vibrato` it corrects it, as
  those tools do on their own.

Quantizing the voice onset measured better on the development sets of the accuracy tests, but not
on the held-out set. On Molina's singing and the Korean songs of CSD, the voice onset lay nearer the
annotated onsets than the anchor, which on CSD sits on the beat the songs were sung to. Where it
comes over 20 ms after the anchor, the anchor is 25 to 75 ms early. On CSD's English songs it
measured no nearer. Spoken syllables have no ground truth for where the beat lies, and when vibrato
starts in natural singing measured no closer to the arrival than to the voice onset. So `auto`
leaves both tools as they were, and `keep` is there for the ear.

`--wobble CENTS[:HZ]` sweeps the formants of everything rendered up and down as a sine, from the
start of the output: the vowel colour wobbles, wah or talk-box style, while the pitch stays. Its
depth is the peak shift to each side (up to an octave), its rate 0.05 to 20 Hz.

`--gate GRID[:DEPTH[:OFF]]` chops the level on the lines of a tempo grid, the grids `--quantize`
takes, under the tempo given or detected: each step is on, then down by the depth (all the way at
100) for its last OFF percent (5 to 95; 30 unless given), with edges of up to 3 ms, and the added
voices are chopped with the lead. Short cuts sound like a gate at any tempo; half and half at a
slow one (`1/16:100:50` at 96 BPM chops at 6 Hz) sounds more like a tremolo. A voice alone has no
beat of its own, so `--tempo` locks the gate to the track it will sit in. Steps under 20 ms are
refused.

`--ring RATIO[:%]` multiplies the output by a sine whose frequency is RATIO times the pitch as
rendered, after every other tool. Each partial splits in two at that distance, so the voice turns
metallic while it keeps to the tune: a whole ratio keeps the partials on the note's harmonics, a
half (`0.5`, `1.5`) adds the octave below and growls, and anything else rings like a bell that
still follows the melody. The sine holds the last pitch between notes; a render with no sung note
is left as it is. The ringed signal keeps the dry one's level (matched over 50 ms), and the mix is
at equal power, so turning it up does not make the output louder. It runs over the added voices
too, on the lead's pitch.

`--freeze SECONDS` holds each held stretch (as `--vibrato` counts them) still from that far into
it until 0.15 s before its end: pitch, vibrato and vowel stop where they are and the note drones
on that moment, then catches up in 5 ms and ends as sung. The notes keep their lengths, the other
tools still shape them (`--gate` chops a drone, `--vibrato` cannot move it), and a stretch without
0.1 s to drone is left alone.

`--arpeggio GRID[:PATTERN]` takes the grids `--quantize` does, under the tempo given or detected, and
the scale of `--snap-scale` when given, else of the key (`--key`, or detected). A held stretch, as
`--vibrato` counts them, changes tone at each grid line that falls inside it: first the note
itself, then the scale tones a third and a fifth above it, and over again (`up`, the default); a
third and a fifth below it (`down`); or up and back (`updown`). The tones are counted along the
scale from the note, so the chord is the scale's own on that note (in A major: major on A, minor
on C#), and a note sung a little off its scale tone stays that far off. A line less than half a
step from the stretch's start or end is passed over, and a stretch no line changes keeps its
pitch: short notes and consonants are left alone. Each change glides over 12 ms. Steps shorter
than 0.02 s are refused, and so is a render without a tempo or a scale to go by (exit code 2).

`--harmony`, `--double` and `--bloom` add voices to the lead: each is the lead rendered again with
other pitches and levels, after every other edit and tool (so it follows the lead's timing, its
vibrato and its arpeggio), and added to it. An added voice sings only what the lead sings: it is
silent over the lead's sibilants, breaths and pauses, so consonants are not smeared.

* `--harmony DEGREES[:%]` adds a voice per degree, up to four. A degree counts scale tones from
  the lead's note, the note being 1: `3` is the scale tone a third above (major or minor, as the
  scale has it there: in E major, G# over E and A over F#), `-3` the one a third below, `8` an
  octave above. The scale is `--snap-scale`'s when given, else the key's (`--key`, or detected),
  and a render with neither is refused (exit code 2). The formants stay where they are, so a
  voice sounds like the same singer.
* `--double %` adds one copy 8 cents sharp, give or take 6 from note to note, and 20 ms late.
* `--sub %[:OCTAVES]` adds a voice one octave under the lead (or two), at the level given. Only
  the pitch moves, so it keeps the lead's formants and sounds like a deeper part of the same voice,
  not a slowed-down tape. Each octave down halves how often its grains are placed, which would
  cost 3 dB; that is made up for, so at 100 it is about as loud as the lead.
* `--bloom %` holds the added voices back to held stretches (as `--vibrato` counts them): at 100
  a voice is silent in a stretch of up to 0.25 s and at its level in one of 0.6 s or more, in
  proportion between, and fades in over the first 0.35 s of a stretch (or half of it); lower
  values go part of the way. Alone it adds nothing.

`--voice-size CM` and `--vowel-guard` go by the formants `notes` lists, and are experimental: those
are estimates. `--voice-size` reads the length of the voice's vocal tract from them (for each
note, the uniform tube whose resonances fit F1 to F3 best; then the median over the sung notes,
each counted by its length) and shifts every sung note's formants by the ratio of that length to
the one asked for, on top of `--formant`: it takes a target instead of a guess in cents. A vowel's
own formants move the length a note reads (an "oo" reads long, an "ee" short), so the reading
wants a recording with several vowels; a voice without a note to measure is refused (exit code
2). `--vowel-guard` looks at each sung note's pitch and first formant after every other edit and
tool: where the pitch has passed the formant, as when a low vowel is transposed up, it raises
that note's formants until the first one is at the pitch, as a soprano does, and leaves every
other note alone.

`--de-ess` goes by each sibilant part's spectral centroid, the `sibilant Hz` that `notes` lists: a
part at or above `--de-ess-above` (5000 Hz by default: an "s" lies above it, an "sh" below) is turned
down by the strength, one up to 1 kHz below it in proportion, and the rest keep their level. A
note's sibilant head and tail are judged apart, and its voiced part is never touched. It works on
top of `--sibilant`, which sets the level of every sibilant alike.

`--quantize GRID:STRENGTH` takes a grid of `1/4`, `1/8`, `1/16` or `1/32`, optionally with `T` for
triplets (`1/8T`), or `auto` to choose it from the tempo. Other grids, such as `3/16`, are rejected
(exit code 2).

## Output format

| option | values | default |
|---|---|---|
| `--rate HZ` | 8000 to 768000 | 48000 |
| `--bits BITS` | `8`, `16`, `24`, `32` (integer), `f32` (float) | `24` |
| `--channels MODE` | `stereo`, `mono` | `stereo` |

```
notebend render voice.mp3 -o out.wav --pitch 1 --rate 44100 --bits 16 --channels mono
```

* Rendering happens at the output rate, so nothing is resampled afterwards.
* Integer formats are not dithered, and truncated. Edits and added voices can push peaks over full
  scale; before an integer format is written, a look-ahead limiter brings those down to -0.3 dBFS
  (the gain ramps down over 5 ms before a peak and recovers over 80 ms after it, the channels
  alike). Output that never goes over is written exactly as rendered, and `--no-limit` clips
  instead. Float output (`--bits f32`) keeps the peaks.
* `--channels mono` is refused for stereo sources (exit code 2).

## Presets

`--preset NAME` starts from a named sound. It fills only what the edits file leaves open, and every
flag given overrides it, so `--preset robot --retune 30` is the robot, retuned gently.

| preset | sets |
|---|---|
| `robot` | `--retune 0 --retune-mode classic --modulation 0 --pitch-transition 0 --scatter 2:50`: flat syllables that leap between scale tones |
| `machine` | the robot with `--ring 1:30 --formant 150`: metallic and a little brighter |
| `monster` | `--pitch -5 --formant -400 --sub 60`: deep, with an octave-down voice under it |
| `choir` | `--harmony 3,5:45 --double 60 --bloom 60 --vibrato 25`: a small ensemble on the held notes |
| `trance` | `--gate 1/16 --retune 15 --retune-mode classic --double 40`: chopped on sixteenths and tightly tuned |
| `drone` | `--freeze 0.3 --sub 50 --wobble 200:0.25`: long notes frozen over a sub voice, the vowel slowly turning |

The presets with added voices or ring modulation are louder in places than the source. On a source
recorded near full scale the limiter brings what goes over back under (see [Output format](#output-format));
`--amplitude -6` leaves room instead.

## Edits file

Values use cents, linear factors and slider percentages. Every field except `schema_version` is optional.
Unknown fields are rejected.

```json
{"schema_version": 1,
 "all":   {"pitch_cents": 300, "modulation": 0.5, "drift": 1.0, "formant_cents": 0, "amplitude": 1.0},
 "notes": {"3": {"formant_cents": -250}, "5": {"start_s": -0.12, "end_s": 0.1}, "7": {"amplitude": 0.5}},
 "macros": {"pitch_center": 100, "drift": 50, "snap_scale": "auto",
            "tuning_anchor": 6036, "leveling_loud": 50, "leveling_quiet": 50,
            "quantize": ["1/16", 100], "tempo": [0.25, 0.5, 2],
            "attack_speed": 25, "attack_notes": [2], "fade_in": true, "fade_out": false, "fade_notes": [1],
            "sibilant": -50, "de_ess": 60, "de_ess_above": 5000, "contour": -100,
            "formant_follow": -60, "pitch_transition": 0, "vibrato": [40, 5.5], "retune": 0, "scatter": [2, 40],
            "retune_mode": "modern", "preserve_vibrato": 80, "humanize": 50,
            "flex_tune": 20, "retune_confidence": 75,
            "wobble": [300, 1], "gate": ["1/16", 100, 30], "ring": [1.5, 70], "freeze": 0.5,
            "approach": "keep", "arpeggio": ["1/16", "updown"],
            "harmony": {"degrees": [3, 5], "level": 40}, "double": 50, "sub": [60, 1], "bloom": 100,
            "voice_size": 14.5, "vowel_guard": true}}
```

`snap_scale` is `"auto"` (the detected or `--key` key) or a list of pitch classes (0 = C). `macros.tempo`
and `macros.given_timeline` cannot be used together.

## Timeline file

```json
{"schema_version": 1,
 "anchors": [{"quarter": "0", "time": 0.2981563568115235}, {"quarter": "1", "time": 0.8827731132507325}],
 "regions": [{"start": "0", "subdivision": "2"}]}
```

Quarters and subdivisions are fractions (`"17/4"`) or integers; times are in seconds. At least two
anchors are needed, increasing in both quarter and time.

## Cache

Detection takes time; a render from cached detection takes milliseconds. `detect`, `notes` and `render`
share one cache.

* **Location**: `--cache-dir DIR`, else `$NOTEBEND_CACHE_DIR`, else a `notebend` folder in the
  temporary directory (`$TMPDIR` on macOS and Linux, `%TEMP%` on Windows).
* **Keys** are based on the file's contents, so renaming or moving a file keeps its cache entry. Changing
  the file or upgrading Notebend creates a new entry.
* **Concurrency**: several processes can use the cache at once. If one is already detecting a file, the
  others wait for it (up to `--lock-timeout` seconds, default 1800).
* **In Node** there are no file locks, so several processes that start on one new file each detect it.
  They come to the same, and one entry is kept.
* `--no-cache` skips the cache. `detect --force` replaces an entry. `cache clear` removes entries.

## JSON output

With `--json`, each command prints one JSON document to stdout. For `stream` this requires
`--info`, since an active stream writes binary audio to stdout. Errors go to stderr as
`{"error": {"code", "message", "exit_code"}}`, and warnings (a corrupt cache entry being replaced)
as `{"warning": {"code", "message"}}`, one document a line. The `code` is one of `usage_error`,
`invalid_input` (both exit 2), `io_error`, `internal_error` (exit 1), `audio_unreadable` (exit 3),
`cache_error`, `lock_timeout` (exit 4) and `unsupported` (exit 5).

* `notes` prints a document with `schema_version` (4), `source`, `context` (tuning, tempo, key) and a
  `notes` array. Each note has its timing, pitch (`pitch_cents`, `midi`, `note`, `cents_offset`), attack,
  approach (`voice_onset`, `arrival`), formants (`formants`: `f1_hz`, `f2_hz`, `f3_hz`), sibilant and split information; `sibilant` also
  holds the spectral centroid of each sibilant part. Every key is always present; what a note does
  not have (a pitch, an attack, formants, a sibilant head or tail) is `null`.
* `render` prints the output path, frame count, sample rate, bit depth, channels, duration, the sha256 of
  the audio data, the limiter's deepest gain reduction (`limited_db`, 0 when nothing went over),
  and timings.
* `stream --info` reports format, sample rate, channels and latency in frames and milliseconds.
* `detect` and `cache` print their own summaries.

## Notes document

The notes document is `schema_version` 4; the edits and timeline files are `schema_version` 1.
What a note does not have is `null`, never a placeholder value.

Each sung note carries its approach, as sample offsets from its start:

* `voice_onset` is where the voice starts: the first 20 ms that are steadily voiced, past any
  sibilant head. It is later than the attack when an unvoiced sound leads in (a "p", "t" or "h",
  a breath).
* `arrival` is where the pitch settles: the first 30 ms within 50 cents of the note's pitch, from
  the voice onset. The stretch between them is a scoop or glide into the note; `arrival` is `null`
  when the pitch never settles.

Both are `null` for silences and for unpitched or wholly sibilant notes. Each note also carries
its timbre, in whole Hz:

* `formants` is `{"f1_hz", "f2_hz", "f3_hz"}`, the formants of the note's voiced part (the table's
  `F1 Hz` to `F3 Hz`; [Notes](#notes) says how they are measured), or `null` for a note without
  them.
* `sibilant` holds `start_sibilant_centroid_hz` (the sibilant head's spectral centroid),
  `end_sibilant_centroid_hz` (the tail's) and `wholly_sibilant_centroid_hz` (a wholly sibilant
  note's), each `null` for a part the note does not have or that has no centroid.

A note with a sibilant head:

```json
{"formants": {"f1_hz": 765.0, "f2_hz": 1626.0, "f3_hz": 2124.0},
 "sibilant": {"start_sibilant_end": 2100, "end_sibilant_start": null, "suggested_start_sibilant_end": 2100,
              "wholly_sibilant": false, "has_sibilant_item": true,
              "start_sibilant_centroid_hz": 821.0, "end_sibilant_centroid_hz": null,
              "wholly_sibilant_centroid_hz": null}}
```

A note without a pitch, formants or sibilant parts:

```json
{"pitch_cents": null, "midi": null, "note": null, "cents_offset": null, "quick_pitch_cents": null,
 "formants": null,
 "sibilant": {"start_sibilant_end": null, "end_sibilant_start": null, "suggested_start_sibilant_end": null,
              "wholly_sibilant": false, "has_sibilant_item": false,
              "start_sibilant_centroid_hz": null, "end_sibilant_centroid_hz": null,
              "wholly_sibilant_centroid_hz": null}}
```

The `notes` table shows such a note's pitch as `—`. Unsupported input (exit 5) has the error and
warning `code` `unsupported`.

## Exit codes

| exit | meaning |
|---|---|
| 0 | success |
| 1 | internal error, or the output file cannot be written |
| 2 | bad arguments or input, or a note index out of range |
| 3 | the audio cannot be read or decoded |
| 4 | cache error, or timed out waiting for another process |
| 5 | a feature this tool does not support (see Limitations) |
| 8 | `cache path --check`: the file is not cached |

A reader that closes the output early (`notebend notes voice.mp3 | head`) is not an error: the command
stops quietly and exits 0.

## Effects

The render options from `--contour` to `--vowel-guard` are effects that use what detection knows,
so that they react to the performance instead of sitting on every syllable alike: consonants are
left alone, and an effect has room on a held note. Each is one option with a strength (and a key
of the edits file's `macros`), so they combine and can be dialled down.

* **Order.** The note edits come first, then pitch correction, then `--contour` (so an inverted
  melody is not corrected again), then the formant tools on the pitches that result
  (`--formant-follow`, `--voice-size`, and last `--vowel-guard`, which guards what the others
  leave), then leveling, quantizing and the envelope tools. `--pitch-transition` shapes how the
  shifts pass from note to note; then, inside each note, `--retune` corrects the pitch that
  results, and `--vibrato` and `--arpeggio` are added to it. The added voices (`--harmony`, `--double`) are the finished lead rendered
  again, and `--de-ess` and `--sibilant` act on the lead's sibilants alone.
* **Data.** Formants and centroids are measured again at render time, from the audio in the
  detection, as the notes document measures them: the stored detection keeps its shape.
* **Evidence.** Each option is checked for what it claims on synthetic ground truth
  (`tests/effects.rs`; [Tests](development.md#tests) lists the limits), as `--pitch` must land on its pitch.
  `--voice-size` and `--vowel-guard` are experimental: they are held to doing what they say with
  the formants `notes` measures, and those are estimates (within 7 % on synthetic vowels at a low
  pitch, coarser at a high one, one value for a note of several vowels).
* **Presets.** A combination is a style: hard-tuned harmonies are `--retune 0 --key A:minor
  --harmony 3,5`, speech as song is `--pitch-center 100 --pitch-drift 100 --modulation 0
  --snap-to-key --quantize auto:100`, a voice that is not quite a person's
  `--formant-follow -60 --contour -100`. `--preset` names a few such sets
  ([Presets](#presets)); the options stay the interface.

## Limitations

* **Not bit-identical across platforms.** Results differ in the last bits between platforms (each
  platform's libm). The tempo map and the key are chosen by comparisons that tiny differences can
  tip (the reference build's own choice flips on some inputs under imperceptible noise), so on some
  inputs they differ from the reference's, and with them the results of the tools that follow them
  (quantize, snap to key). The harness's report lists those inputs.
* **Melodic material only.** Every file is analyzed as melodic. Percussive, polyphonic and universal
  analysis modes are not supported.
* **Quantize** does not support the 1/4T grid.
* **Rendering more than two channels**: `render` refuses sources with more than two channels (exit
  code 5). `detect` and `notes` analyze them, mixed to mono.
* **Sample rates far from 44.1 and 48 kHz** are the least tested: 77 of the 85 corpus recordings
  are at 44.1 or 48 kHz (6 are at 16 to 32 kHz, 2 at 96 kHz). Analysis frames scale with the rate
  from 75 kHz up, so detection at high rates works on about the same durations as at 44.1 kHz.
* **Project files** are not read. Pass their values as options (`--tuning-anchor`, `--given-timeline`,
  and so on).
