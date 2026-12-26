//! Singing-truth datasets: recordings of real singing with hand-annotated notes, and published
//! systems' transcriptions of them.

use super::score::Note;
use crate::run;
use clap::ValueEnum;
use notebend_testkit::{fsx, sha256_hex};
use serde::Serialize;
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// A singing-truth dataset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum SingingSet {
    /// Molina et al., ISMIR 2014: 38 recordings of children and untrained adults.
    Molina,
    /// Korean half of the Children's Song Dataset (Choi et al., ISMIR 2020): 50 songs, each in two
    /// keys, by one professional singer.
    CsdKo,
    /// English half of the Children's Song Dataset.
    CsdEn,
}

/// A recording's group within its set: who sings it (Molina), or its key (CSD).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Group {
    Child,
    AdultFemale,
    AdultMale,
    /// A CSD song in its first key (`kr001a`).
    KeyA,
    /// A CSD song in its second key (`kr001b`).
    KeyB,
}

impl Group {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Group::Child => "child",
            Group::AdultFemale => "adult female",
            Group::AdultMale => "adult male",
            Group::KeyA => "key a",
            Group::KeyB => "key b",
        }
    }

    /// The group's key in `report.json` (`adult_female`).
    pub(crate) fn key(self) -> &'static str {
        match self {
            Group::Child => "child",
            Group::AdultFemale => "adult_female",
            Group::AdultMale => "adult_male",
            Group::KeyA => "key_a",
            Group::KeyB => "key_b",
        }
    }
}

/// One annotated recording.
#[derive(Clone, Debug)]
pub(crate) struct Recording {
    pub(crate) name: String,
    pub(crate) group: Group,
    pub(crate) audio: PathBuf,
    /// The file of the hand-annotated notes.
    pub(crate) truth_file: PathBuf,
    /// The hand-annotated notes, in time order.
    pub(crate) truth: Vec<Note>,
    /// Each published system's transcription file, by system.
    pub(crate) baselines: Vec<(&'static str, PathBuf)>,
}

/// A dataset as read: its recordings, and the digest of every file read.
#[derive(Clone, Debug)]
pub(crate) struct Dataset {
    pub(crate) set: SingingSet,
    pub(crate) dir: PathBuf,
    pub(crate) recordings: Vec<Recording>,
    /// SHA-256 of the sorted `relative path  SHA-256` lines of every file read.
    pub(crate) digest: String,
    pub(crate) files: usize,
}

/// Published systems whose transcriptions come with Molina's dataset.
const MOLINA_BASELINES: [&str; 3] = ["melotranscript", "ryynanen", "smstools"];

impl SingingSet {
    /// The set's name, as `--set` takes it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            SingingSet::Molina => "molina",
            SingingSet::CsdKo => "csd-ko",
            SingingSet::CsdEn => "csd-en",
        }
    }

    /// Default directory, relative to the workspace.
    pub(crate) fn default_dir(self) -> &'static str {
        match self {
            SingingSet::Molina => "corpus/audio/singing-truth/molina/ATIC_DataBase_Singing",
            SingingSet::CsdKo | SingingSet::CsdEn => "corpus/audio/singing-truth/csd/CSD",
        }
    }

    /// The names of the published systems of the set.
    pub(crate) fn baselines(self) -> &'static [&'static str] {
        match self {
            SingingSet::Molina => &MOLINA_BASELINES,
            SingingSet::CsdKo | SingingSet::CsdEn => &[],
        }
    }

    /// The groups of the set's recordings, in report order.
    pub(crate) fn groups(self) -> &'static [Group] {
        match self {
            SingingSet::Molina => &[Group::Child, Group::AdultFemale, Group::AdultMale],
            SingingSet::CsdKo | SingingSet::CsdEn => &[Group::KeyA, Group::KeyB],
        }
    }

    /// Reads the dataset in `dir`.
    pub(crate) fn read(self, dir: &Path) -> Result<Dataset, String> {
        let recordings = match self {
            SingingSet::Molina => molina(dir)?,
            SingingSet::CsdKo => csd(dir, CSD_KOREAN)?,
            SingingSet::CsdEn => csd(dir, CSD_ENGLISH)?,
        };
        let mut files: Vec<PathBuf> = recordings
            .iter()
            .flat_map(|r| {
                [r.audio.clone(), r.truth_file.clone()].into_iter().chain(r.baselines.iter().map(|(_, p)| p.clone()))
            })
            .collect();
        files.sort();
        let mut list = String::new();
        for f in &files {
            let rel = f.strip_prefix(dir).unwrap_or(f);
            let _ = writeln!(list, "{}  {}", rel.display(), run::file_sha256(f)?);
        }
        Ok(Dataset {
            set: self,
            dir: dir.to_path_buf(),
            recordings,
            digest: sha256_hex(list.as_bytes()),
            files: files.len(),
        })
    }
}

const MOLINA_TRUTH_DIR: &str = "Groundtruth_And_SotaTranscriptions";

/// Molina's recordings: `Audios/<name>.wav`, with `<name>.GroundTruth.txt` and each system's
/// `<name>.<system>.not` in `Groundtruth_And_SotaTranscriptions/`. Every recording needs all of
/// them; they are sorted by group, then number.
fn molina(dir: &Path) -> Result<Vec<Recording>, String> {
    let audios = dir.join("Audios");
    let entries = std::fs::read_dir(&audios).map_err(fsx::at(&audios))?;
    let mut v = Vec::new();
    for e in entries {
        let path = e.map_err(fsx::at(&audios))?.path();
        if path.extension().is_none_or(|x| x != "wav") {
            continue;
        }
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let (group, number) =
            molina_group(&name).ok_or_else(|| format!("{}: not a recording of the set", path.display()))?;
        let notes = dir.join(MOLINA_TRUTH_DIR);
        let truth_file = notes.join(format!("{name}.GroundTruth.txt"));
        let truth = read_notes(&truth_file)?;
        let baselines = MOLINA_BASELINES
            .iter()
            .map(|&s| {
                let p = notes.join(format!("{name}.{s}.not"));
                if p.is_file() { Ok((s, p)) } else { Err(format!("{}: missing", p.display())) }
            })
            .collect::<Result<_, String>>()?;
        v.push(((group, number), Recording { name, group, audio: path, truth_file, truth, baselines }));
    }
    sorted_recordings(v, &audios)
}

/// The recordings of `v` in group-then-number order; an error if there are none.
fn sorted_recordings(mut v: Vec<((Group, u32), Recording)>, audios: &Path) -> Result<Vec<Recording>, String> {
    if v.is_empty() {
        return Err(format!("{}: no recordings (the dataset is not in git: see corpus/README.md)", audios.display()));
    }
    v.sort_by_key(|(k, _)| *k);
    Ok(v.into_iter().map(|(_, r)| r).collect())
}

/// One CSD language: its directory and recording-name prefix.
#[derive(Clone, Copy)]
struct CsdLanguage {
    dir: &'static str,
    prefix: &'static str,
}

const CSD_KOREAN: CsdLanguage = CsdLanguage { dir: "korean", prefix: "kr" };
const CSD_ENGLISH: CsdLanguage = CsdLanguage { dir: "english", prefix: "en" };

/// One language's recordings: `<lang>/wav/<name>.wav` with `<lang>/csv/<name>.csv`; sorted by key,
/// then song.
fn csd(dir: &Path, lang: CsdLanguage) -> Result<Vec<Recording>, String> {
    let audios = dir.join(lang.dir).join("wav");
    let entries = std::fs::read_dir(&audios).map_err(fsx::at(&audios))?;
    let mut v = Vec::new();
    for e in entries {
        let path = e.map_err(fsx::at(&audios))?.path();
        if path.extension().is_none_or(|x| x != "wav") {
            continue;
        }
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let (group, number) =
            csd_group(&name, lang.prefix).ok_or_else(|| format!("{}: not a recording of the set", path.display()))?;
        let truth_file = dir.join(lang.dir).join("csv").join(format!("{name}.csv"));
        let truth = read_csd_notes(&truth_file)?;
        v.push(((group, number), Recording { name, group, audio: path, truth_file, truth, baselines: Vec::new() }));
    }
    sorted_recordings(v, &audios)
}

/// Key and song number of a CSD recording (`kr012b`: key b, song 12).
fn csd_group(name: &str, prefix: &str) -> Option<(Group, u32)> {
    let rest = name.strip_prefix(prefix)?;
    let (number, key) = rest.split_at_checked(rest.len().checked_sub(1)?)?;
    let group = match key {
        "a" => Group::KeyA,
        "b" => Group::KeyB,
        _ => return None,
    };
    if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((group, number.parse().ok()?))
}

/// Group and number of a Molina recording (`afemale3`: adult female, 3).
fn molina_group(name: &str) -> Option<(Group, u32)> {
    [("child", Group::Child), ("afemale", Group::AdultFemale), ("amale", Group::AdultMale)]
        .into_iter()
        .find_map(|(prefix, g)| Some((g, name.strip_prefix(prefix)?.parse().ok()?)))
}

/// A note list: `onset_s offset_s pitch` per line (pitch a fractional MIDI number), separated by
/// spaces or tabs; blank lines skipped.
pub(crate) fn read_notes(path: &Path) -> Result<Vec<Note>, String> {
    parse_notes(&fsx::read_to_string(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

/// A CSD annotation: header `start,end,pitch,syllable`, then a note per line (seconds; integer MIDI
/// pitch; syllable may hold commas). CRLF endings and blank lines are accepted.
fn read_csd_notes(path: &Path) -> Result<Vec<Note>, String> {
    parse_csd_notes(&fsx::read_to_string(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

const CSD_HEADER: &str = "start,end,pitch,syllable";

fn parse_csd_notes(text: &str) -> Result<Vec<Note>, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
    match lines.next() {
        Some((_, h)) if h.trim() == CSD_HEADER => {}
        other => return Err(format!("not a header `{CSD_HEADER}`: {:?}", other.map_or("", |(_, l)| l))),
    }
    lines
        .map(|(i, line)| {
            let bad = || format!("line {}: not `start,end,pitch,syllable`: {line:?}", i + 1);
            let fields: Vec<&str> = line.trim_end().splitn(4, ',').map(str::trim).collect();
            let [onset, offset, pitch, _syllable] = fields[..] else { return Err(bad()) };
            let num = |s: &str| s.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(bad);
            let midi = pitch.parse::<u8>().ok().filter(|&m| m > 0).ok_or_else(bad)?;
            let note = Note { onset: num(onset)?, offset: num(offset)?, midi: f64::from(midi) };
            if note.offset < note.onset {
                return Err(bad());
            }
            Ok(note)
        })
        .collect()
}

fn parse_notes(text: &str) -> Result<Vec<Note>, String> {
    let mut notes = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        let bad = || format!("line {}: not `onset offset pitch`: {line:?}", i + 1);
        let [onset, offset, midi] = fields[..] else { return Err(bad()) };
        let num = |s: &str| s.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(bad);
        let note = Note { onset: num(onset)?, offset: num(offset)?, midi: num(midi)? };
        if note.offset < note.onset || note.midi <= 0.0 {
            return Err(bad());
        }
        notes.push(note);
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_lists_parse_with_tabs_and_spaces() {
        let n = parse_notes("0.622 0.843 59.17\n1.010\t1.315\t60.87\n\n").unwrap();
        assert_eq!(
            n,
            vec![Note { onset: 0.622, offset: 0.843, midi: 59.17 }, Note { onset: 1.01, offset: 1.315, midi: 60.87 }]
        );
        assert!(parse_notes("1 2").unwrap_err().contains("line 1"));
        assert!(parse_notes("1 2 60\n2 1 60").unwrap_err().contains("line 2"));
        assert!(parse_notes("1 2 x").is_err());
    }

    #[test]
    fn molina_names_give_groups_in_number_order() {
        assert_eq!(molina_group("child14"), Some((Group::Child, 14)));
        assert_eq!(molina_group("afemale3"), Some((Group::AdultFemale, 3)));
        assert_eq!(molina_group("amale10"), Some((Group::AdultMale, 10)));
        assert_eq!(molina_group("q1"), None);
        assert!(molina_group("child2") < molina_group("child10"));
    }

    #[test]
    fn csd_annotations_parse_with_crlf_and_commas_in_syllables() {
        let text = "start,end,pitch,syllable\r\n0.9231,1.1538,59,e\r\n1.1538,1.3846,61,a,b\r\n\r\n2.5,3,64,ss_i";
        let n = parse_csd_notes(text).unwrap();
        assert_eq!(
            n,
            vec![
                Note { onset: 0.9231, offset: 1.1538, midi: 59.0 },
                Note { onset: 1.1538, offset: 1.3846, midi: 61.0 },
                Note { onset: 2.5, offset: 3.0, midi: 64.0 },
            ]
        );
        assert_eq!(parse_csd_notes("\u{feff}start,end,pitch,syllable\n1,2,60,la").unwrap().len(), 1);
        assert_eq!(parse_csd_notes("start,end,pitch,syllable\n").unwrap(), vec![]);
    }

    #[test]
    fn csd_annotations_reject_what_they_cannot_read() {
        assert!(parse_csd_notes("1,2,60,la").unwrap_err().contains("header"));
        assert!(parse_csd_notes("").unwrap_err().contains("header"));
        let h = "start,end,pitch,syllable\n";
        assert!(parse_csd_notes(&format!("{h}1,2,60")).unwrap_err().contains("line 2"));
        assert!(parse_csd_notes(&format!("{h}1,2,60,la\n2,1,60,la")).unwrap_err().contains("line 3"));
        // Pitch must be an integer MIDI note.
        assert!(parse_csd_notes(&format!("{h}1,2,60.5,la")).is_err());
        assert!(parse_csd_notes(&format!("{h}1,2,0,la")).is_err());
        assert!(parse_csd_notes(&format!("{h}1,x,60,la")).is_err());
    }

    #[test]
    fn csd_names_give_keys_in_song_order() {
        assert_eq!(csd_group("kr001a", "kr"), Some((Group::KeyA, 1)));
        assert_eq!(csd_group("kr012b", "kr"), Some((Group::KeyB, 12)));
        assert_eq!(csd_group("en003a", "kr"), None);
        assert_eq!(csd_group("kr003c", "kr"), None);
        assert_eq!(csd_group("kra", "kr"), None);
        assert_eq!(csd_group("kr", "kr"), None);
        assert!(csd_group("kr002a", "kr") < csd_group("kr010a", "kr"));
        assert!(csd_group("kr050a", "kr") < csd_group("kr001b", "kr"));
    }
}
