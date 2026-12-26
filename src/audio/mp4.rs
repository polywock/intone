//! Gapless trim of an MP4 / M4A file: the decoded frames that are encoder priming, and those that
//! are signal. Symphonia does not apply it. The trim comes from the `iTunSMPB` tag, else the
//! track's edit list.

/// The frames of a decoded track to keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Trim {
    pub(super) skip: u64,
    pub(super) keep: u64,
}

/// The trim of the MP4 file `bytes` for a track decoded at `sr` Hz, when it records one.
pub(super) fn gapless_trim(bytes: &[u8], sr: u32) -> Option<Trim> {
    if boxes(bytes).next()?.0 != *b"ftyp" {
        return None;
    }
    let moov = child(bytes, b"moov")?;
    itunes_trim(moov).or_else(|| edit_list_trim(moov, sr))
}

/// The child boxes of `data`, as `(type, body)`: a malformed size ends the list.
fn boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(rest.get(..4)?.try_into().ok()?);
        let kind: [u8; 4] = rest.get(4..8)?.try_into().ok()?;
        let (header, size) = match size {
            0 => (8, rest.len()),
            1 => (16, usize::try_from(u64::from_be_bytes(rest.get(8..16)?.try_into().ok()?)).ok()?),
            n => (8, n as usize),
        };
        let body = rest.get(header..size)?;
        rest = &rest[size..];
        Some((kind, body))
    })
}

/// Bodies of the child boxes of type `kind`.
fn children<'a>(data: &'a [u8], kind: &'a [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    boxes(data).filter(move |(t, _)| t == kind).map(|(_, b)| b)
}

/// Body of the first child box of type `kind`.
fn child<'a>(data: &'a [u8], kind: &'a [u8; 4]) -> Option<&'a [u8]> {
    children(data, kind).next()
}

/// The time scale of an `mvhd` or `mdhd` full box: after its creation and modification times,
/// 64-bit in version 1 and 32-bit otherwise.
fn time_scale(header: &[u8]) -> Option<u64> {
    let at = if *header.first()? == 1 { 20 } else { 12 };
    be_u32(header, at).map(u64::from)
}

fn be_u32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn be_u64(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// The `iTunSMPB` tag's hex fields: priming (index 1) and signal length (index 3).
fn itunes_trim(moov: &[u8]) -> Option<Trim> {
    // `meta` is a full box: 4 bytes of version and flags before its children.
    let ilst = child(child(child(moov, b"udta")?, b"meta")?.get(4..)?, b"ilst")?;
    let tag = children(ilst, b"----")
        .find(|b| child(b, b"name").is_some_and(|n| n.get(4..) == Some(b"iTunSMPB".as_slice())))?;
    // `data`: 4 bytes of type, 4 of locale, then the text.
    let text = std::str::from_utf8(child(tag, b"data")?.get(8..)?).ok()?;
    let fields: Vec<u64> =
        text.split_whitespace().map(|f| u64::from_str_radix(f, 16)).collect::<Result<_, _>>().ok()?;
    match fields[..] {
        [_, skip, _, keep, ..] if keep > 0 => Some(Trim { skip, keep }),
        _ => None,
    }
}

/// First media-mapping edit of the sound track: its media time is the priming, its duration (in
/// movie time scale) the signal.
fn edit_list_trim(moov: &[u8], sr: u32) -> Option<Trim> {
    let movie_scale = time_scale(child(moov, b"mvhd")?)?;
    let trak = children(moov, b"trak").find(|trak| {
        let handler = child(trak, b"mdia").and_then(|m| child(m, b"hdlr"));
        handler.and_then(|h| h.get(8..12)) == Some(b"soun".as_slice())
    })?;
    let media_scale = time_scale(child(child(trak, b"mdia")?, b"mdhd")?)?;
    let elst = child(child(trak, b"edts")?, b"elst")?;
    let (version, count) = (*elst.first()?, be_u32(elst, 4)? as usize);
    let entry_len = if version == 1 { 20 } else { 12 };
    // Only entries the box holds.
    let count = count.min(elst.len().saturating_sub(8) / entry_len);
    let (duration, media_time) = (0..count).find_map(|i| {
        let at = 8 + i * entry_len;
        let (duration, media_time) = if version == 1 {
            (be_u64(elst, at)?, be_u64(elst, at + 8)?.cast_signed())
        } else {
            (u64::from(be_u32(elst, at)?), i64::from(be_u32(elst, at + 4)?.cast_signed()))
        };
        // Media time -1 is an empty edit (a pause).
        u64::try_from(media_time).ok().map(|t| (duration, t))
    })?;
    if movie_scale == 0 || media_scale == 0 || duration == 0 {
        return None;
    }
    // 128-bit, so no edit overflows; a trim past 64 bits is none.
    let frames = |t: u64, scale: u64| u64::try_from(u128::from(t) * u128::from(sr) / u128::from(scale)).ok();
    Some(Trim { skip: frames(media_time, media_scale)?, keep: frames(duration, movie_scale)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mp4_box(kind: [u8; 4], body: &[u8]) -> Vec<u8> {
        let mut b = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        b.extend_from_slice(&kind);
        b.extend_from_slice(body);
        b
    }

    fn full_box(kind: [u8; 4], body: &[u8]) -> Vec<u8> {
        mp4_box(kind, &[&[0u8; 4][..], body].concat())
    }

    fn file(moov_children: &[Vec<u8>]) -> Vec<u8> {
        [mp4_box(*b"ftyp", b"M4A \0\0\0\0"), mp4_box(*b"moov", &moov_children.concat())].concat()
    }

    fn mvhd(scale: u32) -> Vec<u8> {
        full_box(*b"mvhd", &[&[0u8; 8][..], &scale.to_be_bytes(), &[0u8; 84]].concat())
    }

    /// A file of a 1000 Hz movie with a 44.1 kHz sound track edited by `elst`.
    fn sound_track_file(elst: &[u8]) -> Vec<u8> {
        let mdhd = full_box(*b"mdhd", &[&[0u8; 8][..], &44100u32.to_be_bytes(), &[0u8; 8]].concat());
        let hdlr = full_box(*b"hdlr", &[&[0u8; 4][..], b"soun", &[0u8; 12]].concat());
        let trak = mp4_box(*b"trak", &[mp4_box(*b"edts", elst), mp4_box(*b"mdia", &[mdhd, hdlr].concat())].concat());
        file(&[mvhd(1000), trak])
    }

    #[test]
    fn itunes_tag_gives_priming_and_length() {
        let smpb = b" 00000000 00000840 00000138 000000000004CA88 00000000 00000000";
        let tag = mp4_box(
            *b"----",
            &[
                full_box(*b"mean", b"com.apple.iTunes"),
                full_box(*b"name", b"iTunSMPB"),
                mp4_box(*b"data", &[&[0, 0, 0, 1, 0, 0, 0, 0][..], smpb].concat()),
            ]
            .concat(),
        );
        let udta = mp4_box(*b"udta", &full_box(*b"meta", &mp4_box(*b"ilst", &tag)));
        let f = file(&[mvhd(44100), udta]);
        assert_eq!(gapless_trim(&f, 44100), Some(Trim { skip: 2112, keep: 313_992 }));
    }

    #[test]
    fn edit_list_gives_priming_and_length() {
        let elst = full_box(
            *b"elst",
            &[&1u32.to_be_bytes()[..], &7120u32.to_be_bytes(), &1024u32.to_be_bytes(), &[0, 1, 0, 0]].concat(),
        );
        assert_eq!(gapless_trim(&sound_track_file(&elst), 44100), Some(Trim { skip: 1024, keep: 313_992 }));
    }

    #[test]
    fn edit_lists_with_huge_values_give_a_trim_or_none_without_overflow() {
        let trim_of = |elst: Vec<u8>| gapless_trim(&sound_track_file(&elst), 48000);
        // A version 1 (64-bit) entry: a duration in movie ticks, media time 1024.
        let v1 = |duration: u64| {
            let mut b = vec![1, 0, 0, 0];
            b.extend_from_slice(&1u32.to_be_bytes());
            b.extend_from_slice(&duration.to_be_bytes());
            b.extend_from_slice(&1024u64.to_be_bytes());
            b.extend_from_slice(&[0, 1, 0, 0]);
            mp4_box(*b"elst", &b)
        };
        let keep = (1u128 << 50) * 48000 / 1000;
        assert_eq!(trim_of(v1(1 << 50)), Some(Trim { skip: 1114, keep: keep as u64 }));
        assert_eq!(trim_of(v1(u64::MAX)), None, "a length past 64 bits");
        // A count of 2^32 - 1 entries in a box that holds none.
        assert_eq!(trim_of(full_box(*b"elst", &u32::MAX.to_be_bytes())), None);
    }

    #[test]
    fn other_files_have_no_trim() {
        assert_eq!(gapless_trim(b"RIFF\0\0\0\0WAVE", 44100), None);
        assert_eq!(gapless_trim(&file(&[mvhd(1000)]), 44100), None);
        assert_eq!(gapless_trim(&[0, 0, 0, 200, b'f', b't', b'y', b'p'], 44100), None);
    }
}
