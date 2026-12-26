//! WAVE reading (PCM and float) and writing ([`Wav`]) in the [`SampleFormat`]s render offers.
//! Data past 32-bit RIFF sizes is written and read as RF64.

use super::Interleaved;
use crate::util::fs::write_atomically;
use std::path::Path;
use std::str::FromStr;

/// `WAVE_FORMAT_PCM`.
const WAVE_PCM: u16 = 1;
/// `WAVE_FORMAT_IEEE_FLOAT`.
const WAVE_FLOAT: u16 = 3;
/// `WAVE_FORMAT_EXTENSIBLE`: the real format tag is in the extension's sub-format GUID.
const WAVE_EXTENSIBLE: u16 = 0xFFFE;
/// `2^-31`, the scale of 32-bit (and left-aligned 24-bit) PCM.
const SCALE_2_31: f32 = 1.0 / 2_147_483_648.0;
/// `2^-15`, the scale of 16-bit PCM.
const SCALE_2_15: f32 = 1.0 / 32768.0;

/// Why bytes could not be read as WAVE.
#[derive(Debug, thiserror::Error)]
pub(crate) enum NotWave {
    #[error("not a RIFF/WAVE file")]
    NotRiff,
    #[error("missing fmt/data chunk")]
    MissingChunk,
    #[error("bad fmt")]
    BadFormat,
    #[error("unsupported WAVE format tag={tag} bits={bits}")]
    Unsupported { tag: u16, bits: u16 },
}

fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn u64le(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaveFormat {
    tag: u16,
    channels: u16,
    sr: u32,
    bits: u16,
}

/// Last `fmt ` and `data` chunks of a RIFF/WAVE or RF64 file; a truncated `data` is cut at EOF.
/// In RF64, a `data` size of `0xFFFFFFFF` means the `ds64` size (or the rest of the file).
fn wave_chunks(data: &[u8]) -> Result<(WaveFormat, &[u8]), NotWave> {
    if data.len() < 12 || !matches!(&data[..4], b"RIFF" | b"RF64") || &data[8..12] != b"WAVE" {
        return Err(NotWave::NotRiff);
    }
    let rf64 = &data[..4] == b"RF64";
    let mut pos = 12usize;
    let (mut fmt, mut pcm, mut ds64_data_size) = (None, None, None);
    // `pos` saturates past a chunk whose size runs beyond the address space.
    while pos.checked_add(8).is_some_and(|header_end| header_end <= data.len()) {
        let cid = &data[pos..pos + 4];
        let mut size = u32le(data, pos + 4) as usize;
        if rf64
            && cid == b"data"
            && size == RF64_SIZE_IN_DS64 as usize
            && let Some(ds64_size) = ds64_data_size
        {
            size = ds64_size;
        }
        let end = (pos + 8).saturating_add(size);
        let body = &data[pos + 8..end.min(data.len())];
        if rf64 && cid == b"ds64" && body.len() >= 16 {
            // Saturates past the address space; the chunk is then cut at EOF.
            ds64_data_size = Some(usize::try_from(u64le(body, 8)).unwrap_or(usize::MAX));
        } else if cid == b"fmt " && body.len() >= 16 {
            let mut tag = u16le(body, 0);
            if tag == WAVE_EXTENSIBLE && body.len() >= 26 {
                tag = u16le(body, 24);
            }
            fmt = Some(WaveFormat { tag, channels: u16le(body, 2), sr: u32le(body, 4), bits: u16le(body, 14) });
        } else if cid == b"data" {
            pcm = Some(body);
        }
        pos = end.saturating_add(size & 1);
    }
    match (fmt, pcm) {
        (Some(f), Some(p)) => Ok((f, p)),
        _ => Err(NotWave::MissingChunk),
    }
}

/// Decodes WAVE (16/24/32-bit PCM, 32/64-bit float) to `f32` samples. A bad `fmt ` chunk is
/// [`NotWave::BadFormat`].
pub(crate) fn read_wave_bytes(bytes: &[u8]) -> Result<Interleaved, NotWave> {
    let (WaveFormat { tag, channels, sr, bits }, pcm) = wave_chunks(bytes)?;
    let ch = channels as usize;
    let width = (bits / 8) as usize;
    if ch == 0 || width == 0 || sr == 0 {
        return Err(NotWave::BadFormat);
    }
    let frames = pcm.len() / (width * ch);
    let raw = &pcm[..frames * width * ch];
    let samples: Vec<f32> = match (tag, bits) {
        (WAVE_PCM, 24) => raw
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| {
                let v = (u32::from(b[2]) << 24 | u32::from(b[1]) << 16 | u32::from(b[0]) << 8).cast_signed();
                v as f32 * SCALE_2_31
            })
            .collect(),
        (WAVE_PCM, 16) => {
            raw.as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) * SCALE_2_15).collect()
        }
        (WAVE_PCM, 32) => raw.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b) as f32 * SCALE_2_31).collect(),
        (WAVE_FLOAT, 32) => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        (WAVE_FLOAT, 64) => raw.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b) as f32).collect(),
        _ => return Err(NotWave::Unsupported { tag, bits }),
    };
    Ok(Interleaved::new(sr, ch, samples).expect("whole frames of at least one channel"))
}

/// Sample encoding of a written WAVE file; parses and displays as its `--bits` spelling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SampleFormat {
    /// Unsigned 8-bit PCM.
    U8,
    /// Signed 16-bit PCM.
    I16,
    /// Signed 24-bit PCM (the default).
    #[default]
    I24,
    /// Signed 32-bit PCM.
    I32,
    /// 32-bit IEEE float.
    F32,
}

impl SampleFormat {
    /// The `--bits` spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            SampleFormat::U8 => "8",
            SampleFormat::I16 => "16",
            SampleFormat::I24 => "24",
            SampleFormat::I32 => "32",
            SampleFormat::F32 => "f32",
        }
    }

    fn bytes(self) -> usize {
        match self {
            SampleFormat::U8 => 1,
            SampleFormat::I16 => 2,
            SampleFormat::I24 => 3,
            SampleFormat::I32 | SampleFormat::F32 => 4,
        }
    }

    fn bits(self) -> u16 {
        self.bytes() as u16 * 8
    }

    fn tag(self) -> u16 {
        if self == SampleFormat::F32 { WAVE_FLOAT } else { WAVE_PCM }
    }

    /// Magnitude that samples are clipped to before encoding, just below full scale (none for
    /// float).
    fn clip_limit(self) -> Option<f32> {
        // Just below 127/128, 32767/32768 and 1; the 32-bit maximum is 2147481472.
        const U8: f32 = 0.992_187;
        const I16: f32 = 0.999_969;
        const I24_I32: f32 = 0.999_999;
        match self {
            SampleFormat::U8 => Some(U8),
            SampleFormat::I16 => Some(I16),
            SampleFormat::I24 | SampleFormat::I32 => Some(I24_I32),
            SampleFormat::F32 => None,
        }
    }

    /// Appends the encoding of `y` (full scale +-1) to `out`, clipping and truncating toward zero.
    fn push(self, y: f32, out: &mut Vec<u8>) {
        // A NaN sample passes the clip and encodes as silence (`as` maps NaN to 0).
        let y = self.clip_limit().map_or(y, |l| y.clamp(-l, l));
        match self {
            // Offset binary: the signed sample plus 128.
            SampleFormat::U8 => out.push(((y * 128.0) as i8 as u8).wrapping_add(128)),
            SampleFormat::I16 => out.extend_from_slice(&((y * 32768.0) as i16).to_le_bytes()),
            SampleFormat::I24 => {
                // The top three bytes of the 32-bit sample.
                let [_, b0, b1, b2] = ((y * 2_147_483_648.0) as i32).to_le_bytes();
                out.extend_from_slice(&[b0, b1, b2]);
            }
            SampleFormat::I32 => out.extend_from_slice(&((y * 2_147_483_648.0) as i32).to_le_bytes()),
            SampleFormat::F32 => out.extend_from_slice(&y.to_le_bytes()),
        }
    }
}

impl std::fmt::Display for SampleFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The text is not a [`SampleFormat`] spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("expected 8, 16, 24, 32 or f32")]
pub struct ParseSampleFormatError;

impl FromStr for SampleFormat {
    type Err = ParseSampleFormatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "8" => Ok(SampleFormat::U8),
            "16" => Ok(SampleFormat::I16),
            "24" => Ok(SampleFormat::I24),
            "32" => Ok(SampleFormat::I32),
            "f32" => Ok(SampleFormat::F32),
            _ => Err(ParseSampleFormatError),
        }
    }
}

/// The channels of an encoded WAVE file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Channels {
    /// One channel.
    Mono,
    /// Two channels (the default).
    #[default]
    Stereo,
}

impl Channels {
    /// The number of channels: 1 or 2.
    #[must_use]
    pub const fn count(self) -> u16 {
        match self {
            Channels::Mono => 1,
            Channels::Stereo => 2,
        }
    }
}

/// The size of the canonical RIFF header that [`wav_bytes`] writes.
const WAV_HEADER_BYTES: usize = 44;
/// The size of the RF64 header: the RIFF one plus a 36-byte `ds64` chunk.
const RF64_HEADER_BYTES: usize = WAV_HEADER_BYTES + 36;
/// RF64's placeholder for a size held in the `ds64` chunk.
const RF64_SIZE_IN_DS64: u32 = u32::MAX;

/// An encoded WAVE file: a 44-byte RIFF header, or an RF64 header past 4 GiB, then the samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wav {
    bytes: Vec<u8>,
    header_len: usize,
}

impl Wav {
    /// Encodes `samples` as `format` with `channels` (a missing source channel repeats the last).
    /// Integers are clipped and truncated, not dithered.
    #[must_use]
    pub fn encode(samples: &Interleaved, format: SampleFormat, channels: Channels) -> Wav {
        let (bytes, header_len) = wav_bytes(samples, format, channels);
        Wav { bytes, header_len }
    }

    /// The whole file.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Sample data after the header, including any pad byte.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.bytes[self.header_len..]
    }

    /// The SHA-256 of [`data`](Self::data), as 64 lowercase hex digits.
    #[must_use]
    pub fn data_sha256(&self) -> String {
        crate::util::sha256_hex(self.data())
    }

    /// The whole file, by value.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Writes the file to `path` atomically.
    ///
    /// # Errors
    /// The I/O error when `path` names no file, or writing, syncing or the rename fails.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        write_atomically(path.as_ref(), &self.bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Riff,
    Rf64,
}

impl Container {
    /// RIFF while its 32-bit size, which counts everything after the size field, fits; RF64 beyond.
    fn for_data(data_len: u64) -> Container {
        let riff_size = (WAV_HEADER_BYTES as u64 - 8) + data_len + (data_len & 1);
        if u32::try_from(riff_size).is_ok() { Container::Riff } else { Container::Rf64 }
    }

    fn header_len(self) -> usize {
        match self {
            Container::Riff => WAV_HEADER_BYTES,
            Container::Rf64 => RF64_HEADER_BYTES,
        }
    }
}

/// Header for `frames` frames of `channel_count` channels; RF64 when the data needs it.
fn wav_header(format: SampleFormat, channel_count: u16, sr: u32, frames: u64) -> Vec<u8> {
    let block_align = channel_count * format.bytes() as u16;
    let data_len = frames * u64::from(block_align);
    let pad = data_len & 1;
    let container = Container::for_data(data_len);
    // Everything after the RIFF / RF64 size field.
    let riff_size = (container.header_len() as u64 - 8) + data_len + pad;
    let mut out = Vec::with_capacity(container.header_len());
    match container {
        Container::Riff => {
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(riff_size as u32).to_le_bytes());
            out.extend_from_slice(b"WAVE");
        }
        Container::Rf64 => {
            out.extend_from_slice(b"RF64");
            out.extend_from_slice(&RF64_SIZE_IN_DS64.to_le_bytes());
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(b"ds64");
            out.extend_from_slice(&28u32.to_le_bytes());
            out.extend_from_slice(&riff_size.to_le_bytes());
            out.extend_from_slice(&data_len.to_le_bytes());
            // Frame count, then an empty table of other chunks' 64-bit sizes.
            out.extend_from_slice(&frames.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format.tag().to_le_bytes());
    out.extend_from_slice(&channel_count.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    // Byte rate, saturated; readers go by the block align.
    out.extend_from_slice(&sr.saturating_mul(u32::from(block_align)).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&format.bits().to_le_bytes());
    out.extend_from_slice(b"data");
    let data_size = match container {
        // `data_len` < `riff_size`, which fits.
        Container::Riff => data_len as u32,
        Container::Rf64 => RF64_SIZE_IN_DS64,
    };
    out.extend_from_slice(&data_size.to_le_bytes());
    debug_assert_eq!(out.len(), container.header_len());
    out
}

/// Encodes `r` as WAVE, and returns the header length too.
fn wav_bytes(r: &Interleaved, format: SampleFormat, channels: Channels) -> (Vec<u8>, usize) {
    let channel_count = channels.count();
    let channels = usize::from(channel_count);
    let n = r.n_channels();
    let frames = r.frames();
    let data_len = frames * channels * format.bytes();
    let pad = data_len & 1;
    let mut out = wav_header(format, channel_count, r.sr(), frames as u64);
    let header_len = out.len();
    out.reserve_exact(data_len + pad);
    for frame in r.samples().chunks_exact(n) {
        for c in 0..channels {
            format.push(frame[c.min(n - 1)], &mut out);
        }
    }
    if pad == 1 {
        out.push(0);
    }
    debug_assert_eq!(out.len(), header_len + data_len + pad);
    (out, header_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_formats_clip_and_truncate() {
        let ys = [1.5f32, 1.0, 0.999_969, 0.5, -0.5, -1.0, -1.5, f32::NAN];
        let enc = |f: SampleFormat| {
            let mut out = Vec::new();
            for &y in &ys {
                f.push(y, &mut out);
            }
            out
        };
        // Offset binary (128 is zero), truncated toward zero like the others.
        assert_eq!(enc(SampleFormat::U8), vec![254, 254, 254, 192, 64, 2, 2, 128]);
        let i16s: Vec<i16> = enc(SampleFormat::I16).as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
        assert_eq!(i16s, [32766, 32766, 32766, 16384, -16384, -32766, -32766, 0]);
        let i24s: Vec<i32> = enc(SampleFormat::I24)
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8)
            .collect();
        assert_eq!(i24s, [8_388_599, 8_388_599, 8_388_348, 4_194_304, -4_194_304, -8_388_600, -8_388_600, 0]);
        let i32s: Vec<i32> = enc(SampleFormat::I32).as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        assert_eq!(
            i32s,
            [
                2_147_481_472,
                2_147_481_472,
                2_147_417_088,
                1_073_741_824,
                -1_073_741_824,
                -2_147_481_472,
                -2_147_481_472,
                0
            ]
        );
        let f32s: Vec<u32> = enc(SampleFormat::F32).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        assert_eq!(f32s, ys.map(f32::to_bits));
        let mut out = Vec::new();
        SampleFormat::I16.push(-1.5 / 32768.0, &mut out);
        SampleFormat::U8.push(0.0, &mut out);
        SampleFormat::U8.push(-1.5 / 128.0, &mut out);
        assert_eq!(out, [0xFF, 0xFF, 128, 127]);
    }

    #[test]
    fn wav_bytes_round_trip_with_the_canonical_layout() {
        let mut rng = notebend_testkit::XorShift64::new(7);
        for n_channels in [1usize, 2, 3] {
            let samples: Vec<f32> = (0..301 * n_channels).map(|_| rng.signed() as f32 * 1.2).collect();
            let r = Interleaved::new(44100, n_channels, samples).unwrap();
            for format in [SampleFormat::U8, SampleFormat::I16, SampleFormat::I24, SampleFormat::I32, SampleFormat::F32]
            {
                for layout in [Channels::Mono, Channels::Stereo] {
                    let (wav, header_len) = wav_bytes(&r, format, layout);
                    assert_eq!(header_len, WAV_HEADER_BYTES);
                    let channels = usize::from(layout.count());
                    let data_len = 301 * channels * format.bytes();
                    let pad = data_len & 1;
                    assert_eq!(wav.len(), WAV_HEADER_BYTES + data_len + pad);
                    assert_eq!(u32le(&wav, 4) as usize, 36 + data_len + pad);
                    assert_eq!(u32le(&wav, 40) as usize, data_len);
                    let mut expect = Vec::new();
                    for f in 0..301 {
                        for c in 0..channels {
                            format.push(r.samples()[f * n_channels + c.min(n_channels - 1)], &mut expect);
                        }
                    }
                    assert_eq!(&wav[WAV_HEADER_BYTES..WAV_HEADER_BYTES + data_len], expect.as_slice());
                    if pad == 1 {
                        assert_eq!(wav[wav.len() - 1], 0);
                    }
                    if format == SampleFormat::U8 {
                        continue;
                    }
                    let back = read_wave_bytes(&wav).unwrap();
                    assert_eq!((back.sr(), back.n_channels(), back.frames()), (44100, channels, 301));
                }
            }
        }
    }

    #[test]
    fn data_over_4_gib_gets_an_rf64_header_with_64_bit_sizes() {
        // Stereo 24-bit: 715827876 frames (4294967256 bytes) are the last that fit in RIFF.
        let riff_frames = 715_827_876u64;
        let riff = wav_header(SampleFormat::I24, 2, 48000, riff_frames);
        assert_eq!(&riff[..4], b"RIFF");
        assert_eq!(riff.len(), WAV_HEADER_BYTES);
        assert_eq!(u64::from(u32le(&riff, 4)), 36 + riff_frames * 6);
        assert_eq!(u64::from(u32le(&riff, 40)), riff_frames * 6);

        let frames = riff_frames + 1;
        let data_len = frames * 6;
        assert!(data_len > u64::from(u32::MAX) - 36, "past what a RIFF size can count");
        let rf64 = wav_header(SampleFormat::I24, 2, 48000, frames);
        assert_eq!(rf64.len(), RF64_HEADER_BYTES);
        assert_eq!((&rf64[..4], u32le(&rf64, 4), &rf64[8..16]), (&b"RF64"[..], u32::MAX, &b"WAVEds64"[..]));
        assert_eq!(u32le(&rf64, 16), 28);
        assert_eq!(u64le(&rf64, 20), (RF64_HEADER_BYTES as u64 - 8) + data_len, "RF64 size");
        assert_eq!(u64le(&rf64, 28), data_len, "data size");
        assert_eq!(u64le(&rf64, 36), frames, "sample count");
        assert_eq!(u32le(&rf64, 44), 0, "table length");
        assert_eq!(&rf64[48..72], &riff[12..36], "the same fmt chunk");
        assert_eq!((&rf64[72..76], u32le(&rf64, 76)), (&b"data"[..], u32::MAX));

        // An odd data length past the limit counts its pad byte in the RF64 size.
        let mono_u8 = wav_header(SampleFormat::U8, 1, 8000, u64::from(u32::MAX));
        assert_eq!(u64le(&mono_u8, 20), (RF64_HEADER_BYTES as u64 - 8) + u64::from(u32::MAX) + 1);
    }

    #[test]
    fn rf64_files_are_read_through_their_ds64_sizes() {
        let samples: Vec<f32> = (0..202).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let r = Interleaved::new(22050, 2, samples).unwrap();
        let (riff, _) = wav_bytes(&r, SampleFormat::I16, Channels::Stereo);
        // The same samples behind an RF64 header, followed by a chunk the data size must skip.
        let data_len = 101u64 * 4;
        let mut rf64 = b"RF64\xff\xff\xff\xffWAVEds64\x1c\0\0\0".to_vec();
        for v in [RF64_HEADER_BYTES as u64 - 8 + data_len + 12, data_len, 101] {
            rf64.extend_from_slice(&v.to_le_bytes());
        }
        rf64.extend_from_slice(&[0; 4]);
        rf64.extend_from_slice(&riff[12..36]);
        rf64.extend_from_slice(b"data\xff\xff\xff\xff");
        rf64.extend_from_slice(&riff[WAV_HEADER_BYTES..]);
        rf64.extend_from_slice(b"junk\x04\0\0\0abcd");
        assert_eq!(read_wave_bytes(&rf64).unwrap(), read_wave_bytes(&riff).unwrap());
    }

    #[test]
    fn an_rf64_data_size_past_the_address_space_is_cut_at_the_end_of_the_file() {
        let mut rf64 = b"RF64\xff\xff\xff\xffWAVEds64\x1c\0\0\0".to_vec();
        for v in [u64::MAX, u64::MAX, 1] {
            rf64.extend_from_slice(&v.to_le_bytes());
        }
        rf64.extend_from_slice(&[0; 4]);
        let (riff, _) =
            wav_bytes(&Interleaved::new(8000, 1, vec![0.25; 6]).unwrap(), SampleFormat::I16, Channels::Mono);
        rf64.extend_from_slice(&riff[12..36]);
        rf64.extend_from_slice(b"data\xff\xff\xff\xff");
        rf64.extend_from_slice(&riff[WAV_HEADER_BYTES..]);
        assert_eq!(read_wave_bytes(&rf64).unwrap(), read_wave_bytes(&riff).unwrap());
    }

    #[test]
    fn sample_format_names_round_trip() {
        for f in [SampleFormat::U8, SampleFormat::I16, SampleFormat::I24, SampleFormat::I32, SampleFormat::F32] {
            assert_eq!(f.as_str().parse::<SampleFormat>(), Ok(f));
        }
        assert!("12".parse::<SampleFormat>().is_err());
    }

    #[test]
    fn non_wave_bytes_are_rejected() {
        assert!(read_wave_bytes(b"RIFF\0\0\0\0WAVEjunk").is_err());
        assert_eq!(read_wave_bytes(b"ID3").unwrap_err().to_string(), "not a RIFF/WAVE file");
    }

    #[test]
    fn a_sample_rate_of_0_hz_is_a_bad_format() {
        let (mut wav, _) =
            wav_bytes(&Interleaved::new(8000, 1, vec![0.25; 6]).unwrap(), SampleFormat::I16, Channels::Mono);
        wav[24..28].fill(0);
        assert!(matches!(read_wave_bytes(&wav), Err(NotWave::BadFormat)));
    }

    #[test]
    fn a_byte_rate_past_32_bits_saturates() {
        let sr = u32::MAX / 8 + 1;
        let header = wav_header(SampleFormat::I32, 2, sr, 1);
        assert_eq!((u32le(&header, 24), u32le(&header, 28), u16le(&header, 32)), (sr, u32::MAX, 8));
    }
}
