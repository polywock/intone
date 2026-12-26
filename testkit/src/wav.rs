//! RIFF/WAVE reading and writing, independent of Notebend's codec: integer PCM (8 to 32 bit) and
//! IEEE float, plain or extensible.

use std::path::Path;

/// Decoded audio: interleaved samples in `[-1, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    /// Sample rate in Hz.
    pub sr: u32,
    /// Number of interleaved channels.
    pub channels: u16,
    /// Interleaved samples, `frames() * channels` of them.
    pub data: Vec<f32>,
}

impl Audio {
    /// Interleaved channels, reading none as one.
    fn width(&self) -> usize {
        usize::from(self.channels.max(1))
    }

    /// The number of sample frames.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.data.len() / self.width()
    }

    /// The length in seconds.
    #[must_use]
    pub fn duration_s(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sr)
    }

    /// Channel `c`, deinterleaved.
    #[must_use]
    pub fn channel(&self, c: usize) -> Vec<f32> {
        self.data.iter().skip(c).step_by(self.width()).copied().collect()
    }

    /// The average of all channels.
    #[must_use]
    pub fn mono(&self) -> Vec<f32> {
        let n = self.width();
        if n == 1 {
            return self.data.clone();
        }
        let inv = 1.0 / n as f32;
        self.data.chunks_exact(n).map(|f| f.iter().fold(0.0f32, |a, &x| a + x) * inv).collect()
    }
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// The format tag whose real tag is in the sub-format GUID.
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// The format of a WAVE file's `data` chunk, from its `fmt ` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// The format tag (1 integer PCM, 3 IEEE float), resolved through `WAVE_FORMAT_EXTENSIBLE`.
    pub tag: u16,
    /// Interleaved channels.
    pub channels: u16,
    /// Sample rate in Hz.
    pub sr: u32,
    /// Bits per sample.
    pub bits: u16,
}

impl Format {
    /// The `fmt ` chunk of `size` bytes whose body starts at `b[body]`.
    fn parse(b: &[u8], body: usize, size: usize) -> Result<Format, String> {
        if size < 16 || body + 16 > b.len() {
            return Err("short fmt chunk".into());
        }
        let mut tag = u16_at(b, body);
        let channels = u16_at(b, body + 2);
        let sr = u32_at(b, body + 4);
        let bits = u16_at(b, body + 14);
        if tag == WAVE_FORMAT_EXTENSIBLE {
            if size < 40 || body + 26 > b.len() {
                return Err("short WAVE_FORMAT_EXTENSIBLE fmt chunk".into());
            }
            // The first two bytes of the sub-format GUID are the format tag.
            tag = u16_at(b, body + 24);
        }
        Ok(Format { tag, channels, sr, bits })
    }

    /// The number of sample frames in `data`, a data chunk of this format.
    #[must_use]
    pub fn frames(&self, data: &[u8]) -> usize {
        data.len() / (usize::from(self.channels) * usize::from(self.bits / 8)).max(1)
    }
}

/// The format and the raw bytes of the `data` chunk of a WAVE file held in memory.
///
/// # Errors
/// When `b` is not RIFF/WAVE, its `fmt ` chunk is unreadable, absent before `data`, or has zero
/// channels, or there is no `data` chunk.
pub fn data_chunk(b: &[u8]) -> Result<(Format, &[u8]), String> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut pos = 12;
    let mut fmt: Option<Format> = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let size = u32_at(b, pos + 4) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size).min(b.len());
        if id == b"fmt " {
            fmt = Some(Format::parse(b, body, size)?);
        } else if id == b"data" {
            let fmt = fmt.ok_or("data chunk before fmt chunk")?;
            if fmt.channels == 0 {
                return Err("zero channels".into());
            }
            return Ok((fmt, &b[body..end]));
        }
        // Chunks are padded to an even size.
        pos = body.saturating_add(size).saturating_add(size & 1);
    }
    Err("no data chunk".into())
}

/// Decodes a WAVE file held in memory.
///
/// # Errors
/// As [`data_chunk`], or when the sample format is unsupported.
pub fn decode(b: &[u8]) -> Result<Audio, String> {
    let (fmt, raw) = data_chunk(b)?;
    let data = samples(raw, fmt.tag, fmt.bits)?;
    Ok(Audio { sr: fmt.sr, channels: fmt.channels, data })
}

/// The samples of a data chunk in format `tag` with `bits` per sample.
fn samples(raw: &[u8], tag: u16, bits: u16) -> Result<Vec<f32>, String> {
    Ok(match (tag, bits) {
        (1, 8) => raw.iter().map(|&x| (f32::from(x) - 128.0) / 128.0).collect(),
        (1, 16) => {
            raw.as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0).collect()
        }
        (1, 24) => raw
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0)
            .collect(),
        (1, 32) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| (f64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])) / 2_147_483_648.0) as f32)
            .collect(),
        (3, 32) => raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        (3, 64) => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
            .collect(),
        _ => return Err(format!("unsupported WAVE format tag {tag} with {bits} bits")),
    })
}

/// Reads and decodes the WAVE file at `path`.
///
/// # Errors
/// When it can't be read or decoded ([`decode`]), naming `path`.
pub fn read(path: &Path) -> Result<Audio, String> {
    decode(&crate::fsx::read(path)?).map_err(crate::fsx::at(path))
}

/// `a` as a 32-bit float WAVE file.
#[must_use]
pub fn encode_f32(a: &Audio) -> Vec<u8> {
    let data_len = a.data.len() * 4;
    let mut b = Vec::with_capacity(44 + data_len);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&a.channels.to_le_bytes());
    b.extend_from_slice(&a.sr.to_le_bytes());
    b.extend_from_slice(&(a.sr * u32::from(a.channels) * 4).to_le_bytes());
    b.extend_from_slice(&(a.channels * 4).to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data_len as u32).to_le_bytes());
    for x in &a.data {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_round_trips_and_deinterleaves() {
        let a = Audio { sr: 22050, channels: 2, data: vec![0.0, 0.5, -0.25, 0.75, -1.0, 0.125] };
        assert_eq!(decode(&encode_f32(&a)).unwrap(), a);
        assert_eq!((a.frames(), a.channel(1)), (3, vec![0.5, 0.75, 0.125]));
        assert_eq!(a.mono(), vec![0.25, 0.25, -0.4375]);
        // No channels read as one.
        let none = Audio { channels: 0, ..a.clone() };
        assert_eq!((none.frames(), none.channel(0), none.mono()), (6, a.data.clone(), a.data.clone()));
        let bytes = encode_f32(&a);
        let (fmt, data) = data_chunk(&bytes).unwrap();
        assert_eq!(fmt.frames(data), 3);
    }

    #[test]
    fn integer_pcm_is_scaled_to_unit_range() {
        // 16-bit stereo, one frame: -32768 and 16384.
        let mut b = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        for v in [16u32.to_le_bytes().to_vec(), 1u16.to_le_bytes().to_vec(), 2u16.to_le_bytes().to_vec()] {
            b.extend(v);
        }
        b.extend(8000u32.to_le_bytes());
        b.extend(32000u32.to_le_bytes());
        b.extend(4u16.to_le_bytes());
        b.extend(16u16.to_le_bytes());
        b.extend(b"data");
        b.extend(4u32.to_le_bytes());
        b.extend((-32768i16).to_le_bytes());
        b.extend(16384i16.to_le_bytes());
        let a = decode(&b).unwrap();
        assert_eq!((a.sr, a.channels, a.data), (8000, 2, vec![-1.0, 0.5]));
    }

    #[test]
    fn rejects_non_wave() {
        assert!(decode(b"RIFX0000WAVE").is_err());
        assert!(decode(b"").is_err());
    }
}
