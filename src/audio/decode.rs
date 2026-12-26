//! Decodes non-WAVE input (MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis, AIFF, and WAVE encodings the
//! WAVE reader does not take) with Symphonia.

use super::Interleaved;
use super::mp4;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use symphonia::core::codecs::audio::AudioCodecId;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::{CODEC_ID_AAC, CODEC_ID_MP3};
use symphonia::core::errors::Error as DecodeError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

/// MPEG Layer III decoder delay, in frames. Symphonia removes it when a LAME header records it;
/// otherwise [`decode`] removes it (as Core Audio does) and pads the end to whole MPEG frames.
const MP3_DECODER_DELAY: usize = 529;

/// Decodes `path` (contents `bytes`) to 32-bit float samples: the default track, gapless where the
/// file records it (see [`mp4`] for AAC). Corrupt packets are skipped; a change of sample rate or
/// channel count is an error.
pub(super) fn decode(path: &Path, bytes: Vec<u8>) -> Result<Interleaved, String> {
    let bytes: Arc<[u8]> = bytes.into();
    let mut track = decode_track(path, &bytes)?;
    trim_delay_and_padding(&mut track, &bytes);
    let DecodedTrack { sr, n_channels, samples, .. } = track;
    Interleaved::new(sr, n_channels, samples).ok_or_else(|| "the decoded samples are not whole frames".into())
}

/// The default audio track as Symphonia decodes it.
struct DecodedTrack {
    sr: u32,
    n_channels: usize,
    samples: Vec<f32>,
    codec: AudioCodecId,
    delay_trimmed: bool,
}

fn decode_track(path: &Path, bytes: &Arc<[u8]>) -> Result<DecodedTrack, String> {
    let source = MediaSourceStream::new(Box::new(Cursor::new(Arc::clone(bytes))), MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, source, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("not an audio file this build decodes ({e})"))?;
    let track = format.default_track(TrackType::Audio).ok_or("no audio track")?;
    let track_id = track.id;
    let delay_trimmed = track.delay.is_some();
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or("the audio track has no audio codec")?;
    let codec = params.codec;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| format!("unsupported codec ({e})"))?;

    let mut samples: Vec<f32> = Vec::new();
    let mut packet_samples: Vec<f32> = Vec::new();
    let mut layout: Option<(u32, usize)> = None;
    while let Some(packet) = format.next_packet().map_err(|e| format!("read: {e}"))? {
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(DecodeError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("decode: {e}")),
        };
        let spec = (decoded.spec().rate(), decoded.spec().channels().count());
        if *layout.get_or_insert(spec) != spec {
            return Err("the stream changes its sample rate or channel count".into());
        }
        decoded.copy_to_vec_interleaved(&mut packet_samples);
        samples.extend_from_slice(&packet_samples);
    }
    let (sr, n_channels) = layout.filter(|&(sr, n_channels)| sr > 0 && n_channels > 0).ok_or("no audio decoded")?;
    Ok(DecodedTrack { sr, n_channels, samples, codec, delay_trimmed })
}

/// Trims the MP3 decoder delay that no header records, and the MP4 encoder delay and padding for
/// AAC.
fn trim_delay_and_padding(track: &mut DecodedTrack, bytes: &[u8]) {
    let n_channels = track.n_channels;
    let samples = &mut track.samples;
    if track.codec == CODEC_ID_MP3 && !track.delay_trimmed {
        let delay = (MP3_DECODER_DELAY * n_channels).min(samples.len());
        samples.drain(..delay);
        samples.resize(samples.len() + delay, 0.0);
    }
    if track.codec == CODEC_ID_AAC
        && let Some(trim) = mp4::gapless_trim(bytes, track.sr)
    {
        let frame =
            |f: u64| usize::try_from(f).map_or(samples.len(), |f| f.saturating_mul(n_channels).min(samples.len()));
        let (start, end) = (frame(trim.skip), frame(trim.skip.saturating_add(trim.keep)));
        samples.truncate(end);
        samples.drain(..start);
    }
}
