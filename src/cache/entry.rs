//! The binary cache entry: a magic string, the cache format, the payload length and its SHA-256,
//! then the bincode payload.

use super::{CACHE_FORMAT, CacheKey, NOTEBEND_VERSION};
use crate::Analysis;
use crate::util::par;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 15] = b"NOTEBEND-CACHE\0";
const SUM_LEN: usize = 32;

/// The human-readable `meta.json` written next to each entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct EntryMeta {
    pub(super) key: String,
    pub(super) audio_sha256: String,
    pub(super) source_path: String,
    pub(super) notebend_version: String,
    pub(super) cache_format: u32,
    /// When the entry was stored, in whole seconds since the Unix epoch.
    pub(super) created_unix: u64,
    /// Wall-clock seconds the detection took.
    #[serde(rename = "detect_seconds")]
    pub(super) detect_s: f64,
}

impl EntryMeta {
    /// The metadata of the entry for `key`, stored now, of `source_path` detected in `detect_s`
    /// seconds.
    pub(super) fn new(key: &CacheKey, source_path: &Path, detect_s: f64) -> EntryMeta {
        EntryMeta {
            key: key.key.clone(),
            audio_sha256: key.audio_sha256.clone(),
            source_path: source_path.display().to_string(),
            notebend_version: NOTEBEND_VERSION.into(),
            cache_format: CACHE_FORMAT,
            // A clock before 1970 reads as 1970.
            created_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
            detect_s,
        }
    }
}

/// Why a stored entry cannot be read back ([`Error::CorruptEntry`](crate::Error::CorruptEntry)).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EntryError {
    /// The file does not start like a cache entry.
    #[error("not a notebend cache entry")]
    NotAnEntry,
    /// The entry was written by a build with another entry layout.
    #[error("cache format {0}, expected {CACHE_FORMAT}")]
    Format(u32),
    /// The payload is shorter or longer than its header says.
    #[error("truncated entry")]
    Truncated,
    /// The payload does not match its checksum.
    #[error("checksum mismatch")]
    Checksum,
    /// The payload does not decode.
    #[error("deserialize: {0}")]
    Deserialize(String),
}

/// Encodes `data` as an entry image.
pub(super) fn encode_entry(data: &Analysis) -> bincode::Result<Vec<u8>> {
    let payload = bincode::serialize(data)?;
    let mut out = Vec::with_capacity(MAGIC.len() + 4 + 8 + SUM_LEN + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&CACHE_FORMAT.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&payload));
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decodes an entry image, checking its format and checksum.
pub(super) fn parse_entry(bytes: &[u8]) -> std::result::Result<Analysis, EntryError> {
    let rest = bytes.strip_prefix(MAGIC.as_slice()).ok_or(EntryError::NotAnEntry)?;
    let (fmt, rest) = rest.split_first_chunk::<4>().ok_or(EntryError::NotAnEntry)?;
    let fmt = u32::from_le_bytes(*fmt);
    if fmt != CACHE_FORMAT {
        return Err(EntryError::Format(fmt));
    }
    let (len, rest) = rest.split_first_chunk::<8>().ok_or(EntryError::NotAnEntry)?;
    let (sum, payload) = rest.split_first_chunk::<SUM_LEN>().ok_or(EntryError::NotAnEntry)?;
    if u64::try_from(payload.len()).ok() != Some(u64::from_le_bytes(*len)) {
        return Err(EntryError::Truncated);
    }
    let (digest, decoded) = par::join(|| Sha256::digest(payload), || bincode::deserialize::<Analysis>(payload));
    if digest.as_slice() != sum {
        return Err(EntryError::Checksum);
    }
    decoded.map_err(|e| EntryError::Deserialize(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_entry_images_are_rejected_with_their_reason() {
        let data = super::super::tests::probe_entry(&super::super::CacheKey::for_bytes(b"x"));
        let good = encode_entry(&data).unwrap();
        assert_eq!(parse_entry(&good).unwrap(), data);
        let msg = |b: &[u8]| parse_entry(b).unwrap_err().to_string();
        assert_eq!(msg(&good[..20]), "not a notebend cache entry");
        assert_eq!(msg(b"NOTEBEND-CACHE"), "not a notebend cache entry");
        let mut other = good.clone();
        let wrong = (CACHE_FORMAT as u8).wrapping_add(1);
        other[MAGIC.len()] = wrong;
        assert_eq!(msg(&other), format!("cache format {wrong}, expected {CACHE_FORMAT}"));
        assert_eq!(msg(&good[..good.len() - 1]), "truncated entry");
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        assert_eq!(msg(&flipped), "checksum mismatch");
    }
}
