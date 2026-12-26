//! File reads and writes whose errors name the file: `<path>: <cause>`.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fmt::Display;
use std::path::Path;

/// `<path>: <cause>`: the error of the functions here, also for `map_err` on other operations on
/// `path`.
pub fn at<E: Display>(path: &Path) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

/// The bytes of the file at `path`.
///
/// # Errors
/// When it can't be read, as `<path>: <cause>`.
pub fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(at(path))
}

/// The text of the file at `path`.
///
/// # Errors
/// When it can't be read or is not UTF-8.
pub fn read_to_string(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(at(path))
}

/// The file at `path`, parsed as JSON.
///
/// # Errors
/// When it can't be read or parsed as a `T`.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    serde_json::from_slice(&read(path)?).map_err(at(path))
}

/// Writes `bytes` to the file at `path`.
///
/// # Errors
/// When it can't be written.
pub fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(at(path))
}

/// Writes `v` to the file at `path` as pretty-printed JSON, with a final newline.
///
/// # Errors
/// When it can't be written.
///
/// # Panics
/// When `v` doesn't serialize.
pub fn write_json(path: &Path, v: &impl Serialize) -> Result<(), String> {
    write(path, to_json(v))
}

/// `v` as pretty-printed JSON, with a final newline.
///
/// # Panics
/// When `v` doesn't serialize (a map with non-string keys, a failing `Serialize`).
pub fn to_json(v: &impl Serialize) -> String {
    serde_json::to_string_pretty(v).expect("a value serializes as JSON") + "\n"
}

/// Creates the directory `path` and its parents.
///
/// # Errors
/// When one can't be created.
pub fn create_dir_all(path: &Path) -> Result<(), String> {
    std::fs::create_dir_all(path).map_err(at(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_name_the_file() {
        let dir = crate::ScratchDir::new("fsx");
        let p = dir.join("a.json");
        write_json(&p, &serde_json::json!({"x": 1})).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "{\n  \"x\": 1\n}\n");
        assert_eq!(read_json::<serde_json::Value>(&p).unwrap()["x"], 1);
        let missing = dir.join("b.json");
        let e = read_json::<serde_json::Value>(&missing).unwrap_err();
        assert!(e.starts_with(&format!("{}: ", missing.display())), "{e}");
        write(&p, "{").unwrap();
        assert!(read_json::<serde_json::Value>(&p).unwrap_err().starts_with(&format!("{}: EOF", p.display())));
    }
}
