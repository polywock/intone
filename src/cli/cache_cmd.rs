//! `cache path` and `cache clear`.

use super::args::CacheCmd;
use super::output::{print_json, print_line};
use super::{Ctx, Exit, Stop};
use crate::cache::CacheKey;
use serde::Serialize;

/// The `--json` report of `cache path`: the cache root, or one input's entry.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum CachePathReport {
    Root { command: &'static str, root: String },
    Entry { command: &'static str, entry_dir: String, key: String, ready: bool },
}

/// The `--json` report of `cache clear`.
#[derive(Debug, Serialize)]
struct CacheClearReport {
    command: &'static str,
    removed: usize,
}

/// Runs a `cache` subcommand; `cache path --check` exits [`Exit::NotCached`] without an entry.
pub(super) fn run(ctx: &Ctx, cmd: &CacheCmd) -> Result<Exit, Stop> {
    match cmd {
        CacheCmd::Path { audio: None, .. } => {
            let root = ctx.cache.root().display().to_string();
            if ctx.json {
                print_json(&CachePathReport::Root { command: "cache path", root })?;
            } else {
                print_line(root)?;
            }
            Ok(Exit::Ok)
        }
        CacheCmd::Path { audio: Some(audio), check } => {
            let key = CacheKey::for_file(audio)?;
            let entry_dir = ctx.cache.entry_dir(&key).display().to_string();
            let ready = ctx.cache.is_ready(&key);
            if ctx.json {
                print_json(&CachePathReport::Entry {
                    command: "cache path",
                    entry_dir,
                    key: key.as_str().to_string(),
                    ready,
                })?;
            } else {
                print_line(entry_dir)?;
                eprintln!("{}", if ready { "ready" } else { "not cached" });
            }
            Ok(if *check && !ready { Exit::NotCached } else { Exit::Ok })
        }
        CacheCmd::Clear { audio } => {
            let removed = match audio {
                Some(a) => usize::from(ctx.cache.clear_entry(&CacheKey::for_file(a)?)?),
                None => ctx.cache.clear_all()?,
            };
            if ctx.json {
                print_json(&CacheClearReport { command: "cache clear", removed })?;
            } else {
                print_line(format_args!("removed {removed} entr{}", if removed == 1 { "y" } else { "ies" }))?;
            }
            Ok(Exit::Ok)
        }
    }
}
