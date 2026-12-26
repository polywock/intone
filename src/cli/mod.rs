//! The `notebend` command line (`cli` feature): [`main`] runs the subcommands through the public
//! API.
//!
//! One module per subcommand, plus `args` (parsing), `edits` and `timeline` (files), `layers` and
//! `request` (render requests), and `error` (failures).

mod args;
mod beats;
mod cache_cmd;
mod detect;
mod edits;
mod error;
mod layers;
mod notes;
mod output;
mod presets;
mod render;
mod request;
mod stream;
mod timeline;

use args::{Cli, Cmd};
use error::{CliError, Exit, Stop};
#[cfg(test)]
pub(crate) use request::{case_request, timeline_file};

use crate::Analysis;
use crate::cache::{Cache, CacheKey, CacheStatus};
use clap::{CommandFactory, Parser};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

/// Runs the `notebend` binary: results to stdout; errors and warnings to stderr (JSON with
/// `--json`).
pub fn main() -> ExitCode {
    ExitCode::from(status())
}

/// [`main`], with the exit status as a number, for a host that isn't a process.
#[must_use]
pub fn status() -> u8 {
    #[cfg(target_family = "wasm")]
    start_in_pwd();
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => return report_parse_error(&e).code(),
    };
    let ctx = Ctx::new(&cli);
    let exit = match run(&ctx, &cli.cmd) {
        Ok(exit) => exit,
        Err(Stop::StdoutClosed) => Exit::Ok,
        Err(Stop::Failed(e)) => {
            e.report(ctx.json);
            e.exit_code()
        }
    };
    exit.code()
}

/// Starts in `$PWD`, as a WebAssembly program starts in `/` whichever folder it's run from.
#[cfg(target_family = "wasm")]
fn start_in_pwd() {
    if let Some(dir) = std::env::var_os("PWD") {
        // Where it can't be entered, a relative path isn't found, which its command reports.
        let _ = std::env::set_current_dir(dir);
    }
}

/// Prints a clap error and returns its exit code; under `--json`, the arguments are re-parsed
/// leniently to find the flag.
fn report_parse_error(e: &clap::Error) -> Exit {
    use clap::error::ErrorKind;
    if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) {
        let _ = e.print();
        return Exit::Ok;
    }
    if json_requested() {
        CliError::usage(e.to_string().trim()).report(true);
    } else {
        let _ = e.print();
    }
    Exit::Usage
}

fn json_requested() -> bool {
    Cli::command()
        .ignore_errors(true)
        .try_get_matches_from(std::env::args_os())
        .is_ok_and(|m| m.get_one::<bool>("json").copied().unwrap_or(false))
}

struct Ctx {
    json: bool,
    no_cache: bool,
    cache: Cache,
}

impl Ctx {
    fn new(cli: &Cli) -> Ctx {
        let root = cli.cache_dir.clone().unwrap_or_else(Cache::default_root);
        let json = cli.json;
        let cache = Cache::new(root)
            .with_lock_timeout(Duration::from_secs(cli.lock_timeout))
            .with_corrupt_entry_notice(move |e| warn_corrupt_entry(e, json));
        Ctx { json: cli.json, no_cache: cli.no_cache, cache }
    }
}

/// Warns that a corrupt cache entry is being replaced (as JSON under `--json`).
fn warn_corrupt_entry(e: &crate::Error, json: bool) {
    error::warn(e, "detecting again and replacing the entry", json);
}

/// Runs one command; all exit 0 on success except `cache path --check` without an entry.
fn run(ctx: &Ctx, cmd: &Cmd) -> Result<Exit, Stop> {
    match cmd {
        Cmd::Detect { audio, force } => detect::run(ctx, audio, *force).map(|()| Exit::Ok),
        Cmd::Notes { audio, index } => notes::run(ctx, audio, *index).map(|()| Exit::Ok),
        Cmd::Beats { audio } => beats::run(ctx, audio).map(|()| Exit::Ok),
        Cmd::Render(args) => render::run(ctx, args).map(|()| Exit::Ok),
        Cmd::Stream(args) => stream::run(ctx, args).map(|()| Exit::Ok),
        Cmd::Cache { cmd } => cache_cmd::run(ctx, cmd),
    }
}

/// How a lookup was served: by the cache, or detected without it (`--no-cache`).
#[derive(Clone, Copy, Debug)]
enum Served {
    Cache(CacheStatus),
    Bypass,
}

impl Served {
    /// Report name: the cache status, or `bypass`.
    fn as_str(self) -> &'static str {
        match self {
            Served::Cache(s) => s.as_str(),
            Served::Bypass => "bypass",
        }
    }
}

/// Whether a lookup may use the cached detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reuse {
    Cached,
    /// Drop the cached entry and detect again (`detect --force`).
    Redetect,
}

/// A detection looked up through the cache.
struct Lookup {
    entry: Analysis,
    status: Served,
    key: CacheKey,
    /// Wall-clock seconds, including any detection.
    elapsed_s: f64,
}

/// The detection of `audio`, from the cache (stored on a miss) or detected directly under
/// `--no-cache`.
fn lookup(ctx: &Ctx, audio: &Path, reuse: Reuse) -> Result<Lookup, Stop> {
    let t = Instant::now();
    let key = CacheKey::for_file(audio)?;
    let (entry, status) = if ctx.no_cache {
        (crate::detect_file(audio)?, Served::Bypass)
    } else {
        if reuse == Reuse::Redetect {
            ctx.cache.clear_entry(&key)?;
        }
        let quiet = ctx.json;
        let (entry, status) = ctx.cache.get_or_create(
            &key,
            audio,
            || crate::detect_file(audio),
            || {
                if !quiet {
                    eprintln!("notebend: waiting for detection in another process ...");
                }
            },
        )?;
        (entry, Served::Cache(status))
    };
    Ok(Lookup { entry, status, key, elapsed_s: t.elapsed().as_secs_f64() })
}
