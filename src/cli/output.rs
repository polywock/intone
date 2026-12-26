//! JSON output on stdout and the timings every report carries.

use super::{CliError, Stop};
use serde::Serialize;
use std::fmt::Display;
use std::io::Write;

/// `doc` as pretty-printed JSON.
pub(super) fn json_text<T: Serialize + ?Sized>(doc: &T) -> Result<String, CliError> {
    serde_json::to_string_pretty(doc).map_err(|e| CliError::internal(format!("cannot serialize JSON: {e}")))
}

/// Prints `doc` to stdout as pretty-printed JSON.
pub(super) fn print_json<T: Serialize + ?Sized>(doc: &T) -> Result<(), Stop> {
    print_line(json_text(doc)?)
}

/// Prints `line` to stdout; a closed stdout is [`Stop::StdoutClosed`].
pub(super) fn print_line(line: impl Display) -> Result<(), Stop> {
    write_line(&mut std::io::stdout().lock(), line)
}

fn write_line(out: &mut impl Write, line: impl Display) -> Result<(), Stop> {
    writeln!(out, "{line}").and_then(|()| out.flush()).map_err(|e| Stop::stdout(&e))
}

/// Wall-clock seconds spent by a command.
#[derive(Clone, Copy, Debug, Serialize)]
#[expect(clippy::struct_field_names, reason = "the `_s` unit suffix names serialized keys")]
pub(super) struct Timings {
    pub(super) detect_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) render_s: Option<f64>,
    pub(super) total_s: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, ErrorKind};

    /// A pipe whose reader has gone.
    struct ClosedPipe;
    impl Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn lines_end_with_a_newline_and_a_closed_pipe_stops_quietly() {
        let mut out = Vec::new();
        write_line(&mut out, format_args!("{} notes", 3)).unwrap();
        assert_eq!(out, b"3 notes\n");
        assert_eq!(write_line(&mut ClosedPipe, "x"), Err(Stop::StdoutClosed));
    }
}
