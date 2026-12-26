//! Fork-join parallelism on scoped threads: results in a fixed order; panics re-raised on the
//! caller.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{Scope, ScopedJoinHandle};

/// Worker threads get the 8 MiB stack of a main thread rather than the 2 MiB of a spawned one.
const WORKER_STACK: usize = 8 << 20;

/// Threads to use: `NOTEBEND_THREADS` if positive, else [`std::thread::available_parallelism`],
/// capped on macOS at the performance cores (efficiency cores would hold up each join).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| parse_threads(std::env::var("NOTEBEND_THREADS").ok().as_deref()).unwrap_or_else(default_threads))
}

fn parse_threads(v: Option<&str>) -> Option<usize> {
    v.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0)
}

fn default_threads() -> usize {
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    performance_cores().map_or(available, |p| p.min(available)).max(1)
}

/// Performance cores (`hw.perflevel0.logicalcpu`), if reported.
#[cfg(target_os = "macos")]
fn performance_cores() -> Option<usize> {
    let mut value: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: the name is a NUL-terminated C string; `value` / `len` describe a writable buffer of
    // `len` bytes; no new value is set (null pointer, length 0).
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.perflevel0.logicalcpu".as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len != std::mem::size_of::<libc::c_int>() {
        return None;
    }
    usize::try_from(value).ok().filter(|&n| n > 0)
}

/// Elsewhere every core counts.
#[cfg(not(target_os = "macos"))]
fn performance_cores() -> Option<usize> {
    None
}

/// Spawns `f` on a named worker thread of `scope` with [`WORKER_STACK`].
fn spawn_worker<'scope, T: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    f: impl FnOnce() -> T + Send + 'scope,
) -> std::io::Result<ScopedJoinHandle<'scope, T>> {
    std::thread::Builder::new().name("notebend-worker".into()).stack_size(WORKER_STACK).spawn_scoped(scope, f)
}

/// Runs `a` on a worker thread and `b` here; in turn if one thread is allowed or none can spawn.
pub(crate) fn join<A: Send, B>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B) -> (A, B) {
    if threads() <= 1 {
        let ra = a();
        return (ra, b());
    }
    // `a` sits behind a lock so `run_a` is `Copy` and can still run here after a failed spawn.
    let task = std::sync::Mutex::new(Some(a));
    let run_a = || {
        let a = task.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take().expect("`a` runs once");
        a()
    };
    std::thread::scope(|scope| {
        if let Ok(handle) = spawn_worker(scope, run_a) {
            let rb = catch_unwind(AssertUnwindSafe(b));
            match (handle.join(), rb) {
                (Ok(ra), Ok(rb)) => (ra, rb),
                (Err(p), _) | (_, Err(p)) => resume_unwind(p),
            }
        } else {
            let ra = run_a();
            (ra, b())
        }
    })
}

/// `f(0), f(1), ..., f(n - 1)`, computed in parallel and returned in index order.
pub(crate) fn map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    map_with(n, || (), |(), i| f(i))
}

/// [`map`] with per-thread scratch state from `init`.
pub(crate) fn map_with<S, R: Send>(
    n: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize) -> R + Sync,
) -> Vec<R> {
    let workers = threads().min(n);
    if workers <= 1 {
        if n == 0 {
            return Vec::new();
        }
        let mut scratch = init();
        return (0..n).map(|i| f(&mut scratch, i)).collect();
    }
    // Each thread takes the next index until none is left, and returns what it computed.
    let next = AtomicUsize::new(0);
    let work = || {
        let mut scratch = init();
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return done;
            }
            done.push((i, f(&mut scratch, i)));
        }
    };
    let finished = std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers).filter_map(|_| spawn_worker(scope, work).ok()).collect();
        let mut finished = vec![catch_unwind(AssertUnwindSafe(work))];
        finished.extend(handles.into_iter().map(std::thread::ScopedJoinHandle::join));
        finished
    });
    in_index_order(n, finished)
}

/// The results of every thread, by index; the first thread's panic is raised again.
fn in_index_order<R>(n: usize, finished: Vec<std::thread::Result<Vec<(usize, R)>>>) -> Vec<R> {
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let mut panic: Option<Box<dyn Any + Send>> = None;
    for r in finished {
        match r {
            Ok(done) => {
                for (i, v) in done {
                    slots[i] = Some(v);
                }
            }
            Err(p) => {
                panic.get_or_insert(p);
            }
        }
    }
    if let Some(p) = panic {
        resume_unwind(p);
    }
    slots.into_iter().map(|v| v.expect("every unit ran")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_thread_count() {
        assert_eq!(parse_threads(None), None);
        assert_eq!(parse_threads(Some("")), None);
        assert_eq!(parse_threads(Some("0")), None);
        assert_eq!(parse_threads(Some("-2")), None);
        assert_eq!(parse_threads(Some("four")), None);
        assert_eq!(parse_threads(Some("1")), Some(1));
        assert_eq!(parse_threads(Some(" 12 ")), Some(12));
        assert!(default_threads() >= 1);
    }

    #[test]
    fn results_come_back_in_index_order() {
        let v = map_with(1000, Vec::<usize>::new, |seen, i| {
            seen.push(i);
            i * 3
        });
        assert_eq!(v, (0..1000).map(|i| i * 3).collect::<Vec<_>>());
        assert!(map(0, |i| i).is_empty());
        assert_eq!(map(1, |i| i + 7), vec![7]);
        assert_eq!(join(|| 2 + 3, || "b"), (5, "b"));
    }

    #[test]
    fn a_unit_panic_reaches_the_caller() {
        let r = std::panic::catch_unwind(|| map(64, |i| if i == 40 { panic!("unit 40") } else { i }));
        let p = r.unwrap_err();
        assert_eq!(p.downcast_ref::<&str>(), Some(&"unit 40"));
    }
}
