//! Isolate the counting allocator from every other test binary. The callback must
//! neither allocate nor free, including on the first block and during automation.

use notebend::live::{Processor, Settings};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f32::consts::TAU;

thread_local! {
    static HEAP_OPS: Cell<usize> = const { Cell::new(0) };
}

struct CountHeap;

fn count() {
    let _ = HEAP_OPS.try_with(|n| n.set(n.get().wrapping_add(1)));
}

// SAFETY: Requests are passed unchanged to the system allocator. The counter uses
// constant-initialized thread-local storage and never allocates.
unsafe impl GlobalAlloc for CountHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: The caller supplies a valid allocation layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count();
        // SAFETY: ptr came from System with the same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountHeap = CountHeap;

#[test]
fn callback_and_parameter_changes_never_touch_the_heap() {
    let mut settings = Settings {
        preserve_vibrato: 80.0,
        humanize: 35.0,
        flex_tune: 10.0,
        retune_confidence: 100.0,
        ..Settings::default()
    };
    let mut live = Processor::new(48000, 1, settings).unwrap();
    let key = "F:minor".parse().unwrap();
    let mut block = [0.0; 128];
    HEAP_OPS.set(0);
    for k in 0..800 {
        for (j, x) in block.iter_mut().enumerate() {
            *x = 0.3 * (TAU * 227.0 * (k * 128 + j) as f32 / 48000.0).sin();
        }
        if k == 400 {
            settings.set_key(key);
            settings.retune_ms = 0.0;
            settings.ensemble = 95.0;
            settings.transpose_cents = 400.0;
            live.set_settings(settings).unwrap();
        }
        live.process(&mut block).unwrap();
        std::hint::black_box(&block);
    }
    live.reset();
    assert_eq!(HEAP_OPS.get(), 0);
}
