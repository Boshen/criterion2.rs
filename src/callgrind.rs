//! Marks the measured section with Valgrind client requests.
//!
//! With the `callgrind` feature, every timing loop issues callgrind's `START_INSTRUMENTATION`
//! request right after its measurement starts, and `STOP_INSTRUMENTATION` right before it ends.
//! Natively, a request is a handful of instructions that change nothing. An instruction counter
//! that understands the requests, such as `valgrind --tool=callgrind --instr-atstart=no`, then
//! counts only the benchmarked routine, without the setup around it.
//!
//! In test mode, each benchmark first runs once without marks. One-time work inside the routine,
//! such as lazy initialization or CPU feature detection, then happens before the marked run, so
//! the marked run counts the routine as every later iteration runs it.

#[cfg(feature = "callgrind")]
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether timing loops mark their measured sections. Off while [`unmarked`] runs.
#[cfg(feature = "callgrind")]
static MARKING: AtomicBool = AtomicBool::new(true);

/// Starts counting, right after the measurement starts.
#[inline(always)]
pub(crate) fn start_instrumentation() {
    #[cfg(feature = "callgrind")]
    if MARKING.load(Ordering::Relaxed) {
        client_request(START_INSTRUMENTATION);
    }
}

/// Stops counting, right before the measurement ends.
#[inline(always)]
pub(crate) fn stop_instrumentation() {
    #[cfg(feature = "callgrind")]
    if MARKING.load(Ordering::Relaxed) {
        client_request(STOP_INSTRUMENTATION);
    }
}

/// Runs `f` without marking its measured sections.
#[cfg(feature = "callgrind")]
pub(crate) fn unmarked<R>(f: impl FnOnce() -> R) -> R {
    MARKING.store(false, Ordering::Relaxed);
    let result = f();
    MARKING.store(true, Ordering::Relaxed);
    result
}

/// `CALLGRIND_START_INSTRUMENTATION` in Valgrind's `callgrind.h`.
#[cfg(feature = "callgrind")]
const START_INSTRUMENTATION: usize = 0x4354_0004;

/// `CALLGRIND_STOP_INSTRUMENTATION` in Valgrind's `callgrind.h`.
#[cfg(feature = "callgrind")]
const STOP_INSTRUMENTATION: usize = 0x4354_0005;

/// Issues a client request the way `valgrind.h` does on x86-64.
#[cfg(all(feature = "callgrind", target_arch = "x86_64"))]
#[inline(always)]
fn client_request(request: usize) {
    let args: [usize; 6] = [request, 0, 0, 0, 0, 0];
    // SAFETY: The four rotations add up to 128 bits, so they leave `rdi` as it was, and
    // `xchg rbx, rbx` does nothing. Valgrind reads the request from `args` and writes its
    // result to `rdx`, which is declared as an output.
    unsafe {
        std::arch::asm!(
            "rol rdi, 3",
            "rol rdi, 13",
            "rol rdi, 61",
            "rol rdi, 51",
            "xchg rbx, rbx",
            in("rax") args.as_ptr(),
            inout("rdx") 0usize => _,
            options(nostack),
        );
    }
}

/// Issues a client request the way `valgrind.h` does on Arm64.
#[cfg(all(feature = "callgrind", target_arch = "aarch64"))]
#[inline(always)]
fn client_request(request: usize) {
    let args: [usize; 6] = [request, 0, 0, 0, 0, 0];
    // SAFETY: The four rotations add up to 128 bits, so they leave `x12` as it was, and
    // `orr x10, x10, x10` does nothing. Valgrind reads the request from `args` and writes its
    // result to `x3`, which is declared as an output.
    unsafe {
        std::arch::asm!(
            "ror x12, x12, #3",
            "ror x12, x12, #13",
            "ror x12, x12, #51",
            "ror x12, x12, #61",
            "orr x10, x10, x10",
            in("x4") args.as_ptr(),
            inout("x3") 0usize => _,
            options(nostack),
        );
    }
}

/// Valgrind client requests aren't defined for other architectures.
#[cfg(all(feature = "callgrind", not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline(always)]
fn client_request(_request: usize) {}
