//! Checks the `callgrind` feature. Under `valgrind --tool=callgrind --instr-atstart=no`, each
//! benchmark should count its routine but not its much larger setup. See `ci/callgrind.sh`.

use std::sync::OnceLock;

use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};

/// Spins in the setup, outside the measured section.
const SETUP: u64 = 10_000_000;
/// Spins in the routine, inside the measured section.
const ROUTINE: u64 = 10_000;

#[inline(never)]
fn spin(n: u64) -> u64 {
    let mut total = 0u64;
    for i in 0..n {
        total = black_box(total.wrapping_add(i));
    }
    total
}

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("callgrind");
    group.bench_function("iter", |b| {
        black_box(spin(black_box(SETUP)));
        b.iter(|| spin(black_box(ROUTINE)));
    });
    group.bench_function("iter_batched", |b| {
        b.iter_batched(
            || spin(black_box(SETUP)),
            |input| spin(black_box(ROUTINE)).wrapping_add(input),
            BatchSize::SmallInput,
        );
    });
    group.bench_function("iter_with_setup_wrapper", |b| {
        b.iter_with_setup_wrapper(|runner| {
            black_box(spin(black_box(SETUP)));
            runner.run(|| spin(black_box(ROUTINE)));
        });
    });
    group.bench_function("lazy", |b| {
        // The first call initializes, as a lazily detected CPU feature would. The unmarked run in
        // test mode makes that call, so the marked run counts only the routine.
        static LAZY: OnceLock<u64> = OnceLock::new();
        b.iter(|| {
            spin(black_box(ROUTINE)).wrapping_add(*LAZY.get_or_init(|| spin(black_box(SETUP))))
        });
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
