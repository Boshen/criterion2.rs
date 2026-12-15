#!/bin/bash
# Checks that the `callgrind` feature limits callgrind to the measured routine.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

bench=$(cargo build --release --bench callgrind --features callgrind --message-format=json |
    jq -r 'select(.reason == "compiler-artifact" and .target.kind == ["bench"]) | .executable')

# Prints the instructions callgrind collected while running the arguments.
collected() {
    valgrind --tool=callgrind --callgrind-out-file=/dev/null "$@" 2>&1 >/dev/null |
        sed -n 's/^==[0-9]*== Collected : \([0-9][0-9]*\)$/\1/p'
}

for name in iter iter_batched iter_with_setup_wrapper lazy; do
    whole=$(collected "$bench" --test --exact "callgrind/$name")
    measured=$(collected --instr-atstart=no "$bench" --test --exact "callgrind/$name")
    echo "callgrind/$name: $measured instructions measured, $whole in the whole process"
    # The routine spins 10,000 times and the setup, or the lazy initialization, 10,000,000 times.
    if ! ((measured > 10000 && measured < 1000000 && whole > 10000000)); then
        echo "callgrind/$name wasn't limited to its routine" >&2
        exit 1
    fi
done
