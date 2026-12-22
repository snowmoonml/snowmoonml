#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
bench=benchmarks/shakespeare_char/frozen_attention.lua
corpus=build/tiny-shakespeare.txt
library="$PWD/libsnowmoon-flash.so"

archive() {
    set -- ./*.log
    for file in ./*.smattn ./*.sqlite ./*.nsys-rep; do
        if [ -f "$file" ]; then set -- "$@" "$file"; fi
    done
    tar -czf /tmp/char-tiled-attention.tar.gz "$@"
}
trap archive EXIT

sh benchmarks/shakespeare_char/flash_comparison.sh "$runner" build-only > flash-build.log 2>&1 &
compiler=$!
status=0
"$runner" "$bench" capture "$corpus" > frozen-update.log 2>&1 || status=1
cat frozen-update.log
set --
for file in ./*.smattn; do
    if [ -f "$file" ]; then set -- "$@" "$file"; fi
done
"$runner" "$bench" check "$@" > correctness.log 2>&1 || status=1
awk '/^(PASS|.*frozen_attention.lua:|.*attention_reference.lua:)/' correctness.log

wait "$compiler" || { cat flash-build.log; exit 1; }
"$runner" "$bench" operator "$library" > operators.log 2>&1 || status=1
cat operators.log

timing() {
    "$runner" "$bench" timing "$corpus" "$1" "$2" "$3" "$library"
}
for context in 256 512; do
    trial=0
    for backend in eager tiled flash flash tiled eager; do
        trial=$((trial + 1))
        timing "$context" "$backend" 0 > "$context-$trial-$backend.log" 2>&1 || status=1
        cat "$context-$trial-$backend.log"
    done
    for backend in eager tiled; do
        timing "$context" "$backend" 0.2 > "$context-$backend-dropout.log" 2>&1 || status=1
        cat "$context-$backend-dropout.log"
    done
done

for backend in eager tiled; do
    trace="512-$backend-profile"
    if nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o "$trace" "$runner" "$bench" timing "$corpus" 512 "$backend" 0.2 "$library" profile \
        > "$trace.log" 2>&1; then
        nsys export --type=sqlite --output="$trace.sqlite" "$trace.nsys-rep" >> "$trace.log" 2>&1 || status=1
    else
        status=1
    fi
    cat "$trace.log"
done
exit "$status"
