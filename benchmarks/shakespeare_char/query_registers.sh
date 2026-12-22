#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
bench=benchmarks/shakespeare_char/frozen_attention.lua
corpus=build/tiny-shakespeare.txt
candidate=benchmarks.shakespeare_char.query_registers

archive() {
    set -- ./*.log
    for file in ./*.sqlite ./*.nsys-rep; do
        if [ -f "$file" ]; then set -- "$@" "$file"; fi
    done
    tar -czf /tmp/char-tiled-attention.tar.gz "$@"
}
trap archive EXIT

tar -xzf /tmp/char-attention-fixtures.tar.gz ./layer-1.smattn ./layer-6.smattn
run() {
    variant=$1
    shift
    if [ "$variant" = loop ]; then
        "$runner" -l "$candidate" "$bench" "$@"
    else
        "$runner" "$bench" "$@"
    fi
}
for variant in baseline loop; do
    SNOWMOON_ATTENTION_CHECK_OUTPUT="$variant.bin" run "$variant" check ./*.smattn > "$variant-check.log" 2>&1 ||
        { cat "$variant-check.log"; exit 1; }
    tail -1 "$variant-check.log"
done
cmp baseline.bin loop.bin
echo 'PASS byte-identical attention outputs and gradients across both variants'

for context in 512 256; do
    i=0
    for variant in baseline loop loop baseline; do
        i=$((i + 1))
        run "$variant" timing "$corpus" "$context" tiled 0.2 > "$context-$i-$variant.log" 2>&1 ||
            { cat "$context-$i-$variant.log"; exit 1; }
        printf '%s\n' "$variant"
        cat "$context-$i-$variant.log"
    done
done

for variant in baseline loop; do
    trace="dq-$variant"
    if [ "$variant" = loop ]; then set -- -l "$candidate"; else set --; fi
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o "$trace" "$runner" "$@" "$bench" timing "$corpus" 512 tiled 0.2 '' profile \
        > "$trace.log" 2>&1 || { cat "$trace.log"; exit 1; }
    nsys export --type=sqlite --output="$trace.sqlite" "$trace.nsys-rep" >> "$trace.log" 2>&1 ||
        { cat "$trace.log"; exit 1; }
done

if command -v ncu >/dev/null 2>&1; then
    timeout 20s ncu --profile-from-start off --kernel-name 'regex:^sm_tiled_backward_query$' --launch-count 1 \
        --section Occupancy --section WarpStateStats --section MemoryWorkloadAnalysis \
        "$runner" "$bench" timing "$corpus" 512 tiled 0.2 '' profile > hardware-counters.log 2>&1 || true
else
    printf '%s\n' 'Nsight Compute is unavailable in the benchmark image' > hardware-counters.log
fi
head -12 hardware-counters.log
