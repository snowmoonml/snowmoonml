#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
corpus=$2
results=$3
mkdir -p "$results"
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1

run() {
    mode=$1
    shift
    "$runner" benchmarks/shakespeare_char/checkpoint_replay.lua "$mode" "$corpus" "$results" "$@"
}

largest=
for context in 256 512 1024; do
    printf 'Context %s\n' "$context"
    if run sweep "$context" > "$results/sweep-$context.log" 2>&1; then
        largest=$context
        cat "$results/sweep-$context.log"
    else
        cat "$results/sweep-$context.log" >&2
        grep -Eiq 'out of memory|cudaErrorMemoryAllocation' "$results/sweep-$context.log" || exit 1
    fi
done
test -n "$largest"
printf 'Running the restart comparison at context %s\n' "$largest"
run full "$largest" --audit-batches
run first "$largest"
run resumed "$largest"
cmp "$results/full.trace" "$results/resumed.trace"
cmp "$results/full.chk" "$results/resumed.chk"
printf 'PASS 102 distinct batches and byte-identical fresh-process replay at context %s\n' "$largest"
