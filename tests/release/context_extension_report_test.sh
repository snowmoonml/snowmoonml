#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
report=benchmarks/stage4/context_extension_report.lua
weights=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
partial=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
complete=cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc

segment() (
    arm=$1 seed=$2 first=$3 last=$4 source=$5 output=$6 peak=$7
    if [ "$arm" = short ]; then context=24; else context=320; fi
    update=$first
    while [ "$update" -le "$last" ]; do
        printf 'UPDATE %d %d,%d 0x1.2p+1\n' "$update" "$((seed + update))" "$((seed + update + 1))"
        update=$((update + 1))
    done
    targets=$((2 * (last - first + 1)))
    printf 'STAGE4 pretrained_context_extension_train device=cpu arm=%s seed=%d suite=extended context=%d first=%d completed=%d scheduled_updates=3 dataset_identity=123 config_identity=456 input_tokens=%d active_targets=%d elapsed_ms=%d peak_allocated_bytes=%d batch=2 microbatch=1 collection=scope remat=off initial_weights=%s evaluation_contexts=24,64,128,320\n' \
        "$arm" "$seed" "$context" "$first" "$last" "$((targets * context))" "$targets" "$((targets * 10))" "$peak" "$weights"
    printf 'STAGE4 pretrained_context_extension_checkpoint arm=%s seed=%d context=%d dataset_identity=123 source=%s output=%s\n' \
        "$arm" "$seed" "$context" "$source" "$output"
    if [ "$last" -eq 3 ]; then
        for length in 24 64 128 320; do
            printf 'STAGE4 pretrained_context_extension_eval arm=%s seed=%d context=%d trials=24 correct=13 erased_correct=6 mean_correct_logprob_gain=1 loss=2 erased_loss=3 dataset_identity=123\n' \
                "$arm" "$seed" "$length"
        done
    fi
)

segment short 37 1 3 base "$complete" 100 >"$scratch/short.log"
segment long 37 1 1 base "$partial" 200 >"$scratch/first.log"
segment long 37 2 3 "$partial" "$complete" 150 >"$scratch/resumed.log"
segment long 37 1 3 base "$complete" 200 >"$scratch/long.log"
segment short 73 1 3 base "$complete" 110 >"$scratch/short-73.log"
segment long 73 1 3 base "$complete" 210 >"$scratch/long-73.log"
"$runner" "$report" --short "$scratch/short.log" --long "$scratch/first.log" "$scratch/resumed.log" \
    --short "$scratch/short-73.log" --long "$scratch/long-73.log" >"$scratch/result.jsonl"
"$runner" benchmarks/stage4/context_extension_summary.lua "$scratch/result.jsonl" >"$scratch/summary.jsonl"
"$runner" - "$scratch/result.jsonl" "$scratch/summary.jsonl" <<'LUA'
local json = require("snowmoon.core.json")
local count = 0
for line in io.lines(arg[1]) do
    local row = json.decode(line)
    assert(row.active_targets_per_arm == 6 and row.short_input_tokens == 144 and row.long_input_tokens == 1920)
    assert(row.long_elapsed_ms == 60 and row.long_peak_allocated_bytes == (row.seed == 37 and 200 or 210))
    assert(row.long_segments == (row.seed == 37 and 2 or 1))
    count = count + 1
end
assert(count == 8)
count = 0
for line in io.lines(arg[2]) do
    local row = json.decode(line)
    assert(row.seed_count == 2 and row.metrics.long_gain.mean == 1)
    count = count + 1
end
assert(count == 4)
LUA

reject() {
    diagnostic=$1
    shift
    if "$runner" "$report" "$@" >"$scratch/out" 2>"$scratch/error"; then
        printf 'Expected context-extension rejection for %s\n' "$diagnostic" >&2
        exit 1
    fi
    test ! -s "$scratch/out"
    grep -F "$diagnostic" "$scratch/error" >/dev/null
}
reject 'gap or overlap' --short "$scratch/short.log" --long "$scratch/resumed.log" "$scratch/first.log"
sed "s/source=$partial/source=$complete/" "$scratch/resumed.log" >"$scratch/wrong-source.log"
reject 'checkpoint chain differs' --short "$scratch/short.log" --long "$scratch/first.log" "$scratch/wrong-source.log"
sed '/_checkpoint /d' "$scratch/first.log" >"$scratch/no-receipt.log"
reject 'missing context-extension checkpoint receipt' --short "$scratch/short.log" --long "$scratch/no-receipt.log" "$scratch/resumed.log"
sed "s/initial_weights=$weights/initial_weights=$complete/" "$scratch/long.log" >"$scratch/wrong-weights.log"
reject 'matched seed, data, model' "$scratch/short.log" "$scratch/wrong-weights.log"
sed 's/^UPDATE 2 [0-9,]*/UPDATE 2 99,100/' "$scratch/long.log" >"$scratch/wrong-data.log"
reject 'used different ordered examples' "$scratch/short.log" "$scratch/wrong-data.log"
sed '/_eval .*context=64 /d' "$scratch/long-73.log" >"$scratch/no-evaluation.log"
reject 'missing or unmatched held-out context' "$scratch/short.log" "$scratch/long.log" \
    "$scratch/short-73.log" "$scratch/no-evaluation.log"
echo 'PASS context-extension segment budgets, held-out coverage, checkpoint chain, and report rejection'
