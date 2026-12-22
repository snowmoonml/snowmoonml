#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
mode=$2
case "$mode" in
    gradient-tiles|gradient-tiles-packed)
        patch=gradient_tiles
        variants='baseline reuse'
        schedule='baseline reuse reuse baseline'
        ;;
    attention-operands)
        patch=attention_operands
        variants='baseline registers shared combined'
        schedule='baseline registers shared combined combined baseline'
        ;;
    attention-operands-padded)
        patch=attention_operands
        variants='baseline registers registers-query padded combined-query'
        schedule='baseline registers registers-query padded combined-query combined-query baseline'
        ;;
    attention-registers-verify)
        patch=attention_operands
        variants='baseline production'
        schedule='baseline production'
        ;;
    attention-key-value)
        patch=attention_key_value
        variants='baseline registers-kv shuffle-kv combined-kv'
        schedule='baseline registers-kv shuffle-kv combined-kv combined-kv baseline'
        ;;
    attention-key-value-verify)
        patch=attention_key_value
        variants='baseline production'
        schedule='baseline production'
        ;;
    attention-phases)
        patch=attention_phases
        variants='baseline forward-phases row-data combined-phases'
        schedule='baseline forward-phases row-data combined-phases combined-phases baseline'
        ;;
    attention-warp-pairs)
        patch=attention_warp_pairs
        variants='baseline groups-first paired-kv'
        schedule='baseline groups-first paired-kv paired-kv baseline'
        ;;
    attention-tile-order)
        patch=attention_tile_order
        variants='baseline key-order query-order longest-first'
        schedule='baseline longest-first'
        contexts='256 512 1024'
        steady_schedule='baseline key-order query-order longest-first longest-first baseline'
        ;;
    attention-tile-order-1024)
        patch=attention_tile_order
        variants='baseline key-order query-order longest-first'
        schedule=''
        contexts=1024
        steady_schedule='baseline key-order query-order longest-first longest-first baseline'
        ;;
    attention-tile-order-verify)
        patch=attention_tile_order
        variants='baseline production'
        schedule='baseline production'
        contexts='512 1024'
        steady_schedule='baseline production production baseline'
        ;;
    *) exit 64 ;;
esac
bench=benchmarks/shakespeare_char/frozen_attention.lua
example=examples/tiny_gpt/shakespeare_char.lua
corpus=build/tiny-shakespeare.txt
export SNOWMOON_CHAR_CONTEXT=1024 SNOWMOON_CHAR_ATTENTION=tiled SNOWMOON_CHAR_MATMUL=bfloat16
export SNOWMOON_CHAR_DROPOUT=0.2 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE

mkdir -p candidate/snowmoon/backend/cuda
cp snowmoon/backend/cuda/tiled_attention.lua snowmoon/backend/cuda/tiled_attention_source.lua candidate/snowmoon/backend/cuda/
(cd candidate && patch -s -p1) < "benchmarks/shakespeare_char/$patch.patch"

candidate='local variant = os.getenv("SNOWMOON_ATTENTION_VARIANT")
local mode = os.getenv("SNOWMOON_ATTENTION_EXPERIMENT")
if variant == "production" then return end
local base = "snowmoon.backend.cuda."
local path = "candidate/snowmoon/backend/cuda/"
package.preload[base .. "tiled_attention"] = assert(loadfile(path .. "tiled_attention.lua"))
package.preload[base .. "tiled_attention_source"] = function()
    local source = dofile(path .. "tiled_attention_source.lua")
    if variant == "registers" or variant == "combined" or variant == "registers-query" or variant == "combined-query" then
        source = "#define SM_KEEP_ATTENTION_LEFT\n" .. source
    end
    if variant == "registers-query" or variant == "combined-query" then
        source = "#define SM_KEEP_ATTENTION_DQ_LEFT\n" .. source
    end
    if variant == "padded" or variant == "combined-query" then
        source = "#define SM_PAD_ATTENTION_SHARED\n" .. source
    end
    if variant == "registers-kv" or variant == "combined-kv" then
        source = "#define SM_KEEP_ATTENTION_KV_RIGHT\n" .. source
    end
    if variant == "shuffle-kv" or variant == "combined-kv" then
        source = "#define SM_SHUFFLE_ATTENTION_KV\n" .. source
    end
    if variant == "forward-phases" or variant == "combined-phases" then
        source = "#define SM_SPECIALIZE_ATTENTION_FORWARD\n" .. source
    end
    if variant == "row-data" or variant == "combined-phases" then
        source = "#define SM_REUSE_ATTENTION_ROW_DATA\n" .. source
    end
    if variant == "groups-first" then
        source = "#define SM_ATTENTION_KV_GROUPS_FIRST\n" .. source
    end
    if variant == "key-order" or variant == "longest-first" then
        source = "#define SM_ATTENTION_ORDER_KEYS\n" .. source
    end
    if variant == "query-order" or variant == "longest-first" then
        source = "#define SM_ATTENTION_ORDER_QUERIES\n" .. source
    end
    return source
end
local tiled = require(base .. "tiled_attention")
local backward = tiled.backward
tiled.backward = function(outputs, plan, ...)
    plan.paired_key_value = variant == "paired-kv"
    if variant == "reuse" then
        plan.reuse_gradient_tiles = mode == "gradient-tiles-packed" and "packed" or "transposed"
    else
        plan.shared_row_sum = variant == "shared" or variant == "combined"
            or variant == "padded" or variant == "combined-query"
    end
    return backward(outputs, plan, ...)
end'
export SNOWMOON_ATTENTION_EXPERIMENT="$mode"

archive() {
    set -- ./*.log
    for file in ./*.sqlite ./*.nsys-rep; do
        if [ -f "$file" ]; then set -- "$@" "$file"; fi
    done
    tar -czf /tmp/char-tiled-attention.tar.gz "$@"
}
trap archive EXIT

run() {
    option=$1
    shift
    SNOWMOON_ATTENTION_VARIANT="$option" "$runner" -e "$candidate" "$@"
}

for variant in $variants; do
    SNOWMOON_ATTENTION_CHECK_OUTPUT="$variant.bin" run "$variant" "$bench" check > "$variant-check.log"
    tail -1 "$variant-check.log"
    cmp baseline.bin "$variant.bin"
done
echo 'PASS byte-identical attention outputs and gradients across all variants'

trial=0
for variant in $schedule; do
    trial=$((trial + 1))
    log="$trial-$variant.log"
    run "$variant" "$example" "$corpus" 8 cuda 8 1 "$trial.chk" > "$log"
    cmp 1.chk "$trial.chk"
    awk '/^Step / {print} /^Validation / {print $1, $2, $5}' "$log" > "$trial.losses"
    cmp 1.losses "$trial.losses"
    printf '%s\n' "$log"
    awk '/^Training [|]|^Validation /' "$log"
done
if [ -n "$schedule" ]; then echo 'PASS identical training and validation traces and checkpoints'; fi

if [ "$mode" = attention-registers-verify ] || [ "$mode" = attention-key-value-verify ]; then
    for context in 256 512 1024; do
        trial=0
        for variant in baseline production production baseline; do
            trial=$((trial + 1))
            log="steady-$context-$trial-$variant.log"
            run "$variant" "$bench" timing "$corpus" "$context" tiled 0.2 > "$log"
            printf '%s ' "$variant"
            cat "$log"
        done
    done
    exit 0
fi

if [ -n "${contexts:-}" ]; then
    archive
    for context in $contexts; do
        trial=0
        for variant in $steady_schedule; do
            trial=$((trial + 1))
            log="steady-$context-$trial-$variant.log"
            run "$variant" "$bench" timing "$corpus" "$context" tiled 0.2 > "$log"
            printf '%s ' "$variant"
            cat "$log"
        done
        archive
    done
    exit 0
fi

for variant in $variants; do
    SNOWMOON_ATTENTION_VARIANT="$variant" nsys profile --trace=cuda --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$variant" \
        "$runner" -e "$candidate" "$bench" timing "$corpus" 1024 tiled 0.2 '' profile > "$variant-profile.log"
    nsys export --type=sqlite --output="$variant.sqlite" "$variant.nsys-rep" >> "$variant-profile.log" 2>&1
done
