#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
mode=$2
bench=benchmarks/shakespeare_char/frozen_attention.lua
example=examples/tiny_gpt/shakespeare_char.lua
corpus=build/tiny-shakespeare.txt
export SNOWMOON_CHAR_CONTEXT=1024 SNOWMOON_CHAR_ATTENTION=tiled SNOWMOON_CHAR_MATMUL=bfloat16
export SNOWMOON_CHAR_DROPOUT=0.2 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE

mkdir -p candidate/snowmoon/backend/cuda
cp snowmoon/backend/cuda/tiled_attention.lua snowmoon/backend/cuda/tiled_attention_source.lua candidate/snowmoon/backend/cuda/
(cd candidate && patch -s -p1) < benchmarks/shakespeare_char/attention_corrected_delta.patch

setup='local base = "snowmoon.backend.cuda."
local path = "candidate/snowmoon/backend/cuda/"
package.preload[base .. "tiled_attention"] = assert(loadfile(path .. "tiled_attention.lua"))
local mode = os.getenv("SNOWMOON_ATTENTION_DELTA")
local shared = mode == "shared" or os.getenv("SNOWMOON_ATTENTION_DELTA_SHARED") == "1"
if mode == "shared" then mode = "corrected" end
package.preload[base .. "tiled_attention_source"] = function()
    local source = dofile(path .. "tiled_attention_source.lua")
    if shared then
        return "#define SM_CORRECTED_ATTENTION_SHARE_RIGHT\n" .. source
    end
    return source
end
local tiled = require(base .. "tiled_attention")
local forward = tiled.forward
function tiled.select_benchmark_delta(value)
    mode = value
end
tiled.forward = function(output, plan, ...)
    plan.corrected_delta = mode == "corrected"
    if mode == "shortcut" then plan.row_sum = false end
    return forward(output, plan, ...)
end'

archive() {
    set -- ./*.log
    for file in ./*.sqlite ./*.nsys-rep; do
        if [ -f "$file" ]; then set -- "$@" "$file"; fi
    done
    tar -czf /tmp/char-tiled-attention.tar.gz "$@"
}
trap archive EXIT

run() {
    variant=$1
    shift
    SNOWMOON_ATTENTION_DELTA="$variant" "$runner" -e "$setup" "$@"
}

if [ "$mode" = attention-corrected-delta-long ]; then
    export SNOWMOON_CHAR_CONTEXT=512
    for option in direct corrected; do
        run "$option" "$example" "$corpus" 128 cuda 8 8 > "long-$option.log"
        printf '%s\n' "$option"
        awk '/^Training [|]|^Validation /' "long-$option.log"
        archive
    done
    "$runner" benchmarks/shakespeare_char/compare_losses.lua long-direct.log long-corrected.log 128 attention-delta
    exit 0
fi

tar -xzf /tmp/char-attention-fixtures.tar.gz ./layer-1.smattn ./layer-6.smattn
run direct "$bench" delta-check ./layer-1.smattn ./layer-6.smattn > delta-check.log || { tail -24 delta-check.log; exit 1; }
tail -1 delta-check.log

if [ "$mode" = attention-corrected-delta-shared ]; then
    (
        export SNOWMOON_ATTENTION_DELTA_SHARED=1
        run direct "$bench" delta-check ./layer-1.smattn ./layer-6.smattn
    ) > shared-check.log || { tail -24 shared-check.log; exit 1; }
    tail -1 shared-check.log
    trial=0
    for option in direct corrected shared shared corrected direct; do
        trial=$((trial + 1))
        log="steady-$trial-$option.log"
        run "$option" "$bench" timing "$corpus" 1024 tiled 0.2 > "$log"
        printf '%s ' "$option"
        cat "$log"
    done
    exit 0
fi

trial=0
for option in direct corrected corrected direct; do
    trial=$((trial + 1))
    log="$trial-$option.log"
    run "$option" "$example" "$corpus" 8 cuda 8 1 "$trial.chk" > "$log"
    printf '%s\n' "$log"
    awk '/^Training [|]|^Validation /' "$log"
done
cmp 2.chk 3.chk
echo 'PASS corrected training replays the same checkpoint bytes'
for pair in '1-direct 2-corrected' '4-direct 3-corrected'; do
    set -- $pair
    "$runner" benchmarks/shakespeare_char/compare_losses.lua "$1.log" "$2.log" 8 attention-delta
done
archive

trial=0
for option in direct corrected corrected direct; do
    trial=$((trial + 1))
    log="steady-$trial-$option.log"
    run "$option" "$bench" timing "$corpus" 1024 tiled 0.2 > "$log"
    printf '%s ' "$option"
    cat "$log"
done
archive

for option in direct corrected; do
    SNOWMOON_ATTENTION_DELTA="$option" nsys profile --trace=cuda --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$option" \
        "$runner" -e "$setup" "$bench" timing "$corpus" 1024 tiled 0.2 '' profile > "$option-profile.log"
    nsys export --type=sqlite --output="$option.sqlite" "$option.nsys-rep" >> "$option-profile.log" 2>&1
done
