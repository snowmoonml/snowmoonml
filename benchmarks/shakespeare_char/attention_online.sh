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

mkdir -p online-candidate/snowmoon/backend/cuda
cp snowmoon/backend/cuda/tiled_attention.lua snowmoon/backend/cuda/tiled_attention_source.lua online-candidate/snowmoon/backend/cuda/
(cd online-candidate && patch -s -p1) < benchmarks/shakespeare_char/attention_online.patch

setup='local base = "snowmoon.backend.cuda."
local root = "online-candidate/snowmoon/backend/cuda/"
package.preload[base .. "tiled_attention"] = assert(loadfile(root .. "tiled_attention.lua"))
package.preload[base .. "tiled_attention_source"] = assert(loadfile(root .. "tiled_attention_source.lua"))
local tiled = require(base .. "tiled_attention")
local mode = os.getenv("SNOWMOON_ATTENTION_ONLINE")
local forward = tiled.forward
function tiled.select_benchmark_online(value)
    mode = value
end
tiled.forward = function(output, plan, ...)
    if mode == "online" or mode == "compensated" then
        plan.normalize, plan.row_sum = false, false
        plan.compensated_online = mode == "compensated"
    end
    return forward(output, plan, ...)
end'

run() {
    variant=$1
    shift
    if [ "$variant" = direct ]; then
        "$runner" "$@"
    else
        SNOWMOON_ATTENTION_ONLINE="$variant" "$runner" -e "$setup" "$@"
    fi
}

trap 'tar -czf /tmp/char-tiled-attention.tar.gz ./*.log' EXIT
if [ "$mode" = attention-compensated-online-long ]; then
    for option in direct compensated; do
        run "$option" "$example" "$corpus" 128 cuda 8 8 > "$option.log"
        printf '%s\n' "$option"
        awk '/^Training [|]|^Validation /' "$option.log"
    done
    "$runner" benchmarks/shakespeare_char/compare_losses.lua direct.log compensated.log 128 attention-online
    exit 0
fi

tar -xzf /tmp/char-attention-fixtures.tar.gz ./layer-1.smattn ./layer-6.smattn
run inspect "$bench" online-check ./layer-1.smattn ./layer-6.smattn > online-check.log ||
    { tail -28 online-check.log; exit 1; }
tail -1 online-check.log

trial=0
for option in direct compensated compensated direct; do
    trial=$((trial + 1))
    log="steady-$trial-$option.log"
    run "$option" "$bench" timing "$corpus" 1024 tiled 0.2 > "$log"
    printf '%s ' "$option"
    cat "$log"
done

for option in direct compensated; do
    run "$option" "$example" "$corpus" 8 cuda 8 1 > "$option.log"
    awk '/^Training [|]|^Validation /' "$option.log"
done
"$runner" benchmarks/shakespeare_char/compare_losses.lua direct.log compensated.log 8 attention-online
