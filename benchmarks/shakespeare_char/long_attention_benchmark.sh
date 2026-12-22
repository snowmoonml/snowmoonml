#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
archive=$2
export SNOWMOON_CHAR_CONTEXT=1024 SNOWMOON_CHAR_ATTENTION=tiled SNOWMOON_CHAR_MATMUL=bfloat16
export SNOWMOON_CHAR_DROPOUT=0.2 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE
steps=8
evaluations=4
corpus=build/tiny-shakespeare.txt
example=examples/tiny_gpt/shakespeare_char.lua

mkdir baseline
tar -xzf "$archive" -C baseline snowmoon/backend/cuda/kernels.lua snowmoon/backend/cuda/softmax.lua \
    snowmoon/ops/composites/causal_softmax.lua
fused_only='package.loaded["snowmoon.ops.composites.attention_inference"] = { supported = function() return false end }'
baseline="$fused_only
for _, module in ipairs({ 'snowmoon.backend.cuda.kernels', 'snowmoon.backend.cuda.softmax',
    'snowmoon.ops.composites.causal_softmax' }) do
    local source = 'baseline/' .. module:gsub('%.', '/') .. '.lua'
    package.preload[module] = function() return dofile(source) end
end"

"$runner" -e 'require("tests.nn.attention_test")("cuda")' > attention-test.log
cat attention-test.log
timed() {
    name=$1
    setup=$2
    shift 2
    "$runner" -e "$setup" "$example" --data "$corpus" --steps "$steps" --device cuda --microbatch 8 \
        --validation-batches "$evaluations" "$@" > "$name.log"
    printf '%s\n' "$name"
    awk '/^Validation |^Training [|]/' "$name.log"
}

timed baseline "$baseline" --checkpoint baseline.chk
timed fused-only "$fused_only"
timed integrated-1 '' --checkpoint integrated.chk
timed integrated-2 ''
tar -czf /tmp/char-long-attention.tar.gz ./*.log

cmp baseline.chk integrated.chk
awk '/^Step /' baseline.log > baseline.steps
for name in fused-only integrated-1 integrated-2; do
    awk '/^Step /' "$name.log" | cmp - baseline.steps
    "$runner" benchmarks/shakespeare_char/compare_losses.lua baseline.log "$name.log" "$steps" fp32-validation
done
echo 'PASS identical training traces and checkpoint bytes'

for name in integrated-1 integrated-2; do
    awk -v steps="$steps" '
        $1 == "Validation" && $2 == steps { seconds = $7 }
        $1 == "Training" && $13 == "allocated" { bytes = $14 }
        END {
            if (seconds <= 0 || bytes <= 0 || seconds >= 3 || bytes >= 4 * 1024^3) {
                printf "Target missed in %s: final validation %.3f s, process peak allocated %.3f GiB\n",
                    FILENAME, seconds, bytes / 1024^3 > "/dev/stderr"
                exit 1
            }
        }' "$name.log"
done
echo 'PASS both integrated runs validate under 3 s and peak below 4 GiB allocated'
