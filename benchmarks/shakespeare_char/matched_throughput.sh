#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
variant=${2:-}
steps=128
case "$variant" in
    current|context-512) steps=32 ;;
esac
if [ "$variant" = context-512 ]; then export SNOWMOON_CHAR_CONTEXT=512 SNOWMOON_CHAR_ATTENTION=tiled; fi
microbatch=8
evaluations=8
corpus=build/tiny-shakespeare.txt
export SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE

device_checks='require("snowmoon.core.storage").indices_valid = function() return false end'

"$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" fixture.bin "$steps" "$evaluations"

snowmoon() {
    SNOWMOON_CHAR_MATMUL=$1 "$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" "$steps" cuda "$microbatch" "$evaluations"
}

snowmoon_device_checks() {
    SNOWMOON_CHAR_MATMUL=$1 "$runner" -e "$device_checks" \
        examples/tiny_gpt/shakespeare_char.lua "$corpus" "$steps" cuda "$microbatch" "$evaluations"
}

libtorch() {
    if [ "$1" = bfloat16 ]; then
        /opt/shakespeare-char fixture.bin "$steps" "$microbatch" "$evaluations" dropout bfloat16
    else
        /opt/shakespeare-char fixture.bin "$steps" "$microbatch" "$evaluations" dropout
    fi
}

precisions="float32 bfloat16"
case "$variant" in
    index-checks|current|context-512) precisions=bfloat16 ;;
esac

report() {
    printf '%s\n' "$1"
    awk '($1=="Training" && $2=="|") || $1=="Validation"' "$1.log"
}

for precision in $precisions; do
    printf '%s comparison\n' "$precision"
    libtorch "$precision" > "libtorch-$precision-1.log"
    if [ "$variant" = index-checks ]; then snowmoon_device_checks "$precision" > "device-checks-$precision-1.log"; fi
    snowmoon "$precision" > "snowmoon-$precision-1.log"
    snowmoon "$precision" > "snowmoon-$precision-2.log"
    if [ "$variant" = index-checks ]; then snowmoon_device_checks "$precision" > "device-checks-$precision-2.log"; fi
    libtorch "$precision" > "libtorch-$precision-2.log"
    for engine in libtorch snowmoon; do
        for pair in 1 2; do report "$engine-$precision-$pair"; done
    done
    if [ "$variant" = current ] || [ "$variant" = context-512 ]; then
        for pair in 1 2; do
            "$runner" benchmarks/shakespeare_char/compare_losses.lua \
                "libtorch-$precision-$pair.log" "snowmoon-$precision-$pair.log" "$steps" libtorch
        done
    fi
    if [ "$variant" = index-checks ]; then
        for pair in 1 2; do report "device-checks-$precision-$pair"; done
    fi
done

"$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" profile-fixture.bin 3 2
profile() {
    label=$1
    shift
    SNOWMOON_CHAR_PROFILE=1 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop -o "$label" "$@"
    nsys export --type=sqlite --output="$label.sqlite" "$label.nsys-rep"
}

profile libtorch-bf16 /opt/shakespeare-char profile-fixture.bin 3 8 2 dropout bfloat16
SNOWMOON_CHAR_MATMUL=bfloat16 profile snowmoon-bf16 \
    "$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" 3 cuda 8 2
if [ "$variant" = index-checks ]; then
    SNOWMOON_CHAR_MATMUL=bfloat16 profile device-checks-bf16 \
        "$runner" -e "$reference_inputs" examples/tiny_gpt/shakespeare_char.lua "$corpus" 3 cuda 8 2
fi
tar -czf /tmp/char-throughput.tar.gz ./*.log ./*.sqlite ./*.nsys-rep
