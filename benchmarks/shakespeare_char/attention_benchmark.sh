#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
context=${2:-512}
mode=timing
case "$context" in
    512|1024) ;;
    training-1024) context=1024; mode=training ;;
    *) echo 'Expected 512, 1024 or training-1024' >&2; exit 64 ;;
esac

export SNOWMOON_CHAR_CONTEXT="$context" SNOWMOON_CHAR_ATTENTION=tiled SNOWMOON_CHAR_MATMUL=bfloat16
export SNOWMOON_CHAR_DROPOUT=0 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_PROFILE_VALIDATION SNOWMOON_CHAR_PHASE_MEMORY
steps=32
evaluations=8
if [ "$context" = 1024 ]; then
    steps=8
    evaluations=4
fi
corpus=build/tiny-shakespeare.txt
example=examples/tiny_gpt/shakespeare_char.lua

if [ "$mode" = training ]; then
    steps=4
    evaluations=1
    "$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" fixture.bin "$steps" "$evaluations"
    profile() {
        name=$1
        shift
        SNOWMOON_CHAR_PROFILE=1 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop -o "$name" "$@" > "$name.log"
        nsys export --type=sqlite --output="$name.sqlite" "$name.nsys-rep" >> "$name.log"
    }
    profile libtorch /opt/shakespeare-char fixture.bin "$steps" 8 "$evaluations" flash-bfloat16
    profile snowmoon "$runner" "$example" "$corpus" "$steps" cuda 8 "$evaluations"
    tar -czf /tmp/char-attention-reference.tar.gz ./*.log ./*.sqlite ./*.nsys-rep
    "$runner" benchmarks/shakespeare_char/compare_losses.lua libtorch.log snowmoon.log "$steps" libtorch-sdpa
    exit 0
fi

"$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" fixture.bin "$steps" "$evaluations"

# Alternate uninstrumented processes on the same GPU.
/opt/shakespeare-char fixture.bin "$steps" 8 "$evaluations" flash-bfloat16 > libtorch-1.log
"$runner" "$example" "$corpus" "$steps" cuda 8 "$evaluations" > snowmoon-1.log
"$runner" "$example" "$corpus" "$steps" cuda 8 "$evaluations" > snowmoon-2.log
/opt/shakespeare-char fixture.bin "$steps" 8 "$evaluations" flash-bfloat16 > libtorch-2.log
for name in libtorch-1 snowmoon-1 snowmoon-2 libtorch-2; do
    printf '%s\n' "$name"
    awk '/^LibTorch |^Training [|]|^Validation /' "$name.log"
done

# Separate diagnostic processes leave the timing runs free of profiler and observer overhead.
SNOWMOON_CHAR_PHASE_MEMORY=1 /opt/shakespeare-char fixture.bin "$steps" 8 "$evaluations" flash-bfloat16 \
    > libtorch-memory.log
SNOWMOON_CHAR_PROFILE_VALIDATION=1 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop -o validation \
    "$runner" -l benchmarks.shakespeare_char.phase_memory "$example" "$corpus" "$steps" cuda 8 "$evaluations" \
    > snowmoon-memory.log
nsys export --type=sqlite --output=validation.sqlite validation.nsys-rep
for name in libtorch-memory snowmoon-memory; do
    printf '%s\n' "$name"
    awk '/^Memory |^Watermarks |^Peak region /' "$name.log"
done
tar -czf /tmp/char-attention-reference.tar.gz ./*.log validation.sqlite validation.nsys-rep

compare=benchmarks/shakespeare_char/compare_losses.lua
"$runner" "$compare" libtorch-1.log libtorch-2.log "$steps" flash-repeat
"$runner" "$compare" libtorch-1.log libtorch-memory.log "$steps" flash-repeat
losses() { awk '/^Step / {print} /^Validation / {print $1, $2, $5}' "$1"; }
losses snowmoon-1.log > control.losses
losses snowmoon-memory.log > diagnostic.losses
cmp control.losses diagnostic.losses
echo 'PASS Snowmoon diagnostic losses and gradient norms exactly match the timing run'
status=0
for pair in 1 2; do
    "$runner" "$compare" "libtorch-$pair.log" "snowmoon-$pair.log" "$steps" libtorch-sdpa || status=1
done
exit "$status"
