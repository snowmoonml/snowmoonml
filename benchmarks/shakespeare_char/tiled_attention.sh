#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
mode=${2:-}
if [ "$mode" = frozen ]; then exec sh benchmarks/shakespeare_char/frozen_attention.sh "$runner"; fi
if [ "$mode" = query-registers ]; then exec sh benchmarks/shakespeare_char/query_registers.sh "$runner"; fi
case "$mode" in attention-compensated-online|attention-compensated-online-long)
    exec sh benchmarks/shakespeare_char/attention_online.sh "$runner" "$mode" ;;
esac
case "$mode" in attention-corrected-delta|attention-corrected-delta-shared|attention-corrected-delta-long)
    exec sh benchmarks/shakespeare_char/attention_delta.sh "$runner" "$mode" ;;
esac
case "$mode" in gradient-tiles|gradient-tiles-packed|attention-operands|attention-operands-padded|attention-registers-verify|attention-key-value|attention-key-value-verify|attention-phases|attention-warp-pairs|attention-tile-order|attention-tile-order-1024|attention-tile-order-verify)
    exec sh benchmarks/shakespeare_char/tiled_variants.sh "$runner" "$mode" ;;
esac
export SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_DROPOUT=0.2 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE
unset SNOWMOON_CHAR_ATTENTION SNOWMOON_TILED_NORMALIZE_WEIGHTS SNOWMOON_TILED_ROW_SUM
unset SNOWMOON_CHAR_CONTEXT
trap 'tar -czf /tmp/char-tiled-attention.tar.gz ./*.log' EXIT

corpus=build/tiny-shakespeare.txt
case "$mode" in
    '')
        "$runner" benchmarks/shakespeare_char/flash_probe.lua native > operator.log ||
            { cat operator.log; exit 1; }
        cat operator.log
        steps=32
        set -- baseline-1 tiled-1 tiled-2 baseline-2
        ;;
    verify)
        steps=128
        for strategy in online normalized; do
            normalize=0
            if [ "$strategy" = normalized ]; then normalize=1; fi
            printf '%s\n' "$strategy"
            SNOWMOON_TILED_NORMALIZE_WEIGHTS="$normalize" "$runner" benchmarks/shakespeare_char/flash_probe.lua native check > "$strategy-operator.log" ||
                { cat "$strategy-operator.log"; exit 1; }
            awk '/^(Attention|PASS)/' "$strategy-operator.log"
        done
        set -- baseline-1 tiled-1 normalized-1
        ;;
    row-sum)
        steps=128
        SNOWMOON_TILED_NORMALIZE_WEIGHTS=1 "$runner" benchmarks/shakespeare_char/tiled_gradient_probe.lua "$corpus" > row-sum-probe.log ||
            { cat row-sum-probe.log; exit 1; }
        cat row-sum-probe.log
        set -- baseline-1 row-sum-1
        ;;
    context-512)
        export SNOWMOON_CHAR_CONTEXT=512
        steps=32
        set -- baseline-1 row-sum-1
        ;;
    row-sum-replay)
        export SNOWMOON_CHAR_ATTENTION=tiled
        training=examples/tiny_gpt/shakespeare_char.lua
        "$runner" -e 'require("tests.nn.attention_test")("cuda")' > attention-opt-in.log
        cat attention-opt-in.log
        "$runner" "$training" "$corpus" 2 cuda 8 1 uninterrupted.chk > uninterrupted.log
        "$runner" "$training" "$corpus" 1 cuda 8 1 first.chk > first.log
        "$runner" "$training" "$corpus" 2 cuda 8 1 resumed.chk first.chk > resumed.log
        cmp uninterrupted.chk resumed.chk
        update_two() { awk '($1 == "Step" && $2 == "2/2") || ($1 == "Validation" && $2 == 2)' "$1" | cut -d '|' -f 1,2; }
        update_two uninterrupted.log > uninterrupted.losses
        update_two resumed.log > resumed.losses
        cmp uninterrupted.losses resumed.losses
        cat resumed.losses
        if SNOWMOON_CHAR_ATTENTION=eager "$runner" "$training" "$corpus" 2 cuda 8 1 eager.chk first.chk > eager-resume.log 2>&1; then
            echo 'eager training accepted a tiled attention checkpoint' >&2
            exit 1
        fi
        grep -qF 'checkpoint recipe mismatch' eager-resume.log || { cat eager-resume.log; exit 1; }
        echo 'PASS tiled attention fresh-process CUDA replay of losses, parameters, dropout state, data position and both AdamW states'
        echo 'PASS eager training rejects the tiled attention checkpoint recipe'
        exit 0
        ;;
    *) exit 2 ;;
esac
trials=$(($# / 2))
for variant do
    normalize=0
    attention=eager
    case "$variant" in
        baseline-*) training=examples/tiny_gpt/shakespeare_char.lua ;;
        tiled-*) training=benchmarks/shakespeare_char/tiled_train.lua ;;
        normalized-*) training=benchmarks/shakespeare_char/tiled_train.lua; normalize=1 ;;
        row-sum-*) training=examples/tiny_gpt/shakespeare_char.lua; attention=tiled ;;
    esac
    SNOWMOON_CHAR_ATTENTION="$attention" SNOWMOON_TILED_NORMALIZE_WEIGHTS="$normalize" \
        "$runner" "$training" "$corpus" "$steps" cuda 8 8 > "$variant.log"
    printf '%s\n' "$variant"
    awk '/^(Training \||Validation|Tiled \|)/' "$variant.log"
done
if [ "$mode" = row-sum ] || [ "$mode" = context-512 ]; then
    "$runner" benchmarks/shakespeare_char/compare_losses.lua baseline-1.log row-sum-1.log "$steps" tiled-attention
    exit 0
fi
trial=1
status=0
while [ "$trial" -le "$trials" ]; do
    "$runner" benchmarks/shakespeare_char/compare_losses.lua "baseline-$trial.log" "tiled-$trial.log" "$steps" tiled-attention \
        > "comparison-$trial.log" 2>&1 || status=1
    cat "comparison-$trial.log"
    trial=$((trial + 1))
done
if [ "$steps" -eq 128 ]; then
    status=0
    "$runner" benchmarks/shakespeare_char/compare_losses.lua baseline-1.log normalized-1.log "$steps" tiled-attention \
        > normalized-comparison.log 2>&1 || status=1
    cat normalized-comparison.log
fi
exit "$status"
