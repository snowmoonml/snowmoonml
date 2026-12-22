#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
export SNOWMOON_FLASH_LIBRARY="$PWD/libsnowmoon-flash.so"
export SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_DROPOUT=0 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE

g++ -std=c++17 -O2 -shared -fPIC -I/usr/local/cuda/include -I/opt/libtorch/include \
    -I/opt/libtorch/include/torch/csrc/api/include benchmarks/shakespeare_char/flash_bridge.cpp \
    -L/opt/libtorch/lib -L/usr/local/cuda/lib64 -Wl,-rpath,/opt/libtorch/lib \
    -Wl,--allow-shlib-undefined -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart \
    -o "$SNOWMOON_FLASH_LIBRARY"
[ "${2:-}" != build-only ] || exit 0
"$runner" benchmarks/shakespeare_char/flash_probe.lua "$SNOWMOON_FLASH_LIBRARY" > operator.log ||
    { cat operator.log; exit 1; }
cat operator.log

corpus=build/tiny-shakespeare.txt
steps=32
for variant in baseline-1 bridge-1 bridge-2 baseline-2; do
    case "$variant" in
        baseline-*) training=examples/tiny_gpt/shakespeare_char.lua ;;
        bridge-*) training=benchmarks/shakespeare_char/flash_train.lua ;;
    esac
    "$runner" "$training" "$corpus" "$steps" cuda 8 8 > "$variant.log"
    printf '%s\n' "$variant"
    awk '/^(Training \||Validation|Bridge \|)/' "$variant.log"
done
for trial in 1 2; do
    "$runner" benchmarks/shakespeare_char/compare_losses.lua "baseline-$trial.log" "bridge-$trial.log" "$steps" flash-bridge
done
tar -czf /tmp/char-flash-bridge.tar.gz ./*.log
