#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
mode=$2
output=$3
mkdir "$output"

case "$mode" in
    dlrm)
        sdk=$(CDPATH= cd -- "$4" && pwd -P)
        work=$(mktemp -d)
        trap 'rm -rf "$work"' EXIT
        cmake -S benchmarks/dlrm -B "$work" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$sdk"
        cmake --build "$work" --config Release
        for workload in standard stress; do
            if [ "$workload" = stress ]; then set -- stress; else set --; fi
            "$runner" benchmarks/dlrm/frozen_step.lua capture "$output/$workload.bin" "$@"
            "$work/dlrm-reference" "$output/$workload.bin" "$output/$workload-reference.bin" cpu
            "$runner" benchmarks/dlrm/frozen_step.lua verify "$output/$workload.bin" "$output/$workload-reference.bin" cpu
        done ;;
    dlrm-restart)
        for phase in full first resumed; do
            "$runner" benchmarks/dlrm/checkpoint_replay.lua "$phase" cpu "$output" >"$output/$phase.log"
        done
        cmp "$output/first.chk" "$output/loaded.chk"
        cmp "$output/full.chk" "$output/resumed.chk"
        cmp "$output/full.log" "$output/resumed.log"
        printf '%s\n' 'PASS DLRM fresh-process restart at update 13 with variable batches, sparse IDs, and exact optimizer state' ;;
    ctc)
        sdk=$4
        input=$5
        work=$(mktemp -d)
        trap 'rm -rf "$work"' EXIT
        if command -v sha256sum >/dev/null 2>&1; then
            checksum() { sha256sum "$@"; }
        else
            checksum() { shasum -a 256 "$@"; }
        fi
        cp "$input/train.cache" "$input/dev.cache" "$work/"
        (cd "$work" && checksum train.cache dev.cache) >"$output/inputs.sha256"
        cmp "$output/inputs.sha256" - <<'EOF'
58081cf3b3b02bc8bfd038c032e510f07ad7d0e4b3a8059f39b7b72f439b0fb1  train.cache
33a3001fd3067a98858b2df3dfd9b062dc4310338c540dc6a4b8bd72542ef8b6  dev.cache
EOF
        sh scripts/build_libtorch_bridge.sh "$sdk" benchmarks/asr/libtorch.cpp "$work/asr-reference.so"
        "$runner" benchmarks/asr/compare_training.lua "$work/asr-reference.so" "$work/train.cache" "$work/dev.cache" \
            "$output/validation.tsv" 32 ;;
    *) echo "Unknown CPU reference workload: $mode" >&2; exit 2 ;;
esac
