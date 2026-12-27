#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
output=$2
contexts=${SNOWMOON_CP_CONTEXTS:-1024,2048}
mkdir "$output"
export SNOWMOON_CP_CONTEXTS="$contexts" SNOWMOON_CP_RANKS=2
export SNOWMOON_CP_SCRIPT=benchmarks/stage4/context_parallel.lua
for mode in ring all_gather; do
    for partition in contiguous zigzag; do
        log="$output/$mode-$partition.log"
        if ! SNOWMOON_CP_MODE="$mode" SNOWMOON_CP_PARTITION="$partition" \
            sh tests/distributed/context_parallel.sh "$runner" >"$log" 2>&1; then
            cat "$log" >&2
            exit 1
        fi
        cat "$log" >>"$output/ranks.log"
    done
done
"$runner" benchmarks/stage4/context_parallel_report.lua "$output/ranks.log" "$contexts" 2 >"$output/report.jsonl"
printf '%s\n' 'PASS two-rank context parallel sweep with four mode/partition combinations'
