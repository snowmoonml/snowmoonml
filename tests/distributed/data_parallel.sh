#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

if [ "${2:-}" != "--workers" ]; then
    exec timeout -k 5s 65s sh "$0" "$1" --workers
fi

runner=$1
script=tests/distributed/data_parallel_test.lua
devices=${CUDA_VISIBLE_DEVICES-0,1}
first=${devices%%,*}
remainder=${devices#*,}
second=${remainder%%,*}
if [ -z "$first" ] || [ -z "$second" ] || [ "$first" = "$second" ]; then
    printf '%s\n' 'Distributed tests need two visible CUDA devices.' >&2
    exit 1
fi
work=$(mktemp -d)
left=
right=
cleanup() {
    trap - EXIT INT TERM
    for pid in $left $right; do
        kill "$pid" 2>/dev/null || :
        wait "$pid" 2>/dev/null || :
    done
    cat "$work"/rank-*.log 2>/dev/null || :
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

CUDA_VISIBLE_DEVICES="$first" "$runner" "$script" cuda "$work/id" 0 >"$work/rank-0.log" 2>&1 &
left=$!
while [ ! -f "$work/id" ]; do
    kill -0 "$left" 2>/dev/null || exit 1
    sleep 0.05
done
CUDA_VISIBLE_DEVICES="$second" "$runner" "$script" cuda "$work/id" 1 >"$work/rank-1.log" 2>&1 &
right=$!
wait "$left"
left=
wait "$right"
right=
