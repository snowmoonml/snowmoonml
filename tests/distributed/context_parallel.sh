#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

if [ "${2:-}" != "--workers" ]; then
    exec timeout -k 5s 180s sh "$0" "$1" --workers
fi

runner=$1
script=${SNOWMOON_CP_SCRIPT:-tests/distributed/context_parallel_test.lua}
ranks=${SNOWMOON_CP_RANKS:-2}
devices=${CUDA_VISIBLE_DEVICES-0,1}
work=$(mktemp -d)
pids=
last_pid=
cleanup() {
    trap - EXIT INT TERM
    for pid in $pids; do
        kill "$pid" 2>/dev/null || :
        wait "$pid" 2>/dev/null || :
    done
    cat "$work"/rank-*.log 2>/dev/null || :
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
launch() {
    rank=$1
    device=$(printf '%s' "$devices" | cut -d, -f$((rank + 1)))
    if [ -z "$device" ]; then
        printf '%s\n' "Context parallel tests need $ranks visible CUDA devices." >&2
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="$device" "$runner" "$script" cuda "$work/id" "$rank" "$ranks" \
        >"$work/rank-$rank.log" 2>&1 &
    pid=$!
    last_pid=$pid
    if [ -z "$pids" ]; then pids=$pid; else pids="$pids $pid"; fi
}
launch 0
first_pid=$last_pid
while [ ! -f "$work/id" ]; do
    kill -0 "$first_pid" 2>/dev/null || exit 1
    sleep 0.05
done
rank=1
while [ "$rank" -lt "$ranks" ]; do
    launch "$rank"
    rank=$((rank + 1))
done
status=0
for pid in $pids; do
    if ! wait "$pid"; then status=1; fi
done
exit "$status"
