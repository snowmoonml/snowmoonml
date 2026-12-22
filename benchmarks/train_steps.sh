#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
device=$2
mode=$3
selected=${4:-}
case "$mode" in
    check|time|both) ;;
    *) printf '%s\n' 'BENCH_MODE must be check, time, or both' >&2; exit 64 ;;
esac
if [ -n "$selected" ]; then
    set -- "$selected"
else
    cases=$("$runner" benchmarks/train_steps.lua --list)
    set -- $cases
fi
for workload do
    if [ "$mode" != time ]; then "$runner" benchmarks/train_steps.lua "$workload" "$device" check; fi
    if [ "$mode" != check ]; then "$runner" benchmarks/train_steps.lua "$workload" "$device" time; fi
done
