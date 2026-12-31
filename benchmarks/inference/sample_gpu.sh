#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

gpu=$1 interval=$2 prefix=$3
shift 3

sampler=
stop_sampler() {
    if [[ -n $sampler ]]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        sampler=
    fi
}
trap stop_sampler EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

: > "$prefix.gpu.csv"
LC_ALL=C stdbuf -oL nvidia-smi -i "$gpu" --loop-ms="$interval" --format=csv \
    --query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw \
    > "$prefix.gpu.csv" 2> "$prefix.gpu.stderr" &
sampler=$!
for (( attempt=0; attempt<50; attempt++ )); do
    if [[ $(wc -l < "$prefix.gpu.csv") -ge 2 ]]; then break; fi
    kill -0 "$sampler" 2>/dev/null || break
    sleep 0.1
done
if [[ $(wc -l < "$prefix.gpu.csv") -lt 2 ]] || ! kill -0 "$sampler" 2>/dev/null; then
    echo "GPU sampler produced no usable baseline for $prefix" >&2
    exit 1
fi

status=0
"$@" || status=$?
if [[ $status == 0 ]] && { [[ $(wc -l < "$prefix.gpu.csv") -lt 3 ]] || ! kill -0 "$sampler" 2>/dev/null; }; then
    echo "GPU sampler produced an incomplete timeline for $prefix" >&2
    exit 1
fi
exit "$status"
