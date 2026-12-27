#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

runner=$1
devices=${CUDA_VISIBLE_DEVICES-0,1}
first=${devices%%,*}
second=$(printf '%s\n' "$devices" | cut -s -d, -f2)
if [ -z "$first" ] || [ -z "$second" ] || [ "$first" = "$second" ]; then
    echo 'Topology restart requires two distinct visible CUDA devices' >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

export SNOWMOON_TOPOLOGY_DIR="$work" NVIDIA_TF32_OVERRIDE=0
export SNOWMOON_CP_SCRIPT=tests/distributed/topology_restart.lua
run() {
    SNOWMOON_TOPOLOGY_PHASE="$1" SNOWMOON_CP_RANKS="$2" sh tests/distributed/context_parallel.sh "$runner"
}
run publish 2
run shrink 1
run expand 2
test -s "$work/step-3.chk"
echo 'PASS fresh-process NCCL 2-to-1-to-2 restart and grouped AdamW next-update parity'
run same_size 2
test -s "$work/same-size-step-2.chk"
echo 'PASS fresh-process NCCL 2-to-2 restart and grouped AdamW next-update parity'
