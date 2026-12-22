#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
device=$2
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

for optimizer in RMSprop Adagrad; do
    path="$scratch/$optimizer"
    mkdir "$path"
    for phase in full first resumed; do
        "$runner" tests/optim/adaptive_test.lua "$device" "$phase" "$path" "$optimizer" > "$path/$phase.log"
    done
    cmp "$path/first.chk" "$path/loaded.chk"
    cmp "$path/full.chk" "$path/resumed.chk"
    cmp "$path/full.log" "$path/resumed.log"
    printf '%s\n' "PASS $device $optimizer regression training and byte-identical fresh-process restart"
done
