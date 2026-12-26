#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
launcher=$1
device=$2
baseline=${3:-}
total=24
split=11

"$launcher" run train.lua "$device" "$total" full.chk > full.log
"$launcher" run train.lua "$device" "$total" repeated.chk > repeated.log
cmp full.log repeated.log
cmp full.chk repeated.chk

"$launcher" run train.lua "$device" "$split" partial.chk > partial.log
"$launcher" run train.lua "$device" "$total" resumed.chk partial.chk > resumed.log
cmp partial.chk resumed.chk.loaded
cmp full.chk resumed.chk
head -n "$split" full.log > expected-partial.log
head -n "$split" partial.log > partial-updates.log
cmp expected-partial.log partial-updates.log
tail -n "+$((split + 1))" full.log > expected-resumed.log
cmp expected-resumed.log resumed.log

if [ -n "$baseline" ]; then
    "$launcher" run train.lua "$device" "$total" baseline-resumed.chk "$baseline" > baseline-resumed.log
    cmp "$baseline" baseline-resumed.chk.loaded
    cmp full.chk baseline-resumed.chk
    cmp expected-resumed.log baseline-resumed.log
    echo "PASS $device archived checkpoint restores and produces the same continuation"
fi

"$launcher" run checkpoint_errors.lua "$device"
awk 'END { if (NF != 5 || $5 >= 0.15 || $5 < 0) exit 1; print }' full.log
printf '%s\n' "PASS $device installed grouped AdamW resume: batches, dropout, losses, weights, and both moments match byte for byte"
