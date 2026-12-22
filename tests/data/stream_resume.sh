#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
device=$2
mode=${3:-stream}
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
awk 'BEGIN { for (i = 1; i <= 25; i++) print (i * 17) % 61 - 30 }' > "$folder/data.txt"
for phase in full first resumed; do
    workers=
    if [ "$mode" = prefetch ]; then
        workers=2
        if [ "$phase" = resumed ]; then workers=1; fi
    fi
    "$runner" tests/data/stream_resume.lua "$device" "$phase" "$folder" $workers > "$folder/$phase.log"
done
cmp "$folder/first.chk" "$folder/loaded.chk"
cmp "$folder/full.chk" "$folder/resumed.chk"
cmp "$folder/full.log" "$folder/resumed.log"
printf '%s\n' "PASS $device fresh-process $mode resume reproduces batches, losses, parameters, and AdamW state"
