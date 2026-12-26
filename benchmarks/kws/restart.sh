#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

runner=$1
features=$2
output=$3
device=$4
steps=${5:-3072}
restart=${6:-1536}
split=${7:-test}
case "$device" in cpu|cuda) ;; *) echo 'Expected cpu or cuda' >&2; exit 2 ;; esac
case "$steps,$restart" in *[!0-9,]*) echo 'Expected integer update counts' >&2; exit 2 ;; esac
if ! [ "$restart" -gt 0 ] || ! [ "$steps" -gt "$restart" ]; then
    echo 'Restart must be between zero and the total update count' >&2
    exit 2
fi
mkdir -p "$output"
for file in full.chk restart.chk kws.chk full-logits.f32 full-logits.f32.json kws-test-logits.f32 kws-test-logits.f32.json; do
    if [ -e "$output/$file" ]; then echo "Output already exists: $output/$file" >&2; exit 1; fi
done

train() {
    "$runner" examples/kws/kws.lua --data "$features" --device "$device" --eval-split "$split" "$@"
}
train --steps "$steps" --checkpoint "$output/full.chk" --logits-out "$output/full-logits.f32"
train --steps "$restart" --checkpoint "$output/restart.chk" --train-only
train --steps "$steps" --resume "$output/restart.chk" --checkpoint "$output/kws.chk" \
    --logits-out "$output/kws-test-logits.f32"
cmp "$output/full.chk" "$output/kws.chk"
cmp "$output/full-logits.f32" "$output/kws-test-logits.f32"
cmp "$output/full-logits.f32.json" "$output/kws-test-logits.f32.json"
printf 'PASS %s fresh-process Speech Commands restart at %s of %s updates and %s logits replay\n' \
    "$device" "$restart" "$steps" "$split"
