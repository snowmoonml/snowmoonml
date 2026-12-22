#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
device=$2
boundary=${3:-}
case "$boundary" in ''|--schedule-boundary) ;; *) exit 64 ;; esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
entry=examples/tiny_gpt/shakespeare_char.lua
"$runner" "$entry" --help > "$scratch/help"
grep -q -e '--resume PATH' "$scratch/help"
status=0
"$runner" "$entry" --steps --resume missing.chk > "$scratch/out" 2> "$scratch/error" || status=$?
test "$status" -eq 2
test ! -s "$scratch/out"
grep -q -e '--steps needs a value' "$scratch/error"
printf '%s\n' 'PASS Shakespeare-char command help and argument errors'

i=0
while [ "$i" -lt 40 ]; do
    printf '%s\n' 'all the worlds a stage and all the players play'
    i=$((i + 1))
done > "$scratch/corpus.txt"
run() { "$runner" tests/training/shakespeare_char.lua "$1" "$device" "$scratch" "$boundary"; }
run full > "$scratch/full.log"
if [ "$boundary" = --schedule-boundary ]; then
    mv "$scratch/full.chk" "$scratch/reference.chk"
    mv "$scratch/full.log" "$scratch/reference.log"
    run full > "$scratch/full.log"
    cmp "$scratch/reference.log" "$scratch/full.log"
    cmp "$scratch/reference.chk" "$scratch/full.chk"
    printf '%s\n' "PASS $device Shakespeare-char: two uninterrupted 102-update runs match byte for byte"
fi
run first
run resumed > "$scratch/resumed.log"
cmp "$scratch/full.log" "$scratch/resumed.log"
cmp "$scratch/full.chk" "$scratch/resumed.chk"
if [ "$device" = cpu ] || [ "$boundary" = --schedule-boundary ]; then
    printf '%s\n' "PASS $device Shakespeare-char 98→102 replay across the warmup-to-cosine boundary: batches, losses, learning rates, parameters and both AdamW states"
else
    printf '%s\n' "PASS $device Shakespeare-char fresh-process replay of inputs, losses, learning rates, parameters, and both AdamW states"
fi
printf '%s\n' "PASS $device Shakespeare-char best checkpoint survives restart and tracks only better validation"
run accumulation
run optimizer-groups
