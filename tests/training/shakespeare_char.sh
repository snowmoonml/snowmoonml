#!/bin/sh
set -eu
runner=$1
device=$2
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
i=0
while [ "$i" -lt 40 ]; do
    printf '%s\n' 'all the worlds a stage and all the players play'
    i=$((i + 1))
done > "$scratch/corpus.txt"
"$runner" tests/training/shakespeare_char.lua full "$device" "$scratch" > "$scratch/full.log"
"$runner" tests/training/shakespeare_char.lua first "$device" "$scratch"
"$runner" tests/training/shakespeare_char.lua resumed "$device" "$scratch" > "$scratch/resumed.log"
cmp "$scratch/full.log" "$scratch/resumed.log"
cmp "$scratch/full.chk" "$scratch/resumed.chk"
printf '%s\n' "PASS $device Shakespeare-char fresh-process replay of inputs, losses, parameters, and both AdamW states"
"$runner" tests/training/shakespeare_char.lua accumulation "$device" "$scratch"
