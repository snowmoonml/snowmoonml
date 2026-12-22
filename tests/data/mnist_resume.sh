#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
device=$2
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
directory=${3:-$scratch/data}
run() { "$runner" tests/data/mnist_resume.lua "$1" "$device" "$scratch" "$directory"; }

if [ "$#" -lt 3 ]; then
    mkdir "$directory"
    run fixture
fi
run full > "$scratch/full.log"
run first > "$scratch/first.log"
run resume > "$scratch/resume.log"
cat "$scratch/first.log" "$scratch/resume.log" > "$scratch/joined.log"
cmp "$scratch/full.log" "$scratch/joined.log"
cmp "$scratch/full.chk" "$scratch/resume.chk"
printf '%s\n' "PASS $device fresh-process MNIST resume: exact sample order, labels, losses, weights, and partial final batch"
