#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
corpus=build/tiny-shakespeare.txt
export SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_REPORT_EACH=1

train() {
    "$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" "$1" cuda 8 32 "$2" "${3:-}" 250
}

# Include the same validation and checkpoint boundaries in both runs.
"$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" 500 cuda 8 32 full.chk > full.log
"$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" 250 cuda 8 32 halfway.chk > first.log
expected=$(awk '$1 == "Validation" && $2 == 250 {print $5}' full.log)
test -n "$expected"
SNOWMOON_CHAR_RESUME_LOSS="$expected" train 500 resumed.chk halfway.chk > second.log

awk '$1 == "Step" { split($2, step, "/"); print step[1], $5, $9, $13 }' full.log > full.trace
awk '$1 == "Step" { split($2, step, "/"); print step[1], $5, $9, $13 }' first.log second.log > resumed.trace
test "$(wc -l < full.trace)" -eq 500
cmp full.trace resumed.trace
cmp full.chk resumed.chk
awk '/^Validation |^Training /' full.log
awk '/^PASS checkpoint replay/' second.log
printf '%s\n' 'PASS exact project replay of 500 updates and the final parameter and AdamW checkpoint'
tar -czf /tmp/char-project-replay.tar.gz full.log first.log second.log
