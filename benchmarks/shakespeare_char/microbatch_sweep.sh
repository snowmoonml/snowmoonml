#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
export SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_DROPOUT=0.2 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE SNOWMOON_CHAR_BEST_CHECKPOINT

run() {
    log="microbatch-$1-trial-$2.log"
    "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 128 cuda "$1" 32 > "$log"
    printf '%s\n' "$log"
    awk '/^(Training \||Validation)/' "$log"
    awk '/^(Step |Validation )/ { split($0, fields, "|"); print fields[1] "|" fields[2] }' \
        "$log" > "$log.losses"
}

# Reverse the second trial so each size sees both ordering conditions.
for microbatch in 4 8 16; do run "$microbatch" 1; done
for microbatch in 16 8 4; do run "$microbatch" 2; done
for microbatch in 4 8 16; do
    cmp "microbatch-$microbatch-trial-1.log.losses" "microbatch-$microbatch-trial-2.log.losses"
done
echo 'PASS repeat training and validation losses for each microbatch size'
tar -czf /tmp/char-microbatch-sweep.tar.gz ./microbatch-*-trial-*.log
