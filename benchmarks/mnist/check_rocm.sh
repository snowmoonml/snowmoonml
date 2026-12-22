#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
luajit=$1
data=$2

timeout -k 5s 60s "$luajit" tests/backend/fp32_accelerator.lua rocm

logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
trap 'exit 1' HUP INT TERM

for device in rocm cpu; do
    status=0
    timeout -k 5s 180s "$luajit" examples/mnist/lenet_300_100.lua "$data" 1000 1729 "$device" \
        > "$logs/$device" || status=$?
    cat "$logs/$device"
    if [ "$status" -ne 0 ]; then
        printf '%s MNIST run stopped with exit status %s\n' "$device" "$status" >&2
        exit "$status"
    fi
done

awk '
function abs(x) { return x < 0 ? -x : x }
$1 == "Test" && $2 == "loss" && $3 ~ /^[0-9]+\.[0-9][0-9][0-9][0-9][0-9]$/ && $5 == "accuracy" && $7 ~ /^\([0-9]+\/10000\)$/ {
    # The example prints loss to five places. Compare those digits as integers.
    split($3, digits, ".")
    loss[FILENAME] = digits[1] * 100000 + digits[2]
    correct[FILENAME] = substr($7, 2) + 0
    count[FILENAME]++
}
END {
    if (count[ARGV[1]] != 1 || count[ARGV[2]] != 1) {
        print "Expected one full MNIST evaluation per device"
        exit 1
    }
    loss_delta = abs(loss[ARGV[1]] - loss[ARGV[2]])
    correct_delta = abs(correct[ARGV[1]] - correct[ARGV[2]])
    printf "MNIST difference | loss %.5f | accuracy %.2f percentage points\n", loss_delta / 100000, correct_delta / 100
    if (loss_delta > 1000 || correct_delta > 30) {
        print "FAIL ROCm MNIST parity (limits: 0.01 loss and 0.30 percentage points)"
        exit 1
    }
    print "PASS ROCm MNIST parity"
}' "$logs/rocm" "$logs/cpu"
