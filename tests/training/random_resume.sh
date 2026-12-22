#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
device=$2
test_file=tests/core/prng_test.lua

uninterrupted=$("$runner" "$test_file" "$device" full)
saved=$("$runner" "$test_file" "$device" save)
restarted=$("$runner" "$test_file" "$device" resume "$saved")
if [ "$uninterrupted" != "$restarted" ]; then
    printf '%s\n' "Random draws diverged after a fresh-process restart on $device" >&2
    exit 1
fi
printf '%s\n' "PASS $device fresh-process Philox resume reproduces continuous draws, discrete draws, and dropout"
