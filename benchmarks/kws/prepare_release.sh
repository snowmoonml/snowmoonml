#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

runner=$1
root=$2
features="$root/features-v1"
sh examples/kws/fetch_speech_commands.sh "$root"
mkdir -p "$features"
"$runner" examples/kws/prepare_kws.lua "$root" "$features" train &
training=$!
trap 'kill "$training" 2>/dev/null || :' EXIT
"$runner" examples/kws/prepare_kws.lua "$root" "$features" validation
"$runner" examples/kws/prepare_kws.lua "$root" "$features" test
wait "$training"
trap - EXIT
