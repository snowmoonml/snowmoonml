#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cd "$(dirname "$0")/../.."
output="${1:-build/rtx4090-prep}"
mkdir -p "$output"
output=$(cd "$output" && pwd)
revision=$(cat third-party/luajit.commit)
source="build/luajit/$revision/source"
if ! git -C "$source" cat-file -e "$revision^{commit}" 2>/dev/null; then
    make -j4 luajit
fi

staging=$(mktemp -d "${TMPDIR:-/tmp}/snowmoon-rtx4090.XXXXXX")
trap 'rm -rf "$staging"' EXIT
source benchmarks/inference/setup.sh
write_source_snapshot > "$staging/snapshot.txt"
git -C "$source" archive --prefix=luajit-source/ "$revision" | tar -xf - -C "$staging"

COPYFILE_DISABLE=1 tar --no-xattrs -czf "$staging/snowmoon-4090.tar.gz" \
    --exclude=benchmarks/inference/records --exclude='*/__pycache__' --exclude='*.pyc' \
    bin/snowmoon snowmoon.lua snowmoon benchmarks/cli.lua benchmarks/clock.lua benchmarks/check.lua benchmarks/contract.lua \
    benchmarks/import_choice_eval.lua benchmarks/smollm2/model.lua \
    benchmarks/inference third-party/luajit.commit \
    tests/check.lua tests/nn/rms_norm_test.lua tests/nn/scaled_dot_product_attention_test.lua \
    tests/nn/kv_cache_test.lua tests/ops/argmax_test.lua \
    tests/backend/cuda/inference_fusions_test.lua tests/backend/cuda/inference_smoke.sh -C "$staging" luajit-source snapshot.txt
mv "$staging/snowmoon-4090.tar.gz" "$output/"
cd "$output"
if command -v sha256sum >/dev/null; then
    sha256sum snowmoon-4090.tar.gz > snowmoon-4090.tar.gz.sha256
else
    shasum -a 256 snowmoon-4090.tar.gz > snowmoon-4090.tar.gz.sha256
fi
printf '%s\n' "$output/snowmoon-4090.tar.gz"
