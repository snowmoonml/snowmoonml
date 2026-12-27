#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

cd "$1"
if command -v sha256sum >/dev/null 2>&1; then sha_cmd=sha256sum; else sha_cmd='shasum -a 256'; fi

# Hash the paths as well as their contents. The generated build identity is
# written after this calculation.
manifest=$(mktemp)
trap 'rm -f "$manifest" "$manifest.hashes"' EXIT
{
    printf '%s\n' snowmoon.lua "$2" LICENSE LICENSE-BSD-3-Clause third-party/luajit.commit native/dlpack.c
    find bin native/metal snowmoon -type f -print
} > "$manifest"
LC_ALL=C sort -o "$manifest" "$manifest"
while IFS= read -r path; do
    checksum=$($sha_cmd "$path")
    printf '%s  %s\n' "${checksum%% *}" "$path"
done < "$manifest" > "$manifest.hashes"
checksum=$($sha_cmd "$manifest.hashes")
printf '%s\n' "${checksum%% *}"
