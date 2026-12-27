#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

case "$(uname -s)/$(uname -m)" in
    Darwin/arm64) platform=macos-arm64 ;;
    Linux/x86_64) platform=linux-x86_64 ;;
    *) printf '%s\n' 'Prebuilt bundles currently target macOS ARM64 and Linux x86-64.' >&2; exit 1 ;;
esac

prefix=$1
output=$2
mkdir -p "$output" "$prefix/share/snowmoon"
cp LICENSE LICENSE-BSD-3-Clause examples/quickstart.lua "$prefix/share/snowmoon/"
unset LUA_INIT LUA_INIT_5_1 LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
"$prefix/bin/snowmoon" doctor
"$prefix/bin/snowmoon" run "$prefix/share/snowmoon/quickstart.lua"

name="snowmoon-$platform.tar.gz"
staging=$(mktemp -d "$output/.bundle.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
COPYFILE_DISABLE=1 tar -czf "$staging/$name" -C "$prefix" bin lib libexec share
(
    cd "$staging"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$name"
    else
        shasum -a 256 "$name"
    fi
) > "$staging/$name.sha256"
cp scripts/install-release.sh "$staging/install.sh"
mv -f "$staging/$name" "$staging/$name.sha256" "$staging/install.sh" "$output/"
printf 'Wrote %s, its SHA-256 file, and install.sh in %s\n' "$name" "$output"
