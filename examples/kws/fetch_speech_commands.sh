#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

destination=${1:-build/speech-commands}
mkdir -p "$destination"
scratch=$(mktemp -d "$destination/.download.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
trap 'exit 1' HUP INT TERM

if command -v sha256sum >/dev/null 2>&1; then
    checksum() { sha256sum "$1" | cut -d ' ' -f 1; }
else
    checksum() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
fi

# Official v0.02 archives and TensorFlow Datasets SHA-256 checksums.
while read -r split hash filename; do
    if [ -f "$destination/$split/.files" ]; then
        continue
    fi
    archive="$destination/$filename"
    if [ ! -f "$archive" ] || [ "$(checksum "$archive")" != "$hash" ]; then
        url="https://storage.googleapis.com/download.tensorflow.org/data/$filename"
        curl -fsSL --retry 3 --output "$scratch/$filename" "$url"
        [ "$(checksum "$scratch/$filename")" = "$hash" ] || {
            printf 'Speech Commands checksum failed for %s\n' "$filename" >&2
            exit 1
        }
        mv "$scratch/$filename" "$archive"
    fi
    mkdir "$scratch/$split"
    tar -xf "$archive" -C "$scratch/$split"
    (
        cd "$scratch/$split"
        find . -type f -name '*.wav' | LC_ALL=C sort > .files
        test -s .files
    )
    mv "$scratch/$split" "$destination/$split"
done <<'CHECKSUMS'
test cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df speech_commands_test_set_v0.02.tar.gz
train af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58 speech_commands_v0.02.tar.gz
CHECKSUMS
