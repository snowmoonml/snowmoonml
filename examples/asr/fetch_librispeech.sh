#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

destination=${1:-build/librispeech}
mkdir -p "$destination"
scratch=$(mktemp -d "$destination/.download.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
trap 'exit 1' HUP INT TERM

if command -v sha256sum >/dev/null 2>&1; then
    checksum() { sha256sum "$1" | cut -d ' ' -f 1; }
else
    checksum() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
fi

# Libri-Light's one-hour subset and OpenSLR's complete LibriSpeech test-clean split.
while read -r sha filename url member; do
    if [ -d "$destination/$member" ]; then
        continue
    fi
    archive="$destination/$filename"
    if [ ! -f "$archive" ] || [ "$(checksum "$archive")" != "$sha" ]; then
        curl -fsSL --retry 3 --output "$scratch/$filename" "$url"
        [ "$(checksum "$scratch/$filename")" = "$sha" ] || {
            printf 'LibriSpeech checksum failed for %s\n' "$filename" >&2
            exit 1
        }
        mv "$scratch/$filename" "$archive"
    fi
    tar -xf "$archive" -C "$scratch" "$member"
    parent=$(dirname "$member")
    mkdir -p "$destination/$parent"
    mv "$scratch/$member" "$destination/$parent/"
done <<'CHECKSUMS'
5d1efdc777b548194d7e09ba89126e2188026df9fd57aa57eb14408d2b2342af librispeech_finetuning.tgz https://dl.fbaipublicfiles.com/librilight/data/librispeech_finetuning.tgz librispeech_finetuning/1h
39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23 test-clean.tar.gz https://openslr.magicdatatech.com/resources/12/test-clean.tar.gz LibriSpeech/test-clean
CHECKSUMS
