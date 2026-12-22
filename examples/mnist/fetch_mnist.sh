#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

destination=${1:-build/mnist}
mkdir -p "$destination"
scratch=$(mktemp -d "$destination/.download.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
trap 'exit 1' HUP INT TERM

if command -v sha256sum >/dev/null 2>&1; then
    checksum() { sha256sum "$1" | cut -d ' ' -f 1; }
else
    checksum() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
fi

while read -r hash filename; do
    archive="$destination/$filename.gz"
    if [ ! -f "$archive" ] || [ "$(checksum "$archive")" != "$hash" ]; then
        curl -fsSL --retry 3 -o "$scratch/$filename.gz" \
            "https://storage.googleapis.com/cvdf-datasets/mnist/$filename.gz"
        if [ "$(checksum "$scratch/$filename.gz")" != "$hash" ]; then
            printf 'MNIST checksum failed for %s\n' "$filename.gz" >&2
            exit 1
        fi
        mv "$scratch/$filename.gz" "$archive"
    fi
    gzip -dc "$archive" > "$scratch/$filename"
    mv "$scratch/$filename" "$destination/$filename"
done <<'CHECKSUMS'
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609 train-images-idx3-ubyte
3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c train-labels-idx1-ubyte
8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6 t10k-images-idx3-ubyte
f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6 t10k-labels-idx1-ubyte
CHECKSUMS
