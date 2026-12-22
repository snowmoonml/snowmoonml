#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

destination=${1:-build/tiny-shakespeare.txt}
expected=86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
if command -v sha256sum >/dev/null 2>&1; then
    checksum() { sha256sum "$1" | cut -d ' ' -f 1; }
else
    checksum() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
fi
if [ -f "$destination" ] && [ "$(checksum "$destination")" = "$expected" ]; then
    exit 0
fi

mkdir -p "$(dirname "$destination")"
scratch=$(mktemp "$destination.XXXXXX")
trap 'rm -f "$scratch"' EXIT
trap 'exit 1' HUP INT TERM
curl -fsSL --retry 3 \
    'https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt' \
    -o "$scratch"
if [ "$(checksum "$scratch")" != "$expected" ]; then
    printf '%s\n' 'Tiny Shakespeare checksum failed' >&2
    exit 1
fi
mv "$scratch" "$destination"
