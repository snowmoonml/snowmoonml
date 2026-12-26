#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
if [ "$#" -ne 3 ]; then
    echo 'Usage: sh benchmarks/kws/bundle.sh CHECKPOINT REPLAY_DIRECTORY OUTPUT.tar.gz' >&2
    exit 2
fi
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
checkpoint=$1
replay=$2
output=$3
if [ -e "$output" ] || [ -L "$output" ]; then
    echo "Demo output already exists: $output" >&2
    exit 1
fi
work=$(mktemp -d)
archive=
cleanup() {
    rm -rf "$work"
    if [ -n "$archive" ]; then rm -f "$archive"; fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM

mkdir -p "$work/examples/kws" "$work/clips"
cp "$checkpoint" "$work/kws.chk"
cp "$replay/predictions.tsv" "$work/predictions.tsv"
cp "$replay"/clips/*.wav "$work/clips/"
cp "$root/LICENSE" "$work/LICENSE"
cat > "$work/NOTICE" <<'EOF'
The WAV samples are from Speech Commands v0.02 by Google, licensed under
Creative Commons Attribution 4.0 International.
https://research.google/blog/launching-the-speech-commands-dataset/
https://creativecommons.org/licenses/by/4.0/

This bundle selects and renames examples from the official test split.

From this directory, run the installed engine:
snowmoon run examples/kws/predict.lua kws.chk clips/*.wav
EOF
cp "$root/examples/training_checkpoint.lua" "$root/examples/data_fingerprint.lua" "$work/examples/"
for file in predict.lua prediction.lua kws_model.lua kws_checkpoint.lua speech_commands.lua; do
    cp "$root/examples/kws/$file" "$work/examples/kws/"
done

archive=$(mktemp "$output.partial.XXXXXX")
tar --no-xattrs -czf "$archive" -C "$work" examples clips kws.chk predictions.tsv LICENSE NOTICE
ln "$archive" "$output"
