#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
cached_model=$2
benchmark=benchmarks/stage4
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
source="$scratch/source cache"
tokenizer="$scratch/verified tokenizer"
model="$scratch/verified model"
mkdir "$source"
for name in vocab.json merges.txt tokenizer_config.json special_tokens_map.json config.json engine.safetensors; do
    cp "$cached_model/$name" "$source/$name"
done
for name in model.safetensors model.safetensors.index.json added_tokens.json vocab.txt tokenizer.model tokenizer.json; do
    printf '{}\n' >"$source/$name"
done

verify() {
    "$runner" "$benchmark/verify_tinystories.lua" "$source" "$benchmark" "$@"
}

fail() {
    diagnostic=$1
    shift
    if verify "$@" >"$scratch/record" 2>&1; then
        printf 'Expected input rejection for %s\n' "$diagnostic" >&2
        exit 1
    fi
    grep -F "$diagnostic" "$scratch/record" >/dev/null
}

fail 'shadows or extends the pinned TinyStories inputs'
verify --stage-model "$model"
for name in model.safetensors model.safetensors.index.json added_tokens.json vocab.txt tokenizer.model tokenizer.json; do
    test ! -e "$model/$name"
done
cmp "$model/engine.safetensors" "$cached_model/engine.safetensors"
fail 'cannot create TinyStories input snapshot' --stage-model "$model"
rm "$source/engine.safetensors" "$source/config.json"
verify --stage-tokenizer "$tokenizer"
test ! -e "$tokenizer/engine.safetensors" && test ! -e "$tokenizer/config.json"
printf '{}\n' >"$source/vocab.json"
cmp "$model/vocab.json" "$tokenizer/vocab.json"
cmp "$tokenizer/vocab.json" "$cached_model/vocab.json"
fail 'TinyStories SHA-256 mismatch' --stage-tokenizer "$scratch/changed"
rm "$source/merges.txt"
cp "$cached_model/vocab.json" "$source/vocab.json"
fail 'cannot stage TinyStories input merges.txt' --stage-tokenizer "$scratch/missing"
echo 'PASS TinyStories private snapshots, alternate files, and missing or changed inputs'
