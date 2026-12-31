#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
candidate="$scratch/candidate"
engine_revision=1111111111111111111111111111111111111111
docs_revision=2222222222222222222222222222222222222222
luajit_revision=3333333333333333333333333333333333333333

if command -v sha256sum >/dev/null 2>&1; then
    checksum() { sha256sum "$@"; }
else
    checksum() { shasum -a 256 "$@"; }
fi

digest() {
    result=$(checksum "$1")
    printf '%s\n' "${result%% *}"
}

mkdir -p "$candidate" "$scratch/engine/third-party" "$scratch/engine/examples/tiny_gpt" \
    "$scratch/engine/benchmarks/stage4" "$scratch/engine/native/metal" "$scratch/engine/bin" \
    "$scratch/engine/snowmoon" "$scratch/docs" "$scratch/inputs/tinystories"
printf '%s\n' "$luajit_revision" >"$scratch/engine/third-party/luajit.commit"
for name in snowmoon.lua snowmoon-0.1.1-1.rockspec LICENSE LICENSE-BSD-3-Clause native/dlpack.c \
    native/metal/bridge.m bin/snowmoon snowmoon/build_identity.lua; do
    printf 'Synthetic package source %s\n' "$name" >"$scratch/engine/$name"
done
chmod +x "$scratch/engine/bin/snowmoon"
source_checksum=$(sh scripts/package_source_checksum.sh "$scratch/engine" snowmoon-0.1.1-1.rockspec)
printf '%s\n' 'Synthetic documentation fixture' >"$scratch/docs/README.md"
awk 'BEGIN { for (i = 0; i < 300; i++) printf "abcbac" }' >"$scratch/inputs/corpus.txt"
digest "$scratch/inputs/corpus.txt" >"$scratch/engine/examples/tiny_gpt/shakespeare.sha256"
{
    printf '{"model":"fixture-model","revision":"fixture-revision","config":{"vocab_size":4,"window_size":256},"prompts":[{"engine_ids":[1,2,3]}],"files_sha256":{'
    separator=
    for file in vocab.json merges.txt tokenizer_config.json special_tokens_map.json config.json engine.safetensors; do
        case "$file" in
            vocab.json) payload='{"<|endoftext|>":0,"a":1,"b":2,"c":3}' ;;
            merges.txt) payload='#version: 0.2' ;;
            engine.safetensors) payload='Unused TinyStories model fixture' ;;
            *) payload='{}' ;;
        esac
        printf '%s\n' "$payload" >"$scratch/inputs/tinystories/$file"
        printf '%s"%s":"%s"' "$separator" "$file" "$(digest "$scratch/inputs/tinystories/$file")"
        separator=,
    done
    printf '}}\n'
} >"$scratch/engine/benchmarks/stage4/tinystories_reference.json"
printf '%s\n' '{"model":"fixture-model","revision":"fixture-revision","engine_ids":[1,2],"loss":2.125,"parameter_count":7}' \
    >"$scratch/engine/benchmarks/stage4/tinystories_finetune_reference.json"
printf '%s\n' '{"model":"fixture-model","revision":"fixture-revision","sequence_length":272,"window_size":256,"prefill_split":192}' \
    >"$scratch/engine/benchmarks/stage4/tinystories_long_reference.json"
recipe="$scratch/engine/benchmarks/stage4/gpt2_resume_fixture.json"
printf '%s\n' '{"model_type":"gpt2","vocab_size":4,"n_positions":32,"n_embd":4,"n_layer":1,"n_head":2,"n_inner":8,"seed":7,"tie_word_embeddings":true}' >"$recipe"
sh benchmarks/stage4/gpt2_resume.sh "$runner" "$scratch/inputs/corpus.txt" "$scratch/inputs/tinystories" \
    "$scratch/gpt2-fixture" cpu "$recipe" >"$scratch/gpt2-fixture.log"
tar -czf "$candidate/engine.tar.gz" -C "$scratch/engine" third-party examples benchmarks \
    snowmoon.lua snowmoon-0.1.1-1.rockspec LICENSE LICENSE-BSD-3-Clause native bin snowmoon
tar -czf "$candidate/docs.tar.gz" -C "$scratch/docs" README.md
printf '{"format":1,"engine":{"archive":"engine.tar.gz","dirty":true,"revision":"%s","sha256":"%s"},"docs":{"archive":"docs.tar.gz","dirty":false,"revision":"%s","sha256":"%s"}}\n' \
    "$engine_revision" "$(digest "$candidate/engine.tar.gz")" "$docs_revision" "$(digest "$candidate/docs.tar.gz")" \
    >"$candidate/candidate.json"
manifest_digest=$(digest "$candidate/candidate.json")

package_fixture() (
    arch=$1
    platform=$2
    folder="$scratch/package-$arch"
    mkdir -p "$folder/bin" "$folder/lua/snowmoon" "$folder/doc" "$folder/lib/snowmoon"
    cp "$scratch/engine/snowmoon.lua" "$folder/lua/"
    cp "$scratch/engine/snowmoon-0.1.1-1.rockspec" "$folder/"
    cp "$scratch/engine/LICENSE" "$scratch/engine/LICENSE-BSD-3-Clause" "$folder/doc/"
    cp -p "$scratch/engine/bin/snowmoon" "$folder/bin/"
    printf 'Synthetic package manifest\n' >"$folder/rock_manifest"
    if [ "$platform" = darwin-arm64 ]; then
        printf '\317\372\355\376\014\000\000\001\000\000\000\000\010\000\000\000' >"$folder/lib/snowmoon/_dlpack.so"
        cp "$folder/lib/snowmoon/_dlpack.so" "$folder/lib/snowmoon/_metal.so"
    else
        printf '\177ELF\002\001\001\000\000\000\000\000\000\000\000\000\003\000\076\000' >"$folder/lib/snowmoon/_dlpack.so"
    fi
    printf '%s' "0.1.1-1|$engine_revision-dirty|$source_checksum|$luajit_revision|$platform|$docs_revision" \
        >"$scratch/build-fields"
    id=$(digest "$scratch/build-fields")
    printf 'return {\n    format = 1,\n    id = "%s",\n    source_revision = "%s-dirty",\n    source_checksum = "%s",\n    luajit_revision = "%s",\n    package_version = "0.1.1-1",\n    platform = "%s",\n    docs_revision = "%s",\n}\n' \
        "$id" "$engine_revision" "$source_checksum" "$luajit_revision" "$platform" "$docs_revision" \
        >"$folder/lua/snowmoon/build_identity.lua"
    binary="$scratch/snowmoon-0.1.1-1.$arch.rock"
    (cd "$folder" && zip -q -r "$binary" bin doc lib lua rock_manifest snowmoon-0.1.1-1.rockspec)
    printf 'PASS installed build identity %s revision %s-dirty\nPASS installed package archive SHA-256 %s\n' \
        "$id" "$engine_revision" "$(digest "$binary")" >"$scratch/package-$arch.log"
)
package_fixture macosx-aarch64 darwin-arm64
package_fixture linux-x86_64 linux-x86_64

seal() (
    cd "$1"
    if command -v sha256sum >/dev/null 2>&1; then
        set -- sha256sum
    else
        set -- shasum -a 256
    fi
    find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 "$@" >SHA256SUMS
)

evidence() (
    profile=$1
    host=$2
    shift 2
    directory="$scratch/$profile"
    mkdir "$directory"
    cp "$candidate/candidate.json" "$directory/source-candidate.json"
    {
        printf 'qualification_profile\t%s\nhost\t%s\n' "$profile" "$host"
        printf 'engine_revision\t%s-dirty\ndocs_revision\t%s\n' "$engine_revision" "$docs_revision"
        printf 'candidate_manifest_sha256\t%s\nluajit_revision\t%s\n' "$manifest_digest" "$luajit_revision"
    } >"$directory/candidate.tsv"
    {
        printf 'gate\tstatus\tlog\n'
        for gate do
            printf '%s\tpass\t%s.log\n' "$gate" "$gate"
            printf '%s\n' 'Synthetic gate fixture' >"$directory/$gate.log"
        done
    } >"$directory/gates.tsv"
    printf 'profile\t%s\nexit_status\t0\n' "$profile" >"$directory/qualification-status.tsv"
    if [ -f "$directory/test-release.log" ]; then
        case "$host" in Darwin/arm64) arch=macosx-aarch64;; *) arch=linux-x86_64;; esac
        mkdir "$directory/package"
        cp "$scratch/snowmoon-0.1.1-1.$arch.rock" "$directory/package/"
        for gate in test-rock test-release; do cat "$scratch/package-$arch.log" >>"$directory/$gate.log"; done
        cp -R "$scratch/inputs" "$directory/inputs"
        if [ -f "$directory/release-tokenizer.log" ]; then
            rm "$directory/inputs/tinystories/config.json" "$directory/inputs/tinystories/engine.safetensors"
        fi
        case "$profile" in cuda-*) device=cuda;; *) device=cpu;; esac
        printf 'PASS %s GPT-2 corpus restart at update 3 with identical checkpoint and model export\n' \
            "$device" >>"$directory/test-release.log"
        mkdir "$directory/checkpoint-replay"
        cp -R "$scratch/gpt2-fixture" "$directory/checkpoint-replay/gpt2"
    fi
    if [ -f "$directory/pretrained-cache.log" ]; then
        {
            printf 'STAGE4 pretrained_result passed=true device=%s model=fixture-model revision=fixture-revision tokens=3 generated=true tokenizer_ids_match=true prompt_max_error=0 cached_max_error=0 padded_max_error=0 padded_cached_max_error=0 reference_max_error=0 generation_single_match=true generation_batch_cache_parity=true generation_batch_row1_match=true generation_batch_row2_match=true generation_beam_cache_parity=true generation_batch_beam_cache_parity=true tolerance=0.0002\n' "$device"
            printf '%s\n' 'STAGE4 pretrained_timing_median_ms prefill_batch1=3 decode_per_token_batch1=2 prefill_tokens_per_sec=1000 decode_tokens_per_sec=500'
        } >"$directory/pretrained.log"
        printf 'STAGE4 pretrained_finetune_result passed=true device=%s model=fixture-model revision=fixture-revision tokens=2 parameters=7 tied_embeddings=true loss=2.1251 fixture_loss=2.125 loss_error=0.0001 gradient_max_error=0 checkpoint_logit_error=0 all_gradients_finite=true checkpoint_tied=true forward_ms=3 backward_ms=5 tolerance=0.0005\n' \
            "$device" >"$directory/pretrained_finetune.log"
        printf 'STAGE4 pretrained_long_result passed=true device=%s model=fixture-model revision=fixture-revision length=272 window=256 splits=192,80 prompt_max_error=0 cached_max_error=0 tolerance=0.0004 cold_full_forward_ms=10 warm_full_forward_ms=9\n' \
            "$device" >"$directory/pretrained_long.log"
        for prefix in 16 64 256; do
            printf 'STAGE4 pretrained_cache_result passed=true device=%s model=fixture-model revision=fixture-revision batch=3 prefix=%d capacity=260 window=256 max_error=0 tolerance=0.0004 prefill_ms=4 reorder_ms=1 decode_ms=2 last_prefill_ms=1 prefill_max_error=0 full_logits=%d last_logits=12 prefill_slots=%d final_slots=%d decode_steps=4\n' \
                "$device" "$prefix" "$((prefix * 12))" "$prefix" "$((prefix + 4))"
        done >"$directory/pretrained-cache.log"
    fi
    seal "$directory"
)

gpu() {
    printf '{"gpu":"%s","capability":"%s","driver_api":"13.0","runtime":"12.6","nvrtc":"12.6","driver_release":"620.70.10","pci_bus_id":"%s"}\n' "$1" "$2" "$3"
}

matrix() {
    "$runner" scripts/candidate_matrix.lua "$candidate" "$@"
}

fail() {
    diagnostic=$1
    shift
    if matrix "$@" >"$scratch/stdout" 2>"$scratch/stderr"; then
        printf 'Expected matrix rejection with diagnostic %s\n' "$diagnostic" >&2
        exit 1
    fi
    test ! -s "$scratch/stdout"
    grep -F "$diagnostic" "$scratch/stderr" >/dev/null
}

set -- pretrained-inputs pretrained pretrained-contract pretrained_finetune pretrained_finetune-contract \
    pretrained_long pretrained_long-contract pretrained-cache pretrained-cache-contract
evidence macos-arm64 Darwin/arm64 test-ml test-rock test-cuda-bundle docs test-release fuzz release-corpus "$@"
evidence linux-x86_64 Linux/x86_64 test-ml test-rock test-cuda-bundle test-release fuzz release-corpus release-tokenizer
evidence cuda-t4 Linux/x86_64 gpu-identity test-cuda test-cuda-compile test-rock test-release release-corpus release-tokenizer
evidence cuda-bf16 Linux/x86_64 gpu-identity test-cuda test-cuda-compile cuda-bf16 test-rock test-release \
    release-corpus "$@"
evidence nccl-2 Linux/x86_64 gpu-identity test-cuda-context-parallel test-cuda-topology context-parallel-sweep
mac="$scratch/macos-arm64"
t4="$scratch/cuda-t4"
bf16="$scratch/cuda-bf16"
nccl="$scratch/nccl-2"
gpu 'NVIDIA Tesla T4' 7.5 '00000000:00:1E.0' >"$t4/gpu-identity.log"
gpu 'NVIDIA L4' 8.9 '00000000:01:00.0' >"$bf16/gpu-identity.log"
{
    gpu 'NVIDIA A10G' 8.6 '00000000:02:00.0'
    gpu 'NVIDIA A10G' 8.6 '00000000:03:00.0'
} >"$nccl/gpu-identity.log"
mkdir "$nccl/context-parallel"
cp_evidence="$nccl/context-parallel"
for mode in ring all_gather; do
    for partition in contiguous zigzag; do
        mode_log="$cp_evidence/$mode-$partition.log"
        for context in 1024 2048; do
            local_time=$((context / 2))
            dense_bytes=$((8 * local_time * context))
            case "$mode/$partition" in
                ring/*) score_bytes=$((dense_bytes / 2)) ;;
                all_gather/zigzag) score_bytes=$((dense_bytes * 2)) ;;
                *) score_bytes=$dense_bytes ;;
            esac
            for rank in 0 1; do
                case "$rank/$partition" in
                    0/contiguous) loss=1.75 ;;
                    1/contiguous) loss=2.25 ;;
                    0/zigzag) loss=2.125 ;;
                    1/zigzag) loss=1.875 ;;
                esac
                if [ "$rank" -eq 0 ]; then steps=2,8,3,2,8,3,2,8,3,2,8,3,2,8,3
                else steps=8,3,2,8,3,2,8,3,2,8,3,2,8,3,2; fi
                printf 'STAGE4 context_parallel rank=%s/2 mode=%s partition=%s context=%s local_time=%s warmup_updates=3 measured_updates=15 hidden=16 layers=2 loss=%s step_ms=3 collective_wait_ms=1 collective_wait_calls=30 cuda_allocated_before=19 cuda_reserved_before=23 cuda_peak_allocated=31 cuda_peak_reserved=47 local_score_bytes=%s dense_cp_score_bytes=%s step_samples_ms=%s wait_samples_ms=1,1,1,1,1,1,1,1,1,1,1,1,1,1,1\n' \
                    "$rank" "$mode" "$partition" "$context" "$local_time" "$loss" "$score_bytes" "$dense_bytes" "$steps"
            done
        done >"$mode_log"
        cat "$mode_log" >>"$cp_evidence/ranks.log"
    done
done
"$runner" benchmarks/stage4/context_parallel_report.lua "$cp_evidence/ranks.log" 1024,2048 2 >"$cp_evidence/report.jsonl"
for directory in "$t4" "$bf16" "$nccl"; do seal "$directory"; done

matrix >"$scratch/pending.json"
matrix "$mac" >"$scratch/one.json"
matrix "$mac" "$scratch/linux-x86_64" "$t4" "$bf16" "$nccl" >"$scratch/all.json"
"$runner" - "$scratch" <<'EOF'
local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
local function report(name)
    return json.decode(files.with_file(arg[1] .. "/" .. name .. ".json", "rb",
        function(file) return file:read("*a") end))
end
local pending, one, all = report("pending"), report("one"), report("all")
assert(not pending.complete and not one.complete and all.complete)
assert(one.profiles["macos-arm64"].status == "pass")
assert(one.profiles["macos-arm64"].package.artifact == "package/snowmoon-0.1.1-1.macosx-aarch64.rock")
assert(#one.profiles["macos-arm64"].package.build_id == 64)
assert(all.profiles["cuda-bf16"].package.artifact == "package/snowmoon-0.1.1-1.linux-x86_64.rock")
assert(all.profiles["nccl-2"].package == nil)
assert(one.profiles["linux-x86_64"].status == "pending")
assert(#all.profiles["nccl-2"].devices == 2 and all.profiles["cuda-bf16"].devices[1].gpu == "NVIDIA L4")
for name, profile in pairs(pending.profiles) do
    assert(profile.status == "pending" and all.profiles[name].status == "pass")
end
EOF

fail 'duplicate qualification profile' "$mac" "$mac"

bad="$scratch/bad"
cp -R "$mac" "$bad"
rm "$bad/qualification-status.tsv"
seal "$bad"
fail 'missing qualification completion record' "$bad"
printf 'profile\tmacos-arm64\nexit_status\t1\n' >"$bad/qualification-status.tsv"
seal "$bad"
fail 'qualification did not finish successfully' "$bad"
cp "$mac/qualification-status.tsv" "$bad/qualification-status.tsv"
printf ' \n' >>"$bad/source-candidate.json"
seal "$bad"
fail 'different candidate' "$bad"
cp "$mac/source-candidate.json" "$bad/source-candidate.json"

sed 's/Darwin\/arm64/Linux\/x86_64/' "$mac/candidate.tsv" >"$bad/candidate.tsv"
seal "$bad"
fail 'host does not match qualification profile' "$bad"
sed "s/$luajit_revision/$engine_revision/" "$mac/candidate.tsv" >"$bad/candidate.tsv"
seal "$bad"
fail 'uses a different LuaJIT pin' "$bad"
cp "$mac/candidate.tsv" "$bad/candidate.tsv"

sed '/^fuzz[[:space:]]/d' "$mac/gates.tsv" >"$bad/gates.tsv"
seal "$bad"
fail 'missing required passing gate' "$bad"
sed '/^pretrained-cache[[:space:]]/d' "$mac/gates.tsv" >"$bad/gates.tsv"
seal "$bad"
fail 'missing required passing gate for macos-arm64: pretrained-cache' "$bad"
sed 's/fuzz\.log/test-release.log/' "$mac/gates.tsv" >"$bad/gates.tsv"
seal "$bad"
fail 'expected a checksummed passing gate log' "$bad"
cp "$mac/gates.tsv" "$bad/gates.tsv"

rock_name=snowmoon-0.1.1-1.macosx-aarch64.rock
mv "$bad/package/$rock_name" "$scratch/retained.rock"
seal "$bad"
fail 'missing checksummed package' "$bad"
mv "$scratch/retained.rock" "$bad/package/$rock_name"
cp "$bad/package/$rock_name" "$bad/package/stale.rock"
seal "$bad"
fail 'unexpected additional release rock' "$bad"
rm "$bad/package/stale.rock"
sed "s/^PASS installed package archive SHA-256 .*/PASS installed package archive SHA-256 $manifest_digest/" \
    "$mac/test-release.log" >"$bad/test-release.log"
seal "$bad"
fail 'installed package digest differs' "$bad"
cp "$mac/test-release.log" "$bad/test-release.log"
sed "s/^PASS installed build identity [0-9a-f]*/PASS installed build identity $manifest_digest/" \
    "$mac/test-rock.log" >"$bad/test-rock.log"
seal "$bad"
fail 'installed build record differs' "$bad"
cp "$mac/test-rock.log" "$bad/test-rock.log"

reject_rock() (
    expected=$1
    package_root="$scratch/package-macosx-aarch64"
    rm "$bad/package/$rock_name"
    (cd "$package_root" && zip -q -r "$bad/package/$rock_name" bin doc lib lua rock_manifest snowmoon-0.1.1-1.rockspec)
    actual=$(digest "$bad/package/$rock_name")
    for gate in test-rock test-release; do
        sed "s/^PASS installed package archive SHA-256 .*/PASS installed package archive SHA-256 $actual/" \
            "$mac/$gate.log" >"$bad/$gate.log"
    done
    seal "$bad"
    fail "$expected" "$bad"
    cp "$mac/package/$rock_name" "$bad/package/$rock_name"
    cp "$mac/test-rock.log" "$mac/test-release.log" "$bad/"
)
package_root="$scratch/package-macosx-aarch64"
identity="$package_root/lua/snowmoon/build_identity.lua"
cp "$identity" "$scratch/build-identity.lua"
sed "s/source_checksum = \"$source_checksum\"/source_checksum = \"$manifest_digest\"/" "$scratch/build-identity.lua" >"$identity"
reject_rock 'package build identity differs from the candidate: source_checksum'
sed "s/^    id = .*/    id = \"$manifest_digest\",/" "$scratch/build-identity.lua" >"$identity"
reject_rock 'package build ID differs'
cp "$scratch/build-identity.lua" "$identity"
printf '%s\n' 'return os.exit(0)' >>"$identity"
reject_rock 'invalid package build identity format'
cp "$scratch/build-identity.lua" "$identity"
printf '%s\n' 'Changed runtime source' >>"$package_root/lua/snowmoon.lua"
reject_rock 'package source differs from the candidate: lua/snowmoon.lua'
cp "$scratch/engine/snowmoon.lua" "$package_root/lua/"
chmod -x "$package_root/bin/snowmoon"
reject_rock 'package launcher is not executable'
chmod +x "$package_root/bin/snowmoon"
cp "$scratch/package-linux-x86_64/lib/snowmoon/_dlpack.so" "$package_root/lib/snowmoon/_dlpack.so"
reject_rock 'wrong native package architecture'
cp "$package_root/lib/snowmoon/_metal.so" "$package_root/lib/snowmoon/_dlpack.so"
printf '%s\n' 'Unexpected runtime file' >"$package_root/lua/unexpected.lua"
reject_rock 'unexpected package member: lua/unexpected.lua'
rm "$package_root/lua/unexpected.lua"

reject_workload() {
    log=$1
    expression=$2
    message=$3
    sed "$expression" "$mac/$log.log" >"$bad/$log.log"
    seal "$bad"
    fail "$message" "$bad"
    cp "$mac/$log.log" "$bad/$log.log"
}
for workload in pretrained pretrained_finetune pretrained_long; do
    printf '%s\n' 'Synthetic gate fixture' >"$bad/$workload.log"
    seal "$bad"
    fail 'contains no Stage 4 result records' "$bad"
    cp "$mac/$workload.log" "$bad/$workload.log"
done
reject_workload pretrained 's/tokens=3 /tokens=2 /' 'token count differs from archived prompt'
reject_workload pretrained 's/revision=fixture-revision/revision=something-else/' 'model or revision mismatch'
reject_workload pretrained 's/device=cpu/device=cuda/' 'device did not match cpu'
reject_workload pretrained 's/ generated=true//' 'missing true generated'
reject_workload pretrained 's/padded_max_error=0 /padded_max_error=0.1 /' 'exceeds tolerance'
reject_workload pretrained 's/decode_tokens_per_sec=500/decode_tokens_per_sec=490/' 'throughput does not match'
reject_workload pretrained '/pretrained_timing_median_ms/d' 'missing timing record'
reject_workload pretrained 's/passed=true/passed=true invalid-token/' 'malformed Stage 4 field'
reject_workload pretrained_finetune 'p' 'duplicate Stage 4 record'
reject_workload pretrained_finetune 's/parameters=7 /parameters=8 /' 'parameter count differs from archived fixture'
reject_workload pretrained_finetune 's/fixture_loss=2.125 /fixture_loss=2.126 /' 'loss differs from archived fixture'
reject_workload pretrained_finetune 's/loss_error=0.0001 /loss_error=0 /' 'loss error disagrees with logged loss'
reject_workload pretrained_finetune 's/backward_ms=5 /backward_ms=0 /' 'must be a positive duration'
reject_workload pretrained_long 's/splits=192,80 /splits=200,72 /' 'length, window, or split differs from archived fixture'
reject_workload pretrained_long 's/window=256 /window=200 /' 'length, window, or split differs from archived fixture'
reject_workload pretrained_long 's/tolerance=0.0004 /tolerance=0.0005 /' 'widened the pinned pretrained_long tolerance'
cp "$mac/pretrained_finetune.log" "$bad/pretrained_long.log"
seal "$bad"
fail 'missing expected Stage 4 category' "$bad"
cp "$mac/pretrained_long.log" "$bad/pretrained_long.log"

sed '/prefix=256 /d' "$mac/pretrained-cache.log" >"$bad/pretrained-cache.log"
seal "$bad"
fail 'incomplete pretrained cache prefix coverage' "$bad"
sed 's/last_logits=12/last_logits=24/' "$mac/pretrained-cache.log" >"$bad/pretrained-cache.log"
seal "$bad"
fail 'pretrained cache prefill output budget differs' "$bad"
sed 's/decode_steps=4/decode_steps=3/' "$mac/pretrained-cache.log" >"$bad/pretrained-cache.log"
seal "$bad"
fail 'pretrained cache workload geometry changed' "$bad"
sed 's/prefill_max_error=0 /prefill_max_error=0.1 /' "$mac/pretrained-cache.log" >"$bad/pretrained-cache.log"
seal "$bad"
fail 'pretrained cache parity exceeds tolerance' "$bad"
cp "$mac/pretrained-cache.log" "$bad/pretrained-cache.log"
: >"$bad/fuzz.log"
seal "$bad"
fail 'empty required passing gate log' "$bad"
cp "$mac/fuzz.log" "$bad/fuzz.log"
printf '%s\n' 'Changed corpus' >"$bad/inputs/corpus.txt"
seal "$bad"
fail 'release corpus differs from the candidate pin' "$bad"
cp "$mac/inputs/corpus.txt" "$bad/inputs/corpus.txt"
printf '%s\n' 'Changed vocabulary' >"$bad/inputs/tinystories/vocab.json"
seal "$bad"
fail 'TinyStories input differs from the candidate pin: vocab.json' "$bad"
cp "$mac/inputs/tinystories/vocab.json" "$bad/inputs/tinystories/vocab.json"
sed '/^PASS cpu GPT-2/d' "$mac/test-release.log" >"$bad/test-release.log"
seal "$bad"
fail 'missing installed GPT-2 restart result' "$bad"
cp "$mac/test-release.log" "$bad/test-release.log"
printf '%s\n' 'Changed resume checkpoint' >>"$bad/checkpoint-replay/gpt2/resumed.chk"
seal "$bad"
fail 'missing or changed GPT-2 replay artifact: resumed.chk' "$bad"
cp "$mac/checkpoint-replay/gpt2/resumed.chk" "$bad/checkpoint-replay/gpt2/resumed.chk"
gpt2_good="$mac/checkpoint-replay/gpt2"
gpt2_bad="$bad/checkpoint-replay/gpt2"
rm "$gpt2_bad/partial.chk"
seal "$bad"
fail 'missing checksummed GPT-2 replay artifact: partial.chk' "$bad"
cp "$gpt2_good/full.chk" "$gpt2_bad/partial.chk"
seal "$bad"
fail 'GPT-2 replay checkpoint step differs' "$bad"
cp "$gpt2_good/partial.chk" "$gpt2_bad/partial.chk"

mutate_checkpoint() {
    "$runner" - "$gpt2_good/partial.chk" "$gpt2_bad/partial.chk" "$1" <<'EOF'
local files = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")
local checkpoint = files.with_file(arg[1], "rb", codec.read)
local action = arg[3]
if action == "loss" then
    checkpoint.training.last_loss = checkpoint.training.last_loss + 1
elseif action == "optimizer" then
    local _, moment = next(checkpoint.optimizer.states)
    moment.step = 1
else
    checkpoint.training.data_identity = "changed"
end
files.atomic_write(arg[2], function(file) codec.write(file, checkpoint) end, true)
EOF
    seal "$bad"
    fail "$2" "$bad"
    cp "$gpt2_good/partial.chk" "$gpt2_bad/partial.chk"
}
mutate_checkpoint loss 'GPT-2 replay checkpoint loss differs'
mutate_checkpoint optimizer 'GPT-2 replay optimizer step differs'
mutate_checkpoint data 'GPT-2 replay checkpoint input identity differs'

sed '1s/batch_starts=[^ ]*/batch_starts=1,2/' "$gpt2_good/full.updates" >"$gpt2_bad/full.updates"
cp "$gpt2_bad/full.updates" "$gpt2_bad/replayed.updates"
seal "$bad"
fail 'GPT-2 replay window differs from the pinned sampler' "$bad"
sed '1s/loss=.*/loss=nan/' "$gpt2_good/full.updates" >"$gpt2_bad/full.updates"
cp "$gpt2_bad/full.updates" "$gpt2_bad/replayed.updates"
seal "$bad"
fail 'invalid GPT-2 replay loss' "$bad"
cp "$gpt2_good/full.updates" "$gpt2_bad/full.updates"
cp "$gpt2_good/replayed.updates" "$gpt2_bad/replayed.updates"
printf '%s\n' 'step=8 loss=0.00000000' >"$gpt2_bad/full-final.log"
seal "$bad"
fail 'GPT-2 replay terminal records disagree' "$bad"
cp "$gpt2_good/full-final.log" "$gpt2_bad/full-final.log"
cp "$gpt2_good/initial/model.safetensors" "$gpt2_bad/full/model.safetensors"
cp "$gpt2_good/initial/model.safetensors" "$gpt2_bad/resumed/model.safetensors"
seal "$bad"
fail 'GPT-2 replay export differs from the final checkpoint' "$bad"
cp "$gpt2_good/full/model.safetensors" "$gpt2_bad/full/model.safetensors"
cp "$gpt2_good/resumed/model.safetensors" "$gpt2_bad/resumed/model.safetensors"
printf '%s\n' 'checkpoint' >"$gpt2_bad/full.chk"
cp "$gpt2_bad/full.chk" "$gpt2_bad/resumed.chk"
seal "$bad"
fail 'truncated checkpoint' "$bad"
cp "$gpt2_good/full.chk" "$gpt2_bad/full.chk"
cp "$gpt2_good/resumed.chk" "$gpt2_bad/resumed.chk"

sed 's/loss=.*/loss=2/' "$mac/checkpoint-replay/gpt2/resumed.updates" >"$bad/checkpoint-replay/gpt2/resumed.updates"
seal "$bad"
fail 'GPT-2 replay traces differ at the restart boundary' "$bad"
cp "$mac/checkpoint-replay/gpt2/resumed.updates" "$bad/checkpoint-replay/gpt2/resumed.updates"
for name in full.updates replayed.updates; do
    sed '/^update=8 /d' "$mac/checkpoint-replay/gpt2/$name" >"$bad/checkpoint-replay/gpt2/$name"
done
sed '/^update=8 /d' "$mac/checkpoint-replay/gpt2/resumed.updates" >"$bad/checkpoint-replay/gpt2/resumed.updates"
seal "$bad"
fail 'incomplete GPT-2 replay trace' "$bad"
for name in full.updates replayed.updates resumed.updates; do
    cp "$mac/checkpoint-replay/gpt2/$name" "$bad/checkpoint-replay/gpt2/$name"
done
seal "$bad"
printf '%s\n' altered >>"$bad/docs.log"
fail 'evidence checksum mismatch' "$bad"
cp "$mac/docs.log" "$bad/docs.log"
seal "$bad"
printf '%s  ./../macos-arm64/docs.log\n' "$(digest "$mac/docs.log")" >>"$bad/SHA256SUMS"
fail 'invalid evidence path' "$bad"
ln -s "$mac/docs.log" "$bad/alias.log"
seal "$bad"
printf '%s  ./alias.log\n' "$(digest "$mac/docs.log")" >>"$bad/SHA256SUMS"
fail 'expected a regular file' "$bad"

cp "$t4/test-release.log" "$scratch/t4-release.log"
sed 's/PASS cuda GPT-2/PASS cpu GPT-2/' "$scratch/t4-release.log" >"$t4/test-release.log"
seal "$t4"
fail 'missing installed GPT-2 restart result for cuda' "$t4"
cp "$scratch/t4-release.log" "$t4/test-release.log"
gpu 'NVIDIA L4' 8.9 '00000000:00:1E.0' >"$t4/gpu-identity.log"
seal "$t4"
fail 'cuda-t4 requires an NVIDIA T4' "$t4"
cp "$bf16/gates.tsv" "$scratch/bf16-gates.tsv"
sed '/^pretrained-cache[[:space:]]/d' "$scratch/bf16-gates.tsv" >"$bf16/gates.tsv"
seal "$bf16"
fail 'missing required passing gate for cuda-bf16: pretrained-cache' "$bf16"
cp "$scratch/bf16-gates.tsv" "$bf16/gates.tsv"
gpu 'NVIDIA A100-SXM4-40GB' 8.0 '00000000:01:00.0' >"$bf16/gpu-identity.log"
seal "$bf16"
fail 'cuda-bf16 requires an NVIDIA A10, A10G, or L4' "$bf16"
report="$nccl/context-parallel/report.jsonl"
mv "$report" "$scratch/report.jsonl"
seal "$nccl"
fail 'missing checksummed context parallel report' "$nccl"
sed '/"context":2048/d' "$scratch/report.jsonl" >"$report"
seal "$nccl"
fail 'incomplete context parallel qualification report' "$nccl"
mv "$scratch/report.jsonl" "$report"
raw="$cp_evidence/ranks.log"
cp "$raw" "$scratch/ranks.log"
cp "$report" "$scratch/report.jsonl"

reject_ranks() {
    sed "$1" "$scratch/ranks.log" >"$raw"
    seal "$nccl"
    fail "$2" "$nccl"
    cp "$scratch/ranks.log" "$raw"
}
reject_ranks 's/^STAGE4 context_parallel .*/Synthetic rank log/' 'missing context parallel measurements'
reject_ranks '/rank=1\/2 mode=ring partition=zigzag context=1024 /d' 'missing rank in ring/zigzag'
reject_ranks 's/warmup_updates=3 /warmup_updates=4 /' 'qualification update budget differs'
reject_ranks 's/hidden=16 /hidden=32 /' 'qualification model shape differs'
reject_ranks 's/local_score_bytes=[0-9]* /local_score_bytes=1 /' 'score budget differs'
reject_ranks 's/cuda_reserved_before=23 /cuda_reserved_before=18 /' 'inconsistent context parallel timing or memory'
reject_ranks 's/loss=2.125 /loss=3.125 /' 'context parallel loss parity failure'
reject_ranks 's/step_samples_ms=8,3,2,8,3,2,8,3,2,8,3,2,8,3,2 /step_samples_ms=2,8,3,2,8,3,2,8,3,2,8,3,2,8,3 /' \
    'qualification report differs from raw ranks'
sed 's/"median_of_slowest_update_ms":8/"median_of_slowest_update_ms":3/' "$scratch/report.jsonl" >"$report"
seal "$nccl"
fail 'qualification report differs from raw ranks' "$nccl"
cp "$scratch/report.jsonl" "$report"
sed 's/"max_rank_reserved_bytes":47/"max_rank_reserved_bytes":48/' "$scratch/report.jsonl" >"$report"
seal "$nccl"
fail 'qualification report differs from raw ranks' "$nccl"
cp "$scratch/report.jsonl" "$report"
sed -n '1p' "$scratch/report.jsonl" >>"$report"
seal "$nccl"
fail 'repeated context parallel qualification row' "$nccl"
awk '{ rows[NR] = $0 } END { for (i = NR; i >= 1; i--) print rows[i] }' "$scratch/report.jsonl" >"$report"
seal "$nccl"
matrix "$nccl" >"$scratch/reordered.json"
cp "$scratch/report.jsonl" "$report"

mv "$cp_evidence/ring-contiguous.log" "$scratch/ring-contiguous.log"
seal "$nccl"
fail 'missing checksummed context parallel mode log' "$nccl"
printf '%s\n' 'Unexpected collector output' >"$cp_evidence/ring-contiguous.log"
seal "$nccl"
fail 'combined context parallel rank log differs' "$nccl"
mv "$scratch/ring-contiguous.log" "$cp_evidence/ring-contiguous.log"
cp "$cp_evidence/ring-contiguous.log" "$scratch/ring-contiguous.log"
cp "$cp_evidence/ring-zigzag.log" "$cp_evidence/ring-contiguous.log"
cp "$scratch/ring-contiguous.log" "$cp_evidence/ring-zigzag.log"
cat "$cp_evidence/ring-contiguous.log" "$cp_evidence/ring-zigzag.log" \
    "$cp_evidence/all_gather-contiguous.log" "$cp_evidence/all_gather-zigzag.log" >"$raw"
seal "$nccl"
fail 'mode log contains a different workload' "$nccl"
cp "$cp_evidence/ring-contiguous.log" "$cp_evidence/ring-zigzag.log"
cp "$scratch/ring-contiguous.log" "$cp_evidence/ring-contiguous.log"
cp "$scratch/ranks.log" "$raw"
{
    gpu 'NVIDIA A10G' 8.6 '00000000:03:00.0'
    gpu 'NVIDIA A10G' 8.6 '0000:03:00.0'
} >"$nccl/gpu-identity.log"
seal "$nccl"
fail 'repeats a physical PCI device' "$nccl"

printf '%s\n' altered >>"$candidate/engine.tar.gz"
fail 'candidate archive checksum mismatch'
echo 'PASS candidate evidence matrix with synthetic CPU and GPU records, completeness checks, and evidence rejection'
