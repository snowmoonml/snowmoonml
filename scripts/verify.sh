#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
#
# Run focused checks, structural gates, and optionally full CPU/docs gates.
# Usage: scripts/verify.sh [--profile NAME] [--full] [--release] [--pretrained] [--evidence DIR] [-- command...]

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
FULL=0
RELEASE=0
PRETRAINED=0
PRETRAINED_DEVICE=${SNOWMOON_PRETRAINED_DEVICE:-cpu}
PRETRAINED_BASELINE=${SNOWMOON_PRETRAINED_BASELINE:-}
PRETRAINED_ALLOWANCE=${SNOWMOON_PRETRAINED_ALLOWANCE:-0}
PROFILE=
GPU_COUNT=0
PARALLEL_DOCS=${SNOWMOON_VERIFY_PARALLEL_DOCS:-0}
docs_pid=
EVIDENCE=
SNAPSHOTS=
MODAL_COMMAND=
MODAL_PATHS=
MODAL_TIMEOUT=160
while [ "$#" -gt 0 ]; do
    case "$1" in
        --profile)
            [ "$#" -ge 2 ] && [ -z "$PROFILE" ] && [ -n "$2" ] || { echo 'Expected one qualification profile' >&2; exit 2; }
            PROFILE=$2
            shift 2 ;;
        --full) FULL=1; shift ;;
        --release) RELEASE=1; shift ;;
        --pretrained) PRETRAINED=1; shift ;;
        --evidence) [ "$#" -ge 2 ] || { echo "missing evidence directory" >&2; exit 2; }; EVIDENCE=$2; shift 2 ;;
        --snapshot) [ "$#" -ge 2 ] || { echo "missing snapshot path" >&2; exit 2; }; SNAPSHOTS="$SNAPSHOTS $2"; shift 2 ;;
        --modal) [ "$#" -ge 2 ] || { echo "missing modal command" >&2; exit 2; }; MODAL_COMMAND=$2; shift 2 ;;
        --modal-timeout) [ "$#" -ge 2 ] || { echo "missing modal timeout" >&2; exit 2; }; MODAL_TIMEOUT=$2; shift 2 ;;
        --modal-path) [ "$#" -ge 2 ] || { echo "missing modal path" >&2; exit 2; }; MODAL_PATHS="$MODAL_PATHS $2"; shift 2 ;;
        --) shift; break ;;
        *) echo "usage: $0 [--profile NAME] [--full] [--release] [--pretrained] [--evidence DIR] [--snapshot PATH]... [--modal COMMAND] [--modal-path PATH]... [-- command...]" >&2; exit 2 ;;
    esac
done
host="$(uname -s)/$(uname -m)"
case "$PROFILE" in
    '') ;;
    macos-arm64)
        expected_host=Darwin/arm64; FULL=1; RELEASE=1; PRETRAINED=1
        PRETRAINED_DEVICE=cpu; RELEASE_DEVICE=cpu; export ROCK_DEVICE=cpu ;;
    linux-x86_64)
        expected_host=Linux/x86_64; FULL=1; RELEASE=1
        PRETRAINED_DEVICE=cpu; RELEASE_DEVICE=cpu; export ROCK_DEVICE=cpu ;;
    cuda-t4)
        expected_host=Linux/x86_64; GPU_COUNT=1; RELEASE=1; PRETRAINED_DEVICE=cuda; RELEASE_DEVICE=cuda ;;
    cuda-bf16)
        expected_host=Linux/x86_64; GPU_COUNT=1; RELEASE=1; PRETRAINED=1
        PRETRAINED_DEVICE=cuda; RELEASE_DEVICE=cuda ;;
    nccl-2) expected_host=Linux/x86_64; GPU_COUNT=2; PRETRAINED_DEVICE=cuda ;;
    *) echo "Unknown qualification profile: $PROFILE" >&2; exit 2 ;;
esac
case "$PARALLEL_DOCS" in
    0|1) ;;
    *) echo 'SNOWMOON_VERIFY_PARALLEL_DOCS must be 0 or 1' >&2; exit 2 ;;
esac
if [ -n "$PROFILE" ]; then
    if [ "$host" != "$expected_host" ]; then
        echo "Qualification profile $PROFILE requires $expected_host, found $host" >&2
        exit 2
    fi
    if [ -z "${SNOWMOON_CANDIDATE_MANIFEST:-}" ]; then
        echo 'Run named profiles from an extracted candidate using make qualify-candidate' >&2
        exit 2
    fi
fi
if [ "$GPU_COUNT" -gt 0 ] && [ "$FULL" -eq 1 ]; then
    echo 'Use a separate CPU profile for the full CPU and docs suite' >&2
    exit 2
fi
if [ "$PRETRAINED" -eq 1 ]; then
    case "$PRETRAINED_DEVICE" in cpu|cuda) ;; *) echo 'Expected cpu or cuda for SNOWMOON_PRETRAINED_DEVICE' >&2; exit 2 ;; esac
    if [ -n "$PRETRAINED_BASELINE" ]; then
        PRETRAINED_BASELINE=$(CDPATH= cd -- "$PRETRAINED_BASELINE" && pwd -P)
    fi
fi
if [ -z "$EVIDENCE" ]; then
    EVIDENCE=$(mktemp -d "${TMPDIR:-/tmp}/snowmoon-verify.XXXXXX")
fi
mkdir -p "$EVIDENCE"
EVIDENCE=$(CDPATH= cd -- "$EVIDENCE" && pwd)
LJ="$ROOT/build/luajit/$(cat "$ROOT/third-party/luajit.commit")/install/bin/luajit"
export LJ
export LUA_PATH="$ROOT/?.lua;$ROOT/?/init.lua;;"
LOG_DIR=$EVIDENCE
if ! (set -C; : > "$LOG_DIR/candidate.tsv"); then
    echo "Evidence directory already contains a verification run: $LOG_DIR" >&2
    exit 2
fi

file_checksum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"
    else shasum -a 256 < "$1"
    fi
}

finish() {
    status=$?
    trap - EXIT
    if [ -n "$docs_pid" ]; then
        if ! finish_docs && [ "$status" -eq 0 ]; then status=1; fi
    fi
    if [ -n "$PROFILE" ]; then
        if ! printf 'profile\t%s\nexit_status\t%s\n' "$PROFILE" "$status" > "$LOG_DIR/qualification-status.tsv"; then
            status=1
        fi
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        set -- sha256sum
    else
        set -- shasum -a 256
    fi
    if ! (cd "$LOG_DIR" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 "$@" > SHA256SUMS); then
        echo "Could not checksum verification evidence: $LOG_DIR" >&2
        if [ "$status" -eq 0 ]; then status=1; fi
    fi
    echo "Logs: $LOG_DIR"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

docs=${SNOWMOON_DOCS_ROOT:-"$ROOT/../snowmoon-docs"}
if [ -d "$docs" ]; then docs=$(CDPATH= cd -- "$docs" && pwd -P); fi
is_checkout() {
    [ "$(git -C "$1" rev-parse --show-toplevel 2>/dev/null || true)" = "$1" ]
}
revision() {
    if ! is_checkout "$1"; then printf '%s\n' unrecorded; return; fi
    revision_value=$(git -C "$1" rev-parse HEAD 2>/dev/null) || { printf '%s\n' unrecorded; return; }
    if [ -n "$(git -C "$1" status --porcelain)" ]; then revision_value="$revision_value-dirty"; fi
    printf '%s\n' "$revision_value"
}
export SNOWMOON_DOCS_REVISION=${SNOWMOON_DOCS_REVISION:-$(revision "$docs")}
export SNOWMOON_ENGINE_REVISION=${SNOWMOON_ENGINE_REVISION:-$(revision "$ROOT")}
if [ -n "${SNOWMOON_CANDIDATE_MANIFEST:-}" ]; then
    cp "$SNOWMOON_CANDIDATE_MANIFEST" "$LOG_DIR/source-candidate.json"
fi
{
    printf 'engine_revision\t%s\n' "$SNOWMOON_ENGINE_REVISION"
    printf 'docs_revision\t%s\n' "$SNOWMOON_DOCS_REVISION"
    printf 'luajit_revision\t%s\n' "$(cat "$ROOT/third-party/luajit.commit")"
    printf 'host\t%s\n' "$host"
    printf 'host_kernel\t%s\n' "$(uname -r)"
    if [ -n "$PROFILE" ]; then printf 'qualification_profile\t%s\n' "$PROFILE"; fi
    if [ -f "$LOG_DIR/source-candidate.json" ]; then
        digest=$(file_checksum "$LOG_DIR/source-candidate.json")
        printf 'candidate_manifest_sha256\t%s\n' "${digest%% *}"
    fi
    printf 'started_utc\t%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
} > "$LOG_DIR/candidate.tsv"
printf 'gate\tstatus\tlog\n' > "$LOG_DIR/gates.tsv"

record() {
    printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$LOG_DIR/gates.tsv"
}

run_log() {
    name=$1
    shift
    log="$LOG_DIR/$name.log"
    if ! (cd "$ROOT" && "$@") > "$log" 2>&1; then
        record "$name" fail "$name.log"
        echo "FAIL $name (see $log)" >&2
        tail -60 "$log" >&2
        exit 1
    fi
    record "$name" pass "$name.log"
    echo "PASS $name"
}

if [ ! -x "$LJ" ]; then run_log luajit make luajit; fi

stage_release_corpus() (
    expected=$(cat "$ROOT/examples/tiny_gpt/shakespeare.sha256")
    test -f "$1" || { echo "Missing release corpus: $1" >&2; exit 1; }
    cp -- "$1" "$2" || exit 1
    digest=$(file_checksum "$2") || exit 1
    if [ "${digest%% *}" != "$expected" ]; then
        printf 'SHA-256 mismatch for %s\n' "$1" >&2
        exit 1
    fi
    printf '%s  corpus.txt\n' "$expected"
)

if [ "$RELEASE" -eq 1 ] || [ "$PRETRAINED" -eq 1 ]; then mkdir "$LOG_DIR/inputs"; fi
if [ "$RELEASE" -eq 1 ]; then
    corpus="$LOG_DIR/inputs/corpus.txt"
    source_corpus=${RELEASE_CORPUS:-build/tiny-shakespeare.txt}
    run_log release-corpus stage_release_corpus "$source_corpus" "$corpus"
fi
if [ "$PRETRAINED" -eq 1 ] || { [ "$RELEASE" -eq 1 ] && [ -n "$PROFILE" ]; }; then
    model_dir="$LOG_DIR/inputs/tinystories"
    model_source=${SNOWMOON_TINYSTORIES_DIR:-build/pretrained/tinystories-1m}
    if [ "$PRETRAINED" -eq 1 ]; then
        run_log pretrained-inputs "$LJ" benchmarks/stage4/verify_tinystories.lua "$model_source" \
            benchmarks/stage4 --stage-model "$model_dir"
    else
        run_log release-tokenizer "$LJ" benchmarks/stage4/verify_tinystories.lua "$model_source" \
            benchmarks/stage4 --stage-tokenizer "$model_dir"
    fi
    if [ "$RELEASE" -eq 1 ] && [ -n "$PROFILE" ]; then
        export SNOWMOON_RELEASE_GPT2_TOKENIZER="$model_dir"
    fi
fi

gpu_identity() (
    test -n "$first_gpu" || { echo 'No CUDA device selected' >&2; exit 1; }
    releases=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits) || exit 1
    release=$(printf '%s\n' "$releases" | LC_ALL=C sort -u) || exit 1
    identity=$(CUDA_VISIBLE_DEVICES="$first_gpu" "$LJ" scripts/qualify_gpu.lua "$PROFILE" "$release") || exit 1
    printf '%s\n' "$identity"
    if [ "$GPU_COUNT" -eq 2 ]; then
        test -n "$second_gpu" || { echo 'NCCL qualification requires two visible CUDA devices' >&2; exit 1; }
        CUDA_VISIBLE_DEVICES="$second_gpu" "$LJ" scripts/qualify_gpu.lua "$PROFILE" "$release" "$identity"
    fi
)

if [ "$GPU_COUNT" -gt 0 ]; then
    visible=${CUDA_VISIBLE_DEVICES-0,1}
    first_gpu=${visible%%,*}
    second_gpu=$(printf '%s\n' "$visible" | cut -s -d, -f2)
    run_log gpu-identity gpu_identity
    CUDA_VISIBLE_DEVICES=$first_gpu
    if [ "$GPU_COUNT" -eq 2 ]; then CUDA_VISIBLE_DEVICES="$first_gpu,$second_gpu"; fi
    export CUDA_VISIBLE_DEVICES
fi

index=0
for command in "$@"; do
    index=$((index + 1))
    log="$LOG_DIR/focused-$index.log"
    if ! (cd "$ROOT" && sh -eu -c "$command") > "$log" 2>&1; then
        record "focused-$index" fail "focused-$index.log"
        echo "FAIL focused-$index (see $log)" >&2
        tail -60 "$log" >&2
        exit 1
    fi
    record "focused-$index" pass "focused-$index.log"
    echo "PASS focused-$index"
done

run_log layers "$LJ" tests/layers.lua
run_log rockspec-coverage "$LJ" tests/release/rockspec_coverage.lua
if is_checkout "$ROOT"; then
    run_log git-diff-check git diff --check
else
    record git-diff-check skip -
fi

check_docs() (
    cd "$docs" && node --version && pnpm --version && pnpm build &&
        pnpm check:docs && pnpm check:engine "$ROOT"
)

finish_docs() {
    if wait "$docs_pid"; then
        docs_pid=
        record docs pass docs.log
        echo 'PASS docs'
    else
        docs_pid=
        record docs fail docs.log
        echo "FAIL docs (see $LOG_DIR/docs.log)" >&2
        tail -60 "$LOG_DIR/docs.log" >&2
        return 1
    fi
}

checked_rock=0
if [ "$FULL" -eq 1 ]; then
    if [ "$PARALLEL_DOCS" -eq 1 ] && [ "$PROFILE" != linux-x86_64 ] && [ -d "$docs" ]; then
        check_docs >"$LOG_DIR/docs.log" 2>&1 &
        docs_pid=$!
    fi
    run_log test-ml make test-ml
    if [ "$RELEASE" -eq 1 ]; then
        run_log test-rock env SNOWMOON_RELEASE_SAVE_ROCK="$LOG_DIR/package" make test-rock
        checked_rock=1
    else
        run_log test-rock make test-rock
    fi
    run_log test-cuda-bundle make test-cuda-bundle
    if [ -n "$docs_pid" ]; then
        finish_docs
    elif [ "$PROFILE" = linux-x86_64 ]; then
        record docs skip -
    elif [ -d "$docs" ]; then
        run_log docs check_docs
    else
        record docs skip -
        echo "SKIP docs: paired checkout is unavailable at $docs"
    fi
fi
case "$PROFILE" in
    macos-arm64|linux-x86_64)
        run_log fuzz make fuzz FUZZ_DEVICE=cpu FUZZ_SEEDS=32 FUZZ_ROUNDS=24 FUZZ_START=9137 ;;
    cuda-t4|cuda-bf16)
        run_log test-cuda-compile make test-cuda-compile
        run_log test-cuda make test-cuda
        if [ "$PROFILE" = cuda-bf16 ]; then
            run_log cuda-bf16 "$LJ" -e 'require("tests.core.bfloat16")("cuda")'
        fi
        run_log test-rock env SNOWMOON_RELEASE_SAVE_ROCK="$LOG_DIR/package" make test-rock ROCK_DEVICE=cuda
        checked_rock=1 ;;
    nccl-2)
        run_log test-cuda-context-parallel make test-cuda-context-parallel
        run_log test-cuda-topology make test-cuda-topology
        run_log context-parallel-sweep env SNOWMOON_CP_CONTEXTS=1024,2048 SNOWMOON_CP_WARMUP=3 \
            SNOWMOON_CP_UPDATES=15 sh benchmarks/stage4/context_parallel_sweep.sh "$LJ" "$LOG_DIR/context-parallel" ;;
esac

if [ "$PRETRAINED" -eq 1 ]; then
    for workload in pretrained pretrained_finetune pretrained_long; do
        if [ -n "$PRETRAINED_BASELINE" ]; then
            mkdir -p "$LOG_DIR/accepted"
            run_log "$workload-baseline" cp "$PRETRAINED_BASELINE/$workload.log" "$LOG_DIR/accepted/$workload.log"
            run_log "$workload-baseline-contract" "$LJ" benchmarks/stage4/regression.lua validate \
                "$LOG_DIR/accepted/$workload.log" "$workload" "$PRETRAINED_DEVICE"
        fi
        run_log "$workload" "$LJ" "benchmarks/stage4/$workload.lua" "$PRETRAINED_DEVICE" "$model_dir"
        run_log "$workload-contract" "$LJ" benchmarks/stage4/regression.lua validate \
            "$LOG_DIR/$workload.log" "$workload" "$PRETRAINED_DEVICE"
        if [ -n "$PRETRAINED_BASELINE" ]; then
            run_log "$workload-regression" "$LJ" benchmarks/stage4/regression.lua check \
                "$LOG_DIR/accepted/$workload.log" "$LOG_DIR/$workload.log" "$PRETRAINED_ALLOWANCE"
        fi
    done
    run_log pretrained-cache "$LJ" benchmarks/stage4/pretrained_cache.lua "$PRETRAINED_DEVICE" "$model_dir"
    run_log pretrained-cache-contract "$LJ" benchmarks/stage4/regression.lua validate-cache \
        "$LOG_DIR/pretrained-cache.log" "$PRETRAINED_DEVICE"
fi

if [ -n "$MODAL_COMMAND" ]; then
    log="$LOG_DIR/modal.log"
    if ! (
        cd "$ROOT"
        set -- --timeout "$MODAL_TIMEOUT"
        for path in $MODAL_PATHS; do set -- "$@" --path "$path"; done
        set -- "$@" --command "$MODAL_COMMAND"
        MODAL_PROFILE=${MODAL_PROFILE:-default} node scripts/modal_probe.cjs "$@"
    ) > "$log" 2>&1; then
        record modal fail modal.log
        echo "FAIL modal (see $log)" >&2
        tail -60 "$log" >&2
        exit 1
    fi
    record modal pass modal.log
    echo "PASS modal"
fi

if [ "$RELEASE" -eq 1 ]; then
    device=${RELEASE_DEVICE:-cpu}
    if [ -n "${SNOWMOON_RELEASE_ASR_INPUTS:-}" ] && [ -z "${SNOWMOON_RELEASE_LIBTORCH:-}" ]; then
        record reference-ctc fail -
        echo 'Set SNOWMOON_RELEASE_LIBTORCH for the requested ASR comparison' >&2
        exit 1
    fi
    if [ -n "${SNOWMOON_RELEASE_LIBTORCH:-}" ]; then
        mkdir "$LOG_DIR/external"
        SNOWMOON_RELEASE_DLPACK_BRIDGE="$LOG_DIR/external/dlpack-bridge.so"
        run_log external-dlpack-build sh scripts/build_libtorch_bridge.sh "$SNOWMOON_RELEASE_LIBTORCH" \
            tests/interop/dlpack_libtorch.cpp "$SNOWMOON_RELEASE_DLPACK_BRIDGE"
        digest=$(file_checksum "$SNOWMOON_RELEASE_DLPACK_BRIDGE")
        SNOWMOON_RELEASE_DLPACK_SHA256=${digest%% *}
        export SNOWMOON_RELEASE_DLPACK_BRIDGE SNOWMOON_RELEASE_DLPACK_SHA256
        if [ "$device" = cpu ]; then
            run_log reference-dlrm sh scripts/verify_cpu_reference.sh "$LJ" dlrm \
                "$LOG_DIR/external/dlrm" "$SNOWMOON_RELEASE_LIBTORCH"
            run_log reference-dlrm-restart sh scripts/verify_cpu_reference.sh "$LJ" dlrm-restart \
                "$LOG_DIR/external/dlrm-restart"
            if [ -n "${SNOWMOON_RELEASE_ASR_INPUTS:-}" ]; then
                run_log reference-ctc sh scripts/verify_cpu_reference.sh "$LJ" ctc \
                    "$LOG_DIR/external/ctc" "$SNOWMOON_RELEASE_LIBTORCH" "$SNOWMOON_RELEASE_ASR_INPUTS"
            fi
        fi
    fi
    if [ "$checked_rock" -eq 1 ]; then
        set -- "$LOG_DIR/package/"*.rock
        if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
            record test-release fail -
            echo "Expected one checked package in $LOG_DIR/package" >&2
            exit 1
        fi
        archive=$1
        digest=$(file_checksum "$archive")
        run_log test-release env SNOWMOON_RELEASE_ROCK_SHA256="${digest%% *}" \
            SNOWMOON_RELEASE_REPLAY_DIR="$LOG_DIR/checkpoint-replay" \
            make test-release RELEASE_ROCK="$archive" RELEASE_DEVICE="$device" RELEASE_CORPUS="$corpus"
    else
        run_log test-release env SNOWMOON_RELEASE_SAVE_ROCK="$LOG_DIR/package" \
            SNOWMOON_RELEASE_REPLAY_DIR="$LOG_DIR/checkpoint-replay" \
            make test-release RELEASE_DEVICE="$device" RELEASE_CORPUS="$corpus"
    fi
fi
for path in $SNAPSHOTS; do
    src="$ROOT/$path"
    dest="$EVIDENCE/recovery/$path"
    if [ -d "$src" ]; then
        mkdir -p "$dest"
        cp -R "$src/." "$dest/"
    else
        mkdir -p "$(dirname "$dest")"
        cp "$src" "$dest"
    fi
done
