#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
#
# Run focused checks, structural gates, and optionally full CPU/docs gates.
# Usage: scripts/verify.sh [--full] [--release] [--pretrained] [--evidence DIR] [-- command...]

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
FULL=0
RELEASE=0
PRETRAINED=0
PRETRAINED_DEVICE=${SNOWMOON_PRETRAINED_DEVICE:-cpu}
EVIDENCE=
SNAPSHOTS=
MODAL_COMMAND=
MODAL_PATHS=
MODAL_TIMEOUT=160
while [ "$#" -gt 0 ]; do
    case "$1" in
        --full) FULL=1; shift ;;
        --release) RELEASE=1; shift ;;
        --pretrained) PRETRAINED=1; shift ;;
        --evidence) [ "$#" -ge 2 ] || { echo "missing evidence directory" >&2; exit 2; }; EVIDENCE=$2; shift 2 ;;
        --snapshot) [ "$#" -ge 2 ] || { echo "missing snapshot path" >&2; exit 2; }; SNAPSHOTS="$SNAPSHOTS $2"; shift 2 ;;
        --modal) [ "$#" -ge 2 ] || { echo "missing modal command" >&2; exit 2; }; MODAL_COMMAND=$2; shift 2 ;;
        --modal-timeout) [ "$#" -ge 2 ] || { echo "missing modal timeout" >&2; exit 2; }; MODAL_TIMEOUT=$2; shift 2 ;;
        --modal-path) [ "$#" -ge 2 ] || { echo "missing modal path" >&2; exit 2; }; MODAL_PATHS="$MODAL_PATHS $2"; shift 2 ;;
        --) shift; break ;;
        *) echo "usage: $0 [--full] [--release] [--pretrained] [--evidence DIR] [--snapshot PATH]... [--modal COMMAND] [--modal-path PATH]... [-- command...]" >&2; exit 2 ;;
    esac
done
if [ "$PRETRAINED" -eq 1 ]; then
    case "$PRETRAINED_DEVICE" in cpu|cuda) ;; *) echo 'Expected cpu or cuda for SNOWMOON_PRETRAINED_DEVICE' >&2; exit 2 ;; esac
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
{
    printf 'engine_revision\t%s\n' "${SNOWMOON_ENGINE_REVISION:-$(revision "$ROOT")}"
    printf 'docs_revision\t%s\n' "$SNOWMOON_DOCS_REVISION"
    printf 'luajit_revision\t%s\n' "$(cat "$ROOT/third-party/luajit.commit")"
    printf 'host\t%s/%s\n' "$(uname -s)" "$(uname -m)"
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

if [ "$FULL" -eq 1 ]; then
    run_log test-ml make test-ml
    run_log test-rock make test-rock
    run_log test-cuda-bundle make test-cuda-bundle
    if [ -d "$docs" ]; then
        run_log docs check_docs
    else
        record docs skip -
        echo "SKIP docs: paired checkout is unavailable at $docs"
    fi
fi

if [ "$PRETRAINED" -eq 1 ]; then
    run_log pretrained-inputs "$LJ" benchmarks/stage4/verify_tinystories.lua build/pretrained/tinystories-1m benchmarks/stage4
    for workload in pretrained pretrained_finetune pretrained_long; do
        run_log "$workload" "$LJ" "benchmarks/stage4/$workload.lua" "$PRETRAINED_DEVICE"
        run_log "$workload-contract" "$LJ" benchmarks/stage4/regression.lua check \
            "$LOG_DIR/$workload.log" "$LOG_DIR/$workload.log" 0
    done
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
    corpus=${RELEASE_CORPUS:-build/tiny-shakespeare.txt}
    if [ ! -f "$ROOT/$corpus" ] && [ ! -f "$corpus" ]; then
        record test-release fail -
        echo "Missing release corpus: $corpus" >&2
        exit 1
    fi
    run_log test-release make test-release RELEASE_DEVICE="$device" RELEASE_CORPUS="$corpus"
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
if command -v sha256sum >/dev/null 2>&1; then
    set -- sha256sum
else
    set -- shasum -a 256
fi
(cd "$EVIDENCE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 "$@" > SHA256SUMS)
echo "Logs: $LOG_DIR"
