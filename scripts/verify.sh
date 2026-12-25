#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
#
# Run focused checks, structural gates, and optionally full CPU/docs gates.
# Usage: scripts/verify.sh [--full] [--evidence DIR] [-- command...]

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
FULL=0
RELEASE=0
EVIDENCE=
SNAPSHOTS=
MODAL_COMMAND=
MODAL_PATHS=
MODAL_TIMEOUT=160
while [ "$#" -gt 0 ]; do
    case "$1" in
        --full) FULL=1; shift ;;
        --release) RELEASE=1; shift ;;
        --evidence) [ "$#" -ge 2 ] || { echo "missing evidence directory" >&2; exit 2; }; EVIDENCE=$2; shift 2 ;;
        --snapshot) [ "$#" -ge 2 ] || { echo "missing snapshot path" >&2; exit 2; }; SNAPSHOTS="$SNAPSHOTS $2"; shift 2 ;;
        --modal) [ "$#" -ge 2 ] || { echo "missing modal command" >&2; exit 2; }; MODAL_COMMAND=$2; shift 2 ;;
        --modal-timeout) [ "$#" -ge 2 ] || { echo "missing modal timeout" >&2; exit 2; }; MODAL_TIMEOUT=$2; shift 2 ;;
        --modal-path) [ "$#" -ge 2 ] || { echo "missing modal path" >&2; exit 2; }; MODAL_PATHS="$MODAL_PATHS $2"; shift 2 ;;
        --) shift; break ;;
        *) echo "usage: $0 [--full] [--release] [--evidence DIR] [--snapshot PATH]... [--modal COMMAND] [--modal-path PATH]... [-- command...]" >&2; exit 2 ;;
    esac
done
if [ -z "$EVIDENCE" ]; then
    EVIDENCE=$(mktemp -d "${TMPDIR:-/tmp}/snowmoon-verify.XXXXXX")
fi
mkdir -p "$EVIDENCE"
LJ=$(ls "$ROOT"/build/luajit/*/install/bin/luajit | head -1)
export LJ
export LUA_PATH="$ROOT/?.lua;$ROOT/?/init.lua;;"
LOG_DIR=$EVIDENCE
mkdir -p "$LOG_DIR"

run_log() {
    name=$1
    shift
    log="$LOG_DIR/$name.log"
    if ! (cd "$ROOT" && "$@") > "$log" 2>&1; then
        echo "FAIL $name (see $log)" >&2
        tail -60 "$log" >&2
        exit 1
    fi
    echo "PASS $name"
}

index=0
for command in "$@"; do
    index=$((index + 1))
    log="$LOG_DIR/focused-$index.log"
    if ! (cd "$ROOT" && sh -eu -c "$command") > "$log" 2>&1; then
        echo "FAIL focused-$index (see $log)" >&2
        tail -60 "$log" >&2
        exit 1
    fi
    echo "PASS focused-$index"
done

run_log layers "$LJ" tests/layers.lua
run_log rockspec-coverage "$LJ" tests/release/rockspec_coverage.lua
if ! (cd "$ROOT" && git diff --check) > "$LOG_DIR/git-diff-check.log" 2>&1; then
    echo "FAIL git-diff-check" >&2
    tail -30 "$LOG_DIR/git-diff-check.log" >&2
    exit 1
fi
echo "PASS git-diff-check"

if [ "$FULL" -eq 1 ]; then
    run_log test-ml make test-ml
    run_log test-rock make test-rock
    docs="$ROOT/../snowmoon-docs"
    if [ -d "$docs" ]; then
        if ! (cd "$docs" && node scripts/check-docs.mjs && node scripts/check-docs.mjs --engine "$ROOT") \
            > "$LOG_DIR/docs.log" 2>&1; then
            echo "FAIL docs (see $LOG_DIR/docs.log)" >&2
            tail -60 "$LOG_DIR/docs.log" >&2
            exit 1
        fi
        echo "PASS docs"
    fi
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
        echo "FAIL modal (see $log)" >&2
        tail -60 "$log" >&2
        exit 1
    fi
    echo "PASS modal"
fi

if [ "$RELEASE" -eq 1 ]; then
    device=${RELEASE_DEVICE:-cpu}
    corpus=${RELEASE_CORPUS:-build/tiny-shakespeare.txt}
    if [ ! -f "$ROOT/$corpus" ] && [ ! -f "$corpus" ]; then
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
if [ -n "$SNAPSHOTS" ]; then
    (cd "$EVIDENCE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS)
fi
echo "Logs: $LOG_DIR"
