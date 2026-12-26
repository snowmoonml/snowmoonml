#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
#
# Export every graph from tests/jit/onnx_export_test.lua and validate the
# serialized files with onnx.checker and onnx.reference.ReferenceEvaluator.
# Requires Python with onnx and numpy installed (PYTHON defaults to python3).

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
LJ=$(ls "$ROOT"/build/luajit/*/install/bin/luajit | head -1)
OUTPUT=${1:-}
if [ -z "$OUTPUT" ]; then
    OUTPUT=$(mktemp -d "${TMPDIR:-/tmp}/snowmoon-onnx.XXXXXX")
    trap 'rm -rf "$OUTPUT"' EXIT
else
    mkdir -p "$OUTPUT"
fi

export LUA_PATH="$ROOT/?.lua;$ROOT/?/init.lua;;"
"$LJ" "$ROOT/tests/jit/onnx_export_test.lua" cpu "$OUTPUT"
"$PYTHON" "$ROOT/tests/jit/onnx_validate.py" "$OUTPUT"
