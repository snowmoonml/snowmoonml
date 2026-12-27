#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
entry=examples/tiny_gpt/shakespeare_char.lua
report=benchmarks/shakespeare_char/quality_report.lua
small_model='local name = "examples.tiny_gpt.shakespeare_char_training"
    local build = require(name)
    package.loaded[name] = function(data, config, ...)
        config.width, config.heads = 8, 2
        local run = build(data, config, ...)
        local losses = { [0] = 3, [2] = 1.000000004, [3] = 1.000000009,
            [4] = 1.000000001, [5] = 1.000000003 }
        run.validation = function(self)
            if os.getenv("SNOWMOON_TEST_VALIDATION_FAILURE") == "1" and self.step == 2 then
                error("injected validation failure")
            end
            return assert(losses[self.step], "unexpected validation update")
        end
        return run
    end'

train() { "$runner" -e "$small_model" "$entry" "$@"; }
timestamp() { awk '{ print 100 + NR, $0 }' "$1"; }
"$runner" -e 'io.write(string.rep("all the worlds a stage and all the players play\n", 40))' >"$scratch/corpus.txt"

train --data "$scratch/corpus.txt" --context 2 --microbatch 16 --steps 5 --validation-every 2 \
    --checkpoint "$scratch/latest.chk" --best-checkpoint "$scratch/best.chk" >"$scratch/full.log"
timestamp "$scratch/full.log" >"$scratch/timed.log"
"$runner" "$report" "$scratch/timed.log" "$scratch/best.chk" 5 1.000000002 "$scratch/latest.chk" >"$scratch/report.json"
"$runner" - "$scratch/report.json" <<'LUA'
local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
local row = files.with_file(arg[1], "rb", function(f) return json.decode(f:read("*a")) end)
assert(row.best_update == 4 and row.target_update == 4 and row.final_update == 5)
assert(row.best_loss == 1.000000001 and row.final_loss == 1.000000003)
assert(row.training_tokens == 5 * 64 * 2 and row.run.validation_every == 2)
assert(row.peak_allocated_bytes == 0 and row.peak_reserved_bytes == 0)
LUA

reject() {
    diagnostic=$1
    shift
    if "$runner" "$report" "$@" >"$scratch/out" 2>"$scratch/error"; then
        printf 'Expected report rejection for %s\n' "$diagnostic" >&2
        exit 1
    fi
    test ! -s "$scratch/out"
    grep -F "$diagnostic" "$scratch/error" >/dev/null
}

reject 'quality run requires a final checkpoint' "$scratch/timed.log" "$scratch/best.chk" 5 2
reject 'final checkpoint update differs from the log' "$scratch/timed.log" "$scratch/best.chk" 5 2 "$scratch/best.chk"
sed '/ Quality loss 4 /d' "$scratch/timed.log" >"$scratch/missing.log"
reject 'missing exact validation loss' "$scratch/missing.log" "$scratch/best.chk" 5 2 "$scratch/latest.chk"
sed 's/Quality loss 4 .*/Quality loss 4 1.1/' "$scratch/timed.log" >"$scratch/inconsistent.log"
reject 'inconsistent exact validation loss' "$scratch/inconsistent.log" "$scratch/best.chk" 5 2 "$scratch/latest.chk"
sed 's/Training | 640 tokens/Training | 641 tokens/' "$scratch/timed.log" >"$scratch/budget.log"
reject 'unexpected training budget' "$scratch/budget.log" "$scratch/best.chk" 5 2 "$scratch/latest.chk"
sed 's/peak allocated 0 bytes/peak allocated 1 bytes/' "$scratch/timed.log" >"$scratch/peak.log"
reject 'invalid allocator peaks' "$scratch/peak.log" "$scratch/best.chk" 5 2 "$scratch/latest.chk"
"$runner" - "$scratch/latest.chk" "$scratch/wrong-recipe.chk" <<'LUA'
local files = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")
require("snowmoon")
local state = files.with_file(arg[1], "rb", codec.read)
state.training.recipe = state.training.recipe .. " different"
files.with_file(arg[2], "wb", function(f) codec.write(f, state) end)
LUA
reject 'final checkpoint recipe differs from the log' "$scratch/timed.log" "$scratch/best.chk" 5 2 "$scratch/wrong-recipe.chk"
if "$runner" "$report" "$scratch/timed.log" "$scratch/best.chk" 5 1 "$scratch/latest.chk" >"$scratch/missed.json"; then
    printf '%s\n' 'Expected the exact loss above the rounded target to miss it' >&2
    exit 1
fi
grep -F '"target_update":null' "$scratch/missed.json" >/dev/null

train --data "$scratch/corpus.txt" --context 2 --microbatch 16 --steps 3 --validation-every 2 \
    --checkpoint "$scratch/first.chk" >"$scratch/first.log"
train --resume "$scratch/first.chk" --steps 5 --checkpoint "$scratch/resumed.chk" \
    --best-checkpoint "$scratch/resumed-best.chk" >"$scratch/resumed.log"
timestamp "$scratch/resumed.log" >"$scratch/resumed-timed.log"
"$runner" "$report" "$scratch/resumed-timed.log" "$scratch/resumed-best.chk" 5 2 "$scratch/resumed.chk" >"$scratch/resumed.json"
grep -F '"start_update":3' "$scratch/resumed.json" >/dev/null
grep -F '"training_tokens":256' "$scratch/resumed.json" >/dev/null
if (SNOWMOON_TEST_VALIDATION_FAILURE=1 train --data "$scratch/corpus.txt" --context 2 --microbatch 16 \
    --steps 5 --validation-every 2 --checkpoint-every 2 --checkpoint "$scratch/failed.chk") >"$scratch/failed.log" 2>&1; then
    printf '%s\n' 'Expected the training invocation to fail on validation' >&2
    exit 1
fi
grep -F 'injected validation failure' "$scratch/failed.log" >/dev/null
"$runner" - "$scratch/failed.chk" <<'LUA'
local files = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")
local state = files.with_file(arg[1], "rb", function(f) return codec.read(f, { training = true }).training end)
assert(state.step == 2 and state.validation == nil)
LUA
train --resume "$scratch/failed.chk" --steps 5 --checkpoint "$scratch/recovered.chk" >"$scratch/recovered.log"
grep -F 'Validation 5 |' "$scratch/recovered.log" >/dev/null
echo 'PASS Shakespeare quality cadence, exact loss, checkpoints, report rejection, and validation recovery'
