#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

runner=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
corpus="$scratch/corpus.txt"
awk 'BEGIN { for (i = 1; i <= 240; i++) { printf("Record %04d ", i); for (j = 0; j < 3 + i % 12; j++) printf("abcd"); print "" } }' >"$corpus"
log="$scratch/run.log"
"$runner" benchmarks/stage4/packing_scale.lua cpu "$corpus" 6 3 37 --cropped 64 >"$log"
report=benchmarks/stage4/packing_scale_report.lua
"$runner" "$report" "$log" >"$scratch/report.jsonl"
"$runner" - "$scratch/report.jsonl" <<'EOF'
local json = require("snowmoon.core.json")
local rows = {}
for line in io.lines(arg[1]) do rows[#rows + 1] = json.decode(line) end
assert(#rows == 1)
local row = rows[1]
assert(row.run.device == "cpu" and row.run.context == 64 and row.run.updates == 6
    and row.run.heldout_batches == 3 and row.run.seed == 37)
assert(row.timed_updates_per_arm == 4 and row.timed_active_targets_per_arm > 0)
assert(row.timed_active_targets_per_arm < row.active_targets_per_arm)
assert(row.arms.cropped.timed_input_slots < row.arms.packed.timed_input_slots)
assert(row.arms.cropped.timed_dense_attention_cells < row.arms.packed.timed_dense_attention_cells)
for _, arm in ipairs({ "padded", "packed", "cropped" }) do
    local value = row.arms[arm]
    assert(value.timed_input_slots > 0 and value.timed_dense_attention_cells <= value.timed_input_slots * row.run.context)
    assert(value.timed_padding_slots == value.timed_input_slots - row.timed_active_targets_per_arm)
    assert(value.elapsed_ms > 0 and value.active_targets_per_second > 0)
    assert(math.abs(value.final_heldout_loss - row.arms.padded.final_heldout_loss) <= 1e-6)
    assert(value.max_final_heldout_loss_error <= 1e-6 and value.max_training_loss_error <= 1e-6)
end
EOF

fail() {
    if "$runner" "$report" "$@" >"$scratch/out" 2>"$scratch/error"; then
        printf 'Expected packing report rejection\n' >&2
        exit 1
    fi
    test ! -s "$scratch/out"
    grep -F "$1" "$scratch/error" >/dev/null
}
cp "$log" "$scratch/duplicate.log"
fail 'repeat a seed' "$log" "$scratch/duplicate.log"
sed 's/"logits_max_error":{"cropped":[^,]*/"logits_max_error":{"cropped":1/' "$log" >"$scratch/parity.log"
grep -q '"cropped":1' "$scratch/parity.log"
fail 'first-update parity diverged' "$scratch/parity.log"
sed '/packing_comparison_eval .*"batch":3}/d' "$log" >"$scratch/incomplete.log"
fail 'incomplete packing comparison' "$scratch/incomplete.log"
sed '/packing_comparison_update .*"update":3}/d' "$log" >"$scratch/no-update.log"
fail 'missing or out-of-order packing update' "$scratch/no-update.log"
"$runner" - "$log" "$scratch" <<'EOF'
local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
local function derive(name, change)
    files.with_file(arg[2] .. "/" .. name .. ".log", "w", function(file)
        for line in io.lines(arg[1]) do
            local kind, data = line:match("^STAGE4 packing_comparison_(%a+) (.+)$")
            local row = json.decode(data)
            change(kind, row)
            assert(file:write("STAGE4 packing_comparison_", kind, " ", json.encode(row), "\n"))
        end
    end)
end
derive("geometry", function(kind, row)
    if kind == "update" and row.update == 1 then row.arms.cropped.width = 1 end
end)
derive("order", function(kind, row)
    if kind == "update" and row.update <= 2 then row.order = { "padded", "cropped", "packed" } end
end)
derive("budget", function(kind, row)
    if kind == "run" then row.seed = 73 end
    if kind == "eval" and row.batch == 1 then row.active_targets = row.active_targets - 1 end
end)
derive("loss", function(kind, row)
    if kind == "eval" and row.batch == 1 then row.arms.cropped.final_loss = row.arms.cropped.final_loss + 0.1 end
end)
EOF
fail 'cannot hold its active targets' "$scratch/geometry.log"
fail 'repeated packing execution order' "$scratch/order.log"
fail 'mix designs' "$log" "$scratch/budget.log"
fail 'packing loss differs across arms' "$scratch/loss.log"
sed 's/"corpus":"[^"]*"/"corpus":"0-0-0"/' "$log" >"$scratch/corpus.log"
cp "$log" "$scratch/seed73.log"
sed -i.bak 's/"seed":37/"seed":73/' "$scratch/seed73.log"
fail 'mix designs' "$log" "$scratch/corpus.log"
"$runner" "$report" "$log" "$scratch/seed73.log" >"$scratch/two-seeds.jsonl"
test "$(wc -l <"$scratch/two-seeds.jsonl")" -eq 2
printf '%s\n' 'STAGE4 packing_scale_result seed=37 device=cpu context=32 documents_per_batch=6 corpus=0-0-0 train=0-0-0 heldout=0-0-0 train_bytes=1 packed_updates=1 padded_updates=1 packed_active_targets=1 padded_active_targets=1 heldout_batches=1 heldout_targets=1 logits_max_error=0 gradients_max_error=0 heldout_max_loss_error=0' >"$scratch/legacy.log"
fail 'incomplete packing comparison' "$scratch/legacy.log"
cat "$corpus" "$corpus" "$corpus" >"$scratch/overlap.txt"
if "$runner" benchmarks/stage4/packing_scale.lua cpu "$scratch/overlap.txt" 6 3 37 --cropped 64 \
    >"$scratch/out" 2>"$scratch/error"; then
    echo 'Expected leakage-only held-out split to fail' >&2
    exit 1
fi
test ! -s "$scratch/out"
grep -F 'not enough distinct corpus documents' "$scratch/error" >/dev/null
echo 'PASS packing scale comparison requires cropped/padded/packed parity, counterbalanced order, matched designs, and complete held-out evidence'
