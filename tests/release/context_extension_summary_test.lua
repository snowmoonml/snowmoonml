-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local summary = require("benchmarks.stage4.context_extension_summary_lib")
local check = require("tests.check")

local function row(seed, context, short_correct, long_correct, short_loss, long_loss)
    return {
        seed = seed, device = "cpu", suite = "extended", dataset_identity = "1-2-3",
        context = context, updates_per_arm = 8, active_targets_per_arm = 16, batch = 2,
        microbatch = 2, collection = "scope", remat = "off",
        short_input_tokens = 8 * 2 * (context == 24 and 24 or 320),
        long_input_tokens = 8 * 2 * 320,
        short_elapsed_ms = 100 + seed, long_elapsed_ms = 200 + seed,
        short_peak_allocated_bytes = 1000 + seed, long_peak_allocated_bytes = 2000 + seed,
        short = { trials = 24, correct = short_correct, erased_correct = 6,
            loss = short_loss, erased_loss = short_loss + 1, mean_correct_logprob_gain = 1 },
        long = { trials = 24, correct = long_correct, erased_correct = 6,
            loss = long_loss, erased_loss = long_loss + 1, mean_correct_logprob_gain = 1 },
        loss_delta = long_loss - short_loss, recall_delta = long_correct - short_correct,
    }
end
local rows = {
    row(73, 24, 20, 18, 2, 2.5),
    row(37, 24, 22, 20, 1.5, 2.5),
    row(37, 320, 5, 6, 5, 4),
    row(73, 320, 6, 8, 4.5, 3.5),
}
local result = summary.summarize(rows)
assert(#result == 2)
local c24, c320 = result[1], result[2]
assert(c24.context == 24 and c24.seed_count == 2 and c24.seeds[1] == 37 and c24.seeds[2] == 73)
assert(c24.recall_wins == 0 and c24.recall_losses == 2 and c24.recall_ties == 0)
assert(c24.metrics.short_correct.mean == 21 and c24.metrics.short_correct.min == 20
    and c24.metrics.short_correct.max == 22 and c24.metrics.short_correct.stdev > 1)
assert(c24.metrics.recall_delta.mean == -2 and c24.metrics.loss_delta.mean == 0.75)
assert(c320.context == 320 and c320.recall_wins == 2 and c320.recall_losses == 0
    and c320.recall_ties == 0 and c320.metrics.short_correct.mean == 5.5)
check.fails("needs at least one row", function() summary.summarize({}) end)
check.fails("repeats a seed and context", function()
    local copy = { rows[1], rows[1] }
    summary.summarize(copy)
end)
check.fails("mix designs", function()
    local bad = row(99, 24, 10, 10, 1, 1)
    bad.dataset_identity = "9-9-9"
    summary.summarize({ rows[1], bad })
end)
check.fails("has different contexts", function()
    summary.summarize({ rows[1], rows[2], row(73, 320, 5, 5, 4, 4) })
end)
check.fails("invalid context-extension summary row 1.loss_delta", function()
    local bad = row(99, 24, 10, 10, 1, 1)
    bad.loss_delta = 0 / 0
    summary.summarize({ bad })
end)
local function declared(seed, context)
    local result = row(seed, context, 20, 20, 2, 2)
    result.config_identity = "4-5-6"
    result.initial_weights = string.rep("a", 64)
    result.evaluation_contexts = "24,64,320"
    result.short_train_context, result.long_train_context = 24, 320
    result.short_input_tokens, result.long_input_tokens = 384, 5120
    result.short_checkpoint_sha256, result.long_checkpoint_sha256 = string.rep("b", 64), string.rep("c", 64)
    return result
end
local modern = { declared(37, 24), declared(37, 64), declared(37, 320) }
assert(#summary.summarize(modern) == 3)
check.fails("missing declared evaluation contexts", function() summary.summarize({ modern[1], modern[3] }) end)
check.fails("inconsistent training evidence", function()
    local bad = declared(37, 64)
    bad.long_elapsed_ms = bad.long_elapsed_ms + 1
    summary.summarize({ modern[1], bad, modern[3] })
end)
check.fails("token budget differs", function()
    local bad = declared(37, 64)
    bad.long_input_tokens = 384
    summary.summarize({ modern[1], bad, modern[3] })
end)
check.fails("mix designs", function()
    local bad = declared(73, 24)
    bad.initial_weights = string.rep("d", 64)
    summary.summarize({ modern[1], bad })
end)
local decoded = json.decode(json.encode(result[1]))
assert(decoded.context == 24 and decoded.metrics.short_correct.mean == 21)
print("PASS context-extension multi-seed summary validation, paired wins/losses, and uncertainty statistics")
