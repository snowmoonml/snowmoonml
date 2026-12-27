-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/packing_scale_report.lua LOG [LOG ...]
local json = require("snowmoon.core.json")
assert(#arg >= 1, "expected packing comparison logs")
local arms = { "padded", "packed", "cropped" }

local function finite(value, minimum)
    return type(value) == "number" and value >= minimum and value < math.huge
end

local function integer(value, minimum)
    return finite(value, minimum) and value < 2^53 and value % 1 == 0
end

local function identity(value)
    return type(value) == "string" and value:match("^%d+%-%d+%-%d+$") ~= nil
end

local function header(row)
    assert(type(row) == "table" and row.format == 1 and (row.device == "cpu" or row.device == "cuda")
        and integer(row.seed, 1) and integer(row.updates, 6) and integer(row.warmup_updates, 0)
        and row.warmup_updates < row.updates and integer(row.heldout_batches, 1)
        and integer(row.context, 16) and row.context <= 4096 and integer(row.documents_per_batch, 1)
        and integer(row.train_bytes, 1) and identity(row.model) and identity(row.corpus)
        and identity(row.train) and identity(row.heldout), "invalid packing comparison header")
    local tolerance = row.device == "cuda" and 4e-4 or 5e-5
    for _, errors in ipairs({ "logits_max_error", "gradients_max_error" }) do
        assert(type(row[errors]) == "table", "missing packing parity measurements")
        for _, arm in ipairs(arms) do
            local value = row[errors][arm]
            assert(finite(value, 0) and value <= tolerance, "packing first-update parity diverged")
        end
    end
    return tolerance
end

local function by_arm(row, key, reference, bound)
    local value = row[key]
    assert(finite(value, 0) and math.abs(value - reference) <= bound, "packing loss differs across arms")
    return value
end

local function median(values)
    table.sort(values)
    return (values[math.floor((#values + 1) / 2)] + values[math.floor((#values + 2) / 2)]) / 2
end

local function read(path)
    local run, tolerance
    local orders, seen_orders, heldout_counts = {}, {}, {}
    local legacy = false
    local updates, batches, targets, timed_targets, heldout_targets = 0, 0, 0, 0, 0
    local totals = {}
    for _, arm in ipairs(arms) do
        totals[arm] = { slots = 0, cells = 0, milliseconds = 0, durations = {}, initial = 0, final = 0,
            training_error = 0, heldout_error = 0 }
    end
    for line in io.lines(path) do
        if line:match("^STAGE4 packing_scale_result ") then legacy = true end
        local kind, text = line:match("^STAGE4 packing_comparison_(%a+) (.+)$")
        if kind then
            local row = json.decode(text)
            if kind == "run" then
                assert(not run, "duplicate packing comparison header")
                tolerance, run = header(row), row
            elseif kind == "update" then
                assert(run and type(row) == "table" and batches == 0 and row.update == updates + 1 and row.update <= run.updates
                    and integer(row.active_targets, 1), "missing or out-of-order packing update")
                assert(type(row.order) == "table" and #row.order == #arms and type(row.arms) == "table",
                    "missing packing execution order or arms")
                local key, seen = table.concat(row.order, "/"), {}
                local slot = updates % 6 + 1
                if updates < 6 then
                    assert(not seen_orders[key], "repeated packing execution order within one rotation")
                    orders[slot], seen_orders[key] = key, true
                else
                    assert(orders[slot] == key, "packing execution order changed between rotations")
                end
                for _, arm in ipairs(row.order) do
                    assert(totals[arm] and not seen[arm], "invalid packing execution order")
                    seen[arm] = true
                end
                local padded, packed, cropped = row.arms.padded, row.arms.packed, row.arms.cropped
                assert(type(padded) == "table" and type(packed) == "table" and type(cropped) == "table"
                    and padded.rows == run.documents_per_batch and packed.rows == cropped.rows
                    and packed.width == run.context and finite(padded.loss, 0), "inconsistent packing layout")
                updates, targets = row.update, targets + row.active_targets
                if updates > run.warmup_updates then timed_targets = timed_targets + row.active_targets end
                for _, arm in ipairs(arms) do
                    local sample, total = row.arms[arm], totals[arm]
                    assert(integer(sample.rows, 1) and sample.rows <= run.documents_per_batch
                        and integer(sample.width, 1) and sample.width <= run.context
                        and finite(sample.elapsed_ms, 0.001), "invalid packing geometry or duration")
                    local slots = sample.rows * sample.width
                    assert(row.active_targets <= slots, "packing layout cannot hold its active targets")
                    local loss = by_arm(sample, "loss", padded.loss, 4 * tolerance)
                    total.training_error = math.max(total.training_error, math.abs(loss - padded.loss))
                    if updates > run.warmup_updates then
                        total.slots, total.cells = total.slots + slots, total.cells + slots * sample.width
                        total.milliseconds = total.milliseconds + sample.elapsed_ms
                        total.durations[#total.durations + 1] = sample.elapsed_ms
                    end
                end
            else
                assert(kind == "eval" and run and updates == run.updates and type(row) == "table"
                    and row.batch == batches + 1 and row.batch <= run.heldout_batches and integer(row.active_targets, 1)
                    and row.active_targets <= run.context * run.documents_per_batch and type(row.arms) == "table",
                    "missing or out-of-order packing evaluation")
                local padded = row.arms.padded
                assert(type(padded) == "table" and finite(padded.initial_loss, 0) and finite(padded.final_loss, 0),
                    "invalid padded held-out losses")
                batches, heldout_targets = row.batch, heldout_targets + row.active_targets
                heldout_counts[batches] = row.active_targets
                for _, arm in ipairs(arms) do
                    local sample, total = row.arms[arm], totals[arm]
                    assert(type(sample) == "table", "missing held-out arm")
                    local initial = by_arm(sample, "initial_loss", padded.initial_loss, 4 * tolerance)
                    local final = by_arm(sample, "final_loss", padded.final_loss, 4 * tolerance)
                    total.initial = total.initial + initial * row.active_targets
                    total.final = total.final + final * row.active_targets
                    total.heldout_error = math.max(total.heldout_error, math.abs(final - padded.final_loss))
                end
            end
        end
    end
    assert(not legacy or run,
        "legacy packing_scale_result logs lack the cropped arm; rerun packing_scale.lua with --cropped")
    assert(run and updates == run.updates and batches == run.heldout_batches, "incomplete packing comparison")
    local measurements = {}
    for _, arm in ipairs(arms) do
        local total = totals[arm]
        measurements[arm] = { timed_input_slots = total.slots, timed_dense_attention_cells = total.cells,
            timed_padding_slots = total.slots - timed_targets, elapsed_ms = total.milliseconds,
            median_update_ms = median(total.durations), active_targets_per_second = 1000 * timed_targets / total.milliseconds,
            initial_heldout_loss = total.initial / heldout_targets, final_heldout_loss = total.final / heldout_targets,
            max_training_loss_error = total.training_error, max_final_heldout_loss_error = total.heldout_error }
    end
    return run, table.concat(heldout_counts, ","), { run = run, updates_per_arm = updates, active_targets_per_arm = targets,
        timed_updates_per_arm = updates - run.warmup_updates, timed_active_targets_per_arm = timed_targets,
        heldout_targets = heldout_targets, arms = measurements }
end

local cohort, seeds, output = nil, {}, {}
for _, path in ipairs(arg) do
    local run, holdout_budget, result = read(path)
    local design = table.concat({ run.device, run.model, run.context, run.corpus, run.heldout, run.train_bytes,
        run.documents_per_batch, run.updates, run.warmup_updates, run.heldout_batches, holdout_budget }, "/")
    cohort = cohort or design
    assert(design == cohort and not seeds[run.seed], "packing comparisons mix designs or repeat a seed")
    seeds[run.seed] = true
    output[#output + 1] = json.encode(result)
end
for _, line in ipairs(output) do print(line) end
