-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local protocol = require("benchmarks.stage4.context_extension_protocol")
local summary = {}

local function number(value, label, minimum)
    assert(type(value) == "number" and value == value and value < math.huge
        and value >= (minimum or -math.huge), "invalid context-extension summary " .. label)
    return value
end

local function integer(value, label, minimum)
    assert(type(value) == "number" and value == value and value < math.huge
        and value >= minimum and value <= 2^53 and value % 1 == 0,
        "invalid context-extension summary " .. label)
    return value
end

local function validate_arm(arm, label)
    assert(type(arm) == "table", "invalid context-extension summary " .. label)
    local trials = integer(arm.trials, label .. ".trials", 1)
    local correct = integer(arm.correct, label .. ".correct", 0)
    local erased = integer(arm.erased_correct, label .. ".erased_correct", 0)
    assert(correct <= trials and erased <= trials, "invalid context-extension summary " .. label .. " counts")
    local loss = number(arm.loss, label .. ".loss", 0)
    local erased_loss = number(arm.erased_loss, label .. ".erased_loss", 0)
    local gain = number(arm.gain or arm.mean_correct_logprob_gain, label .. ".gain")
    assert(math.abs(erased_loss - loss - gain) <= 1e-6
        and (arm.mean_correct_logprob_gain == nil or arm.mean_correct_logprob_gain == gain),
        "invalid context-extension summary " .. label .. " gain")
    return {
        trials = trials, correct = correct, erased_correct = erased,
        loss = loss, erased_loss = erased_loss, gain = gain,
    }
end

local function stats(values)
    local total, minimum, maximum = 0, values[1], values[1]
    for _, value in ipairs(values) do
        total = total + value
        if value < minimum then minimum = value end
        if value > maximum then maximum = value end
    end
    local mean = total / #values
    local variance = 0
    if #values > 1 then
        for _, value in ipairs(values) do
            local difference = value - mean
            variance = variance + difference * difference
        end
        variance = variance / (#values - 1)
    end
    return { mean = mean, min = minimum, max = maximum, stdev = math.sqrt(variance) }
end

function summary.summarize(rows)
    assert(type(rows) == "table" and #rows > 0, "context-extension summary needs at least one row")
    local design, evaluation_design
    local by_context, seeds, context_sets, costs = {}, {}, {}, {}
    for index, row in ipairs(rows) do
        local label = "row " .. index
        assert(type(row) == "table", "invalid context-extension summary " .. label)
        local seed = integer(row.seed, label .. ".seed", 0)
        local context = integer(row.context, label .. ".context", 1)
        for _, field in ipairs({ "device", "dataset_identity", "suite", "collection" }) do
            assert(type(row[field]) == "string" and row[field] ~= "",
                "invalid context-extension summary " .. label .. "." .. field)
        end
        assert(row.remat == "off" or row.remat == "attention",
            "invalid context-extension summary " .. label .. ".remat")
        local updates = integer(row.updates_per_arm, label .. ".updates_per_arm", 1)
        local targets = integer(row.active_targets_per_arm, label .. ".active_targets_per_arm", 1)
        local batch = integer(row.batch, label .. ".batch", 1)
        local microbatch = integer(row.microbatch, label .. ".microbatch", 1)
        assert(targets == updates * batch and microbatch <= batch and batch % microbatch == 0,
            "invalid context-extension summary " .. label .. " supervision budget or microbatch")
        local short_input = integer(row.short_input_tokens, label .. ".short_input_tokens", 1)
        local long_input = integer(row.long_input_tokens, label .. ".long_input_tokens", 1)
        for _, field in ipairs({ "short_elapsed_ms", "long_elapsed_ms" }) do
            number(row[field], label .. "." .. field, 0.000001)
        end
        for _, field in ipairs({ "short_peak_allocated_bytes", "long_peak_allocated_bytes" }) do
            integer(row[field], label .. "." .. field, 1)
        end
        local short = validate_arm(row.short, label .. ".short")
        local long = validate_arm(row.long, label .. ".long")
        assert(short.trials == long.trials, "invalid context-extension summary " .. label .. " trial mismatch")
        local loss_delta = number(row.loss_delta, label .. ".loss_delta")
        local recall_delta = number(row.recall_delta, label .. ".recall_delta")
        assert(math.abs((long.loss - short.loss) - loss_delta) <= 1e-6
            and recall_delta == long.correct - short.correct,
            "invalid context-extension summary " .. label .. " deltas")
        local initial_weights, config = row.initial_weights or "unverified", row.config_identity or "unspecified"
        assert((initial_weights == "unverified" or protocol.is_digest(initial_weights))
            and type(config) == "string" and config ~= "", "invalid context-extension summary model identity")
        if row.evaluation_contexts then
            local endpoints = protocol.contexts(row.evaluation_contexts)
            local short_context = integer(row.short_train_context, label .. ".short_train_context", 1)
            local long_context = integer(row.long_train_context, label .. ".long_train_context", 1)
            assert(short_context == endpoints[1] and long_context == endpoints[#endpoints]
                and short_input == targets * short_context and long_input == targets * long_context,
                "context-extension summary token budget differs from the training contexts")
            local short_segments = integer(row.short_segments or 1, label .. ".short_segments", 1)
            local long_segments = integer(row.long_segments or 1, label .. ".long_segments", 1)
            for _, field in ipairs({ "short_checkpoint_sha256", "long_checkpoint_sha256" }) do
                assert((row[field] == nil and initial_weights == "unverified") or protocol.is_digest(row[field]),
                    "invalid context-extension summary checkpoint digest")
            end
            local cost = table.concat({ row.short_elapsed_ms, row.long_elapsed_ms, row.short_peak_allocated_bytes,
                row.long_peak_allocated_bytes, short_segments, long_segments, short.trials,
                row.short_checkpoint_sha256 or "none", row.long_checkpoint_sha256 or "none" }, "/")
            assert(not costs[seed] or costs[seed] == cost, "context-extension summary seed has inconsistent training evidence")
            costs[seed] = cost
            evaluation_design = row.evaluation_contexts
        end
        local signature = table.concat({ row.device, row.suite, row.dataset_identity, updates, targets,
            batch, microbatch, row.collection, row.remat, initial_weights, config, row.evaluation_contexts or "legacy" }, "/")
        design = design or signature
        assert(design == signature, "context-extension summary rows mix designs")
        context_sets[seed] = context_sets[seed] or {}
        assert(context_sets[seed][context] == nil, "context-extension summary repeats a seed and context")
        context_sets[seed][context] = true
        assert(by_context[context] == nil or by_context[context].trials == short.trials,
            "context-extension summary mixes trial counts for context " .. context)
        by_context[context] = by_context[context] or {
            context = context, device = row.device, suite = row.suite, dataset_identity = row.dataset_identity,
            config_identity = row.config_identity, initial_weights = row.initial_weights, evaluation_contexts = row.evaluation_contexts,
            updates_per_arm = updates, active_targets_per_arm = targets,
            batch = batch, microbatch = microbatch, collection = row.collection, remat = row.remat,
            trials = short.trials, rows = {},
        }
        by_context[context].rows[#by_context[context].rows + 1] = {
            seed = seed, short = short, long = long, loss_delta = loss_delta, recall_delta = recall_delta,
            short_input_tokens = short_input, long_input_tokens = long_input,
            short_elapsed_ms = row.short_elapsed_ms, long_elapsed_ms = row.long_elapsed_ms,
            short_peak_allocated_bytes = row.short_peak_allocated_bytes,
            long_peak_allocated_bytes = row.long_peak_allocated_bytes,
        }
    end
    for seed in pairs(context_sets) do seeds[#seeds + 1] = seed end
    table.sort(seeds)
    local reference_contexts
    for _, seed in ipairs(seeds) do
        local contexts = context_sets[seed]
        local keys = {}
        for context in pairs(contexts) do keys[#keys + 1] = context end
        table.sort(keys)
        local key = table.concat(keys, ",")
        reference_contexts = reference_contexts or key
        assert(reference_contexts == key, "context-extension summary seed " .. seed .. " has different contexts")
        assert(not evaluation_design or key == evaluation_design, "context-extension summary is missing declared evaluation contexts")
    end
    local output = {}
    local contexts = {}
    for context in pairs(by_context) do contexts[#contexts + 1] = context end
    table.sort(contexts)
    for _, context in ipairs(contexts) do
        local group = by_context[context]
        table.sort(group.rows, function(left, right) return left.seed < right.seed end)
        local values = {
            short_correct = {}, long_correct = {}, short_erased_correct = {}, long_erased_correct = {},
            short_loss = {}, long_loss = {}, short_gain = {}, long_gain = {},
            loss_delta = {}, recall_delta = {},
            short_elapsed_ms = {}, long_elapsed_ms = {},
            short_peak_allocated_bytes = {}, long_peak_allocated_bytes = {},
        }
        local wins, losses, ties = 0, 0, 0
        for _, row in ipairs(group.rows) do
            values.short_correct[#values.short_correct + 1] = row.short.correct
            values.long_correct[#values.long_correct + 1] = row.long.correct
            values.short_erased_correct[#values.short_erased_correct + 1] = row.short.erased_correct
            values.long_erased_correct[#values.long_erased_correct + 1] = row.long.erased_correct
            values.short_loss[#values.short_loss + 1] = row.short.loss
            values.long_loss[#values.long_loss + 1] = row.long.loss
            values.short_gain[#values.short_gain + 1] = row.short.gain
            values.long_gain[#values.long_gain + 1] = row.long.gain
            values.loss_delta[#values.loss_delta + 1] = row.loss_delta
            values.recall_delta[#values.recall_delta + 1] = row.recall_delta
            values.short_elapsed_ms[#values.short_elapsed_ms + 1] = row.short_elapsed_ms
            values.long_elapsed_ms[#values.long_elapsed_ms + 1] = row.long_elapsed_ms
            values.short_peak_allocated_bytes[#values.short_peak_allocated_bytes + 1] =
                row.short_peak_allocated_bytes
            values.long_peak_allocated_bytes[#values.long_peak_allocated_bytes + 1] =
                row.long_peak_allocated_bytes
            if row.long.correct > row.short.correct then wins = wins + 1
            elseif row.long.correct < row.short.correct then losses = losses + 1
            else ties = ties + 1 end
        end
        local metrics = {}
        for name, list in pairs(values) do metrics[name] = stats(list) end
        output[#output + 1] = {
            context = context, device = group.device, suite = group.suite,
            dataset_identity = group.dataset_identity, updates_per_arm = group.updates_per_arm,
            config_identity = group.config_identity, initial_weights = group.initial_weights,
            evaluation_contexts = group.evaluation_contexts,
            active_targets_per_arm = group.active_targets_per_arm, batch = group.batch,
            microbatch = group.microbatch, collection = group.collection, remat = group.remat,
            trials = group.trials, seed_count = #group.rows, seeds = seeds,
            recall_wins = wins, recall_losses = losses, recall_ties = ties, metrics = metrics,
        }
    end
    return output
end

return summary
