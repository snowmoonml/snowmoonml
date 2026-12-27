-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/context_extension_report.lua SHORT_LOG LONG_LOG [SHORT_LOG LONG_LOG ...]
-- For restarted arms: --short FIRST [NEXT ...] --long FIRST [NEXT ...]
local json = require("snowmoon.core.json")
local protocol = require("benchmarks.stage4.context_extension_protocol")

local function number(fields, key, minimum, integer)
    local value = tonumber(fields[key])
    assert(value and value >= minimum and value < math.huge
        and (not integer or (value < 2^53 and value % 1 == 0)), "invalid context-extension field: " .. key)
    return value
end

local function arguments()
    local pairs = {}
    if arg[1] ~= "--short" then
        assert(#arg >= 2 and #arg % 2 == 0, "expected paired context-extension logs")
        for index = 1, #arg, 2 do pairs[#pairs + 1] = { short = { arg[index] }, long = { arg[index + 1] } } end
    else
        local current, arm
        for _, value in ipairs(arg) do
            if value == "--short" then
                current, arm = { short = {}, long = {} }, "short"
                pairs[#pairs + 1] = current
            elseif value == "--long" then
                assert(arm == "short", "expected --short before --long")
                arm = "long"
            else
                assert(value:sub(1, 2) ~= "--", "unknown context-extension log option: " .. value)
                current[arm][#current[arm] + 1] = value
            end
        end
        for _, pair in ipairs(pairs) do
            assert(#pair.short > 0 and #pair.long > 0, "expected at least one log per context-extension arm")
        end
    end
    return pairs
end

local function fields(text)
    local values = {}
    for field in text:gmatch("%S+") do
        local key, value = field:match("^([%w_]+)=(%S+)$")
        assert(key and not values[key], "invalid or repeated context-extension field: " .. field)
        values[key] = value
    end
    return values
end

local function training(row, examples, first_trace)
    local updates = number(row, "scheduled_updates", 1, true)
    local first, completed = number(row, "first", 1, true), number(row, "completed", 1, true)
    local context = number(row, "context", 1, true)
    local targets, tokens = number(row, "active_targets", 1, true), number(row, "input_tokens", 1, true)
    local batch = row.batch and number(row, "batch", 1, true) or 2
    local microbatch = row.microbatch and number(row, "microbatch", 1, true) or batch
    local collection, remat, suite = row.collection or "auto", row.remat or "off", row.suite or "default"
    assert(first_trace == first and first <= completed and completed <= updates and #examples == completed - first + 1
        and targets == #examples * batch and tokens == targets * context,
        "context-extension training is incomplete or has an inconsistent budget")
    assert(row.device == "cpu" or row.device == "cuda", "invalid context-extension device")
    assert(suite == "default" or suite == "extended", "invalid context-extension retrieval suite")
    assert(batch % microbatch == 0 and (collection == "auto" or collection == "scope")
        and (remat == "off" or remat == "attention"), "invalid context-extension execution settings")
    for _, ids in ipairs(examples) do
        local _, separators = ids:gsub(",", "")
        assert(separators + 1 == batch and not ids:match("^,") and not ids:match(",$")
            and not ids:find(",,", 1, true), "invalid supervised example count")
        for id in ids:gmatch("%d+") do
            local value = tonumber(id)
            assert(value > 0 and value < 2^53, "invalid supervised example ID")
        end
    end
    local initial_weights = row.initial_weights or "unverified"
    assert(initial_weights == "unverified" or protocol.is_digest(initial_weights), "invalid starting weights digest")
    assert(not row.initial_weights or row.evaluation_contexts, "missing context-extension evaluation lengths")
    if row.evaluation_contexts then protocol.contexts(row.evaluation_contexts) end
    return { seed = number(row, "seed", 0, true), dataset = assert(row.dataset_identity, "missing dataset identity"),
        config = assert(row.config_identity, "missing model config identity"), device = row.device,
        context = context, first = first, completed = completed, updates = updates, targets = targets,
        input_tokens = tokens, suite = suite, batch = batch, microbatch = microbatch, collection = collection, remat = remat,
        initial_weights = initial_weights, evaluation_contexts = row.evaluation_contexts,
        elapsed_ms = number(row, "elapsed_ms", 0.001), peak_allocated_bytes = number(row, "peak_allocated_bytes", 1, true) }
end

local function evaluation(row)
    local trials, correct = number(row, "trials", 1, true), number(row, "correct", 0, true)
    local erased = number(row, "erased_correct", 0, true)
    local loss, erased_loss = number(row, "loss", 0), number(row, "erased_loss", 0)
    local gain = number(row, "mean_correct_logprob_gain", -math.huge)
    assert(gain > -math.huge and correct <= trials and erased <= trials
        and math.abs(erased_loss - loss - gain) <= 1e-6, "invalid held-out context-extension counts or losses")
    return { trials = trials, correct = correct, erased_correct = erased, loss = loss, erased_loss = erased_loss, gain = gain }
end

local function read_segment(path, arm)
    local segment, first_trace = { evaluations = {}, examples = {} }, nil
    for line in io.lines(path) do
        if line:match("^UPDATE ") then
            local update, ids, loss = line:match("^UPDATE (%d+) ([%d,]+) (%S+)$")
            update, loss = tonumber(update), tonumber(loss)
            first_trace = first_trace or update
            assert(not segment.settings and update and update == first_trace + #segment.examples,
                "missing or out-of-order context-extension update")
            assert(loss and loss >= 0 and loss < math.huge, "invalid context-extension update loss")
            segment.examples[#segment.examples + 1] = ids
        end
        local kind, text = line:match("^STAGE4 pretrained_context_extension_(%a+) (.+)$")
        if kind then
            local row = fields(text)
            assert(row.arm == arm, "context-extension log has the wrong arm")
            if kind == "train" then
                assert(not segment.settings, "repeated context-extension training result")
                segment.settings = training(row, segment.examples, first_trace)
            else
                local settings = segment.settings
                assert(settings and number(row, "seed", 0, true) == settings.seed and row.dataset_identity == settings.dataset,
                    "context-extension evidence does not match its training run")
                local context = number(row, "context", 1, true)
                if kind == "checkpoint" then
                    assert(context == settings.context and not segment.receipt and not next(segment.evaluations)
                        and (row.source == "base" or protocol.is_digest(row.source)) and protocol.is_digest(row.output),
                        "invalid context-extension checkpoint receipt")
                    segment.receipt = { source = row.source, output = row.output }
                else
                    assert(kind == "eval" and settings.completed == settings.updates
                        and (not settings.evaluation_contexts or segment.receipt),
                        "unexpected or uncommitted context-extension evaluation")
                    assert(not segment.evaluations[context], "repeated evaluation context")
                    segment.evaluations[context] = evaluation(row)
                end
            end
        end
    end
    local settings = assert(segment.settings, "missing context-extension training result")
    assert(not settings.evaluation_contexts or segment.receipt, "missing context-extension checkpoint receipt")
    return segment
end

local function same_design(a, b)
    return a.seed == b.seed and a.dataset == b.dataset and a.config == b.config and a.device == b.device
        and a.suite == b.suite and a.updates == b.updates and a.batch == b.batch and a.microbatch == b.microbatch
        and a.collection == b.collection and a.remat == b.remat and a.initial_weights == b.initial_weights
        and a.evaluation_contexts == b.evaluation_contexts
end

local function stitch(paths, arm)
    local run = { examples = {}, segments = #paths }
    local previous, completed = "base", 0
    local tokens, targets, milliseconds, peak = 0, 0, 0, 0
    for _, path in ipairs(paths) do
        local segment = read_segment(path, arm)
        local settings = segment.settings
        run.settings = run.settings or settings
        assert(same_design(run.settings, settings) and run.settings.context == settings.context,
            "context-extension segments mix run settings")
        assert(settings.first == completed + 1, "context-extension segments have a gap or overlap")
        if segment.receipt or #paths > 1 then
            assert(segment.receipt and segment.receipt.source == previous, "context-extension checkpoint chain differs")
            previous = segment.receipt.output
        end
        for _, ids in ipairs(segment.examples) do run.examples[#run.examples + 1] = ids end
        completed, run.evaluations = settings.completed, segment.evaluations
        tokens, targets = tokens + settings.input_tokens, targets + settings.targets
        milliseconds, peak = milliseconds + settings.elapsed_ms, math.max(peak, settings.peak_allocated_bytes)
    end
    local settings = run.settings
    assert(completed == settings.updates, "context-extension training is incomplete")
    settings.input_tokens, settings.targets = tokens, targets
    settings.elapsed_ms, settings.peak_allocated_bytes = milliseconds, peak
    if previous ~= "base" then run.checkpoint = previous end
    return run
end

local output, seen_seeds, cohort = {}, {}, nil
for _, pair in ipairs(arguments()) do
    local short, long = stitch(pair.short, "short"), stitch(pair.long, "long")
    local a, b = short.settings, long.settings
    assert(same_design(a, b) and a.targets == b.targets and a.context < b.context,
        "context-extension arms do not have a matched seed, data, model, backend, budget, or execution policy")
    for update, examples in ipairs(short.examples) do
        assert(examples == long.examples[update], "context-extension arms used different ordered examples")
    end
    local contexts = a.evaluation_contexts or (a.context .. "," .. b.context)
    local lengths = protocol.contexts(contexts)
    assert(lengths[1] == a.context and lengths[#lengths] == b.context, "unexpected context-extension evaluation endpoints")
    local design = table.concat({ a.dataset, a.config, a.device, a.updates, a.context, b.context,
        a.batch, a.microbatch, a.collection, a.remat, a.suite, a.initial_weights, contexts }, "/")
    cohort = cohort or design
    assert(cohort == design and not seen_seeds[a.seed], "context-extension pairs mix designs or repeat a seed")
    seen_seeds[a.seed] = true
    for _, context in ipairs(lengths) do
        local x, y = short.evaluations[context], long.evaluations[context]
        assert(x and y and x.trials == y.trials, "missing or unmatched held-out context")
        output[#output + 1] = json.encode({ seed = a.seed, device = a.device, suite = a.suite,
            dataset_identity = a.dataset, config_identity = a.config, initial_weights = a.initial_weights,
            context = context, evaluation_contexts = contexts, short_train_context = a.context, long_train_context = b.context,
            updates_per_arm = a.updates, active_targets_per_arm = a.targets,
            batch = a.batch, microbatch = a.microbatch, collection = a.collection, remat = a.remat,
            short_input_tokens = a.input_tokens, long_input_tokens = b.input_tokens,
            short_elapsed_ms = a.elapsed_ms, long_elapsed_ms = b.elapsed_ms,
            short_peak_allocated_bytes = a.peak_allocated_bytes, long_peak_allocated_bytes = b.peak_allocated_bytes,
            short_segments = short.segments, long_segments = long.segments,
            short_checkpoint_sha256 = short.checkpoint, long_checkpoint_sha256 = long.checkpoint,
            short = x, long = y, loss_delta = y.loss - x.loss, recall_delta = y.correct - x.correct })
        short.evaluations[context], long.evaluations[context] = nil, nil
    end
    assert(next(short.evaluations) == nil and next(long.evaluations) == nil, "unexpected held-out evaluation context")
end
for _, row in ipairs(output) do print(row) end
