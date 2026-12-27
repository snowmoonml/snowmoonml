-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/packing_scale.lua [cpu|cuda] [CORPUS [UPDATES [HOLDOUT_BATCHES [SEED [--cropped [CONTEXT]]]]]]
local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local files = require("snowmoon.core.checkpoint_file")
local fingerprint = require("examples.data_fingerprint")
local now = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
local corpus = arg[2] or "build/tiny-shakespeare.txt"
local function integer(index, default, minimum)
    local value = arg[index] and tonumber(arg[index]) or default
    assert((not arg[index] or tonumber(arg[index])) and value % 1 == 0 and value >= minimum
        and value <= 2147483646, "invalid packing benchmark argument")
    return value
end

local updates, holdout_count, seed = integer(3, 18, 6), integer(4, 8, 1), integer(5, 37, 1)
local cropped = arg[6] == "--cropped"
assert(#arg <= 7 and (not arg[6] or cropped), "expected --cropped before optional packing context")
local context, vocabulary, batch_size, warmup = integer(7, 128, 16), 257, 6, 2
assert(context <= 4096, "packing context must be at most 4096")
local arms = cropped and { "packed", "padded", "cropped" } or { "packed", "padded" }
local orders = cropped and {
    { "packed", "padded", "cropped" }, { "padded", "cropped", "packed" }, { "cropped", "packed", "padded" },
    { "packed", "cropped", "padded" }, { "cropped", "padded", "packed" }, { "padded", "packed", "cropped" },
} or { { "packed", "padded" }, { "padded", "packed" } }
local model_settings = {
    model_type = "llama", vocab_size = vocabulary, hidden_size = 32, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 8, intermediate_size = 64, num_hidden_layers = 2,
    max_position_embeddings = context, context = context, rms_norm_eps = 1e-5,
    rope_theta = 10000, tie_word_embeddings = true,
}
local model_identity = fingerprint(json.encode(model_settings))
model_settings.seed = seed
local config = llama.config_from_hf(model_settings)

local content = files.with_file(corpus, "rb", function(file) return assert(file:read("*a")) end)
local split = assert(content:find("\n", math.floor(#content * 0.9), true), "corpus lacks a held-out line boundary")
local train_text = content:sub(1, split)
local function documents(text, exclude)
    local result, seen = {}, {}
    for line in text:gmatch("[^\r\n]+") do
        local sample = line:sub(1, context + 1)
        if #sample >= 17 and not seen[sample] and (not exclude or not exclude:find(sample, 1, true)) then
            result[#result + 1], seen[sample] = sample, true
        end
    end
    return result
end

local function sample_batches(pool, count, order_seed)
    assert(#pool >= count * batch_size, "not enough distinct corpus documents")
    local result, ordered = {}, {}
    local next_index = 1
    local state = order_seed
    for index = 1, count do
        local group = {}
        for slot = 1, batch_size do
            state = (state * 16807) % 2147483647
            local chosen = next_index + state % (#pool - next_index + 1)
            pool[next_index], pool[chosen] = pool[chosen], pool[next_index]
            group[slot] = pool[next_index]
            ordered[next_index] = #group[slot] .. ":" .. group[slot]
            next_index = next_index + 1
        end
        result[index] = group
    end
    return result, fingerprint(table.concat(ordered))
end

local function indices(values, shape)
    return sm.indices(values, shape, { device = device, dtype = "int64" })
end

local function pack_rows(groups, width)
    local inputs, targets, document_ids, positions = {}, {}, {}, {}
    for row, group in ipairs(groups) do
        inputs[row], document_ids[row], positions[row] = sm.data.pack_sequences(group.inputs, {
            length = width, padding_value = vocabulary, return_document_ids = true, return_position_ids = true,
        })
        assert(inputs[row]:shape()[1] == 1, "packed a document across rows")
        targets[row] = sm.data.pack_sequences(group.targets, { length = width, padding_value = 0 })
    end
    local packed_positions = sm.concat(positions, 1):to("cpu"):to_table({ flat = true })
    for index, position in ipairs(packed_positions) do
        if position == 0 then packed_positions[index] = 1 end
    end
    return { inputs = sm.concat(inputs, 1), targets = sm.concat(targets, 1),
        options = { attention_mask = sm.data.document_mask(sm.concat(document_ids, 1)),
            position_ids = indices(packed_positions, { #groups, width }) } }
end

local function prepare(documents)
    local inputs, targets, lengths, order, active = {}, {}, {}, {}, 0
    for index, document in ipairs(documents) do
        local input, target = {}, {}
        for position = 1, #document - 1 do
            input[position], target[position] = document:byte(position) + 1, document:byte(position + 1) + 1
        end
        lengths[index], order[index] = #input, index
        inputs[index], targets[index] = indices(input, { #input }), indices(target, { #target })
        active = active + #target
    end

    -- First-fit decreasing keeps entire documents in one row. Reset positions
    -- within each document so RoPE sees the same local positions as padding.
    table.sort(order, function(a, b)
        if lengths[a] == lengths[b] then return a < b end
        return lengths[a] > lengths[b]
    end)
    local groups, placement = {}, {}
    for _, index in ipairs(order) do
        local row = 1
        while groups[row] and groups[row].length + lengths[index] > context do row = row + 1 end
        local group = groups[row] or { length = 0, inputs = {}, targets = {} }
        groups[row] = group
        placement[index] = { row, group.length + 1, group.length + lengths[index] }
        group.length = group.length + lengths[index]
        group.inputs[#group.inputs + 1], group.targets[#group.targets + 1] = inputs[index], targets[index]
    end
    -- Valid queries cannot see trailing padding through a causal mask.
    local batch = { packed = pack_rows(groups, context), placement = placement, active = active,
        padded = { inputs = sm.data.pad_sequence(inputs, { padding_value = vocabulary }),
            targets = sm.data.pad_sequence(targets, { padding_value = 0 }) } }
    if cropped then
        local width = 0
        for _, group in ipairs(groups) do width = math.max(width, group.length) end
        batch.cropped = width == context and batch.packed or pack_rows(groups, width)
        if width < context then
            for _, field in ipairs({ "inputs", "targets" }) do
                assert(batch.packed[field]:slice(2, 1, width):ne(batch.cropped[field]):sum():get() == 0,
                    "cropping altered packed " .. field)
            end
            assert(batch.packed.options.position_ids:slice(2, 1, width):ne(batch.cropped.options.position_ids):sum():get() == 0,
                "cropping altered packed positions")
        end
    end
    for _, arm in ipairs(arms) do
        assert(batch[arm].targets:ne(0):sum():get() == active, "packing changed active target count")
    end
    return batch
end

local train, train_id = sample_batches(documents(train_text), updates, seed)
local heldout, holdout_id = sample_batches(documents(content:sub(split + 1), train_text), holdout_count, 109)
for index, group in ipairs(train) do train[index] = prepare(group) end
for index, group in ipairs(heldout) do heldout[index] = prepare(group) end

local function loss(model, batch)
    return sm.nn.cross_entropy(model(batch.inputs, batch.options):reshape({ batch.targets:numel(), vocabulary }),
        batch.targets:reshape({ batch.targets:numel() }), { ignore_index = 0 })
end

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local models, optimizers, parameters = {}, {}, {}
for _, arm in ipairs(arms) do
    models[arm] = llama.new(config, device)
    optimizers[arm] = sm.optim.AdamW(models[arm]:parameters(), { lr = 0.003, weight_decay = 0.01 })
    parameters[arm] = {}
    for name, parameter in models[arm]:named_parameters() do parameters[arm][name] = parameter end
end
local tolerance = device == "cuda" and 4e-4 or 5e-5
local first = train[1]
local logits_error, gradients_error = {}, {}
sm.no_grad(function()
    for _, arm in ipairs(arms) do
        for name, parameter in pairs(parameters["padded"]) do
            assert((parameter - parameters[arm][name]):abs():max():get() == 0, "packing arms started with different weights")
        end
    end
    local padded = models.padded(first.padded.inputs)
    for _, arm in ipairs(arms) do
        logits_error[arm], gradients_error[arm] = 0, 0
        if arm ~= "padded" then
            local packed = models[arm](first[arm].inputs, first[arm].options)
            for index, part in ipairs(first.placement) do
                local packed_document = packed:select(1, part[1]):slice(1, part[2], part[3])
                local padded_document = padded:select(1, index):slice(1, 1, part[3] - part[2] + 1)
                local error_value = (packed_document - padded_document):abs():max():get()
                assert(error_value <= tolerance, "first-update logits differ across layouts: " .. error_value)
                logits_error[arm] = math.max(logits_error[arm], error_value)
            end
        end
    end
end)

sm.memory.scope(function()
    for _, arm in ipairs(arms) do loss(models[arm], first[arm]):backward() end
    for _, arm in ipairs(arms) do
        if arm ~= "padded" then
            for name, parameter in pairs(parameters.padded) do
                local error_value = (parameter.grad - parameters[arm][name].grad):abs():max():get()
                assert(error_value <= tolerance, "first-update gradients differ across layouts: " .. error_value)
                gradients_error[arm] = math.max(gradients_error[arm], error_value)
            end
        end
    end
end)

local function score(arm)
    return sm.no_grad(function()
        local total, active, losses = 0, 0, {}
        for index, batch in ipairs(heldout) do
            local value = sm.memory.scope(function() return loss(models[arm], batch[arm]):get() end)
            assert(value >= 0 and value < math.huge, "nonfinite held-out packing loss")
            losses[index] = value
            total, active = total + value * batch.active, active + batch.active
        end
        return total / active, losses
    end)
end
local before, initial_batches = {}, {}
for _, arm in ipairs(arms) do before[arm], initial_batches[arm] = score(arm) end

local elapsed, input_slots, attention_cells, timed_active, all_active = { packed = 0, padded = 0 },
    { packed = 0, padded = 0 }, { packed = 0, padded = 0 }, 0, 0
local traces = {}
for update, batch in ipairs(train) do
    all_active = all_active + batch.active
    if update > warmup then timed_active = timed_active + batch.active end
    local order = orders[(seed + update) % #orders + 1]
    local record = { update = update, active_targets = batch.active, order = order, arms = {} }
    for _, arm in ipairs(order) do
        local data = batch[arm]
        synchronize()
        local start = now()
        local value
        sm.memory.scope(function()
            optimizers[arm]:zero_grad()
            local objective = loss(models[arm], data)
            value = objective:get()
            assert(value >= 0 and value < math.huge, "nonfinite packing loss")
            objective:backward()
            optimizers[arm]:step()
        end)
        synchronize()
        local duration = now() - start
        local shape = data.inputs:shape()
        record.arms[arm] = { rows = shape[1], width = shape[2], elapsed_ms = duration, loss = value }
        if update > warmup and arm ~= "cropped" then
            elapsed[arm] = elapsed[arm] + duration
            input_slots[arm] = input_slots[arm] + data.inputs:numel()
            attention_cells[arm] = attention_cells[arm] + data.inputs:numel() * data.inputs:shape()[2]
        end
    end
    if cropped then
        for _, arm in ipairs(arms) do
            local error_value = math.abs(record.arms[arm].loss - record.arms.padded.loss)
            assert(error_value <= 4 * tolerance, "training loss diverged across layouts: " .. error_value)
        end
        traces[update] = record
    end
end
local final_losses, final_batches, heldout_errors = {}, {}, {}
for _, arm in ipairs(arms) do
    final_losses[arm], final_batches[arm] = score(arm)
    heldout_errors[arm] = 0
end
local heldout_targets, evaluations = 0, {}
for index, batch in ipairs(heldout) do
    heldout_targets = heldout_targets + batch.active
    local record = { batch = index, active_targets = batch.active, arms = {} }
    for _, arm in ipairs(arms) do
        local initial, final = initial_batches[arm][index], final_batches[arm][index]
        local error_value = math.abs(final - final_batches.padded[index])
        assert(error_value <= 4 * tolerance, "held-out packed and padded loss diverged: " .. error_value)
        heldout_errors[arm] = math.max(heldout_errors[arm], error_value)
        record.arms[arm] = { initial_loss = initial, final_loss = final }
    end
    evaluations[index] = record
end

if cropped then
    local function emit(kind, row) print("STAGE4 packing_comparison_" .. kind .. " " .. json.encode(row)) end
    emit("run", { format = 1, device = device, seed = seed, context = context, model = model_identity,
        corpus = fingerprint(content), train = train_id, heldout = holdout_id, train_bytes = split,
        documents_per_batch = batch_size, updates = updates, warmup_updates = warmup, heldout_batches = holdout_count,
        logits_max_error = logits_error, gradients_max_error = gradients_error })
    for _, record in ipairs(traces) do emit("update", record) end
    for _, record in ipairs(evaluations) do emit("eval", record) end
    return
end

print(("STAGE4 packing_scale_result seed=%d device=%s context=%d documents_per_batch=%d corpus=%s train=%s heldout=%s "
    .. "train_bytes=%d packed_updates=%d padded_updates=%d packed_active_targets=%d padded_active_targets=%d "
    .. "heldout_batches=%d heldout_targets=%d logits_max_error=%.9g gradients_max_error=%.9g heldout_max_loss_error=%.9g")
    :format(seed, device, context, batch_size, fingerprint(content), train_id, holdout_id, split, updates, updates,
        all_active, all_active, holdout_count, heldout_targets, logits_error.packed, gradients_error.packed,
        heldout_errors.packed))
for _, arm in ipairs(arms) do
    print(("STAGE4 packing_scale_arm arm=%s timed_updates=%d timed_active_targets=%d timed_input_slots=%d "
        .. "timed_dense_attention_cells=%d elapsed_ms=%.3f active_targets_per_second=%.3f "
        .. "initial_heldout_loss=%.9g final_heldout_loss=%.9g")
        :format(arm, updates - warmup, timed_active, input_slots[arm], attention_cells[arm], elapsed[arm],
            1000 * timed_active / elapsed[arm], before[arm], final_losses[arm]))
end
