-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Real pretrained TinyStories-1M GPT-Neo inference, tokenizer, cached decode,
-- and independent PyTorch/Transformers reference parity.
-- Usage: luajit benchmarks/stage4/pretrained.lua [cpu|cuda] [model-dir] [reference-json]

local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local now = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local model_dir = arg[2] or "build/pretrained/tinystories-1m"
local reference_path = arg[3] or "benchmarks/stage4/tinystories_reference.json"

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot open " .. path)
    local text = file:read("*a")
    file:close()
    return text
end

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(samples)
    table.sort(samples)
    return samples[math.floor((#samples + 1) / 2)]
end

local function max_abs(left, right)
    assert(#left == #right, "logit sample sizes differ")
    local value = 0
    for index = 1, #left do
        local delta = math.abs(left[index] - right[index])
        if delta > value then value = delta end
    end
    return value
end

local function row_values(row)
    local flat = row:contiguous():reshape({ row:numel() }):to("cpu"):to_table({ flat = true })
    return flat
end

local function check_sample(values, expected, tolerance)
    local error = 0
    for index, column in ipairs(expected.top5_indices) do
        error = math.max(error, math.abs(values[column + 1] - expected.top5_values[index]))
    end
    for index, value in ipairs(expected.first8) do
        error = math.max(error, math.abs(values[index] - value))
    end
    return error, error <= tolerance
end

local function argmax(values)
    local best, value = 1, -math.huge
    for index = 1, #values do
        if values[index] > value then best, value = index, values[index] end
    end
    return best, value
end

local function new_caches(config, context, batch)
    local caches = {}
    local depth = config.hidden_size / config.num_heads
    for index = 1, config.num_layers do
        caches[index] = sm.nn.KVCache({ batch = batch or 1, heads = config.num_heads, capacity = context,
            key_depth = depth, value_depth = depth, device = device })
    end
    return caches
end

local function reset_caches(caches)
    for index = 1, #caches do caches[index]:reset() end
end

local function memory_summary()
    local lua_kb = collectgarbage("count")
    if device ~= "cuda" then return ("lua_heap_kb=%.1f"):format(lua_kb) end
    local stats = sm.memory.stats()
    return ("lua_heap_kb=%.1f cuda_allocated=%d cuda_reserved=%d cuda_peak_allocated=%d cuda_peak_reserved=%d")
        :format(lua_kb, stats.allocated_bytes, stats.reserved_bytes, stats.peak_allocated_bytes, stats.peak_reserved_bytes)
end

local reference = json.decode(read_file(reference_path))
assert(type(reference) == "table" and reference.model == "roneneldan/TinyStories-1M",
    "unexpected pretrained reference fixture")
local model = gpt_neo.from_pretrained(model_dir, { device = device, context = 64 })
local config = model.config
assert(config.vocab_size == reference.config.vocab_size
    and config.hidden_size == reference.config.hidden_size
    and config.num_heads == reference.config.num_heads
    and config.num_layers == reference.config.num_layers
    and config.max_positions == reference.config.max_position_embeddings
    and config.window_size == reference.config.window_size,
    "pretrained config mismatch with reference fixture")
assert(config.context == 64, "pretrained model context mismatch")
local tokenizer = sm.tokenizer.from_pretrained(model_dir)
local tolerance = device == "cuda" and 5e-4 or 2e-4

local tokenizer_ids_match = true
local prompt_error, cached_error, reference_error = 0, 0, 0
local generated_match = true
local generated_summary = {}
local prompt_full_logits = {}

for prompt_index, prompt in ipairs(reference.prompts) do
    local encoded = tokenizer:encode(prompt.text)
    if #encoded ~= #prompt.engine_ids then tokenizer_ids_match = false end
    for index = 1, math.min(#encoded, #prompt.engine_ids) do
        if encoded[index] ~= prompt.engine_ids[index] then tokenizer_ids_match = false end
    end
    local input = sm.indices(encoded, { 1, #encoded }, { device = device })
    local full = sm.no_grad(function() return model(input) end)
    prompt_full_logits[prompt_index] = full
    local shape = full:shape()
    assert(#shape == 3 and shape[1] == 1 and shape[2] == #encoded and shape[3] == config.vocab_size,
        "unexpected GPT-Neo logits shape")
    for position = 1, #encoded do
        local values = row_values(full:select(1, 1):select(1, position))
        local error, ok = check_sample(values, prompt.positions[position], tolerance)
        prompt_error = math.max(prompt_error, error)
        reference_error = math.max(reference_error, error)
        assert(ok, "full prompt logits differ from reference for prompt " .. prompt_index ..
            " position " .. position)
    end

    local caches = new_caches(config, config.context)
    local prefill = sm.no_grad(function() return model(input, { caches = caches }) end)
    local prefill_last = row_values(prefill:select(1, 1):select(1, #encoded))
    local step_error = 0
    local next_token = argmax(prefill_last)
    generated_summary[prompt_index] = {}
    for step_index, expected in ipairs(prompt.greedy_steps) do
        local row
        if step_index == 1 then
            row = prefill_last
        else
            local token_input = sm.indices({ next_token }, { 1, 1 }, { device = device })
            local decoded_logits = sm.no_grad(function()
                return model(token_input, { caches = caches })
            end)
            row = row_values(decoded_logits:select(1, 1):select(1, 1))
        end
        local error, ok = check_sample(row, expected.logits, tolerance)
        step_error = math.max(step_error, error)
        assert(ok, "greedy logits differ from reference at prompt " .. prompt_index ..
            " step " .. step_index)
        local token = argmax(row)
        if token ~= expected.engine_token then generated_match = false end
        generated_summary[prompt_index][step_index] = token
        next_token = token
    end
    cached_error = math.max(cached_error, step_error)
    assert(caches[1]:length() == #encoded + #prompt.greedy_steps - 1 or
        caches[1]:length() == #encoded + #prompt.greedy_steps,
        "unexpected KV cache length after generation")
end

-- Chunked prefill parity on the first prompt.
local first_prompt = reference.prompts[1]
local first_ids = tokenizer:encode(first_prompt.text)
local first_input = sm.indices(first_ids, { 1, #first_ids }, { device = device })
local full_first = sm.no_grad(function() return model(first_input) end)
local split = math.floor(#first_ids / 2)
local chunk_caches = new_caches(config, config.context)
local part_one = sm.no_grad(function()
    return model(first_input:slice(2, 1, split), { caches = chunk_caches })
end)
local part_two = sm.no_grad(function()
    return model(first_input:slice(2, split + 1, #first_ids), { caches = chunk_caches })
end)
local chunked = sm.concat({ part_one, part_two }, 2)
local chunk_error = (chunked - full_first):abs():max():get()
cached_error = math.max(cached_error, chunk_error)

-- Batched trailing-padding prefill and cached decode parity against each unpadded row.
local second_prompt = reference.prompts[2]
local second_ids = tokenizer:encode(second_prompt.text)
local padded_length = math.max(#first_ids, #second_ids)
local pad_token = config.vocab_size
local padded_values, padding_values = {}, {}
for row, ids in ipairs({ first_ids, second_ids }) do
    for position = 1, padded_length do
        local valid = position <= #ids
        padded_values[#padded_values + 1] = valid and ids[position] or pad_token
        padding_values[#padding_values + 1] = valid and 0 or 1
    end
end
local padded_input = sm.indices(padded_values, { 2, padded_length }, { device = device })
local padding_mask = sm.tensor(padding_values, { 2, padded_length },
    { device = device, dtype = "float32" })
local padded_full = sm.no_grad(function()
    return model(padded_input, { padding_mask = padding_mask })
end)
local padded_error = math.max(
    (padded_full:select(1, 1) - prompt_full_logits[1]:select(1, 1)):abs():max():get(),
    (padded_full:select(1, 2):slice(1, 1, #second_ids)
        - prompt_full_logits[2]:select(1, 1)):abs():max():get())
local padded_caches = new_caches(config, config.context, 2)
local padded_chunks = {}
local chunk_size = 4
for first = 1, padded_length, chunk_size do
    local last = math.min(first + chunk_size - 1, padded_length)
    padded_chunks[#padded_chunks + 1] = sm.no_grad(function()
        return model(padded_input:slice(2, first, last), { caches = padded_caches,
            padding_mask = padding_mask:slice(2, 1, last) })
    end)
end
local padded_cached = sm.concat(padded_chunks, 2)
local padded_cached_error = (padded_cached - padded_full):abs():max():get()

local generation_values, generation_mask_values = {}, {}
for row, ids in ipairs({ first_ids, second_ids }) do
    local padding = padded_length - #ids
    for position = 1, padded_length do
        local valid = position > padding
        generation_values[#generation_values + 1] = valid and ids[position - padding] or pad_token
        generation_mask_values[#generation_mask_values + 1] = valid and 0 or 1
    end
end
local generation_padded_input = sm.indices(generation_values, { 2, padded_length }, { device = device })
local generation_padding_mask = sm.tensor(generation_mask_values, { 2, padded_length },
    { device = device, dtype = "float32" })

-- Public generation API parity with KV-cache and batched padding masks.
local function generation_position_ids(context, time)
    local mask = context.attention_mask
    if not mask then return nil end
    local batch, total = mask:shape()[1], mask:shape()[2]
    local start = total - time + 1
    assert(start >= 1, "generation attention_mask is shorter than the current chunk")
    local cpu = mask:to("cpu")
    local values = {}
    for row = 1, batch do
        local valid_count = 0
        for column = 1, total do
            local valid = cpu:get(row, column) == 0
            if valid then valid_count = valid_count + 1 end
            if column >= start then
                values[(row - 1) * time + (column - start + 1)] = valid and valid_count or 1
            end
        end
    end
    return sm.indices(values, { batch, time }, { device = device })
end

local function sequence_values(sequence)
    return sequence:to("cpu"):to_table({ flat = true })
end
local function token_matches(actual, expected)
    return #actual == #expected and (function()
        for index = 1, #actual do
            if tonumber(actual[index]) ~= tonumber(expected[index]) then return false end
        end
        return true
    end)()
end
local generation_caches
local function generation_forward(ids, context)
    if context.first then generation_caches = new_caches(config, config.context, context.rows) end
    return model(ids, { caches = generation_caches })
end
local generation_steps = #generated_summary[1]
local generation_output = sm.generation.generate(generation_forward, first_input,
    { max_new_tokens = generation_steps, use_cache = true })
local expected_generation = {}
for index = 1, #first_ids do expected_generation[#expected_generation + 1] = first_ids[index] end
for step = 1, generation_steps do expected_generation[#expected_generation + 1] = generated_summary[1][step] end
local generation_single_match = token_matches(sequence_values(generation_output.sequences), expected_generation)

local batch_cached_caches
local function batch_generation_cached(ids, context)
    if context.first then batch_cached_caches = new_caches(config, config.context, context.rows) end
    local time = ids:shape()[2]
    local positions = generation_position_ids(context, time)
    local model_options = { caches = batch_cached_caches }
    if context.attention_mask then model_options.padding_mask = context.attention_mask end
    if positions then model_options.position_ids = positions end
    return model(ids, model_options)
end
local function batch_generation_full(ids, context)
    local time = ids:shape()[2]
    local positions = generation_position_ids(context, time)
    local model_options = {}
    if context.attention_mask then model_options.padding_mask = context.attention_mask end
    if positions then model_options.position_ids = positions end
    return model(ids, model_options)
end
local batch_generation_steps = 4
local batch_cached = sm.generation.generate(batch_generation_cached, generation_padded_input, {
    max_new_tokens = batch_generation_steps, use_cache = true, attention_mask = generation_padding_mask,
})
local batch_full = sm.generation.generate(batch_generation_full, generation_padded_input, {
    max_new_tokens = batch_generation_steps, use_cache = false, attention_mask = generation_padding_mask,
})
local batch_cached_values = sequence_values(batch_cached.sequences)
local batch_full_values = sequence_values(batch_full.sequences)
local generation_batch_cache_parity = token_matches(batch_cached_values, batch_full_values)
local padded_length_out = padded_length + batch_generation_steps
local expected_row_one = {}
for index = 1, padded_length do
    expected_row_one[index] = generation_values[index]
end
for step = 1, batch_generation_steps do
    expected_row_one[padded_length + step] = reference.prompts[1].greedy_steps[step].engine_token
end
local row_one_actual = {}
for index = 1, padded_length_out do
    row_one_actual[index] = batch_cached_values[index]
end
local generation_batch_row1_match = token_matches(row_one_actual, expected_row_one)
local expected_row_two = {}
for index = 1, padded_length do
    expected_row_two[index] = generation_values[padded_length + index]
end
for step = 1, batch_generation_steps do
    expected_row_two[padded_length + step] = reference.prompts[2].greedy_steps[step].engine_token
end
local row_two_actual = {}
for index = 1, padded_length_out do
    row_two_actual[index] = batch_cached_values[padded_length_out + index]
end
local generation_batch_row2_match = token_matches(row_two_actual, expected_row_two)

-- Cached beam search with per-layer KV cache reordering on the real model.
local function beam_cache_group(layers)
    return {
        layers = layers,
        reorder = function(self, sources)
            for index = 1, #self.layers do self.layers[index]:reorder(sources) end
            return self
        end,
    }
end
local beam_layers, beam_group
local function beam_cached_forward(ids, context)
    if context.first then
        beam_layers = new_caches(config, config.context, context.rows)
        beam_group = beam_cache_group(beam_layers)
    end
    local time = ids:shape()[2]
    local positions = generation_position_ids(context, time)
    local model_options = { caches = beam_layers }
    if context.attention_mask then model_options.padding_mask = context.attention_mask end
    if positions then model_options.position_ids = positions end
    return { logits = model(ids, model_options), cache = beam_group }
end
local function beam_full_forward(ids, context)
    local time = ids:shape()[2]
    local positions = generation_position_ids(context, time)
    local model_options = {}
    if context.attention_mask then model_options.padding_mask = context.attention_mask end
    if positions then model_options.position_ids = positions end
    return model(ids, model_options)
end
local beam_full = sm.generation.generate(beam_full_forward, first_input,
    { max_new_tokens = 2, num_beams = 2, num_return_sequences = 2, output_scores = true })
local beam_cached = sm.generation.generate(beam_cached_forward, first_input,
    { max_new_tokens = 2, num_beams = 2, num_return_sequences = 2, output_scores = true, use_cache = true })
local generation_beam_cache_parity = token_matches(sequence_values(beam_full.sequences),
    sequence_values(beam_cached.sequences))
if generation_beam_cache_parity then
    for step = 1, #beam_full.scores do
        if (beam_full.scores[step] - beam_cached.scores[step]):abs():max():get() > tolerance then
            generation_beam_cache_parity = false
        end
    end
end
local function beam_scores_match(options, left_input, left_mask)
    local full = sm.generation.generate(beam_full_forward, left_input, options)
    local cached_options = {}
    for key, value in pairs(options) do cached_options[key] = value end
    cached_options.use_cache = true
    local cached = sm.generation.generate(beam_cached_forward, left_input, cached_options)
    if not token_matches(sequence_values(full.sequences), sequence_values(cached.sequences)) then
        return false
    end
    for step = 1, #full.scores do
        if (full.scores[step] - cached.scores[step]):abs():max():get() > tolerance then
            return false
        end
    end
    return true
end
local generation_batch_beam_cache_parity = beam_scores_match({
    max_new_tokens = 2, num_beams = 2, num_return_sequences = 2, output_scores = true,
    attention_mask = generation_padding_mask,
}, generation_padded_input, generation_padding_mask)

local passed = tokenizer_ids_match and generated_match and prompt_error <= tolerance
    and reference_error <= tolerance and cached_error <= tolerance
    and padded_error <= tolerance and padded_cached_error <= tolerance
    and generation_single_match and generation_batch_cache_parity
    and generation_batch_row1_match and generation_batch_row2_match
    and generation_beam_cache_parity and generation_batch_beam_cache_parity
print(("STAGE4 pretrained_result passed=%s device=%s model=%s revision=%s tokens=%d generated=%s tokenizer_ids_match=%s prompt_max_error=%.9g cached_max_error=%.9g padded_max_error=%.9g padded_cached_max_error=%.9g reference_max_error=%.9g generation_single_match=%s generation_batch_cache_parity=%s generation_batch_row1_match=%s generation_batch_row2_match=%s generation_beam_cache_parity=%s generation_batch_beam_cache_parity=%s tolerance=%g")
    :format(tostring(passed), device, reference.model, reference.revision, #first_ids,
        tostring(generated_match), tostring(tokenizer_ids_match), prompt_error, cached_error,
        padded_error, padded_cached_error, reference_error, tostring(generation_single_match),
        tostring(generation_batch_cache_parity), tostring(generation_batch_row1_match),
        tostring(generation_batch_row2_match), tostring(generation_beam_cache_parity),
        tostring(generation_batch_beam_cache_parity), tolerance))
assert(passed, "pretrained TinyStories parity checks failed")
print("STAGE4 pretrained_generated_text=" .. tokenizer:decode(generated_summary[1]))

local prefill_samples, decode_samples = {}, {}
for _ = 1, 5 do
    local caches = new_caches(config, config.context)
    synchronize()
    local start = now()
    sm.no_grad(function() model(first_input, { caches = caches }) end)
    synchronize()
    prefill_samples[#prefill_samples + 1] = now() - start
    local token_input = sm.indices({ generated_summary[1][1] }, { 1, 1 }, { device = device })
    synchronize()
    start = now()
    sm.no_grad(function() model(token_input, { caches = caches }) end)
    synchronize()
    decode_samples[#decode_samples + 1] = now() - start
end
local prefill_ms, decode_ms = median(prefill_samples), median(decode_samples)
print(("STAGE4 pretrained_timing_median_ms prefill_batch1=%.3f decode_per_token_batch1=%.3f prefill_tokens_per_sec=%.2f decode_tokens_per_sec=%.2f")
    :format(prefill_ms, decode_ms, #first_ids / (prefill_ms / 1000), 1 / (decode_ms / 1000)))
print(("STAGE4 pretrained_memory context=%d vocab=%d layers=%d hidden=%d heads=%d %s")
    :format(config.context, config.vocab_size, config.num_layers, config.hidden_size, config.num_heads, memory_summary()))
