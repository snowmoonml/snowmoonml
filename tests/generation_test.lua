-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixtures = dofile("tests/fixtures/generation.lua")
local beam_index_fixtures = require("tests.fixtures.generation_beam_indices")

local device = arg[1] or "cpu"

local function num(value)
    local result = tonumber(value)
    assert(result ~= nil, "expected a numeric token ID")
    return result
end

local function rows(value)
    local raw = value:to_table()
    local result = {}
    for row = 1, #raw do
        local current = {}
        for column = 1, #raw[row] do current[column] = num(raw[row][column]) end
        result[row] = current
    end
    return result
end

local function list(value)
    local raw = value:to_table()
    local result = {}
    for index = 1, #raw do result[index] = num(raw[index]) end
    return result
end

local function equal_rows(actual, expected, label)
    assert(#actual == #expected, label .. " row count")
    for row = 1, #expected do
        assert(#actual[row] == #expected[row],
            ("%s row %d length: expected %d, got %d"):format(label, row, #expected[row], #actual[row]))
        for column = 1, #expected[row] do
            assert(actual[row][column] == expected[row][column],
                ("%s [%d,%d]: expected %s, got %s"):format(label, row, column,
                    tostring(expected[row][column]), tostring(actual[row][column])))
        end
    end
end

local function flatten(values)
    local result = {}
    for row = 1, #values do
        for column = 1, #values[row] do result[#result + 1] = values[row][column] end
    end
    return result
end

local function prompt_tensor(values, dtype)
    local shape = { #values, #values[1] }
    return sm.indices(flatten(values), shape, { dtype = dtype or "int64", device = device })
end

-- Deterministic logits model shared with the PyTorch reference fixture.
local function deterministic_logits(ids, vocab)
    local shape = ids:shape()
    local raw = ids:to_table()
    local values = {}
    for row = 1, shape[1] do
        local hash = 7
        for index = 1, shape[2] do hash = (hash * 31 + num(raw[row][index])) % 1000003 end
        hash = (hash + shape[2] * 104729) % 1000003
        for token = 1, vocab do
            local z = (hash * 7919 + token * 104729 + token * token * 13) % 1000003
            values[(row - 1) * vocab + token] = z / 200000 - 2.5
        end
    end
    return sm.tensor(values, { shape[1], vocab }, { dtype = "float32", device = device })
end

-- HuggingFace-derived greedy and beam search fixtures -------------------------
for _, case in ipairs(fixtures.cases) do
    local forward = function(ids)
        return deterministic_logits(ids, case.vocab)
    end
    local options = { output_scores = true }
    for key, value in pairs(case.options) do options[key] = value end
    local out = sm.generation.generate(forward, prompt_tensor(case.prompt, "int64"), options)
    assert(out.sequences:dtype() == "int64" and out.sequences:device() == device)
    equal_rows(rows(out.sequences), case.sequences, case.name .. " sequences")
    if case.sequences_scores then
        assert(out.sequences_scores ~= nil, case.name .. " missing sequences_scores")
        assert(out.sequences_scores:dtype() == "float32" and out.sequences_scores:device() == device)
        local scores = out.sequences_scores:to_table()
        assert(#scores == #case.sequences_scores)
        for index = 1, #scores do
            assert(math.abs(scores[index] - case.sequences_scores[index]) < 5e-4,
                ("%s sequences_scores[%d]: %.8f vs %.8f"):format(case.name, index,
                    scores[index], case.sequences_scores[index]))
        end
    else
        assert(out.sequences_scores == nil, case.name .. " unexpected sequences_scores")
    end
    assert(#out.scores == #case.scores, case.name .. " score step count")
    for step = 1, #case.scores do
        local got = out.scores[step]
        assert(got:dtype() == "float32" and got:device() == device)
        local shape = got:shape()
        assert(shape[1] == #case.scores[step] and shape[2] == #case.scores[step][1])
        local values = got:to_table()
        for row = 1, shape[1] do
            for column = 1, shape[2] do
                local expected, actual = case.scores[step][row][column], values[row][column]
                if expected == -math.huge then
                    assert(actual == -math.huge, case.name .. " expected -inf")
                else
                    assert(math.abs(actual - expected) < 5e-4,
                        ("%s scores[%d][%d,%d]: %.8f vs %.8f"):format(case.name, step, row, column,
                            actual, expected))
                end
            end
        end
    end
end

-- Basic greedy behavior, length controls, dtype, logits ranks, and bfloat16 --
local function constant_forward(values, vocab, dtype)
    return function(ids)
        local shape = ids:shape()
        local output = {}
        for row = 1, shape[1] do
            for token = 1, vocab do output[(row - 1) * vocab + token] = values[token] end
        end
        return sm.tensor(output, { shape[1], vocab }, { dtype = dtype or "float32", device = device })
    end
end

local prompt = prompt_tensor({ { 1, 3 }, { 2, 2 } }, "int32")
local greedy = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_new_tokens = 3 })
assert(greedy.sequences:dtype() == "int32" and greedy.sequences:shape()[2] == 5)
equal_rows(rows(greedy.sequences), { { 1, 3, 2, 2, 2 }, { 2, 2, 2, 2, 2 } }, "int32 greedy")
assert(greedy.scores == nil and greedy.sequences_scores == nil)
local input_before = rows(prompt)
sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt, { max_new_tokens = 1 })
equal_rows(rows(prompt), input_before, "input_ids must not be modified")

local default_lengths = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt)
assert(default_lengths.sequences:shape()[2] == 2 + 20, "default generation budget should be 20")
local by_max_length = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_length = 6 })
assert(by_max_length.sequences:shape()[2] == 6, "max_length counts prompt tokens")
local override = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_length = 3, max_new_tokens = 2 })
assert(override.sequences:shape()[2] == 4, "max_new_tokens overrides max_length")
local zero = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_new_tokens = 0, output_scores = true })
assert(zero.sequences:shape()[2] == 2 and #zero.scores == 0)
equal_rows(rows(zero.sequences), { { 1, 3 }, { 2, 2 } }, "zero budget")
local zero_sample = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_new_tokens = 0, do_sample = true, num_return_sequences = 2, source = sm.random.generator(1) })
assert(zero_sample.sequences:shape()[1] == 4 and zero_sample.sequences:shape()[2] == 2)
equal_rows(rows(zero_sample.sequences), { { 1, 3 }, { 1, 3 }, { 2, 2 }, { 2, 2 } }, "zero sample rows")
local zero_beam = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_new_tokens = 0, num_beams = 3, num_return_sequences = 2, output_scores = true })
assert(zero_beam.sequences:shape()[1] == 4 and zero_beam.sequences:shape()[2] == 2)
assert(zero_beam.sequences_scores:dtype() == "float32" and #zero_beam.scores == 0)
for index = 1, 4 do assert(zero_beam.sequences_scores:get(index) == 0) end

-- Greedy output scores store processed logits.
local scored = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt,
    { max_new_tokens = 2, output_scores = true })
assert(#scored.scores == 2 and scored.scores[1]:dtype() == "float32")
check.tensor(scored.scores[1]:to("cpu"), { 2, 4 }, { 0, 4, 2, 1, 0, 4, 2, 1 })

-- 3D logits use the final time position; bfloat16 logits are promoted to FP32.
local three_d = sm.generation.generate(function(ids)
    local shape = ids:shape()
    local values = {}
    for row = 1, shape[1] do
        for time = 1, shape[2] do
            for token = 1, 4 do
                local value = time == shape[2] and ({ 0, 4, 2, 1 })[token] or 0
                values[#values + 1] = value
            end
        end
    end
    return sm.tensor(values, { shape[1], shape[2], 4 }, { dtype = "bfloat16", device = device })
end, prompt, { max_new_tokens = 2, output_scores = true })
equal_rows(rows(three_d.sequences), { { 1, 3, 2, 2 }, { 2, 2, 2, 2 } }, "3D bf16 logits")
assert(three_d.scores[1]:dtype() == "float32")

-- Batch EOS finishing, padding, multiple EOS tokens, and early stopping -------
local eos_prompt = prompt_tensor({ { 1 }, { 2 } }, "int64")
local eos_forward = function(ids)
    local shape = ids:shape()
    local values = {}
    local first = {}
    for row = 1, shape[1] do first[row] = num(ids:get(row, 1)) end
    for row = 1, shape[1] do
        local token
        if first[row] == 1 then
            token = 4 -- finishes immediately
        else
            token = shape[2] == 3 and 4 or 3 -- finishes on the third generated token
        end
        for candidate = 1, 4 do
            values[(row - 1) * 4 + candidate] = candidate == token and 5 or 0
        end
    end
    return sm.tensor(values, { shape[1], 4 }, { dtype = "float32", device = device })
end
local eos_out = sm.generation.generate(eos_forward, eos_prompt,
    { max_new_tokens = 5, eos_token_id = 4, pad_token_id = 2 })
equal_rows(rows(eos_out.sequences), { { 1, 4, 2, 2 }, { 2, 3, 3, 4 } }, "batch EOS padding")
local eos_multi = sm.generation.generate(eos_forward, eos_prompt,
    { max_new_tokens = 5, eos_token_id = { 3, 4 } })
equal_rows(rows(eos_multi.sequences), { { 1, 4 }, { 2, 3 } }, "multiple EOS tokens finish on step one")
assert(eos_multi.sequences:shape()[2] == 2 and eos_multi.sequences:dtype() == "int64")

-- Stopping criteria and custom logits processors ----------------------------
local criterion_calls = {}
local stopped = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt, {
    max_new_tokens = 6,
    stopping_criteria = {
        function(ids, context)
            criterion_calls[#criterion_calls + 1] = {
                shape = ids:shape(), step = context.step, generated = context.generated,
                length = context.length, prompt_length = context.prompt_length,
            }
            return false
        end,
        function(ids, context)
            return context.step == 2
        end,
    },
})
assert(#criterion_calls == 2, "criteria should run until the stop condition")
assert(criterion_calls[1].shape[2] == 3 and criterion_calls[2].shape[2] == 4)
assert(criterion_calls[2].generated == 2 and criterion_calls[2].length == 4)
assert(stopped.sequences:shape()[2] == 4)

local processor_calls = 0
local biased = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt, {
    max_new_tokens = 2,
    output_scores = true,
    repetition_penalty = 2,
    logits_processor = function(ids, logits, context)
        processor_calls = processor_calls + 1
        assert(ids:shape()[2] == context.length)
        local values = logits:to_table()
        local result = {}
        for row = 1, #values do
            for token = 1, #values[row] do
                result[#result + 1] = values[row][token] + (token == 3 and 10 or 0)
            end
        end
        return sm.tensor(result, logits:shape(), { dtype = "float32", device = device })
    end,
})
equal_rows(rows(biased.sequences), { { 1, 3, 3, 3 }, { 2, 2, 3, 3 } }, "logits processor bias")
assert(processor_calls == 2)

-- Processor sees repetition penalty before running, and receives full ids with cache.
local order_calls = {}
local order_out = sm.generation.generate(function(ids)
    return sm.tensor({ 2, 0, 1, 0 }, { 1, 4 }, { dtype = "float32", device = device })
end, prompt_tensor({ { 1 } }), {
    max_new_tokens = 1,
    output_scores = true,
    repetition_penalty = 2,
    logits_processor = function(ids, logits, context)
        order_calls[#order_calls + 1] = { ids = ids:shape()[2], logits = logits:to_table()[1] }
        local values = logits:to_table()
        values[1][3] = values[1][3] + 0.5
        return sm.tensor(values[1], { 1, 4 }, { dtype = "float32", device = device })
    end,
})
assert(order_calls[1].ids == 1 and math.abs(order_calls[1].logits[1] - 1) < 1e-6)
assert(order_calls[1].logits[3] == 1)
equal_rows(rows(order_out.sequences), { { 1, 3 } }, "processor ordering")
assert(math.abs(order_out.scores[1]:get(1, 3) - 1.5) < 1e-6)

-- no_repeat_ngram_size = 1 bans every seen token and errors if nothing remains.
local ngram_model = function(ids)
    local shape = ids:shape()
    local values = {}
    for row = 1, shape[1] do
        for token = 1, 3 do values[(row - 1) * 3 + token] = token == 1 and 5 or (token == 2 and 2 or 1) end
    end
    return sm.tensor(values, { shape[1], 3 }, { dtype = "float32", device = device })
end
local ngram_out = sm.generation.generate(ngram_model, prompt_tensor({ { 1 } }),
    { max_new_tokens = 2, no_repeat_ngram_size = 1 })
equal_rows(rows(ngram_out.sequences), { { 1, 2, 3 } }, "no repeat unigram")
check.fails("finite maximum", function()
    sm.generation.generate(ngram_model, prompt_tensor({ { 1 } }),
        { max_new_tokens = 3, no_repeat_ngram_size = 1 })
end)

-- suppress_tokens and begin_suppress_tokens ----------------------------------
local suppress_model = constant_forward({ 5, 4, 3, 2 }, 4)
local suppress_prompt = prompt_tensor({ { 1 } })
local suppressed = sm.generation.generate(suppress_model, suppress_prompt,
    { max_new_tokens = 2, suppress_tokens = { 1 } })
equal_rows(rows(suppressed.sequences), { { 1, 2, 2 } }, "suppress_tokens every step")
local begin_suppressed = sm.generation.generate(suppress_model, suppress_prompt,
    { max_new_tokens = 2, begin_suppress_tokens = { 1 } })
equal_rows(rows(begin_suppressed.sequences), { { 1, 2, 1 } }, "begin_suppress_tokens first step")
local disabled_suppress = sm.generation.generate(suppress_model, suppress_prompt,
    { max_new_tokens = 2, suppress_tokens = false, begin_suppress_tokens = false })
equal_rows(rows(disabled_suppress.sequences), { { 1, 1, 1 } }, "disabled suppress options")
local suppressed_eos_model = constant_forward({ 1, 1, 1, 5 }, 4)
local suppressed_eos = sm.generation.generate(suppressed_eos_model, suppress_prompt,
    { max_new_tokens = 2, eos_token_id = 4, suppress_tokens = { 4 } })
equal_rows(rows(suppressed_eos.sequences), { { 1, 1, 1 } }, "suppress_tokens masks EOS")
check.fails("generation suppress_tokens", function()
    sm.generation.generate(suppress_model, suppress_prompt,
        { max_new_tokens = 1, suppress_tokens = { 5 } })
end)
check.fails("generation begin_suppress_tokens", function()
    sm.generation.generate(suppress_model, suppress_prompt,
        { max_new_tokens = 1, begin_suppress_tokens = { 0 } })
end)
local min_keep_model = constant_forward({ 5, 5, 1, 1 }, 4)
local min_keep_out = sm.generation.generate(min_keep_model, suppress_prompt, {
    max_new_tokens = 64, do_sample = true, source = sm.random.key(91),
    top_p = 0.01, min_tokens_to_keep = 2,
})
local min_keep_seen = { [1] = false, [2] = false }
local min_keep_rows = rows(min_keep_out.sequences)
for index = 3, #min_keep_rows[1] do
    local token = min_keep_rows[1][index]
    assert(token == 1 or token == 2, "min_tokens_to_keep admitted a filtered token")
    min_keep_seen[token] = true
end
assert(min_keep_seen[1] and min_keep_seen[2])
check.fails("generation min_tokens_to_keep must be an integer >= 1", function()
    sm.generation.generate(min_keep_model, suppress_prompt, { max_new_tokens = 1, min_tokens_to_keep = 0 })
end)

-- min_new_tokens and min_length suppress EOS ---------------------------------
local eos_model = constant_forward({ 1, 1, 1, 5 }, 4)
local min_new = sm.generation.generate(eos_model, prompt_tensor({ { 1 } }),
    { max_new_tokens = 4, eos_token_id = 4, min_new_tokens = 2 })
equal_rows(rows(min_new.sequences), { { 1, 1, 1, 4 } }, "min_new_tokens blocks EOS")
local min_len = sm.generation.generate(eos_model, prompt_tensor({ { 1, 1 } }),
    { max_new_tokens = 4, eos_token_id = 4, min_length = 4 })
equal_rows(rows(min_len.sequences), { { 1, 1, 1, 1, 4 } }, "min_length blocks EOS")
local both_min = sm.generation.generate(eos_model, prompt_tensor({ { 1, 1 } }),
    { max_new_tokens = 5, eos_token_id = 4, min_length = 5, min_new_tokens = 3 })
equal_rows(rows(both_min.sequences), { { 1, 1, 1, 1, 1, 4 } }, "both minimum constraints")

-- Context fields and incremental (KV-cache) inputs --------------------------
local calls = {}
local function recording_forward(ids, context)
    local shape = ids:shape()
    calls[#calls + 1] = {
        rows = shape[1], time = shape[2], first = context.first, step = context.step,
        generated = context.generated, length = context.length, input_length = context.input_length,
        batch = context.batch, prompt_length = context.prompt_length, num_beams = context.num_beams,
        num_return_sequences = context.num_return_sequences, device = context.device,
        mask = context.attention_mask and {
            dtype = context.attention_mask:dtype(), shape = context.attention_mask:shape(),
            values = context.attention_mask:to_table(),
        } or nil,
    }
    return constant_forward({ 0, 4, 2, 1 }, 4)(ids)
end
local cached = sm.generation.generate(recording_forward, prompt,
    { max_new_tokens = 3, use_cache = true })
assert(#calls == 3)
assert(calls[1].rows == 2 and calls[1].time == 2 and calls[1].first == true)
assert(calls[1].step == 1 and calls[1].generated == 0 and calls[1].length == 2 and calls[1].input_length == 2)
assert(calls[2].rows == 2 and calls[2].time == 1 and calls[2].first == false)
assert(calls[2].step == 2 and calls[2].generated == 1 and calls[2].length == 3 and calls[2].input_length == 1)
assert(calls[3].time == 1 and calls[3].length == 4 and calls[3].generated == 2)
assert(calls[1].batch == 2 and calls[1].prompt_length == 2 and calls[1].num_beams == 1
    and calls[1].num_return_sequences == 1 and calls[1].device == device)
equal_rows(rows(cached.sequences), rows(greedy.sequences), "cached greedy output")

calls = {}
local full_calls = sm.generation.generate(recording_forward, prompt,
    { max_new_tokens = 3, use_cache = false })
assert(#calls == 3 and calls[1].time == 2 and calls[2].time == 3 and calls[3].time == 4)
assert(calls[2].input_length == 3 and calls[3].input_length == 4)

-- Sample expansion order: rows are repeated consecutively per batch item.
calls = {}
local expanded_forward = function(ids, context)
    local shape = ids:shape()
    calls[#calls + 1] = { rows = shape[1], batch = context.batch, returns = context.num_return_sequences }
    local values = {}
    for row = 1, shape[1] do
        local first = num(ids:get(row, 1))
        local pick = first == 1 and 1 or 3
        for token = 1, 4 do values[(row - 1) * 4 + token] = token == pick and 5 or 0 end
    end
    return sm.tensor(values, { shape[1], 4 }, { dtype = "float32", device = device })
end
local expanded = sm.generation.generate(expanded_forward, prompt_tensor({ { 1 }, { 3 } }), {
    max_new_tokens = 2, do_sample = true, source = sm.random.generator(9), num_return_sequences = 2,
})
assert(calls[1].rows == 4 and calls[1].batch == 2 and calls[1].returns == 2)
equal_rows(rows(expanded.sequences), { { 1, 1, 1 }, { 1, 1, 1 }, { 3, 3, 3 }, { 3, 3, 3 } },
    "num_return_sequences expansion order")

-- Attention masks extend with zeros and follow expansions/beam reordering.
local mask_prompt = prompt_tensor({ { 1, 2 }, { 3, 4 } }, "int32")
local mask_input = sm.tensor({ 1, 0, 0, 0 }, { 2, 2 }, { dtype = "float32", device = device })
local mask_calls = {}
local mask_out = sm.generation.generate(function(ids, context)
    local mask = context.attention_mask
    assert(mask ~= nil and mask:shape()[2] == context.length and mask:device() == device)
    local mask_rows = mask:to_table()
    mask_calls[#mask_calls + 1] = mask_rows
    local shape = ids:shape()
    local values = {}
    for row = 1, shape[1] do
        for token = 1, 4 do values[(row - 1) * 4 + token] = token == 2 and 5 or 0 end
    end
    return sm.tensor(values, { shape[1], 4 }, { dtype = "float32", device = device })
end, mask_prompt, {
    max_new_tokens = 2, do_sample = true, source = sm.random.generator(11),
    num_return_sequences = 2, attention_mask = mask_input,
})
assert(mask_out.sequences:shape()[1] == 4)
assert(#mask_calls == 2)
assert(mask_calls[1][1][1] == 1 and mask_calls[1][1][2] == 0)
assert(mask_calls[1][2][1] == 1 and mask_calls[1][3][1] == 0)
for row = 1, 4 do
    assert(#mask_calls[2][row] == 3 and mask_calls[2][row][3] == 0)
end
local bool_mask = sm.tensor({ true, false, false, false }, { 2, 2 }, { dtype = "bool", device = device })
local bool_seen
sm.generation.generate(function(ids, context)
    bool_seen = context.attention_mask
    return constant_forward({ 0, 4, 2, 1 }, 4)(ids)
end, mask_prompt, {
    max_new_tokens = 2, attention_mask = bool_mask, do_sample = true,
    source = sm.random.generator(12), num_return_sequences = 3,
})
assert(bool_seen:dtype() == "bool" and bool_seen:shape()[1] == 6 and bool_seen:shape()[2] == 3)
local mask_beam_seen
sm.generation.generate(function(ids, context)
    mask_beam_seen = context.attention_mask
    return deterministic_logits(ids, 5)
end, mask_prompt, { max_new_tokens = 2, num_beams = 2, attention_mask = mask_input })
assert(mask_beam_seen:shape()[1] == 4 and mask_beam_seen:shape()[2] == 3)

-- Sampling parity against manual step-by-step sm.sample_token ----------------
local function sampling_options(source)
    return {
        max_new_tokens = 4, do_sample = true, source = source, temperature = 0.8,
        top_k = 3, top_p = 0.9, num_return_sequences = 2, eos_token_id = 4,
        pad_token_id = 6, repetition_penalty = 1.3, no_repeat_ngram_size = 2,
        output_scores = true,
    }
end
local function unique_numbers(values)
    local seen, result = {}, {}
    for _, value in ipairs(values) do
        if not seen[value] then
            seen[value] = true
            result[#result + 1] = value
        end
    end
    return result
end
local function manual_process_rows(logits, sequence_rows)
    local parts = {}
    for row = 1, #sequence_rows do
        local row_logits = logits:slice(1, row, row)
        local tokens = sequence_rows[row]
        local unique = unique_numbers(tokens)
        local indices = sm.indices(unique, { 1, #unique }, { dtype = "int64", device = device })
        local gathered = row_logits:gather(2, indices)
        row_logits = row_logits:scatter(2, indices,
            sm.where(gathered:lt(0), gathered * 1.3, gathered / 1.3))
        local generated_ngrams = {}
        for start = 1, #tokens - 1 do
            local key = tostring(tokens[start]) .. "," .. tostring(tokens[start + 1])
            local next_token = tokens[start + 2]
            if next_token ~= nil then
                generated_ngrams[key] = generated_ngrams[key] or {}
                generated_ngrams[key][#generated_ngrams[key] + 1] = next_token
            end
        end
        local suffix_key = tostring(tokens[#tokens - 1]) .. "," .. tostring(tokens[#tokens])
        local banned = generated_ngrams[suffix_key]
        if banned then
            local banned_unique = unique_numbers(banned)
            local banned_indices = sm.indices(banned_unique, { 1, #banned_unique },
                { dtype = "int64", device = device })
            local values = sm.full({ 1, #banned_unique }, -math.huge,
                { dtype = "float32", device = device })
            row_logits = row_logits:scatter(2, banned_indices, values)
        end
        parts[row] = row_logits
    end
    return sm.concat(parts, 1)
end
local parity_prompt_values = { { 1, 2 }, { 3, 1 } }
local parity_source = sm.random.generator(123)
local parity_out = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 6)
end, prompt_tensor(parity_prompt_values, "int64"), sampling_options(parity_source))
local parity_state = parity_source:state_dict()
local manual_source = sm.random.generator(123)
local manual_rows = {}
for batch = 1, 2 do
    for _ = 1, 2 do
        local copy = {}
        for index = 1, 2 do copy[index] = parity_prompt_values[batch][index] end
        manual_rows[#manual_rows + 1] = copy
    end
end
local finished_rows, finished_count, manual_steps = {}, 0, 0
for step = 1, 4 do
    manual_steps = step
    local time = 2 + step - 1
    local flat = {}
    for row = 1, #manual_rows do
        for index = 1, time do flat[#flat + 1] = manual_rows[row][index] end
    end
    local ids = sm.indices(flat, { #manual_rows, time }, { dtype = "int64", device = device })
    local logits = deterministic_logits(ids, 6)
    logits = manual_process_rows(logits, manual_rows)
    local selected = sm.sample_token(logits, {
        source = manual_source, temperature = 0.8, top_k = 3, top_p = 0.9, dtype = "int64",
    }):to_table()
    for row = 1, #manual_rows do
        local token = num(selected[row])
        if finished_rows[row] then
            token = 6
        elseif token == 4 then
            finished_rows[row] = true
            finished_count = finished_count + 1
        end
        manual_rows[row][#manual_rows[row] + 1] = token
    end
    if finished_count == #manual_rows then break end
end
equal_rows(rows(parity_out.sequences), manual_rows, "sampling parity")
assert(#parity_out.scores == (manual_steps == 4 and 4 or 2), "sampling score count")
local manual_state = manual_source:state_dict()
for key, value in pairs(manual_state) do assert(parity_state[key] == value, "RNG state mismatch: " .. key) end

-- Greedy sampling controls and generator consumption -------------------------
local static_prompt = prompt_tensor({ { 1, 3 }, { 2, 2 } }, "int32")
local greedy_reference = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), static_prompt,
    { max_new_tokens = 3 })
local untouched = sm.random.generator(77)
local temp_zero = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), static_prompt,
    { max_new_tokens = 3, do_sample = true, temperature = 0, source = untouched, top_p = 0.5 })
equal_rows(rows(temp_zero.sequences), rows(greedy_reference.sequences), "temperature=0 greedy sampling")
assert(untouched:state_dict().block_low == 0, "greedy sampling must not consume randomness")
local topk_one = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), static_prompt,
    { max_new_tokens = 3, do_sample = true, top_k = 1 })
equal_rows(rows(topk_one.sequences), rows(greedy_reference.sequences), "top_k=1 greedy sampling")
local unused = sm.random.generator(88)
local greedy_with_source = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), static_prompt,
    { max_new_tokens = 3, source = unused })
equal_rows(rows(greedy_with_source.sequences), rows(greedy_reference.sequences), "greedy ignores source")
assert(unused:state_dict().block_low == 0)

-- Beam search extras: callbacks, int32, scores optionality, and closure ---------
local beam_processor_calls = 0
local beam_processed = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, prompt_tensor({ { 1, 2 } }), {
    max_new_tokens = 2, num_beams = 2, output_scores = true,
    logits_processor = function(ids, logits, context)
        beam_processor_calls = beam_processor_calls + 1
        assert(logits:shape()[1] == 2 and context.num_beams == 2)
        local values = logits:to_table()
        for row = 1, #values do
            for token = 1, #values[row] do assert(values[row][token] <= 1e-4) end
            values[row][1] = values[row][1] + 0.25
        end
        return sm.tensor(flatten(values), logits:shape(), { dtype = "float32", device = device })
    end,
})
assert(beam_processor_calls == 2 and beam_processed.sequences:shape()[2] == 4)
local beam_stop_calls = {}
local beam_stopped = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, prompt_tensor({ { 1, 2 } }), {
    max_new_tokens = 4, num_beams = 2,
    stopping_criteria = function(ids, context)
        beam_stop_calls[#beam_stop_calls + 1] = {
            shape = ids:shape(), step = context.step, rows = context.rows,
        }
        return context.step == 2
    end,
})
assert(#beam_stop_calls == 2 and beam_stop_calls[2].shape[2] == 4
    and beam_stop_calls[2].rows == 2 and beam_stopped.sequences:shape()[2] == 4)
assert(beam_stopped.scores == nil)
local beam_i32_prompt = prompt_tensor({ { 1, 2 }, { 3, 1 } }, "int32")
local beam_i32 = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, beam_i32_prompt, { max_new_tokens = 3, num_beams = 2 })
assert(beam_i32.sequences:dtype() == "int32")
local beam_i64 = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, prompt_tensor({ { 1, 2 }, { 3, 1 } }, "int64"), { max_new_tokens = 3, num_beams = 2 })
equal_rows(rows(beam_i32.sequences), rows(beam_i64.sequences), "int32 beam search")

-- Beam sampling: greedy controls, RNG consumption, reproducibility, shapes ------
local deterministic_beam = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, output_scores = true,
})
local untouched_beam = sm.random.generator(77)
local zero_temperature_beam = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, do_sample = true,
    temperature = 0, source = untouched_beam, output_scores = true,
})
local top_one_beam = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 5)
end, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, do_sample = true,
    top_k = 1, output_scores = true,
})
assert(untouched_beam:state_dict().block_low == 0)
equal_rows(rows(zero_temperature_beam.sequences), rows(deterministic_beam.sequences),
    "beam sampling temperature=0 is deterministic beam search")
equal_rows(rows(top_one_beam.sequences), rows(deterministic_beam.sequences),
    "beam sampling top_k=1 is deterministic beam search")
for step = 1, #deterministic_beam.scores do
    assert((zero_temperature_beam.scores[step] - deterministic_beam.scores[step]):abs():max():get() == 0)
    assert((top_one_beam.scores[step] - deterministic_beam.scores[step]):abs():max():get() == 0)
end
assert((zero_temperature_beam.sequences_scores - deterministic_beam.sequences_scores):abs():max():get() == 0)

local beam_sampling_key = sm.random.key(4242)
local function beam_sampling_run(key)
    return sm.generation.generate(function(ids)
        return deterministic_logits(ids, 6)
    end, prompt_tensor({ { 1, 2 }, { 3, 1 } }, "int32"), {
        max_new_tokens = 3, num_beams = 3, num_return_sequences = 2, do_sample = true,
        source = key, temperature = 0.8, top_k = 4, top_p = 0.95,
        eos_token_id = 5, pad_token_id = 6, output_scores = true,
    })
end
local sampled_a = beam_sampling_run(beam_sampling_key)
local sampled_b = beam_sampling_run(beam_sampling_key)
assert(sampled_a.sequences:dtype() == "int32" and sampled_a.sequences:shape()[1] == 4)
assert(sampled_a.sequences_scores:shape()[1] == 4 and sampled_a.sequences_scores:dtype() == "float32")
assert(#sampled_a.scores >= 1 and #sampled_a.scores <= 3)
for step = 1, #sampled_a.scores do
    assert(sampled_a.scores[step]:shape()[1] == 6 and sampled_a.scores[step]:shape()[2] == 6)
    assert(sampled_a.scores[step]:dtype() == "float32" and sampled_a.scores[step]:device() == device)
end
equal_rows(rows(sampled_a.sequences), rows(sampled_b.sequences), "beam sampling key reproducibility")
assert((sampled_a.sequences_scores - sampled_b.sequences_scores):abs():max():get() == 0)
assert(sampled_a.scores[1]:eq(sampled_b.scores[1]):all():get())
assert(sampled_a.sequences_scores:shape()[1] == 4)

local beam_sample_rng = sm.random.generator(777)
sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end, prompt_tensor({ { 1, 2 } }), {
    max_new_tokens = 1, num_beams = 2, do_sample = true, source = beam_sample_rng,
})
assert(beam_sample_rng:state_dict().block_low == 4,
    "one beam-sampling step consumes 2*num_beams draws per prompt row")

-- Beam sampling parity against an explicit step-by-step reference -------------
local function manual_warper(scores, temperature, top_k, top_p, min_keep)
    local result = temperature ~= 1 and scores / temperature or scores
    local width = result:shape()[2]
    if top_k > 0 then
        local limit = math.min(width, math.max(top_k, min_keep))
        if limit < width then
            local top = sm.topk(result, limit, 2, { dtype = "int64" })
            local threshold = top:slice(2, limit, limit)
            result = sm.where(threshold:le(result), result, -math.huge)
        end
    end
    if top_p < 1 then
        local sorted, indices = sm.sort(result, 2, { descending = true, dtype = "int64" })
        local probs = sm.nn.softmax(sorted, 2)
        local cumulative = sm.cumsum(probs, 2)
        local remove = cumulative:le(1 - top_p)
        local filtered = sm.where(remove, -math.huge, sorted)
        if min_keep > 1 and min_keep <= width then
            local top = sm.topk(sorted, min_keep, 2, { dtype = "int64" })
            local threshold = top:slice(2, min_keep, min_keep)
            local forced = threshold:le(sorted)
            filtered = sm.where(forced, sorted, filtered)
        end
        result = sm.scatter(result, 2, indices, filtered)
    end
    return result
end
local beam_sample_options = {
    max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, do_sample = true,
    source = sm.random.generator(2025), temperature = 0.8, top_k = 4, top_p = 0.9,
    length_penalty = 0.8, repetition_penalty = 1.3, no_repeat_ngram_size = 2, output_scores = true,
}
local beam_sample_result = sm.generation.generate(function(ids)
    return deterministic_logits(ids, 6)
end, prompt_tensor({ { 1, 2 } }), beam_sample_options)
local reference_source = sm.random.generator(2025)
local reference_rows = { { 1, 2 }, { 1, 2 } }
local reference_scores = { 0, -1e9 }
local reference_step_scores = {}
for step = 1, 3 do
    local time = 2 + step - 1
    local flat_ids = {}
    for row = 1, 2 do
        for column = 1, time do flat_ids[#flat_ids + 1] = reference_rows[row][column] end
    end
    local ids = sm.indices(flat_ids, { 2, time }, { dtype = "int64", device = device })
    local logits = deterministic_logits(ids, 6)
    local log_probs = sm.nn.log_softmax(logits, 2)
    local processed = manual_process_rows(log_probs, reference_rows)
    local warped = manual_warper(processed, 0.8, 4, 0.9, 2)
    reference_step_scores[step] = warped
    local beam_tensor = sm.tensor(reference_scores, { 2 }, { dtype = "float32", device = device })
    local combined = warped + beam_tensor:reshape({ 2, 1 })
    local flattened = combined:reshape({ 1, 12 })
    local maximum = flattened:max(2, true)
    local weights = (flattened - maximum):exp()
    local picks = {}
    for draw = 1, 4 do
        local picked = sm.categorical(weights, reference_source, { axis = 2, dtype = "int64" })
        local index = num(picked:to_table()[1])
        picks[draw] = index
        weights = sm.scatter(weights, 2, sm.indices({ index }, { 1, 1 }, { dtype = "int64", device = device }),
            sm.zeros({ 1, 1 }, { device = device }))
    end
    local row_scores = flattened:to_table()[1]
    local candidates = {}
    for draw = 1, 4 do
        candidates[#candidates + 1] = { index = picks[draw], score = row_scores[picks[draw]] }
    end
    table.sort(candidates, function(left, right)
        if left.score == right.score then return left.index < right.index end
        return left.score > right.score
    end)
    local next_rows, next_scores = {}, {}
    for beam = 1, 2 do
        local candidate = candidates[beam]
        local source_beam = math.floor((candidate.index - 1) / 6) + 1
        local token = (candidate.index - 1) % 6 + 1
        next_scores[beam] = candidate.score
        local copy = {}
        for column = 1, #reference_rows[source_beam] do copy[column] = reference_rows[source_beam][column] end
        copy[#copy + 1] = token
        next_rows[beam] = copy
    end
    reference_rows, reference_scores = next_rows, next_scores
end
local reference_order = {}
for beam = 1, 2 do
    reference_order[beam] = { score = reference_scores[beam] / (5 ^ 0.8), row = reference_rows[beam], index = beam }
end
table.sort(reference_order, function(left, right)
    if left.score == right.score then return left.index > right.index end
    return left.score > right.score
end)
equal_rows(rows(beam_sample_result.sequences), { reference_order[1].row, reference_order[2].row },
    "beam sampling manual parity")
assert(#beam_sample_result.scores == 3)
local function tensor_close(left, right, tolerance)
    local left_rows, right_rows = left:to_table(), right:to_table()
    if #left_rows ~= #right_rows then return false end
    for row = 1, #left_rows do
        if #left_rows[row] ~= #right_rows[row] then return false end
        for column = 1, #left_rows[row] do
            local a, b = tonumber(left_rows[row][column]), tonumber(right_rows[row][column])
            if a ~= b then
                if not (a == a and b == b and math.abs(a) < math.huge and math.abs(b) < math.huge
                    and math.abs(a - b) <= tolerance) then return false end
            end
        end
    end
    return true
end
for step = 1, 3 do
    assert(tensor_close(beam_sample_result.scores[step], reference_step_scores[step], 1e-6),
        "beam sampling score parity failed at step " .. step)
end
local result_scores = beam_sample_result.sequences_scores:to_table()
for index = 1, 2 do
    assert(math.abs(result_scores[index] - reference_order[index].score) < 5e-4,
        "beam sampling hypothesis score parity failed")
end
local result_state = beam_sample_options.source:state_dict()
local reference_state = reference_source:state_dict()
assert(result_state.block_low == reference_state.block_low and result_state.block_high == reference_state.block_high,
    "beam sampling RNG consumption differs from the manual reference")

-- Ordinary sampling with an immutable random key is reproducible across steps --
local ordinary_key = sm.random.key(1357)
local function run_ordinary_key(key)
    return sm.generation.generate(function(ids)
        return deterministic_logits(ids, 6)
    end, prompt_tensor({ { 1, 2 } }), {
        max_new_tokens = 3, do_sample = true, source = key, temperature = 0.8,
        top_k = 3, top_p = 0.9, num_return_sequences = 2, output_scores = true,
    })
end
local ordinary_a = run_ordinary_key(ordinary_key)
local ordinary_b = run_ordinary_key(ordinary_key)
equal_rows(rows(ordinary_a.sequences), rows(ordinary_b.sequences), "key sampling reproducibility")
assert(tensor_close(ordinary_a.scores[1], ordinary_b.scores[1], 0))
assert(tensor_close(ordinary_a.scores[2], ordinary_b.scores[2], 0))

-- Beam sampling attention-mask expansion and callback context ------------------
local beam_sample_calls = {}
local beam_sample_mask = sm.tensor({ 1, 0, 0, 0 }, { 2, 2 }, { dtype = "float32", device = device })
local beam_sample_context_out = sm.generation.generate(function(ids, context)
    assert(context.attention_mask ~= nil and context.attention_mask:shape()[1] == 6)
    assert(context.attention_mask:shape()[2] == context.length)
    return deterministic_logits(ids, 6)
end, prompt_tensor({ { 1, 2 }, { 3, 1 } }, "int64"), {
    max_new_tokens = 2, num_beams = 3, num_return_sequences = 2, do_sample = true,
    source = sm.random.key(7), temperature = 0.9, attention_mask = beam_sample_mask,
    logits_processor = function(ids, logits, context)
        beam_sample_calls[#beam_sample_calls + 1] = {
            ids_rows = ids:shape()[1], logits_rows = logits:shape()[1], batch = context.batch,
            beams = context.num_beams, returns = context.num_return_sequences,
            group = context.beam_group, groups = context.num_beam_groups,
            mask_shape = context.attention_mask and context.attention_mask:shape(),
        }
        return logits
    end,
})
assert(beam_sample_context_out.sequences:shape()[1] == 4)
assert(beam_sample_context_out.scores == nil)
assert(#beam_sample_calls == 2)
for step = 1, 2 do
    local call = beam_sample_calls[step]
    assert(call.ids_rows == 6 and call.logits_rows == 6)
    assert(call.batch == 2 and call.beams == 3 and call.returns == 2)
    assert(call.group == 1 and call.groups == 1)
    assert(#call.mask_shape == 2 and call.mask_shape[1] == 6 and call.mask_shape[2] == step + 1)
end

-- Diverse group beam search: callbacks, masks, and context fields ---------------
local group_forward_masks = {}
local group_processor_calls = {}
local group_mask = sm.tensor({ 1, 0, 0, 0 }, { 2, 2 }, { dtype = "float32", device = device })
local group_test = sm.generation.generate(function(ids, context)
    assert(context.attention_mask ~= nil and context.num_beam_groups == 2)
    group_forward_masks[#group_forward_masks + 1] = {
        shape = context.attention_mask:shape(), rows = ids:shape()[1], length = context.length,
    }
    return deterministic_logits(ids, 6)
end, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 2, num_beams = 4, num_beam_groups = 2, diversity_penalty = 1.0,
    num_return_sequences = 2, attention_mask = group_mask, output_scores = true,
    logits_processor = function(ids, logits, context)
        group_processor_calls[#group_processor_calls + 1] = {
            ids_rows = ids:shape()[1], logits_rows = logits:shape()[1],
            group = context.beam_group, groups = context.num_beam_groups,
            batch = context.batch, beams = context.num_beams,
            returns = context.num_return_sequences,
            mask_shape = context.attention_mask and context.attention_mask:shape(),
        }
        return logits
    end,
})
assert(group_test.sequences:shape()[1] == 4 and group_test.sequences_scores:shape()[1] == 4)
assert(#group_test.scores == 2 and group_test.scores[1]:shape()[1] == 8
    and group_test.scores[2]:shape()[1] == 8)
assert(#group_forward_masks == 2)
assert(group_forward_masks[1].rows == 8 and group_forward_masks[1].length == 2)
assert(group_forward_masks[1].shape[1] == 8 and group_forward_masks[1].shape[2] == 2)
assert(group_forward_masks[2].shape[1] == 8 and group_forward_masks[2].shape[2] == 3)
assert(#group_processor_calls == 4)
for step = 1, 2 do
    for group = 1, 2 do
        local call = group_processor_calls[(step - 1) * 2 + group]
        assert(call.group == group and call.groups == 2)
        assert(call.ids_rows == 4 and call.logits_rows == 4)
        assert(call.batch == 2 and call.beams == 4 and call.returns == 2)
        assert(#call.mask_shape == 2 and call.mask_shape[1] == 4 and call.mask_shape[2] == step + 1)
    end
end

-- Encoder-decoder decoder-prefix closure generation ---------------------------
local memory = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2 }, { dtype = "float32", device = device })
local encoder_decoder = sm.generation.generate(function(ids, context)
    assert(memory:device() == device and context.batch == 1)
    local shape = ids:shape()
    local last = num(ids:get(1, shape[2]))
    local target = last % 4 + 1
    local values = {}
    for token = 1, 4 do values[token] = token == target and 5 or 0 end
    return sm.tensor(values, { 1, 4 }, { dtype = "float32", device = device })
end, prompt_tensor({ { 1 } }), { max_new_tokens = 3 })
equal_rows(rows(encoder_decoder.sequences), { { 1, 2, 3, 4 } }, "encoder-decoder closure")

-- Causal attention module with explicit KVCache and no_grad generation --------
local width, vocabulary = 8, 7
local embed = sm.nn.Embedding(vocabulary, width, { seed = 11, device = device })
local attention = sm.nn.Attention(width, { heads = 2, context = 8, seed = 12, device = device })
local head = sm.nn.Linear(width, vocabulary, { seed = 13, weight = embed.weight, device = device })
local function full_forward(ids)
    return head(attention(embed(ids)))
end
local generation_caches
local function cached_forward(ids, context)
    local shape = ids:shape()
    assert(ids:reshape({ shape[1] * shape[2] }):numel() == shape[1] * shape[2],
        "incremental inputs must be contiguous and reshapeable")
    if context.first then
        generation_caches = {
            sm.nn.KVCache({ batch = context.rows, heads = 2, capacity = 8, key_depth = 4, device = device }),
        }
    end
    return head(attention(embed(ids), { cache = generation_caches[1] }))
end
local cache_prompt = prompt_tensor({ { 1, 2, 3 }, { 6, 5, 1 } }, "int64")
local full_result = sm.generation.generate(full_forward, cache_prompt,
    { max_new_tokens = 4, output_scores = true })
local cached_result = sm.generation.generate(cached_forward, cache_prompt,
    { max_new_tokens = 4, use_cache = true, output_scores = true })
equal_rows(rows(full_result.sequences), rows(cached_result.sequences), "cached attention sequence")
for step = 1, #full_result.scores do
    local difference = (full_result.scores[step] - cached_result.scores[step]):abs():max():get()
    assert(difference < 1e-4, "cached attention logits differ from full forward")
end
for _, parameter in ipairs(embed:parameters()) do assert(parameter.grad == nil) end
for _, parameter in ipairs(attention:parameters()) do assert(parameter.grad == nil) end
for _, parameter in ipairs(head:parameters()) do assert(parameter.grad == nil) end

do
-- Assisted/speculative greedy decoding hooks ---------------------------------
local function next_token_logits(ids, vocabulary, assistant_mismatch)
    local shape = ids:shape()
    local raw = ids:to_table()
    local values = {}
    for position = 1, shape[2] do
        local token = num(raw[1][position])
        local predicted = token % vocabulary + 1
        if assistant_mismatch and position % 4 == 0 then predicted = predicted % vocabulary + 1 end
        for class = 1, vocabulary do
            values[(position - 1) * vocabulary + class] = class == predicted and 5 or 0
        end
    end
    return sm.tensor(values, { 1, shape[2], vocabulary }, { dtype = "float32", device = device })
end
local spec_vocab = 7
local spec_prompt = prompt_tensor({ { 2, 1, 3 } })
local spec_forward = function(ids) return next_token_logits(ids, spec_vocab, false) end
local spec_assistant = function(ids)
    local logits = next_token_logits(ids, spec_vocab, true)
    local shape = logits:shape()
    return logits:select(2, shape[2]):contiguous()
end
local spec_greedy = sm.generation.generate(spec_forward, spec_prompt,
    { max_new_tokens = 6, output_scores = true })
local spec_greedy5 = sm.generation.generate(spec_forward, spec_prompt,
    { max_new_tokens = 5, output_scores = true })
local spec_result = sm.generation.generate(spec_forward, spec_prompt, {
    max_new_tokens = 6, output_scores = true, assistant_model = spec_assistant,
    num_assistant_tokens = 3,
})
equal_rows(rows(spec_result.sequences), rows(spec_greedy.sequences), "speculative sequences match greedy")
assert(#spec_result.scores == #spec_greedy.scores, "speculative score count")
for step = 1, #spec_greedy.scores do
    local difference = (spec_result.scores[step] - spec_greedy.scores[step]):abs():max():get()
    assert(difference == 0, "speculative score logits must equal greedy logits")
end
-- Context fields and assistant/stateless calls plus EOS and budget capping.
local spec_assistant_calls, spec_target_calls = {}, {}
local context_assistant = function(ids, context)
    spec_assistant_calls[#spec_assistant_calls + 1] = {
        length = ids:shape()[2], first = context.first,
        role = context.speculative_role, draft = context.speculative_draft_index,
        input_length = context.input_length, cache_length = context.cache_length,
        mask_shape = context.attention_mask and context.attention_mask:shape(),
    }
    return spec_assistant(ids)
end
local context_target = function(ids, context)
    spec_target_calls[#spec_target_calls + 1] = {
        length = ids:shape()[2], first = context.first, role = context.speculative_role,
        drafts = context.speculative_draft_tokens, input_length = context.input_length,
        cache_length = context.cache_length, full_length = context.length,
        generated = context.generated, step = context.step,
        mask_shape = context.attention_mask and context.attention_mask:shape(),
    }
    return spec_forward(ids)
end
local context_mask = sm.tensor({ 1, 1, 1 }, { 1, 3 }, { dtype = "float32", device = device })
local context_result = sm.generation.generate(context_target, spec_prompt, {
    max_new_tokens = 4, assistant_model = context_assistant, num_assistant_tokens = 2,
    attention_mask = context_mask,
})
assert(#context_result.sequences:to_table()[1] == 7, "speculative context sequence length")
assert(#spec_target_calls >= 1 and spec_target_calls[1].role == "target"
    and spec_target_calls[1].speculative_role == nil and spec_target_calls[1].drafts == 2
    and spec_target_calls[1].first == true and spec_target_calls[1].cache_length == 0
    and spec_target_calls[1].mask_shape[2] == 5, "speculative target context fields")
assert(#spec_assistant_calls >= 2 and spec_assistant_calls[1].role == "assistant"
    and spec_assistant_calls[1].draft == 1 and spec_assistant_calls[1].first == true
    and spec_assistant_calls[2].draft == 2 and spec_assistant_calls[2].length == 4
    and spec_assistant_calls[1].mask_shape[2] == 3 and spec_assistant_calls[2].mask_shape[2] == 4,
    "speculative assistant context fields")
local spec_eos_greedy = sm.generation.generate(spec_forward, prompt_tensor({ { 1, 2 } }), { max_new_tokens = 8, eos_token_id = 5 })
local spec_eos_result = sm.generation.generate(spec_forward, prompt_tensor({ { 1, 2 } }), {
    max_new_tokens = 8, eos_token_id = 5, assistant_model = spec_assistant, num_assistant_tokens = 4,
})
equal_rows(rows(spec_eos_result.sequences), rows(spec_eos_greedy.sequences), "speculative EOS stop")
assert(rows(spec_eos_result.sequences)[1][#rows(spec_eos_result.sequences)[1]] == 5,
    "speculative EOS final token")
local spec_capped = sm.generation.generate(spec_forward, spec_prompt,
    { max_new_tokens = 2, assistant_model = spec_assistant, num_assistant_tokens = 8 })
assert(spec_capped.sequences:shape()[2] == 5, "speculative budget cap")
-- Cache-aware target and assistant output-table hooks with truncation tracking.
local target_cache_log, target_inputs = {}, {}
local target_fake_cache = { length = 0 }
function target_fake_cache:truncate(length)
    assert(type(length) == "number" and length >= 0 and length <= self.length)
    self.length = length
    target_cache_log[#target_cache_log + 1] = length
end
local cache_target = function(ids, context)
    target_cache_log[#target_cache_log + 1] = { input = ids:shape()[2], cache_length = context.cache_length }
    local logits = next_token_logits(ids, spec_vocab, false)
    target_fake_cache.length = target_fake_cache.length + ids:shape()[2]
    target_inputs[#target_inputs + 1] = ids:shape()[2]
    return { logits = logits, cache = target_fake_cache }
end
local cache_target_result = sm.generation.generate(cache_target, spec_prompt, {
    max_new_tokens = 5, use_cache = true, assistant_model = spec_assistant, num_assistant_tokens = 2,
})
equal_rows(rows(cache_target_result.sequences), rows(spec_greedy5.sequences), "speculative cache target")
assert(target_inputs[1] == 5 and target_inputs[2] == 3, "speculative cache incremental input lengths")
local cache_events = 0
for _, event in ipairs(target_cache_log) do
    if type(event) == "table" then
        assert(event.cache_length == 0 and target_inputs[1] == 5 or event.cache_length > 0,
            "speculative target cache_length context")
        cache_events = cache_events + 1
    end
end
assert(cache_events >= 2 and #target_cache_log > cache_events, "speculative target cache truncation calls")

local assistant_cache_log, assistant_inputs = {}, {}
local assistant_fake_cache = { length = 0 }
function assistant_fake_cache:truncate(length)
    assert(length >= 0 and length <= self.length)
    self.length = length
    assistant_cache_log[#assistant_cache_log + 1] = length
end
local cache_assistant = function(ids, context)
    assistant_inputs[#assistant_inputs + 1] = ids:shape()[2]
    local logits = next_token_logits(ids, spec_vocab, true)
    assistant_fake_cache.length = assistant_fake_cache.length + ids:shape()[2]
    return { logits = logits, cache = assistant_fake_cache }
end
local assistant_cache_result = sm.generation.generate(spec_forward, spec_prompt, {
    max_new_tokens = 5, assistant_model = cache_assistant, num_assistant_tokens = 2,
})
equal_rows(rows(assistant_cache_result.sequences), rows(spec_greedy5.sequences), "speculative cache assistant")
assert(assistant_inputs[1] == 3 and assistant_inputs[2] == 1, "speculative assistant incremental drafts")
assert(#assistant_cache_log >= 1, "speculative assistant cache truncations")
-- Real KVCache attention target returning { logits, cache } matches full greedy.
local speculative_cache
local function speculative_cached_forward(ids, context)
    if context.first then
        speculative_cache = sm.nn.KVCache({ batch = 1, heads = 2, capacity = 16,
            key_depth = 4, device = device })
    end
    return { logits = head(attention(embed(ids), { cache = speculative_cache })),
        cache = speculative_cache }
end
local kv_prompt = prompt_tensor({ { 1, 2, 3 } })
local kv_greedy = sm.generation.generate(full_forward, kv_prompt,
    { max_new_tokens = 5, output_scores = true })
local kv_speculative = sm.generation.generate(speculative_cached_forward, kv_prompt, {
    max_new_tokens = 5, use_cache = true, output_scores = true,
    assistant_model = full_forward, num_assistant_tokens = 3,
})
equal_rows(rows(kv_speculative.sequences), rows(kv_greedy.sequences),
    "speculative KVCache sequence parity")
for step = 1, #kv_greedy.scores do
    local difference = (kv_greedy.scores[step] - kv_speculative.scores[step]):abs():max():get()
    assert(difference < 2e-4, "speculative KVCache logits differ from full greedy")
end
-- Speculative validation and hook errors.
check.fails("generation assistant_model must be a function", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1, assistant_model = true })
end)
check.fails("generation num_assistant_tokens requires assistant_model", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1, num_assistant_tokens = 2 })
end)
check.fails("generation num_assistant_tokens must be an integer", function()
    sm.generation.generate(spec_forward, spec_prompt,
        { max_new_tokens = 1, assistant_model = spec_assistant, num_assistant_tokens = 0 })
end)
check.fails("speculative generation requires batch size 1", function()
    sm.generation.generate(spec_forward, prompt_tensor({ { 1, 2 }, { 3, 4 } }),
        { max_new_tokens = 1, assistant_model = spec_assistant })
end)
check.fails("speculative generation requires num_beams=1", function()
    sm.generation.generate(spec_forward, spec_prompt,
        { max_new_tokens = 1, assistant_model = spec_assistant, num_beams = 2 })
end)
check.fails("speculative generation supports greedy decoding only", function()
    sm.generation.generate(spec_forward, spec_prompt,
        { max_new_tokens = 1, assistant_model = spec_assistant, do_sample = true,
          source = sm.random.generator(1) })
end)
check.fails("speculative generation does not support streamer", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, streamer = { put = function() end } })
end)
check.fails("speculative generation does not support logits_processor", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, logits_processor = function(_, logits) return logits end })
end)
check.fails("speculative generation does not support stopping_criteria", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, stopping_criteria = function() return false end })
end)
check.fails("speculative generation does not support min_length", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1, min_length = 2,
        assistant_model = spec_assistant })
end)
check.fails("speculative generation does not support repetition/frequency/presence/no-repeat penalties", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, repetition_penalty = 1.2 })
end)
check.fails("speculative generation does not support bad_words_ids", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, bad_words_ids = { { 2 } } })
end)
check.fails("speculative generation does not support suppress token options", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, suppress_tokens = { 2 } })
end)
check.fails("speculative generation does not support min_tokens_to_keep", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, min_tokens_to_keep = 2 })
end)
check.fails("speculative generation does not support forced token options", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = spec_assistant, forced_tokens = { 2 } })
end)
check.fails("speculative target forward must return logits with shape {1, time, vocab} for multi-token inputs", function()
    sm.generation.generate(spec_assistant, spec_prompt,
        { max_new_tokens = 2, assistant_model = spec_assistant })
end)
check.fails("speculative target logits time dimension must match input length", function()
    sm.generation.generate(function(ids)
        return sm.tensor({ 0, 0, 0, 0, 0, 0 }, { 1, 2, 3 }, { dtype = "float32", device = device })
    end, spec_prompt, { max_new_tokens = 1, assistant_model = spec_assistant })
end)
check.fails("speculative target use_cache=true requires forward to return", function()
    sm.generation.generate(spec_forward, spec_prompt,
        { max_new_tokens = 1, assistant_model = spec_assistant, use_cache = true })
end)
check.fails("speculative target cache must be a function or support truncate(length)", function()
    sm.generation.generate(function(ids)
        return { logits = spec_forward(ids), cache = {} }
    end, spec_prompt, { max_new_tokens = 1, assistant_model = spec_assistant, use_cache = true })
end)
check.fails("unknown speculative target output field: extra", function()
    sm.generation.generate(function(ids)
        return { logits = spec_forward(ids), extra = true }
    end, spec_prompt, { max_new_tokens = 1, assistant_model = spec_assistant })
end)
check.fails("speculative assistant vocabulary size must match target vocabulary size", function()
    sm.generation.generate(spec_forward, spec_prompt, { max_new_tokens = 1,
        assistant_model = function(ids) return sm.zeros({ 1, 1, 3 }, { dtype = "float32", device = device }) end })
end)

end
do
-- Cached beam search reordering hooks ---------------------------------------
local beam_cache_state
local function beam_cached_forward(ids, context)
    if context.first then
        beam_cache_state = sm.nn.KVCache({ batch = context.rows, heads = 2, capacity = 16,
            key_depth = 4, device = device })
    end
    local logits = head(attention(embed(ids), { cache = beam_cache_state }))
    return { logits = logits, cache = beam_cache_state }
end
local beam_cache_prompt = prompt_tensor({ { 1, 2, 3 } })
local beam_full_out = sm.generation.generate(full_forward, beam_cache_prompt,
    { max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, output_scores = true })
local beam_cached_out = sm.generation.generate(beam_cached_forward, beam_cache_prompt,
    { max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, output_scores = true,
      use_cache = true })
equal_rows(rows(beam_cached_out.sequences), rows(beam_full_out.sequences), "cached beam sequences")
for step = 1, #beam_full_out.scores do
    local difference = (beam_full_out.scores[step] - beam_cached_out.scores[step]):abs():max():get()
    assert(difference < 3e-4, "cached beam logits differ from full beam")
end
local group_full_out = sm.generation.generate(full_forward, beam_cache_prompt,
    { max_new_tokens = 2, num_beams = 4, num_beam_groups = 2, num_return_sequences = 2 })
local group_cached_out = sm.generation.generate(beam_cached_forward, beam_cache_prompt,
    { max_new_tokens = 2, num_beams = 4, num_beam_groups = 2, num_return_sequences = 2,
      use_cache = true })
equal_rows(rows(group_cached_out.sequences), rows(group_full_out.sequences), "cached group beam sequences")
local sampling_beam_a = sm.generation.generate(full_forward, beam_cache_prompt,
    { max_new_tokens = 2, num_beams = 2, do_sample = true, source = sm.random.generator(303),
      top_k = 4, temperature = 0.8 })
local sampling_beam_b = sm.generation.generate(beam_cached_forward, beam_cache_prompt,
    { max_new_tokens = 2, num_beams = 2, do_sample = true, source = sm.random.generator(303),
      top_k = 4, temperature = 0.8, use_cache = true })
equal_rows(rows(sampling_beam_b.sequences), rows(sampling_beam_a.sequences), "cached beam sampling sequences")
local constrained_full_out = sm.generation.generate(full_forward, beam_cache_prompt,
    { max_new_tokens = 3, num_beams = 2, num_return_sequences = 1, force_words_ids = { { 4 } } })
local constrained_cached_out = sm.generation.generate(beam_cached_forward, beam_cache_prompt,
    { max_new_tokens = 3, num_beams = 2, num_return_sequences = 1, force_words_ids = { { 4 } },
      use_cache = true })
equal_rows(rows(constrained_cached_out.sequences), rows(constrained_full_out.sequences),
    "cached constrained beam sequences")

end
-- Validation and error contracts ---------------------------------------------
local base_prompt = prompt_tensor({ { 1, 2 } }, "int32")
local base_forward = constant_forward({ 0, 4, 2, 1 }, 4)
local function fails(message, fn) check.fails(message, fn) end

fails("generation forward must be a function", function()
    sm.generation.generate(nil, base_prompt, { max_new_tokens = 1 })
end)
fails("generation input_ids must have shape", function()
    sm.generation.generate(base_forward, sm.indices({ 1, 2 }, { 2 }, { dtype = "int32", device = device }),
        { max_new_tokens = 1 })
end)
fails("positive batch and time", function()
    sm.generation.generate(base_forward, sm.zeros({ 0, 2 }, { dtype = "int32", device = device }),
        { max_new_tokens = 1 })
end)
fails("must be int32 or int64", function()
    sm.generation.generate(base_forward, sm.zeros({ 1, 2 }, { dtype = "float32", device = device }),
        { max_new_tokens = 1 })
end)
fails("positive one-based token IDs", function()
    sm.generation.generate(base_forward, sm.indices({ 0, 2 }, { 1, 2 }, { dtype = "int32", device = device }),
        { max_new_tokens = 1 })
end)
fails("generation options must be a table", function()
    sm.generation.generate(base_forward, base_prompt, 5)
end)
fails("unknown generation option", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, typo = true })
end)
fails("generation do_sample must be a boolean", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, do_sample = "yes" })
end)
fails("generation num_beams must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, num_beams = 0 })
end)
fails("generation num_return_sequences must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, num_return_sequences = 0 })
end)
fails("num_return_sequences must be 1 when doing greedy search", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, num_return_sequences = 2 })
end)
fails("generation num_beam_groups must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, num_beam_groups = 0 })
end)
fails("num_beam_groups must be less than or equal to num_beams", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, num_beams = 2, num_beam_groups = 3 })
end)
fails("num_beams must be divisible by num_beam_groups", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, num_beams = 3, num_beam_groups = 2 })
end)
fails("generation diversity_penalty must be nonnegative", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, diversity_penalty = -1 })
end)
fails("generation diversity_penalty must be finite", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, diversity_penalty = math.huge })
end)
fails("diversity_penalty requires num_beam_groups > 1", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, num_beams = 2, diversity_penalty = 1 })
end)
fails("stochastic beam sampling requires a random key or generator in source", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, num_beams = 2, do_sample = true })
end)
fails("diverse beam search cannot be used in sampling mode", function()
    sm.generation.generate(base_forward, base_prompt, {
        max_new_tokens = 1, num_beams = 2, num_beam_groups = 2, do_sample = true,
        source = sm.random.generator(1),
    })
end)
fails("cached beam search requires forward to return { logits, cache }", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, num_beams = 2, use_cache = true })
end)
fails("beam cache must be a function or support reorder(sources)", function()
    sm.generation.generate(function(ids)
        return { logits = base_forward(ids), cache = {} }
    end, base_prompt, { max_new_tokens = 1, num_beams = 2, use_cache = true })
end)
fails("num_return_sequences must be less than or equal to num_beams", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, num_beams = 2, num_return_sequences = 3 })
end)
fails("generation use_cache must be a boolean", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, use_cache = "yes" })
end)
fails("generation output_scores must be a boolean", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, output_scores = 1 })
end)
fails("generation temperature must be finite", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, temperature = math.huge })
end)
fails("temperature must be zero or positive and finite in float32", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, temperature = -1 })
end)
fails("temperature must be zero or positive and finite in float32", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, temperature = 1e-100 })
end)
fails("generation top_k must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, top_k = -1 })
end)
fails("generation top_k must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, top_k = 1.5 })
end)
fails("generation top_p must be in (0, 1]", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, top_p = 0 })
end)
fails("generation top_p must be in (0, 1]", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, top_p = 1.1 })
end)
fails("generation source must be a random key or generator", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, source = 5 })
end)
fails("stochastic token sampling requires a random key or generator in source", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, do_sample = true })
end)
fails("generation max_new_tokens must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = -1 })
end)
fails("generation max_length must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_length = 0 })
end)
fails("max_length must be at least the prompt length", function()
    sm.generation.generate(base_forward, base_prompt, { max_length = 1 })
end)
fails("min_length cannot exceed the maximum total length", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 2, min_length = 10 })
end)
fails("min_new_tokens cannot exceed max_new_tokens", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 2, min_new_tokens = 3 })
end)
fails("generation eos_token_id must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, eos_token_id = 0 })
end)
fails("must not be an empty array", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, eos_token_id = {} })
end)
fails("generation eos_token_id must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, eos_token_id = { 1, 2.5 } })
end)
fails("generation pad_token_id must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, pad_token_id = 0 })
end)
fails("generation repetition_penalty must be positive and finite", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, repetition_penalty = 0 })
end)
fails("generation repetition_penalty must be positive and finite", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, repetition_penalty = math.huge })
end)
fails("generation no_repeat_ngram_size must be an integer", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, no_repeat_ngram_size = -1 })
end)
fails("generation length_penalty must be finite", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, length_penalty = 0 / 0 })
end)
fails("generation early_stopping must be a boolean or 'never'", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, early_stopping = "sometimes" })
end)
fails("generation attention_mask must have shape", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, attention_mask = sm.zeros({ 2, 2 }, { dtype = "float32", device = device }) })
end)
fails("generation attention_mask must be float32 or bool", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, attention_mask = sm.zeros({ 1, 2 }, { dtype = "int32", device = device }) })
end)
fails("generation logits_processor must be a function or a dense array of functions", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, logits_processor = 5 })
end)
fails("logits_processor entries must be functions", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, logits_processor = { false } })
end)
fails("logits_processor[1] must return a tensor", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, logits_processor = function() return nil end })
end)
fails("logits_processor[1] must preserve the {rows, vocab} logits shape", function()
    sm.generation.generate(base_forward, base_prompt, {
        max_new_tokens = 1,
        logits_processor = function(ids, logits)
            return sm.zeros({ 1, 3 }, { dtype = "float32", device = device })
        end,
    })
end)
fails("logits_processor[1] must return float32 or bfloat16 logits", function()
    sm.generation.generate(base_forward, base_prompt, {
        max_new_tokens = 1,
        logits_processor = function(ids, logits)
            return sm.zeros({ 1, 4 }, { dtype = "int32", device = device })
        end,
    })
end)
fails("generation stopping_criteria must be a function or a dense array of functions", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, stopping_criteria = 5 })
end)
fails("stopping_criteria[1] must return a boolean", function()
    sm.generation.generate(base_forward, base_prompt,
        { max_new_tokens = 1, stopping_criteria = function() return nil end })
end)
fails("generation forward must return logits", function()
    sm.generation.generate(function() return nil end, base_prompt, { max_new_tokens = 1 })
end)
fails("generation forward must return a tensor", function()
    sm.generation.generate(function() return 5 end, base_prompt, { max_new_tokens = 1 })
end)
if device ~= "cpu" then
    fails("generation logits must be on the input device", function()
        sm.generation.generate(function()
            return sm.zeros({ 1, 4 }, { dtype = "float32", device = "cpu" })
        end, base_prompt, { max_new_tokens = 1 })
    end)
end
fails("generation logits must be float32 or bfloat16", function()
    sm.generation.generate(function()
        return sm.zeros({ 1, 4 }, { dtype = "float64", device = device })
    end, base_prompt, { max_new_tokens = 1 })
end)
fails("generation logits must have shape", function()
    sm.generation.generate(function()
        return sm.zeros({ 4 }, { dtype = "float32", device = device })
    end, base_prompt, { max_new_tokens = 1 })
end)
fails("generation logits batch dimension must match model input", function()
    sm.generation.generate(function()
        return sm.zeros({ 2, 4 }, { dtype = "float32", device = device })
    end, base_prompt, { max_new_tokens = 1 })
end)
fails("positive time", function()
    sm.generation.generate(function()
        return sm.zeros({ 1, 0, 4 }, { dtype = "float32", device = device })
    end, base_prompt, { max_new_tokens = 1 })
end)
fails("generation logits need a nonempty vocabulary", function()
    sm.generation.generate(function()
        return sm.zeros({ 1, 0 }, { dtype = "float32", device = device })
    end, base_prompt, { max_new_tokens = 1 })
end)
fails("token logits need a finite maximum", function()
    sm.generation.generate(function(ids)
        return sm.full({ ids:shape()[1], 5 }, -math.huge, { dtype = "float32", device = device })
    end, base_prompt, { max_new_tokens = 1, num_beams = 2 })
end)
fails("generation vocabulary size changed between steps", function()
    sm.generation.generate(function(ids)
        local vocab = ids:shape()[2] == 2 and 4 or 3
        return sm.zeros({ 1, vocab }, { dtype = "float32", device = device })
    end, base_prompt, { max_new_tokens = 2 })
end)
fails("generation prompt token ID exceeds vocabulary size", function()
    sm.generation.generate(base_forward, prompt_tensor({ { 1, 5 } }), { max_new_tokens = 1 })
end)
fails("generation eos_token_id exceeds vocabulary size", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, eos_token_id = 5 })
end)
fails("generation pad_token_id exceeds vocabulary size", function()
    sm.generation.generate(base_forward, base_prompt, { max_new_tokens = 1, pad_token_id = 5 })
end)
fails("beam search requires at least two vocabulary entries", function()
    sm.generation.generate(function(ids)
        return sm.zeros({ ids:shape()[1], 1 }, { dtype = "float32", device = device })
    end, prompt_tensor({ { 1 } }), { max_new_tokens = 1, num_beams = 2 })
end)
fails("beam search could not fill all beams with non-EOS candidates", function()
    sm.generation.generate(function(ids)
        return sm.zeros({ ids:shape()[1], 2 }, { dtype = "float32", device = device })
    end, prompt_tensor({ { 1 } }), { max_new_tokens = 2, num_beams = 2, eos_token_id = { 1, 2 } })
end)
fails("generating tokens is unavailable inside sm.jit", function()
    local program = sm.jit(function(ids)
        return sm.generation.generate(function(input) return input end, ids, { max_new_tokens = 1 })
    end)
    program(base_prompt)
end)

-- Beam-index output: exact standard-beam fixture and beam-mode invariants ------
for _, case in ipairs(beam_index_fixtures.cases) do
    local flat = {}
    for _, row in ipairs(case.prompt) do
        for _, token in ipairs(row) do flat[#flat + 1] = token end
    end
    local out = sm.generation.generate(function(ids)
        return deterministic_logits(ids, case.vocab)
    end, sm.indices(flat, { #case.prompt, #case.prompt[1] }, { dtype = "int64", device = device }), case.options)
    equal_rows(rows(out.sequences), case.sequences, case.name .. " beam-index sequences")
    equal_rows(rows(out.beam_indices), case.beam_indices, case.name .. " beam-index indices")
    local scores = out.sequences_scores:to_table()
    for index = 1, #case.sequences_scores do
        assert(math.abs(num(scores[index]) - case.sequences_scores[index]) < 5e-4,
            case.name .. " beam-index sequence score")
    end
end
local function check_beam_index_shape(result, prompt_length, max_beam_row, label)
    assert(result.beam_indices ~= nil, label .. " missing beam_indices")
    local sequence_shape = result.sequences:shape()
    local index_shape = result.beam_indices:shape()
    assert(index_shape[1] == sequence_shape[1] and index_shape[2] == sequence_shape[2],
        label .. " beam_indices shape")
    assert(result.beam_indices:dtype() == "int64" and result.beam_indices:device() == device,
        label .. " beam_indices dtype/device")
    local values = rows(result.beam_indices)
    for row = 1, #values do
        for column = 1, #values[row] do
            local value = num(values[row][column])
            if column <= prompt_length then
                assert(value == 0, label .. " prompt beam index must be zero")
            else
                assert(value >= 0 and value <= max_beam_row,
                    label .. " generated beam index out of range")
            end
        end
    end
end
local beam_index_prompt = sm.indices({ 1, 2, 3 }, { 1, 3 }, { dtype = "int64", device = device })
local sampling_with_indices = sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end,
    beam_index_prompt, {
        num_beams = 2, num_return_sequences = 2, max_new_tokens = 3, output_scores = true,
        output_beam_indices = true, do_sample = true, temperature = 1, top_k = 4,
        source = sm.random.generator(123), eos_token_id = 5, pad_token_id = 1,
    })
check_beam_index_shape(sampling_with_indices, 3, 2, "beam sampling indices")
local group_with_indices = sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end,
    beam_index_prompt, {
        num_beams = 4, num_beam_groups = 2, num_return_sequences = 2, max_new_tokens = 3,
        output_beam_indices = true, eos_token_id = 5, pad_token_id = 1,
    })
check_beam_index_shape(group_with_indices, 3, 4, "group beam indices")
local group_without_indices = sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end,
    beam_index_prompt, {
        num_beams = 4, num_beam_groups = 2, num_return_sequences = 2, max_new_tokens = 3,
        eos_token_id = 5, pad_token_id = 1,
    })
assert(group_without_indices.beam_indices == nil, "beam_indices omitted unless requested")
equal_rows(rows(group_with_indices.sequences), rows(group_without_indices.sequences), "group beam sequences unchanged")
local constrained_with_indices = sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end,
    beam_index_prompt, {
        num_beams = 2, num_return_sequences = 1, max_new_tokens = 3, output_beam_indices = true,
        force_words_ids = { { 3 } }, eos_token_id = 5, pad_token_id = 1,
    })
check_beam_index_shape(constrained_with_indices, 3, 2, "constrained beam indices")
local constrained_without_indices = sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end,
    beam_index_prompt, {
        num_beams = 2, num_return_sequences = 1, max_new_tokens = 3,
        force_words_ids = { { 3 } }, eos_token_id = 5, pad_token_id = 1,
    })
equal_rows(rows(constrained_with_indices.sequences), rows(constrained_without_indices.sequences),
    "constrained beam sequences unchanged")
local budget_zero_indices = sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end,
    beam_index_prompt, { num_beams = 2, num_return_sequences = 2, max_new_tokens = 0,
        output_beam_indices = true })
assert(budget_zero_indices.beam_indices:shape()[1] == 2 and budget_zero_indices.beam_indices:shape()[2] == 0
    and budget_zero_indices.beam_indices:dtype() == "int64", "budget-zero beam indices")
fails("output_beam_indices requires num_beams > 1", function()
    sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end, beam_index_prompt,
        { max_new_tokens = 1, output_beam_indices = true })
end)
fails("generation output_beam_indices must be a boolean", function()
    sm.generation.generate(function(ids) return deterministic_logits(ids, 5) end, beam_index_prompt,
        { max_new_tokens = 1, num_beams = 2, output_beam_indices = 1 })
end)

-- Streaming output callbacks: prompt, per-step generated columns, end, and validation.
local stream_prompt = prompt_tensor({ { 1, 3 }, { 2, 2 } }, "int32")
local stream_calls, stream_end_count, stream_end_context = {}, 0, nil
local streamer = {
    put = function(value, context)
        local shape = value:shape()
        stream_calls[#stream_calls + 1] = {
            shape = { shape[1], shape[2] }, dtype = value:dtype(), device = value:device(),
            values = value:to_table({ flat = true }),
            prompt = context.prompt, step = context.step, generated = context.generated,
            length = context.length, input_length = context.input_length,
            rows = context.rows, batch = context.batch,
        }
    end,
    ["end"] = function(context)
        stream_end_count = stream_end_count + 1
        stream_end_context = context
    end,
}
local streamed_greedy = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), stream_prompt,
    { max_new_tokens = 3, streamer = streamer })
assert(#stream_calls == 4, "streamer should receive prompt plus three generated columns")
local stream_prompt_call = stream_calls[1]
assert(stream_prompt_call.prompt == true and stream_prompt_call.step == 0
    and stream_prompt_call.generated == 0 and stream_prompt_call.length == 2
    and stream_prompt_call.input_length == 2 and stream_prompt_call.rows == 2
    and stream_prompt_call.batch == 2 and stream_prompt_call.dtype == "int32"
    and stream_prompt_call.device == device, "streamer prompt context")
assert(stream_prompt_call.shape[1] == 2 and stream_prompt_call.shape[2] == 2,
    "streamer prompt shape")
for index = 1, 4 do
    assert(num(stream_prompt_call.values[index]) == num(stream_prompt_call.values[index]),
        "streamer prompt values")
end
equal_rows({ stream_calls[1].shape }, { { 2, 2 } }, "streamer prompt shape")
for step = 1, 3 do
    local call = stream_calls[step + 1]
    assert(call.prompt == false and call.step == step and call.generated == step
        and call.length == 2 + step and call.input_length == 2 + step
        and call.rows == 2 and call.batch == 2 and call.dtype == "int32" and call.device == device,
        "streamer generated context step " .. step)
    assert(call.shape[1] == 2 and call.shape[2] == 1, "streamer generated shape step " .. step)
    assert(num(call.values[1]) == 2 and num(call.values[2]) == 2,
        "streamer generated token values step " .. step)
end
assert(stream_end_count == 1 and stream_end_context ~= nil
    and stream_end_context.prompt == false and stream_end_context.step == 3
    and stream_end_context.generated == 3 and stream_end_context.length == 5
    and stream_end_context.rows == 2, "streamer end context")
assert(streamed_greedy.sequences:shape()[2] == 5)

local sampled_calls, sampled_ended = {}, 0
local sample_streamer = {
    put = function(value, context)
        local shape = value:shape()
        sampled_calls[#sampled_calls + 1] = {
            rows = shape[1], columns = shape[2], prompt = context.prompt, step = context.step,
            context_rows = context.rows, batch = context.batch,
            values = value:to_table({ flat = true }),
        }
    end,
    ["end"] = function() sampled_ended = sampled_ended + 1 end,
}
local sampled_stream_result = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4),
    prompt_tensor({ { 1 } }, "int64"), {
        do_sample = true, source = sm.random.generator(123), num_return_sequences = 2,
        max_new_tokens = 2, streamer = sample_streamer,
    })
assert(#sampled_calls == 3 and sampled_calls[1].prompt == true
    and sampled_calls[1].rows == 1 and sampled_calls[1].columns == 1
    and sampled_calls[1].context_rows == 1, "sampling streamer prompt")
assert(sampled_ended == 1, "sampling streamer end")
for step = 1, 2 do
    local call = sampled_calls[step + 1]
    assert(call.prompt == false and call.rows == 2 and call.columns == 1
        and call.context_rows == 2 and call.step == step, "sampling streamer generated step " .. step)
    for row = 1, 2 do
        assert(num(call.values[row]) == num(sampled_stream_result.sequences:to_table()[row][1 + step]),
            "sampling streamer token row " .. row .. " step " .. step)
    end
end

local eos_calls = {}
local function eos_row_forward(ids, context)
    local rows = ids:shape()[1]
    local output = {}
    for row = 1, rows do
        for token = 1, 4 do
            local score = 0
            if context.step == 1 and row == 1 then
                score = token == 2 and 10 or 0
            else
                score = token == 3 and 10 or 0
            end
            output[(row - 1) * 4 + token] = score
        end
    end
    return sm.tensor(output, { rows, 4 }, { dtype = "float32", device = device })
end
local eos_stream_result = sm.generation.generate(eos_row_forward,
    prompt_tensor({ { 1 }, { 2 } }, "int64"), {
        max_new_tokens = 3, eos_token_id = 2, pad_token_id = 4,
        streamer = { put = function(value) eos_calls[#eos_calls + 1] = value:to_table() end },
    })
assert(#eos_calls == 4, "eos streamer prompt plus generated calls")
assert(num(eos_calls[1][1][1]) == 1 and num(eos_calls[1][2][1]) == 2, "eos streamer prompt")
assert(num(eos_calls[2][1][1]) == 2 and num(eos_calls[2][2][1]) == 3, "eos streamer step 1")
assert(num(eos_calls[3][1][1]) == 4 and num(eos_calls[3][2][1]) == 3, "eos streamer pad finished row")
assert(num(eos_calls[4][1][1]) == 4 and num(eos_calls[4][2][1]) == 3, "eos streamer step 3")
assert(num(eos_stream_result.sequences:to_table()[1][3]) == 4,
    "eos finished row appended pad token")

local zero_calls, zero_ended = 0, false
sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1, 3 } }, "int64"), {
    max_new_tokens = 0,
    streamer = {
        put = function() zero_calls = zero_calls + 1 end,
        ["end"] = function(context)
            zero_ended = true and context.length == 2 and context.rows == 1
        end,
    },
})
assert(zero_calls == 1 and zero_ended, "budget-zero streamer prompt and end")

local disabled_called = false
sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
    max_new_tokens = 1,
    streamer = false,
})
local stream_boom = {
    put = function() end,
}
local no_end_result = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4),
    prompt_tensor({ { 1 } }, "int64"), { max_new_tokens = 1, streamer = stream_boom })
assert(no_end_result.sequences:shape()[2] == 2, "streamer without end")

fails("streamer cannot be used with beam search", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, num_beams = 2, streamer = stream_boom,
    })
end)
fails("generation streamer must be a table or false", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, streamer = 5,
    })
end)
fails("generation streamer.put must be a function", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, streamer = {},
    })
end)
fails("unknown generation streamer field: extra", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, streamer = { put = function() end, extra = true },
    })
end)
fails("generation streamer.end must be a function", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, streamer = { put = function() end, ["end"] = 5 },
    })
end)
fails("stream boom", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, streamer = { put = function() error("stream boom") end },
    })
end)
fails("stream end boom", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, streamer = { put = function() end, ["end"] = function() error("stream end boom") end },
    })
end)

-- Per-row stopping criteria for greedy/sampling generation ------------------
local row_calls, row_contexts = 0, {}
local row_prompt = prompt_tensor({ { 1, 3 }, { 2, 2 } }, "int32")
local row_result = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), row_prompt, {
    max_new_tokens = 5, pad_token_id = 4,
    row_stopping_criteria = function(ids, context)
        row_calls = row_calls + 1
        assert(context.prompt == false and ids:shape()[1] == context.rows)
        row_contexts[#row_contexts + 1] = { step = context.step, length = context.length }
        return { context.step >= 1, context.step >= 3 }
    end,
})
assert(row_calls == 3, "row stopping call count")
assert(row_contexts[1].step == 1 and row_contexts[1].length == 3
    and row_contexts[3].step == 3 and row_contexts[3].length == 5, "row stopping contexts")
assert(row_result.sequences:shape()[2] == 5, "row stopping total length")
equal_rows(rows(row_result.sequences), { { 1, 3, 2, 4, 4 }, { 2, 2, 2, 2, 2 } },
    "row stopping independent padding")

local all_stop_calls = 0
local all_stop_result = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4),
    prompt_tensor({ { 3 } }, "int64"), {
        max_new_tokens = 4,
        row_stopping_criteria = function()
            all_stop_calls = all_stop_calls + 1
            return { true }
        end,
    })
assert(all_stop_calls == 1 and all_stop_result.sequences:shape()[2] == 2,
    "row stopping all rows at first step without pad")

local first_calls, second_calls = 0, 0
local multi_row_stop = sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4),
    prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 3, pad_token_id = 4,
        row_stopping_criteria = {
            function() first_calls = first_calls + 1; return { false } end,
            function(_, context) second_calls = second_calls + 1; return { context.step >= 2 } end,
        },
    })
assert(first_calls == 2 and second_calls == 2 and multi_row_stop.sequences:shape()[2] == 3,
    "row stopping callback list")

fails("finished generation sequences require pad_token_id", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), row_prompt, {
        max_new_tokens = 2,
        row_stopping_criteria = function() return { true, false } end,
    })
end)
fails("row_stopping_criteria cannot be used with beam search", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, num_beams = 2,
        row_stopping_criteria = function() return { true, false } end,
    })
end)
fails("generation row_stopping_criteria must be a function or a dense array of functions", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, row_stopping_criteria = 5,
    })
end)
fails("generation row_stopping_criteria entries must be functions", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, row_stopping_criteria = { false },
    })
end)
fails("row_stopping_criteria[1] result must be a dense array", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, row_stopping_criteria = function() return nil end,
    })
end)
fails("row_stopping_criteria[1] must return one boolean per row", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, row_stopping_criteria = function() return { true, false } end,
    })
end)
fails("row_stopping_criteria[1] result entry 1 must be a boolean", function()
    sm.generation.generate(constant_forward({ 0, 4, 2, 1 }, 4), prompt_tensor({ { 1 } }, "int64"), {
        max_new_tokens = 1, row_stopping_criteria = function() return { 1 } end,
    })
end)

do
    local bias_prompt = prompt_tensor({ { 1 } }, "int64")
    local bias_forward = function(ids) return deterministic_logits(ids, 6) end
    local biased = sm.generation.generate(bias_forward, bias_prompt, { max_new_tokens = 1, logit_bias = { [3] = 100 } })
    local biased_rows = rows(biased.sequences)
    assert(#biased_rows == 1 and biased_rows[1][1] == 1 and biased_rows[1][2] == 3,
        "positive logit_bias must select biased token")
    local suppressed = sm.generation.generate(bias_forward, bias_prompt, { max_new_tokens = 1, logit_bias = { [1] = 100 } })
    local suppressed_rows = rows(suppressed.sequences)
    assert(suppressed_rows[1][2] == 1)
    check.fails("generation logit_bias must be a table", function()
        sm.generation.generate(bias_forward, bias_prompt, { max_new_tokens = 1, logit_bias = 1 })
    end)
    check.fails("generation logit_bias token ID must be a positive exact integer", function()
        sm.generation.generate(bias_forward, bias_prompt, { max_new_tokens = 1, logit_bias = { [0] = 1 } })
    end)
    check.fails("generation logit_bias values must be finite numbers", function()
        sm.generation.generate(bias_forward, bias_prompt, { max_new_tokens = 1, logit_bias = { [2] = 0 / 0 } })
    end)
    check.fails("generation logit_bias token exceeds vocabulary size", function()
        sm.generation.generate(bias_forward, bias_prompt, { max_new_tokens = 1, logit_bias = { [99] = 1 } })
    end)
    check.fails("speculative generation does not support logit_bias", function()
        sm.generation.generate(bias_forward, bias_prompt, {
            max_new_tokens = 1, assistant_model = bias_forward, logit_bias = { [3] = 100 },
        })
    end)
end

print("PASS " .. device .. " generation: greedy, sampling, beam search, beam indices, beam sampling, diverse beam groups, processors, logit bias, stopping, streaming, row stopping, cache, speculative decoding, and validation")
