-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Greedy assisted/speculative generation hooks following HuggingFace
-- Transformers v4.30 assisted decoding: an assistant function drafts up to
-- num_assistant_tokens tokens, the target evaluates the draft block, matching
-- draft prefix tokens are accepted, and one target token follows
-- (replacement on mismatch or bonus on full acceptance). Batch size 1,
-- greedy-only; cache-aware target forwards return { logits, cache } with a
-- truncate(length) cache (for example sm.nn.KVCache), receiving full candidate
-- blocks initially and incremental last-token+draft blocks after cache setup.

local concat = require("snowmoon.ops.primitives.concat").concat
local sample_token = require("snowmoon.ops.token_sampling")
local tensor = require("snowmoon.core.tensor")
local runtime = require("snowmoon.generation.runtime")

local append_mask_columns = function(mask, count, device)
    if mask == nil or count == 0 then return mask end
    local state = tensor.state(mask)
    local format = state.buffer.dtype
    local fill = format == "bool" and false or 0
    local column = tensor.full({ 1, count }, fill, { dtype = format, device = device })
    return concat({ mask, column }, 2)
end

local function unwrap_output(raw, role, require_cache)
    if tensor.state(raw) ~= nil then
        if require_cache then
            error("speculative target use_cache=true requires forward to return { logits, cache }"
                .. " with a truncate(length) cache", 0)
        end
        return raw, nil
    end
    assert(type(raw) == "table",
        "speculative " .. role .. " forward must return logits or { logits = ..., cache = ... }")
    for key in pairs(raw) do
        assert(key == "logits" or key == "cache",
            "unknown speculative " .. role .. " output field: " .. tostring(key))
    end
    assert(tensor.state(raw.logits) ~= nil, "speculative " .. role .. " output logits must be a tensor")
    if raw.cache == nil then
        if require_cache then
            error("speculative target use_cache=true requires forward to return { logits, cache }"
                .. " with a truncate(length) cache", 0)
        end
        return raw.logits, nil
    end
    assert(type(raw.cache) == "function"
        or (type(raw.cache) == "table" and type(raw.cache.truncate) == "function"),
        "speculative " .. role .. " cache must be a function or support truncate(length)")
    local truncate
    if type(raw.cache) == "function" then
        truncate = raw.cache
    else
        truncate = function(length) return raw.cache:truncate(length) end
    end
    return raw.logits, truncate
end

local function normalized_logits(value, role, device, expected_vocab)
    local state = assert(tensor.state(value), "speculative " .. role .. " logits must be a tensor")
    assert(state.buffer.device == device, "speculative " .. role .. " logits must be on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16",
        "speculative " .. role .. " logits must be float32 or bfloat16")
    local logits = value:detach()
    if logits:dtype() == "bfloat16" then logits = logits:cast("float32") end
    return logits:contiguous()
end

local function extract_last_logits(value, role, device, expected_vocab)
    local logits = normalized_logits(value, role, device, expected_vocab)
    local shape = logits:shape()
    local vocab
    if #shape == 2 then
        assert(shape[1] == 1, "speculative " .. role .. " logits batch dimension must be 1")
        vocab = shape[2]
    elseif #shape == 3 then
        assert(shape[1] == 1 and shape[2] > 0,
            "speculative " .. role .. " logits shape must be {1, time, vocab} with positive time")
        vocab = shape[3]
        logits = logits:select(2, shape[2]):contiguous()
    else
        error("speculative " .. role .. " logits must have shape {1, vocab} or {1, time, vocab}", 0)
    end
    assert(vocab > 0, "speculative " .. role .. " logits need a nonempty vocabulary")
    if expected_vocab ~= nil then
        assert(vocab == expected_vocab, "speculative " .. role .. " vocabulary size changed")
    end
    return logits, vocab
end

local function extract_target_logits(value, input_time, device, expected_vocab)
    local logits = normalized_logits(value, "target", device, expected_vocab)
    local shape = logits:shape()
    assert(#shape == 3,
        "speculative target forward must return logits with shape {1, time, vocab} for multi-token inputs")
    assert(shape[1] == 1 and shape[2] == input_time and shape[3] > 0,
        "speculative target logits time dimension must match input length")
    if expected_vocab ~= nil then
        assert(shape[3] == expected_vocab, "speculative target vocabulary size changed")
    end
    return logits, shape[3]
end

local function make_tensor(values, dtype, device)
    return tensor.new_indices(values, { 1, #values }, { dtype = dtype, device = device })
end

local function run_speculative(forward, config)
    local device = config.device
    local token_dtype = config.token_dtype
    local prompt_values = runtime.token_rows(config.input_ids)[1]
    local sequence_values = {}
    for index = 1, #prompt_values do sequence_values[index] = prompt_values[index] end
    local accepted = config.input_ids
    local accepted_mask = runtime.expand_mask(config, 1)
    local generated = 0
    local vocab
    local scores_out = config.output_scores and {} or nil
    local target_cache
    local target_cache_length = 0
    local assistant_cache
    local assistant_cache_length = 0
    local assistant_cache_mode = false
    local assistant_calls = 0
    local target_calls = 0

    while generated < config.budget do
        local remaining = config.budget - generated
        local max_drafts = math.min(config.num_assistant_tokens, remaining)
        local L = #sequence_values
        local draft_values = {}
        local draft_tensor
        local assistant_vocab
        for draft_index = 1, max_drafts do
            local input
            local cache_prefix = 0
            local input_kind
            if assistant_cache_mode then
                local prefix = assistant_cache_length
                cache_prefix = prefix
                if draft_index == 1 then
                    assert(prefix < L, "speculative assistant cache is ahead of accepted sequence")
                    input = accepted:slice(2, prefix + 1, L):contiguous()
                else
                    input = make_tensor({ draft_values[draft_index - 1] }, token_dtype, device)
                end
                input_kind = "incremental"
            else
                if #draft_values == 0 then
                    input = accepted
                else
                    draft_tensor = draft_tensor or make_tensor(draft_values, token_dtype, device)
                    input = concat({ accepted, draft_tensor }, 2)
                end
                input_kind = "full"
            end
            local input_length = input:shape()[2]
            local full_length = (assistant_cache_mode and (assistant_cache_length + input_length))
                or (L + #draft_values)
            local mask = append_mask_columns(accepted_mask, #draft_values, device)
            local context = runtime.make_context(generated + draft_index, config.prompt_length,
                math.max(0, full_length - config.prompt_length), full_length, input_length,
                1, 1, mask, 1, 1, device)
            context.first = assistant_calls == 0
            context.speculative = true
            context.speculative_role = "assistant"
            context.speculative_draft_index = draft_index
            context.cache_length = cache_prefix
            assistant_calls = assistant_calls + 1
            local raw = config.assistant_model(input, context)
            local raw_logits, cache_truncate = unwrap_output(raw, "assistant", false)
            if cache_truncate ~= nil then
                assistant_cache = cache_truncate
                assistant_cache_mode = true
                assistant_cache_length = cache_prefix + input_length
            end
            local logits
            logits, assistant_vocab = extract_last_logits(raw_logits, "assistant", device, assistant_vocab)
            local selected = runtime.token_list(sample_token(logits, { dtype = token_dtype }))[1]
            draft_values[#draft_values + 1] = selected
            if config.eos_lookup[selected] then break end
        end
        local D = #draft_values
        local draft_tensor_final = make_tensor(draft_values, token_dtype, device)
        local full_candidate = concat({ accepted, draft_tensor_final }, 2)
        local target_input
        local cache_prefix = config.use_cache and target_cache_length or 0
        if config.use_cache and target_cache ~= nil then
            local start = cache_prefix + 1
            if start <= L then
                target_input = concat({ accepted:slice(2, start, L), draft_tensor_final }, 2)
            else
                target_input = draft_tensor_final
            end
        else
            target_input = full_candidate
        end
        local input_length = target_input:shape()[2]
        local full_length = L + D
        local target_mask = append_mask_columns(accepted_mask, D, device)
        local context = runtime.make_context(generated + 1, config.prompt_length, generated,
            full_length, input_length, 1, 1, target_mask, 1, 1, device)
        context.speculative = true
        context.speculative_role = "target"
        context.speculative_draft_tokens = D
        context.cache_length = cache_prefix
        target_calls = target_calls + 1
        local raw = forward(target_input, context)
        local raw_logits, target_truncate = unwrap_output(raw, "target", config.use_cache)
        local target_vocab
        local logits
        logits, target_vocab = extract_target_logits(raw_logits, input_length, device, vocab)
        if vocab == nil then
            vocab = target_vocab
            runtime.validate_vocab(config, vocab, { prompt_values })
            if assistant_vocab ~= nil then
                assert(assistant_vocab == vocab,
                    "speculative assistant vocabulary size must match target vocabulary size")
            end
        end
        local time = logits:shape()[2]
        assert(time >= D + 1, "speculative target logits must cover the draft block and one bonus position")
        local verify_logits = logits:slice(2, time - D, time):contiguous()
        local selected = runtime.token_list(sample_token(verify_logits:reshape({ D + 1, vocab }),
            { dtype = token_dtype }))
        local matches = 0
        for index = 1, D do
            if selected[index] == draft_values[index] then
                matches = matches + 1
            else
                break
            end
        end
        local accepted_count = math.min(matches + 1, remaining)
        local accepted_tokens = {}
        for index = 1, accepted_count do
            local token = selected[index]
            accepted_tokens[#accepted_tokens + 1] = token
            if config.eos_lookup[token] then
                accepted_count = index
                break
            end
        end
        if scores_out ~= nil then
            for index = 1, accepted_count do
                scores_out[#scores_out + 1] = verify_logits:select(2, index):contiguous()
            end
        end
        local appended = make_tensor(accepted_tokens, token_dtype, device)
        accepted = concat({ accepted, appended }, 2)
        accepted_mask = append_mask_columns(accepted_mask, accepted_count, device)
        for index = 1, accepted_count do
            sequence_values[#sequence_values + 1] = accepted_tokens[index]
        end
        generated = generated + accepted_count
        local finished = config.eos_lookup[accepted_tokens[accepted_count]] == true

        if assistant_cache ~= nil then
            local matched_processed = math.min(accepted_count, matches, D - 1)
            local new_cache_length = L + matched_processed
            assistant_cache(new_cache_length)
            assistant_cache_length = new_cache_length
        end
        if config.use_cache then
            assert(target_truncate ~= nil, "speculative target cache is missing")
            local new_cache_length = #sequence_values - 1
            target_truncate(new_cache_length)
            target_cache = target_truncate
            target_cache_length = new_cache_length
        end
        if finished then break end
    end
    local result = { sequences = accepted }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

return { run_speculative = run_speculative }
